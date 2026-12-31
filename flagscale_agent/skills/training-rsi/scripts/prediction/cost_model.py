"""Estimate one MoE optimizer update in ms and bytes, or compare explicit variants.

Quick start
measure(action="cost", log="rank0.log", input="scenarios.json") reads a Megatron
argument table. Supply hardware rates and optional variants in the JSON file.
Standalone: compare(request, flagscale_root=trusted_checkout). See references/cost.md.
"""

import argparse
import ast
import json
import math
import os
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
gtp = SimpleNamespace(**runpy.run_path(str(HERE / "gtp.py")))
fs = SimpleNamespace(**runpy.run_path(str(HERE / "flagscale_memory.py")))
HARDWARE_REQUIRED = {"devices_per_node", "tflops", "hbm_gbps", "intra_gbps", "inter_gbps"}
HARDWARE_LATENCIES = {"launch_us", "chunk_us", "collective_us"}

# Standard Megatron settings only. Do not evaluate commands or expose arbitrary log fields.
FLAGS = set(
    """bf16 moe_router_padding_for_quantization grad_reduce_in_bf16 moe_grouped_gemm moe_permute_fusion moe_router_fusion
    attention_output_gate cross_entropy_loss_fusion chunked_cross_entropy overlap_grad_reduce overlap_param_gather
    moe_pad_expert_input_to_capacity sequence_parallel swiglu use_distributed_optimizer""".split()
)
# Printed training semantics, independent of the cost of a particular dropout kernel.
DROPOUT_RATES = ("attention_dropout", "hidden_dropout")
FIELDS = (
    fs.FIELDS
    | set(DROPOUT_RATES)
    | FLAGS
    | set(
        """moe_router_dtype moe_token_dispatcher_type cross_entropy_chunk_size
    moe_expert_capacity_factor recompute_modules experimental_attention_variant
    linear_attention_freq linear_num_key_heads linear_num_value_heads linear_key_head_dim
    linear_value_head_dim fp8""".split()
    )
)
WORKLOAD = set(DROPOUT_RATES) | set(
    """seq_length global_batch_size world_size num_experts moe_router_topk
    padded_vocab_size hidden_size moe_ffn_hidden_size num_layers swiglu num_attention_heads
    kv_channels num_query_groups experimental_attention_variant linear_num_key_heads
    linear_num_value_heads linear_key_head_dim linear_value_head_dim linear_attention_freq
    moe_shared_expert_intermediate_size untie_embeddings_and_output_weights
    attention_output_gate group_query_attention ffn_hidden_size qk_layernorm
    qk_layernorm_hidden_dim""".split()
)


def arguments(table):
    """Read typed, allowlisted settings from one indexed Megatron ArgumentTable."""
    if not table.scope()["single_table"]:
        raise ValueError("expected one complete argument table")
    out = {}
    for name in FIELDS.intersection(table.fields):
        rows = table.fields[name]
        if len(rows) != 1:
            raise ValueError(f"ambiguous setting {name}")
        value = rows[0][1].decode("ascii").strip()
        try:
            out[name] = ast.literal_eval(value)
        except (SyntaxError, ValueError):
            if not value.isidentifier():
                raise ValueError(f"invalid setting {name}") from None
            out[name] = value
    return out


def _number(x, name, *, minimum=0, integer=False):
    types = (int,) if integer else (int, float)
    if type(x) not in types or not math.isfinite(x) or x < minimum:
        raise ValueError(f"invalid {name}: {x!r}")
    return x


def _attention(a, tokens, tp):
    """Per rank, all layers. Count projection GEMMs and causal attention pairs."""
    h, seq, layers = a["hidden_size"], a["seq_length"], a["num_layers"]
    q = a["num_attention_heads"] * a["kv_channels"]
    kv = a["num_query_groups"] * a["kv_channels"]
    normal = layers
    linear_params = 0
    if a.get("experimental_attention_variant") == "gated_delta_net":
        freq = _number(a["linear_attention_freq"], "linear_attention_freq", minimum=1, integer=True)
        normal = layers // freq
        key = a["linear_num_key_heads"] * a["linear_key_head_dim"]
        val = a["linear_num_value_heads"] * a["linear_value_head_dim"]
        linear_params = h * (2 * key + 3 * val + 2 * a["linear_num_value_heads"])
    elif a.get("experimental_attention_variant") or a.get("multi_latent_attention"):
        raise ValueError("unsupported attention variant")
    params = (
        normal * h * ((2 + a.get("attention_output_gate", False)) * q + 2 * kv)
        + (layers - normal) * linear_params
    ) / tp
    return params, 2 * tokens * (params + normal * (seq + 1) * q / tp)


def loss_storage(a, chunk=None):
    """Unfused BF16 projection retained in full. A chunk also keeps its full BF16 gradient."""
    seq = a["seq_length"]
    elements = a["micro_batch_size"] * a["padded_vocab_size"] // a["tensor_model_parallel_size"]
    if chunk is not None:
        _number(chunk, "loss_chunk_size", minimum=1, integer=True)
        if chunk > seq or a.get("cross_entropy_loss_fusion"):
            raise ValueError("loss_chunk_size requires unfused CE and at most seq_length")
    fp32 = 4 * elements * (seq if chunk is None else chunk)
    bf16 = (2 if chunk is None else 4) * elements * seq
    return dict(
        assumed_chunk_size=chunk,
        fp32_tensor_bytes=fp32,
        bf16_live_bytes=bf16,
        delta_vs_whole_bytes=bf16 + fp32 - 6 * elements * seq,
    )


def _memory(a, root, expert, dense_params, edp, replay_layers, selective, loss):
    """Phase envelope. Saved tensors survive into loss, full replay only into backward."""
    layers, h = a["num_layers"], a["hidden_size"]
    n = a["seq_length"] * a["micro_batch_size"]
    tp, v = a["tensor_model_parallel_size"], a["padded_vocab_size"]
    boundary = 2 * n * h // (tp if a["sequence_parallel"] else 1)
    x, act = expert["input_bytes"], expert["activation_bytes"]
    if root:
        raw = fs.estimate(a, flagscale_root=root)
        # Isolate per-layer storage from the PP1 uncheckpointed branch. Its
        # output/loss term is replaced below, never added to the full total.
        plain = (
            fs.estimate(
                dict(
                    a, recompute_granularity=None, recompute_method=None, recompute_num_layers=None
                ),
                flagscale_root=root,
            )
            if replay_layers or selective
            else raw
        )
        saved = (plain["activation_bytes"] - n * (8 + h + 4 * (h + v)) / tp) / layers
        static = raw["static_bytes"]
    else:
        # BF16 parameters, FP32 gradients and distributed master weights + Adam.
        def param_bytes(size, replicas):
            return size * (6 + 12 / replicas if a["use_distributed_optimizer"] else 18)

        static = param_bytes(dense_params, a["data_parallel_size"]) + param_bytes(
            layers * expert["weight_bytes"] / 2, edp
        )
        saved = 6 * boundary + x + (3 if a["swiglu"] else 2) * act
        raw = None
    if saved < 0:
        raise ValueError("inconsistent activation breakdown")
    segment = a.get("recompute_num_layers") if replay_layers else 0
    uniform = a.get("recompute_method") == "uniform" and replay_layers
    checkpoints = layers // segment if uniform else replay_layers
    kept = (layers - replay_layers) * (saved - (act if selective else 0))
    base = static + kept + checkpoints * boundary
    loss_bytes = loss["fp32_tensor_bytes"] + loss["bf16_live_bytes"]
    phases = dict(
        loss=base + loss_bytes + 2 * boundary,
        experts=base + (segment if uniform else int(bool(replay_layers))) * saved + x + act,
    )
    return dict(
        static_bytes=math.ceil(static),
        flagscale=raw,
        phase_bytes={k: math.ceil(v) for k, v in phases.items()},
        peak_bytes=math.ceil(max(phases.values())),
        peak_phase=max(phases, key=phases.get),
        selective_saved_bytes=layers * act if selective else 0,
        fp32_loss_tensor_bytes=loss["fp32_tensor_bytes"],
    )


class UnsupportedLayout(ValueError):
    """The whole-layout formula is out of scope. Independent queries may still apply."""


def _layout(a):
    """Validate the supported Megatron shapes and count local work per update."""
    for key in DROPOUT_RATES:
        if key in a and _number(a[key], key) > 1:
            raise ValueError(f"invalid {key}: expected a probability")
    for key in FLAGS.intersection(a):
        if type(a[key]) is not bool:
            raise ValueError(f"{key} must be boolean")

    def count(k):
        return _number(a[k], k, minimum=1, integer=True)

    world, tp, ep, etp = map(
        count,
        [
            "world_size",
            "tensor_model_parallel_size",
            "expert_model_parallel_size",
            "expert_tensor_parallel_size",
        ],
    )
    layers, seq, mbs, gbs = map(
        count,
        ["num_layers", "seq_length", "micro_batch_size", "global_batch_size"],
    )
    for name in (
        "hidden_size",
        "padded_vocab_size",
        "num_attention_heads",
        "kv_channels",
        "num_query_groups",
    ):
        count(name)
    if (
        count("context_parallel_size") != 1
        or count("pipeline_model_parallel_size") != 1
        or a.get("moe_layer_freq", 1) != 1
        or not a["bf16"]
        or a.get("mtp_num_layers")
        or a.get("moe_router_padding_for_quantization")
        or a.get("fp8")
        or a.get("moe_expert_capacity_factor") is not None
        or a.get("moe_pad_expert_input_to_capacity")
        or a.get("moe_token_dispatcher_type", "alltoall") != "alltoall"
    ):
        raise UnsupportedLayout("requires BF16 dropless alltoall MoE, every layer, PP=CP=1, no MTP")
    if (
        world % tp
        or world % (ep * etp)
        or (mbs * seq) % tp
        or (tp > 1 and not a["sequence_parallel"])
        or a["padded_vocab_size"] % tp
    ):
        raise ValueError("inconsistent TP, EP, ETP, SP or vocabulary partition")
    heads, kv = a["num_attention_heads"], a["num_query_groups"]
    if heads % tp or heads % kv or (tp % kv and kv % tp):
        raise ValueError("incompatible attention heads, groups and TP")
    if a.get("experimental_attention_variant") == "gated_delta_net":
        for name in (
            "linear_key_head_dim",
            "linear_value_head_dim",
            "linear_num_key_heads",
            "linear_num_value_heads",
        ):
            count(name)
        if a["linear_num_key_heads"] % tp or a["linear_num_value_heads"] % tp:
            raise ValueError("incompatible linear attention heads and TP")
    dp = world // tp
    if count("data_parallel_size") != dp or gbs % (dp * mbs):
        raise ValueError("require DP=world/TP and integer microbatch count")
    ga = gbs // (dp * mbs)
    gran = a.get("recompute_granularity")
    replay_layers = 0
    if gran == "full":
        method, segment = a["recompute_method"], count("recompute_num_layers")
        if (
            method not in ("uniform", "block")
            or segment > layers
            or (method == "uniform" and layers % segment)
        ):
            raise ValueError("invalid checkpoint segment or block")
        replay_layers = layers if method == "uniform" else segment
    elif gran is not None and not (
        gran == "selective" and a.get("recompute_modules") == ["moe_act"]
    ):
        raise ValueError("only full uniform/block and selective moe_act supported")
    return ga, mbs * seq, replay_layers


def estimate(
    args,
    hardware,
    *,
    flagscale_root=None,
    bf16_rs=False,
    hierarchical=False,
    loss_chunk_size=None,
):
    """Estimate one update from layout, implementation and hardware rates only."""
    a = dict(args)
    ga, n, replay_layers = _layout(a)
    world, tp = a["world_size"], a["tensor_model_parallel_size"]
    ep, etp = a["expert_model_parallel_size"], a["expert_tensor_parallel_size"]
    dp, edp, local = a["data_parallel_size"], world // (ep * etp), n // tp
    layers, h = a["num_layers"], a["hidden_size"]
    experts, k, width = a["num_experts"], a["moe_router_topk"], a["moe_ffn_hidden_size"]
    selective = a.get("recompute_granularity") == "selective"

    node = _number(hardware["devices_per_node"], "devices_per_node", minimum=1, integer=True)
    if world % node or node % tp or node % etp or (node % (etp * ep) and (etp * ep) % node):
        raise ValueError("expected contiguous node-aligned TP/ETP and nested EP domains")
    if type(hierarchical) is not bool or type(bf16_rs) is not bool:
        raise ValueError("hierarchical and bf16_rs must be booleans")
    if hierarchical and (world != 2 * node or ep != world or tp != 1):
        raise ValueError("pair exchange assumes two nodes, TP=ETP=1, EP=world")
    loss = loss_storage(a, loss_chunk_size)
    for key in ("tflops", "hbm_gbps", "intra_gbps", "inter_gbps"):
        if not _number(hardware[key], key):
            raise ValueError(f"zero {key}")

    def latency(key):
        return _number(hardware.get(key, 0), key) / 1000

    intra, inter, hbm = [hardware[key] * 1e6 for key in ("intra_gbps", "inter_gbps", "hbm_gbps")]
    local_peers = min(node // etp, ep)
    remote = 1 - local_peers / ep
    pbytes = {None: 2, "bf16": 2, "fp32": 4, "fp64": 8}.get(a.get("moe_router_dtype"))
    if not pbytes:
        raise ValueError("unknown moe_router_dtype")

    def routed(replay):
        return gtp.expert(
            tokens=local,
            hidden=h,
            intermediate=width,
            experts=experts,
            topk=k,
            ep=ep,
            etp=etp,
            swiglu=a["swiglu"],
            replay=replay,
            prob_bytes=pbytes,
            y_bytes=2 if bf16_rs else pbytes,
        )

    e, r = routed(0), routed(1)

    def total(*keys):
        return ga * sum((layers - replay_layers) * e[key] + replay_layers * r[key] for key in keys)

    passes = ga * (2 * layers + replay_layers)
    matmuls = ga * (3 * layers + replay_layers)
    attn_params, attn_fwd = _attention(a, n, tp)
    shared = a.get("moe_shared_expert_intermediate_size")
    shared_params = 0
    if shared:
        shared_params = (
            gtp.dense(
                tokens=n,
                hidden=h,
                intermediate=shared,
                tp=tp,
                sp=a["sequence_parallel"],
                swiglu=a["swiglu"],
            )["weight_bytes"]
            / 2
        )
    vocab_params = h * a["padded_vocab_size"] / tp
    dense_params = (
        attn_params
        + layers * (shared_params + h * experts)
        + vocab_params * (1 + a["untie_embeddings_and_output_weights"])
    )
    # Partial block recompute uses the average across attention layer types.
    dense_flops = (
        attn_fwd / layers + 2 * (n * shared_params + local * h * experts)
    ) * matmuls + 6 * n * vocab_params * ga
    # AG/RS in attention & shared MLP count one extra gather for wgrad under SP.
    tp_bytes = (2 * passes + layers * ga) * (1 + bool(shared)) * 2 * local * h * (tp - 1)
    etp_bytes = total("etp_ag_bytes", "etp_rs_bytes", "etp_prob_bytes")
    payload = total("ep_dispatch_bytes", "ep_combine_bytes", "ep_prob_bytes")
    local_bytes = payload * (1 - remote) * (1 - 1 / local_peers)
    remote_bytes = payload * remote
    if hierarchical:
        # Pairwise exchange before expanding routes, then node-local dispatch.
        remote_bytes = local * (
            passes * (4 * h + pbytes * experts) + (passes - layers * ga) * experts
        )
        local_bytes = payload * (1 - 1 / node)
    distributed = a["use_distributed_optimizer"]
    grad_width = 2 if a.get("grad_reduce_in_bf16") else 4
    dp_width = 2 + grad_width if distributed else 2 * grad_width
    dp_bytes = dp_width * (
        dense_params * (1 - 1 / dp) + layers * e["weight_bytes"] / 2 * (1 - 1 / edp)
    )
    # Coarse per-operation launch and memory-traffic proxies.
    gemms = 2 * matmuls * (1 if a["moe_grouped_gemm"] else e["local_experts"])
    chunks = ep * etp * e["local_experts"] if e["local_experts"] > 1 else 1
    sort_parts = 1 if a["moe_permute_fusion"] else chunks
    route_bytes = pbytes * local * experts * (2 if a["moe_router_fusion"] else 4)
    expert_flops = total("flops")
    expert_io = matmuls * (
        2 * e["input_bytes"] + 2 * (1 + int(a["swiglu"])) * e["activation_bytes"] + e["view_bytes"]
    )
    # Extra softmax forward in chunked backward. BF16 -> FP32, max and sum,
    # plus three in-place FP32 passes (subtract, exponentiate, normalize).
    replay_io = (6 + 2 * 4 + 3 * 8) * ga * n * a["padded_vocab_size"] // tp
    times = dict(
        dense=dense_flops / (hardware["tflops"] * 1e9),
        experts=max(expert_flops / (hardware["tflops"] * 1e9), expert_io / hbm)
        + gemms * latency("launch_us"),
        permutation=passes * (4 * e["input_bytes"] / hbm + 2 * sort_parts * latency("chunk_us")),
        routing=passes * route_bytes / hbm,
        selective=ga * layers * 4 * e["activation_bytes"] / hbm if selective else 0,
        loss_replay=replay_io / hbm if loss_chunk_size is not None else 0,
        tp=tp_bytes / intra,
        etp=etp_bytes / intra,
        dispatch=local_bytes / intra + remote_bytes / inter,
        dp=dp_bytes / (inter if world > node else intra),
        optimizer=(
            dense_params / (dp if distributed else 1)
            + layers * e["weight_bytes"] / 2 / (edp if distributed else 1)
        )
        * 28
        / hbm,
    )
    startup = latency("collective_us")
    times["tp"] += startup * (2 * passes + layers * ga) * (1 + bool(shared)) * (tp > 1)
    times["etp"] += startup * 3 * passes * (etp > 1)
    times["dispatch"] += startup * 3 * passes * (ep > 1)
    if hierarchical:
        times["dispatch"] += startup * (4 * passes - layers * ga)
    memory = _memory(a, flagscale_root, e, dense_params, edp, replay_layers, selective, loss)
    if a.get("cross_entropy_loss_fusion") is False:
        memory["loss_storage"] = loss
    return dict(
        step_ms=sum(times.values()),
        time_ms=times,
        memory=memory,
        bytes_per_step=dict(
            tp=tp_bytes, etp=etp_bytes, ep_local=local_bytes, ep_remote=remote_bytes, dp=dp_bytes
        ),
        microbatches=ga,
        expert_flops=expert_flops,
        dense_flops=dense_flops,
        expert_fc1=e["fc1_shape"],
        expert_fc2=e["fc2_shape"],
        expert_calls=gemms,
        assumed_remote_share=None if hierarchical else remote,
        model="PP1 MoE, mean routing, contiguous ranks, serial communication",
        memory_basis="FlagScale + phase envelope"
        if flagscale_root
        else "analytical fallback, no FlagScale",
    )


def _inter_break_even(base, row, rate):
    """Vary only effective inter-node GB/s in the serial multi-node formula."""
    # Both dispatch and DP use this link. Startup latency stays fixed.
    a, b = base["bytes_per_step"], row["bytes_per_step"]
    delta = (b["ep_remote"] - a["ep_remote"]) + (b["dp"] - a["dp"])
    fixed = row["delta_ms"] - delta / (rate * 1e6)
    # Subtracting two totals at a low link rate may leave a rounding residual.
    if abs(fixed) <= math.ulp(row["step_ms"]) + math.ulp(base["step_ms"]):
        return None
    tie = -(delta / 1e6) / fixed
    if not math.isfinite(tie) or tie <= 0:
        return None
    return dict(
        gbps=tie,
        candidate_faster="above" if delta > 0 else "below",
        delta_link_bytes=delta,
        delta_fixed_ms=fixed,
    )


def _screen(rows, excluded, capacity_bytes):
    def dominates(a, b):
        return (
            a["step_ms"] <= b["step_ms"]
            and a["peak_bytes"] <= b["peak_bytes"]
            and (a["step_ms"] < b["step_ms"] or a["peak_bytes"] < b["peak_bytes"])
        )

    order = sorted(rows, key=lambda name: rows[name]["step_ms"])
    return dict(
        by_step_ms=order,
        time_memory_frontier=[
            name
            for name in order
            if not any(dominates(other, rows[name]) for other in rows.values())
        ],
        capacity_bytes=capacity_bytes,
        over_estimated_capacity=(
            [name for name in order if rows[name]["peak_bytes"] > capacity_bytes]
            if capacity_bytes is not None
            else None
        ),
        not_comparable=excluded,
        scope="Formula estimates only, ties preserved. Over-capacity is a risk, not an OOM verdict.",
    )


def compare(
    request, *, table=None, flagscale_root=None, keep_unsupported=False, capacity_bytes=None
):
    """Evaluate independent absolute estimates. The first row is just the delta reference."""
    if not isinstance(request, dict) or request.keys() - {
        "hardware",
        "args",
        "variants",
        "details",
    }:
        raise ValueError("cost expects hardware, args or a log, optional variants and details")
    if capacity_bytes is not None:
        _number(capacity_bytes, "capacity_bytes", minimum=1, integer=True)
    hw = request.get("hardware")
    fields = hw.keys() if isinstance(hw, dict) else set()
    missing = HARDWARE_REQUIRED - fields
    extra = fields - HARDWARE_REQUIRED - HARDWARE_LATENCIES
    if missing or extra:
        raise ValueError(
            f"hardware missing {sorted(missing)}, unknown {sorted(extra, key=str)}. "
            "Use effective per-device TFLOP/s and GB/s, optional launch_us, chunk_us, collective_us. "
            "Label assumed rates separately from measurements."
        )

    def settings(item):
        change = item.get("args", {})
        if not isinstance(change, dict):
            raise ValueError("args must be an object of typed Megatron settings")
        if unknown := change.keys() - FIELDS:
            raise ValueError(f"unsupported cost inputs: {sorted(unknown)}")
        return change

    base = arguments(table) if table is not None else {}
    base.update(settings(request))
    variants = request.get("variants", {"reference": {}})
    if not isinstance(variants, dict) or not variants:
        raise ValueError("variants must map labels to settings")
    rows = {}
    reference = None
    excluded = {}

    def evaluate(label, variant, reference):
        if not isinstance(variant, dict) or variant.keys() - {"args", "options"}:
            raise ValueError("each variant may contain args and options")
        config = base | settings(variant)
        if reference is not None:
            for key in sorted(WORKLOAD):
                if config.get(key) != reference.get(key):
                    raise ValueError(f"cannot compare different {key}")
        options = variant.get("options", {})
        if not isinstance(options, dict):
            raise ValueError("options must be an object")
        if unknown := options.keys() - {"bf16_rs", "hierarchical", "loss_chunk_size"}:
            raise ValueError(f"{label} unsupported variant options: {sorted(unknown)}")
        try:
            result = estimate(config, hw, flagscale_root=flagscale_root, **options)
        except KeyError as exc:
            raise ValueError(f"{label} missing cost input {exc}") from exc
        return config, result

    for label, variant in variants.items():
        try:
            config, result = evaluate(label, variant, reference)
        except (ValueError, TypeError, ArithmeticError) as exc:
            if not keep_unsupported or reference is None:
                raise
            excluded[label] = str(exc)
            continue
        ms, peak = result["step_ms"], result["memory"]["peak_bytes"]
        if reference is None:
            reference, ref_ms, ref_peak = config, ms, peak
            ref_times = result["time_ms"]
        row = dict(
            step_ms=ms,
            peak_bytes=peak,
            delta_ms=ms - ref_ms,
            delta_bytes=peak - ref_peak,
            peak_phase=result["memory"]["peak_phase"],
            microbatches=result["microbatches"],
            expert_fc1=result["expert_fc1"],
            bytes_per_step=result["bytes_per_step"],
        )
        if config.get("overlap_grad_reduce") or config.get("overlap_param_gather"):
            row["note"] = "DP overlap enabled. Formula assumes serial DP."
        if "loss_storage" in result["memory"]:
            row["loss_storage"] = result["memory"]["loss_storage"]
        if config.get("chunked_cross_entropy"):
            row["chunked_ce_flag"] = dict(
                configured_size=config.get("cross_entropy_chunk_size"),
                scope="Flag only. Verify the executed path. Only options.loss_chunk_size models chunks.",
            )
        if "variants" in request:
            row["delta_time_ms"] = {
                key: value - ref_times[key]
                for key, value in result["time_ms"].items()
                if value != ref_times[key]
            }
            if rows and config["world_size"] > hw["devices_per_node"]:
                first = next(iter(rows.values()))
                if tie := _inter_break_even(first, row, hw["inter_gbps"]):
                    row["inter_break_even"] = tie
        if capacity_bytes is not None:
            row["headroom_bytes"] = capacity_bytes - peak
        if request.get("details"):
            row.update(result)
        rows[label] = row
    return dict(
        reference=next(iter(rows)),
        dropout_rates={key: reference.get(key) for key in DROPOUT_RATES},
        rows=rows,
        **(
            {"screen": _screen(rows, excluded, capacity_bytes)}
            if "variants" in request or capacity_bytes is not None
            else {}
        ),
        hardware=hw,
        memory_basis=result["memory_basis"],
        formula=result["memory"]["flagscale"]["provenance"]["sha256"] if flagscale_root else None,
        limitations=[
            "Estimates only. PP1, mean expert load and contiguous rank placement.",
            "Dropout rates are comparison constraints, not priced kernels. Null means unknown.",
            "Rates are inputs. No inferred overlap, contention or allocator headroom.",
            "Linear attention recurrence and base loss kernels unpriced. Chunked CE includes replay.",
            "Phase envelope, not a capacity guarantee. No timing or semantic validation.",
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flagscale-root", default=os.getenv("FLAGSCALE_SOURCE_ROOT"))
    opts = parser.parse_args()
    try:
        print(
            json.dumps(
                compare(json.load(sys.stdin), flagscale_root=opts.flagscale_root), allow_nan=False
            )
        )
    except (KeyError, TypeError, AttributeError, ValueError, OSError) as exc:
        parser.error(str(exc))
