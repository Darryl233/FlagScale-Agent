"""Formula bounds before a proposal and a common-workload screen after it.

All rates supplied to GTP functions are per device, in FLOP/s and bytes/s.
No assumed hardware speeds, learned corrections, or submission policy.
"""

import inspect
import math
import runpy
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

if __package__:
    model = import_module(".cost_model", __package__)
else:
    model = SimpleNamespace(
        **runpy.run_path(str(Path(__file__).resolve().with_name("cost_model.py")))
    )
gtp = model.gtp
SOLVERS = {
    name: getattr(gtp, name)
    for name in (
        "expert_storage",
        "optimal_tp",
        "optimal_etp",
        "overlap_ratio",
        "min_overlap_rows",
        "min_overlap_bandwidth",
        "max_overlap_shards",
        "min_mbs_for_rows",
        "min_ep_for_rows",
        "min_mbs_for_weight_transfer",
        "shard_rows",
        "min_shards_for_memory",
        "prefetch_bounds",
    )
}


def _solve_one(name, kwargs):
    solver = SOLVERS[name]
    signature = inspect.signature(solver)
    try:
        signature.bind(**kwargs)
    except TypeError as exc:
        hint = " layouts 为 {名称: {ep: 整数, etp: 整数}}。" if name == "expert_storage" else ""
        raise ValueError(f"queries.{name}{signature}: {exc}.{hint}") from exc
    value = solver(**kwargs)
    return "unbounded" if value == math.inf else value


def solve(queries):
    """Named independent questions. Keep exact ties, no-solution and infinity distinct."""

    def usage():
        return (
            "queries 的键是函数名，可用 "
            + ", ".join(SOLVERS)
            + "。同一函数的多个条件放在 queries.函数名.cases，每个名称对应一套完整参数"
            + '。布局名称放在 queries.expert_storage.layouts 中，如 {"名称":{"ep":整数,"etp":整数}}。'
        )

    if not isinstance(queries, dict) or not queries:
        raise ValueError(
            "queries expects a nonempty map of GTP functions to keyword arguments. " + usage()
        )
    result = {}
    for name, kwargs in queries.items():
        if name not in SOLVERS:
            raise ValueError(f"expected a GTP formula with named arguments: {name}. " + usage())
        if not isinstance(kwargs, dict) or "cases" not in kwargs:
            result[name] = _solve_one(name, kwargs)
            continue
        cases = kwargs["cases"]
        if set(kwargs) != {"cases"} or not isinstance(cases, dict) or not cases:
            raise ValueError(f"queries.{name} expects only cases with named, independent inputs")
        answers, errors = {}, {}
        for label, params in cases.items():
            if not isinstance(label, str) or not label.strip():
                raise ValueError(f"queries.{name}.cases requires nonempty names")
            try:
                answers[label] = _solve_one(name, params)
            except (ValueError, TypeError, ArithmeticError) as exc:
                # A rejected input is distinct from a valid no-solution answer (None).
                errors[label] = str(exc)
        if not answers:
            raise ValueError(f"queries.{name}.cases: no valid inputs: {errors}")
        result[name] = {"cases": answers, **({"errors": errors} if errors else {})}
    return result


def layout_bounds(args, *, tflops=None, weight_gbps=None, activation_gbps=None, target_rows=None):
    """Fixed EP, no change to expert replicas. Model ETP vs hypothetical weight shards.

    Compare total AG/RS payloads at the same microbatch count. For partial replay
    count original and replayed layers separately. Do not equate EP with EGTP.
    """
    ga, positions, replayed = model._layout(args)
    tp, group = args["tensor_model_parallel_size"], args["expert_tensor_parallel_size"]
    ep, layers = args["expert_model_parallel_size"], args["num_layers"]
    mbs = args["micro_batch_size"]
    pbytes = {None: 2, "bf16": 2, "fp32": 4, "fp64": 8}.get(args.get("moe_router_dtype"))
    if not pbytes or args["seq_length"] % tp:
        raise ValueError("require known router precision and whole local positions per sample")
    for key, rate in (
        ("tflops", tflops),
        ("weight_gbps", weight_gbps),
        ("activation_gbps", activation_gbps),
    ):
        if rate is not None and not model._number(rate, key):
            raise ValueError(f"zero {key}")
    fixed = dict(experts=args["num_experts"], topk=args["moe_router_topk"], ep=ep)
    base = dict(
        **fixed,
        tokens=positions // tp,
        hidden=args["hidden_size"],
        intermediate=args["moe_ffn_hidden_size"],
        swiglu=args["swiglu"],
        y_bytes=pbytes,
        prob_bytes=pbytes,
    )

    # gtp.expert returns communication for one layer of one microbatch.
    def split(t):
        r = group // t
        normal = gtp.expert(**base, etp=t, egtp=r)
        extra = gtp.expert(**base, etp=t, egtp=r, replay=1) if replayed else {}

        def volume(*keys):
            return ga * sum(
                (layers - replayed) * normal[k] + replayed * extra.get(k, 0) for k in keys
            )

        return dict(
            etp=t,
            egtp=r,
            mean_rows=normal["rows_per_expert"],
            activation_bytes=volume("etp_ag_bytes", "etp_rs_bytes", "etp_prob_bytes"),
            weight_grad_bytes=volume("weight_ag_bytes", "grad_rs_bytes"),
            extra_view_bytes_per_layer=normal["view_bytes"] - normal["weight_bytes"],
        )

    original = split(group)
    # Holding expert TP fixed, the mean number of expert rows grows linearly
    # with either MBS or EP. Report independent envelope endpoints, not a
    # joint layout. These bounds remain useful even when ETP is already one.
    ep_max = math.gcd(fixed["experts"], args["world_size"] // group)
    rows = original["mean_rows"]
    envelope = dict(
        max_mbs=ga * mbs,
        rows_at_max_mbs=rows * ga,
        max_ep=ep_max,
        rows_at_max_ep=rows * ep_max / ep,
    )
    if target_rows is not None:
        envelope.update(
            target=target_rows,
            min_mbs_at_fixed_ep=gtp.min_mbs_for_rows(
                **fixed,
                etp=group,
                rows=target_rows,
                batch_per_replica=ga * mbs,
                tokens_per_sample=args["seq_length"] // tp,
            ),
            min_ep_at_fixed_mbs=gtp.min_ep_for_rows(
                experts=fixed["experts"],
                topk=fixed["topk"],
                etp=group,
                rows=target_rows,
                tokens=base["tokens"],
                expert_ranks=args["world_size"],
            ),
        )
    options = []
    for t in gtp._divisors(math.gcd(group, base["intermediate"])):
        if t == group:
            continue
        alt = split(t)
        saved = original["activation_bytes"] - alt["activation_bytes"]
        # W/Bw < saved/Bx. Equal bandwidth ratios tie, not a strict improvement.
        alt["need_weight_over_activation_bw_gt"] = alt["weight_grad_bytes"] / saved
        if weight_gbps is not None and activation_gbps is not None:
            alt["traffic_min_mbs"] = gtp.min_mbs_for_weight_transfer(
                batch_per_replica=ga * mbs,
                activation_bytes_per_step=saved,
                weight_bytes_per_microbatch=alt["weight_grad_bytes"] // ga,
                activation_bw=activation_gbps * 1e9,
                weight_bw=weight_gbps * 1e9,
            )
        if tflops is not None:
            rates = dict(shards=group // t, flops_per_s=tflops * 1e12)
            alt["one_ag_min_GBps"] = gtp.min_overlap_bandwidth(rows=alt["mean_rows"], **rates) / 1e9
            if weight_gbps is not None:
                rows = gtp.min_overlap_rows(bytes_per_s=weight_gbps * 1e9, **rates)
                alt["one_ag_min_mbs"] = gtp.min_mbs_for_rows(
                    **fixed,
                    etp=t,
                    rows=rows,
                    batch_per_replica=ga * mbs,
                    tokens_per_sample=args["seq_length"] // tp,
                )
        options.append(alt)
    # EP counts experts, ETP partitions each matrix, and expert DP defines
    # replicas. Report only the routed BF16 weights, never a training peak.
    local = gtp.expert_storage(
        experts=fixed["experts"],
        hidden=args["hidden_size"],
        intermediate=args["moe_ffn_hidden_size"],
        swiglu=args["swiglu"],
        local_layers=layers,
        expert_ranks=args["world_size"],
        weight_bytes=2,
        layouts={"printed": dict(ep=ep, etp=group)},
    )["rows"]["printed"]
    result = dict(
        routed_experts_per_rank=dict(
            experts_per_layer=local["experts_per_layer"],
            expert_dp=local["expert_dp"],
            parameters=local["parameters"],
            bf16_weights_bytes=local["component_bytes"]["weights"],
        ),
        fixed_ep=ep,
        tp=tp,
        mbs=mbs,
        microbatches=ga,
        current=original,
        row_bounds=envelope,
        hypothetical=options,
        scope="Mean expert rows vary MBS or EP independently at fixed ETP. "
        "Traffic per rank/update compares ETP vs EGTP at fixed EP. Balanced routing. "
        "Check implementation, overlap, effective rates and live memory separately.",
    )
    if args.get("cross_entropy_loss_fusion") is False:
        # Full BF16 logits + FP32 tensor vs full BF16 logits/grad + one FP32 chunk.
        # 4 * seq + 4 * chunk < 6 * seq, strictly. No claim about the global peak.
        result["loss_chunk_bound"] = dict(
            whole_fp32_bytes=model.loss_storage(args)["fp32_tensor_bytes"],
            max_chunk_for_lower_loss_storage=(args["seq_length"] - 1) // 2 or None,
            scope="Unfused CE, full BF16 projection and gradient, FP32 chunk replay. "
            "Check implementation and other live tensors before inferring peak savings.",
        )
    if activation_gbps is not None and weight_gbps is not None:
        if replayed in (0, layers):
            result["min_traffic_time_etp"] = list(
                gtp.optimal_etp(
                    **base,
                    group_size=group,
                    activation_bw=activation_gbps * 1e9,
                    weight_bw=weight_gbps * 1e9,
                    replay=int(bool(replayed)),
                )
            )
        else:
            result["min_traffic_time_etp"] = _minimum(
                original, options, activation_gbps, weight_gbps
            )
    return result


def _minimum(original, options, activation_gbps, weight_gbps):
    def cost(x):
        return x["activation_bytes"] / gtp._exact(activation_gbps) + x[
            "weight_grad_bytes"
        ] / gtp._exact(weight_gbps)

    costs = {x["etp"]: cost(x) for x in [original, *options]}
    return [t for t, c in costs.items() if c == min(costs.values())]


def check_inputs(request, variant, printed):
    """Compare one explicit hypothesis with printed parameters, without rerunning formulas."""
    if not isinstance(request, dict) or not isinstance(printed, dict):
        raise ValueError("expected a cost request and a printed argument table")
    variants = request.get("variants", {"reference": {}})
    if not isinstance(variants, dict) or not isinstance(variant, str) or variant not in variants:
        raise ValueError("name an exact variant from the cost request")
    item = variants[variant]
    if not isinstance(item, dict) or item.keys() - {"args", "options"}:
        raise ValueError(
            "need resolved variant inputs; use the registered study for printed variants"
        )
    base, overrides, options = (
        request.get("args", {}),
        item.get("args", {}),
        item.get("options", {}),
    )
    if not all(isinstance(v, dict) for v in (base, overrides, options)):
        raise ValueError("args and options must be objects")
    expected = base | overrides
    if not expected or expected.keys() - model.FIELDS:
        raise ValueError("supply the resolved, supported cost arguments for this variant")
    actual = {k: printed[k] for k in model.FIELDS.intersection(printed)}
    common = expected.keys() & actual.keys()
    differences = {
        k: dict(expected=expected[k], printed=actual[k])
        for k in sorted(common)
        if expected[k] != actual[k] or type(expected[k]) is not type(actual[k])
    }
    return dict(
        variant=variant,
        compared=len(common),
        differences=differences,
        workload_differences=sorted(model.WORKLOAD.intersection(differences)),
        not_printed=sorted(expected.keys() - actual.keys()),
        not_specified=sorted(actual.keys() - expected.keys()),
        unchecked_options=sorted(options),
        scope="仅比较指定方案与打印的模型输入。缺失字段不推断默认值。"
        "参数相同也不能证明实现、执行路径、速率假设、训练语义或性能一致。",
    )


def screen(request, *, flagscale_root=None, capacity_bytes=None):
    """Order supported rows by estimated time; also retain trade-offs and exclusions."""
    if not request.get("variants"):
        raise ValueError("screen needs named variants, reference first")
    return model.compare(
        request, flagscale_root=flagscale_root, keep_unsupported=True, capacity_bytes=capacity_bytes
    )


def common_args(tables):
    """Reject ambiguous combinations instead of picking a convenient rank."""
    settings = [model.arguments(t) for t in tables.values() if t.starts or t.ends]
    if not settings or not settings[0]:
        raise ValueError("no Megatron cost inputs found")
    if any(x != settings[0] for x in settings[1:]):
        raise ValueError("Megatron endpoints disagree on model inputs")
    return settings[0]


def automatic(tables, *, include_partition=False):
    """Small observation-driven hint; the scoring path must survive unsupported layouts."""
    try:
        view = layout_bounds(common_args(tables))
        # The original subset is also part of the immutable measurement record.
        # Enrich only live diagnostics without changing the measurement format.
        return {
            **(
                {"routed_experts_per_rank": view["routed_experts_per_rank"]}
                if include_partition
                else {}
            ),
            "ep": view["fixed_ep"],
            "etp": view["current"]["etp"],
            "mean_rows": view["current"]["mean_rows"],
            "row_bounds": view["row_bounds"],
            "min_Bw_over_Bx_exclusive": {
                f"etp{x['etp']}_egtp{x['egtp']}": round(x["need_weight_over_activation_bw_gt"], 6)
                for x in view["hypothetical"]
            },
            "scope": "Vary MBS or EP separately for rows. Fixed EP for traffic. Balanced routing. Check feasibility.",
        }
    except (ValueError, TypeError, KeyError, ArithmeticError, RecursionError) as exc:
        return {"unavailable": str(exc)[:140]}
