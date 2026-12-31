"""Estimate static and activation bytes with the FlagScale AutoTuner formulas.

Quick start
estimate(typed_megatron_args, flagscale_root=trusted_checkout)
Pass the source checkout explicitly. Only the verified formula file is loaded.
"""

import hashlib
import math
import os
from pathlib import Path
from types import SimpleNamespace

_SOURCE = "flagscale/train/megatron/training/fs_theoretical_memory_usage.py"
# These standalone versions differ only in the license header. Never load Python
# from the job, its log, or its import path. Review new formula sources before use.
_VERIFIED = {
    "cae8b67a578eb7619dd8cc80be9c19c06af6165580155ef9bfb72a76ae4a0239": "6d775cd0",
    "e8b70430373bcebf9a929c2c3d80c6ee131644221b164742fa54c7c5cc6d9a65": "c8f60479",
}
_FLAGS = frozenset(
    """group_query_attention multi_latent_attention qk_layernorm qk_layernorm_hidden_dim
    sequence_parallel swiglu untie_embeddings_and_output_weights use_distributed_optimizer""".split()
)
_MODES = {
    "recompute_method": (None, "uniform", "block"),
    "recompute_granularity": (None, "full", "selective"),
}
FIELDS = _FLAGS.union(
    _MODES,
    """context_parallel_size data_parallel_size expert_model_parallel_size
    expert_tensor_parallel_size ffn_hidden_size global_batch_size hidden_size kv_channels
    kv_lora_rank micro_batch_size moe_ffn_hidden_size moe_layer_freq moe_router_topk
    moe_shared_expert_intermediate_size mtp_num_layers num_attention_heads num_experts
    num_layers num_query_groups padded_vocab_size pipeline_model_parallel_size q_lora_rank
    qk_head_dim qk_pos_emb_head_dim recompute_num_layers seq_length tensor_model_parallel_size
    v_head_dim virtual_pipeline_model_parallel_size world_size""".split(),
)


def _input_hint(args):
    """Describe unsupplied fields without claiming every architecture needs them."""
    missing = FIELDS.difference(args)
    groups = (
        ("bool", _FLAGS),
        ("mode", _MODES.keys()),
        ("int/list", {"moe_layer_freq"}),
        ("int", FIELDS - _FLAGS - _MODES.keys() - {"moe_layer_freq"}),
    )
    fields = [
        kind + ": " + ", ".join(sorted(missing & keys)) for kind, keys in groups if missing & keys
    ]
    if not fields:
        return ""
    return (
        "。同一布局还未提供的字段（仅按架构核对所需项） "
        + "；".join(fields)
        + "。布尔值用 true/false。仅在实参确为 None 且该字段允许时传 null，不自动补值。"
    )


class _Arguments(SimpleNamespace):
    # Only require fields actually consumed by the selected architecture.
    def __getattr__(self, name):
        raise ValueError(
            f"FlagScale memory requires Megatron argument {name}" + _input_hint(vars(self))
        )


def _arguments(args):
    if not isinstance(args, dict):
        raise ValueError("expected a dictionary of typed Megatron arguments")
    config = _Arguments()
    invalid = []
    for key in sorted(FIELDS.intersection(args)):
        value = args[key]
        if key in _FLAGS:
            valid = type(value) is bool
        elif key in _MODES:
            valid = value in _MODES[key]
        elif key == "moe_layer_freq" and isinstance(value, list):
            valid = len(value) == args.get("num_layers") and all(
                type(v) is int and v in (0, 1) for v in value
            )
        else:
            valid = value is None or (type(value) is int and value >= 0)
        if not valid:
            if key in _FLAGS:
                expected = "bool (true/false)"
            elif key in _MODES:
                expected = str(_MODES[key])
            elif key == "moe_layer_freq":
                expected = "nonnegative int, null or per-layer 0/1 list"
            else:
                expected = "nonnegative int or null"
            invalid.append(f"{key} expects {expected}")
        setattr(config, key, value)
    if invalid:
        raise ValueError(
            "invalid typed Megatron argument " + "; ".join(invalid) + _input_hint(args)
        )
    for key in ("global_batch_size", "data_parallel_size", "micro_batch_size"):
        if not getattr(config, key):
            raise ValueError(f"{key} must be positive")
    microbatches, remainder = divmod(
        config.global_batch_size, config.data_parallel_size * config.micro_batch_size
    )
    if remainder:
        raise ValueError("global_batch_size must be divisible by DP × micro_batch_size")
    return config, microbatches


def estimate(args: dict, *, flagscale_root):
    """Return the theoretical bytes on a model shard, without allocator or runtime peaks."""
    if not flagscale_root:
        raise ValueError("provide a trusted FlagScale source root")
    path = Path(flagscale_root) / _SOURCE
    if not path.is_file():
        raise ValueError(f"missing FlagScale source {_SOURCE}")
    source = path.read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    if digest not in _VERIFIED:
        raise ValueError(f"unverified FlagScale memory formula sha256={digest}")
    # Compile the exact verified buffer. Importing a path could pick up another
    # module or stale bytecode and would require the full training environment.
    formulas = {}
    exec(compile(source, _SOURCE, "exec"), formulas)
    config, microbatches = _arguments(args)
    nvte = {k: os.getenv(k, "1") for k in ("NVTE_FLASH_ATTN", "NVTE_FUSED_ATTN")}
    if not all(value in ("0", "1") for value in nvte.values()):
        raise ValueError("NVTE_FLASH_ATTN and NVTE_FUSED_ATTN must be 0 or 1")
    try:
        static = formulas["compute_weight_and_optimizer_memory"](config)
        activation = formulas["compute_activation_memory"](config, num_microbatches=microbatches)
        if any(not math.isfinite(v) or v < 0 for v in (static, activation)):
            raise ValueError("invalid FlagScale byte estimate")
    except (AssertionError, ArithmeticError, TypeError, RuntimeError, IndexError) as exc:
        raise ValueError(f"incompatible FlagScale memory arguments ({type(exc).__name__})") from exc
    static, activation = math.ceil(static), math.ceil(activation)
    return {
        "static_bytes": static,
        "activation_bytes": activation,
        "total_bytes": static + activation,
        "provenance": {
            "source": _SOURCE,
            "formula_revision": _VERIFIED[digest],
            "sha256": digest,
            "num_microbatches": microbatches,
            "nvte": nvte,
        },
        "limitations": [
            "Theoretical shard storage and first-stage activations. No per-rank peak guarantee.",
            "No explicit allocator, communication scratch, routing skew or hybrid attention costs.",
            "Uniform checkpoints count saved boundaries without the replay transient peak.",
        ],
    }
