"""Exercise the standalone estimator without installing Megatron or FlagScale."""

import hashlib
import os
import runpy
from pathlib import Path

import pytest

BACKEND = (
    Path(__file__).resolve().parents[1]
    / "flagscale_agent/skills/training-rsi/scripts/prediction/flagscale_memory.py"
)
ARGS = {"global_batch_size": 32, "data_parallel_size": 8, "micro_batch_size": 1, "hidden_size": 4}
FORMULAS = b"""
import os

def compute_weight_and_optimizer_memory(args):
    assert 'irrelevant' not in vars(args)
    args.num_query_groups = args.hidden_size
    return args.hidden_size * 2

def compute_activation_memory(args, num_microbatches):
    return args.num_query_groups * num_microbatches + int(os.getenv("NVTE_FLASH_ATTN", "1"))
"""


@pytest.fixture
def backend(monkeypatch, tmp_path):
    f = runpy.run_path(str(BACKEND))
    path = tmp_path / f["_SOURCE"]
    path.parent.mkdir(parents=True)
    path.write_bytes(FORMULAS)
    monkeypatch.setitem(f["_VERIFIED"], hashlib.sha256(FORMULAS).hexdigest(), "test")
    monkeypatch.setenv("NVTE_FLASH_ATTN", "0")
    monkeypatch.delenv("NVTE_FUSED_ATTN", raising=False)
    return f["estimate"], path


def test_formula_fields_batching_units_and_provenance(backend, tmp_path):
    estimate, _ = backend
    args = dict(ARGS, irrelevant="never evaluated", num_query_groups=2)
    result = estimate(args, flagscale_root=tmp_path)
    assert args["num_query_groups"] == 2
    assert result["static_bytes"] == 8
    assert result["activation_bytes"] == 16
    assert result["total_bytes"] == 24
    source = result["provenance"]
    assert source["sha256"] == hashlib.sha256(FORMULAS).hexdigest()
    assert source["formula_revision"] == "test"
    assert source["num_microbatches"] == 4
    assert source["nvte"] == {"NVTE_FLASH_ATTN": "0", "NVTE_FUSED_ATTN": "1"}
    assert result["limitations"]


def test_unverified_source_is_never_executed(backend, tmp_path):
    estimate, path = backend
    estimate(ARGS, flagscale_root=tmp_path)
    path.write_bytes(b"raise AssertionError('untrusted source executed')")
    with pytest.raises(ValueError, match="unverified FlagScale"):
        estimate(ARGS, flagscale_root=tmp_path)
    path.unlink()
    with pytest.raises(ValueError, match="missing FlagScale"):
        estimate(ARGS, flagscale_root=tmp_path)


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"global_batch_size": 33}, "divisible"),
        ({"micro_batch_size": 0}, "micro_batch_size"),
        ({"data_parallel_size": True}, "data_parallel_size"),
        ({"swiglu": "False"}, "swiglu"),
        ({"moe_layer_freq": "[0, 1] * 20"}, "moe_layer_freq"),
        ({"num_layers": 2, "moe_layer_freq": [1, 2]}, "moe_layer_freq"),
        ({"recompute_method": "other"}, "recompute_method"),
    ],
)
def test_invalid_typed_arguments(backend, tmp_path, changes, message):
    estimate, _ = backend
    with pytest.raises(ValueError, match=message):
        estimate(dict(ARGS, **changes), flagscale_root=tmp_path)


def test_missing_required_argument_is_named(backend, tmp_path):
    estimate, _ = backend
    args = ARGS.copy()
    del args["hidden_size"]
    with pytest.raises(ValueError, match="hidden_size"):
        estimate(args, flagscale_root=tmp_path)


@pytest.mark.skipif(not os.getenv("FLAGSCALE_SOURCE_ROOT"), reason="optional FlagScale checkout")
def test_reference_shard_and_recompute_boundary_delta(monkeypatch):
    """Check the HLE TP2 reference against the original, unmodified formulas."""
    for key in ("NVTE_FLASH_ATTN", "NVTE_FUSED_ATTN"):
        monkeypatch.setenv(key, "1")
    estimate = runpy.run_path(str(BACKEND))["estimate"]
    root = os.environ["FLAGSCALE_SOURCE_ROOT"]
    args = dict(
        ARGS,
        hidden_size=2048,
        world_size=16,
        pipeline_model_parallel_size=1,
        virtual_pipeline_model_parallel_size=None,
        tensor_model_parallel_size=2,
        context_parallel_size=1,
        expert_model_parallel_size=8,
        expert_tensor_parallel_size=2,
        sequence_parallel=True,
        seq_length=8192,
        num_layers=40,
        num_attention_heads=16,
        num_query_groups=2,
        group_query_attention=True,
        multi_latent_attention=False,
        qk_layernorm=True,
        qk_layernorm_hidden_dim=False,
        kv_channels=256,
        padded_vocab_size=248320,
        mtp_num_layers=None,
        ffn_hidden_size=5440,
        num_experts=256,
        moe_layer_freq=1,
        moe_ffn_hidden_size=512,
        moe_router_topk=8,
        moe_shared_expert_intermediate_size=512,
        swiglu=True,
        untie_embeddings_and_output_weights=True,
        use_distributed_optimizer=True,
        recompute_granularity="full",
        recompute_method="uniform",
        recompute_num_layers=40,
    )
    base = estimate(args, flagscale_root=root)
    split = estimate(dict(args, recompute_num_layers=4), flagscale_root=root)
    assert base["static_bytes"] == split["static_bytes"] == 43435975680
    assert base["activation_bytes"] == 8254455808
    assert split["total_bytes"] - base["total_bytes"] == 288 * 2**20
