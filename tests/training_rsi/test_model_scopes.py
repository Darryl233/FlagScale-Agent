"""Block-level assignment across templates, real Profile shapes and inventory handoffs."""

import pytest

from . import test_continuity as c
from .test_layered import flow as flow, layered as layered, profile
from flagscale_agent.react.training import survey


def test_model_units_preserve_unknown_blocks_and_collapse_only_known_variants():
    assert survey.model_units(
        [
            "Attention.QKV",
            "Attention.RoPE",
            "Attention.softmax",
            "MultiHeadAttention",
            "full_attention.output_layer",
            "GQA",
            "MLA",
            "linear_attention.gated_delta_net",
            "GDN",
            "Linear Attention",
            "Dense FFN",
            "word_embeddings",
            "CustomRouterBlock",
            "VisionHead",
        ]
    ) == [
        "Attention",
        "full_attention",
        "grouped_query_attention",
        "multi_head_latent_attention",
        "gated_delta_net",
        "linear_attention",
        "dense_ffn",
        "embedding",
        "CustomRouterBlock",
        "VisionHead",
    ]


def test_tagged_profile_preserves_labels_groups_modules_and_keeps_kernel_lanes(layered):
    records = [
        "decoder.layers.0.moe",
        "decoder.layers.0.moe.router.gating",
        "decoder.layers.2.moe.router.topk",
        "decoder.layers.1.moe.router.aux_loss",
        "decoder.layers.3.moe.token_dispatcher.alltoall",
        "decoder.layers.1.moe.token_dispatcher.permute_unpermute",
        "decoder.layers.0.moe.routed_experts.grouped_gemm",
        "decoder.layers.3.moe.shared_expert.swiglu",
    ]
    trace = survey.trace_inventory(
        dict(ph="X", cat="kernel", ts=0, dur=1, name=f"op{i}", args={"layer": label})
        for i, label in enumerate(records)
    )
    labels = [r["target"] for r in trace["subjects"] if r["axis"] == "model"]
    assert "decoder.layers.*.moe.router.topk" in labels
    capture = profile(layered, action="trace", **trace)
    c.update(layered, capture)
    lanes = [r["lane"] for r in layered.status()["investigations"]]
    assert sorted(t["target"] for t in lanes if t["axis"] == "model") == [
        "moe.experts",
        "moe.router",
        "moe.token_dispatcher",
    ]
    assert sorted(t["target"] for t in lanes if t["axis"] == "kernel") == [
        f"op{i}" for i in range(len(records))
    ]
    assert not layered.survey(ref=capture, modules=["TopKRouter", "SharedExperts"])["created"]


def test_operators_are_not_model_lanes_and_discovery_uses_bundled_template(
    layered, tmp_path, monkeypatch
):
    capture = profile(layered, rows=[dict(layer="TopK", kernel="topk", dur=11)])
    c.update(layered, capture)
    child = c.launch(layered, monkeypatch, tmp_path, index=1)
    assert child.research_layer == "model" and child.research_target is None
    prompt = layered.tools.calls[1]["goal"]
    assert "handoff.modules" in prompt and "optimizer_grad_sync" in prompt
    assert "moe.experts" in prompt and "moe.router" in prompt and "moe.token_dispatcher" in prompt
    old = c.packet(evidence_refs=[capture], modules=["GEMM", "Softmax"])
    with pytest.raises(ValueError, match="inventory_gap"):
        c.protocol.validate(child.store, child.actor, old)
    assert c.protocol.validate(child.store, child.actor, old, current=False)["modules"]
    with pytest.raises(ValueError, match="investigate"):
        layered.survey(ref=capture, modules=["GEMM"])
    modules = [
        "lm_head",
        "output_layer_loss_cross_entropy",
        "GradSync",
        "optimizer",
        "linear_and_layernorm_linear",
        "in_layer_other_checkpoint_fwd_bwd",
        "outside_layer_other",
        "OtherNewBlock",
    ]
    receipt = c.send(child, evidence_refs=[capture], modules=modules)
    c.update(layered, receipt)
    assert layered.rt.store.lookup(receipt)["data"]["handoff"]["modules"] == modules
    new = [c.launch(layered, monkeypatch, tmp_path, index=i) for i in range(3, 6)]
    assert [x.research_target for x in new] == [
        "output_projection_loss",
        "optimizer_grad_sync",
        "OtherNewBlock",
    ]
    assert len(layered.tools.calls) == 6
    assert "交叉熵" in layered.tools.calls[3]["goal"]
    assert "moe.experts" not in layered.tools.calls[3]["goal"]


def test_restore_does_not_redispatch_pre_template_lanes(layered, monkeypatch):
    capture = profile(layered, rows=[dict(layer="moe.router.topk", kernel="topk", dur=1)])
    with monkeypatch.context() as patch:
        patch.setattr(survey, "model_units", list)
        c.update(layered, capture)
    assert len(layered.tools.calls) == 3
    layered.deliver([], {}, True)
    assert not layered.survey(ref=capture, modules=["moe.router.gating"])["created"]
    assert len(layered.tools.calls) == 3
