"""CPU-only cost estimates from archived inputs. No measured outcomes enter the model."""

import json
import os
import subprocess
import sys
from importlib import import_module
from pathlib import Path

import pytest

from .test_native import call as call
from .test_runtime import rt as rt

model = import_module("flagscale_agent.skills.training-rsi.scripts.prediction.cost_model")
REPO = Path(__file__).resolve().parents[2]
EVIDENCE = REPO / "docs/training-rsi/issues-and-proposals/evidence"
GIB = 2**30
HW = dict(
    devices_per_node=8,
    tflops=200,
    inter_gbps=50,
    intra_gbps=300,
    hbm_gbps=2000,
    launch_us=3,
    chunk_us=1,
    collective_us=5,
)


def inputs(job="candC_6", group="cost"):
    fixture = json.loads((Path(__file__).parent / "fixtures" / f"hle-{group}-inputs.json").read_text())
    args = fixture["common"] | fixture["runs"][job]["args"]
    return {k: v for k, v in args.items() if k in model.FIELDS}


def test_measure_from_log_and_staged_cli_match_without_writing_a_prediction(rt, call):
    a = inputs("candF2_6")
    lines = ["--- arguments ---", "  unrelated .... private"]
    lines.extend(f"  {key} .... {value}" for key, value in a.items())
    lines.append("--- end of arguments ---")
    log = Path("args.log")
    log.write_text("\n".join(lines) + "\n")
    request = dict(hardware=HW, variants={"baseline": {}, "patch": {"options": {"bf16_rs": True}}})
    Path("cost.json").write_text(json.dumps(request))
    measured = call("measure", "cost", input="cost.json", log=str(log))
    assert measured == model.compare(dict(request, args=a))
    assert not rt.store.heads("main")
    assert "private" not in json.dumps(measured)
    staged = call("research", "stage", modules=["cost_model"], directory="search")
    assert {Path(f).name for f in staged["artifacts"]} == {
        "cost_model.py",
        "gtp.py",
        "flagscale_memory.py",
    }
    out = subprocess.check_output(
        [sys.executable, "-I", "cost_model.py"],
        cwd=staged["directory"],
        input=json.dumps(dict(request, args=a)),
        text=True,
    )
    assert json.loads(out) == measured
    log.write_text(log.read_text() * 2)
    call("measure", "cost", input="cost.json", log=str(log), error="one complete argument table")
    log.write_text(
        "--- arguments ---\n  seq_length .... __import__('os').getcwd()\n--- end of arguments ---\n"
    )
    call("measure", "cost", input="cost.json", log=str(log), error="invalid setting seq_length")


def test_native_cost_uses_configured_source_and_preserves_theory(call, monkeypatch):
    calls = []

    def estimate(args, *, flagscale_root):
        assert flagscale_root == "/trusted/checkout"
        calls.append(args["recompute_granularity"])
        activation = (8 if args["recompute_granularity"] else 32) * GIB
        return dict(
            static_bytes=40 * GIB,
            activation_bytes=activation,
            total_bytes=40 * GIB + activation,
            provenance={"sha256": "pinned"},
        )

    monkeypatch.setattr(model.fs, "estimate", estimate)
    monkeypatch.setenv("FLAGSCALE_SOURCE_ROOT", "/trusted/checkout")
    request = dict(hardware=HW, args=inputs("base6_i"), details=True)
    Path("cost.json").write_text(json.dumps(request))
    result = call("measure", "cost", input="cost.json")
    memory = result["rows"]["reference"]["memory"]
    assert calls == ["full", None]
    assert result["formula"] == "pinned"
    assert memory["flagscale"]["total_bytes"] == 48 * GIB
    assert memory["static_bytes"] == 40 * GIB
    assert memory["peak_bytes"] == max(memory["phase_bytes"].values()) > 48 * GIB


def test_selective_checkpoint_saves_one_bf16_activation_per_layer():
    f = model.estimate(inputs("candF_6"), HW)
    s = model.estimate(inputs("candF2_6"), HW)
    assert f["microbatches"] == s["microbatches"] == 4
    assert f["memory"]["fp32_loss_tensor_bytes"] == 8192 * 2 * 62080 * 4
    assert s["memory"]["selective_saved_bytes"] == 40 * 8192 * 2 * 8 * 128 * 2
    assert f["memory"]["peak_bytes"] - s["memory"]["peak_bytes"] == 1.25 * GIB
    assert s["time_ms"]["selective"] > f["time_ms"]["selective"] == 0


def test_segment_length_affects_peak_without_changing_replayed_layers():
    a = inputs("base6_i")
    long = model.estimate(a, HW)
    short = model.estimate(dict(a, recompute_num_layers=4), HW)
    assert long["memory"]["peak_phase"] == "experts"
    assert long["memory"]["peak_bytes"] > short["memory"]["peak_bytes"]
    assert long["expert_flops"] == short["expert_flops"]
    assert long["bytes_per_step"] == short["bytes_per_step"]
    block = model.estimate(dict(a, recompute_method="block", recompute_num_layers=4), HW)
    assert block["expert_flops"] / short["expert_flops"] == pytest.approx((3 * 40 + 4) / (4 * 40))


def test_layout_cohorts_keep_remote_bytes_and_change_gemm_shape():
    variants = {
        str(t): dict(args=dict(expert_tensor_parallel_size=t, expert_model_parallel_size=16 // t))
        for t in (4, 2, 1)
    }
    rows = model.compare(dict(hardware=HW, args=inputs(), variants=variants, details=True))["rows"]
    base = rows["4"]
    for t in (4, 2, 1):
        r = rows[str(t)]
        assert r["expert_flops"] == base["expert_flops"]
        assert r["expert_fc1"] == [1024, 1024 // t, 2048]
        assert r["bytes_per_step"]["ep_remote"] == base["bytes_per_step"]["ep_remote"]
        assert r["delta_ms"] == pytest.approx(r["step_ms"] - base["step_ms"])
        assert r["delta_bytes"] == r["peak_bytes"] - base["peak_bytes"]
    assert rows["1"]["bytes_per_step"]["etp"] == 0
    assert rows["2"]["bytes_per_step"]["etp"] * 3 == base["bytes_per_step"]["etp"]


def test_routing_pair_replaces_expanded_cross_node_payload():
    a = inputs("fuse01", "routing")
    b = inputs("tree01", "routing")
    original = model.estimate(a, HW)
    pair = model.estimate(b, HW, hierarchical=True)
    assert original["assumed_remote_share"] == 0.5
    assert original["bytes_per_step"]["ep_remote"] > 60 * GIB  # payload and probabilities
    assert pair["bytes_per_step"]["ep_remote"] == 17.1875 * GIB
    assert pair["time_ms"]["dispatch"] < original["time_ms"]["dispatch"]
    assert pair["expert_flops"] == original["expert_flops"]


@pytest.mark.parametrize(
    "key,value",
    [
        ("component_ms", {"experts": 120}),
        ("exposed", {"dp": 0.25}),
        ("runtime_bytes", GIB),
        ("route_peak_factor", 1.25),
        ("remote_share", 0.25),
    ],
)
def test_estimates_reject_per_variant_calibration(key, value):
    options = {key: value}
    with pytest.raises(TypeError, match=key):
        model.estimate(inputs(), HW, **options)
    with pytest.raises(ValueError, match=key):
        model.compare(dict(hardware=HW, args=inputs(), variants={"patch": {"options": options}}))


def test_hardware_reports_missing_fields_together_and_keeps_rates_explicit():
    with pytest.raises(ValueError) as error:
        model.compare(dict(hardware={"devices_per_node": 8, "typo": 0}))
    message = str(error.value)
    for key in ("tflops", "hbm_gbps", "intra_gbps", "inter_gbps", "typo", "GB/s"):
        assert key in message
    with pytest.raises(ValueError, match="devices_per_node"):
        model.compare(dict(args=inputs()))


def test_link_crossover_matches_forward_estimate_in_both_directions():
    a = inputs("base6_i")
    variants = {
        "original": {},
        "wider": dict(
            args=dict(
                tensor_model_parallel_size=1,
                data_parallel_size=16,
                sequence_parallel=False,
                expert_tensor_parallel_size=1,
                expert_model_parallel_size=16,
            )
        ),
        "same": {},
    }

    def run(rate, **hw):
        return model.compare(
            dict(args=a, hardware=dict(HW, inter_gbps=rate, **hw), variants=variants)
        )["rows"]

    rows = run(50)
    tie = rows["wider"]["inter_break_even"]
    assert tie["candidate_faster"] == "above"
    assert "inter_break_even" not in rows["same"]
    assert "inter_break_even" not in run(50, devices_per_node=16)["wider"]
    assert run(tie["gbps"])["wider"]["delta_ms"] == pytest.approx(0, abs=1e-9)
    assert run(tie["gbps"] / 2)["wider"]["delta_ms"] > 0
    assert run(tie["gbps"] * 2)["wider"]["delta_ms"] < 0
    variants = {"wider": variants["wider"], "original": {}}
    reverse = run(25)["original"]["inter_break_even"]
    assert reverse["candidate_faster"] == "below"
    assert reverse["gbps"] == pytest.approx(tie["gbps"])


def test_overlap_flags_do_not_discount_formula_time():
    a = inputs("d1A_10")
    variants = {
        "base": {"args": {"overlap_grad_reduce": False, "overlap_param_gather": False}},
        "overlap": {"args": {"overlap_grad_reduce": True, "overlap_param_gather": True}},
    }
    rows = model.compare(dict(hardware=HW, args=a, variants=variants, details=True))["rows"]
    assert rows["overlap"]["time_ms"] == rows["base"]["time_ms"]
    assert rows["overlap"]["delta_ms"] == 0
    assert "serial DP" in rows["overlap"]["note"]


def test_bf16_rs_changes_etp_payload_only():
    base = model.estimate(inputs("d1A_10"), HW)
    patch = model.estimate(inputs("d1B_10"), HW, bf16_rs=True)
    assert base["bytes_per_step"]["etp"] - patch["bytes_per_step"]["etp"] == 120 * GIB
    assert base["bytes_per_step"]["ep_remote"] == patch["bytes_per_step"]["ep_remote"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("global_batch_size", 64),
        ("linear_attention_freq", 2),
        ("moe_shared_expert_intermediate_size", 256),
    ],
)
def test_workload_drift_is_not_an_optimization(field, value):
    variants = {"base": {}, "changed": dict(args={field: value})}
    with pytest.raises(ValueError, match=field):
        model.compare(dict(args=inputs(), hardware=HW, variants=variants))


@pytest.mark.parametrize(
    "change,hw,options",
    [
        ({"data_parallel_size": 2}, {}, {}),
        ({"sequence_parallel": False}, {}, {}),
        ({"fp8": "hybrid"}, {}, {}),
        ({"micro_batch_size": 3}, {}, {}),
        ({"moe_router_dtype": "bad"}, {}, {}),
        ({}, {"inter_gbps": 0}, {}),
        ({}, {"devices_per_node": 2}, {}),
        ({}, {}, {"hierarchical": True}),
    ],
)
def test_invalid_assumptions(change, hw, options):
    with pytest.raises(ValueError):
        model.estimate(inputs() | change, HW | hw, **options)


def test_loss_chunks_keep_full_projection_and_add_one_softmax_pass():
    a = inputs("layout2d", "routing")
    whole = model.estimate(a, HW)
    sliced = model.estimate(a, HW, loss_chunk_size=512)
    logits = a["micro_batch_size"] * a["seq_length"] * a["padded_vocab_size"]
    assert sliced["memory"]["fp32_loss_tensor_bytes"] == 4 * logits // 16
    assert whole["memory"]["phase_bytes"]["loss"] - sliced["memory"]["phase_bytes"]["loss"] == (
        2 * logits - 4 * logits // 16
    )
    assert sliced["memory"]["phase_bytes"]["experts"] == whole["memory"]["phase_bytes"]["experts"]
    assert sliced["step_ms"] - whole["step_ms"] == pytest.approx(38 * logits / 2e9)
    with pytest.raises(ValueError, match="loss_chunk_size"):
        model.estimate(a, HW, loss_chunk_size=0)


def test_replay_keeps_the_counterexample_and_profile_calibration_separate(tmp_path):
    if not (EVIDENCE / "replay_hle_cost.py").is_file():
        pytest.skip("optional historical HLE replay archive")
    if not (root := os.getenv("FLAGSCALE_SOURCE_ROOT")):
        pytest.skip("optional FlagScale checkout")
    result = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                "-I",
                str(EVIDENCE / "replay_hle_cost.py"),
                "--flagscale-root",
                str(Path(root).resolve()),
            ],
            env=dict(os.environ, NVTE_FLASH_ATTN="1", NVTE_FUSED_ATTN="1"),
            cwd=tmp_path,
            text=True,
        )
    )
    main = result["cost"]
    formal = next(r for r in main["paired_contrasts"] if r["pair"][0] == "d1A_10")
    assert formal["predicted_change_pct"] < 0 < formal["observed_change_pct"]
    assert (
        main["profile_diagnostic"][0]["predicted_ms"] != main["paired_contrasts"][1]["predicted_ms"]
    )
    assert main["selective"]["predicted_delta_gib"] == -1.25
    saved = json.loads((EVIDENCE / "hle-cost-replay.json").read_text())
    # Ignore the source identity if the other reviewed header revision is installed.
    for data in (saved, result):
        for group in ("cost", "routing"):
            del data[group]["formula"]
    assert result == saved
