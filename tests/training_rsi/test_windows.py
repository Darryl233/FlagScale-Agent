"""CPU-only checks for the two independent TrainingRSI measurement windows."""

from contextlib import closing
from pathlib import Path

import pytest
from training_rsi.adapters import replay
from training_rsi.cli import reproduce
from training_rsi.layouts import check_layout, make_plan
from training_rsi.operations import Tools
from training_rsi.report import export
from training_rsi.runner import ExperimentWorker
from training_rsi.state import State, digest, publish, read
from training_rsi.task import load_task
from training_rsi.verify import compare, measurement_for, validate_run

from .offline import OfflineReplay

EXAMPLE = Path(__file__).parent / "fixtures/replay.yaml"


@pytest.fixture
def task():
    spec = load_task(EXAMPLE)
    spec["measurement"].update(
        warmup_updates=70, timed_updates=30, screen=dict(warmup_updates=2, timed_updates=3)
    )
    return spec


@pytest.fixture
def remote(task):
    task["cluster"].update(world_size=32, devices_per_node=8, capacity_gib=[80] * 32)
    task["hardware"] = dict(type="cuda", model="NVIDIA H100", bf16_peak_tflops_per_device=989.4)
    task["execution"] = dict(type="ssh_docker")
    task["framework"] = dict(type="megatron")
    task["model"]["seq_length"] = 32768
    task["update"]["global_batch_size"] = 256
    task.pop("replay")
    return task


@pytest.fixture
def plan(remote):
    return make_plan(remote, check_layout(remote, {}))


def receipt(task, plan, kind):
    m = measurement_for(task, kind)
    count = m["warmup_updates"] + m["timed_updates"]
    return dict(
        run_id=kind,
        status="passed",
        plan_id=plan["plan_id"],
        workload_id=task["workload_id"],
        config_id=plan["config_id"],
        layout=plan["layout"],
        edits=plan["edits"],
        devices=[f"GPU-{i}" for i in range(32)],
        environment="image-1",
        initial_id="initial-1",
        entry_id="entry-1",
        tokenizer_id="tokenizer-1",
        peak_gib=[76] * 32,
        profiler=False,
        device_seconds=32 * 60,
        window=dict(
            start=m["warmup_updates"] + 1,
            count=m["timed_updates"],
            elapsed_ms=100 * m["timed_updates"],
            drained=True,
        ),
        updates=[
            dict(
                iteration=i + 1,
                samples=256,
                skipped=False,
                sample_id=f"sample-{i}",
                mask_id=f"mask-{i}",
                tokens=1000,
                loss=2.0,
                step_ms=99,
                tflops_per_gpu=5.0 if i < 70 else 80.0 + (i % 2),
            )
            for i in range(count)
        ],
    )


def test_windows_match_launcher_and_validator(task):
    plan = make_plan(task, check_layout(task, {}))
    for kind, count in [
        ("smoke", 3),
        ("screen_reference", 5),
        ("screen", 5),
        ("trial", 5),
        ("reference", 100),
        ("retest", 100),
        ("reproduce", 100),
    ]:
        order = dict(kind=kind, run_id=kind)
        row = replay.run(task, plan, order, None)
        assert len(row["updates"]) == count
        validate_run(task, plan, order, row)
    assert measurement_for(task, "profile") == task["measurement"]["screen"]
    tie = dict(kind="retest", purpose="baseline_tie/s-1/0/A", run_id="tiebreak")
    row = replay.run(task, plan, tie, None)
    assert validate_run(task, plan, tie, row)["window"]["phase"] == "screen"
    assert len(row["updates"]) == 5


def test_split_windows_export_and_independent_reproduction(task, tmp_path):
    out = tmp_path / "out"
    with closing(State(tmp_path / "run", task)) as state:
        status = OfflineReplay(state).drive()
        assert status["outcome"] == "stable_speedup"
        refs = [r for r in state.rows("experiments") if r["kind"] == "reference"]
        assert len(refs) == 1
        formal = refs[0]["run_id"]
        for r in state.rows("experiments"):
            if r["kind"] == "retest":
                assert r["reference"] == formal and r["window"]["start"] == 71
            elif r["kind"] == "trial":
                assert r["reference"] != formal and r["window"]["start"] == 3
        metrics = export(state, out)
        assert metrics["reference"] == formal != metrics["screen_reference"]
    assert reproduce(out / "reproduce", tmp_path / "independent")["outcome"] == "reproduced"


def test_incomplete_trusted_reference_blocks_comparison(task, tmp_path, monkeypatch):
    original = replay.run

    def drop_last_update(task, plan, order, work):
        row = original(task, plan, order, work)
        if order["kind"] == "reference":
            row["updates"].pop()
        return row

    monkeypatch.setattr(replay, "run", drop_last_update)
    with closing(State(tmp_path / "run", task)) as state:
        status = OfflineReplay(state).drive()
        assert status["outcome"] == "blocked_reference" and not status["best"]
        assert state.get("decisions", "failed-reference")["reason"] == "incomplete_updates"
        assert not state.rows("comparisons")
        export(state, tmp_path / "out")
        assert not (tmp_path / "out/reproduce").exists()


@pytest.mark.parametrize("kind", ["retest", "reproduce"])
def test_remote_one_operation_cannot_create_a_formal_reference(
    remote, plan, tmp_path, monkeypatch, kind
):
    launches = []

    def execute(version, kind, key, reference, **kw):
        launches.append((kind, reference))
        return dict(run_id=key, valid=True, plan_id=version["plan_id"])

    with closing(State(tmp_path / "run", remote)) as state:
        state.put("refs", "reference", "screen-only")
        tools = Tools(state)
        monkeypatch.setattr(tools.worker, "execute", execute)
        with pytest.raises(ValueError, match="missing formal reference"):
            tools.run(plan, kind, "check")
        assert not launches
        assert state.get("refs", "formal_reference") is None
        ref = tools.run(plan, "reference", "trusted")
        assert launches == [("reference", "screen-only")]
        state.put("refs", "formal_reference", ref["run_id"])
        assert tools.run(plan, kind, "check")["valid"]
        assert launches == [("reference", "screen-only"), (kind, "trusted")]


def test_remote_timing_and_reference(remote, plan):
    remote["hardware"]["bf16_peak_tflops_per_device"] = 500.0
    short = receipt(remote, plan, "screen_reference")
    reference = receipt(remote, plan, "reference")
    validate_run(remote, plan, dict(kind="reference", run_id="reference"), reference, short)
    row = receipt(remote, plan, "retest")
    order = dict(kind="retest", run_id="retest")
    row["updates"][-1]["loss"] += 0.002
    result = validate_run(remote, plan, order, row, reference)
    assert result["window"] == dict(phase="formal", start=71, count=30, elapsed_ms=3000)
    assert result["errors"]["loss"] == pytest.approx(0.002)
    assert result["mean_ms"] == 100  # continuous, drained elapsed time rather than per-step sum
    assert result["tokens_s"] == 10000
    assert result["tflops_per_gpu"] == 80.5
    assert result["mfu_pct"] == pytest.approx(80.5 / 500.0 * 100)
    with pytest.raises(ValueError, match="missing_reference"):
        validate_run(remote, plan, order, row)
    for kind in ("retest", "reproduce"):
        with pytest.raises(ValueError, match="short_reference"):
            validate_run(remote, plan, dict(order, kind=kind), row, short)
    reference["updates"].append(reference["updates"][-1])
    with pytest.raises(ValueError, match="reference_length_mismatch"):
        validate_run(remote, plan, order, row, reference)


@pytest.mark.parametrize("change", ["short", "entry", "devices"])
def test_independent_mismatch_is_blocked_before_submission(
    remote, plan, tmp_path, monkeypatch, change
):
    reference = receipt(remote, plan, "reference")
    devices = list(reference["devices"])
    trusted = reference["entry_id"]
    if change == "short":
        reference["updates"].pop()
    elif change == "entry":
        trusted = "different"
    else:
        devices[17] = "GPU-different"
    with closing(State(tmp_path / "run", remote)) as state:
        state.put("refs", "independent", plan["plan_id"])
        state.put("refs", "reference", "reference")
        state.put("references", "reference", reference)
        state.put("facts", "cluster", dict(devices=devices, inventory={"entry": trusted}))
        tools = Tools(state)
        monkeypatch.setattr(tools, "discover", lambda: None)
        outcome = tools.independent()["outcome"]
        assert outcome == ("blocked_reference" if change == "short" else "blocked_reproduction")
        assert not state.rows("orders")


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (lambda r: r["devices"].pop(), "missing_rank"),
        (lambda r: r["devices"].reverse(), "devices_mismatch"),
        (lambda r: r.update(entry_id="entry-2"), "entry_id_mismatch"),
        (lambda r: r.update(tokenizer_id="other"), "tokenizer_id_mismatch"),
        (lambda r: r["updates"][0].update(mask_id="other"), "mask_id_mismatch"),
        (lambda r: r["updates"][-1].pop("mask_id"), "missing_mask_identity"),
        (lambda r: r["updates"][-1].update(tokens=500), "sample_sequence_mismatch"),
        (lambda r: r["updates"][-1].update(tokens=8388609), "invalid_effective_tokens"),
        (lambda r: r["updates"][-1].update(tflops_per_gpu=float("inf")), "tflops_per_gpu"),
        (lambda r: r["updates"][-1].update(loss=2.004), "numerical_error_loss"),
        (lambda r: r["window"].update(start=70), "window_mismatch"),
    ],
)
def test_remote_rejects_incomparable_updates(remote, plan, mutate, reason):
    reference = receipt(remote, plan, "reference")
    row = receipt(remote, plan, "retest")
    mutate(row)
    with pytest.raises(ValueError, match=reason):
        validate_run(remote, plan, dict(kind="retest", run_id="retest"), row, reference)


def test_profile_identity_without_timing(remote, plan):
    row = receipt(remote, plan, "profile")
    reference = receipt(remote, plan, "screen_reference")
    order = dict(kind="profile", run_id="profile", capture={"global_ranks": [0, 16]})
    row.update(profiler=True, captured_ranks=[0, 16], trace={"events": [1]})
    row.pop("window")
    result = validate_run(remote, plan, order, row, reference)
    assert result["trace"] == row["trace"]
    assert not {"mean_ms", "tokens_s", "mfu_pct", "window"}.intersection(result)
    row["updates"][-1]["mask_id"] = "other"
    with pytest.raises(ValueError, match="mask_id_mismatch"):
        validate_run(remote, plan, order, row, reference)
    row.update(entry_id="other")
    with pytest.raises(ValueError, match="entry_id_mismatch"):
        validate_run(remote, plan, order, row, reference)


def test_mixing_short_and_formal_retests_rejected(remote, plan):
    reference = receipt(remote, plan, "reference")
    pairs = []
    for i in range(remote["measurement"]["pairs"]):
        pair = []
        for arm in "AB":
            key = "baseline_tie" if i == 1 else "delivery"
            row = receipt(remote, plan, key)
            order = dict(kind="retest", purpose=key, run_id=key)
            metrics = validate_run(remote, plan, order, row, reference)
            pair.append(
                dict(
                    metrics,
                    run_id=f"{arm}-{i}",
                    kind="retest",
                    arm=arm,
                    pair_index=i,
                    series_id="both",
                    plan_id=arm,
                    valid=True,
                )
            )
        pairs.append(pair)
    with pytest.raises(ValueError, match="incompatible_measurements"):
        compare(pairs, remote["measurement"])


def test_remote_export_binds_formal_reference_and_group(tmp_path, remote, plan):
    out = tmp_path / "out"
    with closing(State(tmp_path / "run", remote)) as state:
        worker = ExperimentWorker(state)
        state.put("plans", plan["plan_id"], plan)
        nodes = [f"node-{i}" for i in range(4)]
        facts = dict(nodes=nodes, devices=receipt(remote, plan, "reference")["devices"])
        state.put("facts", "cluster", facts)
        for kind, rid in [
            ("screen_reference", None),
            ("reference", "screen_reference"),
            ("reproduce", "reference"),
            ("trial", "screen_reference"),
        ]:
            row = receipt(remote, plan, kind)
            if kind == "trial":
                row["updates"].pop()
            publish(state.root / "runs" / kind / "receipt.json", row)
            order = dict(
                run_id=kind, kind=kind, reference=rid, plan_id=plan["plan_id"], order_id=kind
            )
            result = worker.record(order, plan, row)
            assert result["valid"] == (kind != "trial")
        for key, value in dict(
            start=0,
            end=500,
            outcome="baseline_only",
            reference="screen_reference",
            formal_reference="reference",
            best=plan["plan_id"],
            baseline=plan["plan_id"],
        ).items():
            state.put("refs", key, value)
        metrics = export(state, out)
    assert metrics["platform"] == "NVIDIA H100"
    assert metrics["world_size"] == 32
    assert metrics["failed"] == 1
    assert metrics["device_hours"] == pytest.approx(4 * 32 * 60 / 3600)
    assert metrics["measurements"][2]["mfu_pct"] == pytest.approx(80.5 / 989.4 * 100)
    assert "71–100" in (out / "comparison/summary.md").read_text()
    folder = out / "reproduce"
    assert read(folder / "reference.json")["run_id"] == "reference"
    task = read(folder / "task.json")
    assert task["execution"]["reproduce_nodes"] == nodes
    assert "reproduce_nodes" not in remote["execution"]
    assert read(folder / "checksums.json")["task"] == digest(task)
