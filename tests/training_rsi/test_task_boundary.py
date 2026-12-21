"""The installed skill must work without access to other experiment briefs."""

import json
import time
from contextlib import closing
from pathlib import Path

import pytest
import yaml
from training_rsi import cli, design, hints, layouts, microbench
from training_rsi.adapters import replay
from training_rsi.environment import (
    environment_id,
    execution_adapter,
    framework_adapter,
    hardware_adapter,
)
from training_rsi.records import Records
from training_rsi.state import Conflict, State
from training_rsi.task import load_task
from training_rsi.verify import measurement_for

FIXTURE = Path(__file__).parent / "fixtures/replay.yaml"
BRIEFS = Path(__file__).parents[2] / "tasks/training-rsi"


def test_skill_does_not_ship_experiments():
    root = Path(__file__).parents[2] / "flagscale_agent/skills/training-rsi"
    assert list((root / "references").iterdir()) == [root / "references/tools.md"]
    assert not (root / "examples").is_dir() or not list((root / "examples").iterdir())
    for path in root.rglob("*"):
        if path.suffix in (".yml", ".yaml"):
            assert path == root / "agents/openai.yaml"
        if path.suffix in (".md", ".py", ".yaml"):
            text = (str(path.relative_to(root)) + "\n" + path.read_text()).lower()
            for literal in (
                "qwen",
                "10.8.1.",
                "/public-nvme/",
                "liyuzhuo",
                "989.4",
                "32768",
                "910c",
                "h100",
                "h200",
            ):
                assert literal not in text, (path, literal)


def with_guide(tmp_path, name="scope.md"):
    path = tmp_path / "task.yaml"
    path.write_text(FIXTURE.read_text() + f"\nguide: {name}\n")
    return path


def test_frozen_guide_read_on_demand(tmp_path):
    guide = tmp_path / "scope.md"
    guide.write_text("original guide marker")
    (tmp_path / "README.md").write_text("unrelated marker")
    run = tmp_path / "run"
    with closing(State(run, load_task(with_guide(tmp_path)))) as state:
        state.put("refs", "start", time.time())
    guide.write_text("modified marker")
    with closing(State(run)) as state:
        records = Records(state)
        for role in ("coordinator", "attribution", "design", "experiment"):
            view = records.snapshot("one", {"role": role})
            assert "marker" not in json.dumps(view)
            assert set(view["files"]) == {"task/guide.md"}
            doc = Path(view["files"]["task/guide.md"])
            assert doc == state.root / "evidence/task/guide.md"
            assert doc.read_text() == "original guide marker"
        doc.write_text("changed copy")
        with pytest.raises(Conflict, match="frozen evidence"):
            records.snapshot("two", {"role": "coordinator"})


def test_no_implicit_guide(tmp_path):
    (tmp_path / "README.md").write_text("ignore me")
    path = tmp_path / "task.yaml"
    path.write_text(FIXTURE.read_text())
    with closing(State(tmp_path / "run", load_task(path))) as state:
        state.put("refs", "start", time.time())
        view = Records(state).snapshot("one", {"role": "coordinator"})
        assert "task/guide.md" not in view["files"]


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "traversal"])
def test_guide_must_be_a_private_task_file(tmp_path, kind):
    other = tmp_path / "other.md"
    other.write_text("another experiment")
    folder = tmp_path / "task"
    folder.mkdir()
    name = "scope.md"
    if kind == "symlink":
        (folder / name).symlink_to(other)
    elif kind == "hardlink":
        (folder / name).hardlink_to(other)
    else:
        name = "../other.md"
    with pytest.raises(ValueError):
        load_task(with_guide(folder, name))


def test_never_publish_guide_through_link(tmp_path):
    (tmp_path / "scope.md").write_text("private guide")
    with closing(State(tmp_path / "run", load_task(with_guide(tmp_path)))) as state:
        (state.root / "evidence").symlink_to(tmp_path)
        with pytest.raises(ValueError, match="symlink"):
            Records(state).snapshot("one", {"role": "coordinator"})
    assert not (tmp_path / "task/guide.md").exists()


def test_snapshot_lists_only_unfinished_requests_and_current_evidence(tmp_path):
    with closing(State(tmp_path / "run", load_task(FIXTURE))) as state:
        records = Records(state)
        completed = dict(id="one", action="screen", reason="layout")
        current = dict(id="two", action="profile", reason="measure")
        for key, request in (("one", completed), ("two", current), ("retry", current)):
            state.put("requests", key, request)
        state.put("turns", "one", dict(completed, result={}))
        state.put("orders", "r", dict(run_id="r"))
        state.put("refs", "reference", "short")
        state.put("refs", "formal_reference", "long")
        state.put("reviews", "r", dict(run_id="r"))
        view = records.snapshot("current", {"role": "coordinator"})
        assert view["reference"] == "short" and view["formal_reference"] == "long"
        assert view["pending_requests"] == [current] and view["pending"] == ["r"]
        assert view["feedback_to_review"] == [dict(run_id="r")]
        assert "layout_examples" not in view and view["plans"] == []
        assert view["limits"]["margin_gib"] == state.task["search"]["margin_gib"]
        assert set(view["files"]) == {"history/one"}
        history = Path(view["files"]["history/one"])
        assert json.loads(history.read_text()) == state.rows("turns")[0]
        history.write_text("{}")
        with pytest.raises(Conflict, match="frozen evidence"):
            records.snapshot("retry", {})


def test_recording_evidence_and_design_does_not_launch_experiments(tmp_path):
    with closing(State(tmp_path / "run", load_task(FIXTURE))) as state:
        records = Records(state)
        task = state.task
        plan = layouts.make_plan(task, layouts.check_layout(task, {}))
        parent = records.freeze(plan)
        assert parent == plan["plan_id"] and records.plan(parent) == plan
        state.put("refs", "baseline", parent)
        case = task["replay"]["cases"][0]
        result = dict(plan_id=parent, valid=True, device_seconds=1)
        screen = dict(result, run_id="s", kind="screen", mean_ms=100, peak_gib=case["peak_gib"])
        state.put("experiments", "s", screen)
        state.put("experiments", "p", dict(result, run_id="p", kind="profile", trace=case["trace"]))
        job = dict(role="attribution", plan_id=parent, run_id="p")
        view = records.snapshot("attribute", job)
        assert view["evidence"]["redo"]["ms"] == 70
        assert Path(view["files"]["trace/p"]).is_file()
        assert records.baseline == records.leader == parent
        assert records.measurements(parent) == [screen]
        assert not state.rows("opportunities")
        point = dict(
            name="avoid-recompute",
            level="model",
            type="compute",
            observation="measured recomputation",
            source="redo",
        )
        with pytest.raises(ValueError, match="unobserved event"):
            records.attribute(job, dict(points=[dict(point, source="outside")]))
        request = dict(reason="inspect", global_ranks=[0], skip_steps=1, steps=1)
        with pytest.raises(ValueError, match="outside window"):
            records.attribute(
                job, dict(points=[point], measurement_request=dict(request, steps=10))
            )
        assert not state.rows("opportunities")
        findings = records.attribute(job, dict(points=[point], measurement_request=request))
        assert findings["measurement_request"] == request
        answer = dict(
            opportunities=findings["opportunities"],
            edits={"recompute": "selective"},
            validation="check selected layers",
        )
        job = dict(role="design", plan_id=parent)
        with pytest.raises(ValueError, match="revalidate"):
            records.design(job, dict(answer, opportunities=["unobserved"]))
        child = records.design(job, answer)
        pid = child["plan_id"]
        assert records.plan(pid)["parent_plan_id"] == parent
        assert (state.root / "plans" / pid / "train.yaml").is_file()
        assert state.get("predictions", pid)["memory"] == "fits"
        assert records.design(job, answer)["plan_id"] == pid
        assert records.leader == parent
        assert not state.rows("orders") and not state.rows("requests")
        assert len(state.rows("experiments")) == 2


def test_task_controls_measurement_and_inputs(tmp_path, monkeypatch):
    data = yaml.safe_load((BRIEFS / "qwen36-h100/task.yaml").read_text())
    data.pop("guide")
    cluster = data["cluster"]
    monkeypatch.setenv(
        "TRAINING_RSI_STORAGE_ROOT", str(Path(data["execution"]["inputs_dir"]).parent)
    )
    cluster.update(world_size=4, devices_per_node=2)
    data["hardware"]["bf16_peak_tflops_per_device"] = 500
    data["model"].update(seq_length=2048, max_padding_length=2048)
    data["update"]["global_batch_size"] = 16
    data["data"]["min_sources"] = 1
    data["measurement"].update(
        smoke_updates=2,
        warmup_updates=3,
        timed_updates=7,
        screen={"warmup_updates": 2, "timed_updates": 2},
    )
    path = tmp_path / "task.yaml"
    path.write_text(yaml.safe_dump(data))
    task = load_task(path)
    assert "layouts" not in task["search"]
    assert task["update"]["global_batch_size"] == 16
    assert task["model"]["seq_length"] == 2048
    assert measurement_for(task, "smoke") == {"warmup_updates": 0, "timed_updates": 2}
    assert measurement_for(task, "trial")["timed_updates"] == 2
    assert measurement_for(task, "retest")["timed_updates"] == 7


@pytest.mark.parametrize("execution", ["paired_launcher", "ssh_docker"])
def test_live_task_cannot_prescribe_layouts(tmp_path, execution):
    data = yaml.safe_load(FIXTURE.read_text())
    data["execution"]["type"] = execution
    path = tmp_path / "task.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="coordinator"):
        load_task(path)


def test_replay_prefers_specific_case_and_rejects_conflicting_rows():
    task = load_task(FIXTURE)
    plan = layouts.make_plan(task, layouts.check_layout(task, {}))
    order = dict(kind="screen", run_id="r")
    rows = task["replay"]["cases"]
    rows.insert(0, dict(layout={}, failure="generic"))
    assert replay.run(task, plan, order, None)["status"] == "passed"
    rows.append(dict(layout={"tp": 1}, failure="another"))
    assert replay.run(task, plan, order, None)["reason"] == "ambiguous_replay_case"


def test_trace_citations_can_reach_beyond_preview():
    trace = dict(events=[{"id": str(i)} for i in range(65)])
    assert "64" not in design.event_index(trace, preview=True)
    assert design.event_index(trace)["64"] == trace["events"][-1]


def test_knowledge_reader_omits_remote_targets():
    task = load_task(FIXTURE)
    task["cluster"].update(hosts=["private"], inputs_dir="private", container="private")
    received = []
    assert hints.lookup(lambda q: received.append(q) or [], task, "design")["status"] == "ok"
    assert "private" not in json.dumps(received[0])


def test_probe_uses_fresh_equivalent_inputs_and_incremental_peak():
    class Workspace:
        baseline = 100
        peak = 0

        def reset(self):
            self.peak = self.baseline

        def peak_bytes(self):
            return self.peak

    workspace = Workspace()
    values = iter(range(3))

    def mutate(batch):
        workspace.peak += 7
        return batch.pop()

    result = microbench.probe(
        mutate,
        mutate,
        lambda: (([next(values)],), {}),
        lambda a, b: a == b,
        lambda: None,
        signature="mutable",
        warmup=1,
        repeats=2,
        workspace=workspace,
    )
    assert result["workspace_bytes"] == [7, 7]


def test_workload_and_environment_identities_are_independent(tmp_path, monkeypatch):
    data = yaml.safe_load((BRIEFS / "qwen36-h100/task.yaml").read_text())
    data.pop("guide")
    monkeypatch.setenv(
        "TRAINING_RSI_STORAGE_ROOT", str(Path(data["execution"]["inputs_dir"]).parent)
    )

    def resolve():
        path = tmp_path / "task.yaml"
        path.write_text(yaml.safe_dump(data))
        return load_task(path)

    original = resolve()
    data["hardware"]["model"] = "NVIDIA H200"
    new_device = resolve()
    data["execution"]["container"] = "another-container"
    new_container = resolve()
    data["framework"]["entry_module"] = "flagscale.train.megatron.train_example"
    new_entry = resolve()
    assert original["workload_id"] == new_device["workload_id"] == new_container["workload_id"]
    assert new_entry["workload_id"] != original["workload_id"]
    assert len({environment_id(t) for t in [original, new_device, new_container, new_entry]}) == 4
    for select in (hardware_adapter, execution_adapter, framework_adapter):
        assert select(original) is select(new_device)
    assert original["model"] == new_device["model"]


@pytest.mark.parametrize(
    "section,value,reason",
    [
        ("execution", "os", "unsupported execution.type"),
        ("hardware", "adapters.cuda", "unsupported hardware.type"),
        ("framework", "../megatron", "unsupported framework.type"),
        ("execution", "paired_launcher", "incompatible hardware"),
        ("hardware", "ascend", "incompatible hardware"),
        ("framework", "flagscale", "incompatible framework"),
    ],
)
def test_unsupported_environments_rejected_before_discovery(
    tmp_path, monkeypatch, section, value, reason
):
    from training_rsi.adapters import resource_pool

    monkeypatch.setattr(resource_pool, "ssh", lambda *a, **k: pytest.fail("must not connect"))
    data = yaml.safe_load((BRIEFS / "qwen36-h100/task.yaml").read_text())
    data.pop("guide")
    data[section]["type"] = value
    path = tmp_path / "task.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match=reason):
        load_task(path)


def test_old_schema_cannot_resume_or_initialize(tmp_path, capsys):
    data = yaml.safe_load(FIXTURE.read_text())
    data["schema_version"] = 1
    data["cluster"]["backend"] = "replay"
    for section in ("hardware", "execution", "framework"):
        data.pop(section)
    path = tmp_path / "task.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="schema_version 2"):
        load_task(path)
    root = tmp_path / "old"
    with closing(State(root, data)) as state:
        state.put("requests", "pending", dict(id="pending"))
    assert cli.main(["status", str(root)]) == 0
    assert json.loads(capsys.readouterr().out)["unfinished"] == ["pending"]
    assert cli.main(["resume", str(root)]) == 2
    assert "schema_version 2" in capsys.readouterr().err
    with closing(State(root)) as state:
        assert not state.rows("orders")


def test_hle_performance_brief_has_separate_workload_and_requires_all_three_inputs(monkeypatch):
    original = BRIEFS / "qwen36-h100/task.yaml"
    folder = BRIEFS / "qwen36-hle-throughput"
    root = Path(yaml.safe_load(original.read_text())["execution"]["inputs_dir"]).parent
    monkeypatch.setenv("TRAINING_RSI_STORAGE_ROOT", str(root))
    mixed = load_task(original)
    task = load_task(folder / "task.yaml")
    assert task["task_id"] != mixed["task_id"]
    assert task["workload_id"] != mixed["workload_id"]
    for key in ("measurement", "model", "initial_state", "update", "numerics"):
        assert task[key] == mixed[key]
    assert "layouts" not in task["search"]
    assert task["data"]["manifest"] != mixed["data"]["manifest"]
    assert task["data"]["min_sources"] == 3
    framework = framework_adapter(task)
    probe = framework.input_fields(task)
    inventory = dict(
        tokenizer="model",
        sources=[dict(prefix="hle/round1", weight=1), dict(prefix="hle/round2", weight=1)],
    )
    with pytest.raises(ValueError, match="complete"):
        framework.valid_inventory(inventory, probe["min_sources"])
    inventory["sources"].append(dict(prefix="hle/tool", weight=1))
    framework.valid_inventory(inventory, probe["min_sources"])
    assert str(folder.relative_to(BRIEFS.parents[1])) in task["guide"]["text"]
