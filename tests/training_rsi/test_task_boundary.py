"""The installed skill must work without access to other experiment briefs."""

import json
import time
from contextlib import closing
from pathlib import Path

import pytest
import yaml
from training_rsi import agent, design, hints, layouts, microbench
from training_rsi.adapters import replay
from training_rsi.controller import Controller
from training_rsi.search import AgentSearch
from training_rsi.state import Conflict, State
from training_rsi.task import load_task
from training_rsi.verify import measurement_for

FIXTURE = Path(__file__).parent / "fixtures/replay.yaml"
BRIEFS = Path(__file__).parents[2] / "tasks/training-rsi"


def test_skill_does_not_ship_experiments():
    root = agent.SKILL
    assert list((root / "references").iterdir()) == [root / "references/tools.md"]
    assert not (root / "examples").is_dir() or not list((root / "examples").iterdir())
    for path in root.rglob("*"):
        if path.suffix in (".yml", ".yaml"):
            assert path == root / "agents/openai.yaml"
        if path.suffix in (".md", ".py", ".yaml"):
            text = path.read_text().lower()
            for literal in (
                "qwen",
                "10.8.1.",
                "/public-nvme/",
                "liyuzhuo",
                "989.4",
                "32768",
                "910c",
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
        search = AgentSearch(Controller(state))
        for role in agent.ROLES:
            view = search.snapshot("one", {"role": role})
            system, request = agent.messages(view)
            assert "marker" not in system["content"] + request["content"]
            assert set(json.loads(request["content"])["files"]) == {
                "task/guide.md",
                "references/tools.md",
            }
            doc = agent.evidence(view, state.root)["task/guide.md"]
            assert doc.read_text() == "original guide marker"
        doc.write_text("changed copy")
        with pytest.raises(Conflict, match="frozen evidence"):
            search.snapshot("two", {"role": "coordinator"})


def test_no_implicit_guide(tmp_path):
    (tmp_path / "README.md").write_text("ignore me")
    path = tmp_path / "task.yaml"
    path.write_text(FIXTURE.read_text())
    with closing(State(tmp_path / "run", load_task(path))) as state:
        state.put("refs", "start", time.time())
        view = AgentSearch(Controller(state)).snapshot("one", {"role": "coordinator"})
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
            AgentSearch(Controller(state)).snapshot("one", {"role": "coordinator"})
    assert not (tmp_path / "task/guide.md").exists()


def test_task_controls_measurement_and_inputs(tmp_path, monkeypatch):
    data = yaml.safe_load((BRIEFS / "qwen36-h100/task.yaml").read_text())
    data.pop("guide")
    cluster = data["cluster"]
    monkeypatch.setenv("TRAINING_RSI_STORAGE_ROOT", str(Path(cluster["inputs_dir"]).parent))
    cluster.update(world_size=4, gpus_per_node=2, bf16_peak_tflops_per_gpu=500)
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
    assert layouts.initial_layouts(task) == []
    assert task["update"]["global_batch_size"] == 16
    assert task["model"]["seq_length"] == 2048
    assert measurement_for(task, "smoke") == {"warmup_updates": 0, "timed_updates": 2}
    assert measurement_for(task, "trial")["timed_updates"] == 2
    assert measurement_for(task, "retest")["timed_updates"] == 7


@pytest.mark.parametrize("backend", ["ascend_pair", "h100_ssh"])
def test_live_task_cannot_prescribe_layouts(tmp_path, backend):
    data = yaml.safe_load(FIXTURE.read_text())
    data["cluster"]["backend"] = backend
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
