"""Single-update capture, portable deployment, and verification against a known DAG."""

import json
import runpy
import shutil
from contextlib import contextmanager
from pathlib import Path

import pytest

from .test_native import call as call
from .test_runtime import rt as rt

needs_cpp = pytest.mark.skipif(not shutil.which("c++"), reason="requires a C++17 compiler")


def deployed(call):
    receipt = call("research", "stage", modules=["profile_step"], directory="search")
    bundle = Path(receipt["directory"])
    assert (bundle / "parallel_replay.cpp").is_file()
    assert (bundle / "profile_query.py").is_file()
    return runpy.run_path(str(bundle / "trace_markers.py"))["profile_step"]


@needs_cpp
def test_deployed_real_cpu_capture_to_query(call, tmp_path):
    torch = pytest.importorskip("torch")
    if not hasattr(torch.profiler, "ExecutionTraceObserver"):
        pytest.skip("this build has no execution trace observer")
    capture = deployed(call)
    directory = tmp_path / "single"
    with capture(
        directory,
        run="local",
        step=5,
        rank=0,
        ranks=[0],
        tensors=True,
        activities=[torch.profiler.ProfilerActivity.CPU],
    ):
        x = torch.ones(4)
        y = x + x
        y.mul_(2)
        z = y.relu()
    assert z.tolist() == [4] * 4
    out = directory / "analysis"
    result = json.loads((out / "summary.json").read_bytes())
    assert result["step"] == "5" and result["links"]["tensor_RAW"] >= 3
    assert result["category_counts"]["cpu_op"] > 0
    assert result["replay"]["duration_ns"] > 0
    rows = call(
        "profile",
        "events",
        graph=result["graph"],
        replay=result["replay_dir"],
        filters={"path": True, "sort": "position", "all": True},
    )["rows"]
    assert len(rows) == result["replay"]["path_events"]
    assert all(row["category"] != "Trace" for row in rows)
    assert any(row["name"] == "aten::add" for row in rows)


@contextmanager
def synthetic_rank(path, **_):
    """Chrome fields as emitted by two ranks with independent clocks."""
    path.mkdir()
    yield
    rank = int(path.name.split("-")[-1])
    rows = [dict(cat="Trace", name="PyTorch Profiler (0)", ts=0, dur=80000, ph="X")]
    comm = {
        "Collective name": "all_reduce",
        "Process Group Name": "dp",
        "Seq": 1,
        "Process Group Ranks": [2, 7],
    }

    def kernel(name, start, duration, **fields):
        correlation = len(rows)
        launch = dict(
            cat="cuda_runtime",
            name="cudaLaunchKernel",
            ts=correlation * 10,
            dur=3,
            ph="X",
            pid=1,
            tid=3,
            args={"correlation": correlation},
        )
        rows.append(launch)
        rows.append(
            dict(
                cat="kernel",
                name=name,
                ph="X",
                ts=start * 1000,
                dur=duration * 1000,
                pid=3,
                tid=4,
                args=dict(
                    correlation=correlation, device=0, stream=7, rank=rank, step=17, **fields
                ),
            )
        )

    if rank == 2:
        kernel("producer", 1, 8, layer="block.3")
        kernel("collect", 9, 2, **comm)
    else:
        kernel("collect", 1, 4, **comm)
        kernel("update", 10, 3, layer="block.4")
    (path / "trace.json").write_text(json.dumps({"traceEvents": rows}))


@pytest.fixture
def sample(call, tmp_path, monkeypatch):
    capture = deployed(call)
    monkeypatch.setitem(capture.__wrapped__.__globals__, "capture", synthetic_rank)

    def run(rank, step=17, *, defer=True):
        return capture(
            tmp_path / "batch",
            run="trial",
            step=step,
            rank=rank,
            ranks=[7, 2],
            activities=[],
            defer=defer,
        )

    return run


@needs_cpp
def test_deferred_profile_step_crosses_ranks_and_preserves_queries(sample, call, tmp_path):
    for rank in (7, 2):
        with sample(rank):
            pass
    assert not (tmp_path / "batch" / "analysis").exists()
    args = dict(input="batch", output="observed", ranks=[7, 2], workers=2, measured_ms=12)
    result = call("profile", "step", **args)
    assert result == json.loads((tmp_path / "observed" / "summary.json").read_bytes())
    assert result["ranks"] == [2, 7] and result["labeled_layers"] == 2
    assert result["category_counts"] == {"kernel": 4, "cuda_runtime": 4, "Trace": 2}
    assert result["links"]["collective"] == 2 and result["links"]["launch"] == 4
    assert result["replay"]["duration_ms"] == 11 and result["replay"]["delta_ms"] == -1
    chain = call(
        "profile",
        "events",
        graph=result["graph"],
        replay=result["replay_dir"],
        filters=dict(path=True, sort="position", all=True),
    )["rows"]
    assert [(r["rank"], r["name"], r["layer"]) for r in chain] == [
        (2, "producer", "block.3"),
        (7, "update", "block.4"),
    ]
    links = call(
        "profile",
        "query",
        view="links",
        graph=result["graph"],
        filters=dict(event=chain[-1]["id"], direction="up", depth=2, all=True),
    )["rows"]
    assert any(edge["kind"] == "collective" and edge["src"].startswith("r2:") for edge in links)
    call("profile", "step", **args, error="new for outputs")


def test_missing_or_mixed_ranks_do_not_publish_success(sample, call, tmp_path):
    with sample(2, defer=False):
        pass
    assert not (tmp_path / "batch" / "replay.claim").exists()
    args = dict(input="batch", output="work")
    call("profile", "step", **args, ranks=[2], error="inventory")
    call("profile", "step", **args, ranks=[2, 7], error="rank-7")
    with sample(7, step=18):
        pass
    call("profile", "step", **args, ranks=[2, 7], error="mixed runs or steps")
    assert not (tmp_path / "work").exists()


def test_failed_update_does_not_publish_rank(sample, tmp_path):
    with pytest.raises(RuntimeError, match="aborted"):
        with sample(2, defer=False):
            raise RuntimeError("aborted")
    assert not (tmp_path / "batch" / "rank-2" / "ready.json").exists()
    assert not (tmp_path / "batch" / "analysis").exists()


@needs_cpp
def test_simultaneous_rank_exports_have_one_result(sample, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    together = Barrier(2)

    def export(rank):
        with sample(rank, defer=False):
            together.wait(timeout=10)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(export, [2, 7]))
    summary = tmp_path / "batch" / "analysis" / "summary.json"
    data = json.loads(summary.read_text())
    assert data["ranks"] == [2, 7] and data["replay"]["duration_ms"] == 11
    with pytest.raises(ValueError, match="dedicated"):
        export(2)


def test_profile_step_checks_workspace_and_worker_output(sample, call, tmp_path, rt, monkeypatch):
    from types import SimpleNamespace

    with sample(2):
        pass
    with sample(7):
        pass
    args = dict(ranks=[2, 7], input="batch")
    trace = tmp_path / "batch" / "rank-7" / "trace.json"
    trace.rename(trace.with_suffix(".other"))
    trace.symlink_to(trace.with_suffix(".other"))
    call("profile", "step", output="invalid", error="indirect", **args)
    assert not (tmp_path / "invalid").exists()
    call("profile", "step", output="../foreign", error="workspace", **args)
    rt.actor = "worker"
    grant = SimpleNamespace(
        contract=SimpleNamespace(constraints={"writable": [str(tmp_path / "own")]})
    )
    monkeypatch.setattr(rt.ledger, "get", lambda _: grant)
    call("profile", "step", output="unassigned", error="writable", **args)
    assert not (tmp_path / "unassigned").exists()


def test_wrap_step_uses_real_identity_and_single_invocation(call, tmp_path):
    torch = pytest.importorskip("torch")
    staged = call("research", "stage", modules=["profile_step"], directory="search")
    assert "wrap_step" in staged["quick_start"]["trace_markers.py"]
    wrap = runpy.run_path(str(Path(staged["directory"]) / "trace_markers.py"))["wrap_step"]
    directory = tmp_path / "trace"
    called = []

    def update(tensor, *, number):
        called.append(number)
        return tensor.add_(number)

    args = dict(
        directory=directory,
        run="test",
        target_step=15,
        read_step=lambda x, *, number: number,
        activities=[torch.profiler.ProfilerActivity.CPU],
        ranks=[10],
        defer=True,
        synchronize=lambda: called.append("sync"),
    )
    assert wrap(update, rank=4, **args) is update
    instrumented = wrap(update, rank=10, **args)
    x = torch.tensor(1)
    assert instrumented(x, number=14) is x and not directory.exists()
    assert instrumented(x, number=15) is x
    assert instrumented(x, number=20) is x
    assert int(x.item()) == 50 and called == [14, "sync", 15, "sync", 20]
    assert json.loads((directory / "rank-10" / "ready.json").read_text())["step"] == "15"
    assert (directory / "rank-10" / "trace.json").stat().st_size > 0
    assert not (directory / "analysis").exists()
    with pytest.raises(ValueError, match="read_step"):
        instrumented(x, number=True)
    assert called == [14, "sync", 15, "sync", 20]


def test_prepare_step_without_import_or_sampling(call, rt, tmp_path):
    source = tmp_path / "entry.py"
    source.write_text(
        "raise RuntimeError('must not import')\ndef step(x,iteration=None): return x\n"
    )
    args = dict(input=str(source), directory="search", function="step")
    call(
        "profile",
        "prepare",
        error="step_parameter",
        step_parameter="missing",
        step_offset=0,
        **args,
    )
    call("profile", "prepare", error="step_parameter", step_parameter="iteration", **args)
    call("profile", "prepare", error="module scope", **dict(args, function="other"))
    call("profile", "prepare", error="target_step", ranks=[0], **args)
    info = call("profile", "prepare", **args)
    assert info["status"] == "prepared_only" and "read_step" in info["unresolved"]
    assert info["ref"].startswith("evidence/") and not any(
        r["ref"].startswith(("profile/", "attempt/")) for r in rt.store.heads("main")
    )
    assert info == call("profile", "prepare", **args)
    assert Path(info["binding_file"]).is_file()
    Path(info["binding_file"]).write_text("{}")
    call("profile", "prepare", error="binding file changed", **args)


def test_attachment_tracks_exact_mail_and_citations_only(call, rt, tmp_path):
    from flagscale_agent.react.training.runtime import preview

    (tmp_path / "loop.py").write_text("def step(iteration): pass\n")
    info = call(
        "profile",
        "prepare",
        input="loop.py",
        directory="search",
        function="step",
        step_parameter="iteration",
        step_pair=[2, 3],
    )
    ref = info["ref"]
    store = rt.store
    row = store.lookup(ref)
    attachment = preview(row)[3]
    assert attachment["step_offset"] == 1 and attachment["status"] == "prepared_only"
    assert "profile_attachments" in rt.summary(compact=True)
    store.delegate(
        "reader", {"role": "experiment", "investigation": "here", "sources": [ref]}, "inspect"
    )
    store.delegate(
        "elsewhere", {"role": "experiment", "investigation": "other", "sources": []}, "inspect"
    )
    assert "profile_attachments" not in rt.handoff("other")
    assert rt.handoff("here")["profile_attachments"]["prepared_steps"] == [attachment]
    job = store.record("main", "attempt", "sample", dict(purpose="profile"), sources=[ref])
    store.record("main", "attempt", "regular", dict(purpose="training"), sources=[ref])
    terminal = store.record("observer", "settled", "sample", dict(receipts={}), sources=[job])
    graph = store.record("main", "profile", "graph", dict(action="summary"), sources=[terminal])
    store.record("main", "profile", "whatif", dict(counterfactual=True), sources=[job])
    [entry] = rt.summary(compact=True)["profile_attachments"]["prepared_steps"]
    assert entry["profile_intents"] == [job] and entry["cited_in_analysis"] == [graph]
    assert entry["status"] == "prepared_only"
    store.record("main", "evidence", ref.split("/")[1].split("@")[0], row["data"], expected=1)
    assert "profile_attachments" not in rt.summary(compact=True)


def test_prepared_bundle_runs_on_a_real_cpu_step_only(call, tmp_path):
    torch = pytest.importorskip("torch")
    source = tmp_path / "loop.py"
    source.write_text("def step(x,iteration=None):\n    return (x+1).relu()\n")
    info = call(
        "profile",
        "prepare",
        input="loop.py",
        directory="search",
        function="step",
        step_parameter="iteration",
        step_offset=1,
    )
    bundle = Path(info["bundle"])
    step = runpy.run_path(str(source))["step"]
    bind = runpy.run_path(str(bundle / "trace_markers.py"))["bind_step"]
    capture = tmp_path / "capture-ready"
    binding = json.loads(Path(info["binding_file"]).read_bytes())
    spec = dict(
        rank=0,
        ranks=[0],
        target_step=4,
        run="local",
        directory=capture,
        activities=[torch.profiler.ProfilerActivity.CPU],
        defer=True,
    )
    wrapped = bind(step, binding, **spec)
    x = torch.ones(4)
    assert torch.equal(wrapped(x, 2), step(x, 2)) and not capture.exists()
    with pytest.raises(ValueError, match="integer update"):
        wrapped(x)
    assert torch.equal(wrapped(x, iteration=3), step(x, 3))
    assert (capture / "rank-0/ready.json").is_file()
    assert not (capture / "analysis").exists()
    source.write_text(source.read_text() + "\n")
    with pytest.raises(ValueError, match="changed"):
        bind(step, binding, **spec)


def test_parameter_and_update_are_distinct(call, tmp_path):
    (tmp_path / "entry.py").write_text("def step(x, idx): return x\n")
    args = dict(input="entry.py", directory="search", function="step", step_parameter="idx")
    for bad in ([0], [False, 1], [-1, 0]):
        call("profile", "prepare", error="step_pair", step_pair=bad, **args)
    call("profile", "prepare", error="disagrees", step_pair=[0, 1], step_offset=0, **args)
    result = call("profile", "prepare", step_pair=[3, 4], **args)
    assert result["binding"]["step_offset"] == 1
    assert result["update_mapping"]["caller_pair"] == [3, 4]
