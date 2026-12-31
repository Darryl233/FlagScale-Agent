"""Real native endpoints, dummy leases. A passive request cannot start a job."""

from pathlib import Path
from types import SimpleNamespace

from .test_native import LEASE, call as call, launch, rt as rt
from flagscale_agent.react.training import readback, workflow

HEADER = (
    "iteration 2/ 10 | elapsed time per iteration (ms): 4.5 | "
    "number of skipped iterations: 0 | number of nan iterations: 0\n"
)
TIMERS = "max time across ranks (ms):\nforward ....: 2.1\n"
MEM = 'TRAINING_RSI_MEM {"tag":"site","step":2,"rank":1,"allocated":109}\n'
SOURCE = "attempt/from@1"


def start(rt, call):
    launch(call, "from", "")
    call("experiment", "release", **LEASE)
    rt.workflow = workflow.Workflow(rt, SimpleNamespace(), 90, "task")
    return dict(after=SOURCE, endpoint="a", iteration=2)


def request(call, name, **query):
    return call(
        "research",
        "record",
        kind="evidence",
        id=name,
        sources=[SOURCE],
        data=dict(observe_next=query),
    )["ref"]


def test_passive_followup_real_endpoints(call, rt):
    basis = start(rt, call)
    one = request(call, "first", **basis, printed="step_ms")
    two = request(call, "second", **basis, timer="forward")
    three = request(call, "third", **basis, memory_tag="site", rank=1)
    four = request(call, "fourth", **basis, memory_tag="site", rank=0)
    dropped = request(call, "cancel", **basis, printed="skips")
    call(
        "research",
        "record",
        kind="evidence",
        id="decision",
        sources=[dropped],
        data=dict(cancel_readback=dropped),
    )
    assert len(rt.workflow.status()["pending_readbacks"]) == 4
    rt.acknowledge(rt.pending())
    launch(call, "profile", HEADER, purpose="profile")
    call("experiment", "release", **LEASE)
    assert not readback.collect(rt.store, rt.store.heads("main"))
    rt.acknowledge(rt.pending())
    launch(call, "next", HEADER + TIMERS + MEM)
    rt.workflow._observe = lambda *_: None
    rt.workflow.deliver([rt.store.lookup("settled/next@1")], {}, False)
    rt.workflow.deliver([], {}, True)
    status = call("research", "workflow")
    assert "pending_readbacks" not in status
    items = {r["sources"][0]: r for r in status["readbacks"]}
    assert len(status["readbacks"]) == 4 and dropped not in items
    assert items[one]["value"] == 4.5 and items[one]["line"] == 1
    assert items[two]["ms"] == 2.1 and items[two]["scope"] == "printed_max_across_ranks"
    assert items[three]["bytes"]["allocated"] == 109
    assert items[four]["status"] == "uncovered" and "bytes" not in items[four]
    assert all(
        r["diagnostic_only"] and r["sources"][-1] == "settled/next@1" for r in items.values()
    )
    assert len([r for r in rt.store.heads("main") if r["ref"].startswith("attempt/")]) == 3
    call("experiment", "release", **LEASE)


def test_adjacent_rank_samples_retain_ordinal_everywhere(call, rt):
    basis = start(rt, call)
    request(call, "sample", **basis, memory_tag="site", rank=1)
    rt.acknowledge(rt.pending())
    text = MEM.rstrip().replace('"rank":1', '"rank":3').replace("109", "106") + MEM
    launch(call, "next", text)
    run = call("experiment", "diagnose", id="next")
    site = run["endpoints"]["a"]["reported_progress"]["allocator_samples"]["site"]
    assert site["count"] == 2
    assert site["largest_observed_allocation"]["ordinal"] == 2
    readback.collect(rt.store, rt.store.heads("main"))
    [record] = rt.workflow.status()["readbacks"]
    assert (record["line"], record["ordinal"], record["bytes"]["allocated"]) == (1, 2, 109)
    call("experiment", "release", **LEASE)


def test_memory_sample_line_never_salvages_tail_or_prefix_of_bad_json():
    import hashlib

    from flagscale_agent.react.training import diagnostics

    valid = MEM.rstrip()
    text = "\n".join(
        [
            valid + "  " + valid,
            valid + "{}",
            valid + "TRAINING_RSI_MEM {",
            valid + 'TRAINING_RSI_MEM {"tag":"x","rank":2,"rank":3,"allocated":7}',
            valid + 'TRAINING_RSI_MEM {"tag":"x","rank":2,"allocated":false}',
            valid + 'TRAINING_RSI_MEM {"tag":"x","rank":2,"allocated":3,"other":NaN}',
            valid.replace("site", "tag TRAINING_RSI_MEM text"),
        ]
    ).encode()
    lines = text.splitlines(keepends=True)
    report = diagnostics.memory.scan(lines)
    assert report["invalid_marker_lines"] == [2, 3, 4, 5, 6]
    assert [(r["line"], r.get("ordinal")) for r in report["samples"]] == [(1, 1), (1, 2), (7, None)]
    assert report["sha256"] == hashlib.sha256(text).hexdigest()
    progress = {}
    assert list(diagnostics.with_progress(lines, progress)) == lines
    assert progress["invalid_marker_lines"] == report["invalid_marker_lines"]
    assert progress["allocator_samples"]["site"]["count"] == 2


def test_no_query_execution_and_no_unverified_observation(call, rt):
    basis = start(rt, call)
    for bad in (
        {"printed": "command"},
        {"timer": "x", "command": "touch should-not-run"},
        {"rank": True, "memory_tag": "site"},
    ):
        call(
            "research",
            "record",
            kind="evidence",
            id="invalid",
            sources=[SOURCE],
            data=dict(observe_next={**basis, **bad}),
            error="observe_next",
        )
    assert not Path("should-not-run").exists()
    request(call, "valid", **basis, printed="step_ms")
    rt.acknowledge(rt.pending())
    launch(call, "next", HEADER)
    f = Path("search/runs/next/a/output.log")
    f.write_bytes(f.read_bytes() + HEADER.encode())
    [result] = readback.collect(rt.store, rt.store.heads("main"))
    row = rt.store.lookup(result)["data"]
    assert row["status"] == "unverified" and "value" not in row
    call("experiment", "release", **LEASE)


def test_worker_request_during_running_trial_is_not_prior_adoption(call, rt):
    basis = start(rt, call)
    # The trial has started but the detached observer cannot see an exit yet.
    import sys

    rt.acknowledge(rt.pending())
    call("experiment", "acquire", **LEASE)
    jobs = {
        "a": {
            "argv": [
                sys.executable,
                "-c",
                "import time;time.sleep(0.5);print(" + repr(HEADER + HEADER) + ")",
            ]
        },
    }
    call("experiment", "submit", id="running", jobs=jobs, **LEASE)
    ref = request(call, "during", **basis, printed="step_ms")
    assert not rt.store.history("settled/running")
    result = call("experiment", "wait", id="running", until_settled=True, seconds=10)
    assert "settled" in result
    later = request(call, "later", **basis, printed="step_ms")
    [answer] = readback.collect(rt.store, rt.store.heads("main"))
    row = rt.store.lookup(answer)
    assert row["data"]["submitted_before_request"] and row["data"]["status"] == "ambiguous"
    assert row["links"]["input"][0] == ref and "value" not in row["data"]
    assert rt.workflow.status()["pending_readbacks"] == [dict(ref=later, attempt=None)]
    call("experiment", "release", **LEASE)
