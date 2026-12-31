"""A completed launcher or a single boolean alone is not a collective result."""

import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from .test_native import call as call
from .test_runtime import rt as rt
from flagscale_agent.react.training import diagnostics


def _report():
    return dict(
        probe="torch-group-v1",
        attempt="check",
        backend="test",
        participants=[
            dict(
                rank=i,
                hostname=socket.gethostname(),
                device=f"d{i}",
                local_rank=i,
                input=i + 1,
                sum=3,
                sent=0 if i else 42,
                received=42,
                backend="test",
            )
            for i in range(2)
        ],
        ok=True,
        world=2,
        broadcast_input=42,
    )


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.update(attempt="another"),
        lambda d: d["participants"][1].update(sum=5),
        lambda d: d["participants"][0].update(rank=False),
        lambda d: d["participants"][1].update(received=0),
        lambda d: d["participants"][1].update(sent=42),
        lambda d: d["participants"][1].update(backend="other"),
        lambda d: d["participants"].pop(),
    ],
)
def test_recompute_each_reported_rank(change):
    d = _report()
    change(d)
    with pytest.raises(ValueError):
        diagnostics.group_probe.validate(d, "check")


def _submit(call, text, purpose="diagnostic"):
    lease = dict(owner="test", devices=["d0", "d1"])
    call("experiment", "acquire", **lease)
    jobs = {"node": {"argv": [sys.executable, "-c", f"print({text!r})"]}}
    call("experiment", "submit", id="check", jobs=jobs, purpose=purpose, **lease)
    finished = call("experiment", "wait", id="check", seconds=12)
    assert finished["settled"]["receipts"]["node"]["exit_code"] == 0
    call("experiment", "release", **lease)
    return finished


@pytest.mark.parametrize("case", ["ok", "missing", "host", "device", "sum", "duplicate", "legacy"])
def test_diagnose_receipt_scope(call, case):
    data = _report()
    if case == "legacy":
        data.pop("probe")
    if case == "host":
        data["participants"][0]["hostname"] = "not-the-receipt-host"
    if case == "device":
        data["participants"][1]["device"] = "d0"
    if case == "sum":
        data["participants"][1]["sum"] = 0
    line = "TRAINING_RSI_CHECK " + json.dumps(data)
    if case == "duplicate":
        line += "\n" + line
    done = _submit(call, "EXIT 0" if case == "missing" else line)
    evidence = call("experiment", "diagnose", id="check")
    item = evidence["collective_observation"]
    assert item == done["collective_observation"]
    if case == "ok":
        assert item["status"] == "reported_consistent" and item["all_reduce_sum"] == 3
    elif case in ("missing", "legacy"):
        assert item["status"] == "not_observed"
    else:
        assert item["status"] == "unverified"


def test_training_wrapper_only_returned_the_exit(call, rt):
    result = _submit(call, "LAUNCH\nTRAIN_EXIT rc=0", purpose="training")
    assert result["training_output"]["status"] == "no_recognized_progress"
    facts = diagnostics.run_facts(rt.store, "check")
    assert result["training_output"] == facts["training_output"]
    assert "training_output" not in _output_with_jsonl()


def test_wait_distinguishes_configured_length_from_updates_and_preimport(call):
    text = (
        "---- arguments ----\n  train_iters ... 6\n---- end of arguments ----\n"
        "<frozen runpy>:128: RuntimeWarning: 'fixture.entry' found in sys.modules after "
        "import of package 'fixture', but prior to execution of 'fixture.entry'\n"
    )
    result = _submit(call, text, purpose="training")
    assert result["printed_train_iters"] == {"node": {"line": 2, "value": 6}}
    assert result["entry_binding"]["lines"] == {"node": 4}
    assert result["training_output"]["status"] == "no_recognized_progress"


def _output_with_jsonl():
    observed = {}
    list(diagnostics.with_progress([b'{"iteration":1,"step_ms":20}'], observed))
    return diagnostics._output_notes(
        "id", "training", {"n": {"reported_progress": observed}}, [], {}, {}
    )


def test_missing_initial_id_and_duplicate_global_markers_are_visible_on_wait(call):
    events = [
        dict(kind="initial_identity", initial_id="abc", scope="sampled"),
        dict(kind="initial_identity", initial_id="abc", scope="sampled"),
        dict(kind="replica_microbatch", iteration=1),
        dict(kind="replica_microbatch", iteration=2, initial_id="abc"),
    ]
    text = "\n".join("TRAINING_RSI " + json.dumps(m) for m in events)
    observed = _submit(call, text, purpose="training")["identity_records"]
    assert observed["markers"] == observed["records"] == 2
    assert observed["rows_with_id"] == 1
    assert observed["by_endpoint"]["node"]["first_identity_line"] == 1
    assert len(observed["notes"]) == 2 and "abc" not in str(observed)


def test_submission_entry_change_is_a_literal_difference_not_a_launch_policy():
    def trial(entry, *args, devices=("a", "b"), purpose="training"):
        return dict(
            jobs={"n": {"argv": ["bash", entry, *args]}}, devices=list(devices), purpose=purpose
        )

    rows = [
        dict(ref=f"attempt/run{i}@1", revision=i, data=d)
        for i, d in enumerate(
            [
                trial("/a.sh", "1", "2"),
                trial("/b.sh", "1"),
                trial("/a.sh", "1", "2", devices=("c", "d")),
                trial("/a.sh", "1", "2", purpose="profile"),
            ]
        )
    ]
    result = diagnostics.entry_change(rows, trial("/a.sh", "1", "private", devices=("b", "a")))
    assert result["previous"] == "attempt/run1@1"
    assert result["endpoints"]["n"] == dict(argv_lengths=[3, 4], changed_script_positions=[1])
    assert "private" not in str(result) and "/a.sh" not in str(result)
    assert not diagnostics.entry_change(rows, trial("/b.sh", "2"))
    assert not diagnostics.entry_change(rows, trial("/c.sh", purpose="profile"))
    assert not diagnostics.entry_change([], trial("/a.sh"))


def test_collector_error_is_visible_even_if_ids_exist(call):
    text = (
        "TRAINING_RSI_INITIAL_ERROR NameError(private)\n"
        "TRAINING_RSI_INITIAL_ERROR NameError(private)\n"
        'TRAINING_RSI {"kind":"replica_microbatch","iteration":1,"initial_id":"abc"}'
    )
    result = _submit(call, text, purpose="training")
    assert result["identity_records"]["rows_with_id"] == 1
    assert "覆盖声明" in result["identity_records"]["notes"][0]
    assert result["reported_collection_errors"] == {
        "node": {"TRAINING_RSI_INITIAL_ERROR": {"first_line": 1, "count": 2}}
    }


@pytest.mark.parametrize("timed", [False, True])
def test_staged_two_process_group_on_cpu(call, tmp_path, timed):
    pytest.importorskip("torch")
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        except PermissionError:
            pytest.skip("loopback sockets unavailable")
    bundle = call("research", "stage", modules=["group_probe"], directory="search")
    probe = Path(bundle["directory"]) / "group_probe.py"
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nnodes=1",
        "--nproc-per-node=2",
        "--rdzv-backend=static",
        "--master-addr=127.0.0.1",
        f"--master-port={port}",
        "--local-addr=127.0.0.1",
        str(probe),
        "--attempt",
        "check",
        "--backend",
        "gloo",
        "--device-type",
        "cpu",
    ]
    if timed:
        # Share one real process group across timing cases. Keep the separate
        # plain CLI case since it is used inside non-benchmark training jobs.
        runner = tmp_path / "exercise_timings.py"
        runner.write_text(
            """import os, runpy, sys, torch.distributed as dist
probe = runpy.run_path(sys.argv[1])
dist.init_process_group("gloo")
try:
    rank = int(os.environ["LOCAL_RANK"])
    for op in probe["OPS"]:
        opts = dict(collective=op, payload_bytes=1024, dtype="float32", warmup=1, repeats=3)
        probe["check"](op, "cpu", rank, f"cpu:{rank}", benchmark=opts)
finally:
    dist.destroy_process_group()
"""
        )
        command[command.index(str(probe)) :] = [str(runner), str(probe)]
    env = dict(os.environ, GLOO_SOCKET_IFNAME="lo0" if sys.platform == "darwin" else "lo")
    run = subprocess.run(command, env=env, text=True, capture_output=True, timeout=70)
    assert not run.returncode, run.stderr[-1200:]
    checks = []
    list(
        diagnostics.with_progress(
            run.stdout.encode().splitlines(), {}, device_events=(checks, [], [])
        )
    )
    if timed:
        assert len(checks) == len(diagnostics.group_probe.OPS)
        for op, (_, _, data) in zip(diagnostics.group_probe.OPS, checks):
            perf = diagnostics.group_probe.validate(data, op)["benchmark"]
            assert perf["collective"] == op
            assert perf["slowest_rank_mean_ms"] > 0
            assert perf["payload_GBps"] == pytest.approx(
                1024 / (perf["slowest_rank_mean_ms"] * 1e6)
            )
        return
    assert len(checks) == 1
    data = checks[0][2]
    verified = diagnostics.group_probe.validate(data, "check")
    assert verified["all_reduce_sum"] == 3
    assert "benchmark" not in verified
    assert {r["device"] for r in data["participants"]} == {
        f"{socket.gethostname()}:cpu:{i}" for i in (0, 1)
    }


def test_timing_verified_against_each_rank_and_its_receipt(call):
    data = _report()
    for rank, part in enumerate(data["participants"]):
        part["timing"] = dict(
            options=dict(
                collective="all_to_all", dtype="bfloat16", payload_bytes=4096, warmup=0, repeats=3
            ),
            elapsed_ns=3000 * (rank + 1),
        )
    result = _submit(call, "TRAINING_RSI_CHECK " + json.dumps(data))["collective_observation"]
    b = result["benchmark"]
    assert b["slowest_ranks"] == [1]
    assert b["slowest_rank_mean_ms"] == pytest.approx(0.002)
    assert b["payload_GBps"] == pytest.approx(2.048)
    assert b["normalized_GBps"] == pytest.approx(1.024)
    sample = data["participants"][0]
    sample["timing"]["options"]["repeats"] = 4
    with pytest.raises(ValueError, match="inconsistent"):
        diagnostics.group_probe.validate(data, "check")
    sample.pop("timing")
    with pytest.raises(ValueError, match="missing participant timing"):
        diagnostics.group_probe.validate(data, "check")
