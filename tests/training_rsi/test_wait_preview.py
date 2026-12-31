"""A pending transport can report an error long before any rank exits."""

import json

from .test_runtime import rt as rt
from flagscale_agent.react.training.native import Experiment
from flagscale_agent.react.training.tools import Research


def _partial(rt, name, nodes=("n0",)):
    ref = rt.store.record("main", "attempt", name, {"jobs": {node: {} for node in nodes}})
    for node in nodes:
        folder = rt.store.root / "search/runs" / name / node
        folder.mkdir(parents=True)
        (folder / "partial-transfer.log").write_text(
            "OtherError: sensitive\n[rank2]: OSError: AF_UNIX path too long\n"
        )
    return ref


def test_research_wait_surfaces_pending_socket_once_without_publishing(rt):
    ref = _partial(rt, "final", ("n0", "n1"))
    assert rt.wait(1) == {"changed": [ref]}
    rt.acknowledge(rt.pending())
    before = rt.store.heads("main")
    assert rt.wait(0) == {"timeout": True}
    result = json.loads(Research(rt).execute("wait", seconds=1))
    assert result["observation"] == "unverified_tail" and not result["changed"]
    assert "sensitive" not in str(result) and "OtherError" not in str(result)
    preview = result["previews"][ref]
    assert preview["read_only_query"] == dict(tool="experiment", action="status", id="final")
    assert preview["unverified_tail"]["signal_lines"] == {
        n: dict(unix_socket_path_too_long=1) for n in ("n0", "n1")
    }
    assert "loader_ipc" in preview["unverified_tail"]["socket_probe"]
    log = rt.store.root / "search/runs/final/n1/partial-transfer.log"
    log.write_text(log.read_text() * 2)
    assert rt.wait(0.04) == {"timeout": True}
    log.write_text("RuntimeError: sensitive\n")
    assert ref in rt.wait(1)["previews"]
    assert rt.store.heads("main") == before
    assert not rt.pending()


def test_default_job_wait_reports_c10d_warning_without_identifiers_or_settlement(rt):
    _partial(rt, "active")
    _partial(rt, "other")
    folder = rt.store.root / "search/runs/active/n0"
    log = folder / "partial-transfer.log"
    warning = (
        "[W1229 05:21:36.207349354 socket.cpp:764] [c10d] The IPv6 network addresses "
        "of (private-host, 37887) cannot be retrieved "
        "(gai error: -3 - Temporary failure in name resolution)."
    )
    log.write_text(warning + "\n" + warning)
    rt.acknowledge(rt.pending())
    before = rt.store.heads("main")
    tool = Experiment(rt)

    def wait(**kwargs):
        return tool.call("wait", dict(id="active", seconds=0.05, **kwargs))

    for request in (dict(until_settled=True), dict(until_any=["n0"])):
        assert "observation" not in wait(**request)
    response = wait()
    assert response["observation"] == "unverified_tail"
    tail = response["unverified_tail"]
    assert tail["signal_lines"] == {"n0": {"c10d_address_warning": 1}}
    assert tail["address_resolution"]["endpoints"] == ["n0"]
    assert "private-host" not in str(response) and "37887" not in str(response)
    assert "settled" not in response and "other" not in str(response)
    log.write_text((warning + "\n") * 4)
    assert "observation" not in wait()
    assert list(rt.wait(1)["previews"]) == ["attempt/other@1"]
    assert rt.store.heads("main") == before
    assert not rt.pending()


def test_only_specific_transport_lines_interrupt_default_job_wait(rt):
    _partial(rt, "active")
    log = rt.store.root / "search/runs/active/n0/partial-transfer.log"
    log.write_text(
        "RuntimeError: connection failure\n"
        "The IPv4 network addresses of (sample, 12) cannot be retrieved (gai error: -3 - test).\n"
    )
    result = Experiment(rt).call("wait", dict(id="active", seconds=0.03))
    assert "observation" not in result
    tail = result["endpoint_progress"]["unverified_tail"]
    assert tail["signal_lines"] == {"n0": {"RuntimeError": 1}}


def test_wait_ignores_terminal_lost_and_ambiguous_endpoints(rt):
    for name in ("settled", "observation_lost"):
        ref = _partial(rt, name)
        rt.store.record("observer", name, name, {}, sources=[ref])
    _partial(rt, "receipt")
    (rt.store.root / "search/runs/receipt/n0/exit.json").write_text("{}")
    _partial(rt, "ambiguous")
    (rt.store.root / "search/runs/ambiguous/n0/partial-two.log").touch()
    active = _partial(rt, "active")
    rt.acknowledge(rt.pending())
    assert list(rt.wait(1)["previews"]) == [active]
    assert rt.wait(0.05) == {"timeout": True}


def test_wait_keeps_only_coordinator_visible_signals(rt, monkeypatch):
    ref = _partial(rt, "a")
    rt.acknowledge(rt.pending())
    with monkeypatch.context() as context:
        context.setattr(rt, "actor", "worker")
        context.setattr(rt, "pending", lambda: [])
        assert rt.wait(0.05) == {"timeout": True}
    assert ref in rt.wait(1)["previews"]


def test_signal_arriving_during_wait_wakes_coordinator_before_deadline(rt, monkeypatch):
    from types import SimpleNamespace

    from flagscale_agent.react.training import runtime

    ref = _partial(rt, "during")
    log = rt.store.root / "search/runs/during/n0/partial-transfer.log"
    original = log.read_bytes()
    log.write_bytes(b"no complete signal\n")
    rt.acknowledge(rt.pending())
    elapsed = 0.0

    def tick(seconds):
        nonlocal elapsed
        elapsed += seconds
        log.write_bytes(original)

    monkeypatch.setattr(runtime, "time", SimpleNamespace(monotonic=lambda: elapsed, sleep=tick))
    assert ref in rt.wait(300)["previews"]
    assert 0 < elapsed < 300
