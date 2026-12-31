"""Cross-host views use existing versions only."""

from .test_native import call as call
from .test_runtime import rt as rt
from flagscale_agent.react.training import native


def test_inspect_selected_probe_versions_calls_no_transport(call, rt, monkeypatch):
    def original(host, samples=True):
        facts = dict(
            host=host,
            sampled_ns=123,
            devices=dict(returncode=0, stdout="index, uuid, memory.used [MiB]\n0, card-a, 0 MiB\n"),
        )
        if samples:
            facts["compute"] = dict(returncode=0, stdout="gpu_uuid, pid\n")
        return dict(facts=facts)

    one = rt.store.record("main", "probe", "a", original("host-a"))
    two = rt.store.record("main", "probe", "b", original("host-b", False))
    rt.store.record("main", "probe", "a", original("new"), expected=1)
    before = rt.store.heads("main")

    def reject(*args, **kwargs):
        raise AssertionError("unexpected remote operation")

    monkeypatch.setattr(native, "probe", reject)
    monkeypatch.setattr(native.subprocess, "run", reject)
    result = call("experiment", "inspect", refs=[two, one, two])
    assert result["uuids"] == ["card-a"]
    b, a = result["samples"]
    assert a["ref"] == one and a["probe_endpoint"]["hostname"] == "host-a"
    assert b["ref"] == two and b["probe_endpoint"]["hostname"] == "host-b"
    assert a["probe_endpoint"]["processes"] == [] and b["probe_endpoint"]["processes"] is None
    for extra in (dict(ref=one), dict(path=[]), dict(view="raw"), dict(transport=["ssh"])):
        call("experiment", "inspect", refs=[one], **extra, error="without ref")
    call("experiment", "probe", refs=[one], error="inspect")
    call("experiment", "inspect", refs=[], error="exact")
    call("experiment", "inspect", refs=[one, "worker/a@1"], error="exact")
    call("experiment", "inspect", refs=[one, "probe/x@1"], error="no such version")
    assert rt.store.heads("main") == before
