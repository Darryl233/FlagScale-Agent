"""An ID equality check does not certify sampled or declared parameter coverage."""

import pytest

from .test_measurement_streams import HEADER, OPTIONS, PREFIX, UPDATE, event, logs
from .test_native import CONTROL, LEASE, SETTINGS, call as call, launch, log, rt as rt
from .test_replica_updates import check, records
from flagscale_agent.react.training import measurements as m
from flagscale_agent.react.training.reporting import measurement_scope
from flagscale_agent.react.training.research_guard import ResearchGuard
from flagscale_agent.react.training.runtime import handoff_records

SAMPLE = dict(
    kind="initial_identity",
    initial_id="init",
    scope="sampled",
    method="head64-f32",
    phase="model creation",
    observed_numel=64,
    total_numel=65,
)


def test_declared_scope_does_not_upgrade_an_id_or_change_comparison(tmp_path):
    def measure(marker=None, control=None):
        paths = logs(
            tmp_path,
            train=[PREFIX + HEADER, event(UPDATE)],
            peer=[event(marker)] if marker else [],
        )
        options = dict(OPTIONS, atol=0, rtol=0) if control else OPTIONS
        return m.analyze(paths, options, [], control)

    base = measure()
    assert "initial_identity" not in base[0]["evidence"]
    full = dict(SAMPLE, observed_numel=65, scope="full_declared", inventory_id="q")
    trial, _ = measure(full, base)
    assert trial["status"] == "checked" and trial["workload_complete"]
    assert measurement_scope(trial)["initial_identity"] == dict(
        observed="full_declared", reference="unknown", verification="id_only"
    )
    marker = trial["evidence"]["initial_identity"]
    assert marker["source"] == dict(endpoint="peer", line=1, stream="default7", iteration=None)
    assert marker["inventory_id"] == "q" and marker["total_numel"] == 65
    partial, _ = measure(dict(SAMPLE, scope="unknown"), base)
    assert measurement_scope(partial)["initial_identity"] == dict(
        observed="partial", reference="unknown", verification="id_only", diagnostic_only=True
    )
    assert partial["performance"] == trial["performance"]
    assert partial["numerical"] == trial["numerical"]


def test_replica_global_initial_identity_is_bound_and_visible_without_counts(tmp_path):
    marker = dict(
        kind="initial_identity", initial_id="p", method="head", phase="pre", scope="sampled"
    )
    base = check(tmp_path, records(dp=2, copies=2), extra=[event(marker)])
    trial, _ = check(tmp_path, records(dp=1), base)
    assert trial["status"] == "checked" and trial["workload_complete"]
    assert measurement_scope(trial)["initial_identity"] == dict(
        observed="unknown", reference="sampled", verification="id_only", diagnostic_only=True
    )
    assert (
        trial["evidence"]["reference_initial_identity"] == base[0]["evidence"]["initial_identity"]
    )
    with pytest.raises(ValueError, match="initial_id"):
        check(tmp_path, records(initial="q"), extra=[event(marker)])
    with pytest.raises(ValueError, match="separate initial_identity"):
        check(tmp_path, [dict(r, initial_scope="sampled") for r in records()])


@pytest.mark.parametrize(
    "change",
    [
        dict(scope="proved"),
        dict(scope="full_declared"),
        dict(initial_id=""),
        dict(observed_numel=True),
        dict(observed_numel=66),
        dict(total_numel=0),
        dict(observed_numel=-1),
        dict(method=""),
        dict(phase=None),
        dict(inventory_id=[]),
        dict(verified=True),
    ],
)
def test_bad_markers_are_rejected(tmp_path, change):
    text = log() + "\n" + event(dict(SAMPLE, **change), "")
    with pytest.raises(ValueError, match="initial_identity"):
        m.analyze(logs(tmp_path, a=text.splitlines()), SETTINGS, ["d"])


def test_conflicts_and_missing_ids_do_not_silently_pass(tmp_path):
    marker = event(SAMPLE, "")
    for bad in (
        log().replace('"initial_id": "init", ', "", 1),
        log().replace('"initial_id": "init"', '"initial_id": "old"', 1),
        log() + "\n" + marker,
        log().replace('"initial_id":', '"initial_scope": "sampled", "initial_id":'),
    ):
        with pytest.raises(ValueError, match="initial_identity"):
            m.analyze(logs(tmp_path, a=[*bad.splitlines(), marker]), SETTINGS, ["d"])
    glued = event(UPDATE) + marker
    with pytest.raises(ValueError, match="ambiguous initial_identity"):
        m.analyze(logs(tmp_path, train=[PREFIX + HEADER, glued]), OPTIONS, [])


def test_native_replay_and_pair_qualification_on_sampled_control(call, rt, monkeypatch):
    launch(call, "base", log() + "\n" + event(SAMPLE, ""))
    base = call("measure", "training", experiment="base", **SETTINGS)
    members = []
    for name, ms in (("a", 8), ("b", 6)):
        launch(call, name, log(ms=ms))
        trial = call("measure", "training", experiment=name, **SETTINGS, **CONTROL)
        assert trial["workload_complete"] and trial["status"] == "checked"
        assert trial["scope"]["initial_identity"]["reference"] == "sampled"
        assert call("measure", "verify", observed=trial["ref"]) == trial
        members.append([trial["ref"], name.upper()])
    windows = handoff_records(rt.store.heads("main"))["measurement_windows"]
    assert windows[base["ref"]]["initial_identity"]["observed"] == "sampled"
    assert windows[trial["ref"]]["initial_identity"] == trial["scope"]["initial_identity"]
    delta = call("research", "compare", observed=trial["ref"], reference=members[0][0])
    assert delta["diagnostic_only"] and delta["delta"]
    call("measure", "pairs", groups=[members], id="pair", error="diagnostic_only=true")
    diagnostic = call("measure", "pairs", groups=[members], diagnostic_only=True)
    assert not rt.store.history("comparison/pair")
    assert diagnostic["diagnostic_only"]
    assert diagnostic["initial_identity"][members[0][0]]["reference"] == "sampled"
    assert diagnostic["step_reduction_percent"] == 25
    assert diagnostic["equal_work_throughput_gain_percent"] == pytest.approx(100 / 3)
    markdown = call("report", "generate")["markdown"]
    assert "仅比对 ID，本次覆盖未知，参考抽样，仅诊断" in markdown
    assert "等工作量吞吐变化" not in markdown
    call("experiment", "release", **LEASE)
    # Fingerprint mismatch invalidates both the control and derived measurements.
    monkeypatch.setitem(m.PARSER_VERSIONS, "observations", "other-version")
    for ref in (base["ref"], trial["ref"]):
        call("measure", "verify", observed=ref, error="evidence or parser changed")


def test_declared_full_is_id_only_and_partial_trial_reaches_both_guard_views(call, rt):
    launch(call, "base", log())
    base = call("measure", "training", experiment="base", **SETTINGS)
    for name, count in (("full_declared", 65), ("unknown", 64)):
        marker = dict(SAMPLE, scope=name, observed_numel=count)
        launch(call, name, log() + "\n" + event(marker, ""))
        trial = call("measure", "training", experiment=name, **SETTINGS, **CONTROL)
        group = [[[base["ref"], "A"], [trial["ref"], "B"]]]
        if name == "full_declared":
            pair = call("measure", "pairs", id="claim", groups=group)
            assert pair["initial_identity"][trial["ref"]] == dict(
                observed="full_declared", reference="unknown", verification="id_only"
            )
            assert "不能证明" in pair["throughput_scope"]
    call("measure", "pairs", groups=group, id="limited", error="diagnostic_only=true")
    guard = rt.research_guard = ResearchGuard(rt, lambda _: None, lambda: "")
    for extra in (CONTROL, {}):
        call("measure", "verify", observed=trial["ref"], window=[1, 2], **extra)
    notes = guard.packet(rt.store.heads("main"), "finish")["decisions"]["diagnostic_windows"]
    assert len(notes) == 2
    for note in notes:
        assert note["initial_identity"] == dict(
            observed="partial", reference="unknown", verification="id_only", diagnostic_only=True
        )
    call("experiment", "release", **LEASE)
