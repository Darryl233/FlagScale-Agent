"""A rejected comparison must stay rejected and preserve its diagnostic evidence."""

import json

from .test_native import LEASE, SETTINGS, call as call, launch, log
from .test_runtime import rt as rt
from flagscale_agent.react.training.reporting import pair_request_scope


def test_invalid_group_keeps_the_original_failure():
    for request in (None, [1], [["a"]], [[["ref", "B"]]], [[["measurement/a@1", "A"]]]):
        assert not pair_request_scope([], request)


def test_rejected_workload_shows_caller_order_and_all_missing_fields(call, rt):
    refs = []
    for key in ("first", "second", "third", "fourth"):
        launch(call, key, log(evidence=False))
        refs.append(call("measure", "training", experiment=key, **SETTINGS)["ref"])
    call("experiment", "release", **LEASE)
    a, b, c, d = refs
    groups = [[[a, "A"], [b, "B"]], [[d, "B"], [c, "A"]]]
    before = rt.store.heads("main")
    for params in ({"id": "compare"}, {"diagnostic_only": True}):
        error = call("measure", "pairs", groups=groups, error="incomplete workload", **params)
        audit = json.loads(error.split("pair_request_scope=")[1])
        assert audit["comparison_written"] is False and "step_reduction_percent" not in audit
        assert audit["requested_arms"] == list("ABBA")
        assert audit["submitted_arms"] == list("ABAB")
        assert audit["measurement_order"]["submitted_order"] == refs
        assert audit["measurement_order"]["source_order"] == [a, b, d, c]
        assert set(audit["incomplete_workload"]) == set(refs)
        assert all("sample_id" in side["missing"] for side in audit["incomplete_workload"].values())
        assert not audit["failed_steps"]
    assert before == rt.store.heads("main")
    duplicates = pair_request_scope(before, [groups[0], groups[0]])
    assert duplicates["repeated_attempt_positions"] == {
        "attempt/first@1": [1, 3],
        "attempt/second@1": [2, 4],
    }
    assert duplicates["submitted_arms"] is None
    assert not duplicates["comparison_written"]
    assert not pair_request_scope(before, [[[a, "A"], ["measurement/stale@1", "B"]]])


def test_same_attempt_with_two_ids_does_not_hide_missing_digest_or_count_as_repeat(call, rt):
    refs = []
    for key in ("left", "trial", "right"):
        launch(call, key, log())
        refs.append(call("measure", "training", experiment=key, **SETTINGS)["ref"])
    alias = call("measure", "training", experiment="trial", id="recheck", **SETTINGS)["ref"]
    call("experiment", "release", **LEASE)
    a, b, c = refs
    before = rt.store.heads("main")
    for second in (b, alias):
        groups = [[[a, "A"], [b, "B"]], [[second, "B"], [c, "A"]]]
        error = call(
            "measure", "pairs", groups=groups, diagnostic_only=True, error="repeated attempt"
        )
        view = json.loads(error.split("pair_request_scope=")[1])
        assert view["repeated_attempt_positions"] == {"attempt/trial@1": [2, 3]}
        assert view["requested_arms"] == list("ABBA")
        assert view["submitted_arms"] is None and not view["comparison_written"]
        assert "step_reduction_percent" not in view
        assert "implementation_gaps" not in view
        # Cover the combination of missing output and duplicate request, without changing the ledger.
        copy = [
            dict(row, data=dict(row["data"], evidence={"implementations": {"a": "only"}}))
            if row["ref"] == b
            else row
            for row in before
        ]
        summary = pair_request_scope(copy, groups)
        assert summary["implementation_gaps"] == {b: {"missing": ["b"], "unexpected": []}}
        assert summary["repeated_attempt_positions"] == view["repeated_attempt_positions"]
    assert before == rt.store.heads("main")
