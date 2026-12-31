"""A retry reminder is bound to the last relevant submission, never to an experiment name."""

import pytest

from flagscale_agent.react.training.retry_review import retry_review


def plan(run, port="29751", *, purpose="training", devices=None):
    return dict(
        id=run,
        devices=devices or ["private:0", "private:1"],
        purpose=purpose,
        jobs={
            node: dict(
                directory=f"/receipts/{run}",
                expected_host=f"host-{node}",
                argv=[
                    "env",
                    "MBS=1",
                    "bash",
                    "/private/launch.sh",
                    run,
                    node,
                    str(rank),
                    port,
                    "6",
                    "--seq-length",
                    "8192",
                ],
            )
            for rank, node in enumerate(("east", "west"))
        },
    )


def history(spec, code=1):
    run = spec["id"]
    attempt = dict(ref=f"attempt/{run}@1", data={k: v for k, v in spec.items() if k != "id"})
    if code is None:
        return [attempt]
    receipts = dict(east=dict(exit_code=0), west=dict(exit_code=code))
    return [
        dict(ref=f"settled/{run}@1", data=dict(receipts=receipts)),
        attempt,
    ]


def test_retry_on_one_nonzero_endpoint_is_keyed_to_evidence_only():
    prior = history(plan("s5"))
    prior[-1]["inputs"] = {"input": ["question/why@2", "prediction/cost@1"]}
    incoming = plan("s6", "29752")
    incoming.pop("purpose")
    incoming["devices"].reverse()
    key, note = retry_review(incoming, prior)
    assert "settled/s5@1" in note and "experiment.diagnose(id=s5)" in note
    assert "research.related(ref=attempt/s5@1, upstream=true)" in note
    assert "question/why@2" in note and "prediction/cost@1" in note
    assert "未知" in note and "复测" in note
    assert all(value not in note + key for value in ("private", "MBS", "29751", "29752"))
    # Different IDs, polling and other groups must not earn a second interruption.
    proposed = plan("s7", "29753")
    unrelated = history(plan("other", devices=["other:0", "other:1"]), 0)
    unrelated += history(plan("profile", purpose="profile"))
    assert retry_review(proposed, unrelated + prior) == (key, note)
    recent_key, recent_note = retry_review(proposed, history(incoming) + prior)
    assert recent_key != key and "settled/s6@1" in recent_note


def test_pending_is_not_evidence_of_failure():
    spec = plan("old")
    incoming = plan("new")
    key, note = retry_review(incoming, history(spec, None))
    assert "experiment.status(id=old)" in note and "attempt/old@1" in note
    assert "非零" not in note and "diagnose" not in note
    assert key != retry_review(incoming, history(spec, -9))[0]


def test_success_ends_the_retry_series_even_for_identical_retests():
    rows = history(plan("a1"))
    for name in ("a2", "b1", "b2"):
        rows = history(plan(name), 0) + rows
    assert retry_review(plan("a3"), rows) is None


@pytest.mark.parametrize("purpose", ["profile", "probe", "diagnostic", "microbenchmark"])
def test_only_training_is_reviewed(purpose):
    assert retry_review(plan("new", purpose=purpose), history(plan("old"))) is None
    assert retry_review(plan("new"), history(plan("old", purpose=purpose))) is None


@pytest.mark.parametrize("index,value", [(1, "MBS=2"), (3, "/launch2.sh"), (8, "8"), (10, "16384")])
def test_changed_settings_on_even_one_endpoint_are_not_a_retry(index, value):
    incoming = plan("new")
    incoming["jobs"]["west"]["argv"][index] = value
    assert retry_review(incoming, history(plan("old"))) is None


def test_positional_number_change_must_be_shared_by_all_endpoints():
    incoming = plan("new", "29799")
    incoming["jobs"]["west"]["argv"][7] = "29800"
    assert retry_review(incoming, history(plan("old"))) is None


def test_incomplete_or_different_declarations_do_not_establish_a_match():
    rows = history(plan("old"))
    incoming = plan("new")
    for devices in (["private:0"], ["d", "d"], [], None):
        assert retry_review(dict(incoming, devices=devices), rows) is None
    incoming["jobs"]["west"]["expected_host"] = "other"
    assert retry_review(incoming, rows) is None
    incoming["jobs"].pop("west")
    assert retry_review(incoming, rows) is None
    assert retry_review(plan("new"), []) is None


@pytest.mark.parametrize("flag", ["--master-port=", "--master_port ", "MASTER_PORT="])
def test_explicit_launch_port_is_distinct_from_other_numeric_arguments(flag):
    old, new = plan("old"), plan("new")
    for spec, port in ((old, "29500"), (new, "29501")):
        for job in spec["jobs"].values():
            job["argv"] = ["torchrun", *(flag + port).split(), "train.py", "--steps", "5000"]
    assert retry_review(new, history(old))
    new["jobs"]["west"]["argv"][-1] = "5001"
    assert retry_review(new, history(old)) is None
