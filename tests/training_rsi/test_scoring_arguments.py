"""An explicit task row is shared across submission, asynchronous measurement and replay."""

import hashlib
import json
import sys

import pytest

from .test_measurement_streams import HEADER, OPTIONS, PREFIX, logs
from .test_pasted_roles import TWO_NODE_BRIEF, agent as agent, paste
from flagscale_agent.react.training import measurements, workflow
from flagscale_agent.react.training.native import Experiment, Measure
from flagscale_agent.react.training.runtime import TrainingRuntime
from flagscale_agent.react.training.store import Store

arguments = measurements.arguments
RULE = {"attention_dropout": "0.0", "hidden_dropout": "0.0", "timing_log_level": "0"}
FLAGS = ["--attention-dropout=0", "--hidden-dropout", "0.0", "--timing-log-level", "0"]
TABLE = [
    "----- arguments -----",
    "  attention_dropout ..... 0.0",
    "  hidden_dropout ..... 0.0",
    "  timing_log_level ..... 0",
    "----- end of arguments -----",
]


def test_two_briefs_agree():
    for path in (TWO_NODE_BRIEF, TWO_NODE_BRIEF.with_name("CONTAINER.md")):
        brief = path.read_text()
        assert arguments.requirements(brief.splitlines()) == RULE
        assert "--attention-dropout 0.0 --hidden-dropout 0.0 --timing-log-level 0" in brief


def test_only_initial_plain_task_lines_can_set_the_rule():
    rule = "| 计分必传参数 | `hidden_dropout=0.2` |"
    messages = [
        {"role": "user", "_skill": "example", "content": rule},
        {"role": "tool", "content": rule},
        {"role": "user", "content": f"~~~\n{rule}\n~~~"},
        {"role": "user", "content": rule},
    ]
    assert not arguments.requirements(workflow._plain_lines(workflow.initial_task(messages)))
    assert arguments.requirements([rule]) == {"hidden_dropout": "0.2"}
    with pytest.raises(ValueError, match="一行"):
        arguments.requirements([rule, rule])


def test_legacy_ledger_does_not_inherit_new_scoring_rules(tmp_path):
    store = Store(tmp_path, "task", "legacy")
    store.prepare()
    with store.connection(write=True) as db:
        db.execute("DROP TABLE tr_scope")
        db.execute("CREATE TABLE tr_scope (session TEXT PRIMARY KEY)")
        db.execute("INSERT INTO tr_scope VALUES ('legacy')")
    assert store.required_arguments() == {}


def test_task_scope_submission_and_replay(agent, tmp_path, monkeypatch):
    paste(agent, TWO_NODE_BRIEF.read_text())
    rt = agent._training
    rt.ensure()
    assert rt.store.required_arguments() == RULE
    restored = TrainingRuntime(rt.session_dir)
    restored.ensure()
    assert restored.store.required_arguments() == RULE
    assert (
        Store(rt.store.root, rt.store.task, rt.session, actor="worker").required_arguments() == RULE
    )

    exp = Experiment(rt)
    lease = dict(owner="main", devices=["test-" + tmp_path.name])
    jobs = {"a": {"argv": ["train", *FLAGS]}, "b": {"argv": ["train", *FLAGS[:-2]]}}
    error = exp.execute("submit", id="omitted", jobs=jobs, **lease)
    assert "b 启动命令" in error and "timing_log_level" in error
    assert not rt.store.history("attempt/omitted")

    # A launcher can accept the correct flags and still override them internally.
    from flagscale_agent.react.training import observer

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setitem(
        observer.lease.__globals__, "LOCK_DIR", tmp_path / ".flagscale/training-rsi/locks"
    )
    assert not exp.execute("acquire", **lease).startswith("ERROR")
    for run, rate in (("bad", "0.1"), ("good", "0.0")):
        body = "\n".join([*TABLE, HEADER]).replace(
            "hidden_dropout ..... 0.0", "hidden_dropout ..... " + rate
        )
        argv = [sys.executable, "-c", f"print({body!r})", *FLAGS]
        submitted = exp.execute("submit", id=run, jobs={"train": {"argv": argv}}, **lease)
        assert not submitted.startswith("ERROR"), submitted
        waited = exp.execute("wait", id=run, seconds=12, until_settled=True)
        assert "settled" in json.loads(waited), waited
        result = Measure(restored).execute("training", experiment=run, **OPTIONS)
        if run == "bad":
            assert result.startswith("ERROR") and "hidden_dropout" in result
            assert not rt.store.history("measurement/bad")
        else:
            assert not result.startswith("ERROR"), result
            record, _ = measurements.Replay(restored.store).verify("measurement/good@1")
            assert record["evidence"]["scoring_arguments"]["required"] == RULE
    assert not exp.execute("release", **lease).startswith("ERROR")


def test_numeric_comparison_and_shell_launch():
    shell = ["bash", "-c", "set -eu\nexec train " + " ".join(FLAGS) + " ;"]
    arguments.check_launch({"a": {"argv": shell}}, RULE)
    for flags in [FLAGS + FLAGS[:1], FLAGS[:-1] + ["2"], FLAGS + ["--hidden-dropout=0.1"]]:
        with pytest.raises(ValueError, match="计分必传参数"):
            arguments.check_launch({"job": {"argv": ["train", *flags]}}, RULE)
    with pytest.raises(ValueError, match="计分必传参数"):
        arguments.requirements(["| 计分必传参数 | `hidden_dropout=NaN` |"])
    assert arguments.requirements(["| 模型 | `hidden_dropout=0.1` |"]) == {}


def test_rank_zero_arguments_and_step_logger_can_be_different(tmp_path):
    paths = logs(tmp_path, zero=[PREFIX + line for line in TABLE], train=[HEADER])
    result, _ = measurements.analyze(paths, OPTIONS, [], required_arguments=RULE)
    proof = result["evidence"]["scoring_arguments"]
    assert proof["observed"]["zero"]["hidden_dropout"] == dict(line=3, value="0.0")
    assert result["logs"]["zero"] == hashlib.sha256(paths["zero"].read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="megatron"):
        measurements.analyze(paths, dict(OPTIONS, adapter="jsonl"), [], required_arguments=RULE)


@pytest.mark.parametrize(
    "bad",
    [
        [],
        TABLE[:-1],
        TABLE[1:],
        TABLE + TABLE,
        [TABLE[0], *TABLE[2:]],
        [TABLE[0], TABLE[1], *TABLE[1:]],
        [TABLE[0], "  attention_dropout ..... 1e-99", *TABLE[2:]],
        [TABLE[0], "  attention_dropout ..... NaN", *TABLE[2:]],
    ],
)
def test_unverified_logs_cannot_score(tmp_path, bad):
    paths = logs(tmp_path, train=[*bad, HEADER])
    with pytest.raises(ValueError, match="参数"):
        measurements.analyze(paths, OPTIONS, [], required_arguments=RULE)
    # Unscored inspection and tasks without a rule still work.
    measurements.analyze(paths, OPTIONS, [])


def test_a_second_table_cannot_contradict_rank_zero(tmp_path):
    paths = logs(
        tmp_path,
        train=[*TABLE, HEADER],
        other=[*TABLE[:3], "  timing_log_level ..... 2", TABLE[-1]],
    )
    with pytest.raises(ValueError, match="other .*timing_log_level"):
        measurements.analyze(paths, OPTIONS, [], required_arguments=RULE)
