"""Acceptance failures should survive pointer clipping and repeat polls."""

import shlex
import sys

from flagscale_agent.react.multi_agent import dispatch, reunite
from flagscale_agent.react.multi_agent.contract import Contract
from flagscale_agent.react.multi_agent.ledger import REJECTED, REPORTED, RUNNING, TaskLedger


def reported(tmp_path, script):
    ledger = TaskLedger(str(tmp_path / "tasks"))
    contract = Contract.build(
        goal="check an isolated fixture",
        constraints={"writable": [str(tmp_path)]},
        acceptance=[
            {"check": "true"},
            {"check": shlex.join([sys.executable, "-I", "-B", "-c", script])},
        ],
        output_ptr=str(tmp_path / "artifact"),
    )
    ledger.create(contract)
    ledger.transition(contract.id, RUNNING)
    ledger.transition(contract.id, REPORTED)
    ledger.write_result(contract.id, {"claim": {"goal_met": True}})
    return ledger, contract.id


def test_long_malformed_predicate_keeps_its_diagnostic_on_repoll(tmp_path, monkeypatch):
    ledger, key = reported(tmp_path, "padding = '" + "x" * 900 + "'; nums = [0)]")
    verdict = reunite.check_result(ledger, key)
    assert not verdict.passed and verdict.status == REJECTED and verdict.claim_divergence
    assert "SyntaxError" in verdict.checks[1].stdout_tail
    saved = ledger.get(key).history
    assert "SyntaxError" in saved[-1]["note"]
    assert "SyntaxError" in dispatch._clip(verdict.note)
    assert "check #2" in verdict.note
    assert "padding" not in verdict.note

    def unexpected_run(*args, **kwargs):
        raise AssertionError("terminal polls must not run acceptance checks")

    monkeypatch.setattr(reunite, "_run_one_check", unexpected_run)
    repeat = reunite.PollTasksTool(ledger=ledger).execute(action="check", task_id=key)
    assert "SyntaxError" in repeat
    assert ledger.get(key).history == saved


def test_failure_keeps_end_of_long_output_in_short_summary(tmp_path):
    ledger, key = reported(tmp_path, "print('x' * 3000 + ' END_MARKER'); raise SystemExit(7)")
    verdict = reunite.check_result(ledger, key)
    assert verdict.status == REJECTED and verdict.checks[1].exit_code == 7
    assert "END_MARKER" in dispatch._clip(verdict.note)
    assert len(verdict.note) < 500
