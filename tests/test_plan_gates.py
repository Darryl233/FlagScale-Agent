"""Tests for the two gates landed from user-approved proposals.

- prop_02a98af5: a [TASK_COMPLETE] marker is refused while the active plan still
  has open steps (or a done step whose declared acceptance has no evidence).
- prop_1da25bd7: in an interactive session a freshly created plan is handed to
  the user for review before any executing tool runs; approval is accepted only
  from a LATER user turn than the one that wrote (or last revised) the plan.

Both are exercised through GuardRegistry where the kernel path matters (override
release, owner tagging), so a wiring break shows up here, not in production.
"""

import pytest

from flagscale_agent.react.guard import GuardContext, GuardRegistry
from flagscale_agent.react.guard.plan import PlanGuard
from flagscale_agent.react.guard.plan_review import PlanReviewGuard
from flagscale_agent.react.plan import TaskPlan
from flagscale_agent.react.tools.plan_update import PlanUpdateTool


def ctx(**kw):
    base = dict(tool_name="", tool_args={}, tool_result=None, assistant_text="",
                llm_responded=False, user_turn_count=1)
    base.update(kw)
    return GuardContext(**base)


def reason(v):
    return None if v is None else v.reason


@pytest.fixture
def plan(tmp_path):
    p = TaskPlan(str(tmp_path / "plans"))
    p.create("probe plan",
             [{"title": "step one", "acceptance": ["prints ok"]}, "step two"],
             session_id="t")
    return p


# ── prop_02a98af5: completion gate ─────────────────────────────────────────
def test_completion_blocked_while_steps_open(plan):
    v = PlanGuard(task_plan=plan).check_pre(
        ctx(assistant_text="all shipped\n[TASK_COMPLETE]", llm_responded=True))
    assert reason(v) == "completion_with_open_plan_steps"
    assert v.overridable is True, "a non-overridable completion block livelocked weak models"


def test_completion_allowed_once_every_step_is_closed(plan):
    plan.update_step(1, "done", verification=["ran it: prints ok"])
    plan.update_step(2, "done")
    assert PlanGuard(task_plan=plan).check_pre(
        ctx(assistant_text="done\n[TASK_COMPLETE]", llm_responded=True)) is None


def test_completion_blocked_when_done_step_has_no_evidence(plan):
    plan.update_step(1, "done", verification=[])
    plan.update_step(2, "done")
    v = PlanGuard(task_plan=plan).check_pre(
        ctx(assistant_text="[TASK_COMPLETE]", llm_responded=True))
    assert reason(v) == "completion_with_open_plan_steps"
    assert "no recorded evidence" in v.message


@pytest.mark.parametrize("text,llm_responded", [
    ("the agent quoted [TASK_COMPLETE] in prose", True),   # mention, not a marker
    ("[TASK_COMPLETE]", False),                            # stale history text
    ("[NEED_USER_INPUT]", True),                           # waiting is legal
])
def test_completion_gate_ignores_non_markers(plan, text, llm_responded):
    assert PlanGuard(task_plan=plan).check_pre(
        ctx(assistant_text=text, llm_responded=llm_responded)) is None


def test_completion_gate_silent_without_a_plan(tmp_path):
    empty = TaskPlan(str(tmp_path / "plans"))
    assert PlanGuard(task_plan=empty).check_pre(
        ctx(assistant_text="[TASK_COMPLETE]", llm_responded=True)) is None


# ── prop_1da25bd7: plan review gate ────────────────────────────────────────
def _armed(plan, user_turn=3):
    g = PlanReviewGuard(task_plan=plan)
    v = g.check_post(ctx(tool_name="plan_create", tool_result="Plan 'x' created",
                         user_turn_count=user_turn))
    return g, v


def test_plan_create_arms_the_gate(plan):
    g, v = _armed(plan)
    assert v is not None and v.action == "inject"
    assert plan.review_state() == TaskPlan.REVIEW_PENDING
    assert plan.review_baseline() == 3


def test_pending_blocks_execution_but_not_reading_or_plan_edits(plan):
    g, _ = _armed(plan)
    assert reason(g.check_pre(ctx(tool_name="shell", tool_args={"command": "ls"},
                                  user_turn_count=3))) == "execution_before_plan_review"
    assert reason(g.check_pre(ctx(tool_name="write_file", user_turn_count=3))) == "execution_before_plan_review"
    assert g.check_pre(ctx(tool_name="read_file", user_turn_count=3)) is None
    assert g.check_pre(ctx(tool_name="plan_update",
                            tool_args={"action": "add_steps"}, user_turn_count=3)) is None


def test_self_approval_in_the_creating_turn_is_refused(plan):
    g, _ = _armed(plan, user_turn=3)
    assert reason(g.check_pre(ctx(tool_name="plan_update",
                                  tool_args={"action": "approve"},
                                  user_turn_count=3))) == "approve_without_new_user_turn"


def test_revision_rearms_the_gate_against_the_next_user_turn(plan):
    g, _ = _armed(plan, user_turn=3)
    # user replies "change X" (turn 4) and the agent revises
    g.check_post(ctx(tool_name="plan_update", tool_args={"action": "add_steps"},
                     user_turn_count=4))
    assert plan.review_baseline() == 4
    assert reason(g.check_pre(ctx(tool_name="plan_update",
                                  tool_args={"action": "approve"},
                                  user_turn_count=4))) == "approve_without_new_user_turn"
    assert g.check_pre(ctx(tool_name="plan_update",
                            tool_args={"action": "approve"}, user_turn_count=5)) is None


def test_approved_plan_releases_execution(plan):
    g, _ = _armed(plan, user_turn=3)
    plan.approve_review(user_turn=4, note="user said go")
    assert plan.review_state() == TaskPlan.REVIEW_APPROVED
    assert g.check_pre(ctx(tool_name="shell", user_turn_count=4)) is None


def test_single_shot_and_env_switch_disable_the_gate(plan, monkeypatch):
    g, _ = _armed(plan)
    g.set_single_shot(True)
    assert g.check_pre(ctx(tool_name="shell", user_turn_count=3)) is None
    g.set_single_shot(False)
    monkeypatch.setenv("FLAGSCALE_PLAN_REVIEW", "off")
    assert PlanReviewGuard(task_plan=plan).check_pre(
        ctx(tool_name="shell", user_turn_count=3)) is None


def test_approve_action_is_in_the_tool_schema(plan):
    # If the action is not in the enum the model can never call it, and the gate
    # has no exit other than an override.
    tool = PlanUpdateTool(plan)
    assert "approve" in tool.parameters["properties"]["action"]["enum"]
    out = tool.execute(action="approve")
    assert "APPROVED" in out
    assert plan.review_state() == TaskPlan.REVIEW_APPROVED


# ── registry path (how the kernel actually consults guards) ────────────────
def test_registry_surfaces_review_block_and_override_releases_it(plan):
    g, _ = _armed(plan, user_turn=2)
    reg = GuardRegistry()
    reg.register(g)
    reg.register(PlanGuard(task_plan=plan))

    v = reg.check_pre(ctx(tool_name="shell", tool_args={"command": "ls"}, user_turn_count=2))
    assert v is not None and v.action == "block"
    assert "blocked by guard: plan_review" in v.message

    # kernel._build_ctx publishes the reason on the context, not inside tool_args
    v2 = reg.check_pre(ctx(tool_name="shell", tool_args={"command": "ls"},
                           override_reason="user approved this out of band",
                           user_turn_count=2))
    assert v2 is None


def test_registry_fires_the_completion_gate(plan):
    reg = GuardRegistry()
    reg.register(PlanGuard(task_plan=plan))
    v = reg.check_pre(ctx(assistant_text="all done\n[TASK_COMPLETE]", llm_responded=True))
    assert v is not None and v.reason == "completion_with_open_plan_steps"
