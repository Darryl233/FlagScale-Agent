"""The training guide is independent of generic plan gates. Preserve legacy behavior elsewhere."""

from pathlib import Path

import pytest
import yaml

from flagscale_agent.react.guard import GuardContext
from flagscale_agent.react.guard.plan import PlanGuard
from flagscale_agent.react.guard.plan_review import PlanReviewGuard
from flagscale_agent.react.plan import TaskPlan
from flagscale_agent.react.prompt_builder import SKILL_ROLE_ENV
from flagscale_agent.react.skills import SkillManager
from flagscale_agent.react.tools import ToolRegistry
from flagscale_agent.react.tools.load_skill import LoadSkillTool
from flagscale_agent.react.tools.plan_create import PlanCreateTool
from flagscale_agent.react.tools.plan_status import PlanStatusTool

SKILLS = Path(__file__).resolve().parents[2] / "flagscale_agent/skills"


@pytest.fixture
def template():
    # Preserve a v3 example to exercise generic plans outside the training runtime.
    return yaml.safe_load(Path(__file__).with_name("legacy_plan.yaml").read_text())


def test_training_guide_uses_issue_board():
    manual = LoadSkillTool(SkillManager([str(SKILLS)])).execute(name="training-rsi")
    assert manual.startswith("SUCCESS:")
    for term in ("资源", "初始布局", "基线", "优化点", "波动", "独立复跑", "复现材料",
                 "组合", "试跑", "反馈", "停止理由", "research", "investigation"):
        assert term in manual
    assert "plan_create" not in manual and "plan_update" not in manual


@pytest.mark.parametrize("single_shot", [False, True])
@pytest.mark.parametrize("role", [None, "training-rsi/coordinator"])
def test_native_plan_and_review_depend_on_launch_mode_only(
    tmp_path, monkeypatch, template, single_shot, role
):
    monkeypatch.delenv("FLAGSCALE_PLAN_REVIEW", raising=False)
    monkeypatch.delenv("FLAGSCALE_TASK_ID", raising=False)
    if role:
        monkeypatch.setenv(SKILL_ROLE_ENV, role)
    else:
        monkeypatch.delenv(SKILL_ROLE_ENV, raising=False)

    plan = TaskPlan(str(tmp_path / "plans"))
    tools = ToolRegistry()
    tools.register(PlanCreateTool(plan))
    tools.register(PlanStatusTool(plan))
    review = PlanReviewGuard(plan)
    review.set_single_shot(single_shot)
    assert "steps" in tools.get("plan_create").parameters["required"]
    assert tools.execute("plan_status") == "No active plan."
    result = tools.execute("plan_create", **template)
    assert result.startswith("Plan created.")
    review.check_post(
        GuardContext(
            tool_name="plan_create", tool_args=template, tool_result=result, user_turn_count=1
        )
    )
    saved = plan.get_active()
    assert saved["forbidden"] == template["forbidden"]
    assert len(saved["steps"]) == 10
    for index, supplied in enumerate(template["steps"], start=1):
        native = saved["steps"][index]
        assert native["title"] == supplied["title"]
        assert native["acceptance"] == supplied["acceptance"]
    assert template["steps"][3]["title"] in tools.execute("plan_status", step_id=5)

    verdict = review.check_pre(GuardContext(tool_name="shell", user_turn_count=1))
    if single_shot:
        assert not plan.review_state()
        assert verdict is None
    else:
        assert plan.review_state() == TaskPlan.REVIEW_PENDING
        assert verdict.reason == "execution_before_plan_review"

    incomplete = PlanGuard(task_plan=plan).check_pre(
        GuardContext(assistant_text="[TASK_COMPLETE]", llm_responded=True, user_turn_count=1)
    )
    assert incomplete.reason == "completion_with_open_plan_steps"
