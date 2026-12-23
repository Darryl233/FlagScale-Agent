"""Check the Skill's example arguments against the ordinary FlagScale-Agent tools."""

import re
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
    # Only the test reads the example programmatically. At runtime the main
    # agent supplies these arguments after reading the loaded Skill.
    manual = LoadSkillTool(SkillManager([str(SKILLS)])).execute(name="training-rsi")
    assert manual.startswith("SUCCESS:")
    [block] = re.findall(r"^```yaml\n(.*?)^```$", manual, re.M | re.S)
    data = yaml.safe_load(block)
    assert set(data) == {"title", "steps", "forbidden"}
    assert len(data["steps"]) == 7
    assert all(s["title"] and s["acceptance"] for s in data["steps"])
    assert all(item.keys() == {"action", "why", "instead"} for item in data["forbidden"])
    return data


def test_standard_plan_preserves_search_and_independent_validation(template):
    phases = ["资源", "初始布局", "基线", "优化点", "波动", "独立复跑", "复现材料"]
    for step, evidence in zip(template["steps"], phases):
        assert evidence in " ".join(step["acceptance"])
    search = " ".join(template["steps"][3]["acceptance"])
    assert all(word in search for word in ("组合", "试跑", "反馈", "停止理由"))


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
