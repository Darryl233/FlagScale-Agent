"""Session-local system roles can only come from a selected built-in Skill."""

import pytest

from flagscale_agent.react import prompt_builder
from flagscale_agent.react.history import HistoryManager
from flagscale_agent.react.prompt_builder import SKILL_ROLE_ENV, PromptBuilder
from flagscale_agent.react.skills import SkillManager


@pytest.fixture
def bundled(tmp_path, monkeypatch):
    for key in (SKILL_ROLE_ENV, "FLAGSCALE_TASK_ID"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("FLAGSCALE_HOME", str(tmp_path / "state"))
    root = tmp_path.resolve() / "bundled"
    monkeypatch.setattr(prompt_builder, "_BUILTIN_SKILLS", root)
    skill = root / "sample"
    prompts = skill / "system_prompts"
    prompts.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: sample\ndescription: example\nmetadata:\n  flagscale:\n"
        "    main_role: lead\n    worker_roles: [author, editor]\n---\nmanual only"
    )
    for role in ("common", "lead", "author", "editor"):
        (prompts / f"{role}.md").write_text(f"installed {role}")
    return root


def test_generic_declaration_and_native_roles(bundled):
    manager = SkillManager([str(bundled)])
    a, b = PromptBuilder(manager), PromptBuilder(manager)
    assert a.activate_skill("sample")
    h = HistoryManager()
    a.refresh(h, {})
    assert f"Active skill directory on this host: {str(bundled / 'sample')!r}" in h.messages[0]["content"]
    assert "installed common\n\ninstalled lead" in h.messages[0]["content"]
    assert "manual only" not in h.messages[0]["content"]
    assert "installed editor" not in h.messages[0]["content"]
    assert a.bind_worker_role({"role": "editor"})["skill_role"] == "sample/editor"
    for entry in ({"role": "reviewer"}, {"reviewer": True}, {"skill_role": "sample/author"}):
        assert a.bind_worker_role(entry) == entry
    for invalid in (
        {},
        {"role": "lead"},
        {"role": "invented"},
        {"role": "editor", "skill_role": "sample/author"},
    ):
        with pytest.raises(ValueError):
            a.bind_worker_role(invalid)
    b.refresh(h, {})
    assert b.bind_worker_role({}) == {}
    assert "installed common" not in h.messages[0]["content"]
    assert "Active skill directory on this host:" not in h.messages[0]["content"]


def test_external_override_cannot_activate_bundled_role(bundled, tmp_path):
    external = tmp_path / "external/sample"
    external.mkdir(parents=True)
    (external / "SKILL.md").write_bytes((bundled / "sample/SKILL.md").read_bytes())
    manager = SkillManager([str(bundled), str(external.parent)])
    assert not PromptBuilder(manager).activate_skill("sample")


def test_invalid_worker_prompt_refuses_whole_declaration(bundled):
    builder = PromptBuilder(SkillManager([str(bundled)]))
    (bundled / "sample/system_prompts/editor.md").write_text("")
    with pytest.raises(ValueError, match="empty"):
        builder.activate_skill("sample")
    assert builder.role_metadata() == {}
    assert builder.bind_worker_role({}) == {}


@pytest.mark.parametrize("role", [None, "sample/editor"])
def test_worker_never_promotes_itself_to_lead(bundled, monkeypatch, role):
    monkeypatch.setenv("FLAGSCALE_TASK_ID", "child")
    if role:
        monkeypatch.setenv(SKILL_ROLE_ENV, role)
    builder = PromptBuilder(SkillManager([str(bundled)]))
    assert not builder.activate_skill("sample")
    h = HistoryManager()
    builder.refresh(h, {})
    assert "installed lead" not in h.messages[0]["content"]
    assert ("installed editor" in h.messages[0]["content"]) == bool(role)


def test_active_manual_is_pinned_once_and_released_on_deactivation():
    h = HistoryManager()
    h.set_system_prompt("system")
    h.append({"role": "user", "content": "task", "_pin": True})
    h.pin_skill("sample", "v1")
    h.pin_skill("sample", "v1")
    assert len(h.messages) == 3
    h.pin_skill("sample", "v2")
    assert "v1" not in str(h.get_messages())
    assert h.recall_from_full_log(2) == "v1"
    for _ in range(6):
        h.append({"role": "assistant", "content": "evictable"})
    assert h.evict_message(1) is None
    assert 2 not in h.get_evictable_indexes()  # Old manual is already out of context.
    assert h.evict_message(2) is None
    assert h.evict_message(4) is not None  # Ordinary assistant output is still swappable.
    assert h.evict_message(3) is None
    assert 3 not in h.get_evictable_indexes()
    h.hard_reset("resume")
    assert h.get_message_at(3)["content"] == "v2"
    assert h.evict_message(3) is None
    h.unpin_skill("sample")
    assert "v2" not in str(h.get_messages())
    assert h.recall_from_full_log(3) == "v2"
    assert 3 not in h.get_evictable_indexes()
    assert h.evict_message(3) is None


def test_refresh_manual_preserves_user_text_and_historical_indexes():
    h = HistoryManager()
    h.set_system_prompt("system")
    h.append({"role": "user", "content": "old", "_pin": True})
    h.pin_skill("sample", "old")
    h.pin_skill("other", "independent")
    h.restore_skill("sample", "new")
    h.restore_skill("sample", "new")
    prompt = str(h.get_messages())
    assert prompt.count("old") == 1 and prompt.count("new") == 1
    assert "independent" in prompt
    assert h.get_message_at(1)["_pin"] and h.recall_from_full_log(2) == "old"
    assert h.get_message_at(4)["_pin"]
    h.hard_reset("continue")
    assert "new" in str(h.get_messages())
    assert h.recall_from_full_log(2) == "old"


def test_restore_preserves_parameterized_manual_and_filters_old_untagged_rendering():
    h = HistoryManager()
    h.set_system_prompt("system")
    h.pin_skill("sample", "previous")
    h.messages[-1].pop("_skill")
    h.messages[-1].pop("_pin")
    h.pin_skill("sample", "custom")
    h.restore_skill("sample", "default", keep_rendering=True)
    assert h.get_messages()[1]["content"] == "custom"
    assert h.recall_from_full_log(1) == "previous"


@pytest.mark.parametrize("pinned", [1, 2])
def test_paired_eviction_cannot_bypass_a_pin(pinned):
    h = HistoryManager()
    h.set_system_prompt("system")
    h.append(
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t"}], "_pin": pinned == 1}
    )
    h.append(
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t"}],
            "_pin": pinned == 2,
        }
    )
    for _ in range(6):
        h.append({"role": "user", "content": "scratch"})
    for i in (1, 2):
        assert i not in h.get_evictable_indexes()
        assert h.evict_message(i) is None
        assert h.get_message_at(i)
