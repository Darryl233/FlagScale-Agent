"""The pinned guide is a complete, compact index, independent of model decisions."""

import re
from pathlib import Path

from .conftest import SCRIPTS
from flagscale_agent.react.history import _estimate_tokens
from flagscale_agent.react.training.analysis_tools import Profile
from flagscale_agent.react.training.helpers import helpers
from flagscale_agent.react.training.native import Experiment, Measure, Report
from flagscale_agent.react.training.profile import worker_guide
from flagscale_agent.react.training.tools import Research, ResearchStatus


def test_shared_catalog_covers_native_actions_and_public_scripts():
    guide = worker_guide()
    catalog = guide.split("## TrainingRSI 工具速查", 1)[1].split("## 共享搜索与取证", 1)[0]
    assert _estimate_tokens(catalog) < 1000
    entries = dict(re.findall(r"^- (\w+) (.+)$", catalog, re.M))
    for tool in (ResearchStatus, Research, Experiment, Measure, Profile, Report):
        words = set(re.findall(r"\w+", entries[tool.name]))
        actions = tool.parameters["properties"].get("action", {}).get("enum", [])
        assert set(actions) <= words, tool.name

    modules = set()
    for group, line in re.findall(r"^- (\w+)/ (.+)$", catalog, re.M):
        for item in line.split("，"):
            name, _, usage = item.partition(" ")
            assert usage.strip(), name
            module = f"{group}/{name}.py"
            assert module not in modules
            modules.add(module)
            detail = helpers(name)
            assert detail["module"] == module
            assert Path(detail["path"]) == SCRIPTS / module
    assert modules == set(helpers()["modules"])
