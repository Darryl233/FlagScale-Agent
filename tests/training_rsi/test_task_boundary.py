"""The Skill, native role loader and Markdown tasks can be used independently."""

import ast
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from .conftest import REPO, SCRIPTS, SKILL

TASKS = REPO / "tasks/training-rsi"


def test_no_experiment_package_or_task_interpreter():
    for path in SCRIPTS.rglob("*.py"):
        assert path.parent.parent == SCRIPTS
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                assert not node.level
                names = [node.module]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                continue
            for name in names:
                top = name.split(".")[0]
                assert top not in {"flagscale_agent", "training_rsi", "yaml"}
                assert not list(SCRIPTS.rglob(top + ".py"))
    for old in ("run.py", "supervise.py", "training_rsi", "cli.py", "controller.py", "task.py"):
        assert not (SCRIPTS / old).exists()


def test_portable_skill_and_documented_helpers():
    docs = "\n".join(p.read_text() for p in (SKILL / "references").glob("*.md"))
    for path in SCRIPTS.rglob("*.py"):
        assert path.name in docs
    for path in SKILL.rglob("*"):
        if path.suffix not in {".md", ".py"}:
            continue
        text = path.read_text()
        for name in (
            "task.yaml",
            "scripts/run.py",
            "max_layouts",
            "max_candidates",
            "/public-nvme/",
            "10.8.1.",
            "qwen36",
            "h100",
        ):
            assert name not in text.lower()
        if path.suffix == ".md":
            for relative in re.findall(r"\]\(([^)]+)\)", text):
                assert (path.parent / relative).exists()


def test_only_markdown_briefs():
    assert len(list(TASKS.glob("*/README.md"))) >= 3
    assert not [
        path
        for path in TASKS.rglob("*")
        if path.is_file() and not path.name.startswith(".") and path.suffix != ".md"
    ]


def test_hle_brief_is_a_standalone_agent_request():
    task = TASKS / "qwen36-hle-throughput" / "README.md"
    text = task.read_text()
    assert "`training-rsi`" in text and "主 Agent" in text
    assert "提交真实训练" in text and "只读预检" in text
    assert "run_training_rsi_agent" not in text and "```bash" not in text
    assert "flagscale-agent " not in text
    assert "[任务书](README.md)" in task.with_name("START.md").read_text()


@pytest.mark.parametrize("example", ["qwen36-hle-throughput", "qwen36-h100", "qwen36-ascend"])
def test_cold_start_directly_invokes_agent_with_markdown_only(tmp_path, example):
    # Exercise only the bundled examples, never scripts from arbitrary user briefs.
    task = TASKS / example / "README.md"
    # Intentionally omit all auxiliary tools from PATH, even Python.
    bindir = tmp_path / "bin"
    bindir.mkdir()

    for cmd in ("mktemp", "mkdir"):
        (bindir / cmd).symlink_to(shutil.which(cmd))
    executable = bindir / "flagscale-agent"
    executable.write_text(
        f"#!{sys.executable}\n"
        + """
import json, os, sys
print(json.dumps([os.getcwd(), sys.argv[1:], {k:v for k,v in os.environ.items() if k.startswith('FLAGSCALE_')}]))
"""
    )
    executable.chmod(0o700)
    guide = task.with_name("START.md") if example == "qwen36-hle-throughput" else task
    [script] = re.findall(r"^```bash\n(.*?)^```", guide.read_text(), re.M | re.S)
    inherited = {
        k: "not-ours"
        for k in [
            "FLAGSCALE_SESSION_ROOT",
            "FLAGSCALE_SESSION_ID",
            "FLAGSCALE_TASK_ID",
            "FLAGSCALE_CONTRACT_PATH",
            "FLAGSCALE_OUTPUT_DIR",
            "FLAGSCALE_TASK_ROLE",
            "FLAGSCALE_PARENT_TRACE",
            "FLAGSCALE_RESUME_PATH",
            "FLAGSCALE_TASK_DEPTH",
            "FLAGSCALE_AGENT_BIN",
        ]
    }
    env = {"HOME": str(tmp_path), "PATH": str(bindir), "TMPDIR": str(tmp_path), **inherited}
    env["FLAGSCALE_SKILL_ROLE"] = "unrelated/role"

    def launch(interactive=False):
        command = "run_training_rsi_agent"
        if interactive:
            command += " interactive"
        prefix, last = script.rstrip().rsplit("\n", 1)
        assert last == "run_training_rsi_agent"
        result = subprocess.run(
            ["/bin/bash", "-c", f"{prefix}\n{command}\n{command}\n"],
            cwd=REPO,
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        _, initial, recovery = result.stdout.splitlines()
        assert initial == recovery
        root, argv, settings = json.loads(initial)
        assert Path(root).parent == tmp_path.resolve()
        if interactive:
            assert argv == []
        else:
            assert len(argv) == 1 and str(task) in argv[0] and "task.yaml" not in argv[0]
        assert settings["FLAGSCALE_HOME"] == root + "/.flagscale"
        assert settings["FLAGSCALE_TASKS_DIR"] == root + "/ledger"
        if example == "qwen36-hle-throughput":
            assert "FLAGSCALE_SKILL_ROLE" not in settings
            if not interactive:
                assert argv[0].startswith("$training-rsi ")
        else:
            assert settings["FLAGSCALE_SKILL_ROLE"] == "training-rsi/coordinator"
        assert not settings.keys() & inherited.keys()
        return root

    first = launch()
    assert first != launch()
    if example == "qwen36-hle-throughput":
        assert launch(interactive=True) != first
