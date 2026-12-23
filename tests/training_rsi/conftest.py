"""Run each optional helper as a single file, outside the repository."""

import os
import runpy
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]
SKILL = REPO / "flagscale_agent/skills/training-rsi"
SCRIPTS = SKILL / "scripts"


def script_path(name):
    [path] = SCRIPTS.glob(f"*/{name}.py")
    return path


@pytest.fixture
def tool(tmp_path):
    def run(name, *args, stdin="", code=0, env=None):
        directory = tmp_path / name
        directory.mkdir(exist_ok=True)
        script = shutil.copy(script_path(name), directory)
        result = subprocess.run(
            [sys.executable, "-I", str(script), *map(str, args)],
            cwd=directory,
            input=stdin,
            capture_output=True,
            text=True,
            env={"HOME": str(tmp_path), "PATH": os.defpath, **(env or {})},
        )
        assert result.returncode == code, result
        return result.stdout

    return run


@pytest.fixture
def module(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)

    def load(name):
        path = shutil.copy(script_path(name), tmp_path)
        return SimpleNamespace(**runpy.run_path(str(path)))

    return load
