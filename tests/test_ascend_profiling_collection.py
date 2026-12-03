# Copyright 2026 FlagOS Contributors. SPDX-License-Identifier: Apache-2.0
"""Offline collection and window-analysis checks; no torch/NPU installation needed."""

import csv
import importlib.util
import json
import subprocess
import sys
from contextlib import nullcontext
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / "flagscale_agent/skills/train-ascend-profiling"
inspect_profile = import_module("flagscale_agent.skills.train-ascend-profiling.scripts.profile_inspect")


def generate(tmp_path, source):
    entrypoint = tmp_path / "original.py"
    entrypoint.write_text(source)
    output = tmp_path / "wrapper.py"
    command = [sys.executable, str(SKILL / "scripts/generate_profile_wrapper.py"),
               "--entrypoint", str(entrypoint), "--output", str(output),
               "--profile-output", str(tmp_path / "profile"),
               "--training-module", "fake_training", "--wait", "1", "--warmup", "1",
               "--active", "1"]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    return entrypoint, output, command, json.loads(result.stdout)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_generation_never_runs_entrypoint_and_refuses_overwrite(tmp_path):
    source = "raise RuntimeError('must not run during generation')\n"
    entrypoint, output, command, result = generate(tmp_path, source)
    assert result["training_started"] is False
    assert entrypoint.read_text() == source
    compile(output.read_text(), str(output), "exec")
    before = output.read_bytes()
    duplicate = subprocess.run(command, capture_output=True, text=True)
    assert duplicate.returncode == 2
    assert output.read_bytes() == before
    assert not (tmp_path / "profile").exists()


@pytest.mark.parametrize("steps,fail,expected", [
    (4, False, "window_complete_needs_artifact_validation"),
    (1, False, "incomplete"),
    (4, True, "failed"),
])
def test_wrapper_status_and_hook_cleanup(tmp_path, monkeypatch, steps, fail, expected):
    training_file = tmp_path / "fake_training.py"
    training_file.write_text(
        "from types import SimpleNamespace\n"
        "def get_args(): return SimpleNamespace()\n"
        "def train_step(iteration): return iteration * 2\n"
        "def train(count): return [train_step(iteration=i) for i in range(count)]\n"
    )
    training = load_module("fake_training", training_file)
    monkeypatch.setitem(sys.modules, "fake_training", training)
    original_train, original_step = training.train, training.train_step
    source = f"import fake_training\nassert fake_training.train({steps}) == {[i * 2 for i in range(steps)]!r}\n"
    if fail:
        source += "raise RuntimeError('late checkpoint failure')\n"
    _, output, _, _ = generate(tmp_path, source)
    wrapper = load_module("generated_profile", output)
    lifecycle = []

    class FakeProfiler:
        def __init__(self, **options):
            self.options = options

        def start(self):
            lifecycle.append("start")

        def step(self):
            lifecycle.append("step")

        def stop(self):
            lifecycle.append("stop")
            self.options["on_trace_ready"](self)

    profiler_api = SimpleNamespace(
        profile=FakeProfiler,
        ProfilerActivity=SimpleNamespace(CPU="cpu", NPU="npu"),
        ProfilerLevel=SimpleNamespace(Level1="level1"),
        experimental_config=SimpleNamespace(_ExperimentalConfig=lambda **kw: kw),
        schedule=lambda **kw: kw,
        tensorboard_trace_handler=lambda *a, **kw: lambda p: None,
    )
    torch = SimpleNamespace(
        distributed=SimpleNamespace(is_available=lambda: True, is_initialized=lambda: True,
                                    get_rank=lambda: 0, get_world_size=lambda: 1),
        profiler=SimpleNamespace(record_function=lambda name: nullcontext()),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch_npu.profiler", profiler_api)
    before_argv, before_path = sys.argv[:], sys.path[:]
    if fail:
        with pytest.raises(RuntimeError, match="late checkpoint failure"):
            wrapper.run(wrapper.CONFIG, training_args=[])
    else:
        wrapper.run(wrapper.CONFIG, training_args=[])
    status = json.loads((tmp_path / "profile/rank-00000/wrapper-status.json").read_text())
    assert status["status"] == expected
    assert status["entrypoint_status"] == ("failed" if fail else "completed")
    assert lifecycle.count("step") == min(steps, 3)
    assert lifecycle.count("stop") == 1
    assert status["returned_train_step_calls"] == steps
    assert training.train is original_train and training.train_step is original_step
    assert sys.argv == before_argv and sys.path == before_path


@pytest.fixture
def kernel_csv(tmp_path):
    path = tmp_path / "kernel_details.csv"
    with path.open("w", newline="") as stream:
        csv.writer(stream).writerows([
            ["Start Time(us)", "Duration(us)", "Device ID", "Name", "Type"],
            [0, 6, 0, "compute", "MatMul"],
            [4, 4, 0, "communication", "HCCL"],
            [0, 10, 1, "other device", "MatMul"],
        ])
    return path.resolve()


def test_window_uses_union_and_filters_device(kernel_csv):
    result = inspect_profile.window(kernel_csv, 0, 10, device_id=0)
    assert result["status"] == "ok"
    assert result["metrics"]["observed_task_union_us"] == 8
    assert result["metrics"]["uncovered_us"] == 2
    assert result["metrics"]["intersecting_tasks"] == 2


def test_window_requires_device_scope(kernel_csv):
    result = inspect_profile.window(kernel_csv, 0, 10)
    assert result["status"] == "unknown_scope"
    assert result["metrics"] is None


def test_truncated_window_is_partial(kernel_csv):
    result = inspect_profile.window(kernel_csv, 0, 10, device_id=0, max_rows=1)
    assert result["status"] == "partial"
    assert result["truncated"] is True
    assert result["metrics"]["complete_csv_scan"] is False


def test_inventory_recognizes_csv_headers(kernel_csv):
    result = inspect_profile.inventory(kernel_csv.parent)
    assert "kernel_csv" in result["present"]
    item = next(item for item in result["files"] if item["path"] == str(kernel_csv))
    assert item["header_status"] == "read"
    assert "Device ID" in item["headers"]
