"""Resolve three independent task selectors using only packaged implementations."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module

from .state import digest
from .task import require


class GroupUnavailable(ValueError):
    """No authorized group of the requested size is currently usable."""


@dataclass(frozen=True)
class Execution:
    device_interface: str
    training_format: str
    pinned: bool = False
    supervised: bool = False
    simulated: bool = False


EXECUTIONS = {
    "ssh_docker": Execution("inventory", "torchrun", pinned=True),
    "paired_launcher": Execution("profile_export", "train_yaml", supervised=True),
    "replay": Execution("simulated", "train_yaml", simulated=True),
}
HARDWARE = {"cuda", "ascend", "simulated"}
FRAMEWORKS = {"megatron", "flagscale"}


def _select(task, section, allowed):
    config = task.get(section)
    name = config.get("type") if isinstance(config, dict) else None
    require(isinstance(name, str) and name in allowed, f"unsupported {section}.type: {name!r}")
    return name


def _adapter(name):
    # The import name must already have passed the corresponding closed allowlist.
    return import_module(f".adapters.{name}", __package__)


def hardware_adapter(task):
    return _adapter(_select(task, "hardware", HARDWARE))


def framework_adapter(task):
    return _adapter(_select(task, "framework", FRAMEWORKS))


def execution_spec(task):
    return EXECUTIONS[_select(task, "execution", EXECUTIONS)]


def execution_adapter(task):
    return _adapter(_select(task, "execution", EXECUTIONS))


def environment_id(task):
    """Pin requested resources independently of the mathematical workload."""
    return digest({k: task[k] for k in ("hardware", "cluster", "execution", "framework")})


def check_schema(task):
    require(
        task.get("schema_version") == 2,
        "expected schema_version 2 with hardware, execution and framework. "
        "Finish existing v1 runs with their original skill version.",
    )


def check_protocol(task):
    check_schema(task)
    spec = execution_spec(task)
    require(
        spec.device_interface in hardware_adapter(task).INTERFACES,
        "incompatible hardware and execution",
    )
    require(
        spec.training_format in framework_adapter(task).FORMATS,
        "incompatible framework and execution",
    )
    return spec
