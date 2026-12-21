"""NVIDIA inventory, idle samples and peer links for CUDA devices."""

from __future__ import annotations

import csv
import re

from ..task import number, require

INTERFACES = {"inventory"}
OBSERVER_FILE = "cuda_observe.py"


ENV = {
    "NCCL_IB_HCA": r"[=]?[a-zA-Z0-9_]+(?::[0-9]+)?(?:,[a-zA-Z0-9_]+(?::[0-9]+)?)*",
    "NCCL_PROTO": r"(?:LL|LL128|Simple)",
    "NCCL_MIN_NCHANNELS": r"[1-9][0-9]?",
    "NCCL_MAX_NCHANNELS": r"[1-9][0-9]?",
    "NCCL_IB_QPS_PER_CONNECTION": r"[1-9][0-9]?",
    "OMP_NUM_THREADS": r"[1-9][0-9]{0,2}",
    "CUDA_DEVICE_MAX_CONNECTIONS": r"[1-9]|[12][0-9]|3[0-2]",
}


def validate(task):
    hw = task["hardware"]
    require(hw.get("type") == "cuda", "expected CUDA hardware")
    require(
        set(hw)
        == {"type", "model", "bf16_peak_tflops_per_device", "require_nvlink", "require_rdma"},
        "unexpected or missing CUDA hardware fields",
    )
    model = hw.get("model")
    require(
        isinstance(model, str)
        and model.isprintable()
        and model == model.strip()
        and re.fullmatch(r"NVIDIA [a-zA-Z0-9].*", model),
        "expected an NVIDIA model name",
    )
    number(hw.get("bf16_peak_tflops_per_device"), "BF16 peak per device", minimum=1e-9)
    for field in ("require_nvlink", "require_rdma"):
        require(type(hw.get(field)) is bool, f"expected boolean {field}")


def allowed_mount(src, dst, rw):
    if src != dst:
        return False
    return bool(
        re.fullmatch(
            r"/dev/(nvidia[0-9]+|nvidiactl|nvidia-uvm(-tools)?|nvidia-modeset|infiniband/\w+)", src
        )
        or (
            rw is False
            and re.fullmatch(
                r"/usr/(bin/nvidia-smi|lib(64|/x86_64-linux-gnu)?/lib(nvidia-[\w-]+|cuda)\.so[.0-9]*)",
                src,
            )
        )
    )


# These snippets contain no task data. The host samples bracket the container probe.
HOST_SAMPLE = """
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader,nounits)
  if test -n "$apps"; then echo busy; exit 0; fi
  nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu,driver_version --format=csv,noheader,nounits
"""

CONTAINER_PROBE = """
def smi(*args):
    return subprocess.check_output(['nvidia-smi', *args], text=True).splitlines()
devices = smi('--query-gpu=uuid', '--format=csv,noheader')
try:
    matrix = [line.split() for line in smi('topo', '-m')]
except subprocess.CalledProcessError:
    matrix = []
# The column header also starts with GPU0 after split(). Only data rows
# contain the local device's diagonal X.
rows = [row for row in matrix if row and row[0].startswith('GPU') and row[0][3:].isdigit()
        and 'X' in row[1:len(devices)+1]]
if any(row[0] != 'GPU' + str(i) for i, row in enumerate(rows)):
    sys.exit(3)
info.update(devices=devices, links=[row[1:len(devices)+1] for row in rows])
"""


def sample(task, lines):
    expected = task["hardware"]["model"]
    width = task["cluster"]["devices_per_node"]
    devices, capacity, drivers, models = [], [], set(), set()
    for index, uuid, model, total, used, util, driver in csv.reader(lines, skipinitialspace=True):
        require(
            int(index) == len(devices)
            and re.fullmatch(r"GPU-[\da-f]{8}(-[\da-f]{4}){3}-[\da-f]{12}", uuid, re.ASCII | re.I)
            and re.match(re.escape(expected) + r"(?!\w)", model)
            and int(total) > 0
            and re.fullmatch(r"[0-9]+(?:[.][0-9]+)*", driver),
            "unexpected GPU identity, model, memory or driver",
        )
        require(0 <= int(used) <= 32 and int(util) == 0, "GPU not idle")
        devices.append(uuid)
        capacity.append(int(total))
        drivers.add(driver)
        models.add(model)
    require(len(devices) == len(set(devices)) == width, "incomplete host")
    require(len(drivers) == len(models) == 1, "mixed GPU models or drivers on host")
    return dict(devices=devices, memory_mib=capacity, driver=drivers.pop(), model=models.pop())


def topology(task, facts, info):
    require(facts["devices"] == info["devices"], "container GPU UUID mismatch")
    width = task["cluster"]["devices_per_node"]
    links = info["links"]
    required = task["hardware"]["require_nvlink"] and width > 1
    if links or required:
        require(
            isinstance(links, list)
            and len(links) == width
            and all(
                isinstance(row, list) and len(row) == width and row[i] == "X"
                for i, row in enumerate(links)
            ),
            "invalid GPU topology",
        )
    if required:
        require(
            all(
                any(
                    i != j and re.fullmatch("NV[1-9][0-9]*", link) and link == links[j][i]
                    for j, link in enumerate(row)
                )
                for i, row in enumerate(links)
            ),
            "missing NVLink topology",
        )
    ports = info["ports"]
    require(
        isinstance(ports, dict)
        and (ports or not task["hardware"]["require_rdma"])
        and all(type(rate) in (int, float) and 0 < rate < 10000 for rate in ports.values()),
        "invalid or inactive RDMA ports",
    )
    return dict(links=links, ports=ports)


def validate_nodes(rows):
    require(
        len({(row["driver"], row["model"]) for row in rows}) == 1,
        "mixed GPU models or drivers across nodes",
    )
