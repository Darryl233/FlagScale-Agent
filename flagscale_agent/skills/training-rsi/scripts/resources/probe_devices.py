"""Read local device, network and optional container facts. No allocation or ranking."""

import argparse
import json
import math
import re
import socket
import subprocess
import time
from pathlib import Path


def query(*args):
    try:
        result = subprocess.run(args, text=True, capture_output=True, check=False)
    except OSError as exc:
        return {"error": str(exc)}
    return {"returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}


def sample(args, prefix=()):
    result = {"sampled_ns": time.time_ns()}
    if args.nvidia:
        fields = "index,uuid,name,memory.total,memory.used,utilization.gpu"
        if args.extended:
            fields += ",driver_version,temperature.gpu,pstate"
        result["devices"] = query(*prefix, "nvidia-smi", "--query-gpu=" + fields, "--format=csv")
        result["compute"] = query(
            *prefix, "nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv"
        )
        result["topology"] = query(*prefix, "nvidia-smi", "topo", "-m")
    if args.nvlink:
        result["nvlink"] = query(*prefix, "nvidia-smi", "nvlink", "-s")
    if args.rdma:
        if prefix:
            result["rdma"] = query(
                *prefix,
                "sh",
                "-c",
                "for f in /sys/class/infiniband/*/ports/*/state; do "
                '[ -f "$f" ] && echo "$f $(cat "$f")"; done',
            )
        else:
            result["rdma"] = {}
            for state in sorted(Path("/sys/class/infiniband").glob("*/ports/*/state")):
                try:
                    result["rdma"][str(state)] = state.read_text().strip()
                except OSError as exc:
                    result["rdma"][str(state)] = {"error": str(exc)}
    return result


def probe(args):
    result = {"host": socket.gethostname(), **sample(args)}
    if args.container is not None:
        # Do not retrieve environment variables, credentials or process arguments.
        fields = {
            "id": "Id",
            "image": "Image",
            "running": "State.Running",
            "privileged": "HostConfig.Privileged",
            "network_mode": "HostConfig.NetworkMode",
            "ipc_mode": "HostConfig.IpcMode",
            "shm_size_bytes": "HostConfig.ShmSize",
            "ulimits": "HostConfig.Ulimits",
            "mounts": "Mounts",
        }
        fmt = "{" + ",".join('"' + k + '":{{json .' + v + "}}" for k, v in fields.items()) + "}"
        result["container"] = query(
            "docker", "container", "inspect", "--format", fmt, args.container
        )
        if args.inside and result["container"].get("returncode") == 0:
            prefix = ("docker", "exec", args.container)
            result["inside"] = sample(args, prefix)
            result["inside"]["hostname"] = query(*prefix, "hostname")
            # Docker's configured ShmSize says nothing about remaining capacity.
            # Read only filesystem counters, without enumerating any objects.
            result["inside"]["shm_stat"] = query(
                *prefix, "stat", "-f", "-c", "%S %b %a %c %d", "/dev/shm"
            )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nvidia", action="store_true", help="Query local nvidia-smi")
    parser.add_argument("--rdma", action="store_true", help="Read Linux RDMA port state")
    parser.add_argument("--container", help="Inspect one local Docker container")
    parser.add_argument("--inside", action="store_true", help="Also query the specified container")
    parser.add_argument("--extended", action="store_true", help="Include driver and thermal state")
    parser.add_argument("--nvlink", action="store_true")
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--interval", type=float, help="Seconds between consecutive samples")
    args = parser.parse_args()
    if args.container is not None:
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", args.container):
            parser.error("invalid container name")
    if args.inside and not args.container:
        parser.error("--inside requires --container")
    if args.samples < 1 or (
        args.samples > 1
        and (args.interval is None or not math.isfinite(args.interval) or args.interval < 0)
    ):
        parser.error("use a positive sample count and explicit nonnegative interval")
    readings = []
    for i in range(args.samples):
        if i:
            time.sleep(args.interval)
        readings.append(probe(args))
    result = readings[0] if args.samples == 1 else {"samples": readings}
    print(json.dumps(result))


if __name__ == "__main__":
    main()
