"""Read local device, network and optional container facts. No allocation or ranking."""

import argparse
import json
import re
import socket
import subprocess
from pathlib import Path


def query(*args):
    try:
        result = subprocess.run(args, text=True, capture_output=True, check=False)
    except OSError as exc:
        return {"error": str(exc)}
    return {"returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nvidia", action="store_true", help="Query local nvidia-smi")
    parser.add_argument("--rdma", action="store_true", help="Read Linux RDMA port state")
    parser.add_argument("--container", help="Inspect one local Docker container")
    args = parser.parse_args()
    result = {"host": socket.gethostname()}
    if args.nvidia:
        result["devices"] = query(
            "nvidia-smi",
            "--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu",
            "--format=csv",
        )
        result["compute"] = query(
            "nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv"
        )
        result["topology"] = query("nvidia-smi", "topo", "-m")
    if args.rdma:
        result["rdma"] = {}
        for state in sorted(Path("/sys/class/infiniband").glob("*/ports/*/state")):
            try:
                result["rdma"][str(state)] = state.read_text().strip()
            except OSError as exc:
                result["rdma"][str(state)] = {"error": str(exc)}
    if args.container is not None:
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", args.container):
            parser.error("invalid container name")
        # Do not retrieve environment variables, credentials or process arguments.
        fields = {
            "id": "Id",
            "image": "Image",
            "running": "State.Running",
            "privileged": "HostConfig.Privileged",
            "mounts": "Mounts",
        }
        fmt = "{" + ",".join('"' + k + '":{{json .' + v + "}}" for k, v in fields.items()) + "}"
        result["container"] = query(
            "docker", "container", "inspect", "--format", fmt, args.container
        )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
