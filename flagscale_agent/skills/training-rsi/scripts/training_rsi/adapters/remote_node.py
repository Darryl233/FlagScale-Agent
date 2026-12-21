"""Container-side process supervision for one authorized training run."""

import ctypes
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

JOB_FILES = {
    "node.py",
    "training_entry.py",
    "launch.json",
    "control.json",
    "hostfile",
    "observe.py",
    "device_observe.py",
    "variant.py",
}


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    with tmp.open("x") as stream:
        json.dump(obj, stream, allow_nan=False)
    tmp.replace(path)


def inside(root, name):
    path = root / name
    if (
        not name
        or Path(name).is_absolute()
        or ".." in Path(name).parts
        or not path.is_relative_to(root)
        or path.resolve() != path
    ):
        raise ValueError("input outside the isolated mount")
    return path


def verify_bundle(base, hashes):
    required = {"node.py", "training_entry.py", "launch.json", "control.json", "hostfile"}
    if not required <= hashes.keys() <= JOB_FILES:
        raise ValueError("unexpected job bundle")
    for name, sha in hashes.items():
        path = inside(base, name)
        if not path.is_file() or path.stat().st_nlink != 1 or fingerprint(path) != sha:
            raise ValueError("prepared job changed")


def proc_start(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()
        return None if fields[0] in ("Z", "X") else fields[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


def node_status(folder, ticket):
    terminal = inside(folder, "exit.json")
    handle_path = inside(folder, "handle.json")
    if terminal.exists():
        result = json.loads(terminal.read_text())
        if result["ticket"] != ticket:
            raise ValueError("mismatched run ticket")
        handle = json.loads(handle_path.read_text())
        if any(
            handle[k] != result[k]
            for k in (
                "ticket",
                "pid",
                "start",
                "host",
                "node",
                "launcher",
                "launcher_start",
                "started",
            )
        ):
            raise ValueError("exit does not match the original launcher")
        # Wait for the supervisor to leave as well, before releasing the group.
        if proc_start(result["pid"]) == result["start"]:
            return {"status": "running"}
        return result
    if handle_path.is_file():
        info = json.loads(handle_path.read_text())
        if info["ticket"] == ticket and proc_start(info["pid"]) == info["start"]:
            return dict(info, status="running")
    return {"status": "unknown"}


def workspace(path, origin, *, claim=False):
    """An existing workspace belongs to one search and its explicit reproductions."""
    root = Path(path)
    if not root.is_absolute() or root.resolve() != root:
        raise ValueError("unexpected output mount")
    owner = root / ".training-rsi-owner"
    if not any(root.iterdir()):
        if not claim:
            return
        if not isinstance(origin, str) or not origin:
            raise ValueError("missing workspace owner")
        with owner.open("x") as f:
            f.write(origin)
    if (
        not origin
        or owner.is_symlink()
        or not owner.is_file()
        or owner.stat().st_nlink != 1
        or owner.read_text() != origin
    ):
        raise ValueError("remote output is not an empty or matching TrainingRSI workspace")


def serve(req, *, inspect_inputs=None):
    operation = req["action"]
    if operation in ("inputs", "check") and inspect_inputs is None:
        raise ValueError("missing inventory probe")
    if operation == "inputs":
        workspace(req["work_dir"], req.get("origin_id"))
        return inspect_inputs(req, fingerprint=fingerprint, inside=inside)
    base = Path(req["base"])
    ticket = req["ticket"]
    if not ticket or base.resolve() != base or base.parent.parent != Path(req["work_dir"]):
        raise ValueError("job outside assigned workspace")
    workspace(req["work_dir"], req["origin_id"], claim=operation == "prepare")
    ready = inside(base, "ready")
    if operation == "prepare":
        # No launch is possible until the whole group can see the same marker.
        base.mkdir(parents=True, exist_ok=True)
        if ready.is_file():
            if ready.read_text() != ticket:
                raise ValueError("foreign experiment")
            return {"ticket": ticket}
        if not req["files"].keys() <= JOB_FILES:
            raise ValueError("job file outside allowed set")
        for name, content in req["files"].items():
            path = inside(base, name)
            if path.exists():
                if not path.is_file() or path.stat().st_nlink != 1 or path.read_text() != content:
                    raise ValueError("existing job file changed")
            else:
                with path.open("x") as stream:
                    stream.write(content)
        with socket.socket() as sock:
            sock.bind((req["master"], req["port"]))
        with ready.open("x") as marker:
            marker.write(ticket)
        return {"ticket": ticket}
    if ready.read_text() != ticket:
        raise ValueError("shared path or ticket mismatch")
    node = req["node"]
    width, world = req["devices_per_node"], req["world_size"]
    if (
        type(node) is not int
        or type(width) is not int
        or type(world) is not int
        or width < 1
        or world % width
        or not 0 <= node < world // width
    ):
        raise ValueError("unexpected node index or device count")
    folder = inside(base, f"node{node}")
    if operation == "check":
        if inspect_inputs(req, fingerprint=fingerprint, inside=inside) != req["inventory"]:
            raise ValueError("frozen input changed")
        verify_bundle(base, req["hashes"])
        return {"ticket": ticket}
    if operation == "submit":
        if folder.exists():
            return node_status(folder, ticket)
        # Recheck after the group-wide preparation and before any code runs.
        verify_bundle(base, req["hashes"])
        try:
            folder.mkdir()
        except FileExistsError:
            return node_status(folder, ticket)
        with inside(folder, "supervisor.log").open("xb") as log:
            subprocess.Popen(
                [sys.executable, "-I", "-B", str(inside(base, "node.py")), str(node)],
                cwd=folder,
                start_new_session=True,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        return {"status": "submitted"}
    if operation == "status":
        return node_status(folder, ticket)
    if operation == "collect":
        status = node_status(folder, ticket)
        if status["status"] != "finished":
            raise ValueError("not terminal")
        lines, errors = [], []
        marker = json.loads(inside(base, "launch.json").read_text())["log_marker"].encode()
        with inside(folder, "torchrun.log").open("rb") as f:
            for s in f:
                if marker and marker in s:
                    lines.append(s.decode(errors="replace").strip())
                if b"out of memory" in s.lower() or b"OutOfMemoryError" in s:
                    errors[:1] = [s[:320].decode(errors="replace").strip()]
                elif len(errors) < 3 and (b"Error:" in s or b"Exception:" in s):
                    errors.append(s[:320].decode(errors="replace").strip())
        records = [
            json.loads(inside(base, p.name).read_text())
            for p in sorted(base.glob("rank_*.json"))
            if int(p.stem.split("_")[-1]) // width == node
        ]
        return dict(status, lines=lines, errors=errors, records=records)
    raise ValueError("invalid node operation")


def supervise(node):
    root = Path(__file__).parent
    job = json.loads(inside(root, "launch.json").read_text())
    width = job["devices_per_node"]
    slots = [line.split() for line in inside(root, "hostfile").read_text().splitlines()]
    if (
        type(width) is not int
        or width < 1
        or len(slots) * width != job["world_size"]
        or not 0 <= node < len(slots)
        or any(len(row) != 2 or row[1] != f"slots={width}" for row in slots)
    ):
        raise ValueError("hostfile does not match the launch geometry")
    hosts = [row[0] for row in slots]
    if len(set(hosts)) != len(hosts):
        raise ValueError("duplicate host in launch geometry")
    folder = inside(root, f"node{node}")
    handle = dict(
        pid=os.getpid(),
        start=proc_start(os.getpid()),
        ticket=inside(root, "ready").read_text(),
        node=node,
        host=hosts[node],
        started=time.time(),
    )
    write(folder / "handle.json", handle)
    prefix = Path(sys.executable).parent
    env = dict(os.environ, **job["env"])
    env.update(
        PATH=f"{prefix}:" + os.getenv("PATH", ""),
        PYTHONPATH=job["pythonpath"],
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
        PYTHONUNBUFFERED="1",
        TORCHINDUCTOR_CACHE_DIR=str(root.parent / "cache" / str(node) / "torch"),
        TRITON_CACHE_DIR=str(root.parent / "cache" / str(node) / "triton"),
    )
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nnodes",
        str(len(hosts)),
        "--node-rank",
        str(node),
        "--nproc-per-node",
        str(width),
        "--max-restarts",
        "0",
        "--rdzv-backend",
        "static",
        "--rdzv-endpoint",
        f"{hosts[0]}:{job['port']}",
        "--rdzv-id",
        handle["ticket"],
        str(inside(root, "training_entry.py")),
        *job["args"],
    ]
    with inside(folder, "torchrun.log").open("xb") as log:
        # Linux PR_SET_CHILD_SUBREAPER. If torchrun dies before its ranks, their
        # exit still belongs to this supervisor, even across process groups.
        if ctypes.CDLL(None).prctl(36, 1, 0, 0, 0) != 0:
            raise RuntimeError("cannot supervise orphaned workers")
        p = subprocess.Popen(
            cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        handle.update(launcher=p.pid, launcher_start=proc_start(p.pid))
        write(folder / "handle.json", handle)
        # Lost SSH connections never signal a running job. The supervisor is the
        # parent of exactly one launcher and only reports after it has exited.
        rc = p.wait()
        while True:
            try:
                os.wait()
            except ChildProcessError:
                break
    write(folder / "exit.json", dict(handle, status="finished", code=rc, ended=time.time()))


if __name__ == "__main__":
    supervise(int(sys.argv[1]))
