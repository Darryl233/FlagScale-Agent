"""Read-only H100 discovery and persistent per-GPU leases on the submitting Mac."""

from __future__ import annotations

import csv
import json
import os
import re
import shlex
import sqlite3
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from ipaddress import IPv4Address
from itertools import combinations
from pathlib import Path, PurePosixPath

from ..state import digest, publish, read
from ..task import require

PYTHON = "/root/miniconda3/envs/flagscale-train/bin/python"
SHARED = PurePosixPath("/public-nvme/flagscale/liyuzhuo")
# All experiment roots and FLAGSCALE_HOME sandboxes must contend on the same database.
LOCK_DIR = Path.home() / ".flagscale" / "training-rsi" / "locks"


class GroupUnavailable(ValueError):
    """No authorized four-node group is currently usable."""


@contextmanager
def _leases():
    LOCK_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    with closing(sqlite3.connect(LOCK_DIR / "h100.sqlite", timeout=10)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS leases(gpu TEXT PRIMARY KEY, root TEXT, owner TEXT)")
        yield db, {gpu: (root, owner) for gpu, root, owner in db.execute("SELECT * FROM leases")}


def _change(root, devices, owner, take):
    key = str(Path(root).resolve()), owner
    require(isinstance(owner, str) and owner, "missing run owner")
    require(devices and len(devices) == len(set(devices)), "empty or duplicate device list")
    with _leases() as (db, leases):
        held = {gpu for gpu, who in leases.items() if who == key}
        if not take and not held:
            return
        require(not held or held == set(devices), "device set changed for existing lease")
        require(all(leases.get(gpu, key) == key for gpu in devices), "GPU locked by another run")
        if take and not held:
            db.executemany("INSERT INTO leases VALUES(?,?,?)", [(gpu, *key) for gpu in devices])
        elif not take and held:
            db.execute("DELETE FROM leases WHERE root=? AND owner=?", key)


def acquire(root, devices, owner):
    """Idempotent on reconnect. Leases survive process exit and never expire on timeout."""
    _change(root, devices, owner, True)


def release(root, devices, owner):
    """Call only after all nodes have confirmed termination, or before any submission."""
    _change(root, devices, owner, False)


def validate_cluster(cluster):
    hosts = cluster["hosts"]
    require(
        cluster["world_size"] == 32
        and isinstance(hosts, list)
        and 4 <= len(hosts) <= 8
        and all(isinstance(h, str) and str(IPv4Address(h)) == h for h in hosts)
        and len(set(hosts)) == len(hosts),
        "expected 4–8 authorized H100 IPv4 hosts for 32 ranks",
    )
    require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", cluster["container"]), "bad container name")
    require(re.fullmatch(r"sha256:[0-9a-f]{64}", cluster["image_id"]), "bad image ID")
    if "reproduce_nodes" in cluster:
        nodes = cluster["reproduce_nodes"]
        require(
            isinstance(nodes, list)
            and len(nodes) == len(set(nodes)) == 4
            and set(nodes) <= set(hosts),
            "expected four authorized reproduction hosts",
        )
    paths = []
    for name in ("inputs_dir", "work_dir"):
        value = cluster[name]
        path = PurePosixPath(value)
        require(
            SHARED in path.parents
            and str(path) == value
            and ".." not in path.parts
            and value.isprintable(),
            f"invalid {name} under {SHARED}",
        )
        paths.append(path)
    a, b = paths
    require(
        a != b and a not in b.parents and b not in a.parents, "overlapping input and work mounts"
    )


def ssh(host, script, *, timeout=60):
    """Use the Mac's authenticated host alias. Keep scripts off the command line."""
    host = str(IPv4Address(host))
    allowed = ("PATH", "HOME", "USER", "LOGNAME", "SSH_AUTH_SOCK", "LANG", "TMPDIR")
    try:
        ret = subprocess.run(
            [
                "ssh",
                "-T",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=18",
                "-o",
                "StrictHostKeyChecking=yes",
                host,
                "bash -se",
            ],
            input=script,
            capture_output=True,
            text=True,
            timeout=timeout,
            env={k: os.environ[k] for k in allowed if k in os.environ},
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        raise RuntimeError(f"{host} SSH unavailable or timed out") from e
    if ret.returncode:
        raise RuntimeError(f"{host} SSH or remote command failed ({ret.returncode})")
    return ret.stdout


# Ask for only the necessary Docker metadata. Never return the container environment.
_INSPECT = (
    "docker inspect --type container --format "
    "'[{{json .Id}},{{json .Image}},{{json .State.Status}},"
    "{{json .HostConfig.Privileged}},{{json .Mounts}}]' -- "
)


def _container(cluster, meta):
    cid, image, state, privileged, mounts = meta
    require(
        re.fullmatch(r"[0-9a-f]{64}", cid)
        and image == cluster["image_id"]
        and state == "running"
        and privileged is False,
        "container identity, state or privilege mismatch",
    )
    required = {cluster["inputs_dir"]: False, cluster["work_dir"]: True}
    for mount in mounts:
        src, dst, rw = mount["Source"], mount["Destination"], mount["RW"]
        require(mount["Type"] == "bind", "unexpected volume")
        if dst in required:
            require(src == dst and rw is required.pop(dst), "incorrect input/work bind or access")
        elif src == "/dev/null" and rw is False and dst.startswith(("/run/", "/var/run/", "/dev/")):
            continue
        elif src == dst and re.fullmatch(
            r"/dev/(nvidia[0-9]+|nvidiactl|nvidia-uvm(-tools)?|nvidia-modeset|infiniband/\w+)", src
        ):
            continue
        elif (
            src == dst
            and rw is False
            and re.fullmatch(
                r"/usr/(bin/nvidia-smi|lib(64|/x86_64-linux-gnu)?/lib(nvidia-[\w-]+|cuda)\.so[.0-9]*)",
                src,
            )
        ):
            continue
        else:
            raise ValueError("unexpected mount, isolate this experiment from historical data")
    require(not required, "missing input or work mount")
    return cid


_QUERY = (
    "nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu,"
    "driver_version --format=csv,noheader,nounits"
)
_SAMPLE = (
    """set -euo pipefail
export LC_ALL=C
for d in "$2" "$3"; do test "$(readlink -e -- "$d")" = "$d"; done
sample() {
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader,nounits)
  names=$(docker top "$1" -eo comm)
  if test -n "$apps" || grep -Eq '^(torchrun|pt_elastic|python[0-9.]*|pt_main_thread|mpirun)$' <<<"$names"; then
    echo busy
    exit 0
  fi
  """
    + _QUERY
    + """
}
sample "$1"
"""
)

# Route lookup via UDP connect sends no packets. Never authenticate to another
# container or alter SSH state. A route alone is not proof of end-to-end bandwidth.
_CONTAINER_PROBE = """
import json, os, socket, subprocess, sys
from pathlib import Path
src, work, local, *peers = sys.argv[1:]
for path, access in [(src, os.R_OK), (work, os.W_OK)]:
    if os.path.realpath(path) != path or not os.access(path, access | os.X_OK):
        sys.exit(2)
ports = {}
for state in Path('/sys/class/infiniband').glob('*/ports/*/state'):
    if state.read_text().strip().endswith(': ACTIVE'):
        rate = state.with_name('rate').read_text().split()[0]
        ports[state.parents[2].name + '/' + state.parent.name] = float(rate)
if not any(os.access(p, os.R_OK | os.W_OK) for p in Path('/dev/infiniband').glob('uverbs*')):
    sys.exit(3)
routes = []
with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
    sock.bind((local, 0))
    for peer in peers:
        try:
            sock.connect((peer, 9))
            routes.append(peer)
        except OSError:
            continue
def smi(*args):
    return subprocess.check_output(['nvidia-smi', *args], text=True).splitlines()
print(json.dumps(dict(
    devices=smi('--query-gpu=uuid', '--format=csv,noheader'),
    links=[row.split()[1:9] for row in smi('topo', '-m') if row.startswith('GPU')],
    inodes=[os.stat(src).st_ino, os.stat(work).st_ino], ports=ports, routes=routes)))
"""


def _gpus(lines):
    devices, capacity, drivers = [], [], set()
    for index, uuid, model, total, used, util, driver in csv.reader(lines, skipinitialspace=True):
        require(
            int(index) == len(devices)
            and re.fullmatch(r"GPU-[\da-f]{8}(-[\da-f]{4}){3}-[\da-f]{12}", uuid, re.ASCII | re.I)
            and "H100" in model
            and int(total) >= 80000,
            "unexpected H100 device",
        )
        require(0 <= int(used) <= 32 and int(util) == 0, "GPU not idle")
        devices.append(uuid)
        capacity.append(int(total))
        drivers.add(driver)
    require(len(devices) == len(set(devices)) == 8 and len(drivers) == 1, "incomplete host")
    return dict(devices=devices, memory_mib=capacity, driver=drivers.pop())


def _probe(cluster, host):
    inspect = _INSPECT + shlex.quote(cluster["container"])
    cid = _container(cluster, json.loads(ssh(host, inspect + "\n")))
    args = [cluster["inputs_dir"], cluster["work_dir"]]
    probe = [
        "docker",
        "exec",
        "-i",
        cid,
        PYTHON,
        "-I",
        "-B",
        "-",
        *args,
        host,
        *(p for p in cluster["hosts"] if p != host),
    ]
    script = (
        shlex.join(["set", "--", cid, *args])
        + "\n"
        + _SAMPLE
        + shlex.join(probe)
        + " <<'RSI_PROBE'\n"
        + _CONTAINER_PROBE
        + 'RSI_PROBE\nsleep 1\nsample "$1"\n'
        + inspect
        + "\n"
    )
    rows = ssh(host, script).splitlines()
    require("busy" not in rows, "compute process or launcher active")
    require(len(rows) == 18, "missing GPU samples")
    facts = _gpus(rows[:8])
    require(facts == _gpus(rows[9:17]), "host devices changed")
    require(_container(cluster, json.loads(rows[-1])) == cid, "container replaced")
    info = json.loads(rows[8])
    require(facts["devices"] == info["devices"], "container GPU UUID mismatch")
    links = info["links"]
    require(
        len(links) == 8
        and all(len(row) == 8 and any(v.startswith("NV") for v in row) for row in links),
        "missing NVLink topology",
    )
    require(
        info["ports"] and all(0 < rate < 10000 for rate in info["ports"].values()), "RDMA inactive"
    )
    return dict(
        facts,
        container_id=cid,
        inodes=info["inodes"],
        topology={k: info[k] for k in ("links", "ports", "routes")},
    )


def pinned(task, root):
    """Read identity without querying idle state. Safe when recovering a live job."""
    path = Path(root) / "h100-group.json"
    if not path.exists():
        return None
    group = read(path)
    require(group["cluster_id"] == digest(task["cluster"]), "pinned H100 cluster changed")
    require(
        len(group["nodes"]) == len(set(group["nodes"])) == 4
        and set(group["nodes"]) <= set(task["cluster"]["hosts"]),
        "invalid pinned nodes",
    )
    return group


def _group(cluster, hosts, info):
    rows = [info[h] for h in hosts]
    devices = [gpu for row in rows for gpu in row["devices"]]
    require(len(set(devices)) == 32, "duplicate physical GPU")
    require(
        all(
            row["inodes"] == rows[0]["inodes"] and row["driver"] == rows[0]["driver"]
            for row in rows
        ),
        "shared directories or driver mismatch",
    )
    require(
        all(set(hosts) - {h} <= set(info[h]["topology"]["routes"]) for h in hosts),
        "missing inter-node route",
    )
    return dict(
        backend="h100_ssh",
        world_size=32,
        cluster_id=digest(cluster),
        nodes=list(hosts),
        devices=devices,
        container_ids={h: info[h]["container_id"] for h in hosts},
        topology={h: dict(info[h]["topology"], routes=[p for p in hosts if p != h]) for h in hosts},
        details={h: {k: v for k, v in info[h].items() if k != "topology"} for h in hosts},
        allocation="authorized hosts; external reservations unknown",
    )


def discover(task, root, *, exclude=()):
    """Probe every candidate. Once pinned, refuse silent device or container substitution."""
    cluster = task["cluster"]
    validate_cluster(cluster)
    root = Path(root).resolve()
    prior = pinned(task, root)
    info, rejected = {}, {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        pending = {host: pool.submit(_probe, cluster, host) for host in cluster["hosts"]}
        for host, future in pending.items():
            try:
                info[host] = future.result()
            except (ValueError, RuntimeError, KeyError, IndexError, TypeError, csv.Error) as exc:
                rejected[host] = str(exc)[:140]
    with _leases() as (_, leases):
        blocked = {gpu for gpu, (path, _) in leases.items() if path != str(root)}
    blocked.update(exclude)
    for host, row in info.items():
        if host in blocked or not blocked.isdisjoint(row["devices"]):
            rejected[host] = "excluded or leased by another experiment"
    choices, failures = [], set()
    fixed = prior["nodes"] if prior else cluster.get("reproduce_nodes")
    available = set(info) - set(rejected)
    for hosts in [fixed] if fixed else combinations(sorted(available), 4):
        if not available.issuperset(hosts):
            continue
        try:
            group = _group(cluster, hosts, info)
            require(not prior or group == prior, "pinned device, container or topology changed")
            choices.append(group)
        except ValueError as exc:
            failures.add(str(exc))
    selected = max(
        choices,
        default=None,
        key=lambda g: min(sum(t["ports"].values()) for t in g["topology"].values()),
    )
    publish(
        root / "facts" / "h100-probes" / f"{time.time_ns()}.json",
        dict(
            observed=info,
            rejected=rejected,
            failures=sorted(failures),
            selected=selected["nodes"] if selected else [],
        ),
    )
    if not selected:
        raise GroupUnavailable(
            "waiting for four idle, compatible H100 nodes; see facts/h100-probes"
        )
    if not prior:
        publish(root / "h100-group.json", selected)
    return selected
