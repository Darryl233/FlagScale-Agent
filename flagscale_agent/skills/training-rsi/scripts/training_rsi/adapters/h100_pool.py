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

# All experiment roots and FLAGSCALE_HOME sandboxes must contend on the same database.
LOCK_DIR = Path.home() / ".flagscale" / "training-rsi" / "locks"


class GroupUnavailable(ValueError):
    """No authorized group of the requested size is currently usable."""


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


def _absolute(value, name):
    require(isinstance(value, str) and value.isprintable(), f"invalid {name}")
    path = PurePosixPath(value)
    require(
        path.anchor == "/" and path.name and str(path) == value and ".." not in path.parts,
        f"expected a canonical absolute path for {name}",
    )
    return path


def node_count(cluster):
    world, per_node = cluster["world_size"], cluster["gpus_per_node"]
    require(
        type(world) is int
        and type(per_node) is int
        and world > 0
        and per_node > 0
        and world % per_node == 0,
        "world_size must fill an integral number of H100 nodes",
    )
    return world // per_node


def validate_cluster(cluster):
    """Trust only the launching Mac's allowlist, including when resuming a saved task."""
    storage = _absolute(os.environ.get("TRAINING_RSI_STORAGE_ROOT"), "TRAINING_RSI_STORAGE_ROOT")
    require("storage_root" not in cluster, "storage authorization cannot come from a task")
    inputs, work = (_absolute(cluster[k], k) for k in ("inputs_dir", "work_dir"))
    require(
        storage in inputs.parents and storage in work.parents,
        "inputs and work must be below TRAINING_RSI_STORAGE_ROOT",
    )
    require(
        inputs != work and inputs not in work.parents and work not in inputs.parents,
        "overlapping input and work mounts",
    )
    executable = _absolute(cluster["python"], "python")
    framework = _absolute(cluster["framework_root"], "framework_root")
    require(
        re.fullmatch(r"python(?:3(?:[.][0-9]+)?)?", executable.name)
        and ":" not in str(framework)
        and ":" not in str(executable),
        "expected Python interpreter and a single framework directory",
    )
    require(
        all(
            path != storage and storage not in path.parents and path not in storage.parents
            for path in (executable, framework)
        ),
        "training runtime must come from the image",
    )
    count = node_count(cluster)
    hosts = cluster["hosts"]
    require(
        isinstance(hosts, list)
        and len(hosts) >= count
        and all(isinstance(h, str) and str(IPv4Address(h)) == h for h in hosts)
        and len(set(hosts)) == len(hosts),
        "expected authorized H100 IPv4 hosts for all ranks",
    )
    require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", cluster["container"]), "bad container name")
    require(re.fullmatch(r"sha256:[0-9a-f]{64}", cluster["image_id"]), "bad image ID")
    if "reproduce_nodes" in cluster:
        nodes = cluster["reproduce_nodes"]
        require(
            isinstance(nodes, list)
            and len(nodes) == len(set(nodes)) == count
            and set(nodes) <= set(hosts),
            "expected authorized reproduction hosts",
        )


def validate_group(cluster, group):
    validate_cluster(cluster)
    nodes = group["nodes"]
    require(group["cluster_id"] == digest(cluster), "pinned H100 cluster changed")
    require(
        isinstance(nodes, list)
        and len(nodes) == len(set(nodes)) == node_count(cluster)
        and set(nodes) <= set(cluster["hosts"])
        and nodes == cluster.get("reproduce_nodes", nodes),
        "invalid pinned nodes",
    )
    devices = group["devices"]
    require(len(devices) == len(set(devices)) == cluster["world_size"], "invalid pinned devices")
    require(
        all(re.fullmatch(r"[0-9a-f]{64}", group["container_ids"][h]) for h in nodes),
        "invalid pinned container",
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
devices = smi('--query-gpu=uuid', '--format=csv,noheader')
matrix = [line.split() for line in smi('topo', '-m')]
links = [row[1:len(devices)+1] for row in matrix if row and row[0].startswith('GPU') and row[0][3:].isdigit()]
print(json.dumps(dict(
    devices=devices, links=links,
    inodes=[os.stat(src).st_ino, os.stat(work).st_ino], ports=ports, routes=routes)))
"""


def _gpus(lines, width):
    devices, capacity, drivers = [], [], set()
    for index, uuid, model, total, used, util, driver in csv.reader(lines, skipinitialspace=True):
        require(
            int(index) == len(devices)
            and re.fullmatch(r"GPU-[\da-f]{8}(-[\da-f]{4}){3}-[\da-f]{12}", uuid, re.ASCII | re.I)
            and "H100" in model
            and int(total) > 0,
            "unexpected H100 device",
        )
        require(0 <= int(used) <= 32 and int(util) == 0, "GPU not idle")
        devices.append(uuid)
        capacity.append(int(total))
        drivers.add(driver)
    require(len(devices) == len(set(devices)) == width and len(drivers) == 1, "incomplete host")
    return dict(devices=devices, memory_mib=capacity, driver=drivers.pop())


def confirm_container(cluster, host, expected):
    """Confirm the authorized container identity without requiring an idle GPU."""
    validate_cluster(cluster)
    require(host in cluster["hosts"], "unexpected recovery host")
    inspect = _INSPECT + shlex.quote(cluster["container"])
    current = _container(cluster, json.loads(ssh(host, inspect + "\n")))
    require(current == expected, "container replaced since submission")


def _probe(cluster, host):
    inspect = _INSPECT + shlex.quote(cluster["container"])
    cid = _container(cluster, json.loads(ssh(host, inspect + "\n")))
    args = [cluster["inputs_dir"], cluster["work_dir"]]
    probe = [
        "docker",
        "exec",
        "-i",
        cid,
        cluster["python"],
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
    width = cluster["gpus_per_node"]
    require(len(rows) == 2 * width + 2, "missing GPU samples")
    facts = _gpus(rows[:width], width)
    require(facts == _gpus(rows[width + 1 : -1], width), "host devices changed")
    require(_container(cluster, json.loads(rows[-1])) == cid, "container replaced")
    info = json.loads(rows[width])
    require(facts["devices"] == info["devices"], "container GPU UUID mismatch")
    links = info["links"]
    require(
        len(links) == width
        and all(
            len(row) == width and (width == 1 or any(v.startswith("NV") for v in row))
            for row in links
        ),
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
    validate_group(task["cluster"], group)
    return group


def _group(cluster, hosts, info):
    rows = [info[h] for h in hosts]
    devices = [gpu for row in rows for gpu in row["devices"]]
    require(len(set(devices)) == cluster["world_size"], "duplicate physical GPU")
    # Inventory uses advertised GiB. Account for device memory reserved by the
    # driver. Timing receipts independently enforce actual per-rank capacities.
    capacities = [n for row in rows for n in row["memory_mib"]]
    expected = cluster["capacity_gib"]
    if not isinstance(expected, list):
        expected = [expected] * cluster["world_size"]
    require(
        len(expected) == len(capacities)
        and all((n + 1023) // 1024 >= target for n, target in zip(capacities, expected)),
        "insufficient physical GPU capacity",
    )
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
        world_size=cluster["world_size"],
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
    with ThreadPoolExecutor() as pool:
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
    selected, failures = None, set()
    fixed = prior["nodes"] if prior else cluster.get("reproduce_nodes")
    available = set(info) - set(rejected)
    count = node_count(cluster)
    # Try the highest minimum active link capacity first. Stop at the first
    # compatible group instead of materializing all C(pool_size, count) records.
    ordered = sorted(available, key=lambda h: (-sum(info[h]["topology"]["ports"].values()), h))
    groups = (
        (*prefix, ordered[end])
        for end in range(count - 1, len(ordered))
        for prefix in combinations(ordered[:end], count - 1)
    )
    for hosts in [fixed] if fixed else groups:
        if not available.issuperset(hosts):
            continue
        try:
            group = _group(cluster, hosts, info)
            require(not prior or group == prior, "pinned device, container or topology changed")
            selected = group
            break
        except ValueError as exc:
            failures.add(str(exc))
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
            f"waiting for {count} idle, compatible H100 nodes; see facts/h100-probes"
        )
    if not prior:
        publish(root / "h100-group.json", selected)
    return selected
