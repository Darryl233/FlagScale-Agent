"""Read-only SSH/Docker discovery and persistent device leases on the submitting machine."""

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

from ..environment import GroupUnavailable, environment_id, execution_spec, hardware_adapter
from ..isolation import evidence_file, local_path
from ..state import publish, read
from ..task import number, require

# All experiment roots and FLAGSCALE_HOME sandboxes must contend on the same database.
LOCK_DIR = Path.home() / ".flagscale" / "training-rsi" / "locks"


def _check_older_leases(current):
    # Upgrades are offline. Never migrate, alter or release another version's locks.
    for path in LOCK_DIR.glob("*.sqlite"):
        if path == current:
            continue
        require(
            path.is_file()
            and not path.is_symlink()
            and not any(Path(str(path) + suffix).exists() for suffix in ("-journal", "-wal")),
            "cannot verify older device leases",
        )
        try:
            uri = path.absolute().as_uri() + "?mode=ro&immutable=1"
            with closing(sqlite3.connect(uri, uri=True)) as old:
                require(
                    old.execute("SELECT 1 FROM leases LIMIT 1").fetchone() is None,
                    "older device leases still active",
                )
        except sqlite3.Error as exc:
            raise ValueError("cannot verify older device leases") from exc


@contextmanager
def _leases(*, applicant=None):
    LOCK_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    current = LOCK_DIR / "devices.sqlite"
    require(not current.is_symlink(), "unexpected device lease symlink")
    with closing(sqlite3.connect(current, timeout=10)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS leases(gpu TEXT PRIMARY KEY, root TEXT, owner TEXT)")
        leases = {
            device: (root, owner) for device, root, owner in db.execute("SELECT * FROM leases")
        }
        if applicant and applicant not in leases.values():
            _check_older_leases(current)
        yield db, leases


def _change(root, devices, owner, take):
    key = str(Path(root).resolve()), owner
    require(isinstance(owner, str) and owner, "missing run owner")
    require(
        isinstance(devices, (list, tuple))
        and devices
        and all(isinstance(device, str) and device for device in devices)
        and len(devices) == len(set(devices)),
        "empty or duplicate device list",
    )
    with _leases(applicant=key if take else None) as (db, leases):
        held = {device for device, who in leases.items() if who == key}
        if not take and not held:
            return
        require(not held or held == set(devices), "device set changed for existing lease")
        require(all(leases.get(d, key) == key for d in devices), "device locked by another run")
        if take and not held:
            db.executemany("INSERT INTO leases VALUES(?,?,?)", [(d, *key) for d in devices])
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


def node_count(task):
    cluster = task["cluster"]
    world, per_node = cluster["world_size"], cluster["devices_per_node"]
    require(
        type(world) is int
        and type(per_node) is int
        and world > 0
        and per_node > 0
        and world % per_node == 0,
        "world_size must fill an integral number of nodes",
    )
    return world // per_node


def validate_cluster(task):
    """Trust only the submitting user's allowlist, including when resuming a saved task."""
    cluster, execution = task["cluster"], task["execution"]
    require(execution.get("type") == "ssh_docker", "expected SSH/Docker execution")
    adapter = hardware_adapter(task)
    require(
        execution_spec(task).device_interface in adapter.INTERFACES,
        "incompatible hardware and execution",
    )
    adapter.validate(task)
    storage = _absolute(os.environ.get("TRAINING_RSI_STORAGE_ROOT"), "TRAINING_RSI_STORAGE_ROOT")
    require(
        all("storage_root" not in part for part in (task, cluster, execution)),
        "storage authorization cannot come from a task",
    )
    inputs, work = (_absolute(execution[k], k) for k in ("inputs_dir", "work_dir"))
    require(
        storage in inputs.parents and storage in work.parents,
        "inputs and work must be below TRAINING_RSI_STORAGE_ROOT",
    )
    require(
        inputs != work and inputs not in work.parents and work not in inputs.parents,
        "overlapping input and work mounts",
    )
    executable = _absolute(execution["python"], "python")
    framework = _absolute(task["framework"]["root"], "framework.root")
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
    count = node_count(task)
    capacities = cluster["capacity_gib"]
    if isinstance(capacities, list):
        require(len(capacities) == cluster["world_size"], "one capacity per rank required")
    else:
        capacities = [capacities]
    for value in capacities:
        number(value, "capacity_gib", minimum=0.001)
    hosts = cluster["hosts"]
    require(
        isinstance(hosts, list)
        and len(hosts) >= count
        and all(isinstance(h, str) and str(IPv4Address(h)) == h for h in hosts)
        and len(set(hosts)) == len(hosts),
        "expected authorized IPv4 hosts for all ranks",
    )
    require(
        re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", execution["container"]), "bad container name"
    )
    require(re.fullmatch(r"sha256:[0-9a-f]{64}", execution["image_id"]), "bad image ID")
    require(
        "reproduce_nodes" not in cluster and "origin_id" not in cluster,
        "reproduction settings belong in execution",
    )
    if "reproduce_nodes" in execution:
        nodes = execution["reproduce_nodes"]
        require(
            isinstance(nodes, list)
            and len(nodes) == len(set(nodes)) == count
            and set(nodes) <= set(hosts),
            "expected authorized reproduction hosts",
        )


def validate_group(task, group):
    validate_cluster(task)
    cluster = task["cluster"]
    nodes = group["nodes"]
    require(group["cluster_id"] == environment_id(task), "pinned cluster changed")
    require(
        isinstance(nodes, list)
        and len(nodes) == len(set(nodes)) == node_count(task)
        and set(nodes) <= set(cluster["hosts"])
        and nodes == task["execution"].get("reproduce_nodes", nodes),
        "invalid pinned nodes",
    )
    devices = group["devices"]
    require(
        isinstance(devices, list)
        and all(isinstance(v, str) and v for v in devices)
        and len(devices) == len(set(devices)) == cluster["world_size"]
        and group.get("world_size", len(devices)) == len(devices),
        "invalid pinned devices",
    )
    require(
        set(group["container_ids"]) == set(nodes)
        and all(re.fullmatch(r"[0-9a-f]{64}", group["container_ids"][h]) for h in nodes),
        "invalid pinned container",
    )
    if "details" in group:
        rows = [group["details"][host] for host in nodes]
        require(
            all(len(row["devices"]) == cluster["devices_per_node"] for row in rows)
            and all(group["details"][h]["container_id"] == group["container_ids"][h] for h in nodes)
            and [d for row in rows for d in row["devices"]] == devices,
            "pinned group does not match probe records",
        )
        hardware_adapter(task).validate_nodes(rows)
        require(group.get("observed_model") == rows[0]["model"], "pinned model mismatch")


def ssh(host, script, *, timeout=60):
    """Use the authenticated SSH configuration. Keep scripts off the command line."""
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
            errors="replace",
            timeout=timeout,
            env={k: os.environ[k] for k in allowed if k in os.environ},
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        raise RuntimeError(f"{host} SSH unavailable or timed out") from e
    if ret.returncode:
        # OpenSSH reserves 255 for connection failures. The probe maps failed
        # inspect/top calls to separate statuses. Never publish remote stderr.
        if ret.returncode == 255:
            reason = "SSH connection failed"
        elif ret.returncode == 71 and _SAMPLE in script:
            reason = "docker top failed"
        elif ret.returncode == 70 and _INSPECT in script:
            missing = re.search(r"\bno such (container|object)\b", ret.stderr, re.I)
            reason = "Docker container not found" if missing else "docker inspect failed"
        else:
            reason = f"remote command failed ({ret.returncode})"
        raise RuntimeError(f"{host} {reason}")
    return ret.stdout


# Ask for only the necessary Docker metadata. Never return the container environment.
_INSPECT = (
    "docker inspect --type container --format "
    "'[{{json .Id}},{{json .Image}},{{json .State.Status}},"
    "{{json .HostConfig.Privileged}},{{json .Mounts}}]' -- "
)


def _inspect(task):
    return _INSPECT + shlex.quote(task["execution"]["container"]) + " || exit 70"


def _container(task, meta):
    execution = task["execution"]
    cid, image, state, privileged, mounts = meta
    require(
        re.fullmatch(r"[0-9a-f]{64}", cid)
        and image == execution["image_id"]
        and state == "running"
        and privileged is False,
        "container identity, state or privilege mismatch",
    )
    required = {execution["inputs_dir"]: False, execution["work_dir"]: True}
    for mount in mounts:
        src, dst, rw = mount["Source"], mount["Destination"], mount["RW"]
        require(mount["Type"] == "bind" and type(rw) is bool, "unexpected volume")
        _absolute(dst, "mount destination")
        if dst in required:
            require(src == dst and rw is required.pop(dst), "incorrect input/work bind or access")
        elif src == "/dev/null" and rw is False and dst.startswith(("/run/", "/var/run/", "/dev/")):
            continue
        elif hardware_adapter(task).allowed_mount(src, dst, rw):
            continue
        else:
            raise ValueError("unexpected mount, isolate this experiment from historical data")
    require(not required, "missing input or work mount")
    return cid


_SAMPLE = """set -euo pipefail
export LC_ALL=C
for d in "$2" "$3"; do test "$(readlink -e -- "$d")" = "$d"; done
sample() {
  processes=$(docker top "$1" -eo pid,comm) || exit 71
  grep -Eq '^[[:space:]]*[0-9]+[[:space:]]+[^[:space:]]' <<<"$processes" || exit 71
  if grep -Eq '^[[:space:]]*[0-9]+[[:space:]]+(torchrun|pt_elastic|python[0-9.]*|pt_main_thread|mpirun)[[:space:]]*$' <<<"$processes"; then
    echo busy
    exit 0
  fi
"""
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
    ports.clear()
routes = []
with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
    sock.bind((local, 0))
    for peer in peers:
        try:
            sock.connect((peer, 9))
            routes.append(peer)
        except OSError:
            continue
info = dict(inodes=[os.stat(src).st_ino, os.stat(work).st_ino], ports=ports, routes=routes)
"""


def confirm_container(task, host, cid):
    """Confirm the authorized container identity without requiring idle devices."""
    validate_cluster(task)
    require(host in task["cluster"]["hosts"], "unexpected recovery host")
    current = _container(task, json.loads(ssh(host, _inspect(task) + "\n")))
    require(current == cid, "container replaced since submission")


def _probe(task, host):
    cluster, execution = task["cluster"], task["execution"]
    adapter = hardware_adapter(task)
    inspect = _inspect(task)
    cid = _container(task, json.loads(ssh(host, inspect + "\n")))
    args = [execution["inputs_dir"], execution["work_dir"]]
    probe = [
        "docker",
        "exec",
        "-i",
        cid,
        execution["python"],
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
        + adapter.HOST_SAMPLE
        + '}\nsample "$1"\n'
        + shlex.join(probe)
        + " <<'RSI_PROBE'\n"
        + _CONTAINER_PROBE
        + adapter.CONTAINER_PROBE
        + "print(json.dumps(info, allow_nan=False))\n"
        + 'RSI_PROBE\nsleep 1\nsample "$1"\n'
        + inspect
        + "\n"
    )
    rows = ssh(host, script).splitlines()
    require("busy" not in rows, "compute process or launcher active")
    width = cluster["devices_per_node"]
    require(len(rows) == 2 * width + 2, "missing device samples")
    facts = adapter.sample(task, rows[:width])
    require(facts == adapter.sample(task, rows[width + 1 : -1]), "host devices changed")
    require(_container(task, json.loads(rows[-1])) == cid, "container replaced")
    info = json.loads(rows[width])
    require(
        isinstance(info["inodes"], list)
        and len(info["inodes"]) == 2
        and all(type(v) is int and v > 0 for v in info["inodes"]),
        "invalid shared mount identity",
    )
    require(
        isinstance(info["routes"], list) and all(h in cluster["hosts"] for h in info["routes"]),
        "unexpected peer routes",
    )
    return dict(
        facts,
        container_id=cid,
        inodes=info["inodes"],
        topology=dict(adapter.topology(task, facts, info), routes=info["routes"]),
    )


def pinned(task, root):
    """Read identity without querying idle state. Safe when recovering a live job."""
    root = Path(root).resolve()
    path = local_path(root, root / "device-group.json")
    if not path.exists():
        return None
    group = read(evidence_file(root, path))
    validate_group(task, group)
    return group


def _group(task, hosts, info):
    cluster = task["cluster"]
    rows = [info[h] for h in hosts]
    hardware_adapter(task).validate_nodes(rows)
    devices = [device for row in rows for device in row["devices"]]
    require(len(set(devices)) == cluster["world_size"], "duplicate physical device")
    # Inventory uses advertised GiB. Account for device memory reserved by the
    # driver. Timing receipts independently enforce actual per-rank capacities.
    capacities = [n for row in rows for n in row["memory_mib"]]
    expected = cluster["capacity_gib"]
    if not isinstance(expected, list):
        expected = [expected] * cluster["world_size"]
    require(
        len(expected) == len(capacities)
        and all((n + 1023) // 1024 >= target for n, target in zip(capacities, expected)),
        "insufficient physical device capacity",
    )
    require(
        all(row["inodes"] == rows[0]["inodes"] for row in rows),
        "shared directories mismatch",
    )
    require(
        all(set(hosts) - {h} <= set(info[h]["topology"]["routes"]) for h in hosts),
        "missing inter-node route",
    )
    return dict(
        world_size=cluster["world_size"],
        cluster_id=environment_id(task),
        observed_model=rows[0]["model"],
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
    validate_cluster(task)
    root = Path(root).resolve()
    prior = pinned(task, root)
    info, rejected = {}, {}
    with ThreadPoolExecutor() as pool:
        pending = {host: pool.submit(_probe, task, host) for host in cluster["hosts"]}
        for host, future in pending.items():
            try:
                info[host] = future.result()
            except (ValueError, RuntimeError, KeyError, IndexError, TypeError, csv.Error) as exc:
                rejected[host] = str(exc)[:140]
    with _leases() as (_, leases):
        blocked = {device for device, (path, _) in leases.items() if path != str(root)}
    blocked.update(exclude)
    for host, row in info.items():
        if host in blocked or not blocked.isdisjoint(row["devices"]):
            rejected[host] = "excluded or leased by another experiment"
    selected, failures = None, set()
    fixed = prior["nodes"] if prior else task["execution"].get("reproduce_nodes")
    available = set(info) - set(rejected)
    count = node_count(task)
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
            group = _group(task, hosts, info)
            require(not prior or group == prior, "pinned device, container or topology changed")
            selected = group
            break
        except ValueError as exc:
            failures.add(str(exc))
    publish(
        local_path(root, root / "facts" / "device-probes" / f"{time.time_ns()}.json"),
        dict(
            observed=info,
            rejected=rejected,
            failures=sorted(failures),
            selected=selected["nodes"] if selected else [],
        ),
    )
    if not selected:
        raise GroupUnavailable(
            f"waiting for {count} idle, compatible nodes; see facts/device-probes"
        )
    if not prior:
        publish(root / "device-group.json", selected)
    return selected
