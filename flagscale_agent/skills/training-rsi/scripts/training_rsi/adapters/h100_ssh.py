"""Mac-side H100 transport. Every launch is journaled before the first submit RPC."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import shlex
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

from ..runner import Pending
from ..state import Conflict, digest, encode, publish, read
from ..task import require
from . import h100_pool as pool, h100_training as training

HERE = Path(__file__).parent


def remote(group, index, request):
    cluster = group["cluster"]
    pool.validate_group(cluster, group)
    require(0 <= index < len(group["nodes"]), "invalid target node")
    require(
        request["work_dir"] == cluster["work_dir"]
        and request.get("inputs", cluster["inputs_dir"]) == cluster["inputs_dir"],
        "request outside authorized mounts",
    )
    if request["action"] in ("inputs", "check"):
        require(
            request["framework_root"] == cluster["framework_root"]
            and request["entrypoint"] == training.entrypoint({"cluster": cluster}),
            "unexpected framework or training entry",
        )
    host = group["nodes"][index]
    cid = group["container_ids"][host]
    # No model-generated shell fragments. Serialize the whole request as data.
    payload = dict(
        request,
        node=index,
        gpus_per_node=cluster["gpus_per_node"],
        world_size=cluster["world_size"],
    )
    body = base64.b64encode(encode(payload).encode()).decode()
    helper = (HERE / "h100_node.py").read_text()
    script = f"""set -eu
docker exec -i {cid} {shlex.quote(cluster["python"])} -I -B - <<'TRAINING_RSI'
__name__ = "h100_control"
{helper}
import base64
request = json.loads(base64.b64decode("{body}"))
try:
    print(json.dumps(serve(request),allow_nan=False))
except Exception as exc:
    print(json.dumps(dict(remote_error=str(exc)[:240])))
TRAINING_RSI
"""
    result = json.loads(pool.ssh(host, script, timeout=120))
    if "remote_error" in result:
        raise RuntimeError(f"{host} {request['action']}: {result['remote_error']}")
    return result


def broadcast(group, request):
    with ThreadPoolExecutor(max_workers=len(group["nodes"])) as executor:
        jobs = [executor.submit(remote, group, i, request) for i in range(len(group["nodes"]))]
        return [j.result() for j in jobs]


def input_fields(task):
    return dict(
        inputs=task["cluster"]["inputs_dir"],
        manifest=task["data"]["manifest"],
        model=task["model"],
        framework_root=task["cluster"]["framework_root"],
        entrypoint=training.entrypoint(task),
        min_sources=task["data"].get("min_sources", 1),
    )


def discover(task, root):
    group = pool.discover(task, root)
    copies = broadcast(
        dict(group, cluster=task["cluster"]),
        dict(
            action="inputs",
            work_dir=task["cluster"]["work_dir"],
            origin_id=task["cluster"].get("origin_id"),
            **input_fields(task),
        ),
    )
    require(all(c == copies[0] for c in copies), "heterogeneous model, data or training entry")
    training.valid_inventory(copies[0], task["data"].get("min_sources", 1))
    return dict(group, inventory=copies[0])


def ticket_for(root, order):
    return digest([str(root.resolve()), order["experiment_id"], order["run_id"]])


def release_completed(work, order):
    root = work.parents[1]
    terminal = read(work / "receipt.json")
    ticket = ticket_for(root, order)
    cluster = read(root / "task.json")["cluster"]
    pool.validate_cluster(cluster)
    if (
        terminal.get("ticket") != ticket
        or terminal.get("run_id") != order["run_id"]
        or terminal.get("status") not in ("passed", "failed")
        or len(order["devices"]) != cluster["world_size"]
        or terminal.get("terminal_nodes") != list(range(pool.node_count(cluster)))
    ):
        raise Conflict("cannot release H100 lease without matched node receipts")
    pool.release(root, order["devices"], ticket)


def bundle(task, plan, order, group, base, ticket):
    spec = training.command(task, plan, order, group["inventory"], base)
    port = 20000 + int(ticket[:8], 16) % 20000
    tree = task["cluster"]["framework_root"]
    directory = PurePosixPath(training.entrypoint(task)).parent
    width = task["cluster"]["gpus_per_node"]
    launch = dict(
        port=port,
        args=spec["args"],
        env=spec["env"],
        pythonpath=f"{tree}:{directory.parent}:{directory}",
        gpus_per_node=width,
        world_size=task["cluster"]["world_size"],
    )
    files = {
        "hostfile": "".join(f"{host} slots={width}\n" for host in group["nodes"]),
        "control.json": encode(spec["control"]),
        "launch.json": encode(launch),
        "node.py": (HERE / "h100_node.py").read_text(),
        "h100_observe.py": (HERE / "h100_observe.py").read_text(),
        "observe.py": (HERE / "observe.py").read_text(),
    }
    if "patch" in plan["edits"]:
        files["variant.py"] = task["search"]["patches"][plan["edits"]["patch"]]["text"]
    return spec, files, port


def prepare(task, plan, order, work, group, request):
    root = work.parents[1]
    ticket = request["ticket"]
    spec, files, port = bundle(task, plan, order, group, PurePosixPath(request["base"]), ticket)
    hashes = {name: hashlib.sha256(content.encode()).hexdigest() for name, content in files.items()}
    # Re-probe at submission, with the lease held. Never change nodes in a series.
    current = pool.discover(task, root)
    require(
        all(group[k] == current[k] for k in ("nodes", "devices", "container_ids", "cluster_id")),
        "group changed before submit",
    )
    remote(
        group,
        0,
        dict(
            request,
            action="prepare",
            files=files,
            port=port,
            master=group["nodes"][0],
        ),
    )
    checked = broadcast(
        group,
        dict(
            request,
            action="check",
            inventory=group["inventory"],
            hashes=hashes,
            **input_fields(task),
        ),
    )
    require(all(r["ticket"] == ticket for r in checked), "missing prepare acknowledgement")
    publish(work / "hostfile", files["hostfile"])
    publish(work / "command.json", spec)
    # Recovery treats the entire group submission as uncertain once this is durable.
    publish(
        work / "submitted.json",
        dict(
            request,
            hashes=hashes,
            nodes=group["nodes"],
            devices=group["devices"],
            port=port,
            started=time.time(),
        ),
    )


def terminal(group, request, timeout_s, work):
    deadline = time.monotonic() + timeout_s
    startup_deadline = min(deadline, time.monotonic() + 12)
    while True:
        rows = broadcast(group, dict(request, action="status"))
        require(len(rows) == len(group["nodes"]), "missing supervisor status")
        publish(work / "last-status.json", rows)
        if all(row["status"] == "finished" for row in rows):
            results = broadcast(group, dict(request, action="collect"))
            require(len(results) == len(group["nodes"]), "missing terminal node receipts")
            for i, row in enumerate(results):
                if (
                    row.get("status") != "finished"
                    or row.get("node") != i
                    or row.get("host") != group["nodes"][i]
                    or row.get("ticket") != request["ticket"]
                ):
                    raise Pending("cannot establish terminal node identities")
            return results
        if any(row.get("status") == "unknown" for row in rows):
            # A detached supervisor needs a moment to publish its handle.
            if time.monotonic() < startup_deadline:
                time.sleep(1)
                continue
            raise Pending(
                f"{work.name}: unknown node state, lease retained; reconcile before resume"
            )
        if time.monotonic() >= deadline:
            raise Pending(f"{work.name}: poll timeout; resume the same experiment")
        time.sleep(10)


def execute(task, plan, order, work):
    root = work.parents[1]
    cluster = task["cluster"]
    group = read(root / "facts/cluster.json")
    # Cached facts must never grant continued access after storage authorization
    # is revoked. Recheck before any SSH call, even when only polling a journal.
    pool.validate_group(cluster, group)
    pinned = pool.pinned(task, root)
    require(
        pinned and all(group.get(k) == v for k, v in pinned.items()), "pinned H100 group changed"
    )
    group = dict(group, cluster=cluster)
    ticket = ticket_for(root, order)
    require(group["devices"] == order["devices"], "frozen devices changed")
    require(
        all(re.fullmatch(r"[A-Za-z0-9_-]+", order[k]) for k in ("experiment_id", "run_id"))
        and order["run_id"] == work.name,
        "invalid run location",
    )
    base = PurePosixPath(cluster["work_dir"]) / order["experiment_id"] / order["run_id"]
    request = dict(
        base=str(base),
        ticket=ticket,
        work_dir=cluster["work_dir"],
        origin_id=cluster.get("origin_id") or order["experiment_id"],
    )
    marker = work / "submitted.json"
    try:
        pool.acquire(root, order["devices"], ticket)
    except ValueError as error:
        raise Pending(str(error)) from error
    try:
        if not marker.exists():
            try:
                prepare(task, plan, order, work, group, request)
            finally:
                # No submit operation is allowed until this marker exists.
                if not marker.exists():
                    pool.release(root, order["devices"], ticket)
            response = broadcast(group, dict(request, action="submit"))
            publish(work / "submission-ack.json", response)
        else:
            journal = read(marker)
            require(
                all(journal[k] == v for k, v in request.items())
                and journal["devices"] == order["devices"]
                and journal["nodes"] == group["nodes"],
                "unexpected submission journal",
            )
            # Do not require idle devices on resume: this allocation may be busy with this job.
            for host in group["nodes"]:
                pool.confirm_container(cluster, host, group["container_ids"][host])
        results = terminal(group, request, order["timeout_s"], work)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        raise Pending(f"{work.name}: {exc}; resume this run, do not resubmit") from exc

    seconds = sum(
        max(0.0, node["ended"] - node["started"]) * cluster["gpus_per_node"] for node in results
    )
    publish(
        work / "nodes.json", [{k: v for k, v in node.items() if k != "records"} for node in results]
    )
    try:
        for node in results:
            for r in node["records"]:
                rank = r["rank"]
                require(type(rank) is int and 0 <= rank < cluster["world_size"], "invalid rank")
                publish(work / f"rank_{rank}.json", r)
        spec = read(work / "command.json")
        require(
            spec == training.command(task, plan, order, group["inventory"], base),
            "launch spec changed",
        )
        raw = training.normalize(task, plan, order, group, spec, results)
        # Overflow in parsed Megatron numbers must yield a failed receipt,
        # not a permanent lease after all supervisors exited.
        encode(raw)
    except (KeyError, IndexError, TypeError, ValueError) as error:
        failures = [s for n in results for s in n.get("errors", [])]
        oom = any("out of memory" in s.lower() or "OutOfMemoryError" in s for s in failures)
        reason = ("oom: " if oom else "") + str(error)
        raw = dict(status="failed", reason=reason, errors=failures, run_id=order["run_id"])
    raw.update(
        device_seconds=seconds, ticket=ticket, terminal_nodes=list(range(len(group["nodes"])))
    )
    publish(work / "receipt.json", raw)
