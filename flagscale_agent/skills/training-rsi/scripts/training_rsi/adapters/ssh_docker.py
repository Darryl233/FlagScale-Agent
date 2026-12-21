"""SSH and Docker transport. Every launch is journaled before the first submit RPC."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import shlex
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

from ..environment import environment_id, framework_adapter
from ..isolation import evidence_file
from ..runner import Pending
from ..state import Conflict, digest, encode, publish, read
from ..task import require
from . import resource_pool as pool

HERE = Path(__file__).parent


def prepare_task(task, base):
    require(
        set(task["execution"])
        == {"type", "python", "image_id", "container", "inputs_dir", "work_dir"},
        "unexpected or missing SSH/Docker fields",
    )
    validate_access(task)


def validate_access(task):
    pool.validate_cluster(task)


def preflight(task, root):
    facts = discover(task, root)
    return dict(
        platform=task["hardware"]["model"],
        observed_model=facts.get("observed_model"),
        nodes=facts["nodes"],
        device_count=len(facts["devices"]),
        sources=len(facts["inventory"]["sources"]),
        input_id=digest(facts["inventory"]),
        submitted=False,
    )


def remote(group, index, request):
    task = group["task"]
    cluster, execution = task["cluster"], task["execution"]
    pool.validate_group(task, group)
    require(0 <= index < len(group["nodes"]), "invalid target node")
    require(
        request["work_dir"] == execution["work_dir"]
        and request.get("inputs", execution["inputs_dir"]) == execution["inputs_dir"],
        "request outside authorized mounts",
    )
    inspector = ""
    if request["action"] in ("inputs", "check"):
        framework = framework_adapter(task)
        require(
            all(request.get(k) == v for k, v in framework.input_fields(task).items()),
            "unexpected input or framework fields",
        )
        # Only input checks need the framework's trusted, standalone inventory probe.
        inspector = framework.input_probe(task)
    host = group["nodes"][index]
    cid = group["container_ids"][host]
    # No model-generated shell fragments. Serialize the whole request as data.
    payload = dict(
        request,
        node=index,
        devices_per_node=cluster["devices_per_node"],
        world_size=cluster["world_size"],
    )
    body = base64.b64encode(encode(payload).encode()).decode()
    helper = (HERE / "remote_node.py").read_text()
    script = f"""set -eu
docker exec -i {cid} {shlex.quote(execution["python"])} -I -B - <<'TRAINING_RSI'
__name__ = "training_control"
{helper}
{inspector}
import base64
request = json.loads(base64.b64decode("{body}"))
try:
    print(json.dumps(serve(request, inspect_inputs={"inputs" if inspector else "None"}),allow_nan=False))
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


def discover(task, root):
    execution = task["execution"]
    training = framework_adapter(task)
    group = pool.discover(task, root)
    copies = broadcast(
        dict(group, task=task),
        dict(
            action="inputs",
            work_dir=execution["work_dir"],
            origin_id=execution.get("origin_id"),
            **training.input_fields(task),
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
    task = read(evidence_file(root, root / "task.json"))
    pool.validate_cluster(task)
    if (
        terminal.get("ticket") != ticket
        or terminal.get("run_id") != order["run_id"]
        or terminal.get("status") not in ("passed", "failed")
        or len(order["devices"]) != task["cluster"]["world_size"]
        or terminal.get("terminal_nodes") != list(range(pool.node_count(task)))
    ):
        raise Conflict("cannot release device lease without matched node receipts")
    pool.release(root, order["devices"], ticket)


def bundle(task, plan, order, group, base, ticket):
    training = framework_adapter(task)
    spec = training.command(task, plan, order, group["inventory"], base)
    port = 20000 + int(ticket[:8], 16) % 20000
    deploy = training.deployment(task)
    require(
        "training_entry.py" in deploy["files"]
        and set(deploy["files"]) <= {"training_entry.py", "observe.py", "device_observe.py"},
        "unexpected training files",
    )
    width = task["cluster"]["devices_per_node"]
    launch = dict(
        port=port,
        args=spec["args"],
        env=spec["env"],
        pythonpath=deploy["pythonpath"],
        log_marker=deploy.get("log_marker", ""),
        devices_per_node=width,
        world_size=task["cluster"]["world_size"],
    )
    files = {
        "hostfile": "".join(f"{host} slots={width}\n" for host in group["nodes"]),
        "control.json": encode(spec["control"]),
        "launch.json": encode(launch),
        "node.py": (HERE / "remote_node.py").read_text(),
        **deploy["files"],
    }
    if "patch" in plan["edits"]:
        files["variant.py"] = task["search"]["patches"][plan["edits"]["patch"]]["text"]
    return spec, files, port


def prepare(task, plan, order, work, group, request):
    root = work.parents[1]
    ticket = request["ticket"]
    training = framework_adapter(task)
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
            **training.input_fields(task),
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
            cluster_id=environment_id(task),
            nodes=group["nodes"],
            devices=group["devices"],
            port=port,
            started=time.time(),
        ),
    )
    return hashes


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
    cluster, execution = task["cluster"], task["execution"]
    training = framework_adapter(task)
    group = read(evidence_file(root, root / "facts/cluster.json"))
    # Cached facts must never grant continued access after storage authorization
    # is revoked. Recheck before any SSH call, even when only polling a journal.
    pool.validate_group(task, group)
    pinned = pool.pinned(task, root)
    require(
        pinned and all(group.get(k) == v for k, v in pinned.items()), "pinned device group changed"
    )
    group = dict(group, task=task)
    ticket = ticket_for(root, order)
    require(group["devices"] == order["devices"], "frozen devices changed")
    require(
        all(re.fullmatch(r"[A-Za-z0-9_-]+", order[k]) for k in ("experiment_id", "run_id"))
        and order["run_id"] == work.name,
        "invalid run location",
    )
    base = PurePosixPath(execution["work_dir"]) / order["experiment_id"] / order["run_id"]
    request = dict(
        base=str(base),
        ticket=ticket,
        work_dir=execution["work_dir"],
        origin_id=execution.get("origin_id") or order["experiment_id"],
    )
    marker = work / "submitted.json"
    try:
        pool.acquire(root, order["devices"], ticket)
    except ValueError as error:
        raise Pending(str(error)) from error
    try:
        if not marker.exists():
            try:
                hashes = prepare(task, plan, order, work, group, request)
            finally:
                # No submit operation is allowed until this marker exists.
                if not marker.exists():
                    pool.release(root, order["devices"], ticket)
            response = broadcast(group, dict(request, action="submit", hashes=hashes))
            publish(work / "submission-ack.json", response)
        else:
            journal = read(evidence_file(root, marker))
            require(
                all(journal[k] == v for k, v in request.items())
                and journal["devices"] == order["devices"]
                and journal["nodes"] == group["nodes"]
                and journal["cluster_id"] == environment_id(task),
                "unexpected submission journal",
            )
            # Do not require idle devices on resume: this allocation may be busy with this job.
            for host in group["nodes"]:
                pool.confirm_container(task, host, group["container_ids"][host])
        results = terminal(group, request, order["timeout_s"], work)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        raise Pending(f"{work.name}: {exc}; resume this run, do not resubmit") from exc

    seconds = sum(
        max(0.0, node["ended"] - node["started"]) * cluster["devices_per_node"] for node in results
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
        # Overflow in parsed training metrics must yield a failed receipt,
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
