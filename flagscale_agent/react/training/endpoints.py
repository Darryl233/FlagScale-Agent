"""Run the portable receipt writer at each endpoint, with an independent local spool."""

from __future__ import annotations

import base64
import hashlib
import inspect
import json
import os
import re
import shlex
import socket
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from importlib import import_module
from pathlib import Path

from .store import ATTEMPT_PURPOSES, SCRIPTS

writer = import_module(SCRIPTS + "resources.command_receipt")


def workspace_file(root, name):
    path = root / name
    if path.resolve(strict=True) != path or root not in path.parents or not path.is_file():
        raise ValueError(f"expected a regular file in the current workspace: {name}")
    return path


def fingerprint(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def submission(root, args):
    """Resolve the same immutable endpoint plan at guard time and submission time."""
    if "job_file" not in args and "job_sha256" not in args:
        return args
    name = args.get("job_file")
    if not isinstance(name, str) or Path(name).is_absolute():
        raise ValueError("job_file requires a relative workspace path")
    raw = workspace_file(root, name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.get("job_sha256"):
        raise ValueError("job_file digest mismatch, inspect the plan before submitting")
    spec = json.loads(raw)
    allowed = {"jobs", "devices", "owner", "id", "purpose"}
    if not isinstance(spec, dict) or "jobs" not in spec or spec.keys() - allowed:
        raise ValueError(
            'job_file requires {"jobs": {endpoint: job, ...}} plus optional devices, owner, id, purpose'
        )
    conflicts = sorted(k for k in spec.keys() & args.keys() if spec[k] != args[k])
    if conflicts:
        hint = ""
        if "devices" in conflicts:
            left, right = spec["devices"], args["devices"]
            if (
                isinstance(left, list)
                and isinstance(right, list)
                and all(isinstance(d, str) and d.strip() for d in left + right)
                and len(left) == len(right) == len(set(left))
                and set(left) == set(right)
            ):
                hint = " Same devices in different order. Verify rank mapping."
        raise ValueError(
            f"job_file contradicts explicit submission fields: {', '.join(conflicts)}.{hint} "
            "Verify the plan, then omit fields already in the file or mirror them exactly."
        )
    if "purpose" in spec and spec["purpose"] not in ATTEMPT_PURPOSES:
        raise ValueError("invalid job_file purpose")
    validate(spec["jobs"])
    return {**args, **spec}


def validate(jobs):
    if not isinstance(jobs, dict) or not jobs:
        raise ValueError("provide jobs mapping endpoint to argv, optional transport and directory")
    for node, job in jobs.items():
        if not isinstance(job, dict) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", node):
            raise ValueError("use path-free endpoint names")
        if "expected_host" in job and (
            not isinstance(job["expected_host"], str) or not job["expected_host"].strip()
        ):
            raise ValueError("expected_host must be the observed endpoint hostname")
        for key in ("argv", "transport"):
            if key == "transport" and key not in job:
                continue
            args = job[key]
            if (
                not isinstance(args, list)
                or not args
                or not all(isinstance(a, str) and "\0" not in a for a in args)
            ):
                raise ValueError(f"{key} requires an argument list")
        if job.get("transport"):
            if job["transport"][-1] != "-" or not Path(job.get("directory", "")).is_absolute():
                raise ValueError(
                    "remote jobs need a Python stdin transport ending in '-' and a new absolute directory"
                )
        elif "directory" in job:
            raise ValueError("local receipt directories are assigned within this workspace")


def commands(jobs):
    return "\n".join(
        shlex.join(job.get("transport", [])) + "\n" + shlex.join(job["argv"])
        for job in jobs.values()
    )


def verify_hosts(jobs, env):
    """Check pinned targets before reservation. The writer still creates the leaf exclusively."""

    def inspect(item):
        node, job = item
        program = "import socket; print(socket.gethostname())\n"
        directory = job.get("directory")
        if directory:
            target = Path(directory)
            if ".." in target.parts:
                raise ValueError(f"{node}: use a receipt directory without '..' traversal")
            # A single transport call. Do not inspect anything on a mismatched
            # host, list siblings, create paths or follow a pre-existing leaf.
            program = f"""import socket
host = socket.gethostname()
print(host)
if host == {job["expected_host"]!r}:
    import os, stat
    try:
        if not stat.S_ISDIR(os.lstat({str(target.parent)!r}).st_mode):
            print("invalid_parent")
        else:
            try:
                os.lstat({str(target)!r})
            except FileNotFoundError:
                print("ready")
            else:
                print("occupied")
    except FileNotFoundError:
        print("missing_parent")
    except OSError:
        print("inaccessible")
"""
        result = subprocess.run(
            job.get("transport", [sys.executable, "-I", "-B", "-"]),
            input=program,
            capture_output=True,
            text=True,
            env=env,
        )
        actual = result.stdout.strip()
        if directory:
            actual, _, state = actual.partition("\n")
        if result.returncode or actual != job["expected_host"]:
            raise ValueError(
                f"{node}: expected_host={job['expected_host']!r}, observed={actual[:255]!r}, "
                f"rc={result.returncode}; check transport and SSH ControlPath before submitting"
            )
        if directory and state != "ready":
            reason = {
                "invalid_parent": "receipt parent is not a directory or is a symlink",
                "missing_parent": "receipt parent does not exist",
                "occupied": "receipt directory already exists",
                "inaccessible": "cannot inspect receipt directory or parent",
            }.get(state, "unconfirmed receipt directory preflight")
            raise ValueError(f"{node}: {reason} for {directory!r}; no attempt submitted")

    pinned = [(n, j) for n, j in jobs.items() if "expected_host" in j]
    if pinned:
        with ThreadPoolExecutor(max_workers=len(pinned)) as pool:
            list(pool.map(inspect, pinned))


def inspect_identity(root, name, node, job, env):
    """Read the direct child's identity using only the attempt's recorded endpoint binding."""
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name):
        raise ValueError("invalid attempt ID")
    validate({node: job})
    expected = job.get("expected_host")
    digest = hashlib.sha256(b"\0".join(map(os.fsencode, job["argv"]))).hexdigest()
    if "transport" not in job:
        local = Path(root) / "search" / "runs" / name / node / "local"
        return writer.inspect_identity(local, name, node, expected, digest)

    # Send neither the original command nor any code capable of launching it.
    args = (job["directory"], name, node, expected, digest)
    program = "\n".join(
        [
            "import sys; sys.dont_write_bytecode = True",
            "import json, os, socket, stat",
            "from pathlib import Path",
            inspect.getsource(writer.process_identity),
            inspect.getsource(writer.inspect_identity),
            f"print(json.dumps(inspect_identity(*{args!r})))",
        ]
    )
    unknown = dict(
        attempt=name,
        endpoint=node,
        status="unknown",
        scope="No verified endpoint observation. Training state is unknown.",
    )
    try:
        response = subprocess.run(
            job["transport"],
            cwd=root,
            env=env,
            input=program.encode(),
            capture_output=True,
        )
        if response.returncode:
            return dict(unknown, reason="transport_error", returncode=response.returncode)
        result = json.loads(response.stdout)
    except OSError:
        return dict(unknown, reason="transport_error")
    except (ValueError, RecursionError):
        return dict(unknown, reason="invalid_response")
    if (
        not isinstance(result, dict)
        or result.get("attempt") != name
        or result.get("endpoint") != node
        or result.get("status") not in ("unknown", "identity_match", "exit_recorded")
        or not isinstance(result.get("host"), str)
        or not result["host"]
    ):
        return dict(unknown, reason="invalid_response")
    if expected is not None and result.get("host") != expected:
        return dict(unknown, reason="host_mismatch")
    status = result["status"]
    if (
        (status != "unknown" and result.get("argv_sha256") != digest)
        or (
            status == "identity_match"
            and (type(result.get("pid")) is not int or result["pid"] <= 0)
        )
        or (status == "exit_recorded" and type(result.get("exit_code")) is not int)
        or (
            "isolated_child_group" in result
            and (status != "identity_match" or type(result["isolated_child_group"]) is not bool)
        )
        or (status == "unknown" and not isinstance(result.get("reason"), str))
    ):
        return dict(unknown, reason="invalid_response")
    fields = (
        "attempt",
        "endpoint",
        "host",
        "status",
        "scope",
        "argv_sha256",
        "pid",
        "isolated_child_group",
        "exit_code",
        "reason",
        "stage",
        "mismatches",
    )
    return {k: result[k] for k in fields if k in result}


def receipt_digest(receipt):
    return hashlib.sha256(json.dumps(receipt, sort_keys=True).encode()).hexdigest()


def client_only(job):
    """Recognize direct clients of another process manager, not arbitrary launch scripts."""
    command, *args = job["argv"]
    client = Path(command).name
    return client == "ssh" or (
        client in {"docker", "podman", "kubectl", "nerdctl"} and "exec" in args
    )


def request_stop(root, name, node, job, env):
    """Ask the previously submitted writer to stop its own child. Never send a PID."""
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name):
        raise ValueError("invalid attempt ID")
    validate({node: job})
    if client_only(job):
        raise ValueError(
            "cannot stop an indirect job by terminating its client. Keep the lease, check the "
            "actual job, and wait for receipts. For future work run the writer inside the target "
            "environment via transport and put the foreground command in argv."
        )
    digest = hashlib.sha256(b"\0".join(map(os.fsencode, job["argv"]))).hexdigest()
    if "transport" not in job:
        path = Path(root) / "search" / "runs" / name / node / "local"
        return writer.request_stop(path, name, node, socket.gethostname(), digest)
    if not job.get("expected_host"):
        raise ValueError("stop requires a pinned remote endpoint")
    args = (job["directory"], name, node, job["expected_host"], digest)
    program = "\n".join(
        [
            "import os, socket, json, stat",
            "from pathlib import Path",
            inspect.getsource(writer.request_stop),
            f"print(request_stop(*{args!r}))",
        ]
    )
    response = subprocess.run(
        job["transport"], input=program, cwd=root, env=env, text=True, capture_output=True
    )
    status = response.stdout.strip()
    if response.returncode or status not in ("requested", "check_exit"):
        raise ValueError("stop request unconfirmed, verify the original endpoint before acting")
    return status


def receive(root, name, node, job, collect, env, confirmed=None):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name):
        raise ValueError("invalid attempt ID")
    target = root / "search" / "runs" / name / node
    if target.resolve() != target:
        raise ValueError("invalid run directory")
    target.mkdir(mode=0o700, parents=True, exist_ok=collect)
    receipt_path = target / "exit.json"
    if collect and confirmed and receipt_path.exists():
        cached = json.loads(workspace_file(root, receipt_path).read_text())
        if receipt_digest(cached) == confirmed and (
            fingerprint(workspace_file(root, target / "output.log")) == cached.get("output_sha256")
        ):
            return cached
    remote = job.get("directory", str(target / "local"))
    # Run exactly the same endpoint helper locally or through an explicit Python stdin transport.
    program = Path(writer.__file__).read_text() + "\n"
    expected = job.get("expected_host")
    program += (
        f"endpoint_request({remote!r},{name!r},{node!r},{job['argv']!r},{collect!r},{expected!r})\n"
    )
    digest = hashlib.sha256()
    receipt = None
    with tempfile.NamedTemporaryFile(
        prefix="partial-", suffix=".log", dir=target, delete=False
    ) as log:
        with subprocess.Popen(
            job.get("transport", [sys.executable, "-I", "-B", "-"]),
            cwd=root,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        ) as proc:
            with proc.stdin:
                proc.stdin.write(("__name__='endpoint'\n" + program).encode())
            for line in proc.stdout:
                key, _, payload = line.partition(b" ")
                if key == b"log" and receipt is None:
                    chunk = base64.b64decode(payload.strip(), validate=True)
                    digest.update(chunk)
                    log.write(chunk)
                    log.flush()
                elif key == b"exit" and receipt is None:
                    receipt = json.loads(payload)
                else:
                    raise ValueError(f"{node}: unexpected transport output")
    argv_sha = hashlib.sha256(b"\0".join(map(os.fsencode, job["argv"]))).hexdigest()
    if (
        not receipt
        or receipt.get("terminal") is not True
        or receipt.get("attempt") != name
        or receipt.get("endpoint") != node
        or (expected is not None and receipt.get("host") != expected)
        or receipt.get("argv_sha256") != argv_sha
        or receipt.get("output_sha256") != digest.hexdigest()
    ):
        raise ValueError(
            f"{node}: missing or inconsistent endpoint receipt, collect without relaunch"
        )
    Path(log.name).replace(target / "output.log")
    writer.publish(target, "exit.json", receipt)
    return receipt


def batch(
    root, name, jobs, env, collect=False, *, confirmed=None, received=None, on_partial_failure=None
):
    validate(jobs)
    results = {} if received is None else received
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = {
            n: pool.submit(receive, root, name, n, j, collect, env, (confirmed or {}).get(n))
            for n, j in jobs.items()
        }
        # A failed transport must not discard the other endpoints' provenance.
        failure = None
        nodes = {future: node for node, future in futures.items()}
        for future in as_completed(nodes):
            node = nodes[future]
            try:
                results[node] = future.result()
            except Exception as exc:
                failure = failure or exc
                continue
            if on_partial_failure and results[node]["exit_code"] != 0:
                pending = [n for n, f in futures.items() if not f.done()]
                if pending:
                    on_partial_failure(node, results[node], pending)
                    on_partial_failure = None
        if failure is not None:
            raise failure
    return results


def evidence(name, jobs):
    return {n: f"search/runs/{name}/{n}/exit.json" for n in jobs}
