"""Detached local process receipts. Never infer remote completion from SSH or rc."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from importlib import import_module

from . import endpoints as remote
from .metrics import forecast_notes
from .receipts import Stream, read_receipt
from .store import ATTEMPT_PURPOSES, SCRIPTS, Store, device_group, objects, refs

_leases = import_module(SCRIPTS + "resources.device_lease")
_arguments = import_module(SCRIPTS + "measurement.megatron_arguments")
lease = _leases.lease
held_by = _leases.held_by


def shell_environment(env):
    return {
        k: v
        for k, v in env.items()
        if not k.startswith(("ANTHROPIC_", "OPENAI_", "AZURE_OPENAI_", "FLAGSCALE_AGENT_CONFIG"))
        and not re.search("TOKEN|SECRET|API_KEY|PASSWORD", k, re.I)
    }


def verify(store, devices, owner):
    if not devices or not isinstance(devices, list):
        raise ValueError("provide exact device UUIDs for the lease")
    if set(lease(store.root, devices, owner, "show").values()) != {"owned"}:
        raise ValueError("devices not leased by this root and owner")


def note_observer_failure(store, name, reason):
    """An observer outage is not proof of job termination."""
    store.record(
        "observer",
        "observation_lost",
        name,
        {"status": "unknown", "reason": reason},
        sources=[f"attempt/{name}@1"],
        write_id="observer-lost:" + name,
    )


def reap(store, name, proc):
    code = proc.wait()
    if code:
        note_observer_failure(store, name, f"observer exited with {code}")


def _trial(actor, attempt, sources):
    """Translate only explicit coordinator declarations. Never infer a proposal from argv."""
    trial = attempt.get("trial")
    if trial is None:
        return attempt, ()
    if actor != "main" or attempt.get("purpose", "training") != "training":
        raise ValueError("trial is for coordinator training submissions only")
    if attempt.get("prediction") or any(r.startswith("prediction/") for r in sources):
        raise ValueError(
            "use an existing prediction or inline trial, not both. "
            "sources 中的 prediction/ 也会绑定预测。复用时传顶层 candidate 和 prediction，省略 trial。"
            "重新预测时从顶层和 sources 移除旧预测，保留顶层 candidate，传 trial={forecast:预测对象}。"
        )
    if trial == "explore":
        return attempt, ()
    if not isinstance(trial, dict) or set(trial) - {"changes", "title", "forecast"}:
        raise ValueError("trial expects changes, optional title and forecast, or 'explore'")
    key = "inline-" + attempt["id"]
    attempt = dict(attempt, trial="declared")
    records = []

    def declare(kind, data):
        inputs = refs([*sources, *objects.references(kind, data)])
        records.append(dict(kind=kind, id=key, expected=0, data=data, links={"input": inputs}))
        attempt[kind] = f"{kind}/{key}@1"

    if not attempt.get("candidate"):
        if any(r.startswith("candidate/") for r in sources):
            raise ValueError(
                "bind an existing candidate explicitly or provide a new one. "
                "sources 仅引用候选。复用时传顶层 candidate，另传顶层 prediction 或 trial={forecast:预测对象}。"
                "创建新候选时从 sources 移除 candidate/，使用 trial.changes 和 trial.forecast。"
            )
        candidate = dict(
            title=trial.get("title") or attempt.get("question") or attempt["id"],
            changes=trial.get("changes"),
            points=[r for r in sources if r.startswith("point/")],
        )
        if attempt.get("baseline"):
            candidate["baseline"] = attempt["baseline"]
        declare("candidate", candidate)
    elif "changes" in trial or "title" in trial:
        raise ValueError("use either an existing candidate or inline changes")
    forecast = trial.get("forecast")
    if not isinstance(forecast, dict) or not forecast or "candidate" in forecast:
        raise ValueError(
            "trial needs a forecast object without candidate. For unforecasted exploration use trial='explore'"
        )
    declare("prediction", dict(forecast, candidate=attempt["candidate"]))
    return attempt, records


def prediction_binding_notes(store, predictions, selected):
    """Compare the submitted fields with existing forecast versions, never infer a selection."""
    for ref in predictions:
        expected = store.lookup(ref)["data"].get("candidate")
        if expected and expected != selected:
            yield (
                f"{ref} 对应 {expected}，提交时的 candidate 为 {selected or '未指定'}。"
                "sources 引用候选不等于选定该版本。作业意图已登记，勿重复提交。"
                "解释预测残差时单独核实运行版本。"
            )


def submit(store, actor, issue, command, attempt, env, *, grant=None):
    name = attempt["id"]
    if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name):
        raise ValueError("use a path-free unique attempt ID")
    devices, owner = attempt["devices"], attempt["owner"]
    endpoints = attempt["endpoints"]
    if (
        not isinstance(endpoints, list)
        or not endpoints
        or not all(isinstance(node, str) and node.strip() for node in endpoints)
        or len(set(endpoints)) != len(endpoints)
    ):
        raise ValueError("expected distinct nonempty endpoints")
    if attempt.get("purpose", "training") not in ATTEMPT_PURPOSES:
        raise ValueError(
            "use training for scored runs, profile, probe, microbenchmark or diagnostic otherwise"
        )
    sources = refs(attempt.get("sources", []))
    attempt, declarations = _trial(actor, attempt, sources)
    # Standalone predictions already get these notes at declaration. Inline
    # forecasts are declared atomically with the attempt, before any observation.
    forecast_warnings = [
        note
        for item in declarations
        if item["kind"] == "prediction"
        for note in forecast_notes(item["data"], devices)
    ]
    sources.extend(objects.references("attempt", attempt))
    predictions = list(dict.fromkeys(s for s in sources if s.startswith("prediction/")))
    if actor == "main" and not declarations:
        forecast_warnings.extend(
            prediction_binding_notes(store, predictions, attempt.get("candidate"))
        )
    metadata = {
        k: attempt[k]
        for k in (
            "candidate",
            "baseline",
            "prediction",
            "purpose",
            "artifacts",
            "job_file",
            "job_sha256",
            "question",
            "gaps",
            "trial",
        )
        if k in attempt
    }
    if "jobs" in attempt:
        remote.validate(attempt["jobs"])
        if set(endpoints) != set(attempt["jobs"]) or command != remote.commands(attempt["jobs"]):
            raise ValueError("job endpoint or command mismatch")
        if attempt.get("purpose", "training") == "training" and (
            rule := store.required_arguments()
        ):
            _arguments.check_launch(attempt["jobs"], rule)
            metadata["required_arguments"] = rule
        metadata.update(jobs=attempt["jobs"], purpose=attempt.get("purpose", "training"))
    if actor != "main":
        if (
            not isinstance(grant, dict)
            or grant.get("owner") != owner
            or set(devices) != set(grant.get("devices", []))
            or ("endpoints" in grant and set(endpoints) != set(grant["endpoints"]))
            or ("attempts" in grant and name not in grant["attempts"])
        ):
            raise ValueError("no matching device grant on this delegation")
        contract = f"delegation/{actor}@1"
        if store.lookup(contract)["data"]["role"] == "researcher" and (
            attempt.get("purpose") != "microbenchmark"
            or not grant.get("attempts")
            or not grant.get("endpoints")
        ):
            raise ValueError("researcher grant requires named microbenchmark attempts and endpoints")
        sources.append(contract)
    verify(store, devices, owner)
    if "jobs" in attempt:
        remote.verify_hosts(attempt["jobs"], env)

    # Concurrent submissions must contend inside the ledger transaction as well
    # as checking ownership across experiments. Local exit does not release GPUs.
    def reserve(db):
        for ref, payload in db.execute("""SELECT ref,data FROM records a WHERE kind='attempt'
            AND NOT EXISTS(SELECT 1 FROM records b WHERE b.kind='settled' AND b.id=a.id)"""):
            if set(devices).intersection(json.loads(payload)["devices"]):
                raise ValueError(f"verify endpoints and settle {ref} first; never retry blindly")

    directory = store.path.parent / "observers"
    if directory.is_symlink():
        raise ValueError("unexpected observer symlink")
    directory.mkdir(mode=0o700, exist_ok=True)
    log = directory / (name + ".log")
    progress = directory / (name + ".jsonl")
    if any(file.exists() or file.is_symlink() for file in (log, progress)):
        raise ValueError("attempt paths already exist")
    intent = dict(
        **metadata,
        progress=str(progress),
        devices=devices,
        owner=owner,
        issue=issue,
        endpoints=endpoints,
        stdout=str(log),
        command_sha256=hashlib.sha256(command.encode()).hexdigest(),
        status="intent",
    )
    ref = store.record(
        actor,
        "attempt",
        name,
        intent,
        sources=sources,
        issue=issue,
        before=reserve,
        declarations=declarations,
    )
    # The observer's stdin is a private one-shot pipe, not the user's tty.
    proc = None
    try:
        with log.open("xb") as out:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    __name__,
                    str(store.root),
                    store.task,
                    store.session,
                    name,
                ],
                env=shell_environment(env),
                stdin=subprocess.PIPE,
                stdout=out,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                cwd=store.root,
            )
        threading.Thread(target=reap, args=(store, name, proc), daemon=True).start()
        with proc.stdin:
            proc.stdin.write(command.encode())
    except Exception as exc:
        if proc is None:
            note_observer_failure(store, name, "observer failed to launch")
        raise RuntimeError(
            f"{ref} committed, observation uncertain; reconcile before retry"
        ) from exc
    return json.dumps(
        dict(
            attempt=ref,
            device_group=device_group(devices),
            observer_pid=proc.pid,
            log=str(log),
            progress=str(progress),
            status="intent",
            remote_status="unknown",
            candidate=attempt.get("candidate"),
            bound_predictions=predictions,
            **(
                dict(
                    submit_fields=dict(
                        candidate=attempt["candidate"], prediction=attempt["prediction"]
                    )
                )
                if declarations
                else {}
            ),
            **({"forecast_warnings": forecast_warnings} if forecast_warnings else {}),
        )
    )


def observe(store, name, command):
    source = f"attempt/{name}@1"
    data = store.lookup(source)["data"]
    try:
        if not command or hashlib.sha256(command.encode()).hexdigest() != data["command_sha256"]:
            raise ValueError("command digest mismatch")
        verify(store, data["devices"], data["owner"])
        env = dict(os.environ, FLAGSCALE_ATTEMPT=name, FLAGSCALE_PROGRESS=data["progress"])
        if "jobs" not in data:
            proc = subprocess.Popen(["/bin/sh", "-c", command], stdin=subprocess.DEVNULL, env=env)
    except Exception as exc:
        store.record(
            "observer",
            "process",
            name,
            {"status": "local_start_failed", "error": type(exc).__name__},
            sources=[source],
        )
        raise
    first = store.record(
        "observer",
        "process",
        name,
        {
            "status": "local_started",
            "pid": os.getpid() if "jobs" in data else proc.pid,
            "observer": os.getpid(),
            "remote_status": "unknown",
            "stdout": data["stdout"],
        },
        sources=[source],
    )
    stream = Stream(store, name, data)
    received = {}
    incomplete = None
    if "jobs" in data:
        try:

            def report_partial(node, receipt, pending):
                # A progress notice is not a group receipt. A notification error
                # cannot discard other endpoint results or prevent settlement.
                try:
                    store.record(
                        "observer",
                        "notice",
                        name,
                        dict(
                            status="partial_failure",
                            attempt=name,
                            endpoint=node,
                            exit_code=receipt["exit_code"],
                            pending_at_notice=pending,
                            summary=f"执行端 {node} 非零退出，其他端当时尚无完整回执。用 experiment(status) 查当前状态，不能据此释放设备。",
                        ),
                        sources=[source],
                        write_id="partial-failure:" + name,
                    )
                except Exception as error:
                    print(f"Partial notice unavailable: {type(error).__name__}", flush=True)

            remote.batch(
                store.root,
                name,
                data["jobs"],
                env,
                received=received,
                on_partial_failure=report_partial,
            )
            code = int(any(row["exit_code"] for row in received.values()))
        except Exception as exc:
            print(f"Endpoint observation incomplete: {exc}", flush=True)
            incomplete = str(exc) or type(exc).__name__
            code = 1
    else:
        while True:
            try:
                code = proc.wait(timeout=1)
                break
            except subprocess.TimeoutExpired:
                stream.poll()
    stream.poll(final=True)
    confirmed = (
        {node: remote.receipt_digest(row) for node, row in received.items()} if incomplete else {}
    )
    store.record(
        "observer",
        "process",
        name,
        {
            "status": "local_exited",
            "exit_code": code,
            "remote_status": "unknown",
            "ended_ns": time.time_ns(),
            "stdout": data["stdout"],
            **({"confirmed_receipts": confirmed} if confirmed else {}),
        },
        expected=1,
        sources=[first, source],
    )

    if "jobs" in data:
        if incomplete:
            note_observer_failure(store, name, incomplete)
            return
        try:
            settle(store, name, data, received)
        except (ValueError, OSError) as exc:
            note_observer_failure(store, name, str(exc))


def settle(store, name, data, received):
    paths = remote.evidence(name, data["jobs"])
    if set(received) != set(paths):
        raise ValueError("missing verified endpoint responses")
    receipts = {
        node: read_receipt(store.root, path, name, node, received=received[node])
        for node, path in paths.items()
    }
    for node, job in data["jobs"].items():
        if "expected_host" in job and receipts[node].get("host") != job["expected_host"]:
            raise ValueError(f"{node}: receipt host differs from expected_host")
    return store.record(
        "observer",
        "settled",
        name,
        dict(endpoints=paths, receipts=receipts),
        sources=[f"attempt/{name}@1", f"process/{name}@2"],
        write_id="endpoint-settle:" + name,
    )


if __name__ == "__main__":
    observe(Store(*sys.argv[1:4]), sys.argv[4], sys.stdin.buffer.read().decode())
