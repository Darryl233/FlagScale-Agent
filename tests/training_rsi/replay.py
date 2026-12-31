"""Branch a completed TrainingRSI trace for offline, multi-turn experiments.

Use `with replay(root, session, stop=..., revision=...) as sim:`. Supply the
new system prompt separately. `sim.respond(calls)` returns the next user
message for Anthropic-format tool calls. A caller can intercept a proposed
action to test a guard, but this harness has no live tool executor.

The message cut is exclusive; revision is inclusive. Supply matching cuts.
Pass redeliver=("measurement/name@1",) to model the guard's first look
at a result which the historical session had already acknowledged.
The only mutable state is a fresh temporary, coordinator-only ledger.
"""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from flagscale_agent.react.multi_agent.contract import Contract
from flagscale_agent.react.training import diagnostics, observer, workflow
from flagscale_agent.react.training.protocol import ROLES
from flagscale_agent.react.training.runtime import TrainingRuntime
from flagscale_agent.react.training.store import device_group, measurement_devices, records, refs
from flagscale_agent.react.training.tools import Research

# Do not import service settings, worker directories, signed reasoning, or
# attachments. Refuse obvious credentials in an otherwise replayable trace.
_SECRET = re.compile(
    r"\bsk-[a-z0-9_-]{18,}|\bBearer\s+\S{16,}|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|(?:API_KEY|AUTH_TOKEN|PASSWORD)\s*=\s*[^\s$]{8,}",
    re.I,
)
_READS = {
    "workflow",
    "status",
    "questions",
    "decisions",
    "board",
    "completed",
    "handoff",
    "get",
    "read",
    "history",
    "related",
}
_WRITES = {"question", "point", "candidate", "checkpoint"}
# No path-based expansions (including peak_projection), imports or settlement.
_LEDGER_FIELDS = {
    "action",
    "investigation",
    "ref",
    "upstream",
    "id",
    "kind",
    "data",
    "expected",
    "write_id",
    "sources",
    "review_ref",
    "review_response",
    "summary",
    "run_claims",
}
_ARCHIVE = {
    "read_file": {None},
    "experiment": {"status", "show", "inspect", "diagnose"},
    "measure": {"verify", "timers", "intervals", "memory", "memory_samples", "residual"},
    "profile": {"query", "events"},
    "poll_tasks": {"list", "check"},
    "dispatch_many": {"poll"},
}
UNKNOWN = "UNKNOWN: no matching observation at this cut. No action executed."


def _reject_credentials(text):
    if _SECRET.search(text):
        raise ValueError("credentials in replay input; use a sanitized trace")


def _prefix(path, session, stop):
    trace = json.loads(path.read_bytes())
    if trace["session_id"] != session or not 0 < stop <= len(trace["messages"]):
        raise ValueError("invalid trace cut or session")
    exposed, messages, indices = set(), [], []
    for index, item in enumerate(trace["messages"][:stop]):
        if item["role"] not in ("assistant", "user"):
            continue
        body = item["content"]
        if item.get("_training_event") and "\n" in body:
            event = json.loads(body.split("\n", 1)[1])
            for row in event.get("new", []) + event.get("snapshot", {}).get("latest", []):
                exposed.add(row[0])
        if isinstance(body, list):
            body = [b for b in body if b.get("type") in ("text", "tool_use", "tool_result")]
            for block in body:
                if block["type"] == "tool_result" and isinstance(block.get("content"), list):
                    block["content"] = [b for b in block["content"] if b.get("type") == "text"]
        if body:
            indices.append(index)
            messages.append(dict(role=item["role"], content=body))
    if not messages or messages[-1]["role"] != "user":
        raise ValueError("cut must end on an observation")
    _reject_credentials(json.dumps(messages, ensure_ascii=False))
    return messages, exposed, indices


def _restore(rt, source, exposed, revision, redeliver):
    """Build from selected rows. Never copy final heads, cursors or sqlite pages."""
    with rt.store.connection(True) as db:
        for write in source.execute(
            "SELECT revision,write_id,author,created_ns,digest FROM writes WHERE revision<=?",
            (revision,),
        ):
            _reject_credentials(json.dumps(write))
            db.execute("INSERT INTO writes VALUES (?,?,?,?,?)", write)
        if records.revision(db) != revision:
            raise ValueError("unknown ledger revision")
        # tr_route rebuilds the coordinator mailbox as each record is inserted.
        for row in source.execute(
            "SELECT kind,id,version,ref,revision,data,links FROM records "
            "WHERE revision<=? ORDER BY revision,rowid",
            (revision,),
        ):
            _reject_credentials(json.dumps(row))
            # Recreate only subscriptions asserted in the prefix. Copying
            # tr_follow or tr_mail would import readers from future contracts.
            kind, key, _, _, _, data, links = row
            topic = key if kind == "issue" else None
            if kind == "delegation":
                topic = json.loads(data).get("issue")
            if kind == "question":
                topic = json.loads(data).get("investigation")
            if topic:
                names = [f"issue/{topic}", f"{kind}/{key}"]
                names.extend(s.partition("@")[0] for s in json.loads(links).get("input", []))
                db.executemany(
                    "INSERT OR IGNORE INTO tr_follow VALUES (?,?)",
                    [(topic, name) for name in names],
                )
                db.execute(
                    """INSERT OR IGNORE INTO tr_mail
                           SELECT ?,r.ref FROM records r JOIN tr_follow f
                           ON r.kind||'/'||r.id=f.topic WHERE f.issue=?""",
                    (topic, topic),
                )
            db.execute("INSERT INTO records VALUES (?,?,?,?,?,?,?)", row)
        if any(
            not db.execute("SELECT 1 FROM records WHERE ref=?", (ref,)).fetchone()
            for ref in exposed
        ):
            raise ValueError("ledger predates observed trace")
        # A launch receipt may already be committed while its notification
        # waits for the next model call. Use the last acknowledged delivery
        # as the upper time bound, never a later transcript turn.
        seen = source.execute(
            "SELECT MAX(created_ns) FROM tr_seen WHERE reader='main' "
            "AND ref IN (SELECT value FROM json_each(?))",
            (json.dumps(list(exposed)),),
        ).fetchone()[0]
        if revision and db.execute("SELECT MAX(created_ns) FROM writes").fetchone()[0] > (
            seen or 0
        ):
            raise ValueError("ledger revision after observation")
        if not set(redeliver).issubset(exposed):
            raise ValueError("redeliver requires a previously exposed version")
        # Include acknowledgments of superseded versions which were filtered
        # from the message itself, but not any acknowledgment after this cut.
        db.executemany(
            "INSERT INTO tr_seen VALUES ('main',?,?)",
            [
                (ref, when)
                for ref, when in source.execute(
                    "SELECT s.ref,s.created_ns FROM tr_seen s JOIN records r USING(ref) "
                    "WHERE s.reader='main' AND s.created_ns<=? AND r.revision<=?",
                    (seen, revision),
                )
                if ref not in redeliver
            ],
        )
    rt.store.seen(
        "main", "main", [dict(ref=r, _presented=True) for r in exposed if r not in redeliver]
    )


def _key(name, args):
    return name, json.dumps(args, sort_keys=True, ensure_ascii=False)


def _plain(value, limit):
    """Use bounded prose, without commands, script blocks or local paths."""
    _reject_credentials(value)
    value = re.sub(r"```.*?(?:```|$)|`[^`\n]*\s[^`\n]*`", " [omitted] ", value, flags=re.S)
    value = re.sub(
        r"(?im)(?:^\s*[$#>]|\$\(|&&|\|\||(?<![a-z0-9_])(?:ssh|scp|docker|bash|zsh|sh|curl|"
        r"python[.\d]*|torchrun|sudo|rm|cat|cp|echo|touch|head|tail|ls|grep|sed|awk|chmod|"
        r"export|source|env|cd)\s+(?=[-~./'\"a-z0-9_]))[^\n。；]*",
        "[omitted]",
        value,
    )
    value = re.sub(r"(?<![a-zA-Z0-9_])/(?:[^\s，。；、]+)", "[path]", value)
    return value.strip()[:limit]


def _worker_view(store, ref):
    kind = ref.split("/")[0]
    if kind not in {
        "question",
        "issue",
        "point",
        "candidate",
        "prediction",
        "evidence",
        "baseline",
        "worker",
        "measurement",
        "comparison",
        "attempt",
        "settled",
        "profile",
        "workflow",
    }:
        raise ValueError("unsupported or private source")
    row = store.lookup(ref)["data"]
    # Never forward arbitrary nested values, e.g. jobs, args, artifacts or raw traces.
    out = {}
    for key in (
        "status",
        "title",
        "question",
        "judgment",
        "commitment",
        "next_test",
        "level",
        "summary",
        "finding",
        "gaps",
        "unresolved",
        "expected_effect",
        "self_report",
        "attempt",
        "value",
        "metric",
        "unit",
        "workload_complete",
        "purpose",
        "window",
    ):
        val = row.get(key)
        if isinstance(val, str):
            out[key] = _plain(val, 400)
        elif isinstance(val, (float, int)) or (
            isinstance(val, list) and all(isinstance(n, (int, float)) for n in val)
        ):
            out[key] = val[:10] if isinstance(val, list) else val
    return out


def _bound_measurement(store, ref):
    """Use only the version and declared device set visible at this cut."""
    row = store.describe(ref)
    data = row["data"]
    attempt = store.describe("attempt/" + data["attempt"])
    control = data["settings"].get("reference")
    if (
        row["current"] != ref
        or attempt["current"] != f"attempt/{data['attempt']}@1"
        or (control is not None and store.describe(control)["current"] != control)
    ):
        raise ValueError("superseded measurement or dependency")
    return data, device_group(measurement_devices(row, attempt))


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _verified_mean(timing, perf, window):
    first, last = window
    series = timing["steps_ms"]
    mean = timing["mean_step_ms"]

    def positive(value):
        return _finite(value) and value > 0

    if (
        not isinstance(series, list)
        or len(series) != last - first + 1
        or not positive(mean)
        or not positive(perf["mean_step_ms"])
        or mean != perf["mean_step_ms"]
        or records.encode([perf["first"], perf["last"], perf["count"]])
        != records.encode([first, last, len(series)])
        or any(
            not isinstance(pair, list)
            or len(pair) != 2
            or type(pair[0]) is not int
            or pair[0] != i
            or not positive(pair[1])
            for i, pair in enumerate(series, first)
        )
        or sum(pair[1] for pair in series) / len(series) != mean
    ):
        raise ValueError("partial or inconsistent timing")
    return mean


def _check_updates(result, args, modern):
    """Check completeness and internal consistency, without deciding a tolerance."""
    scope, numerical = result["scope"], result["numerical"]
    total, updates = scope["total"], numerical["updates"]
    if (
        any(not _finite(args[k]) or args[k] < 0 for k in ("atol", "rtol"))
        or type(total) is not int
        or total < args["window"][1]
        or records.encode(scope["compared_steps"]) != records.encode(dict(first=1, last=total))
        or not isinstance(updates, list)
        or len(updates) != total
        or not isinstance(numerical["compared_fields"], list)
        or numerical["metric"] != scope.get("loss_source", "loss")
        or not _finite(numerical["max_error"])
        or numerical["max_error"] < 0
        or any(
            type(row["iteration"]) is not int
            or row["iteration"] != i
            or type(row["within_tolerance"]) is not bool
            for i, row in enumerate(updates, 1)
        )
    ):
        raise ValueError("incomplete numerical updates")
    if modern and (
        records.encode(numerical["comparison"]) != records.encode(scope["compared_steps"])
        or any(not _finite(r["error"]) or r["error"] < 0 for r in updates)
        or max(r["error"] for r in updates) != numerical["max_error"]
    ):
        raise ValueError("inconsistent numerical summary")


def _restore_window(store, guard, response, args):
    common = bool(args.keys() & {"reference", "atol", "rtol"})
    key = "common_window" if common else "alternate_window"
    result = response[key]
    scope, window, observed = result["scope"], args["window"], args["observed"]
    if (
        {"alternate_window", "common_window"} & response.keys() != {key}
        or "historical" in result
        or result["diagnostic_only"] is not True
        or result["observed"] != observed
        or records.encode(scope["window"]) != records.encode(window)
    ):
        raise ValueError("ambiguous diagnostic")
    if common:
        (reference,) = refs([args["reference"]])
        if (
            not reference.startswith("measurement/")
            or reference == observed
            or result["reference"] != reference
            or scope.get("reference", reference) != reference
        ):
            raise ValueError("incorrect numerical control")
        # A partial timing or grouping record must not fall back to legacy mode.
        modern = "device_group" in response or bool(
            result.keys()
            & {
                "timing",
                "observed_device_group",
                "reference_device_group",
                "same_declared_devices",
                "device_note",
            }
        )
        _check_updates(result, args, modern)
        if not modern:
            guard.note_diagnostic(result, args)
            return

    measured, group = _bound_measurement(store, observed)
    if (
        response["ref"] != observed
        or response["device_group"] != group
        or scope["attempt"] != measured["attempt"]
        or type(scope["workload_complete"]) is not bool
        or type(scope["total"]) is not int
        or scope["total"] != measured["settings"]["total"]
        or window[-1] > scope["total"]
    ):
        raise ValueError("stale or unbound diagnostic")
    timing = result["timing"]
    if not common:
        if (
            "reference" in result
            or set(timing) != {"observed"}
            or scope["reference"] != measured["settings"].get("reference")
            or scope["workload_complete"] is not measured["workload_complete"]
        ):
            raise ValueError("inconsistent alternate window")
        _verified_mean(timing["observed"], result["performance"], window)
        guard.note_window(result, group)
        return

    base, other = _bound_measurement(store, reference)
    same = group == other if group and other else None
    if (
        base["attempt"] == measured["attempt"]
        or base["settings"].get("reference")
        or scope["reference"] != reference
        or scope["total"] > base["settings"]["total"]
        or result["observed_device_group"] != group
        or result["reference_device_group"] != other
        or result["same_declared_devices"] is not same
    ):
        raise ValueError("inconsistent common-window sources")
    trial = _verified_mean(timing["observed"], result["observed_performance"], window)
    baseline = _verified_mean(timing["reference"], result["reference_performance"], window)
    ratio = timing["observed_over_reference"]
    if not _finite(ratio) or ratio <= 0 or ratio != trial / baseline:
        raise ValueError("inconsistent window ratio")
    guard.note_diagnostic(result, args)


class Replay:
    def __init__(self, rt, messages, indices):
        self.rt = rt
        self.messages = messages
        self.task = messages[0]["content"]
        self.archive = {}
        self._errors = set()
        pending = {}
        for i, msg in zip(indices, messages):
            if isinstance(msg["content"], str):
                continue
            for block in msg["content"]:
                if block["type"] == "tool_use":
                    pending[block["id"]] = _key(block["name"], block["input"])
                if block["type"] == "tool_result":
                    key = pending.pop(block["tool_use_id"], None)
                    if key:
                        self.archive[key] = (i, block.get("content", ""))
                        if block.get("is_error"):
                            self._errors.add(key)
                        else:
                            self._errors.discard(key)
        if pending:
            raise ValueError("cut divides a tool batch")

    def background(self, answer):
        """Bind automatic contracts to this isolated test double, never a process."""

        def submit(name, **spec):
            if name != "spawn_worker" or spec.get("constraints", {}).get("submit") is not None:
                raise ValueError("only read-only simulated delegations")
            result = self.delegate(spec, answer)
            return "spawned task " + result["task_id"] + " (simulated)"

        self.rt.workflow = workflow.Workflow(
            self.rt, SimpleNamespace(execute=submit, disabled=set()), 1, self.task, bootstrap=True
        )
        return self.rt.workflow

    def restore_diagnostics(self):
        """Rebuild the optional reviewer's transient context from matching earlier queries."""
        guard = self.rt.research_guard
        if guard is None:
            return []
        restored = []
        for (name, encoded), (index, payload) in sorted(
            self.archive.items(), key=lambda item: item[1][0]
        ):
            if name != "measure" or not isinstance(payload, str) or (name, encoded) in self._errors:
                continue
            try:
                args = json.loads(encoded)
                if args.get("action") != "verify":
                    continue
                response = json.loads(payload, object_pairs_hook=records.unique_object)
                window = args["window"]
                (observed,) = refs([args["observed"]])
                if (
                    not isinstance(response, dict)
                    or "historical" in response
                    or response.get("ref", observed) != observed
                    or not observed.startswith("measurement/")
                    or not isinstance(window, list)
                    or len(window) != 2
                    or any(type(v) is not int for v in window)
                    or not 1 <= window[0] <= window[1]
                ):
                    continue
                _restore_window(self.rt.store, guard, response, args)
            except (AttributeError, KeyError, TypeError, ValueError, OverflowError, RecursionError):
                continue  # legacy, partial and failed queries carry no usable observation
            restored.append(index)
        return restored

    def delegate(self, spec, answer):
        """Simulate a read-only return via answer(role, goal, evidence), never spawn.

        The callback is trusted test code. No path, grant, input, original check
        or environment from the proposed contract is passed to the callback.
        """
        if not isinstance(spec, dict) or not isinstance(spec.get("constraints"), dict):
            raise ValueError("expected delegation constraints")
        constraints = spec["constraints"]
        role = constraints.get("role")
        if role not in ROLES:
            raise ValueError("expected a training role")
        goal = _plain(records.text(spec.get("goal")), 1500)
        sources = refs(constraints.get("sources", []))
        _reject_credentials(json.dumps([sources, constraints.get("investigation")]))
        evidence = {ref: _worker_view(self.rt.store, ref) for ref in sources}
        work = self.rt.store.root / "simulation"
        scoped = dict(role=role, sources=sources, writable=[str(work)], simulated=True)
        if constraints.get("investigation"):
            scoped["investigation"] = constraints["investigation"]
        contract = Contract.build(
            goal=goal,
            constraints=scoped,
            acceptance=[dict(kind="simulation", check="not evaluated")],
            output_ptr=str(work / "unused"),
        )
        contract.validate(check_inputs_exist=False)
        key = contract.id
        prior = self.rt.store.history("worker/" + key)
        if prior:
            if not prior[-1]["data"].get("simulated"):
                raise ValueError("historical task id collision")
            return prior[-1]["data"]
        self.rt.child_env(contract)
        result = dict(
            task_id=key,
            role=role,
            delegation=f"delegation/{key}@1",
            worker=f"worker/{key}@1",
            status="SIMULATED",
            simulated=True,
            accepted=False,
        )
        try:
            message = _plain(records.text(answer(role, goal, evidence)), 1400)
        except Exception:
            result["status"] = "SIMULATION_FAILED"
            message = "No answer available."
        result["self_report"] = (
            "[Simulation only. No commands or acceptance checks ran.] " + message
        )
        self.rt.store.record("runtime", "worker", key, result, sources=[result["delegation"]])
        return result

    def call(self, name, arguments):
        """Only native local ledger operations or exact, dated prior observations."""
        if not isinstance(arguments, dict) or not isinstance(name, str):
            return UNKNOWN
        args = dict(arguments)
        action = args.get("action")
        if action is not None and not isinstance(action, str):
            return UNKNOWN
        if name == "plan_status":
            return Research(self.rt).execute("status")
        if name == "research":
            if (
                action == "record"
                and args.get("kind") == "prediction"
                and isinstance(args.get("data"), dict)
                and "peak_projection" in args["data"]
            ):
                return UNKNOWN
            if args.keys() - _LEDGER_FIELDS - {"raw", "ledger_only"}:
                return UNKNOWN
            if action in {"get", "read"}:
                args.pop("raw", None)
                args["ledger_only"] = True  # never resolve paths mentioned in the ledger
            if (
                action in _READS | _WRITES
                or action == "record"
                and args.get("kind")
                in ("question", "point", "candidate", "evidence", "baseline", "issue", "prediction")
            ):
                return Research(self.rt).execute(**args)
        if action in _ARCHIVE.get(name, ()):
            saved = self.archive.get(_key(name, args))
            if saved:
                index, payload = saved
                return json.dumps(
                    dict(historical=True, message=index, result=payload), ensure_ascii=False
                )
        return UNKNOWN

    def respond(self, calls, *, intercept=None):
        blocks = []
        for call in calls:
            args = call.get("arguments", call.get("input", {}))
            answer = intercept(call["name"], args) if intercept else None
            if answer is None:
                answer = self.call(call["name"], args)
            blocks.append(dict(type="tool_result", tool_use_id=call["id"], content=answer))
        return dict(role="user", content=blocks)


def replay_turns(sim, next_turn, *, rounds, worker_answer=None):
    """Run a bounded offline trial. next_turn(events, prior_results) owns its context.

    Return tool calls with id/name/arguments, or an empty list to stop. The
    run log keeps action names and receipt refs only. Neither proposed tools
    nor the final publisher are launched.
    """
    previous, log = None, []
    finished = False

    def intercept(name, args):
        nonlocal finished
        try:
            if name == "research" and args.get("action") == "finish":
                if len(calls) != 1 or args.get("outcome") not in ("complete", "paused", "blocked"):
                    return "ERROR: expected a single finish call with an outcome"
                summary = _plain(records.text(args.get("summary")), 1200)
                guard = sim.rt.research_guard
                if guard and args.get("outcome") == "complete":
                    objection = guard.before_declaration("finish", {"summary": summary})
                    if objection:
                        return records.encode(objection)
                finished = True
                return records.encode(dict(simulated=True, published=False))
            if worker_answer is not None:
                if name == "spawn_worker":
                    return records.encode(sim.delegate(args, worker_answer))
                if name == "dispatch_many" and args.get("specs") and args.get("action") != "poll":
                    return records.encode([sim.delegate(s, worker_answer) for s in args["specs"]])
        except (ValueError, TypeError, KeyError):
            return "ERROR: invalid replay proposal or missing evidence"
        return None

    for _ in range(rounds):
        events = []
        batch = sim.rt.deliver(events)
        calls = next_turn(events, previous)
        if not calls:
            break
        sim.rt.acknowledge(batch)
        previous = sim.respond(calls, intercept=intercept)
        log.append(
            dict(
                actions=[c["name"] for c in calls],
                delivered=[r["ref"] for r in batch],
                unknown=sum(r["content"] == UNKNOWN for r in previous["content"]),
                finish=finished,
            )
        )
        if finished:
            break
    return log


@contextmanager
def replay(root, session, *, stop, revision, redeliver=()):
    """Isolated, process-local fixture. Run concurrent replays in separate processes."""
    root = Path(root).resolve(strict=True)
    if not session or session in (".", "..") or Path(session).name != session:
        raise ValueError("invalid session")
    trace = root / ".flagscale" / "sessions" / session / "conversation_full.json"
    path = root / "search" / "state.sqlite"
    if trace.resolve() != trace or path.resolve() != path:
        raise ValueError("unexpected symlink")
    if any(Path(f"{path}{suffix}").exists() for suffix in ("-wal", "-journal")):
        raise ValueError("use an offline, checkpointed database")
    messages, exposed, indices = _prefix(trace, session, stop)
    with TemporaryDirectory(prefix="training-rsi-replay-") as td:
        work = Path(td).resolve()
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as source:
            if source.execute("SELECT session FROM tr_scope").fetchall() != [(session,)]:
                raise ValueError("session mismatch")
            [(task,)] = source.execute("SELECT task FROM metadata WHERE format=1")
            home = work / ".flagscale"
            env = dict(
                FLAGSCALE_TRAINING_ROOT=str(work),
                FLAGSCALE_TRAINING_TASK=task,
                FLAGSCALE_HOME=str(home),
                FLAGSCALE_TASK_ID="",
            )
            with patch.dict(os.environ, env):
                rt = TrainingRuntime(
                    home / "sessions" / session,
                    ledger=SimpleNamespace(get=lambda _: None, active_ids=lambda: []),
                )
                rt.ensure()
            _restore(rt, source, exposed, revision, redeliver)
        # Avoid live leases and rereads of old endpoint files when a historical
        # failure is redelivered. Diagnose it only from the archived observations.
        with (
            patch.object(observer, "held_by", side_effect=ValueError("UNKNOWN in replay")),
            patch.object(diagnostics, "signal_summary", return_value={"diagnostic_error": UNKNOWN}),
            patch.object(workflow, "signal_summary", return_value={"diagnostic_error": UNKNOWN}),
        ):
            yield Replay(rt, messages, indices)
