"""Address durable researchers by their exact assignment or authored evidence.

The registry is a projection of the local ledger. No extra state file can go
stale across coordinator restarts. A ticket is one message, a contract one turn.
"""

from __future__ import annotations

from . import focus
from .store import objects, records, refs, short_key


def task_id(ref):
    return ref.partition("/")[2].partition("@")[0]


def registry(rows):
    """Return one current address per investigation, independent of task status."""
    workers = {
        task_id(r["ref"]): r
        for r in rows
        if r["ref"].startswith("worker/") and r["author"] == "runtime"
    }
    contracts = sorted(
        (
            r
            for r in rows
            if r["ref"].startswith("delegation/")
            and r["author"] == "main"
            and r["data"]["role"] == "researcher"
        ),
        key=lambda r: r["revision"],
    )
    team = {}
    for contract in contracts:
        data = contract["data"]
        issue = data["issue"]
        actor = task_id(contract["ref"])
        address = data.get("session_id", actor)
        worker = workers.get(actor)
        status = worker["data"]["status"] if worker else "RUNNING"
        lane = data.get("lane") or {}
        earlier = team.get(issue, {})
        label = lane.get("target") or lane.get("axis") or earlier.get("target")
        team[issue] = dict(
            to=address,
            investigation=issue,
            turns=earlier.get("turns", 0) + 1,
            target=label or (data.get("goal") or issue).partition("\n")[0][:80],
            **({"axis": lane["axis"]} if lane.get("axis") else {}),
            status="waiting" if status == "DONE" else status.lower(),
            delegation=contract["ref"],
            **({"receipt": worker["ref"]} if worker else {}),
        )
    for row in rows:
        if row["author"] != "runtime" or not row["ref"].startswith("workflow/"):
            continue
        d = row["data"]
        issue = d.get("request", {}).get("investigation")
        if issue not in team or d.get("role") != "researcher":
            continue
        entry = team[issue]
        if d["status"] == "closed":
            entry["status"] = "closed"
        elif d["status"] in ("queued", "dispatching"):
            entry["pending"] = entry.get("pending", 0) + 1
    return team


def resolve(store, team, *, to=None, ref=None):
    """Match one owner. A shared profile, a title or a guessed name is not ownership."""
    if (to is None) == (ref is None):
        raise ValueError("use exactly one of to (team address or investigation) and ref")
    if to is not None:
        matches = [r for k, r in team.items() if to in (k, r["to"])]
    else:
        (ref,) = refs([ref])
        row = store.lookup(ref)
        if ref.startswith("worker/"):
            _, contract = focus.receipt(store, ref)
        elif ref.startswith(focus.PRODUCTS):
            actor = row["author"]
            owner = f"delegation/{actor}@1"
            if owner not in objects.inputs(row):
                raise ValueError("use a current researcher-authored version or address via team")
            contract = store.lookup(owner)
        else:
            raise ValueError(
                "route by worker receipt, question, evidence, point, candidate or prediction"
            )
        data = contract["data"]
        if contract["author"] != "main" or data["role"] != "researcher":
            raise ValueError("this record has no researcher owner")
        matches = [r for k, r in team.items() if k == data["issue"]]
    if len(matches) != 1:
        raise ValueError("unknown or ambiguous researcher, use research(action='team')")
    return matches[0]


def send(flow, *, message, to=None, ref=None, sources=None, write_id=None, close=False):
    """Queue a question even while the preceding turn is running."""
    rt = flow.rt
    store = rt.store
    rt.refresh_workers()
    rows = store.heads("main")
    owner = resolve(store, registry(rows), to=to, ref=ref)
    issue = owner["investigation"]
    text = records.text(message).strip()
    evidence = refs([] if sources is None else sources)
    if ref is not None:
        evidence = refs([ref, *evidence])
    request = dict(investigation=issue, role="researcher", goal=text, sources=evidence)
    # Default delivery is idempotent even after the owner has replied. To ask
    # the same question again the coordinator can supply a different write_id.
    token = records.text(write_id) if write_id is not None else request
    key = ("close-" if close else "message-") + short_key([owner["to"], token])
    history = store.history("workflow/" + key)
    if history:
        if history[0]["data"]["request"] != request:
            raise ValueError("write_id already used with a different message")
    else:
        if owner["status"] == "closed":
            raise ValueError("investigation closed, use a new investigation for independent work")
        if close and (
            owner.get("pending") or owner["status"] not in {"waiting", "failed", "rejected"}
        ):
            raise ValueError("wait for the current and queued turns before closing")
        if evidence:
            focus.request(store, **request)
        contract = store.lookup(owner["delegation"])
        data = dict(
            status="closed" if close else "queued",
            role="researcher",
            request=request,
            source=owner["delegation"],
            observation={},
            to=owner["to"],
        )
        if contract["data"].get("lane"):
            data["lane"] = contract["data"]["lane"]
        store.record("runtime", "workflow", key, data, sources=[owner["delegation"], *evidence])
    if not close:
        flow._schedule(store.heads("main"))
    row = store.history("workflow/" + key)[-1]
    return dict(
        ref=row["ref"],
        to=owner["to"],
        investigation=issue,
        **{k: row["data"][k] for k in ("status", "delegation", "error") if k in row["data"]},
    )
