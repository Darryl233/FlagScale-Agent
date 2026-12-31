"""A read-only projection of public worker findings and their exact subsequent uses."""

from __future__ import annotations

import hashlib
from collections import defaultdict

from .store import objects, records

# A downstream action is identifiable by its versioned inputs. No similarity
# matching of text, trial names, layout labels, investigation IDs, or timestamps.
_CITATIONS = {"question", "issue", "point", "candidate", "evidence", "prediction"}
_ACTIONS = {"attempt", "delegation", "profile", "measurement"}


def prepared_step(row):
    """A compact attachment index, never a filesystem check or proof of activation."""
    ref, data = row["ref"], row["data"]
    if not ref.startswith("evidence/prepare-") or data.get("status") != "prepared_only":
        return None
    identity = [row["author"], data, objects.inputs(row)]
    digest = hashlib.sha256(records.encode(identity).encode()).hexdigest()[:24]
    if ref != f"evidence/prepare-{digest}@1":
        return None
    binding = data.get("binding")
    if not isinstance(binding, dict) or not isinstance(binding.get("function"), str):
        return None
    return dict(
        ref=ref,
        function=binding["function"][:120],
        step_parameter=binding.get("step_parameter"),
        step_offset=binding.get("step_offset"),
        status="prepared_only",
        pending=data.get("unresolved"),
        read_only_query=dict(tool="research", action="get", ref=ref),
    )


def profile_attachments(rows):
    """Only project a reader's current mailbox and direct, versioned citations."""
    items = {row["ref"]: entry for row in rows if (entry := prepared_step(row))}
    if not items:
        return {}
    linked = {}
    for row in rows:
        if not row["ref"].startswith("attempt/") or row["data"].get("purpose") != "profile":
            continue
        for source in objects.inputs(row):
            if source in items:
                items[source].setdefault("profile_intents", []).append(row["ref"])
                linked.setdefault(row["ref"], []).append(source)
    for row in rows:
        if row["ref"].startswith("settled/") and row["author"] == "observer":
            linked[row["ref"]] = [
                base for attempt in objects.inputs(row) for base in linked.get(attempt, ())
            ]
    for row in rows:
        if not row["ref"].startswith("profile/") or row["data"].get("counterfactual"):
            continue
        sources = {base for s in objects.inputs(row) for base in linked.get(s, ())}
        for ref in sources.union(items.keys() & set(objects.inputs(row))):
            items[ref].setdefault("cited_in_analysis", []).append(row["ref"])
    return dict(
        prepared_steps=list(items.values()),
        scope="接入原件见 research(get)。使用时在独立采样作业 sources 引用附件，分析引用作业回执。"
        "这里只列引用关系，未核实实际调用、步号、覆盖或图。无需采集时说明已有依据或缺口。",
    )


def _target(ref):
    return ref.partition("@")[0]


def _kind(ref):
    return ref.partition("/")[0]


def _findings(rows, heads):
    contracts = {
        r["ref"] for r in rows if _kind(r["ref"]) == "delegation" and r["author"] == "main"
    }
    for row in rows:
        ref, author, data = row["ref"], row["author"], row["data"]
        if _kind(ref) == "worker" and author == "runtime":
            if heads[_target(ref)] != ref:
                continue
            if data.get("status") not in {"REPORTED", "DONE"} or not data.get("self_report"):
                continue
            task = _target(ref).split("/", 1)[1]
        elif _kind(ref) in {"point", "candidate", "prediction", "evidence"} or (
            _kind(ref) == "question" and data.get("next_test")
        ):
            task = author
        else:
            continue
        contract = f"delegation/{task}@1"
        if contract in contracts and contract in objects.inputs(row):
            yield row, contract


def project(rows):
    """Separate mention, concrete action and return. None of these is adoption."""
    rows = sorted(rows, key=lambda row: row["revision"])
    by_ref = {r["ref"]: r for r in rows}
    heads = {_target(ref): ref for ref in by_ref}
    uses = defaultdict(list)
    returns = defaultdict(list)
    for row in rows:
        ref, kind = row["ref"], _kind(row["ref"])
        if kind not in _CITATIONS | _ACTIONS | {"worker", "settled"}:
            continue
        data = row["data"]
        exclusions = set()
        if kind in {"point", "candidate"}:
            if isinstance(data.get("parent"), str):
                exclusions.add(data["parent"])
            if isinstance(data.get("conflicts"), list):
                exclusions.update(v for v in data["conflicts"] if isinstance(v, str))
        for src in objects.inputs(row):
            if src not in by_ref or by_ref[src]["revision"] >= row["revision"] or src in exclusions:
                continue
            if kind in {"worker", "settled"}:
                if heads[_target(ref)] == ref and row["author"] in {"observer", "runtime"}:
                    returns[src].append(ref)
            elif row["author"] == "main":
                uses[src].append(ref)

    result = []
    for row, contract in _findings(rows, heads):
        ref, data = row["ref"], row["data"]
        entry = {"ref": ref, "role": by_ref[contract]["data"].get("role"), "delegation": contract}
        if data.get("next_test"):
            entry["next_test"] = str(data["next_test"])[:180]
        roots = [ref]
        if _kind(ref) == "worker" and data["status"] == "DONE":
            prev = _target(ref) + "@" + str(int(ref.rpartition("@")[2]) - 1)
            prior = by_ref.get(prev, {})
            old = prior.get("data", {})
            if (
                prior.get("author") == "runtime"
                and old.get("status") == "REPORTED"
                and all(old.get(k) == data.get(k) for k in ("output", "self_report"))
            ):
                roots.append(prev)
        direct = list(dict.fromkeys(t for root in roots for t in uses[root]))
        citations = [t for t in direct if _kind(t) in _CITATIONS]
        if citations:
            entry["cited_by"] = citations
        for cite in reversed(citations):
            note = by_ref[cite]["data"]
            if note.get("disposition") or note.get("revisit"):
                entry["response"] = {
                    "ref": cite,
                    **{k: str(note[k])[:160] for k in ("disposition", "revisit") if note.get(k)},
                }
                if heads[_target(cite)] != cite:
                    entry["response"]["revised_by"] = heads[_target(cite)]
                break
        actions = {}
        for via in roots + citations:
            for target in uses[via]:
                if _kind(target) in _ACTIONS:
                    actions.setdefault(target, {"via": via, "receipts": returns.get(target, [])})
        if actions:
            entry["actions"] = actions
        if (head := heads[_target(ref)]) != ref:
            # Revisions invalidate old recommendations, not the fact that
            # a submission was made from the older version. Do not quote it.
            if not actions:
                continue
            entry = dict(
                ref=ref,
                role=entry["role"],
                delegation=contract,
                actions=actions,
                revised_by=head,
                historical_only=True,
            )
        result.append(entry)
    return result


def reminders(items):
    """Keep concise unresolved references. An explicit disposition stays available on demand."""
    return [
        entry["ref"]
        for entry in items
        if "actions" not in entry and "cited_by" in entry and "response" not in entry
    ]
