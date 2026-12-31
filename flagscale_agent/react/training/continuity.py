"""Follow an exact experimental branch, independently of a worker process or mailbox."""

from .protocol import WATCHABLE, continuation_role, question_history
from .store import objects


def _complete_diagnostic(data, endpoints):
    receipts = data.get("receipts")
    return (
        isinstance(receipts, dict)
        and bool(receipts)
        and isinstance(endpoints, list)
        and len(endpoints) == len(receipts)
        and all(node in endpoints for node in receipts)
        and all(
            isinstance(r, dict) and type(r.get("exit_code")) is int and r["exit_code"] == 0
            for r in receipts.values()
        )
    )


def outcomes(rows, anchors, *, purposes=None):
    """Return result -> bound inputs. Never follow siblings, reference runs or similar IDs."""
    profiles = {ref for ref in anchors if ref.startswith("profile/")}
    anchors = {ref for ref in anchors if ref.startswith(WATCHABLE)}
    if not anchors and not profiles:
        return {}
    attempts, settled, result = {}, {}, {}
    probes = set()
    diagnostics, awaiting = {}, set()
    bases = {
        r["ref"]: [s for s in objects.inputs(r) if s.startswith("question/")]
        for r in rows
        if r["ref"].startswith(("candidate/", "prediction/"))
    }
    for row in sorted(rows, key=lambda r: r["revision"]):
        ref, data = row["ref"], row["data"]
        inputs = objects.inputs(row)
        if ref.startswith("attempt/"):
            if purposes is not None and data.get("purpose", "training") not in purposes:
                continue
            # A comparison can cite other versions for context. When a treatment
            # is declared, only that exact candidate and forecast are bound.
            explicit = {k: data.get(k) for k in ("candidate", "prediction")}
            inputs = [
                s for s in inputs if not (value := explicit.get(s.partition("/")[0])) or value == s
            ]
            if ref in anchors or anchors.intersection(inputs):
                if data.get("purpose") == "microbenchmark":
                    probes.add(ref)
                elif data.get("purpose") == "diagnostic":
                    diagnostics[ref] = data.get("endpoints")
                # Keep the immutable job for audit, without expanding an old
                # claim when the experiment explicitly tested a newer question.
                questions = {s.partition("@")[0]: s for s in inputs if s.startswith("question/")}
                attempts[ref] = [ref] + [
                    s
                    for s in inputs
                    if s.startswith(("candidate/", "prediction/"))
                    and all(questions.get(q.partition("@")[0], q) == q for q in bases.get(s, ()))
                ]
        elif ref.startswith("settled/"):
            parents = [s for s in inputs if s in attempts]
            if len(parents) != 1 or row["author"] != "observer":
                continue
            parent = parents[0]
            if parent != "attempt/" + ref.split("/")[1].partition("@")[0] + "@1":
                continue
            settled[ref] = parent
            receipts = data.get("receipts")
            if parent in probes or (
                isinstance(receipts, dict)
                and any(isinstance(v, dict) and v.get("exit_code") for v in receipts.values())
            ):
                result[ref] = attempts[parent]
            elif (
                parent in diagnostics
                and [s for s in inputs if s.startswith("attempt/")] == [parent]
                and _complete_diagnostic(data, diagnostics[parent])
            ):
                awaiting.add(ref)
        elif awaiting and ref.startswith("evidence/") and row["author"] == "main":
            # Success alone says nothing about a diagnostic. Return the first
            # single-run write-up with its receipts for independent verification.
            terminals = [s for s in inputs if s.startswith("settled/")]
            if len(terminals) != 1 or terminals[0] not in awaiting:
                continue
            terminal = terminals[0]
            run = settled[terminal]
            if [s for s in inputs if s.startswith("attempt/")] == [run]:
                result[ref] = [terminal, *attempts[run]]
                awaiting.remove(terminal)
        elif ref.startswith("measurement/"):
            run = "attempt/" + str(data.get("attempt")) + "@1"
            terminal = data.get("settled")
            if run in inputs and terminal in inputs and settled.get(terminal) == run:
                result[ref] = [terminal, *attempts[run]]
        elif ref.startswith("profile/") and not data.get("counterfactual"):
            if not (
                data.get("action") in ("step", "build", "replay", "summary")
                and data.get("graph_id")
                or data.get("action") in ("trace", "critical_path")
                and data.get("input_sha256")
            ):
                continue
            for parent in inputs:
                if parent in profiles and row["author"] == "main":
                    result[ref] = [parent]
                    break
                if parent in settled:
                    result[ref] = [parent, *attempts[settled[parent]]]
                    break
    return result


def _message(contract):
    return any(ref.startswith("workflow/message-") for ref in objects.inputs(contract))


def subscriptions(rows, contract, workers):
    """Follow each watch with its original purpose filter across coordinator questions."""
    data = contract["data"]
    lane = data.get("lane")
    lineage = [
        r
        for r in rows
        if r["ref"].startswith("delegation/")
        and r["author"] == "main"
        and r["data"]["issue"] == data["issue"]
        and r["data"]["role"] == data["role"]
        and r["data"].get("lane") == lane
    ]
    current = {r["ref"] for r in rows}
    groups, reviewed = {}, set()
    if lane:
        # A graph can arrive after a raw trace, even without an explicit watch.
        reviewed.update(ref for c in lineage for ref in objects.inputs(c))
        anchors = {ref for ref in reviewed if ref.startswith("profile/")}
        anchors.update(
            r["ref"]
            for r in rows
            if r["ref"] in reviewed
            and r["ref"].startswith("attempt/")
            and r["data"].get("purpose") == "profile"
        )
        groups[()] = anchors & current
    since = contract["revision"]
    for turn in sorted(lineage, key=lambda r: -r["revision"]):
        actor = turn["ref"].split("/")[1].split("@")[0]
        worker = workers.get(actor)
        if (
            worker
            and objects._worker_contract(worker) == turn["ref"]
            and worker["data"]["status"] == "DONE"
        ):
            if _message(turn):
                reviewed.update(objects.inputs(turn))
            packet = worker["data"].get("handoff", {})
            reviewed.update(packet.get("evidence_refs", ()))
            reviewed.update(packet.get("outputs", ()))
            purposes = tuple(sorted(packet.get("watch_purposes", ())))
            groups.setdefault(purposes, set()).update(current.intersection(packet.get("watch", ())))
        since = turn["revision"]
        if not lane and not _message(turn):
            # Only a full manual research return can replace its subscription.
            break
    return groups, reviewed, since


def _line(rows, contract, workers):
    groups, reviewed, since = subscriptions(rows, contract, workers)
    bound = {}
    for purposes, anchors in groups.items():
        bound.update(outcomes(rows, anchors, purposes=purposes or None))
    return sorted(set().union(*groups.values())), reviewed, since, bound


def recheck_questions(store, worker, changes, sources):
    """Return only fresh questions explicitly tested after a same-assignment edit.

    A sibling point may still cite the earlier question. Its claim and the old
    report stay withheld. A later external correction invalidates this path.
    """
    if not changes:
        return set()
    contract = objects._worker_contract(worker)
    actor = worker["ref"].partition("/")[2].partition("@")[0]
    packet = worker["data"].get("handoff", {})
    targets = set(changes.values())
    if not targets <= set(packet.get("outputs", ())) & set(packet.get("watch", ())):
        return set()
    for old, head in changes.items():
        edits = {ref for ref, _ in question_history(store, head, actor, contract)}
        if old not in edits:
            return set()
    return targets.intersection(sources)


def feedback(rows, store):
    """One continuation per typed return, independent of intervening questions."""
    from .focus import card

    workers = {
        r["ref"].split("/")[1].split("@")[0]: r
        for r in rows
        if r["ref"].startswith("worker/") and r["author"] == "runtime"
    }
    latest = {}
    for row in sorted(rows, key=lambda r: r["revision"]):
        if row["ref"].startswith("delegation/") and row["author"] == "main":
            d = row["data"]
            latest[d["issue"], continuation_role(d["role"])] = row
    for (issue, role), contract in latest.items():
        actor = contract["ref"].split("/")[1].split("@")[0]
        worker = workers.get(actor)
        if (
            not worker
            or worker["data"].get("status") != "DONE"
            or not worker["data"].get("self_report")
        ):
            continue
        handoff = worker["data"].get("handoff")
        if not handoff or objects._worker_contract(worker) != contract["ref"]:
            continue
        lane = contract["data"].get("lane")
        if lane or _message(contract):
            watch, reviewed, since, bound = _line(rows, contract, workers)
        else:
            watch = handoff.get("watch")
            reviewed = set(handoff["evidence_refs"]) | set(handoff["outputs"])
            since = contract["revision"]
            bound = outcomes(rows, watch or (), purposes=handoff.get("watch_purposes"))
        hits = [
            r["ref"]
            for r in rows
            if r["ref"] in bound
            and r["revision"] > since
            and r["ref"] not in reviewed
            and r["author"] != actor
            and not (lane and r["ref"].startswith("profile/") and r["author"] != "main")
        ]
        if not hits:
            continue
        public = card(store, worker["ref"])
        changes = public.get("revised_inputs")
        if changes:
            if not lane or not (targets := recheck_questions(store, worker, changes, watch)):
                continue
            tested = {
                r["ref"]: questions
                for r in rows
                if r["ref"].startswith("attempt/")
                and (questions := targets.intersection(objects.inputs(r)))
            }
            hits = [ref for ref in hits if any(s in tested for s in bound[ref])]
            if not hits:
                continue
            watch = sorted({q for ref in hits for s in bound[ref] for q in tested.get(s, ())})
        if lane:
            # Do not redeliver all outstanding branches on every return. The
            # persistent subscription is independent of this worker's context.
            matched = {s for ref in hits for s in bound[ref]}
            related = {
                s
                for row in rows
                if row["ref"] in matched and row["ref"].startswith("attempt/")
                for s in objects.inputs(row)
                if s.startswith(("point/", "question/"))
            }
            watch = [ref for ref in watch if ref in matched or ref in related]
        sources = [worker["ref"], *watch]
        for ref in hits:
            sources.extend([ref, *bound[ref]])
        yield dict(
            investigation=issue,
            **({"lane": lane} if lane else {}),
            role=role,
            sources=list(dict.fromkeys(sources)),
            goal=(
                "以当前问题与新增实测为依据独立复核。早期材料引用旧版问题，勿沿用其结论。"
                if changes
                else "接续原问题，复核新增的实测或失败证据与事前预期。自行决定修正、拓展、反驳或收尾。"
            ),
        )


def thread(rows, issue, role):
    """Latest public record per kind for this ownership line, without old notes or grants."""
    contracts = {
        r["ref"]
        for r in rows
        if r["ref"].startswith("delegation/")
        and r["author"] == "main"
        and r["data"]["issue"] == issue
        and continuation_role(r["data"]["role"]) == role
    }
    latest = {}
    for row in sorted(rows, key=lambda r: r["revision"]):
        kind = row["ref"].partition("/")[0]
        if kind not in ("question", "point", "candidate", "prediction", "evidence"):
            continue
        contract = f"delegation/{row['author']}@1"
        if contract in contracts and contract in objects.inputs(row):
            latest[kind] = row["ref"]
    return latest
