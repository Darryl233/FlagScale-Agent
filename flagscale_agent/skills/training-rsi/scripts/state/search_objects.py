"""Validate search objects or project a versioned record stream into a board."""

import argparse
import json
import re
import sys
from collections import defaultdict

GROUPS = (
    "issue",
    "question",
    "baseline",
    "point",
    "candidate",
    "prediction",
    "attempt",
    "measurement",
    "profile",
    "comparison",
    "report",
    "delegation",
    "review",
    "worker",
    "evidence",
)
FIELDS = (
    "title",
    "issue",
    "role",
    "question",
    "summary",
    "status",
    "level",
    "priority",
    "purpose",
    "baseline",
    "parent",
    "points",
    "candidate",
    "window",
    "value",
    "unit",
    "failure",
    "failed_steps",
    "attempt",
)

# Agent-authored observations. No program-defined status vocabulary or transitions.
QUESTION_FIELDS = (
    "question",
    "problem",
    "relations",
    "status",
    "alternatives",
    "commitment",
    "disposition",
    "next_test",
    "judgment",
    "reason",
    "revisit",
    "gaps",
    "unverified",
    "investigation",
)


# A relation describes provenance. It never closes or reassigns either question.
RELATIONS = ("split_from", "related_to", "merged_from")
OBSERVATIONS = ("evidence/", "measurement/", "comparison/", "profile/", "settled/")


def question_links(data, key=None):
    """Validate only the shape and identity of explicitly declared links."""
    relations = data.get("relations", {})
    if not isinstance(relations, dict) or relations.keys() - set(RELATIONS):
        raise ValueError("relations accepts split_from, related_to and merged_from")
    for kind, targets in relations.items():
        if not isinstance(targets, list) or not targets:
            raise ValueError(f"{kind} needs a list of exact question references")
        seen = set()
        for ref in targets:
            if not isinstance(ref, str) or not re.fullmatch(r"question/[^/@]+@[1-9][0-9]*", ref):
                raise ValueError(f"{kind} requires question/id@version")
            name = ref.partition("@")[0]
            if name == f"question/{key}" or name in seen:
                raise ValueError(f"{kind} requires distinct other questions")
            seen.add(name)
            yield ref
        if kind == "merged_from" and len(seen) < 2:
            raise ValueError("merged_from requires at least two distinct questions")

    problem = data.get("problem", {})
    if not isinstance(problem, dict):
        raise ValueError("problem must be an object")
    levels = problem.get("levels", [])
    if not isinstance(levels, list) or not all(isinstance(x, str) and x.strip() for x in levels):
        raise ValueError("levels must be a list of research perspectives")
    hypotheses = problem.get("hypotheses", {})
    if not isinstance(hypotheses, dict) or not all(
        name.strip() and isinstance(h, dict) for name, h in hypotheses.items()
    ):
        raise ValueError("hypotheses maps names to objects")
    for section in (problem, *hypotheses.values()):
        for field in ("evidence", "counterevidence"):
            refs = section.get(field, [])
            if not isinstance(refs, list) or any(
                not isinstance(ref, str) or not ref.startswith(OBSERVATIONS) for ref in refs
            ):
                raise ValueError(f"{field} requires versioned observations, not predictions")
            yield from refs


def patch_question(original, changes):
    """JSON merge patch. Arrays replace, null removes, previous versions stay intact."""
    result = dict(original) if isinstance(original, dict) else {}
    for key, value in changes.items():
        if value is None:
            result.pop(key, None)
        elif isinstance(value, dict):
            result[key] = patch_question(result.get(key), value)
        else:
            result[key] = value
    return result


def question_brief(data):
    """Keep the automatic context small. Full hypotheses are available on request."""
    problem = data.get("problem")
    result = {}
    if isinstance(problem, dict):
        for k in ("levels", "scope", "expectation", "observation", "gap", "potential"):
            if k in problem:
                text = (
                    problem[k]
                    if isinstance(problem[k], str)
                    else json.dumps(problem[k], ensure_ascii=False)
                )
                result[k] = text[:140] + "…" if len(text) > 140 else problem[k]
        if isinstance(problem.get("hypotheses"), dict):
            result["hypothesis_count"] = len(problem["hypotheses"])
    return result


def nested_sources(data):
    """Only exact references in the explicit sources list are ledger links."""
    values = data.get("sources")
    if not isinstance(values, list):
        return []
    return list(
        dict.fromkeys(
            value
            for value in values
            if isinstance(value, str) and re.fullmatch(r"[^/@\s]+/[^/@\s]+@[1-9][0-9]*", value)
        )
    )


_MENTION = re.compile(
    r"(?<![A-Za-z0-9_/@.-])(?:measurement|comparison|evidence|settled|attempt|profile|"
    r"worker|prediction|candidate|point|baseline)/[A-Za-z0-9_.-]+@[1-9][0-9]*(?![A-Za-z0-9_/@-])"
)


def result_mentions(text):
    """Exact result versions only. Neither bind references nor interpret claim language."""
    return {
        ref
        for ref in _MENTION.findall(text)
        if ref.startswith(("measurement/", "comparison/", "settled/", "profile/", "baseline/"))
    }


def unregistered_results(refs, current):
    """Flag only missing or future result versions, without inferring the claim."""
    missing = []
    for ref in sorted(refs):
        name, _, version = ref.partition("@")
        latest = current.get(name, "@0").partition("@")[2]
        # Prior versions can be deliberate citations. Do not replace them with a head.
        if (len(version), version) > (len(latest), latest):
            missing.append(ref)
    return missing


def unlinked_mentions(row):
    """Exact version strings in prose only. Do not resolve them or imply adoption."""
    linked = set(inputs(row)) | {row["ref"]}
    return sorted(
        {
            ref
            for key in (
                "question",
                "summary",
                "judgment",
                "disposition",
                "reason",
                "commitment",
                "next_test",
                "hypothesis",
                "changes",
                "revisit",
                "finding",
            )
            if isinstance(text := row["data"].get(key), str)
            for ref in _MENTION.findall(text)
            if ref not in linked
        }
    )


def references(kind, data, *, key=None):
    """Extract typed edges. No optimization vocabulary or search order is prescribed."""
    links = nested_sources(data)

    def add(ref, prefix=None):
        if not isinstance(ref, str) or (prefix and not ref.startswith(prefix + "/")):
            raise ValueError(f"expected {prefix or 'kind'}/id@version")
        obj, _, version = ref.rpartition("@")
        if obj.count("/") != 1 or not version.isdecimal() or int(version) < 1:
            raise ValueError("use an exact kind/id@version reference")
        links.append(ref)

    if kind == "question":
        for target in question_links(data, key):
            add(target)
    if kind in ("point", "candidate"):
        if not any(isinstance(data.get(k), str) and data[k].strip() for k in ("title", "summary")):
            raise ValueError("provide a point or candidate title or summary")
        for field in ("baseline", "parent"):
            if field in data:
                add(data[field], kind if field == "parent" else None)
        if kind == "candidate" and not data.get("changes"):
            raise ValueError("describe changes in any representation")
        for field in ("points", "evidence", "dependencies", "conflicts"):
            values = data.get(field, [])
            if not isinstance(values, list):
                raise ValueError(f"{field} expects versioned references")
            for value in values:
                try:
                    add(value, "point" if field == "points" else None)
                except ValueError as exc:
                    hint = (
                        " Record raw observations as evidence first, then use the returned ref."
                        if field == "evidence"
                        else ""
                    )
                    raise ValueError(f"data.{field}: {exc}.{hint}") from exc
    if kind in ("attempt", "prediction"):
        for key in ("candidate", "baseline"):
            if key in data:
                add(data[key], None if key == "baseline" else key)
        # An attempt binds an exact forecast. The forecast itself may contain
        # arbitrary estimates, including named ranges for multiple scenarios.
        value = data.get("prediction")
        if (kind == "attempt" and "prediction" in data) or (
            isinstance(value, str) and value.startswith("prediction/")
        ):
            add(value, "prediction")
    return list(dict.fromkeys(links))


def inputs(row):
    return [item for group in row.get("inputs", row.get("links", {})).values() for item in group]


def _worker_contract(row):
    """Native receipts cite one exact delegation with the worker's id."""
    contracts = {ref for ref in inputs(row) if ref.startswith("delegation/")}
    if len(contracts) == 1:
        contract = contracts.pop()
        worker_id = row["ref"].partition("/")[2].partition("@")[0]
        if contract.startswith(f"delegation/{worker_id}@"):
            return contract
    return None


def source_changes(ref, sources, current):
    """Keep revision history separate from updates to other objects."""
    return {
        old: new
        for old in sources
        if (new := current.get(old.partition("@")[0])) and new not in (old, ref)
    }


def stated_questions(heads):
    """Index explicitly recorded questions only. A citation need not resolve a question."""
    entries = {}
    current = {row["ref"].partition("@")[0]: row["ref"] for row in heads}
    uses = defaultdict(list)
    for row in heads:
        if row["ref"].startswith(("checkpoint/", "decision_review/")):
            continue
        for source in inputs(row):
            uses[source].append(row["ref"])
    for row in heads:
        ref = row["ref"]
        if ref.partition("/")[0] not in GROUPS:
            continue
        data = row["data"]
        if ref.startswith(("question/", "issue/")) or any(
            data.get(k) for k in ("question", "gaps", "unverified")
        ):
            fields = {k: data[k] for k in QUESTION_FIELDS if k in data}
            if ref.startswith(("question/", "issue/")):
                fields.update({k: data[k] for k in ("title", "summary") if k in data})
            entries[ref] = dict(
                **fields,
                **evidence_scope(ref, data),
                author=row["author"],
                sources=inputs(row),
                used_by=uses[ref],
                changed_sources=source_changes(ref, inputs(row), current),
            )
            if ref.startswith(("question/", "issue/")):
                shared = defaultdict(list)
                for source in inputs(row):
                    for other in uses[source]:
                        if (
                            other.startswith(("point/", "candidate/", "prediction/", "delegation/"))
                            and other not in uses[ref]
                        ):
                            shared[other].append(source)
                if shared:
                    entries[ref]["shared_inputs"] = dict(shared)
    return entries


def question_view(rows, history, ref, bases=None):
    """One question and its versioned neighbours. Never equate shared sources with lineage."""
    current = {r["ref"].partition("@")[0]: r["ref"] for r in rows}
    for old, new in (bases or {}).items():
        current.setdefault(old.partition("@")[0], new)
    name = ref.partition("@")[0]
    latest = next((r["revision"] for r in rows if r["ref"] == current.get(name)), -1)
    versions = {r["ref"]: r for r in history if r["revision"] <= latest}
    if ref not in versions:
        raise ValueError("question version is not visible in this investigation")
    selected = versions[ref]
    edges = []
    # Keep both ends at their cited versions, even after a correction.
    for row in [selected, *rows]:
        origin = row["ref"]
        if not origin.startswith("question/") or (
            row is not selected and origin.partition("@")[0] == name
        ):
            continue
        relations = row["data"].get("relations")
        if not isinstance(relations, dict):
            continue
        for kind in RELATIONS:
            targets = relations.get(kind)
            if not isinstance(targets, list):
                continue
            for target in targets:
                if not isinstance(target, str) or target not in inputs(row):
                    continue
                if origin == ref or target.partition("@")[0] == name:
                    edges.append(
                        dict(
                            origin=origin,
                            relation=kind,
                            target=target,
                            target_current=current.get(target.partition("@")[0]),
                        )
                    )
    timeline = []
    prior = {}
    for item in versions.values():
        fields = {
            k: item["data"][k]
            for k in ("status", "reason", "revisit", "relations")
            if k in item["data"]
        }
        problem = item["data"].get("problem")
        hypotheses = problem.get("hypotheses") if isinstance(problem, dict) else None
        hypotheses = hypotheses if isinstance(hypotheses, dict) else {}
        changes = {
            "added": sorted(hypotheses.keys() - prior.keys()),
            "updated": sorted(
                k for k in hypotheses.keys() & prior.keys() if hypotheses[k] != prior[k]
            ),
            "removed": sorted(prior.keys() - hypotheses.keys()),
        }
        if any(changes.values()):
            fields["hypothesis_changes"] = {k: v for k, v in changes.items() if v}
        prior = hypotheses
        timeline.append(dict(ref=item["ref"], revision=item["revision"], **fields))
    return dict(
        ref=ref,
        current=current[name],
        data=selected["data"],
        sources=inputs(selected),
        changed_sources=source_changes(
            ref, [s for s in inputs(selected) if s.partition("@")[0] != name], current
        ),
        timeline=timeline,
        relations=edges,
        used_by=[r["ref"] for r in rows if ref in inputs(r)],
    )


def _input_trail(visible, current, refs):
    """Follow exact visible versions, stopping at replaced inputs without importing new claims."""
    trail, pending, revised = set(), list(refs), defaultdict(set)
    while pending:
        item = pending.pop()
        if item in trail or item.startswith(("checkpoint/", "report/", "process/", "progress/")):
            continue
        if item not in visible:
            if head := current.get(item.partition("@")[0]):
                revised[head].add(item)
            continue
        trail.add(item)
        pending.extend(
            s
            for s in inputs(visible[item])
            if not item.startswith("question/") or s.partition("@")[0] != item.partition("@")[0]
        )
    return trail, revised


def research_context(rows, *, changed=None, questions=None):
    """Index authored questions and exact input revisions. A new version is not a verdict."""
    visible = {
        r["ref"]: r for r in rows if not r["ref"].startswith(("checkpoint/", "decision_review/"))
    }
    current = {ref.partition("@")[0]: ref for ref in visible}
    # A worker can return long after its original input was corrected, even after
    # the coordinator has acknowledged that correction. Revisit its exact sources.
    trail = _input_trail(visible, current, changed)[0] if changed is not None else None
    cited_by = defaultdict(set)
    for ref, row in visible.items():
        if row["data"].get("judgment"):
            for source in inputs(row):
                cited_by[source].add(ref)
    changes = {}
    for ref, row in visible.items():
        if not ref.startswith(
            ("question/", "issue/", "point/", "candidate/", "prediction/", "delegation/")
        ):
            continue
        for old, new in source_changes(ref, inputs(row), current).items():
            joint = cited_by[ref] & cited_by[new]
            if trail is not None and not ({ref, new} | joint) & trail:
                continue
            entry = changes.setdefault(old, dict(current=new, cited_by=[]))
            entry["cited_by"].append(ref)
            if joint:
                entry.setdefault("joint_judgments", {})[ref] = sorted(joint)
    topics = {}
    affected = {r for item in changes.values() for r in item["cited_by"]}
    if questions is None:
        questions = stated_questions(rows)
    for ref, fields in questions.items():
        if ref.startswith(("question/", "issue/")):
            topics[ref] = {
                k: fields[k]
                for k in (
                    "question",
                    "title",
                    "status",
                    "judgment",
                    "commitment",
                    "disposition",
                    "next_test",
                    "revisit",
                    "investigation",
                )
                if k in fields
            }
            if ("problem" in fields or "relations" in fields) and (
                trail is None or ref in trail or ref in affected
            ):
                if fields.get("changed_sources"):
                    topics[ref]["changed_sources"] = fields["changed_sources"]
                elif brief := question_brief(fields):
                    topics[ref]["problem"] = brief
                if fields.get("relations"):
                    topics[ref]["relations"] = fields["relations"]
            if not topics[ref]:
                topics[ref] = {"summary": fields.get("summary")}
            delegated = [r for r in fields["used_by"] if r.startswith("delegation/")]
            if delegated:
                topics[ref]["delegated_to"] = delegated
            peers = [r for r in fields.get("shared_inputs", {}) if r.startswith("delegation/")]
            if peers:
                topics[ref]["shared_input_delegations"] = peers
        elif (
            changed is None or ref in changed or any(e["current"] == ref for e in changes.values())
        ):
            topics[ref] = {k: fields[k] for k in ("question", "gaps", "unverified") if k in fields}
    if not (topics or changes):
        return {}
    return dict(
        topics=topics,
        revised_inputs=changes,
        scope="版本变化仅供复核。共享来源不代表明确接续。判断和状态由记录者给出，投递和委托完成均不代表问题已解决。",
        read_only_query=dict(tool="research", action="questions"),
    )


def _same_run(attempt, settled):
    return (
        settled.partition("@")[0] == "settled/" + attempt.removeprefix("attempt/").partition("@")[0]
    )


def _cost_receipts(attempt, visible, incoming, current):
    """Project only receipts for this submission and measurements of that exact run."""
    name = attempt.partition("/")[2].partition("@")[0]
    receipts = {}
    for end in incoming.get(attempt, ()):
        if not _same_run(attempt, end):
            continue
        item = {"exit_codes": evidence_scope(end, visible[end]["data"])["exit_codes"]}
        receipts[end] = item
        for ref in incoming.get(end, ()):
            if not ref.startswith("measurement/") or ref not in incoming[attempt]:
                continue
            data = visible[ref]["data"]
            if data.get("attempt") != name:
                # A control in the same comparison can also be a measurement input.
                continue
            record = {k: data[k] for k in ("window", "status") if k in data}
            if (head := current[ref.partition("@")[0]]) != ref:
                record["replaced_by"] = head
            item.setdefault("measurements", {})[ref] = record
    return receipts


def _printed_link(source, ref, visible, incoming):
    """Only index an exact argument source when both receipt links are visible."""
    if not isinstance(source, dict):
        return None
    attempt, end = source.get("attempt"), source.get("settled")
    if (
        isinstance(attempt, str)
        and attempt.startswith("attempt/")
        and isinstance(end, str)
        and _same_run(attempt, end)
        and ref in incoming.get(attempt, ())
        and ref in incoming.get(end, ())
        and end in incoming.get(attempt, ())
    ):
        return dict(
            attempt=attempt,
            settled=end,
            exit_codes=evidence_scope(end, visible[end]["data"])["exit_codes"],
        )
    return None


def _cost_history(visible, current):
    """Only direct citations of exact versions. A shared topic never proves use."""
    automatic, studies, incoming = [], {}, defaultdict(list)
    for ref, row in visible.items():
        data = row["data"]
        if ref.startswith("measurement/"):
            evidence = data.get("evidence")
            hint = evidence.get("gtp_bounds") if isinstance(evidence, dict) else None
            if isinstance(hint, dict) and hint.get("mean_rows") is not None:
                automatic.append(ref)
        study = data.get("cost_study")
        if (
            ref.startswith(("question/", "point/", "candidate/", "evidence/"))
            and isinstance(study, dict)
            and study.get("action") in ("bounds", "cost")
            and isinstance(study.get("result"), dict)
        ):
            item = dict(action=study["action"], revision=row["revision"], author=row.get("author"))
            if (replacement := current[ref.partition("@")[0]]) != ref:
                item["replaced_by"] = replacement
            studies[ref] = item
    if not automatic and not studies:
        return None
    if studies:
        for ref, row in visible.items():
            for source in dict.fromkeys(inputs(row)):
                if source in visible and visible[source]["revision"] <= row["revision"]:
                    incoming[source].append(ref)
    outcomes = {}
    for ref, item in studies.items():
        # Keep the original links even after a candidate or formula is revised.
        # A new version links its predecessor automatically. Lineage alone
        # does not show that the agent consulted the earlier calculation.
        item["cited_by"] = [
            link
            for link in incoming.get(ref, [])
            if link.partition("@")[0] != ref.partition("@")[0]
        ]
        study = visible[ref]["data"]["cost_study"]
        observed = study.get("observed")
        result = study["result"]
        if basis := _printed_link(result.get("printed_basis"), ref, visible, incoming):
            item["printed_basis"] = basis
        variants = result.get("printed_variants")
        if isinstance(variants, dict):
            for label, source in variants.items():
                if basis := _printed_link(source, ref, visible, incoming):
                    item.setdefault("printed_variants", {})[label] = basis
        if (
            isinstance(observed, str)
            and observed.startswith("measurement/")
            and ref in incoming.get(observed, ())
        ):
            item["observed"] = observed
            if (head := current[observed.partition("@")[0]]) != observed:
                item["observed_replaced_by"] = head
            checks = result.get("observed_variants")
            if isinstance(checks, dict):
                for label, check in checks.items():
                    trial = check.get("observed") if isinstance(check, dict) else None
                    if not (
                        isinstance(trial, str)
                        and trial.startswith("measurement/")
                        and ref in incoming.get(trial, ())
                        and observed in inputs(visible[trial])
                        and visible[trial]["data"].get("settings", {}).get("reference") == observed
                    ):
                        continue
                    link = dict(observed=trial)
                    if (head := current[trial.partition("@")[0]]) != trial:
                        link["replaced_by"] = head
                    item.setdefault("observed_variants", {})[label] = link
        for plan in [ref, *item["cited_by"]]:
            if not plan.startswith(("candidate/", "prediction/")):
                continue
            data = visible[plan]["data"]
            conflicts = data.get("conflicts")
            if data.get("parent") == ref or (isinstance(conflicts, list) and ref in conflicts):
                continue
            field = plan.partition("/")[0]
            for intent in incoming.get(plan, ()):
                if intent.startswith("attempt/") and visible[intent]["data"].get(field) == plan:
                    item.setdefault("submission_bindings", {}).setdefault(plan, []).append(intent)
                    if intent not in outcomes:
                        outcomes[intent] = _cost_receipts(intent, visible, incoming, current)
    return dict(
        automatic=automatic,
        recorded=studies,
        **({"bound_receipts": outcomes} if outcomes else {}),
        scope="automatic 为测量自带的条件。recorded 为登记的计算，未登记的只读调用不可见。"
        "cited_by 仅表示直接引用。submission_bindings 仅列明示绑定的候选或预测版本，不能证明选择理由、执行或收益。"
        "printed_basis 和 printed_variants 只提供实参。bound_receipts 是账本关联，空值表示没有可见的精确回执。仍需核验原件与可比性。",
    )


def decision_context(rows, *, actor="main"):
    """Project decisions from visible history at the caller's cut, without classifying choices.

    Links must name the actual question version, directly or through its work. A shared
    investigation, common inputs and a question revision do not transfer an assignment.
    Only the caller's citations on this question count towards its feedback index.
    """
    questions = ("question", "issue")
    plans = ("point", "candidate", "prediction")
    actions = ("attempt", "delegation")
    receipts = ("process", "settled", "worker", "observation_lost")
    evidence = ("measurement", "comparison", "evidence", "profile")
    kinds = questions + plans + actions + receipts + evidence
    visible = {
        r["ref"]: r
        for r in sorted(rows, key=lambda r: r["revision"])
        if r["ref"].partition("/")[0] in kinds
    }
    current = {ref.partition("@")[0]: ref for ref in visible}
    versions = defaultdict(list)
    downstream = defaultdict(set)
    unlinked = {}
    for ref, row in visible.items():
        kind = ref.partition("/")[0]
        if kind in questions:
            versions[ref.partition("@")[0]].append(ref)
            continue
        data = row["data"]
        if kind == "worker":
            contract = _worker_contract(row)
            if contract in visible:
                downstream[contract].add(ref)
            if current[ref.partition("@")[0]] == ref and data.get("self_report"):
                unlinked[ref] = dict(
                    delegation=contract if contract in visible else None, status=data.get("status")
                )
            continue
        for source in inputs(row):
            if source not in visible:
                continue
            parent = source.partition("/")[0]
            if kind in plans + actions:
                # A reused reference measurement, conflicting candidate or parent
                # revision is not an assignment to investigate the old question.
                if parent not in questions + plans + ("delegation",):
                    continue
                conflicts = data.get("conflicts")
                if kind in plans and (
                    source == data.get("parent")
                    or (isinstance(conflicts, list) and source in conflicts)
                ):
                    continue
            if kind == "measurement" and parent == "measurement":
                continue  # numerical reference for a different attempt
            downstream[source].add(ref)

    def project(ref, cited, *, historical):
        row = visible[ref]
        data = row["data"]
        fields = ("commitment", "disposition", "next_test")
        if not historical:
            fields += ("question", "status", "judgment", "reason", "revisit", "investigation")
        item = {"ref": ref, **{k: data[k] for k in fields if data.get(k)}}
        if not historical and inputs(row):
            item["sources"] = inputs(row)
        if changes := source_changes(ref, inputs(row), current):
            item["revised_inputs"] = changes

        # A write batch may contain cycles. Keep historical intermediates so a
        # correction cannot change which decision an already running job tested.
        trail, pending = set(), [ref]
        while pending:
            target = pending.pop()
            if target not in trail:
                trail.add(target)
                pending.extend(downstream.get(target, ()))
        for target in sorted(trail, key=lambda r: (visible[r]["revision"], r)):
            name = target.partition("@")[0]
            kind = target.partition("/")[0]
            if current[name] != target:
                # A replacement may no longer cite this question. Expose the
                # correction, without crediting it to this version's investigation.
                if kind in evidence and current[name] not in trail:
                    item.setdefault("revised_feedback", {})[target] = current[name]
                continue
            details = visible[target]["data"]
            if kind in actions:
                item.setdefault("actions", []).append(target)
            if kind in receipts:
                unlinked.pop(target, None)
                item.setdefault("receipts", []).append(target)
                status = details.get("status")
                if kind == "settled":
                    status = evidence_scope(target, details)["exit_codes"]
                if status is not None:
                    item.setdefault("receipt_status", {})[target] = status
            if kind in evidence:
                item.setdefault("evidence", []).append(target)
            feedback = kind in evidence + ("settled", "observation_lost") or (
                kind == "worker" and details.get("self_report")
            )
            if feedback and target not in cited:
                item.setdefault("uncited_feedback", []).append(target)
        return item

    decisions = []
    for history in versions.values():
        cited = {
            source
            for ref in history
            if visible[ref].get("author") == actor
            for source in inputs(visible[ref])
        }
        for ref in list(cited):
            # The reader can cite a report later without changing the original assignment.
            unlinked.pop(ref, None)
            # A cited measurement also binds the exact endpoint receipt it measured.
            if ref.startswith("measurement/") and ref in visible:
                cited.update(s for s in inputs(visible[ref]) if s.startswith("settled/"))
        latest = project(history[-1], cited, historical=False)
        for ref in reversed(history[:-1]):
            prior = project(ref, cited, historical=True)
            if len(prior) > 1:
                latest.setdefault("prior", []).append(prior)
        decisions.append(latest)
    result = {"decisions": decisions}
    if history := _cost_history(visible, current):
        result["cost_history"] = history
    if unlinked:
        result["unlinked_worker_feedback"] = unlinked
    if decisions or unlinked:
        result.update(
            actor=actor,
            scope="按问题版本列明委托与提交意向、回执和证据。uncited_feedback 是该角色尚未在同一问题引用的反馈，引用和回执不代表结论成立。prior 保留原承诺的关联。"
            "unlinked_worker_feedback 列出可见范围内尚未关联问题、该角色也未在问题中引用的 Worker 自述回执。",
        )
    return result


def investigation_handoff(rows, investigation, *, compact=False):
    """A chronological projection of one subscription. No checkpoint text, grants or commands."""
    visible = {
        row["ref"]: row
        for row in sorted(rows, key=lambda r: r["revision"])
        if not row["ref"].startswith("checkpoint/")
    }
    current = {ref.partition("@")[0]: ref for ref in visible}
    records = {
        ref: row["revision"]
        for ref, row in visible.items()
        if ref.startswith(
            (
                "question/",
                "issue/",
                "point/",
                "evidence/",
                "review/",
                "candidate/",
                "prediction/",
                "attempt/",
                "settled/",
                "measurement/",
                "profile/",
                "comparison/",
            )
        )
    }
    contracts = {}
    for ref, row in visible.items():
        if not ref.startswith("delegation/") or row["data"].get("issue") != investigation:
            continue
        actor = ref.partition("/")[2].partition("@")[0]
        worker = current.get("worker/" + actor)
        if worker and _worker_contract(visible[worker]) != ref:
            worker = None
        receipt = visible[worker] if worker else None
        contracts[ref] = dict(
            role=row["data"].get("role"),
            sources=inputs(row),
            revised_inputs=source_changes(ref, inputs(row), current),
            worker=worker,
            status=receipt["data"].get("status") if receipt else None,
            read_only_query=dict(tool="research", action="get", ref=ref),
            contributions=[
                r for r, item in visible.items() if item["author"] == actor and ref in inputs(item)
            ],
        )
        if receipt:
            if receipt["data"].get("output"):
                contracts[ref]["output"] = receipt["data"]["output"]
            if receipt["data"].get("self_report"):
                contracts[ref]["self_report_query"] = dict(
                    tool="research", action="get", ref=worker
                )
                if not compact:
                    contracts[ref]["self_report"] = receipt["data"]["self_report"]
            later = [r for r, rev in records.items() if rev > receipt["revision"]]
            contracts[ref]["later_record_count"] = len(later)
            if not compact:
                contracts[ref]["since_worker_record"] = later
    return dict(
        investigation=investigation,
        contracts=contracts,
        questions={} if compact else stated_questions(list(visible.values())),
        records=[] if compact else list(records),
        scope="仅列该调查可见的当前记录。self_report 是 Worker 自述，需核实原件。since_worker_record 按账本时间排列，不能证明已读、因果或权限。",
    )


def linked_questions(rows, ref):
    """Project explicit questions on a visible version's evidence trail, without scoring them."""
    visible = {r["ref"]: r for r in rows}
    if ref not in visible:
        return {}
    current = {k.partition("@")[0]: k for k in visible}
    trail, revised = _input_trail(visible, current, [ref])

    questions, shared = {}, {}
    for key, note in stated_questions(rows).items():
        if ref in note.get("shared_inputs", {}):
            shared[key] = dict(
                sources=note["shared_inputs"][ref], investigation=note.get("investigation")
            )
        if key not in trail and key not in revised and ref not in note["sources"]:
            continue
        entry = {k: note[k] for k in QUESTION_FIELDS if k in note and k != "problem"}
        if "problem" in note:
            if note.get("changed_sources"):
                entry["changed_sources"] = note["changed_sources"]
            else:
                entry["problem"] = question_brief(note)
        if key in revised:
            entry["revises_inputs"] = sorted(revised[key])
        entry["on_current_path"] = key in trail
        data = visible[key]["data"]
        if "status" in data:
            entry["status"] = data["status"]
        # Separate cited worker outputs from later delegations that received this exact note.
        for relation, refs in [
            ("worker_sources", note["sources"]),
            ("delegated_to", note["used_by"]),
        ]:
            prefix = "worker/" if relation == "worker_sources" else "delegation/"
            for source in refs:
                if not source.startswith(prefix) or source not in visible:
                    continue
                contract = (
                    _worker_contract(visible[source]) if relation == "worker_sources" else source
                )
                if contract in visible:
                    contract_data = visible[contract]["data"]
                    entry.setdefault(relation, {})[source] = {
                        k: contract_data[k] for k in ("role", "issue") if k in contract_data
                    }
        questions[key] = entry
    if not questions and not revised and not shared:
        return {}
    return dict(
        ref=ref,
        questions=questions,
        shared_inputs=shared,
        revised_inputs={old: new for new, old_refs in revised.items() for old in sorted(old_refs)},
        scope="shared_inputs 只说明共引原件。若需明确接续，在下一次记录或委托的 sources 引用问题版本。引用不表示已回答，修订不替代当时的输入。",
        read_only_query=dict(tool="research", action="questions"),
    )


def check_run_claims(claims, heads):
    """Compare explicit working-note fields against visible records, without parsing prose."""
    if not isinstance(claims, list):
        raise ValueError("run_claims must be an array")
    index = {row["ref"].partition("@")[0]: row for row in heads}
    by_run = defaultdict(list)
    for row in index.values():
        if row["ref"].startswith("measurement/"):
            name = row["data"].get("attempt")
            if isinstance(name, str):
                by_run[name].append(row)
    result = []
    for position, claim in enumerate(claims):
        if not isinstance(claim, dict) or set(claim) - {
            "attempt",
            "note",
            "submitted",
            "exit_codes",
            "total",
            "window",
            "measurement",
        }:
            raise ValueError("invalid run_claims entry")
        name = claim.get("attempt")
        if not isinstance(name, str) or not name.strip() or any(c in name for c in "/@"):
            raise ValueError("run_claims requires an attempt ID")
        if "note" in claim and not isinstance(claim["note"], str):
            raise ValueError("note must be text")
        if "measurement" in claim and not (
            isinstance(claim["measurement"], str)
            and re.fullmatch(r"measurement/[^/@]+@[1-9][0-9]*", claim["measurement"])
        ):
            raise ValueError(
                f"run_claims[{position}].measurement must be a versioned measurement reference "
                "(measurement/id@version). Omit the field if no measurement is available. "
                "Use attempt alone to inspect visible records."
            )
        if "submitted" in claim and type(claim["submitted"]) is not bool:
            raise ValueError("submitted must be boolean")
        codes = claim.get("exit_codes", {})
        if not isinstance(codes, dict) or any(type(code) is not int for code in codes.values()):
            raise ValueError("exit_codes requires integer exit codes by endpoint")
        if "total" in claim and type(claim["total"]) is not int:
            raise ValueError("total must be an integer")
        if "window" in claim and not (
            isinstance(claim["window"], list)
            and len(claim["window"]) == 2
            and all(type(v) is int for v in claim["window"])
        ):
            raise ValueError("window requires an integer pair")
        submission = index.get("attempt/" + name)
        terminal = index.get("settled/" + name)
        actual = {}
        if submission:
            actual["submitted"] = True
        if terminal and isinstance(terminal["data"].get("receipts"), dict):
            for node, code in evidence_scope(terminal["ref"], terminal["data"])[
                "exit_codes"
            ].items():
                if type(code) is int:
                    actual["exit_codes." + node] = code
        rows = by_run[name]
        if "measurement" in claim:
            rows = [r for r in rows if r["ref"] == claim["measurement"]]
        if len(rows) == 1:
            scope = evidence_scope(rows[0]["ref"], rows[0]["data"])
            actual.update({k: scope[k] for k in ("total", "window") if scope[k] is not None})
        expected = {k: claim[k] for k in ("submitted", "total", "window") if k in claim}
        expected.update({"exit_codes." + node: code for node, code in codes.items()})
        result.append(
            dict(
                claim=claim,
                recorded=actual,
                sources=[r["ref"] for r in (submission, terminal, *rows) if r],
                conflicts=[k for k, v in expected.items() if k in actual and v != actual[k]],
                unverified=[k for k in expected if k not in actual]
                + (["measurement"] if "measurement" in claim and not rows else []),
            )
        )
    return result


def evidence_scope(ref, data):
    """Preserve the observation boundary on each version. Don't infer links from equal step IDs."""
    kind, _, name = ref.partition("/")
    run = name.partition("@")[0]
    if kind == "attempt":
        return dict(attempt=run, purpose=data.get("purpose"), candidate=data.get("candidate"))
    if kind == "settled":
        return dict(
            attempt=run,
            exit_codes={
                node: entry.get("exit_code")
                for node, entry in data.get("receipts", {}).items()
                if isinstance(entry, dict)
            },
        )
    if kind == "measurement":
        settings = data.get("settings") if isinstance(data.get("settings"), dict) else {}
        evidence = data.get("evidence") if isinstance(data.get("evidence"), dict) else {}
        return dict(
            attempt=data.get("attempt"),
            window=data.get("window"),
            total=settings.get("total"),
            reference=settings.get("reference"),
            log_span=evidence.get("log_span"),
        )
    if kind in ("question", "issue", "point", "evidence") and "scope" in data:
        return dict(declared_scope=data["scope"])
    return {}


def completed_runs(rows):
    """Index zero-exit submissions and direct links, not readiness or scientific merit."""
    heads = {r["ref"].partition("@")[0]: r for r in rows}
    current = {name: r["ref"] for name, r in heads.items()}
    measured, used = defaultdict(list), defaultdict(set)
    for row in heads.values():
        ref = row["ref"]
        if ref.startswith("measurement/"):
            name = row["data"].get("attempt")
            if isinstance(name, str):
                measured[name].append(row)
        elif ref.startswith(("delegation/", "point/", "evidence/", "issue/")):
            for source in inputs(row):
                used[source].add(ref)
    runs = {}
    for key, end in heads.items():
        if not key.startswith("settled/"):
            continue
        name = key.partition("/")[2]
        submission = heads.get("attempt/" + name)
        if not submission:
            continue
        data = submission["data"]
        expected = data.get("endpoints")
        receipts = end["data"].get("receipts")
        if not isinstance(expected, list) or not all(isinstance(n, str) for n in expected):
            continue
        if not isinstance(receipts, dict) or not receipts or set(receipts) != set(expected):
            continue
        codes = evidence_scope(end["ref"], end["data"])["exit_codes"]
        if len(codes) != len(receipts):
            continue
        if any(type(code) is not int or code != 0 for code in codes.values()):
            continue
        sources = [submission["ref"], end["ref"]]
        measurements = {}
        for record in measured[name]:
            ref, payload = record["ref"], record["data"]
            item = evidence_scope(ref, payload)
            item.update(
                status=payload.get("status"),
                workload_complete=payload.get("workload_complete"),
                log_endpoint=payload.get("settings", {}).get("endpoint"),
                changed_sources=source_changes(ref, inputs(record), current),
            )
            measurements[ref] = item
            sources.append(ref)
        direct = sorted(set().union(*(used[s] for s in sources)))
        runs[name] = dict(
            purpose=data.get("purpose", "training"),
            sources=sources,
            measurements=measurements,
            direct_refs=direct,
            delegated_roles={
                ref: heads[ref.partition("@")[0]]["data"].get("role")
                for ref in direct
                if ref.startswith("delegation/")
            },
        )
    return runs


def artifact_variants(rows):
    """Group differences in recorded manifests by exact candidate version."""
    manifests = defaultdict(dict)
    for row in rows:
        if not row["ref"].startswith("attempt/"):
            continue
        data = row["data"]
        ref, files = data.get("candidate"), data.get("artifacts", {})
        if isinstance(ref, str) and isinstance(files, dict):
            manifests[ref][row["ref"]] = files
    variants = defaultdict(dict)
    for ref, by_run in manifests.items():
        if len(by_run) < 2:
            continue
        paths = sorted({path for files in by_run.values() for path in files})
        for path in paths:
            digest = {run: files.get(path) for run, files in by_run.items()}
            first = next(iter(digest.values()))
            if any(value != first for value in digest.values()):
                variants[ref][path] = digest
    return variants


def measurement_links(rows, sources):
    """Current, visible registration facts only. Never infer arms from names or prose."""
    direct = {s for s in sources if s.startswith("measurement/")}
    cited = {s for s in sources if s.startswith("comparison/")}
    result = dict(direct_measurements=len(direct), cited_comparisons=sorted(cited))
    if not direct and not cited:
        return result
    by_ref = {r["ref"]: r for r in rows}
    index = board(rows)
    usable = {r["ref"] for r in index["measurement"] if not r.get("needs_recompute")}
    registered, covered = {}, set()
    for item in index["comparison"]:
        ref = item["ref"]
        sources_used = {s for s in item["sources"] if s.startswith("measurement/")}
        if item.get("needs_recompute") or not sources_used or not sources_used <= usable:
            continue
        data = by_ref[ref]["data"]
        members = sources_used
        if data.get("control_request"):
            # An external numerical control is a dependency, not a performance arm.
            members = {key for group in data["groups"] for key, _ in group}
            if not members <= sources_used:
                continue
        if ref in cited or members & direct:
            registered[ref] = dict(
                cited=ref in cited,
                members=sorted(members),
                same_measurement_set=members == direct,
            )
            covered.update(members)
    submissions = {r["ref"].partition("@")[0]: r for r in rows if r["ref"].startswith("attempt/")}
    facts = []
    for ref in direct & usable:
        m = by_ref[ref]["data"]
        run = m.get("attempt")
        intent = submissions.get(f"attempt/{run}", {})
        request = intent.get("data", {})
        facts.append(
            dict(
                ref=ref,
                attempt=run,
                submitted_revision=intent.get("revision"),
                window=m.get("window"),
                value=m.get("value"),
                unit=m.get("unit"),
                candidate=request.get("candidate"),
                artifact_count=len(request.get("artifacts") or {}) if intent else None,
                failed_steps=m.get("failed_steps"),
                workload_complete=m.get("workload_complete"),
            )
        )
    result.update(
        ledger_only=True,
        submissions=sorted(facts, key=lambda x: (x["submitted_revision"] or 0, x["ref"])),
        registrations=registered,
        unavailable_or_stale=sorted((direct - usable) | (cited - registered.keys())),
        outside_registered_pairs=sorted((direct & usable) - covered),
        scope="仅核对本调查可见版本及提交顺序。配对成员相同也不验证笔记的分组、计算或因果解释。",
    )
    if len(direct & usable) >= 2:
        result["pair_check"] = (
            "按实际顺序指定 groups，用 measure(action='pairs', diagnostic_only=true) "
            "只读核对。以 measure(action='pairs', id=..., groups=...) 返回的 comparison 版本登记配对。"
        )
    return result


def board(rows):
    """Only show current objects. Preserve the tested version on every reverse edge."""
    heads = {r["ref"].split("@")[0]: r for r in sorted(rows, key=lambda r: r["revision"])}
    current = {name: row["ref"] for name, row in heads.items()}
    variants = artifact_variants(heads.values())
    downstream = defaultdict(list)
    measurements = defaultdict(list)
    for row in heads.values():
        for source in inputs(row):
            downstream[source].append(row["ref"])
        if row["ref"].startswith("measurement/"):
            attempt = row["data"].get("attempt")
            if isinstance(attempt, str):
                measurements[attempt].append(row["ref"])
    result = {k: [] for k in GROUPS}
    changes = defaultdict(dict)
    for name, row in heads.items():
        kind, key = name.split("/", 1)
        if kind not in result:
            continue
        data, ref = row["data"], row["ref"]
        item = {k: data[k] for k in FIELDS if k in data}
        if kind in ("question", "issue"):
            item.update({k: data[k] for k in QUESTION_FIELDS if k in data})
        if kind in ("question", "issue", "point", "evidence"):
            item.update(evidence_scope(ref, data))
        if kind in ("worker", "evidence", "profile"):
            for field in ("output", "report", "file"):
                if isinstance(data.get(field), str):
                    item[field] = data[field]
        if kind == "worker":
            delegation = heads.get("delegation/" + key)
            if delegation and delegation["ref"] == _worker_contract(row):
                info = delegation["data"]
                item.update({k: info[k] for k in ("role", "issue") if k in info})
        if kind == "candidate" and ref in variants:
            item["artifact_variants"] = variants[ref]
        item.update(ref=ref, sources=inputs(row), used_by=downstream[ref])
        unlinked = [s for s in nested_sources(data) if s not in item["sources"]]
        if unlinked:
            item["unlinked_sources"] = unlinked
        previous = [s for s in item["sources"] if s.partition("@")[0] == name and s != ref]
        if previous:
            item["prior_versions"] = previous
        changed = source_changes(ref, item["sources"], current)
        if isinstance(data.get("parent"), str):
            changed.pop(data["parent"], None)
        if changed:
            item["older_inputs"] = list(changed)
            changes[ref] = changed
            if kind in ("measurement", "comparison", "report"):
                item["needs_recompute"] = True
        if kind == "report" and any(
            v["revision"] > row["revision"]
            for k, v in heads.items()
            if k.startswith(("attempt/", "measurement/", "settled/", "comparison/"))
        ):
            item["needs_recompute"] = True
        if kind == "attempt":
            if isinstance(data.get("candidate"), str) and data["candidate"] in variants:
                item["variant_paths"] = list(variants[data["candidate"]])
            item["bound_predictions"] = [s for s in item["sources"] if s.startswith("prediction/")]
            proc = heads.get("process/" + key, {}).get("data", {})
            settled = heads.get("settled/" + key, {}).get("data", {})
            item["status"] = proc.get("status", "intent")
            if settled:
                item["exits"] = {n: v["exit_code"] for n, v in settled["receipts"].items()}
                item["status"] = "failed" if any(item["exits"].values()) else "settled"
            if key in measurements:
                item["measurements"] = measurements[key]
                if len(measurements[key]) == 1:
                    item["measurement"] = measurements[key][0]
        result[kind].append(item)
    # Surface indirect changes without reinterpreting a historical attempt or
    # converting an upstream hypothesis change into a measurement failure.
    pending = list(changes)
    while pending:
        source = pending.pop()
        for target in downstream[source]:
            # A correction can cite the review of its own superseded version.
            # Do not propagate this historical edge back to the correction.
            inherited = {old: new for old, new in changes[source].items() if new != target}
            if not inherited:
                continue
            size = len(changes[target])
            changes[target].update(inherited)
            if size != len(changes[target]):
                pending.append(target)
    for group in result.values():
        for item in group:
            if item["ref"] in changes:
                item["upstream_changes"] = changes[item["ref"]]
    stale = {r["ref"] for r in result["measurement"] if r.get("needs_recompute")}
    for item in result["comparison"]:
        if stale.intersection(item["sources"]):
            item["needs_recompute"] = True
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["board", "validate"])
    args = parser.parse_args()
    obj = json.load(sys.stdin)
    print(
        json.dumps(board(obj) if args.action == "board" else references(obj["kind"], obj["data"]))
    )
