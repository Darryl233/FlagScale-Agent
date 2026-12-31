"""Read-only event, aggregate, dependency and evidence queries for a compact profile graph."""

import argparse
import json
import mmap
import sqlite3
import struct
from bisect import bisect_right
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, closing
from functools import lru_cache
from pathlib import Path

MODEL_FIELDS = ("phase", "microbatch")
FIELDS = (
    "rank",
    "scope",
    "device",
    "stream",
    "category",
    "name",
    "layer",
    *MODEL_FIELDS,
    "comm_group",
    "op",
    "seq",
)
TIMING = struct.Struct("<QQQQ")
INDEX = struct.Struct("<I")
MISSING = 2**64 - 1


def _membership(ranks):
    if (
        not isinstance(ranks, list)
        or not ranks
        or any(type(rank) is not int or rank < 0 for rank in ranks)
        or len(set(ranks)) != len(ranks)
    ):
        raise ValueError("ranks must list the distinct global ranks of this collective")
    return sorted(ranks)


def _declared_members(rows, members):
    """Only accept explicit memberships. A page's observed ranks are not an inventory."""
    agreed = _membership(members) if members is not None else None
    explicit = 0
    for row in rows:
        detail = row.get("detail")
        comms = detail.get("comms") if isinstance(detail, dict) else None
        if not isinstance(comms, dict):
            continue
        for key, column in (("group", "comm_group"), ("seq", "seq"), ("op", "op")):
            if comms.get(key) is not None and str(comms[key]) != str(row[column]):
                raise ValueError("event fields disagree with collective metadata")
        if comms.get("members") is None:
            continue
        declared = _membership(comms["members"])
        if agreed is not None and agreed != declared:
            raise ValueError("conflicting collective member lists")
        agreed = declared
        explicit += 1
    if agreed is None:
        raise ValueError("supply ranks or an events response with explicit detail.comms.members")
    return agreed, explicit


def collective(page, members=None, *, event=None):
    """Compress one operation. A selected event fixes the group, sequence and operation."""
    if not isinstance(page, dict) or any(
        type(page.get(k)) not in (int, str) or not str(page[k]).strip()
        for k in ("graph_id", "run", "step")
    ):
        raise ValueError("expected a single profile events response with graph_id, run and step")
    rows = page.get("rows")
    if not isinstance(rows, list) or not rows or page.get("returned") != len(rows):
        raise ValueError("expected nonempty events rows and matching returned count")
    keys = ("comm_group", "seq", "op")
    if event is not None:
        if (
            not isinstance(event, str)
            or not event
            or not all(isinstance(row, dict) for row in rows)
        ):
            raise ValueError("select a unique event ID from the supplied events page")
        selected = [row for row in rows if row.get("id") == event]
        if len(selected) != 1:
            raise ValueError("select a unique event ID from the supplied events page")
        rows = [row for row in rows if all(row.get(k) == selected[0].get(k) for k in keys)]
    for row in rows:
        if (
            not isinstance(row, dict)
            or any(type(row.get(k)) is not int for k in ("rank", "idx", "start_ns", "duration_ns"))
            or min(row["rank"], row["idx"], row["duration_ns"]) < 0
            or any(type(row.get(k)) not in (int, str) or not str(row[k]).strip() for k in keys)
        ):
            raise ValueError("expected rank, idx, comm_group, seq, op and integer device times")
    identity = {k: rows[0][k] for k in keys}
    if any(row[k] != v for row in rows for k, v in identity.items()):
        raise ValueError("query one comm_group, seq and op at a time")
    members, explicit = _declared_members(rows, members)
    counts = Counter(row["rank"] for row in rows)
    result = dict(
        **{k: page[k] for k in ("graph_id", "run", "step")},
        **identity,
        ranks=members,
        member_declarations=explicit,
        excluded_rows=page["returned"] - len(rows),
        included_ranks=sorted(counts),
        missing=sorted(set(members) - counts.keys()),
        unexpected=sorted(counts.keys() - set(members)),
        repeated=sorted(rank for rank, n in counts.items() if n != 1),
        duplicate_idx=len({row["idx"] for row in rows}) != len(rows),
        clock_alignment="unverified",
    )
    if event is not None:
        result["event"] = event
    if any(result[k] for k in ("missing", "unexpected", "repeated", "duplicate_idx")):
        result["query"] = dict(view="events", filters=dict(**identity, limit=len(members) + 1))
        return result
    ordered = sorted(rows, key=lambda x: (x["start_ns"], x["rank"]))
    first, last = ordered[0], ordered[-1]
    result["raw_start_span_ns"] = last["start_ns"] - first["start_ns"]
    ends = [row["start_ns"] + row["duration_ns"] for row in rows]
    result["raw_end_span_ns"] = max(ends) - min(ends)
    for key, row in (("first", first), ("last", last)):
        result[key] = {k: row[k] for k in ("rank", "idx", "start_ns", "duration_ns")}
    return result


def model_labels(detail):
    """Use only this event's explicit, consistent labels, including microbatch zero."""
    evidence = detail.get("evidence") or {}
    labels, conflicts = {}, []
    for key in MODEL_FIELDS:
        values = [
            source[key]
            for source in (evidence, detail, evidence.get("pipeline"))
            if isinstance(source, dict) and source.get(key) not in (None, "")
        ]
        if not values:
            continue
        if any(type(v) not in (str, int) for v in values) or len(set(map(str, values))) > 1:
            conflicts.append(key)
        else:
            labels[key] = values[0]
    return labels, conflicts


@lru_cache(maxsize=1)
def query_labels(raw):
    # SQLite may ask for both fields on the same row. Keep older graphs readable
    # without rebuilding or decoding unrelated event payloads.
    if not raw or ('"phase"' not in raw and '"microbatch"' not in raw):
        return {}
    labels, _ = model_labels(json.loads(raw))
    return {key: str(value) for key, value in labels.items()}


def database(stack, folder, slot):
    uri = (folder / f"{slot}.sqlite").resolve(strict=True).as_uri() + "?mode=ro&immutable=1"
    db = stack.enter_context(closing(sqlite3.connect(uri, uri=True)))
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA temp_store=MEMORY")
    return db


def window(items, args):
    end = None if args.all else args.offset + args.limit
    return items[args.offset : end]


def owner(metadata, key):
    if len(metadata["shards"]) == 1:
        return metadata["shards"][0]
    scope = key.rpartition(":")[0]
    for shard in metadata["shards"]:
        if scope == shard["scope"]:
            return shard
    raise ValueError(f"unknown event scope for {key}")


def links(args, meta):
    """Traverse the caller's requested directions, preserving evidence and boundary types."""
    with ExitStack() as stack:
        opened = {}

        def db(slot):
            if slot not in opened:
                opened[slot] = database(stack, args.graph, slot)
            return opened[slot]

        todo = deque((key, 0) for key in args.event)
        seen = set(args.event)
        visited = set()
        results = []
        for key in args.event:
            index = db(owner(meta, key)["slot"])
            if not index.execute("SELECT 1 FROM events WHERE id=?", (key,)).fetchone():
                raise ValueError(f"unknown event {key}")
        while todo:
            key, level = todo.popleft()
            if level >= args.depth:
                continue
            for slot in (owner(meta, key)["slot"], "shared"):
                for direction, col, other in [("up", "dst", "src"), ("down", "src", "dst")]:
                    if args.direction not in ("both", direction):
                        continue
                    for row in db(slot).execute(
                        f"SELECT rowid,* FROM links WHERE {col}=? ORDER BY rowid", (key,)
                    ):
                        if args.kind and row["kind"] not in args.kind:
                            continue
                        token = (slot, row["rowid"])
                        if token in visited:
                            continue
                        visited.add(token)
                        if row[other] not in seen:
                            seen.add(row[other])
                            todo.append((row[other], level + 1))
                        if len(visited) <= args.offset:
                            continue
                        item = dict(row)
                        del item["rowid"]
                        item["depth"] = level + 1
                        item["detail"] = json.loads(item["detail"]) if item["detail"] else None
                        results.append(item)
                        if not args.all and len(results) >= args.limit:
                            return results
        return results


def gaps(args, meta):
    results = []
    skip = args.offset
    slots = [
        (s["slot"], s["rank"]) for s in meta["shards"] if not args.rank or s["rank"] in args.rank
    ]
    if not args.rank:
        slots.append(("shared", None))
    with ExitStack() as stack:
        for slot, rank in slots:
            db = database(stack, args.graph, slot)
            where = []
            params = []
            if args.reason is not None:
                where.append("reason=?")
                params.append(args.reason)
            if args.event is not None:
                # Shared collective and pipeline reports retain all involved IDs in events.
                where.append(
                    "(event=? OR EXISTS (SELECT 1 FROM json_each(gaps.detail, '$.events') WHERE value=?))"
                )
                params.extend([args.event, args.event])
            sql = "SELECT * FROM gaps" + (" WHERE " + " AND ".join(where) if where else "")
            for row in db.execute(sql + " ORDER BY rowid", params):
                if skip:
                    skip -= 1
                    continue
                results.append(
                    dict(
                        slot=slot,
                        rank=rank,
                        event=row["event"],
                        reason=row["reason"],
                        detail=json.loads(row["detail"]) if row["detail"] else None,
                    )
                )
                if not args.all and len(results) >= args.limit:
                    return results
    return results


def attach_times(stack, db, folder, shard, on_path):
    offset = shard["offset"]
    if folder:
        fp = stack.enter_context((folder / "timing.bin").open("rb"))
        buf = stack.enter_context(mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ))

        def timing(i, field):
            value = TIMING.unpack_from(buf, (offset + i) * TIMING.size)[field]
            return None if value == MISSING else value

        db.create_function("timing", 2, timing, deterministic=True)
    if not on_path:
        return ""
    db.execute("CREATE TEMP TABLE chosen(i INTEGER PRIMARY KEY, position INTEGER)")
    with (folder / "path.bin").open("rb") as path:
        high = offset + shard["events"]
        db.executemany(
            "INSERT INTO chosen VALUES(?,?)",
            (
                (key - offset, pos)
                for pos, (key,) in enumerate(INDEX.iter_unpack(path.read()))
                if offset <= key < high
            ),
        )
    return "chosen CROSS JOIN "


def scan(job):
    args, shard = job
    with ExitStack() as stack:
        db = database(stack, args.graph, shard["slot"])
        join = attach_times(stack, db, args.replay, shard, args.path)
        db.create_function(
            "model_label", 2, lambda raw, k: query_labels(raw).get(k), deterministic=True
        )
        where = ["e.i=chosen.i"] if args.path else []
        values = []
        names = {
            "rank": str(shard["rank"]),
            "scope": "(SELECT value FROM context)",
            "name": "s.name",
            "idx": f"{shard['offset']}+e.i",
            "position": "chosen.position" if args.path else "NULL",
            "cost_ns": "e.duration_ns",
        }
        db.execute("CREATE TEMP TABLE context(value TEXT)")
        db.execute("INSERT INTO context VALUES(?)", (shard["scope"],))
        for num, key in enumerate(("replay_start_ns", "finish_ns", "slack_ns", "cost_ns")):
            if args.replay:
                names[key] = f"timing(e.i,{num})"

        def col(key):
            if key in MODEL_FIELDS:
                return f"model_label(e.detail,'{key}')"
            return names.get(key, "e." + key)

        for key in (
            "device",
            "stream",
            "category",
            "layer",
            *MODEL_FIELDS,
            "comm_group",
            "op",
            "seq",
            "event",
            "idx",
        ):
            selected = getattr(args, key)
            if not selected:
                continue
            expr = col("id" if key == "event" else key)
            if key == "idx":
                expr = "e.i"
                selected = [v - shard["offset"] for v in selected]
            where.append(expr + " IN (" + ",".join("?" for _ in selected) + ")")
            values.extend(selected)
        if args.name is not None:
            where.append("e.sid IN (SELECT sid FROM symbols WHERE instr(name,?)>0)")
            values.append(args.name)
        if args.active:
            where.append("e.active=1")
        for flag, expr in [
            (args.start_ns, "e.start_ns+e.duration_ns>?"),
            (args.end_ns, "e.start_ns<?"),
            (args.replay_start_ns, "timing(e.i,1)>?"),
            (args.replay_end_ns, "timing(e.i,0)<?"),
            (args.max_slack_ns, "timing(e.i,2)<=?"),
        ]:
            if flag is not None:
                where.append(expr)
                values.append(flag)
        keys = (
            args.by
            if args.view == "group"
            else [
                "idx",
                "id",
                "rank",
                "scope",
                "device",
                "stream",
                "category",
                "name",
                "layer",
                "comm_group",
                "op",
                "seq",
                "start_ns",
                "duration_ns",
                "active",
                "detail",
            ]
        )
        if args.view == "events":
            if args.path:
                keys.append("position")
            if args.replay:
                keys.extend(["replay_start_ns", "finish_ns", "slack_ns", "cost_ns"])
        columns = [f'{col(k)} AS "{k}"' for k in keys]
        if args.view == "group":
            cost = col("cost_ns")
            columns.extend(
                [
                    "COUNT(*) AS count",
                    f"SUM({cost}) AS sum_ns",
                    f"MIN({cost}) AS min_ns",
                    f"MAX({cost}) AS max_ns",
                ]
            )
        sql = "SELECT " + ",".join(columns) + " FROM " + join + "events e"
        if "name" in keys:
            sql += " JOIN symbols s ON s.sid=e.sid"
        if where:
            sql += " WHERE " + " AND ".join(where)
        if args.view == "group":
            sql += " GROUP BY " + ",".join(str(i + 1) for i in range(len(keys)))
        else:
            order = "DESC" if args.desc else "ASC"
            sql += (
                f" ORDER BY e.i {order}"
                if args.sort == "idx"
                else f' ORDER BY "{args.sort}" {order},e.i {order}'
            )
            if not args.all:
                sql += " LIMIT ?"
                values.append(args.offset + args.limit)
        result = [dict(row) for row in db.execute(sql, values)]
        if args.view == "events":
            for item in result:
                if item["detail"]:
                    item["detail"] = json.loads(item["detail"])
                labels, conflicts = model_labels(item["detail"] or {})
                for key in MODEL_FIELDS:
                    item[key] = str(labels[key]) if key in labels else None
                if conflicts:
                    item["conflicting"] = conflicts
        return result


def query_rows(args, meta):
    if not args.replay and (
        args.path
        or any(v is not None for v in (args.max_slack_ns, args.replay_start_ns, args.replay_end_ns))
    ):
        raise ValueError("replay filters require --replay")
    if args.sort in ("finish_ns", "slack_ns", "cost_ns", "replay_start_ns") and not args.replay:
        raise ValueError("replay ordering requires --replay")
    if args.sort == "position" and not args.path:
        raise ValueError("position requires --path")
    if args.view == "group" and (not args.by or len(set(args.by)) != len(args.by)):
        raise ValueError("choose distinct --by columns")
    if args.view == "group" and args.sort in FIELDS and args.sort not in args.by:
        raise ValueError("group sort must be an aggregate or grouped column")
    for a, b in ((args.start_ns, args.end_ns), (args.replay_start_ns, args.replay_end_ns)):
        if a is not None and b is not None and a >= b:
            raise ValueError("empty time window")
    shards = [s for s in meta["shards"] if not args.rank or s["rank"] in args.rank]
    if args.scope:
        shards = [s for s in shards if s["scope"] in args.scope]
    if args.event:
        slots = {owner(meta, k)["slot"] for k in args.event}
        shards = [s for s in shards if s["slot"] in slots]
    if args.idx:
        shards = [
            s for s in shards if any(s["offset"] <= k < s["offset"] + s["events"] for k in args.idx)
        ]
    jobs = [(args, s) for s in shards]
    if args.workers == 1 or len(jobs) < 2:
        rows = [r for job in jobs for r in scan(job)]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = [r for part in pool.map(scan, jobs) for r in part]
    if args.view == "group":
        merged = {}
        for r in rows:
            key = tuple(r[k] for k in args.by)
            if key not in merged:
                merged[key] = r
                continue
            entry = merged[key]
            for field in ("count", "sum_ns"):
                entry[field] += r[field]
            entry["min_ns"] = min(entry["min_ns"], r["min_ns"])
            entry["max_ns"] = max(entry["max_ns"], r["max_ns"])
        rows = list(merged.values())

    def order(row):
        keys = [args.sort] + (args.by if args.view == "group" else ["idx"])
        return tuple((row[k] is not None, row[k]) for k in keys)

    rows.sort(key=order, reverse=args.desc)
    return window(rows, args)


def path_sample(args, meta):
    """One adjacent rank transition from the replay, plus a directly verifiable witness.

    The replay saves work indices, not the tie-breaking choices for zero-cost arcs.
    Never fill missing dependencies by timestamp proximity.
    """
    shards = meta["shards"]
    offsets = [s["offset"] for s in shards]
    sample = dict(
        scope="One model path sample. Links are a possible graph witness, not measured waiting.",
        step=meta["step"],
        counterfactual=bool(meta["replay"].get("cost_ns")),
        work=[],
        links=[],
        events={},
    )
    # Bound memory even for large traces. No transition means just one work sample.
    selection = []
    with (args.replay / "path.bin").open("rb") as f:
        previous = None
        for chunk in iter(lambda: f.read(65536), b""):
            for (idx,) in INDEX.iter_unpack(chunk):
                if idx >= meta["events"]:
                    raise ValueError("invalid replay event index")
                shard = shards[bisect_right(offsets, idx) - 1]
                if previous is None:
                    selection = [(shard, idx)]
                elif previous[0]["rank"] != shard["rank"]:
                    selection = [previous, (shard, idx)]
                    break
                previous = shard, idx
            if len(selection) == 2 or len(meta["ranks"]) == 1:
                break
    with ExitStack() as stack:
        timing = stack.enter_context((args.replay / "timing.bin").open("rb"))
        dbs = {s["slot"]: database(stack, args.graph, s["slot"]) for s, _ in selection}

        def read_event(shard, col, key):
            row = (
                dbs[shard["slot"]]
                .execute(
                    f"SELECT e.*,s.name FROM events e JOIN symbols s ON e.sid=s.sid WHERE e.{col}=?",
                    (key,),
                )
                .fetchone()
            )
            if not row:
                raise ValueError("missing replay event")
            idx = shard["offset"] + row["i"]
            timing.seek(idx * TIMING.size)
            start, end, _, cost = TIMING.unpack(timing.read(TIMING.size))
            item = dict(
                idx=idx,
                rank=shard["rank"],
                category=row["category"],
                replay_start_ns=start,
                replay_finish_ns=end,
                replay_cost_ns=cost,
            )
            raw = json.loads(row["detail"]) if row["detail"] else {}
            labels, conflicts = model_labels(raw)
            labels["layer"] = row["layer"]
            if conflicts:
                item["conflicting"] = conflicts
            if row["category"] in ("kernel", "gpu_kernel", "Kernel"):
                labels["kernel"] = row["name"]
            for k in ("kernel", "layer", "phase", "microbatch"):
                v = labels.get(k)
                if v in (None, ""):
                    item.setdefault("missing", []).append(k)
                else:
                    item[k] = v if len(str(v)) <= 96 else str(v)[:95] + "…"
            return row["id"], item

        for shard, idx in selection:
            key, item = read_event(shard, "i", idx - shard["offset"])
            sample["work"].append(key)
            sample["events"][key] = item
        if len(selection) < 2:
            sample["connection"] = "no_rank_transition_in_work_list"
            return sample
        left, right = sample["work"]
        milestone = sample["events"][left]["replay_finish_ns"]
        if milestone != sample["events"][right]["replay_start_ns"]:
            raise ValueError("inconsistent adjacent work timings")
        a, b = (s for s, _ in selection)
        shared = database(stack, args.graph, "shared")
        sql = "SELECT src,dst,kind,boundary FROM links WHERE "

        # A short connector can be direct, or have a local finish->start
        # edge on either side (e.g. producer -> collective -> consumer).
        def neighbors(shard, key, col, other, boundary):
            found = {(key, boundary): None}
            for row in dbs[shard["slot"]].execute(
                sql + col + "=? AND boundary='finish_start' ORDER BY rowid", (key,)
            ):
                found[(row[other], "start" if col == "src" else "finish")] = dict(row)
            return found

        outgoing = neighbors(a, left, "src", "dst", "finish")
        incoming = neighbors(b, right, "dst", "src", "start")
        for (key, boundary), before in outgoing.items():
            for edge in shared.execute(sql + "src=? ORDER BY rowid", (key,)):
                x, y = edge["boundary"].split("_")
                dst = edge["dst"]
                if x != boundary or (dst, y) not in incoming:
                    continue
                _, src_event = read_event(a, "id", key)
                _, dst_event = read_event(b, "id", dst)
                if (
                    src_event[f"replay_{x}_ns"] != milestone
                    or dst_event[f"replay_{y}_ns"] != milestone
                ):
                    continue
                sample["events"].update({key: src_event, dst: dst_event})
                sample["links"] = [link for link in (before, dict(edge), incoming[dst, y]) if link]
                sample["connection"] = "matching_boundaries"
                return sample
        sample["connection"] = "no_short_witness"
        return sample


def query(args):
    meta = json.loads((args.graph / "manifest.json").read_bytes())
    if meta["format"] != 1:
        raise ValueError("unknown graph format")
    if getattr(args, "replay", None):
        replay = json.loads((args.replay / "result.json").read_bytes())
        if (replay["graph_id"], replay["events"]) != (meta["graph_id"], meta["events"]):
            raise ValueError("replay belongs to a different graph")
        for name, length in (
            ("timing.bin", TIMING.size * meta["events"]),
            ("path.bin", INDEX.size * replay["path_events"]),
        ):
            if (args.replay / name).stat().st_size != length:
                raise ValueError("truncated replay")
        meta["replay"] = replay
    result = {k: meta[k] for k in ("graph_id", "run", "step")}
    if args.view == "overview":
        result.update(
            {
                k: meta[k]
                for k in ("ranks", "events", "included", "links", "gaps", "serial_launches")
            }
        )
        for key in ("rank_inventory_supplied", "included_ranks", "cross_rank_links"):
            if key in meta:
                result[key] = meta[key]
        if "replay" in meta:
            result["replay"] = meta["replay"]
            sample = path_sample(args, meta)
            # Long IDs must stay queryable. Use compact global indices instead of truncating IDs.
            if len(json.dumps(sample, ensure_ascii=False)) > 4096:
                sample = dict(
                    scope=sample["scope"],
                    connection="oversize_labels",
                    counterfactual=sample["counterfactual"],
                    work_idx=[sample["events"][k]["idx"] for k in sample["work"]],
                )
            result["path_sample"] = sample
        result["labeled_layers"] = sum(s["labeled_layers"] for s in meta["shards"])
        # Older graphs did not record categories. Unknown is different from zero.
        if all("category_counts" in s for s in meta["shards"]):
            counts = Counter()
            for shard in meta["shards"]:
                counts.update(shard["category_counts"])
            result["category_counts"] = dict(counts)
        result["reports_without_digest"] = sum(
            len(s["unbound"]) for s in [*meta["shards"], meta["shared"]]
        )
        result["reports_by_shard"] = dict(Counter(k for s in meta["shards"] for k in s["reports"]))
        result["shared_reports"] = list(meta["shared"]["reports"])
        return result
    if args.offset < 0 or (args.limit is not None and args.limit <= 0):
        raise ValueError("invalid page")
    if args.view == "links" and args.depth < 1:
        raise ValueError("positive depth required")
    rows = {"events": query_rows, "group": query_rows, "links": links, "gaps": gaps}[args.view](
        args, meta
    )
    result.update(offset=args.offset, returned=len(rows), rows=rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path)
    views = parser.add_subparsers(dest="view", required=True)
    views.add_parser("overview").add_argument("--replay", type=Path)
    for view in ("events", "group", "links", "gaps"):
        p = views.add_parser(view)
        page = p.add_mutually_exclusive_group(required=True)
        page.add_argument("--limit", type=int)
        page.add_argument("--all", action="store_true")
        p.add_argument("--offset", type=int, default=0)
        if view == "links":
            p.add_argument("--replay", type=Path)
            p.add_argument("--event", action="append", required=True)
            p.add_argument("--direction", choices=["up", "down", "both"], required=True)
            p.add_argument("--kind", action="append")
            p.add_argument("--depth", type=int, default=1)
            continue
        p.add_argument("--rank", type=int, action="append")
        if view == "gaps":
            p.add_argument("--event")
            p.add_argument("--reason")
            continue
        p.add_argument("--replay", type=Path)
        p.add_argument(
            "--path", action="store_true", help="Only work edges on the selected longest path"
        )
        p.add_argument("--active", action="store_true")
        p.add_argument("--workers", type=int, default=1)
        for key in (
            "scope",
            "device",
            "stream",
            "category",
            "layer",
            *MODEL_FIELDS,
            "comm-group",
            "op",
            "seq",
            "event",
        ):
            p.add_argument("--" + key, action="append")
        p.add_argument("--name", help="Literal substring of activity name")
        p.add_argument("--idx", action="append", type=int)
        for key in ("start-ns", "end-ns", "replay-start-ns", "replay-end-ns", "max-slack-ns"):
            p.add_argument("--" + key, type=int)
        p.add_argument("--desc", action="store_true")
        if view == "group":
            p.add_argument("--by", choices=FIELDS, nargs="+", required=True)
            p.add_argument(
                "--sort", choices=(*FIELDS, "count", "sum_ns", "min_ns", "max_ns"), default="sum_ns"
            )
        else:
            p.add_argument(
                "--sort",
                choices=[
                    "idx",
                    "position",
                    "duration_ns",
                    "start_ns",
                    "cost_ns",
                    "replay_start_ns",
                    "finish_ns",
                    "slack_ns",
                ],
                default="idx",
            )
    try:
        print(json.dumps(query(parser.parse_args()), allow_nan=False, ensure_ascii=False))
    except (OSError, ValueError, KeyError, TypeError, OverflowError, sqlite3.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
