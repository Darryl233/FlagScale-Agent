"""Read-only event, aggregate, dependency and evidence queries for a compact profile graph."""

import argparse
import json
import mmap
import sqlite3
import struct
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, closing
from pathlib import Path

FIELDS = (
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
)
TIMING = struct.Struct("<QQQQ")
INDEX = struct.Struct("<I")
MISSING = 2**64 - 1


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
            for field in ("reason", "event"):
                value = getattr(args, field)
                if value is not None:
                    where.append(field + "=?")
                    params.append(value)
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
            return names.get(key, "e." + key)

        for key in (
            "device",
            "stream",
            "category",
            "layer",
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
        return result


def query_rows(args, meta):
    if args.replay:
        replay = meta["replay"]
        for name, length in (
            ("timing.bin", TIMING.size * meta["events"]),
            ("path.bin", INDEX.size * replay["path_events"]),
        ):
            if (args.replay / name).stat().st_size != length:
                raise ValueError("truncated replay")
    elif args.path or any(
        v is not None for v in (args.max_slack_ns, args.replay_start_ns, args.replay_end_ns)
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


def query(args):
    meta = json.loads((args.graph / "manifest.json").read_bytes())
    if meta["format"] != 1:
        raise ValueError("unknown graph format")
    if getattr(args, "replay", None):
        replay = json.loads((args.replay / "result.json").read_bytes())
        if (replay["graph_id"], replay["events"]) != (meta["graph_id"], meta["events"]):
            raise ValueError("replay belongs to a different graph")
        meta["replay"] = replay
    result = {k: meta[k] for k in ("graph_id", "run", "step")}
    if args.view == "overview":
        result.update(
            {
                k: meta[k]
                for k in ("ranks", "events", "included", "links", "gaps", "serial_launches")
            }
        )
        if "replay" in meta:
            result["replay"] = meta["replay"]
        result["labeled_layers"] = sum(s["labeled_layers"] for s in meta["shards"])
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
