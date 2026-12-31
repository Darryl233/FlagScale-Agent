"""Build a compact dependency graph and read-only query indexes from normalized shards."""

import argparse
import gc
import hashlib
import json
import shutil
import sqlite3
import sys
import tempfile
import uuid
from array import array
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing, contextmanager
from pathlib import Path

HOST = {
    "Trace",  # Kineto profiler envelope, not an operation.
    "cpu_op",
    "user_annotation",
    "gpu_user_annotation",
    "cuda_runtime",
    "cuda_driver",
    "hip_runtime",
    "hip_driver",
    "cuda_sync",
    "python_function",
}
BOUNDARIES = {
    "finish_start": (1, 0),
    "start_start": (0, 0),
    "start_finish": (0, 1),
    "finish_finish": (1, 1),
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def check(report, expected, unbound):
    if "inputs" not in report:
        require(
            unbound, "report has no input digests, verify provenance before using --allow-unbound"
        )
    else:
        require(Counter(report["inputs"]) == Counter(expected), "report input digests differ")


def packed(obj):
    return json.dumps(obj, separators=(",", ":"), allow_nan=False)


@contextmanager
def index(target):
    # Build on local scratch. Publish immutable files, never share SQLite writes over NFS.
    with tempfile.TemporaryDirectory() as temp:
        dbfile = Path(temp) / "index.sqlite"
        with closing(sqlite3.connect(dbfile)) as db, db:
            db.executescript("""
                PRAGMA journal_mode=OFF;
                PRAGMA synchronous=OFF;
                PRAGMA temp_store=MEMORY;
                CREATE TABLE links(src TEXT,dst TEXT,kind TEXT,boundary TEXT,detail TEXT);
                CREATE TABLE gaps(event TEXT,reason TEXT,detail TEXT);
            """)
            yield db
            db.executescript("""
                CREATE INDEX outgoing ON links(src);
                CREATE INDEX incoming ON links(dst);
                CREATE INDEX missing ON gaps(event);
            """)
        shutil.copyfile(dbfile, target)


class Edges:
    def __init__(self, db):
        self.db = db
        self.arcs = array("I")
        self.types = Counter()
        self.reasons = Counter()

    def add(self, src, dst, a, b, kind, boundary, detail=None):
        require(a != b, "self dependency")
        x, y = BOUNDARIES[boundary]
        self.arcs.extend((2 * a + x, 2 * b + y))
        self.types[kind] += 1
        self.db.execute(
            "INSERT INTO links VALUES(?,?,?,?,?)",
            (src, dst, kind, boundary, packed(detail) if detail else None),
        )

    def gap(self, reason, event=None, detail=None):
        self.reasons[reason] += 1
        self.db.execute(
            "INSERT INTO gaps VALUES(?,?,?)", (event, reason, packed(detail) if detail else None)
        )

    def report(self, report, lookup, observe=None):
        for gap in report["gaps"]:
            self.gap(gap["reason"], gap.get("event"), gap)
        for edge in report["links"]:
            src, dst = edge["src"], edge["dst"]
            a, b = lookup[src], lookup[dst]
            if observe is not None:
                observe(edge, a, b)
            self.add(src, dst, a, b, edge["kind"], edge["boundary"], edge)

    def save(self, path):
        with path.open("xb") as f:
            self.arcs.tofile(f)
        return dict(links=dict(self.types), gaps=dict(self.reasons), arcs=len(self.arcs) // 2)


def serial_edges(events, calls, edges):
    for group in calls.values():
        ordered = sorted(group, key=lambda i: events[i]["start_ns"])
        for a, b in zip(ordered, ordered[1:]):
            left, right = events[a], events[b]
            if left["start_ns"] + left["duration_ns"] <= right["start_ns"]:
                edges.add(left["id"], right["id"], a, b, "launch_thread", "finish_start")
            else:
                edges.gap("overlapping_host_calls", right["id"], {"previous": left["id"]})


def worker_init(external):
    global endpoints
    endpoints = external
    gc.disable()  # The parsed JSON trees are acyclic.


def shard(job):
    slot, paths, out, serial, unbound, multi = job
    rows, digest = read(paths[0])
    require(isinstance(rows, list) and rows, "empty or malformed shard")
    first = rows[0]
    ident = {k: first[k] for k in ("scope", "rank", "run", "step")}
    require(type(ident["rank"]) is int and ident["rank"] >= 0, "invalid rank")
    for key in ("run", "step", "scope"):
        value = ident[key]
        require(
            isinstance(value, str) and value.strip() and value != "unassigned", "missing " + key
        )
    prefix = ident["scope"] + ":"
    ids = {}
    active = bytearray(len(rows))
    shared = {}
    calls = defaultdict(set)
    sources = {}
    unchecked = []
    names = {}
    categories = Counter()
    with index(out / f"{slot}.sqlite") as db:
        edges = Edges(db)
        db.executescript("""
            CREATE TABLE symbols(sid INTEGER PRIMARY KEY,name TEXT);
            CREATE TABLE events(i INTEGER PRIMARY KEY,id TEXT UNIQUE,sid INTEGER,category TEXT,
                device TEXT,stream TEXT,layer TEXT,comm_group TEXT,op TEXT,seq TEXT,
                start_ns INTEGER,duration_ns INTEGER,detail TEXT,active INTEGER);
        """)
        for i, row in enumerate(rows):
            require(all(row[k] == v for k, v in ident.items()), "mixed run, step, rank or scope")
            key = row["id"]
            require(isinstance(key, str) and key and key not in ids, "empty or duplicate id")
            if multi:
                require(
                    key.rpartition(":")[0] + ":" == prefix and ":" in key,
                    "use scope:index ids for multiple shards",
                )
            ids[key] = i
            if key in endpoints:
                shared[key] = i
            start, ns = row["start_ns"], row["duration_ns"]
            require(type(start) is int and type(ns) is int and ns >= 0, "invalid time")
            require(
                not row.get("resources") and isinstance(row.get("after", []), list),
                "use explicit after edges",
            )
            if "ms" in row:
                require(row["ms"] == ns / 1e6, "inconsistent ms and duration_ns")
            if row.get("gap"):
                edges.gap(row["gap"], key)
            info = row.get("evidence", {})
            comm = info.get("collective") or info.get("pipeline") or {}
            layer = info.get("layer", row.get("layer"))
            category = row.get("category")
            categories[category or "<unlabeled>"] += 1
            active[i] = bool(category not in HOST or info or key in shared)
            name = row["name"]
            sid = names.setdefault(name, len(names))
            detail = {k: v for k, v in row.items() if k not in BASIC and v is not None}
            db.execute(
                "INSERT INTO events VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    i,
                    key,
                    sid,
                    category,
                    row.get("device"),
                    row.get("stream"),
                    layer,
                    comm.get("group"),
                    comm.get("op", comm.get("side")),
                    comm.get("seq"),
                    start,
                    ns,
                    packed(detail) if detail else None,
                    active[i],
                ),
            )
        db.executemany("INSERT INTO symbols VALUES(?,?)", ((v, k) for k, v in names.items()))

        def observe(edge, a, b):
            active[a] = active[b] = 1
            src, dst = rows[a], rows[b]
            x, y = BOUNDARIES[edge["boundary"]]
            if src["start_ns"] + x * src["duration_ns"] > dst["start_ns"] + y * dst["duration_ns"]:
                edges.gap("timestamp_contradiction", dst["id"], edge)
            if (
                serial
                and edge["kind"] == "launch"
                and src.get("pid") is not None
                and src.get("tid") is not None
            ):
                calls[src["pid"], src["tid"]].add(a)

        for path in paths[1:]:
            report, sha = read(path)
            check(report, [digest], unbound)
            name = report["source"]
            require(name not in sources, "duplicate local report")
            sources[name] = sha
            if "inputs" not in report:
                unchecked.append(name)
            edges.report(report, ids, observe)
            del report
        for b, row in enumerate(rows):
            for src in row.get("after", []):
                a = ids[src]
                observe({"kind": "after", "src": src, "boundary": "finish_start"}, a, b)
                edges.add(src, row["id"], a, b, "after", "finish_start")
        serial_edges(rows, calls, edges)
        db.executemany(
            "UPDATE events SET active=1 WHERE i=?",
            ((i,) for i, row in enumerate(rows) if active[i] and row.get("category") in HOST),
        )
        db.executescript("""
            CREATE INDEX chronology ON events(start_ns);
            CREATE INDEX communications ON events(comm_group,seq) WHERE comm_group IS NOT NULL;
            CREATE INDEX layers ON events(layer) WHERE layer IS NOT NULL;
            CREATE INDEX symbol ON events(sid);
        """)
        stats = edges.save(out / f"{slot}.edges")
    with (out / f"{slot}.ns").open("xb") as f:
        array("Q", (row["duration_ns"] if active[i] else 0 for i, row in enumerate(rows))).tofile(f)
    return dict(
        **ident,
        **stats,
        slot=slot,
        events=len(rows),
        included=sum(active),
        sha256=digest,
        reports=sources,
        unbound=unchecked,
        labeled_layers=db_layer_count(rows),
        category_counts=dict(categories),
    ), shared


BASIC = {
    "id",
    "run",
    "step",
    "scope",
    "rank",
    "name",
    "category",
    "device",
    "stream",
    "layer",
    "after",
    "ms",
    "start_ns",
    "duration_ns",
}


def db_layer_count(rows):
    return sum(r.get("evidence", {}).get("layer", r.get("layer")) is not None for r in rows)


def build(args):
    require(
        sys.byteorder == "little" and array("I").itemsize == 4 and array("Q").itemsize == 8,
        "requires little-endian uint32 and uint64",
    )
    out = args.output
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    shared = {}
    requested = set()
    unchecked = []
    for path in args.report:
        report, sha = read(path)
        name = report["source"]
        require(name not in shared, "duplicate shared report")
        shared[name] = sha
        if "inputs" not in report:
            unchecked.append(name)
        for link in report["links"]:
            requested.update((link["src"], link["dst"]))
        del report
    jobs = [
        (i, files, out, args.serial_launches, args.allow_unbound, len(args.shard) > 1)
        for i, files in enumerate(args.shard)
    ]
    entries = []
    lookup = {}
    offset = 0
    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=worker_init, initargs=(requested,)
    ) as pool:
        for info, local in pool.map(shard, jobs):
            info["offset"] = offset
            entries.append(info)
            lookup.update((key, v + offset) for key, v in local.items())
            offset += info["events"]
    require(len({s["scope"] for s in entries}) == len(entries), "duplicate scope")
    require(len({(s["run"], s["step"]) for s in entries}) == 1, "mixed runs or steps")
    require(offset * 2 < 2**32, "graph exceeds uint32 node format")
    require(any(e["included"] for e in entries), "no linked work")
    ranks = sorted({s["rank"] for s in entries})
    if args.ranks is not None:
        require(sorted(args.ranks) == ranks, "rank inventory mismatch")
    rank_by_scope = {s["scope"]: s["rank"] for s in entries}
    cross_rank_links = 0
    with index(out / "shared.sqlite") as db:
        edges = Edges(db)
        for path in args.report:
            report, sha = read(path)
            name = report["source"]
            require(sha == shared[name], "changed report")
            check(report, [e["sha256"] for e in entries], args.allow_unbound)
            if args.serial_launches and any(e["kind"] == "launch" for e in report["links"]):
                raise ValueError("pass launch evidence with each shard for --serial-launches")
            if len(ranks) > 1:
                # Shared reports can contain local edges too. Count actual rank crossings.
                cross_rank_links += sum(
                    rank_by_scope[edge["src"].rpartition(":")[0]]
                    != rank_by_scope[edge["dst"].rpartition(":")[0]]
                    for edge in report["links"]
                )
            edges.report(report, lookup)
            del report
        join = edges.save(out / "shared.edges")
    totals = {
        k: dict(sum((Counter(s[k]) for s in [*entries, join]), Counter()))
        for k in ("links", "gaps")
    }
    graph_id = uuid.uuid4().hex
    meta = dict(
        format=1,
        graph_id=graph_id,
        run=entries[0]["run"],
        step=entries[0]["step"],
        ranks=ranks,
        rank_inventory_supplied=args.ranks is not None,
        included_ranks=sorted({s["rank"] for s in entries if s["included"]}),
        cross_rank_links=cross_rank_links,
        events=offset,
        included=sum(s["included"] for s in entries),
        serial_launches=args.serial_launches,
        shards=entries,
        shared=dict(**join, reports=shared, unbound=unchecked),
        **totals,
    )
    layout = [f"TRSI1 {graph_id} {len(entries)} {join['arcs']}"]
    layout.extend(f"{s['events']} {s['arcs']}" for s in entries)
    (out / "layout").write_text("\n".join(layout) + "\n")
    (out / "manifest.json").write_text(packed(meta))
    return {k: v for k, v in meta.items() if k not in ("shards", "shared")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shard",
        action="append",
        type=Path,
        nargs="+",
        required=True,
        help="Normalized events then local reports, once per scope",
    )
    parser.add_argument(
        "--report",
        action="append",
        type=Path,
        default=[],
        help="Shared report over all input arrays",
    )
    parser.add_argument("--workers", type=int, help="Concurrent shard processes")
    parser.add_argument("--output", type=Path, required=True, help="New graph directory")
    parser.add_argument("--ranks", nargs="+", type=int)
    parser.add_argument(
        "--allow-unbound", action="store_true", help="Accept legacy reports without input digests"
    )
    parser.add_argument("--serial-launches", action="store_true")
    try:
        print(packed(build(parser.parse_args())))
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        OverflowError,
        sqlite3.Error,
    ) as exc:
        parser.error(str(exc))
