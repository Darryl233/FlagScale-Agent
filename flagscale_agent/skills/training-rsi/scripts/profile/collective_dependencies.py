"""Join participating ranks by run, step, group and collective sequence. No clock alignment needed."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def extract(events):
    groups = defaultdict(list)
    links, gaps = [], []
    for event in events:
        info = event.get("evidence", {}).get("collective")
        if info is None:
            continue
        key = (event.get("run"), event["step"], info.get("group"), info.get("seq"))
        if any(x in (None, "", "unassigned") for x in key):
            gaps.append(dict(event=event["id"], reason="missing_collective_identity"))
            continue
        groups[tuple(map(str, key))].append((event, info))
    for key, rows in groups.items():
        members = rows[0][1].get("members")
        op = rows[0][1].get("op")
        ids = [row["id"] for row, _ in rows]

        def gap(reason, key=key, ids=ids, **fields):
            gaps.append(dict(group=key, events=ids, reason=reason, **fields))

        if (
            not isinstance(members, list)
            or not members
            or not all(type(r) is int and r >= 0 for r in members)
            or len(set(members)) != len(members)
        ):
            gap("missing_or_invalid_group_members")
            continue
        if (
            not isinstance(op, str)
            or not op
            or any(m.get("op") != op or m.get("members") != members for _, m in rows)
        ):
            gap("conflicting_collective_metadata")
            continue
        participants = {row["rank"]: row["id"] for row, _ in rows}
        if len(participants) != len(rows) or set(participants) != set(members):
            gap(
                "incomplete_or_duplicate_participants",
                missing=sorted(set(members) - participants.keys()),
            )
            continue
        # Only a data contribution creates a remote prerequisite. Sparse exchanges need
        # explicit source lists per receiver, e.g. from nonzero global-rank output splits.
        name = op.lower().replace("_", "").replace(" ", "")
        dense = name in {
            "allreduce",
            "allgather",
            "allgatherbase",
            "allgatherintotensor",
            "reducescatter",
            "reducescatterbase",
            "reducescattertensor",
            "barrier",
        }
        dependencies = []
        for event, info in rows:
            sources = info.get("sources", members if dense else None)
            if not isinstance(sources, list) or any(
                type(r) is not int or r not in participants for r in sources
            ):
                gap("contribution_ranks_required", op=op)
                break
            for rank in sorted(set(sources) - {event["rank"]}):
                # A peer must have entered before its contribution is available locally.
                # Its whole kernel duration is not serialized with the receiver's.
                dependencies.append(
                    dict(
                        src=participants[rank],
                        dst=event["id"],
                        kind="collective",
                        boundary="start_finish",
                        group=key,
                        op=op,
                    )
                )
        else:
            links.extend(dependencies)
    return links, gaps


def select_shard(path):
    """Drop unrelated events before merging different ranks in memory."""
    raw = path.read_bytes()
    rows = json.loads(raw)
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("empty or duplicate events")
    selected = [r for r in rows if r.get("evidence", {}).get("collective") is not None]
    return hashlib.sha256(raw).hexdigest(), selected


def partitions(files, workers):
    import gc
    from concurrent.futures import ProcessPoolExecutor

    gc.disable()
    events = []
    hashes = []
    with ProcessPoolExecutor(max_workers=workers, initializer=gc.disable) as pool:
        for digest, sub in pool.map(select_shard, files):
            hashes.append(digest)
            events.extend(sub)
    if len(set(hashes)) != len(files) or len({r["id"] for r in events}) != len(events):
        raise ValueError("duplicate shard or communication event")
    return hashes, events


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path, help="Normalized event arrays from one step")

    parser.add_argument(
        "--workers", type=int, help="Extract marked communication per shard before merging"
    )
    args = parser.parse_args()
    try:
        if args.workers is not None:
            hashes, events = partitions(args.files, args.workers)
        else:
            arrays = [file.read_bytes() for file in args.files]
            hashes = [hashlib.sha256(raw).hexdigest() for raw in arrays]
            events = [row for raw in arrays for row in json.loads(raw)]
            if not events or len({e["id"] for e in events}) != len(events):
                raise ValueError("empty or duplicate events")
        links, gaps = extract(events)
        print(
            json.dumps(
                dict(
                    source="collective",
                    inputs=hashes,
                    links=links,
                    gaps=gaps,
                ),
                allow_nan=False,
            )
        )
    except (
        AttributeError,
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        OverflowError,
    ) as exc:
        parser.error(str(exc))
