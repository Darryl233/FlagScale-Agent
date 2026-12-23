"""Match point-to-point transfers using explicit message identity and global endpoints."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def extract(events):
    messages = defaultdict(list)
    links, gaps = [], []
    for event in events:
        meta = event.get("evidence", {}).get("pipeline")
        if meta is None:
            continue
        src, dst = meta.get("src"), meta.get("dst")
        side = meta.get("side")
        key = (
            event.get("run"),
            event["step"],
            meta.get("group"),
            src,
            dst,
            meta.get("microbatch"),
            meta.get("direction"),
            meta.get("message"),
        )
        if any(v in (None, "", "unassigned") for v in key) or side not in ("send", "recv"):
            gaps.append(dict(event=event["id"], reason="missing_message_identity"))
            continue
        if (
            type(src) is not int
            or type(dst) is not int
            or src == dst
            or min(src, dst) < 0
            or event["rank"] != (src if side == "send" else dst)
        ):
            gaps.append(dict(event=event["id"], reason="wrong_pipeline_endpoint"))
            continue
        messages[tuple(map(str, key))].append((event, meta))
    for key, rows in messages.items():
        by_side = {m["side"]: (e, m) for e, m in rows}
        if len(rows) != 2 or len(by_side) != 2:
            gaps.append(
                dict(
                    reason="unmatched_or_duplicate_transfer",
                    message=key,
                    events=[e["id"] for e, m in rows],
                )
            )
            continue
        send, left = by_side["send"]
        recv, right = by_side["recv"]
        if any(
            k in left and k in right and left[k] != right[k] for k in ("bytes", "dtype", "shape")
        ):
            gaps.append(dict(reason="payload_mismatch", message=key))
            continue
        links.append(
            dict(
                src=send["id"],
                dst=recv["id"],
                kind="pipeline",
                boundary="start_finish",
                message=key,
            )
        )
    return links, gaps


def select_shard(path):
    """Drop unrelated events before merging different ranks in memory."""
    raw = path.read_bytes()
    rows = json.loads(raw)
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("empty or duplicate events")
    selected = [r for r in rows if r.get("evidence", {}).get("pipeline") is not None]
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
                    source="pipeline",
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
