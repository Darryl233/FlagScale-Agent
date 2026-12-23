"""Match stream dependencies from explicit device markers and recorded Kineto wait evidence."""

import argparse
import hashlib
import json
from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path


def extract(events):
    records = defaultdict(list)
    waits = []
    runtimes = defaultdict(list)
    streams = defaultdict(list)
    syncs = []
    links, gaps = [], []

    def local(e):
        return e.get("run"), e["rank"], e["scope"], e["step"]

    def stream_key(e, stream):
        return local(e), e.get("context"), e.get("device"), stream

    for event in events:
        meta = event.get("evidence", {})
        for tag in ("record", "wait"):
            if tag in meta:
                token = meta[tag]
                if not isinstance(token, str) or not token.strip():
                    raise ValueError("marker must identify a specific record generation")
                key = local(event), event.get("device"), event.get("context"), token
                if tag == "record":
                    records[key].append(event["id"])
                else:
                    waits.append((key, event["id"]))
        category = event.get("category")
        if category in ("cuda_runtime", "cuda_driver", "hip_runtime", "hip_driver"):
            if event.get("correlation") not in (None, "0", "-1"):
                runtimes[local(event), event["correlation"]].append(event)
        elif category == "cuda_sync" and (
            "record_correlation" in event or "wait" in event["name"].lower()
        ):
            syncs.append(event)
        elif category in ("kernel", "gpu_kernel", "gpu_memcpy", "gpu_memset", "Kernel"):
            streams[stream_key(event, event.get("stream"))].append(event)

    for key, dest in waits:
        if len(records[key]) == 1:
            links.append(
                dict(
                    src=records[key][0],
                    dst=dest,
                    kind="stream_wait",
                    boundary="finish_start",
                    token=key[-1],
                )
            )
        else:
            gaps.append(dict(event=dest, reason="missing_or_ambiguous_record", token=key[-1]))

    # A host record call orders prior submissions, even if their device work finishes later.
    # Match the last ordered submission on the source stream, not the nearest GPU timestamp.
    def runtime(e, corr):
        matches = runtimes[local(e), corr]
        return matches[0] if len(matches) == 1 else None

    indices = {}
    for key, rows in streams.items():
        rows.sort(key=lambda x: x["start_ns"])
        indices[key] = [r["start_ns"] for r in rows]
    submissions = {}

    def source_before(key, record):
        if key not in submissions:
            launches = [runtime(row, row.get("correlation")) for row in streams[key]]
            # Unknown, overlapping, or reordered submissions leave the order ambiguous.
            if (
                not all(launches)
                or len({r["pid"] for r in launches}) != 1
                or any(
                    a["start_ns"] + a["duration_ns"] > b["start_ns"]
                    for a, b in zip(launches, launches[1:])
                )
            ):
                submissions[key] = None
            else:
                submissions[key] = (launches, [r["start_ns"] + r["duration_ns"] for r in launches])
        if submissions[key] is None:
            return None
        launches, ends = submissions[key]
        pos = bisect_right(ends, record["start_ns"])
        if not pos or launches[0]["pid"] != record["pid"]:
            return None
        if (
            pos < len(launches)
            and launches[pos]["start_ns"] < record["start_ns"] + record["duration_ns"]
        ):
            return None
        return streams[key][pos - 1]

    for wait in syncs:
        corr = wait.get("record_correlation")
        origin = runtime(wait, corr)
        stream = wait.get("record_stream")
        dest = stream_key(wait, wait.get("stream"))
        source = stream_key(wait, stream)

        def gap(reason, wait=wait):
            gaps.append(dict(event=wait["id"], reason=reason))

        if (
            not origin
            or "EventRecord" not in origin["name"]
            or None in (stream, wait.get("stream"), wait.get("device"))
        ):
            gap("incomplete_wait_record")
            continue
        if source not in streams or dest not in streams:
            gap("missing_device_stream")
            continue
        end = wait["start_ns"] + wait["duration_ns"]
        j = bisect_left(indices[dest], end)
        if j == len(streams[dest]):
            gap("missing_wait_consumer")
            continue
        producer = source_before(source, origin)
        consumer = streams[dest][j]
        if not producer or producer["start_ns"] + producer["duration_ns"] > consumer["start_ns"]:
            gap("ambiguous_record_producer")
            continue
        links.append(
            dict(
                src=producer["id"],
                dst=consumer["id"],
                kind="stream_wait",
                boundary="finish_start",
                record=origin["id"],
                wait=wait["id"],
            )
        )
    return links, gaps


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path, help="Normalized event arrays from one step")

    args = parser.parse_args()
    try:
        arrays = [file.read_bytes() for file in args.files]
        events = [row for raw in arrays for row in json.loads(raw)]
        if not events or len({e["id"] for e in events}) != len(events):
            raise ValueError("empty or duplicate events")
        links, gaps = extract(events)
        print(
            json.dumps(
                dict(
                    source="stream",
                    inputs=[hashlib.sha256(raw).hexdigest() for raw in arrays],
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
