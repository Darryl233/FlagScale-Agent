"""Join CPU dispatch calls to device activity by capture-local correlation IDs."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def extract(events):
    sources = defaultdict(list)
    devices = []
    for row in events:
        category = row.get("category")
        key = (row.get("run"), row["scope"], row["rank"], row["step"], row.get("correlation"))
        if category in {"cuda_runtime", "cuda_driver", "hip_runtime", "hip_driver"}:
            if key[-1] not in (None, "-1", "0"):
                sources[key].append(row)
        elif category in {"kernel", "gpu_memcpy", "gpu_memset", "gpu_kernel", "Kernel"}:
            devices.append((key, row))
    links, gaps = [], []
    for key, row in devices:
        observed = sources.get(key, [])
        if len(observed) != 1:
            gaps.append(
                dict(
                    event=row["id"], reason="ambiguous_dispatch" if observed else "missing_dispatch"
                )
            )
            continue
        call = observed[0]
        if call["start_ns"] > row["start_ns"]:
            gaps.append(dict(event=row["id"], reason="dispatch_after_device_start"))
            continue
        # Device execution can start before the async API returns.
        links.append(
            dict(
                src=call["id"],
                dst=row["id"],
                kind="launch",
                boundary="start_start",
                correlation=key[-1],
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
                    source="launch",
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
