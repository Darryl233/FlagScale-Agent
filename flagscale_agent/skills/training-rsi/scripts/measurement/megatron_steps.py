"""Extract Megatron iteration lines from stdin as JSON Lines, without guessing missing data."""

import json
import math
import re
import sys

FIELDS = {
    "iteration": (r"\biteration\s+(\d+)\s*/", int),
    "consumed": (r"consumed samples:\s*(\d+)\b", int),
    "samples": (r"global batch size:\s*(\d+)\b", int),
    "step_ms": (r"elapsed time per iteration \(ms\):\s*([^|\s]+)", float),
    "tflops_per_gpu": (r"throughput per GPU \(TFLOP/s/GPU\):\s*([^|\s]+)", float),
    "loss": (r"\blm loss:\s*([^|\s]+)", float),
    "skips": (r"number of skipped iterations:\s*(\d+)\b", int),
    "nan": (r"number of nan iterations:\s*(\d+)\b", int),
}


def extract(lines):
    for line_no, line in enumerate(lines, 1):
        if not re.search(FIELDS["iteration"][0], line):
            continue
        row = {}
        for key, (pattern, cast) in FIELDS.items():
            match = re.search(pattern, line)
            if match:
                value = cast(match[1])
                if not math.isfinite(value):
                    raise ValueError(f"line {line_no}: non-finite {key}")
                row[key] = value
        if "skips" in row and "nan" in row:
            row["skipped"] = bool(row.pop("skips") or row["nan"])
        yield row


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        rows = list(extract(sys.stdin))
        if not rows:
            parser.error("no iteration lines")
        for row in rows:
            print(json.dumps(row, allow_nan=False))
    except ValueError as exc:
        parser.error(str(exc))
