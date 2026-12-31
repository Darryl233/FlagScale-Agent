"""Extract Megatron iterations from stdin or named logs without selecting a rank."""

import json
import math
import re
import sys
from datetime import datetime

TIME_LABEL = "elapsed time per iteration (ms):"
FIELDS = {
    "iteration": (r"\biteration\s+(\d+)\s*/", int),
    "consumed": (r"consumed samples:\s*(\d+)(?=\s|\||$)", int),
    "samples": (r"global batch size:\s*(\d+)(?=\s|\||$)", int),
    "step_ms": (re.escape(TIME_LABEL) + r"\s*([^|\s]+)", float),
    "tflops_per_gpu": (r"throughput per GPU \(TFLOP/s/GPU\):\s*([^|\s]+)", float),
    "loss": (r"\blm loss:\s*([^|\s]+)", float),
    "grad_norm": (r"(?:^|\|)\s*grad norm:\s*([^|\s]+)", float),
    "learning_rate": (r"(?:^|\|)\s*learning rate:\s*([^|\s]+)", float),
    "loss_scale": (r"(?:^|\|)\s*loss scale:\s*([^|\s]+)", float),
    "skips": (r"number of skipped iterations:\s*(\d+)(?=\s|\||$)", int),
    "nan": (r"number of nan iterations:\s*(\d+)(?=\s|\||$)", int),
}


def extract(lines, source=None, *, required=(), expected_total=None, loss_tokens=None):
    """Optionally verify the denominator in each iteration header, even on partial logs."""
    if expected_total is not None and (type(expected_total) is not int or expected_total <= 0):
        raise ValueError("expected total must be a positive integer")
    for line_no, line in enumerate(lines, 1):
        header = re.search(FIELDS["iteration"][0], line)
        if not header:
            continue
        if line.count(TIME_LABEL) > 1:
            raise ValueError(f"line {line_no}: duplicate elapsed time per iteration")
        row = {} if source is None else {"source": source, "line": line_no}
        stamp = re.search(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d(?:\.\d+)?)\]", line[: header.start()])
        if stamp:
            row["logged_at"] = stamp[1]
        if expected_total is not None:
            if re.search(FIELDS["iteration"][0], line[header.end() :]):
                raise ValueError(f"line {line_no}: duplicate iteration header")
            total = re.match(r"\s*(\d+)(?=\s|\||$)", line[header.end() :])
            if not total:
                raise ValueError(f"line {line_no}: missing or invalid iteration total")
            row["total_iterations"] = int(total[1])
            if row["total_iterations"] != expected_total:
                raise ValueError(
                    f"line {line_no}: iteration total {total[1]} differs from expected {expected_total}"
                )
            if int(header[1]) > expected_total:
                raise ValueError(f"line {line_no}: iteration exceeds total")
        for key, (pattern, cast) in FIELDS.items():
            text = line
            if key == "loss":
                # Keep unseparated headers, but exclude separately named auxiliary metrics.
                head, *parts = line.split("|")
                text = "|".join([head] + [p for p in parts if p.lstrip().startswith("lm loss:")])
                if len(re.findall(r"\blm loss:", text)) > 1:
                    raise ValueError(f"line {line_no}: duplicate lm loss")
            match = re.search(pattern, text)
            if match:
                value = cast(match[1])
                if not math.isfinite(value):
                    raise ValueError(f"line {line_no}: non-finite {key}")
                row[key] = value
                if key == "loss" and loss_tokens is not None:
                    # Trailing zeros and exponent give the precision of this particular print.
                    loss_tokens[line_no] = match[1]
        if "skips" in row and "nan" in row:
            row["skipped"] = bool(row["skips"] or row["nan"])
        missing = set(required).difference(row)
        if missing:
            raise ValueError(f"line {line_no}: missing {', '.join(sorted(missing))}")
        yield row


def intervals(rows):
    """Compare adjacent log timestamps on a single endpoint, never reconstruct values."""
    prior = None
    for row in rows:
        stamp = row.get("logged_at")
        try:
            moment = datetime.fromisoformat(stamp) if stamp else None
        except (TypeError, ValueError):
            moment = None
        if moment is not None and prior and "step_ms" in row:
            previous, previous_moment = prior
            delta = round((moment - previous_moment).total_seconds() * 1000, 3)
            yield dict(
                first=previous["iteration"],
                last=row["iteration"],
                log_gap_ms=delta,
                reported_step_ms=row["step_ms"],
                line=row.get("line"),
                previous_line=previous.get("line"),
            )
        prior = (row, moment) if moment is not None else None


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--expected-total",
        type=int,
        help="Check and emit the declared total in every iteration header",
    )
    parser.add_argument(
        "--require",
        action="append",
        choices=[*FIELDS, "skipped"],
        default=[],
        help="Require this observation on every iteration line (repeatable)",
    )
    parser.add_argument(
        "logs", nargs="*", help="Explicit log paths in input order (default: stdin)"
    )
    args = parser.parse_args()
    try:
        rows = []
        if args.logs:
            for path in args.logs:
                with open(path, encoding="utf-8") as stream:
                    try:
                        rows.extend(
                            extract(
                                stream,
                                path,
                                required=args.require,
                                expected_total=args.expected_total,
                            )
                        )
                    except ValueError as exc:
                        raise ValueError(f"{path}: {exc}") from exc
        else:
            rows.extend(
                extract(sys.stdin, required=args.require, expected_total=args.expected_total)
            )
        if not rows:
            parser.error("no iteration lines")
        for row in rows:
            print(json.dumps(row, allow_nan=False))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
