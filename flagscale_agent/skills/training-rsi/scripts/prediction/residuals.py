"""Compare any named scalar measurements or nested per-rank values in the same units."""

import argparse
import json
import math


def compare(predicted, measured):
    if not isinstance(predicted, dict) or not isinstance(measured, dict):
        raise ValueError("expected two objects with named metrics")
    differences = []
    missing_measured = []
    missing_predicted = []

    def visit(a, b, path):
        if isinstance(a, dict) and isinstance(b, dict):
            for key in sorted(a.keys() | b.keys()):
                child = path + [key]
                if key not in a:
                    missing_predicted.append(child)
                elif key not in b:
                    missing_measured.append(child)
                else:
                    visit(a[key], b[key], child)
            return
        if not all(type(x) in (int, float) and math.isfinite(x) for x in (a, b)):
            raise ValueError(f"expected comparable numeric values at {path}")
        differences.append(
            dict(path=path, predicted=a, measured=b, residual=b - a, absolute_error=abs(b - a))
        )

    visit(predicted, measured, [])
    return dict(
        differences=differences,
        missing_measured=missing_measured,
        missing_predicted=missing_predicted,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predicted", type=argparse.FileType("r"))
    parser.add_argument("measured", type=argparse.FileType("r"))
    args = parser.parse_args()
    try:
        print(
            json.dumps(
                compare(json.load(args.predicted), json.load(args.measured)), allow_nan=False
            )
        )
    except (ValueError, TypeError, OverflowError) as exc:
        parser.error(str(exc))
