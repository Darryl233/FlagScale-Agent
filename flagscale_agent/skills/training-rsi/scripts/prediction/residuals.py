"""Compare named point or interval predictions against measurements in the same units."""

import argparse
import json
import math


def project_peaks(observed, devices, *, all_observed_delta_bytes=None, by_device_delta_bytes=None):
    """Add caller-supplied signed peak deltas only to measured participating devices."""
    shared = all_observed_delta_bytes is not None
    if shared == (by_device_delta_bytes is not None):
        raise ValueError("specify either all_observed_delta_bytes or by_device_delta_bytes")
    if not isinstance(observed, dict):
        raise ValueError("expected peak bytes indexed by device")
    matched = set(observed).intersection(devices)
    deltas = (
        dict.fromkeys(sorted(matched), all_observed_delta_bytes)
        if shared
        else by_device_delta_bytes
    )
    if not isinstance(deltas, dict) or not deltas or not matched.issuperset(deltas):
        raise ValueError("deltas require measured participating devices at the selected source")

    def shift(base, delta):
        if type(base) is not int or base < 0 or type(delta) is not int or base + delta < 0:
            raise ValueError("expected integer byte counts and a nonnegative projected peak")
        return base + delta

    values = {}
    for device, delta in deltas.items():
        base = observed[device]
        if isinstance(delta, dict):
            if set(delta) != {"lower", "upper"}:
                raise ValueError("expected lower and upper signed byte deltas")
            bounds = {key: shift(base, value) for key, value in delta.items()}
            if bounds["lower"] > bounds["upper"]:
                raise ValueError("reversed peak delta interval")
            values[device] = bounds
        else:
            values[device] = shift(base, delta)
    return dict(
        predicted=values,
        missing_observations=sorted(set(devices) - matched),
        outside_participants=sorted(set(observed) - matched),
        without_delta=sorted(matched.difference(values)),
    )


def compare(predicted, measured):
    if not isinstance(predicted, dict) or not isinstance(measured, dict):
        raise ValueError("expected two objects with named metrics")
    differences = []
    missing_measured = []
    missing_predicted = []

    def finite(x):
        return type(x) in (int, float) and math.isfinite(x)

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
        if isinstance(a, dict) and set(a) == {"lower", "upper"} and finite(b):
            low, high = a["lower"], a["upper"]
            if not finite(low) or not finite(high) or low > high:
                raise ValueError(f"expected ordered finite bounds at {path}")
            differences.append(
                dict(
                    path=path,
                    predicted=a,
                    measured=b,
                    within_interval=low <= b <= high,
                    residual_interval={"lower": b - high, "upper": b - low},
                    distance=max(low - b, b - high, 0),
                )
            )
            return
        if not finite(a) or not finite(b):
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
