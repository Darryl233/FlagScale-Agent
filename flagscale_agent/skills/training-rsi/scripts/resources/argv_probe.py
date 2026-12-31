"""Stand in for one entry point. Record the arguments it actually received."""

import argparse
import hashlib
import json
import os
import socket
import sys
from pathlib import Path


def describe(args):
    raw = json.dumps(args, ensure_ascii=True, separators=(",", ":")).encode("ascii")
    return {"count": len(args), "sha256": hashlib.sha256(raw).hexdigest()}


def compare(expected, actual):
    first = next((i for i, (a, b) in enumerate(zip(expected, actual)) if a != b), None)
    if first is None and len(expected) != len(actual):
        first = min(len(expected), len(actual))
    return {
        "expected": describe(expected),
        "received": describe(actual),
        "match": first is None,
        "first_difference": first,
    }


def main(args):
    parser = argparse.ArgumentParser(
        description=__doc__,
        usage="%(prog)s [--exit-code N] expected.json new-receipt.json -- [ARG ...]",
        allow_abbrev=False,
    )
    parser.add_argument("expected", type=Path, help="independent JSON array of strings")
    parser.add_argument("receipt", type=Path, help="new file, unique to this invocation")
    parser.add_argument(
        "--exit-code", type=int, default=0, help="simulate this exit, even on mismatch"
    )
    split = args.index("--") if "--" in args else len(args)
    opts = parser.parse_args(args[:split])
    if split == len(args):
        parser.error("separate the entry arguments with --")
    if not 0 <= opts.exit_code <= 255:
        parser.error("exit code must be in the range 0..255")
    try:
        expected = json.loads(opts.expected.read_text(encoding="utf-8"))
        if not isinstance(expected, list) or not all(isinstance(arg, str) for arg in expected):
            parser.error("expected a JSON array of strings")
        record = compare(expected, args[split + 1 :])
        record.update(
            host=socket.gethostname(),
            pid=os.getpid(),
            cwd=os.getcwd(),
            python=sys.executable,
            requested_exit=opts.exit_code,
        )
        with opts.receipt.open("x", encoding="utf-8") as stream:
            json.dump(record, stream)
            stream.write("\n")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return opts.exit_code


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
