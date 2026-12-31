"""Read local endpoint JSON copied by a user-authorized launcher. No network access."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .store import records


def _receipt(root, path, attempt, endpoint, received=None):
    file = (Path(root) / path).absolute()
    if file.resolve(strict=True) != file or root not in file.parents or not file.is_file():
        raise ValueError("expected a regular receipt inside this workspace")
    raw = file.read_bytes()
    row = json.loads(raw, object_pairs_hook=records.unique_object)
    if received is not None and json.dumps(row, sort_keys=True) != json.dumps(
        received, sort_keys=True
    ):
        raise ValueError("local receipt differs from endpoint response")
    if (
        not isinstance(row, dict)
        or row.get("attempt") != attempt
        or row.get("endpoint") != endpoint
    ):
        raise ValueError("receipt identity mismatch")
    if row.get("terminal") is not True or type(row.get("exit_code")) is not int:
        raise ValueError("terminal receipt must include terminal=true and integer exit_code")
    return row, {
        "path": str(file),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "exit_code": row["exit_code"],
        **{
            k: row[k]
            for k in (
                "output_sha256",
                "argv_sha256",
                "submitted_ns",
                "finished_ns",
                "host",
                "failure_stage",
                "stop_request",
                "child_spawned",
                "errno",
            )
            if k in row
        },
    }


def native_receipt_issue(row):
    if not isinstance(row, dict):
        return "missing native receipt"
    if "receipt_provenance" in row:
        return "receipt_provenance: local reconstruction, not native endpoint evidence"
    if not row.get("argv_sha256") or not row.get("output_sha256"):
        return "missing native command or output digest"
    return None


def read_receipt(root, path, attempt, endpoint, *, received=None, native=False):
    row, entry = _receipt(root, path, attempt, endpoint, received)
    if (native or received is not None) and (issue := native_receipt_issue(row)):
        raise ValueError(issue)
    return entry


def unverified_native_receipts(root, run, attempt, receipts):
    """Classify old native settlements without trusting their author or changing the ledger."""
    if not attempt.get("jobs"):
        return {}
    if set(receipts) != set(attempt["jobs"]) or set(receipts) != set(attempt["endpoints"]):
        raise ValueError(f"{run}: incomplete endpoints")
    issues = {}
    for node, saved in receipts.items():
        row, current = _receipt(root, saved["path"], run, node)
        issue = native_receipt_issue(row)
        if issue:
            # Pre-upgrade summaries omitted child_spawned. Only tolerate that
            # difference for an unverified record with the exact original hash.
            if "child_spawned" not in saved:
                current.pop("child_spawned", None)
            issues[node] = issue
        if current != saved:
            raise ValueError(f"{run}: receipt changed")
    return issues


class Stream:
    """Optional line-delimited progress events from the launcher's private pipe file.

    Events refer to reported progress; formal validity remains a separate decision.
    """

    def __init__(self, store, name, data):
        self.store = store
        self.name = name
        self.data = data
        self.path = Path(data["progress"])
        self.offset = 0
        self.line = 0
        self.identity = None
        self.error = None

    def poll(self, final=False):
        if self.error:
            return
        try:
            self._read(final)
        except (ValueError, OSError, TypeError) as exc:
            self.error = str(exc)
            self.store.record(
                "observer",
                "stream_error",
                self.name,
                {"status": "progress_unverified", "line": self.line, "error": self.error},
                sources=[f"attempt/{self.name}@1"],
            )

    def _read(self, final):
        if not self.path.exists() and not self.identity:
            return
        if (
            self.path.resolve(strict=True) != self.path
            or not self.path.is_file()
            or self.store.root not in self.path.parents
        ):
            raise ValueError("invalid progress path")
        stat = self.path.stat()
        current = (stat.st_dev, stat.st_ino)
        if self.identity and (self.identity != current or stat.st_size < self.offset):
            raise ValueError("progress stream replaced or truncated")
        self.identity = current
        with self.path.open("rb") as f:
            f.seek(self.offset)
            while raw := f.readline():
                if not raw.endswith(b"\n") and not final:
                    return
                self.line += 1
                event = json.loads(raw, object_pairs_hook=records.unique_object)
                if (
                    not isinstance(event, dict)
                    or event.get("attempt") != self.name
                    or event.get("endpoint") not in self.data["endpoints"]
                ):
                    raise ValueError("progress identity mismatch")
                if not isinstance(event.get("status"), str) or not event["status"]:
                    raise ValueError("missing progress status")
                key = f"{self.name}.{self.line}"
                payload = {
                    "reported": event,
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "status": "reported " + event["status"],
                }
                self.store.record(
                    "observer",
                    "progress",
                    key,
                    payload,
                    sources=[f"attempt/{self.name}@1"],
                    write_id="progress:" + key,
                )
                self.offset = f.tell()
