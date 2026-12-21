"""Single writer, immutable event history. Files are published before their pointers."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import sqlite3
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path


def encode(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False)


def digest(data):
    return hashlib.sha256(encode(data).encode()).hexdigest()


def publish(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        try:
            out.write((data if isinstance(data, str) else encode(data) + "\n").encode())
            out.flush()
            os.fsync(out.fileno())
            os.replace(out.name, path)
        finally:
            Path(out.name).unlink(missing_ok=True)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class Conflict(ValueError):
    """A repeated write with different evidence must be reconciled explicitly."""


class State:
    def __init__(self, root: Path, task=None):
        self.root = root.resolve()
        path = self.root / "state.sqlite"
        if task is not None:
            self.root.mkdir(parents=True, exist_ok=True)
            with path.open("xb"):
                pass
        if not path.is_file():
            raise ValueError(f"no task at {root}")
        self.db = sqlite3.connect(path, timeout=10)
        if task is not None:
            self.db.execute("""CREATE TABLE log(
                seq INTEGER PRIMARY KEY, kind TEXT, id TEXT, body TEXT, created REAL,
                UNIQUE(kind,id))""")
            self.put("task", task["task_id"], task)
            publish(self.root / "task.json", task)
        self.task = self.rows("task")[0]
        for record in self.rows("generated_patches"):
            self.task["search"].setdefault("patches", {})[record["name"]] = record["patch"]

    def close(self):
        self.db.close()

    @contextmanager
    def writer(self):
        with (self.root / "controller.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as e:
                raise Conflict("another writer owns this task") from e
            yield

    def get(self, kind, key):
        row = self.db.execute("SELECT body FROM log WHERE kind=? AND id=?", (kind, key)).fetchone()
        return json.loads(row[0]) if row else None

    def rows(self, kind):
        return [
            json.loads(row[0])
            for row in self.db.execute("SELECT body FROM log WHERE kind=? ORDER BY seq", (kind,))
        ]

    def put(self, kind, key, data):
        self.commit([(kind, key, data)])
        return data

    def commit(self, records):
        with self.db:
            for kind, key, data in records:
                body = encode(data)
                try:
                    self.db.execute(
                        "INSERT INTO log(kind,id,body,created) VALUES(?,?,?,?)",
                        (kind, key, body, time.time()),
                    )
                except sqlite3.IntegrityError as e:
                    if encode(self.get(kind, key)) != body:
                        raise Conflict(f"conflicting {kind} {key}") from e

    def history(self):
        for seq, kind, key, body, ts in self.db.execute("SELECT * FROM log ORDER BY seq"):
            yield dict(
                schema_version=1,
                task_id=self.task["task_id"],
                revision=seq,
                kind=kind,
                id=key,
                created=ts,
                data=json.loads(body),
            )

    def status(self):
        runs = self.rows("experiments")
        finished = {r["run_id"] for r in runs}
        pending = [o["run_id"] for o in self.rows("orders") if o["run_id"] not in finished]
        return dict(
            task_id=self.task["task_id"],
            schema_version=self.task["schema_version"],
            hardware=self.task.get("hardware", {}).get("type"),
            platform=self.task.get("hardware", {}).get("model"),
            execution=self.task.get("execution", {}).get("type"),
            framework=self.task.get("framework", {}).get("type"),
            phase=self.rows("decisions")[-1]["action"] if self.rows("decisions") else "new",
            runs=len(runs),
            pending=pending,
            failed=sum(not r["valid"] for r in runs),
            device_hours=sum(r["device_seconds"] for r in runs) / 3600,
            baseline=self.get("refs", "baseline"),
            best=self.get("refs", "best"),
            outcome=self.get("refs", "outcome"),
        )
