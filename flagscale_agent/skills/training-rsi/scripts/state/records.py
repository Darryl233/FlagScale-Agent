"""Versioned JSON records in one local SQLite file. No training or lifecycle semantics."""

import argparse
import hashlib
import json
import os
import sqlite3
import sys
import time
from contextlib import closing, contextmanager
from pathlib import Path


class ScopeError(ValueError):
    """The requested ledger cannot be associated with this caller."""


def encode(value):
    return json.dumps(
        value, allow_nan=False, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


def text(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected nonempty string")
    return value


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def attach_json(record, attachments):
    """Capture named local files only when explicitly supplied on the command line."""
    if not isinstance(record, dict) or not isinstance(record.get("data"), dict):
        raise ValueError("--attach-json requires a single record with a data object")
    data = record["data"].copy()
    for field, filename in attachments:
        if text(field) in data:
            raise ValueError(f"duplicate data field: {field}")
        path = Path(filename).absolute()
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"expected a regular JSON file: {path}")
        raw = path.read_bytes()
        data[field] = {
            "path": str(path),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "value": json.loads(raw, object_pairs_hook=unique_object),
        }
    return {**record, "data": data}


def create(path, task):
    """Exclusive creation. Opening a missing database never silently resets it."""
    text(task)
    os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE metadata (task TEXT PRIMARY KEY, format INTEGER NOT NULL)")
        db.execute("INSERT INTO metadata VALUES (?, 1)", (task,))
        db.execute("""CREATE TABLE writes (
            revision INTEGER PRIMARY KEY, write_id TEXT UNIQUE NOT NULL,
            author TEXT NOT NULL, created_ns INTEGER NOT NULL, digest TEXT NOT NULL)""")
        db.execute("""CREATE TABLE records (
            kind TEXT NOT NULL, id TEXT NOT NULL, version INTEGER NOT NULL,
            ref TEXT PRIMARY KEY, revision INTEGER NOT NULL REFERENCES writes(revision),
            data TEXT NOT NULL, links TEXT NOT NULL, UNIQUE(kind, id, version))""")
        db.execute("CREATE INDEX by_revision ON records(revision)")
    return {"task": task, "revision": 0}


@contextmanager
def connect(path, task, *, write=False, validate=None):
    path = Path(path)
    if path.is_symlink():
        raise ScopeError("unexpected database symlink")
    mode = "rw" if write else "ro"
    with closing(sqlite3.connect(path.absolute().as_uri() + "?mode=" + mode, uri=True)) as db, db:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='metadata'"
        ).fetchone() or db.execute("SELECT task, format FROM metadata").fetchall() != [
            (text(task), 1)
        ]:
            raise ScopeError("wrong task or database format")
        if validate is not None:
            validate(db)
        yield db


def revision(db):
    return db.execute("SELECT COALESCE(MAX(revision), 0) FROM writes").fetchone()[0]


def unpack(item):
    if not isinstance(item, dict) or item.keys() - {"kind", "id", "expected", "links", "data"}:
        raise ValueError("put custom fields inside data")
    kind, key = text(item["kind"]), text(item["id"])
    if any(c in s for s in (kind, key) for c in "/@"):
        raise ValueError("kind and id cannot contain / or @")
    expected = item.get("expected", 0)
    if type(expected) is not int or expected < 0 or not isinstance(item["data"], dict):
        raise ValueError("expected a nonnegative previous version and a data object")
    links = item.get("links", {})
    if not isinstance(links, dict):
        raise ValueError("links must map relation names to lists of versioned references")
    for relation, refs in links.items():
        text(relation)
        if not isinstance(refs, list):
            raise ValueError("expected a list of references")
        for ref in refs:
            text(ref)
    return kind, key, expected, links


def append(
    path, task, items, *, write_id, author, if_revision=None, validate=None, before_insert=None
):
    """Commit one atomic batch. Retrying the same write returns its original revision."""
    with connect(path, task, write=True, validate=validate) as db:
        # An embedding application may reserve names for receipts it produces
        # itself. This prevents accidental misattribution through the public
        # writer, not arbitrary edits by someone with direct database access.
        if db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='reserved_writes'"
        ).fetchone():
            names = {("author", author)}
            for item in items if isinstance(items, list) else [items]:
                names.add(("kind", unpack(item)[0]))
            for field, value, hint in db.execute("SELECT field,value,hint FROM reserved_writes"):
                if (field, value) in names:
                    raise ValueError(f"reserved {field} {value}: {hint}")
        result, _ = append_in(
            db,
            task,
            items,
            write_id=write_id,
            author=author,
            if_revision=if_revision,
            before_insert=before_insert,
        )
        return result


def append_in(
    db, task, items, *, write_id, author, if_revision=None, before_insert=None, context=None
):
    """Append in an existing transaction. Return (receipt, inserted).

    Context binds any associated writes to the same idempotency check. A retry
    returns the original receipt and must not repeat the associated writes.
    """
    if not db.in_transaction:
        raise ValueError("an open transaction is required")
    text(write_id)
    text(author)
    if isinstance(items, dict):
        items = [items]
    if not isinstance(items, list) or not items:
        raise ValueError("empty batch")
    request = [author, items, if_revision]
    if context is not None:
        request.append(context)
    digest = hashlib.sha256(encode(request).encode()).hexdigest()
    prior = db.execute(
        "SELECT revision, digest FROM writes WHERE write_id=?", (write_id,)
    ).fetchone()
    if prior:
        if prior[1] != digest:
            raise ValueError("write ID reused with different content")
        rev = prior[0]
    else:
        if if_revision is not None and revision(db) != if_revision:
            raise ValueError("stale snapshot revision")
        rev = db.execute(
            "INSERT INTO writes(write_id,author,created_ns,digest) VALUES(?,?,?,?)",
            (write_id, author, time.time_ns(), digest),
        ).lastrowid
        if before_insert is not None:
            before_insert(db)
        targets, keys = set(), set()
        for item in items:
            kind, key, expected, links = unpack(item)
            if (kind, key) in keys:
                raise ValueError("duplicate key in batch")
            keys.add((kind, key))
            latest = db.execute(
                "SELECT COALESCE(MAX(version),0) FROM records WHERE kind=? AND id=?",
                (kind, key),
            ).fetchone()[0]
            if expected != latest:
                raise ValueError(
                    f"version conflict {kind}/{key}: expected {expected}, found {latest}"
                )
            ref = f"{kind}/{key}@{latest + 1}"
            db.execute(
                "INSERT INTO records VALUES (?,?,?,?,?,?,?)",
                (kind, key, latest + 1, ref, rev, encode(item["data"]), encode(links)),
            )
            targets.update(ref for refs in links.values() for ref in refs)
        # Resolve after inserting all rows to allow references within an atomic batch.
        for target in targets:
            if not db.execute("SELECT 1 FROM records WHERE ref=?", (target,)).fetchone():
                raise ValueError(f"missing reference {target}")
    refs = [
        r[0] for r in db.execute("SELECT ref FROM records WHERE revision=? ORDER BY rowid", (rev,))
    ]
    return {"task": task, "revision": rev, "write_id": write_id, "refs": refs}, not prior


def read(
    path,
    task,
    *,
    history=False,
    at=None,
    after=None,
    kind=None,
    key=None,
    ref=None,
    index_only=False,
):
    """Read heads at a cut or history in the revision interval (after, at]."""
    with connect(path, task) as db:
        latest = revision(db)
        if at is None:
            at = latest
        if type(at) is not int or not 0 <= at <= latest:
            raise ValueError("unknown snapshot revision")
        if after is not None and (not history or type(after) is not int or not 0 <= after <= at):
            raise ValueError("history requires 0 <= after <= at")
        if ref is not None:
            if not history:
                raise ValueError("exact version lookup requires history")
            text(ref)
        sql = """SELECT r.kind,r.id,r.version,r.ref,r.revision,
                      CASE WHEN :index_only THEN NULL ELSE r.data END,r.links,
                      w.author,w.write_id,w.created_ns
               FROM records r JOIN writes w ON w.revision=r.revision
               WHERE r.revision>:after AND r.revision<=:at AND (:kind IS NULL OR r.kind=:kind)
               AND (:key IS NULL OR r.id=:key)"""
        if ref is not None:
            sql += " AND r.ref=:ref"
        if not history:
            sql += """ AND NOT EXISTS (SELECT 1 FROM records n WHERE n.kind=r.kind AND n.id=r.id
                                      AND n.version>r.version AND n.revision<=:at)"""
        records = []
        for row in db.execute(
            sql + " ORDER BY r.revision,r.rowid",
            dict(at=at, after=after or 0, kind=kind, key=key, ref=ref, index_only=index_only),
        ):
            if index_only:
                records.append(
                    dict(kind=row[0], ref=row[3], revision=row[4], links=json.loads(row[6]))
                )
                continue
            records.append(
                dict(
                    kind=row[0],
                    id=row[1],
                    version=row[2],
                    ref=row[3],
                    revision=row[4],
                    data=json.loads(row[5]),
                    links=json.loads(row[6]),
                    author=row[7],
                    write_id=row[8],
                    created_ns=row[9],
                )
            )
        return {"task": task, "revision": at, "records": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db", type=Path, required=True, help="Local database in an existing directory"
    )
    parser.add_argument("--task", required=True, help="Unique identifier of this experiment")
    commands = parser.add_subparsers(dest="mode", required=True)
    commands.add_parser("create", help="Create a new empty database exclusively")
    put = commands.add_parser("append", help="Read a record or atomic list of records from stdin")
    put.add_argument("--write-id", required=True)
    put.add_argument("--author", required=True)
    put.add_argument("--if-revision", type=int)
    put.add_argument(
        "--attach-json",
        metavar=("FIELD", "FILE"),
        nargs=2,
        action="append",
        help="Copy a local JSON value, path and SHA-256 into data.FIELD of a single record. Repeatable.",
    )
    for name in ("snapshot", "history"):
        query = commands.add_parser(name)
        query.add_argument("--kind")
        query.add_argument("--id")
        query.add_argument("--at", type=int, help="Inclusive database revision")
        if name == "history":
            query.add_argument(
                "--after", type=int, help="Exclusive lower bound on database revision"
            )
            query.add_argument("--ref", help="Exact version reference, e.g. plan/A@1")
        query.add_argument(
            "--index-only",
            action="store_true",
            help="Return only kind, ref, revision and links for each record",
        )
    args = parser.parse_args()
    try:
        if args.mode == "create":
            result = create(args.db, args.task)
        elif args.mode == "append":
            items = json.load(sys.stdin, object_pairs_hook=unique_object)
            if args.attach_json:
                items = attach_json(items, args.attach_json)
            result = append(
                args.db,
                args.task,
                items,
                write_id=args.write_id,
                author=args.author,
                if_revision=args.if_revision,
            )
        else:
            result = read(
                args.db,
                args.task,
                history=args.mode == "history",
                at=args.at,
                after=getattr(args, "after", None),
                ref=getattr(args, "ref", None),
                kind=args.kind,
                key=args.id,
                index_only=args.index_only,
            )
        print(encode(result))
    except (ValueError, KeyError, TypeError, OverflowError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
