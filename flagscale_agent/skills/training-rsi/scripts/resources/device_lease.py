"""Lock explicit device IDs atomically across sessions of the same local user."""

import argparse
import json
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


# All experiment roots and FLAGSCALE_HOME sandboxes must contend on the same database.
LOCK_DIR = Path.home() / ".flagscale" / "training-rsi" / "locks"


def _check_older_leases(current):
    # Upgrades are offline. Never migrate, alter or release another version's locks.
    for path in LOCK_DIR.glob("*.sqlite"):
        if path == current:
            continue
        require(
            path.is_file()
            and not path.is_symlink()
            and not any(Path(str(path) + suffix).exists() for suffix in ("-journal", "-wal")),
            "cannot verify older device leases",
        )
        try:
            uri = path.absolute().as_uri() + "?mode=ro&immutable=1"
            with closing(sqlite3.connect(uri, uri=True)) as old:
                require(
                    old.execute("SELECT 1 FROM leases LIMIT 1").fetchone() is None,
                    "older device leases still active",
                )
        except sqlite3.Error as exc:
            raise ValueError("cannot verify older device leases") from exc


@contextmanager
def _leases(*, applicant=None):
    LOCK_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    current = LOCK_DIR / "devices.sqlite"
    require(not current.is_symlink(), "unexpected device lease symlink")
    with closing(sqlite3.connect(current)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS leases(gpu TEXT PRIMARY KEY, root TEXT, owner TEXT)")
        leases = {
            device: (root, owner) for device, root, owner in db.execute("SELECT * FROM leases")
        }
        if applicant and applicant not in leases.values():
            _check_older_leases(current)
        yield db, leases


def held_by(root):
    """Read reservations for exactly one bound workspace. No creation or recovery writes."""
    current = LOCK_DIR / "devices.sqlite"
    require(not current.is_symlink(), "unexpected device lease symlink")
    try:
        current.stat()
    except FileNotFoundError:
        return []
    grouped = {}
    with closing(sqlite3.connect(current.as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute(
            "SELECT owner, gpu FROM leases WHERE root=? ORDER BY owner, gpu",
            (str(Path(root).resolve()),),
        )
        for owner, device in rows:
            grouped.setdefault(owner, []).append(device)
    return [dict(owner=owner, devices=devices) for owner, devices in grouped.items()]


def lease(root, devices, owner, operation, *, distinguish_local=False):
    require(operation in ("acquire", "release", "show"), "unknown lock operation")
    key = str(Path(root).resolve()), owner
    require(isinstance(owner, str) and owner, "missing run owner")
    require(
        isinstance(devices, (list, tuple))
        and devices
        and all(isinstance(device, str) and device for device in devices)
        and len(devices) == len(set(devices)),
        "empty or duplicate device list",
    )
    with _leases(applicant=key if operation == "acquire" else None) as (db, leases):
        if operation == "show":
            # Return the requested IDs only, without printing any owner or directory.
            def status(device):
                if device not in leases:
                    return "free"
                if leases[device] == key:
                    return "owned"
                if distinguish_local and leases[device][0] == key[0]:
                    return "same_workspace_other_owner"
                return "busy"

            return {d: status(d) for d in devices}
        held = {device for device, who in leases.items() if who == key}
        require(not held or held == set(devices), "device set changed for existing lease")
        require(all(leases.get(d, key) == key for d in devices), "device locked by another run")
        if operation == "acquire":
            if not held:
                db.executemany("INSERT INTO leases VALUES(?,?,?)", [(d, *key) for d in devices])
            return dict.fromkeys(devices, "owned")
        if held:
            db.execute("DELETE FROM leases WHERE root=? AND owner=?", key)
        return dict.fromkeys(devices, "free")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["acquire", "show", "release"])
    parser.add_argument(
        "--directory", type=Path, required=True, help="Existing local owner's directory"
    )
    parser.add_argument("--owner", required=True, help="Unique reservation ID")
    parser.add_argument("devices", nargs="+", help="Physical UUIDs or other unique device IDs")
    args = parser.parse_intermixed_args()
    try:
        root = args.directory.resolve(strict=True)
        require(root.is_dir(), "not a directory")
        print(json.dumps(lease(root, args.devices, args.owner, args.operation)))
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
