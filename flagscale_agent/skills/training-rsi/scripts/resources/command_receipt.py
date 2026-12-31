"""Run one command in the foreground and record its direct child in a new directory."""

import argparse
import base64
import hashlib
import json
import os
import selectors
import signal
import socket
import stat
import subprocess
import sys
import time
from pathlib import Path


def process_identity(pid, proc=Path("/proc")):
    """Read Linux process identity in the caller's PID namespace, when available."""
    result = {"pid": pid}
    try:
        result["boot_id"] = (proc / "sys/kernel/random/boot_id").read_text().strip()
        # comm (field 2) may include spaces and closing parentheses.
        fields = (proc / str(pid) / "stat").read_bytes().rsplit(b") ", 1)[1].split()
        if fields[0] in (b"Z", b"X", b"x"):
            result["exited_hint"] = True
        result["start_ticks"] = int(fields[22 - 3])
        result["pid_namespace"] = os.readlink(proc / str(pid) / "ns/pid")
    except (OSError, ValueError, IndexError) as exc:
        result["identity_error"] = str(exc)
    return result


def inspect_identity(directory, attempt, endpoint, expected_host=None, expected_argv_sha256=None):
    """Read one bound request and its direct child. No PID argument or process discovery."""
    host = socket.gethostname()
    result = dict(
        attempt=attempt,
        endpoint=endpoint,
        host=host,
        status="unknown",
        scope="Direct child identity or exit record only. Training state is unknown.",
    )
    if expected_host is not None and host != expected_host:
        return dict(result, reason="host_mismatch")
    path = Path(directory)
    if not path.is_absolute() or ".." in path.parts or not path.name:
        return dict(result, reason="invalid_directory")

    def read(name):
        # Do not follow links, block on pipes, enumerate the directory or open logs.
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=folder)
        with os.fdopen(fd, "rb") as f:
            meta = os.fstat(fd)
            if not stat.S_ISREG(meta.st_mode) or meta.st_nlink != 1:
                raise ValueError("not a regular receipt")
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError("not a receipt object")
        return data

    folder = None
    stage = "directory"
    try:
        flags = os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_PATH", os.O_RDONLY)
        folder = os.open(path.anchor, flags)
        for part in path.parts[1:]:
            child = os.open(part, flags, dir_fd=folder)
            os.close(folder)
            folder = child
        stage = "request"
        request = read("request.json")
        digest = request.get("argv_sha256")
        if (request.get("attempt"), request.get("endpoint"), request.get("host")) != (
            attempt,
            endpoint,
            host,
        ):
            return dict(result, reason="request_mismatch")
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
            or (expected_argv_sha256 is not None and digest != expected_argv_sha256)
        ):
            return dict(result, reason="argv_mismatch")
        result["argv_sha256"] = digest
        stage = "exit"
        try:
            receipt = read("exit.json")
        except FileNotFoundError:
            pass
        else:
            fields = ("attempt", "endpoint", "host", "argv_sha256", "wrapper_pid", "submitted_ns")
            if (
                any(receipt.get(k) != request.get(k) for k in fields)
                or receipt.get("terminal") is not True
                or type(receipt.get("exit_code")) is not int
            ):
                return dict(result, reason="exit_mismatch")
            return dict(result, status="exit_recorded", exit_code=receipt["exit_code"])
        stage = "process"
        saved = read("process.json")
    except FileNotFoundError:
        return dict(result, reason="missing_" + stage)
    except (OSError, ValueError, RecursionError):
        return dict(result, reason="unreadable_" + stage)
    finally:
        if folder is not None:
            os.close(folder)

    def complete(item):
        return (
            type(item.get("pid")) is int
            and item["pid"] > 0
            and type(item.get("start_ticks")) is int
            and item["start_ticks"] >= 0
            and all(isinstance(item.get(k), str) and item[k] for k in ("boot_id", "pid_namespace"))
            and "identity_error" not in item
        )

    if not complete(saved):
        return dict(result, reason="incomplete_identity", stage="recorded")
    result["pid"] = saved["pid"]
    observed = process_identity(saved["pid"])
    if observed.get("exited_hint"):
        return dict(result, reason="child_not_running_no_exit_receipt")
    if not complete(observed):
        return dict(result, reason="incomplete_identity", stage="observed")
    changed = [
        k for k in ("pid", "boot_id", "pid_namespace", "start_ticks") if saved[k] != observed[k]
    ]
    if changed:
        return dict(result, reason="identity_mismatch", mismatches=changed)
    if saved.get("new_session") is True:
        try:
            result["isolated_child_group"] = (
                os.getpgid(saved["pid"]) == os.getsid(saved["pid"]) == saved["pid"]
            )
        except OSError:
            return dict(result, reason="group_identity_unavailable")
    return dict(result, status="identity_match")


def publish(directory, name, data):
    temp = directory / (name + ".tmp")
    with temp.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False)
        stream.write("\n")
    temp.rename(directory / name)


def request_stop(directory, attempt, endpoint, expected_host, expected_argv_sha256):
    """Leave one request for the existing writer. No PID, signals or commands from the caller."""
    path = Path(directory)
    if not path.is_absolute() or ".." in path.parts or not path.name:
        raise ValueError("invalid receipt directory")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    folder = os.open("/", flags)

    def read(name):
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=folder)
        with os.fdopen(fd, "rb") as f:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError("not a regular receipt")
            obj = json.loads(f.read(65537))
            if not isinstance(obj, dict):
                raise ValueError("invalid receipt")
            return obj

    try:
        for component in path.parts[1:]:
            new = os.open(component, flags, dir_fd=folder)
            os.close(folder)
            folder = new
        info = read("request.json")
        if (
            os.fstat(folder).st_uid != os.geteuid()
            or (
                info.get("attempt"),
                info.get("endpoint"),
                info.get("host"),
                info.get("argv_sha256"),
            )
            != (attempt, endpoint, expected_host, expected_argv_sha256)
            or expected_host != socket.gethostname()
        ):
            raise ValueError("stop request does not match the recorded endpoint")
        try:
            os.stat("exit.json", dir_fd=folder, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            return "check_exit"
        token = info.get("stop_token")
        if (
            not isinstance(token, str)
            or len(token) != 32
            or any(c not in "0123456789abcdef" for c in token)
            or read("process.json").get("new_session") is not True
        ):
            raise ValueError("no isolated writer for this request")
        name = "stop-" + token
        try:
            os.mkdir(name, mode=0o700, dir_fd=folder)
        except FileExistsError:
            if not stat.S_ISDIR(os.stat(name, dir_fd=folder, follow_symlinks=False).st_mode):
                raise ValueError("unexpected stop marker") from None
        return "requested"
    finally:
        os.close(folder)


def _chunks(child, directory, info):
    """Only this parent may signal its own unreaped, isolated child group."""
    if not info.get("stop_token"):
        yield from iter(lambda: child.stdout.read1(65536), b"")
        return
    marker = directory / ("stop-" + info["stop_token"])
    next_check = 0
    with selectors.DefaultSelector() as poll:
        poll.register(child.stdout, selectors.EVENT_READ)
        while True:
            now = time.monotonic()
            if now >= next_check and "stop_request" not in info:
                next_check = now + 1
                try:
                    requested = stat.S_ISDIR(marker.lstat().st_mode)
                except OSError:
                    requested = False
                if requested:
                    info["stop_request"] = "child_not_running"
                    try:
                        if child.poll() is None:
                            if os.getpgid(child.pid) == os.getsid(child.pid) == child.pid:
                                os.killpg(child.pid, signal.SIGTERM)
                                info["stop_request"] = "sent_term"
                            else:
                                info["stop_request"] = "not_isolated"
                    except OSError:
                        info["stop_request"] = "signal_failed"
            if not poll.get_map():
                try:
                    child.wait(timeout=1)
                    return
                except subprocess.TimeoutExpired:
                    continue
            if poll.select(1):
                chunk = child.stdout.read1(65536)
                if chunk:
                    yield chunk
                else:
                    poll.unregister(child.stdout)


def run(directory, job, command, endpoint=None, relay=None):
    info = {
        "job": job,
        "host": socket.gethostname(),
        "wrapper_pid": os.getpid(),
        "submitted_ns": time.time_ns(),
        "argv_sha256": hashlib.sha256(b"\0".join(map(os.fsencode, command))).hexdigest(),
    }
    if endpoint:
        info.update(attempt=job, endpoint=endpoint)
        if os.name == "posix":
            info["stop_token"] = os.urandom(16).hex()
    try:
        directory.mkdir(mode=0o700)
    except (FileNotFoundError, NotADirectoryError, PermissionError) as exc:
        if not endpoint:
            raise
        # The parent can vanish after the read-only probe. Only this wrapper
        # can attest that it never reached Popen. EEXIST remains ambiguous.
        return dict(
            info,
            terminal=True,
            exit_code=125,
            start_failed=True,
            child_spawned=False,
            failure_stage="receipt_directory",
            errno=exc.errno,
            finished_ns=time.time_ns(),
            output_sha256=hashlib.sha256(b"").hexdigest(),
        )
    publish(directory, "request.json", info)
    with (directory / "output.log").open("xb") as output:
        try:
            env = (
                dict(os.environ, FLAGSCALE_ATTEMPT=job, FLAGSCALE_ENDPOINT=endpoint)
                if endpoint
                else None
            )
            # Keep an endpoint's receipt writer outside the training process
            # group. An interrupted group must still have a parent to wait(),
            # hash the log and publish its actual terminal status.
            isolated = bool(endpoint) and os.name == "posix"
            child = subprocess.Popen(
                command,
                env=env,
                stdout=subprocess.PIPE if endpoint else output,
                stdin=subprocess.DEVNULL,
                stderr=subprocess.STDOUT,
                start_new_session=isolated,
            )
        except OSError as exc:
            publish(directory, "error.json", {"errno": exc.errno, "time_ns": time.time_ns()})
            if endpoint:
                publish(
                    directory,
                    "exit.json",
                    dict(
                        info,
                        terminal=True,
                        exit_code=127,
                        start_failed=True,
                        child_spawned=False,
                        failure_stage="spawn",
                        errno=exc.errno,
                        finished_ns=time.time_ns(),
                        output_sha256=hashlib.sha256(b"").hexdigest(),
                    ),
                )
                return 127
            raise
        try:
            identity = process_identity(child.pid)
            if isolated:
                identity["new_session"] = True
            publish(directory, "process.json", identity)
            if endpoint:
                digest = hashlib.sha256()
                with child.stdout:
                    for chunk in _chunks(child, directory, info):
                        output.write(chunk)
                        output.flush()
                        digest.update(chunk)
                        if relay:
                            relay(chunk)
        finally:
            # Even a failed receipt write must not abandon the launched child.
            code = child.wait()
    receipt = {"returncode": code, "finished_ns": time.time_ns()}
    if endpoint:
        info.pop("stop_token", None)
        receipt.update(
            info, process=identity, terminal=True, exit_code=code, output_sha256=digest.hexdigest()
        )
    publish(directory, "exit.json", receipt)
    return code if code >= 0 else 128 - code


def endpoint_request(directory, job, endpoint, command, collect=False, expected_host=None):
    """Execute on the actual endpoint. A collection request cannot spawn a child."""
    if expected_host is not None and socket.gethostname() != expected_host:
        raise ValueError("execution host changed after transport check")
    directory = Path(directory)

    def send(chunk):
        try:
            print("log " + base64.b64encode(chunk).decode("ascii"), flush=True)
        except BrokenPipeError:
            # Preserve the endpoint log even when the controller disconnected.
            sys.stdout = open(os.devnull, "w")

    if not collect:
        failure = run(directory, job, command, endpoint, send)
        if isinstance(failure, dict):
            print("exit " + json.dumps(failure), flush=True)
            return
    with (directory / "exit.json").open() as f:
        receipt = json.load(f)
    if receipt["attempt"] != job or receipt["endpoint"] != endpoint:
        raise ValueError("wrong endpoint identity")
    if collect:
        with (directory / "output.log").open("rb") as stream:
            while chunk := stream.read(65536):
                send(chunk)
    print("exit " + json.dumps(receipt), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint")
    parser.add_argument("directory", type=Path, help="new path under an existing authorized parent")
    parser.add_argument("job", help="caller-supplied run and node identifier")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.command or not args.job:
        parser.error("provide a job identifier and an executable")
    try:
        result = run(args.directory, args.job, args.command, args.endpoint)
        if isinstance(result, dict):
            parser.exit(result["exit_code"], json.dumps(result) + "\n")
        raise SystemExit(result)
    except OSError as exc:
        parser.exit(1, f"{exc}\n")
