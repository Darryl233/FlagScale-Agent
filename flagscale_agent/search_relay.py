"""Carry web_search calls over a dedicated SSH stdio stream to the workstation."""

from __future__ import annotations

import argparse
import json
import os
import re
import select
import shlex
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

SEARCH_SOCKET_ENV = "FLAGSCALE_SEARCH_SOCKET"
_MAX_FRAME = 256 * 1024
_DISCONNECTED = (
    "ERROR: Workstation search is disconnected. Reconnect the workstation search service "
    "and retry web_search."
)


def default_search_socket() -> str:
    """The agreed address for manual launches in separate shells of one container."""
    return f"/tmp/flagscale-search-{os.geteuid()}/relay.sock"


def _check_socket_owner(path: str) -> None:
    """Only the Agent's user may publish the predictable, shared endpoint."""
    if path == default_search_socket():
        parent = Path(path).parent.lstat()
        endpoint = os.lstat(path)
        if (
            not stat.S_ISDIR(parent.st_mode)
            or parent.st_uid != os.geteuid()
            or parent.st_mode & 0o077
            or not stat.S_ISSOCK(endpoint.st_mode)
            or endpoint.st_uid != os.geteuid()
        ):
            raise PermissionError("Unsafe workstation search socket")


def search_socket_available(path: str) -> bool:
    """Detect a live listener without submitting a search or trusting a stale socket file."""
    try:
        _check_socket_owner(path)
        with socket.socket(socket.AF_UNIX) as client:
            client.settimeout(1)
            client.connect(path)
        return True
    except (OSError, ValueError):
        return False


@contextmanager
def _container_address(shared):
    if not shared:
        with tempfile.TemporaryDirectory(prefix="flagscale-search-", dir="/tmp") as directory:
            yield os.path.join(directory, "relay.sock")
        return

    import fcntl

    path = Path(default_search_socket())
    directory = path.parent
    directory.mkdir(mode=0o700, exist_ok=True)
    fd = os.open(directory, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)
    try:
        info = os.fstat(fd)
        if info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise RuntimeError(f"A private directory owned by this user is required: {directory}")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("This container already has a workstation search service.") from exc
        try:
            mode = path.lstat().st_mode
        except FileNotFoundError:
            pass
        else:
            if not stat.S_ISSOCK(mode):
                raise RuntimeError(f"Another file occupies the search socket path: {path}")
            if search_socket_available(str(path)):
                raise RuntimeError("This container already has a workstation search service.")
            path.unlink()  # The former listener died before removing its socket.
        try:
            yield str(path)
        finally:
            path.unlink(missing_ok=True)
    finally:
        # Keep the empty directory so all connectors always lock the same inode.
        os.close(fd)


def _encode(value) -> bytes:
    line = json.dumps(value, ensure_ascii=False).encode() + b"\n"
    if len(line) > _MAX_FRAME:
        raise ValueError("Search message is too large")
    return line


def _read(stream) -> bytes:
    line = stream.readline(_MAX_FRAME + 1)
    if not line:
        raise EOFError
    if not line.endswith(b"\n") or len(line) > _MAX_FRAME:
        raise ValueError("Invalid search message")
    return line


def request_search(path: str, query: str, max_results: int, backend: str | None = None) -> str:
    """Called by a container tool. Each invocation owns its socket and response."""
    try:
        request = _encode({"query": query, "max_results": max_results, "backend": backend})
    except (TypeError, ValueError, UnicodeError):
        return "ERROR: Invalid or oversized workstation search request."
    try:
        _check_socket_owner(path)
        with socket.socket(socket.AF_UNIX) as client:
            client.settimeout(5)
            client.connect(path)
            client.sendall(request)
            # The workstation applies the upstream search timeout. A lost relay closes this socket.
            client.settimeout(None)
            with client.makefile("rb") as reader:
                result = json.loads(_read(reader))
        if isinstance(result, str):
            return result
    except (OSError, EOFError, ValueError):
        pass
    return _DISCONNECTED


def _serve_container(shared: bool = False) -> None:
    """Bridge one request at a time. EOF on SSH stdin also ends an idle relay."""
    with _container_address(shared) as path:
        with socket.socket(socket.AF_UNIX) as listener:
            listener.bind(path)
            listener.listen()
            upstream = sys.stdout.buffer
            downstream = sys.stdin.buffer
            upstream.write(_encode({"version": 1, "socket": path, "shared": shared}))
            upstream.flush()
            while True:
                ready, _, _ = select.select([downstream, listener], [], [])
                if downstream in ready:
                    return
                client, _ = listener.accept()
                with client:
                    client.settimeout(5)
                    try:
                        with client.makefile("rb") as reader:
                            request = _read(reader)
                    except (EOFError, OSError, ValueError):
                        continue
                    upstream.write(request)
                    upstream.flush()
                    response = _read(downstream)
                    try:
                        client.sendall(response)
                    except OSError:
                        # This caller left; the reply has been consumed before the next request.
                        continue


def _answer(line: bytes, tool) -> bytes:
    """The only operation accepted from the container is a keyword search."""
    try:
        args = json.loads(line)
        if not isinstance(args, dict) or not args.keys() <= {"query", "max_results", "backend"}:
            raise ValueError("Unexpected search arguments")
        result = tool.execute_native(
            query=args.get("query"),
            max_results=args.get("max_results", 5),
            backend=args.get("backend"),
        )
        return _encode(result)
    except (ValueError, TypeError, RecursionError):
        return _encode("ERROR: Invalid workstation search request or result.")
    except Exception:
        # Provider exceptions can include authenticated proxy URLs.
        return _encode("ERROR: Web search failed on the workstation.")


def _read_ready(pipe, timeout: float, require_shared: bool = False) -> str:
    deadline = time.monotonic() + timeout
    data = bytearray()
    while len(data) < 1024 and not data.endswith(b"\n"):
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not select.select([pipe], [], [], remaining)[0]:
            raise RuntimeError("Timed out starting workstation search in the container.")
        chunk = os.read(pipe.fileno(), 1024 - len(data))
        if not chunk:
            break
        data.extend(chunk)
    try:
        ready = json.loads(data)
        if isinstance(ready, dict) and isinstance(ready.get("error"), str):
            raise RuntimeError(ready["error"][:512])
        if require_shared and isinstance(ready, dict) and ready.get("shared") is not True:
            raise RuntimeError(
                "Update FlagScale-Agent in the container to enable independent CLI searches."
            )
        path = Path(ready["socket"])
        if ready["version"] == 1 and path.is_absolute() and path.name == "relay.sock":
            return str(path)
    except (KeyError, TypeError, ValueError):
        pass
    raise RuntimeError(
        "Container search relay did not start. Install the updated FlagScale-Agent in the container."
    )


@contextmanager
def _workstation_connection(command, *, require_shared=False):
    """Start the container relay and execute its search requests on this workstation."""
    from flagscale_agent.react.config import AgentConfig
    from flagscale_agent.react.tools.web_search import WebSearchTool

    tool = WebSearchTool(AgentConfig.auto_load())
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, start_new_session=True
    ) as relay:

        def serve():
            try:
                while True:
                    response = _answer(_read(relay.stdout), tool)
                    relay.stdin.write(response)
                    relay.stdin.flush()
            except (EOFError, OSError, ValueError):
                pass
            finally:
                relay.stdin.close()

        thread = None
        try:
            path = _read_ready(relay.stdout, 25, require_shared=require_shared)
            thread = threading.Thread(target=serve, daemon=True, name="workstation-web-search")
            thread.start()
            yield path, relay
        finally:
            relay.stdin.close()
            try:
                relay.wait(timeout=3)
            except subprocess.TimeoutExpired:
                relay.terminate()
                try:
                    relay.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    relay.kill()
                    relay.wait()
            if thread:
                thread.join(timeout=1)


@contextmanager
def workstation_search(command):
    """Keep one private relay open for the cluster launcher's Agent."""
    with _workstation_connection(command) as (path, _):
        yield path


def _main():
    parser = argparse.ArgumentParser(
        description="Connect the workstation's web_search to a container."
    )
    parser.add_argument("--shared", action="store_true", help=argparse.SUPPRESS)
    actions = parser.add_subparsers(dest="action")
    serve = actions.add_parser(
        "serve", help="Share this workstation's search with the named container"
    )
    serve.add_argument(
        "--ssh-host", required=True, help="SSH host or configured alias of the Docker host"
    )
    serve.add_argument("--container", required=True, help="Running Agent container name or ID")
    args = parser.parse_args()
    if args.action == "serve":
        if args.ssh_host.startswith("-") or not re.fullmatch(
            r"[A-Za-z0-9_@.%:\[\]-]+", args.ssh_host
        ):
            parser.error("Invalid SSH host or alias")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.container):
            parser.error("Invalid Docker container name or ID")
        remote = shlex.join(
            [
                "docker",
                "exec",
                "-i",
                args.container,
                "python3",
                "-u",
                "-m",
                "flagscale_agent.search_relay",
                "--shared",
            ]
        )
        ssh = [
            "ssh",
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=12",
            "-o",
            "ForwardAgent=no",
            "-o",
            "ClearAllForwardings=yes",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
            "--",
            args.ssh_host,
            remote,
        ]
        with _workstation_connection(ssh, require_shared=True) as (_, relay):
            print(
                f"Workstation search connected to {args.container}. "
                "Run flagscale-agent --search-via-local in the container. Press Ctrl-C to stop.",
                file=sys.stderr,
                flush=True,
            )
            relay.wait()
        raise SystemExit(
            "Workstation search connection closed. Run this serve command to reconnect."
        )

    try:
        _serve_container(shared=args.shared)
    except (EOFError, BrokenPipeError):
        pass
    except (OSError, RuntimeError) as exc:
        print(json.dumps({"error": str(exc)}), flush=True)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    try:
        _main()
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except (OSError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from None
