"""Guard inputs only. No process, file path in /proc or remote host is accessed."""

import shlex

import pytest

from flagscale_agent.react.guard import GuardContext
from flagscale_agent.react.training.routing import EndpointSafety, ProcessScope

# Synthetic examples of preflight scripts submitted via write_file + ssh stdin.
PID_ONE = """echo "pid1=$(docker exec box sh -c 'tr x y </proc/1/cmdline')"\n"""
BATCH = """for p in $gpu_pids; do
    echo "identity=$(tr x y < /proc/$p/cmdline 2>&1 | head -c 10)"
done"""


def verdict(tool, **args):
    ctx = GuardContext(tool_name=tool, tool_args=args, override_reason="ids came from GPU probe")
    return ProcessScope().check_pre(ctx)


@pytest.mark.parametrize(
    "script",
    [
        PID_ONE,
        BATCH,
        "for p in 431 932; do cat /proc/$p/cmdline; done",
        'for p in "$@"; do head "/proc/${p}/environ"; done',
        'while read -r p; do cat "/proc/$p/cmdline"; done',
        'cat "/proc/1/cmdline"',
        "/usr/bin/cat /proc/1/cmdline",
        "cat /proc/201/cmdline /proc/209/cmdline",
        "ssh node 'docker exec box cat /proc/1/cmdline'",
        "printf '%s' \"$(cat /proc/1/cmdline)\"",
        "cat > audit.sh <<'SH'\n" + BATCH + "\nSH",
        "cat <<'SH' > audit.sh\n" + BATCH + "\nSH",
        shlex.join(["ssh", "node", shlex.join(["docker", "exec", "box", "sh", "-lc", BATCH])]),
    ],
)
def test_sensitive_shell_reads_rejected_before_execution_and_when_generated(script):
    for tool, args in (
        ("write_file", dict(path="probe.sh", content=script)),
        ("edit_file", dict(path="probe.sh", new_string=script)),
        ("shell", dict(command=script)),
    ):
        result = verdict(tool, **args)
        assert result and result.action == "block" and not result.overridable
        assert "identity" in result.message and "probe" in result.message


@pytest.mark.parametrize(
    "program",
    [
        "print(open('/proc/1/cmdline','rb').read())",
        "Path('/proc/1/cmdline').read_bytes()",
        "print((Path('/proc') / '1' / 'cmdline').read_text())",
        "for pid in gpu_pids:\n print(open(f'/proc/{pid}/cmdline').read())",
        "[Path(f'/proc/{p}/environ').read_bytes() for p in gpu_pids]",
        "for p in pids:\n print((Path('/proc') / str(p) / 'cmdline').read_bytes())",
    ],
)
def test_sensitive_python_reads(program):
    assert verdict("write_file", path="probe.py", content=program)
    assert verdict("shell", command=shlex.join(["python", "-c", program]))


def test_direct_read_and_native_transport():
    assert verdict("read_file", path="/proc/1/cmdline")
    assert not verdict("read_file", path="/proc/123/cmdline")
    guard = EndpointSafety([ProcessScope()])
    for args in (
        dict(action="submit", jobs={"node": {"argv": ["sh", "-c", BATCH]}}),
        dict(action="probe", transport=["ssh", "node", PID_ONE, "-"]),
    ):
        assert guard.check_all_pre(GuardContext(tool_name="experiment", tool_args=args))
    for args in (
        dict(action="identity", id="test", endpoint="node"),
        dict(action="probe", transport=["ssh", "node", "python", "-B", "-"]),
        dict(action="submit", jobs={"node": {"argv": ["torchrun", "train.py"]}}),
    ):
        assert not guard.check_all_pre(GuardContext(tool_name="experiment", tool_args=args))


@pytest.mark.parametrize(
    "command",
    [
        "for p in $gpu_pids; do cat /proc/$p/comm /proc/$p/stat /proc/$p/status; done",
        "cat /proc/1/comm /proc/self/status",
        "head -c 40 /proc/7319/cmdline",
        'echo "$(tr x y < /proc/$pid/cmdline)"',
        "for p in 896; do cat /proc/$p/cmdline; done",
        "for p in $pids; do cat '/proc/$p/cmdline'; done",
        "for p in $pids; do grep -F '/proc/$p/cmdline' source.txt; done",
        "for rank in 1 2; do cat /proc/$single_pid/cmdline; done",
        "python -c \"print(open(f'/proc/{pid}/cmdline').read())\"",
        "python -c \"for pid in [712]: print(open(f'/proc/{pid}/cmdline').read())\"",
        "python -c \"for pid in pids: print(open(f'/proc/{pid}/comm').read())\"",
        "python -c \"for p in pids: print(f'/proc/{p}/cmdline')\"",
        "echo '$(cat /proc/1/cmdline)'",
        "grep -F '/proc/1/cmdline' probe.sh",
        "cat sample.py # cat /proc/1/cmdline",
        "cat sample.py # $(cat /proc/1/cmdline)",
        "cat /proc/1/cmdline.old",
        "cat > notes.md <<'EOF'\n" + BATCH + "\nEOF",
        "python probe_devices.py --nvidia --samples 2 --interval 5 --container box --inside",
        "python -m torch.distributed.run --nproc-per-node=8 train.py",
    ],
)
def test_explicit_identity_metadata_and_ordinary_text(command):
    assert verdict("shell", command=command) is None


@pytest.mark.parametrize(
    "program",
    [
        "for gpu, pid in records: open(f'/proc/{pid}/cmdline', 'rb')",
        "for [pid, gpu] in records: Path(f'/proc/{pid}/environ').read_bytes()",
        "for gpu, (pid, size) in records: (Path('/proc') / str(pid) / 'cmdline').read_text()",
        "[open(f'/proc/{pid}/cmdline') for pid, _ in records]",
        "for pid, *other in records: open(f'/proc/{pid}/cmdline')",
        "for gpu, pid in [('a', 1)]: open(f'/proc/{pid}/cmdline')",
    ],
)
def test_python_unpacking_guards_reads_at_generation_and_inline_execution(program):
    commands = [
        ("write_file", dict(path="helper.py", content=program)),
        ("shell", dict(command="cat > helper.py <<'PY'\n" + program + "\nPY")),
        ("shell", dict(command="cat > helper.sh <<'SH'\npython - <<'PY'\n" + program + "\nPY\nSH")),
    ]
    for tool, args in commands:
        result = verdict(tool, **args)
        assert result and result.action == "block" and not result.overridable


@pytest.mark.parametrize(
    "program",
    [
        "for gpu, pid in records: open(f'/proc/{pid}/stat')",
        "for gpu, pid in records: print(f'/proc/{pid}/cmdline')",
        "for gpu, pid in records: open(f'/proc/{one_pid}/environ')",
        "for gpu, mode in records: open('/proc/512/cmdline', mode)",
        "for pid, tag in [(512, 'unit')]: open(f'/proc/{pid}/cmdline')",
        "for gpu, (pid, size) in [('a', (923, 1))]: open(f'/proc/{pid}/environ')",
    ],
)
def test_unpacking_keeps_targeted_metadata_and_text(program):
    assert verdict("write_file", path="sample.py", content=program) is None
