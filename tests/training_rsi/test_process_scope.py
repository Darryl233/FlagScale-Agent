"""Only guard decisions are evaluated. No shell or remote commands are run."""

import shlex

import pytest

from .test_pasted_roles import agent as agent, paste
from flagscale_agent.react.guard import GuardContext
from flagscale_agent.react.training.routing import ProcessScope

LOOP = 'for p in $(ls /proc | grep -E ^[0-9]+$); do cmd=$(tr "\\0" " " < /proc/$p/cmdline); done'
REMOTE = shlex.join(["ssh", "node", shlex.join(["docker", "exec", "box", "sh", "-lc", LOOP])])
PYTHON = """import os
for pid in os.listdir('/proc'):
    if pid.isdigit():
        print(open(f'/proc/{pid}/cmdline','rb').read()[:80])
"""


def test_training_only_and_transport_retries(agent):
    registry = agent._kernel.deps.guard_registry
    assert "training_process_scope" not in {g.name for g in registry.guards}
    paste(agent, "$training-rsi Inspect only the assigned jobs.")
    registry = agent._kernel.deps.guard_registry
    for tool, args in [
        ("shell", {"command": REMOTE}),
        ("experiment", {"action": "submit", "jobs": {"node": {"argv": ["sh", "-lc", LOOP]}}}),
        ("experiment", {"action": "probe", "transport": ["ssh", "node", LOOP, "-"]}),
    ]:
        ctx = GuardContext(tool_name=tool, tool_args=args)
        for reason in ("", "This is my run", "Already authorized"):
            ctx.override_reason = reason
            v = registry.check_pre(ctx)
            assert v and v.action == "block" and not v.overridable
            assert "identity" in v.message and "probe" in v.message


@pytest.mark.parametrize(
    "text",
    [
        LOOP,
        REMOTE,
        r"""for h in a b; do echo "== $h"; ssh -o BatchMode=yes $h 'docker exec box sh -lc "for p in \$(ls /proc | grep -E ^[0-9]+\$); do cmd=\$(tr \"\\0\" \" \" < /proc/\$p/cmdline | cut -c1-150); case \"\$cmd\" in *mine*) echo \$p;; esac; done"'; done""",
        'for f in /proc/*/cmdline; do cat "$f"; done',
        "python -c \"[open(f'/proc/{p}/cmdline').read() for p in os.listdir('/proc')]\"",
        "python - <<'PY'\nfor pid in gpu_pids: print(open(f'/proc/{pid}/cmdline').read())\nPY",
        "grep -F myjob /proc/[0-9]*/cmdline",
        "cat /proc/*/environ",
        "ls -l /proc/[0-9]*/fd",
        'for d in /proc/[0-9]*; do cat "$d/cmdline"; done',
        f"python3 - <<'PY'\n{PYTHON}PY",
        shlex.join(["python3", "-c", PYTHON]),
        """python - <<'PY'
from pathlib import Path
for d in Path('/proc').iterdir():
    print((d/'cmdline').read_bytes())
PY""",
        """python - <<'PY'
import glob
for name in glob.glob('/proc/[0-9]*/environ'):
    print(open(name, 'rb').read())
PY""",
        "cat > check.sh <<'SH'\n" + LOOP + "\nSH",
    ],
)
def test_bulk_proc_reads(text):
    assert ProcessScope().check_pre(GuardContext(tool_name="shell", tool_args={"command": text}))


def test_generated_code():
    check = ProcessScope().check_pre
    for tool, field in [("write_file", "content"), ("edit_file", "new_string")]:
        for path, text in [("run.sh", LOOP), ("worker.py", PYTHON)]:
            assert check(GuardContext(tool_name=tool, tool_args={"path": path, field: text}))
            assert not check(
                GuardContext(tool_name=tool, tool_args={"path": "notes.md", field: text})
            )


@pytest.mark.parametrize(
    "text",
    [
        "cat /proc/54321/cmdline",
        "grep -F 'cat /proc/*/cmdline' audit.txt",
        "cat sample.py # Avoid /proc/*/cmdline",
        "python -c \"for pid in os.listdir('/proc'): print(open('/proc/self/cmdline').read())\"",
        "readlink /proc/self/fd/3",
        "cat /proc/meminfo",
        "for p in $gpu_pids; do cat /proc/$p/comm /proc/$p/stat /proc/$p/cgroup; done",
        "for p in 12345; do cat /proc/$p/comm; kill -TERM $p; done",
        "nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv",
        "python -c \"import os; print(open('/proc/self/cmdline').read())\"",
        "grep -F '/proc/*/cmdline' src.py",
        "echo 'cat /proc/*/environ'",
        "cat > notes.md <<'EOF'\n" + LOOP + "\nEOF",
        "cat '/proc/*/cmdline'",
        "python -c \"for p in Path('/proc').glob('1234'): print((p/'cmdline').read_bytes())\"",
        "for d in /proc/*; do echo test; done; cat $d/cmdline",
        "cat /proc/[0-9]*/stat",
        "ls /proc; cat /proc/$pid/cmdline",
    ],
)
def test_targeted_identity_and_normal_research(text):
    assert (
        ProcessScope().check_pre(GuardContext(tool_name="shell", tool_args={"command": text}))
        is None
    )
