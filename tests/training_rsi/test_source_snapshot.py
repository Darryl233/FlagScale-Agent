"""Only synthetic source files and a local Python transport."""

import sys
from types import SimpleNamespace

import pytest

from .test_native import call as call
from .test_runtime import rt as rt


@pytest.fixture
def source_args(rt, tmp_path):
    folder = tmp_path / "source-dir"
    folder.mkdir()
    first = folder / "entry.py"
    first.write_text(
        "raise AssertionError('must not import')\nclass Example:\n    field: bool=True\n    def run(self):\n        parser.add_argument('--field', '-f')\n"
    )
    (folder / "link.py").symlink_to(first)
    (folder / "invalid.py").write_text("invalid: =")
    return dict(
        id="inventory",
        directory="search",
        transport=[sys.executable, "-I", "-B", "-"],
        python_files={p.stem: str(p) for p in folder.glob("*.py")}
        | {"missing": str(folder / "absent.py")},
    )


def test_snapshot_is_one_read_not_a_claim_of_runtime_effect(call, source_args, rt, monkeypatch):
    result = call(
        "experiment", "source", **source_args, symbols=["run", "--field", "field", "unknown"]
    )
    assert set(result["unresolved"]) == {"missing", "invalid", "link"}
    assert set(result["available"]) == {"entry", "invalid"}
    assert result["matches"] == dict(
        run=[["entry", "def", 4, 5]],
        field=[["entry", "annotation", 3, 3]],
        unknown=[],
        **{"--field": [["entry", "option", 5, 5]]},
    )
    monkeypatch.setattr("subprocess.run", lambda *a, **kw: pytest.fail("must not rerun"))
    ref = result["ref"]
    assert call("experiment", "source", ref=ref, symbols=["-f"])["matches"]["-f"] == [
        ["entry", "option", 5, 5]
    ]
    path = rt.store.root / result["index"]
    (path.parent / result["files"]["entry"]["filename"]).write_text("changed")
    call("experiment", "source", ref=ref, error="snapshot file changed")
    path.write_text("{}")
    call("experiment", "source", ref=ref, error="source index changed")


def test_snapshot_rejects_out_of_scope_requests_before_transport(
    call, source_args, rt, monkeypatch
):
    monkeypatch.setattr("subprocess.run", lambda *a, **kw: pytest.fail("not permitted"))
    for files in (
        {"../out": "/entry.py"},
        {"bad": "relative.py"},
        {"bad": "/src/../other.py"},
        {"bad": "/etc/file"},
    ):
        call(
            "experiment",
            "source",
            **dict(source_args, python_files=files),
            error="expected"
            if "bad" in files and ".." not in files["bad"]
            else ("non-canonical" if "bad" in files else "simple"),
        )
    rt.actor = "worker"
    rt.ledger = SimpleNamespace(get=lambda _: None)
    call("experiment", "source", **source_args, error="writable contract")
