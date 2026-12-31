"""File mutations in a single model response must not overwrite sibling edits."""

import os
from threading import Barrier
from types import SimpleNamespace

import pytest

from flagscale_agent.react.tool_executor import ToolExecutor
from flagscale_agent.react.tools import ToolRegistry
from flagscale_agent.react.tools.edit_file import EditFileTool
from flagscale_agent.react.tools.read_file import ReadFileTool
from flagscale_agent.react.tools.write_file import WriteFileTool


def _call(name, path, **args):
    return {"name": name, "arguments": {"path": str(path), **args}}


def _batch(registry, *calls):
    return ToolExecutor(SimpleNamespace(tool_registry=registry)).execute_batch(list(calls))


@pytest.mark.parametrize("alias", ["relative", "symlink", "hardlink"])
def test_same_file_edits_keep_both_changes_and_see_earlier_output(tmp_path, monkeypatch, alias):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "report.md"
    path.write_text("table-old\nresult-old\n")
    link = tmp_path / "link.md"
    if alias == "relative":
        link = "./report.md"
    elif alias == "symlink":
        link.symlink_to(path)
    else:
        os.link(path, link)
    registry = ToolRegistry()
    registry.register(EditFileTool())
    registry.register(ReadFileTool())
    result = _batch(
        registry,
        _call("edit_file", path, old_string="table-old", new_string="table-new"),
        _call(
            "edit_file", link, old_string="result-old", new_string="verified result\nextra evidence"
        ),
        _call("edit_file", path, old_string="table-new\nverified", new_string="complete\nverified"),
        _call("read_file", path, numbered=False),
    )
    assert all(r.startswith("Successfully edited") for r in result[:3])
    expected = "complete\nverified result\nextra evidence"
    assert path.read_text() == expected + "\n"
    assert expected in result[3]


def test_new_file_write_append_and_edit_preserve_order_and_original_result_slots(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    registry = ToolRegistry()
    registry.register(EditFileTool())
    registry.register(WriteFileTool())
    target = tmp_path / "notes.md"
    create = _call("write_file", target, content="first")
    results = _batch(
        registry,
        create,
        create,
        _call("write_file", "./notes.md", content=" second", mode="append"),
        _call("edit_file", target, old_string="first second", new_string="done"),
    )
    assert results[0].startswith("Wrote ") and results[1].startswith("[DEDUP:")
    assert results[2].startswith("Appended ") and results[3].startswith("Successfully edited")
    assert target.read_text() == "done"


def test_independent_file_and_read_only_calls_can_overlap(tmp_path):
    sync = Barrier(4, timeout=5)

    class Registry:
        def execute(self, name, **kwargs):
            if kwargs["tag"] != "after":
                sync.wait()
            return kwargs["tag"]

    path = tmp_path / "target"
    other = tmp_path / "other"
    read = tmp_path / "read"
    results = _batch(
        Registry(),
        _call("edit_file", path, tag="first"),
        _call("write_file", path, tag="after"),
        _call("write_file", other, tag="unrelated"),
        _call("read_file", read, tag="reader-1"),
        _call("read_file", read, tag="reader-2"),
    )
    assert results == ["first", "after", "unrelated", "reader-1", "reader-2"]
