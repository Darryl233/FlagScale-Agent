"""Exercise the final argv boundary without starting training or using SSH."""

import json
import shlex
import subprocess
import sys

import pytest

from .conftest import script_path


def test_probe_preserves_boundaries_and_exit(tool, tmp_path):
    args = ["--", "--exit-code", "2", "--flag", "a b", "a\nb", "α", "", "--flag", "$v", "*", "'"]
    source, out = tmp_path / "spec.json", tmp_path / "node"
    source.write_text(json.dumps(args))
    tool("argv_probe", "--exit-code", 31, source, out, "--", *args, code=31)
    result = json.loads(out.read_text())
    assert result["match"] and result["first_difference"] is None
    assert result["expected"] == result["received"]
    assert result["requested_exit"] == 31
    assert "--flag" not in out.read_text()
    tool("argv_probe", source, out, "--", "changed", code=2)
    assert result == json.loads(out.read_text())


@pytest.mark.parametrize(
    "expected,actual,index",
    [
        ([], [], None),
        ([""], [], 0),
        ([], [""], 0),
        (["a", "a", "b"], ["a", "b", "a"], 1),
    ],
)
def test_probe_order_and_empty_args(module, expected, actual, index):
    result = module("argv_probe").compare(expected, actual)
    assert result["first_difference"] == index
    assert (result["expected"] == result["received"]) == (index is None)


def test_syntax_valid_multiline_command_loses_arguments(tmp_path):
    args = ["--kind", ":"]
    source, out = tmp_path / "args.json", tmp_path / "node"
    source.write_text(json.dumps(args))
    command = [
        sys.executable,
        str(script_path("argv_probe")),
        "--exit-code",
        "17",
        str(source),
        str(out),
        "--",
    ]
    # The shell accepts these lines and ':' masks the first command's failure.
    script = shlex.join(command) + " --kind\n:\n"
    subprocess.run(["sh", "-n", "-c", script], check=True)
    subprocess.run(["sh", "-c", script], check=True)
    result = json.loads(out.read_text())
    assert not result["match"] and result["first_difference"] == 1
    assert result["received"]["count"] == 1 and result["requested_exit"] == 17


def test_invalid_expected_or_separator_creates_no_receipt(tool, tmp_path):
    source, out = tmp_path / "invalid", tmp_path / "out"
    source.write_text('["arg", 23]')
    tool("argv_probe", source, out, "--", code=2)
    source.write_text("[]")
    tool("argv_probe", source, out, code=2)
    assert not out.exists()
