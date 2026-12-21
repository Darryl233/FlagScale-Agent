import importlib
import sys
from pathlib import Path

import pytest
import yaml

from flagscale_agent.tools.training_rsi.__main__ import main
from flagscale_agent.tools.training_rsi.adapters.observe import Overlay
from flagscale_agent.tools.training_rsi.microbench import probe
from flagscale_agent.tools.training_rsi.patches import freeze
from flagscale_agent.tools.training_rsi.state import publish


def test_overlay_module_and_bundle(tmp_path, monkeypatch):
    module = "rsi_test_module"
    target = tmp_path / (module + ".py")
    original = "def f(x):\n    return x + x\n"
    target.write_text(original)
    spec = dict(
        module=module,
        source=target.name,
        replace=[dict(before="x + x", after="2 * x")],
        observation="test",
        extra_gib=[0, 0],
    )
    info = freeze(spec, tmp_path)
    overlay = tmp_path / "variant.py"
    publish(overlay, info["text"])
    loader = Overlay(info, overlay)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(sys, "meta_path", [loader, *sys.meta_path])
    try:
        patched = importlib.import_module(module)
        assert Path(patched.__file__) == overlay and patched.f(3) == 6
    finally:
        sys.modules.pop(module, None)
    assert target.read_text() == original
    task = yaml.safe_load(
        (Path(__file__).parents[2] / "examples/training_rsi/task.yaml").read_text()
    )
    task["replay"]["cases"][0]["trace"] = {"opportunities": []}
    task["replay"]["cases"][-1]["edits"] = {"patch": "fusion"}
    task["search"]["patches"] = {"fusion": spec}
    publish(tmp_path / "case.yaml", task)
    assert main(["run", str(tmp_path / "case.yaml"), "--root", str(tmp_path / "run")]) == 0
    assert main(["export", str(tmp_path / "run"), "--out", str(tmp_path / "out")]) == 0
    assert "+    return 2 * x" in (tmp_path / "out/reproduce/changes.patch").read_text()
    target.write_text(original + "# change")
    with pytest.raises(ImportError, match="wrong base"):
        loader.find_spec(module)
    target.write_text(original * 2)
    with pytest.raises(ValueError, match="ambiguous"):
        freeze(spec, tmp_path)


def test_probe():
    def run(candidate):
        return probe(
            lambda x: 2 * x,
            candidate,
            lambda: ([3], {}),
            lambda a, b: a == b,
            lambda: None,
            signature={"shape": [], "dtype": "int"},
            warmup=1,
            repeats=3,
        )

    result = run(lambda x: x + x)
    assert result["scope"] == "microbenchmark"
    assert len(result["samples_ms"][0]) == 3
    with pytest.raises(ValueError, match="numerics"):
        run(lambda x: 3 * x)
