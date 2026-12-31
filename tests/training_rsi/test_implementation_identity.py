"""Check implementation identities without relying on a training framework."""

import hashlib
import importlib
import runpy
import sys

import pytest


def test_hooks_follow_the_actual_main_namespace(module, tmp_path, monkeypatch):
    hooks = module("implementation_identity")
    package = tmp_path / "fixture_rsi"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "entry.py").write_text(
        "def get_batch(*, step): return step\n"
        "def loss(value): return value + 1\n"
        "def forward(step):return loss(get_batch(step=step))\n"
        "if __name__=='__main__': answer=run_step(forward)\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        imported = importlib.import_module("fixture_rsi.entry")
        imported.get_batch = lambda **kw: -1
        calls = []

        def capture(original, *args, **kwargs):
            calls.append(original.__name__)
            return original(*args, **kwargs)

        def step(actual):
            assert actual.__globals__ is not vars(imported)
            assert actual.__code__.co_filename == imported.forward.__code__.co_filename
            with hooks.hook_globals(actual, dict(get_batch=capture, loss=capture)) as counts:
                result = actual(2)
                assert imported.forward(2) == 0
            assert counts == dict(get_batch=1, loss=1)
            assert actual(3) == 4 and calls == ["get_batch", "loss"]
            return result

        with pytest.warns(RuntimeWarning, match="found in sys.modules"):
            result = runpy.run_module(
                "fixture_rsi.entry",
                init_globals={"run_step": step},
                run_name="__main__",
                alter_sys=True,
            )
        assert result["answer"] == 3
    finally:
        for name in ("fixture_rsi.entry", "fixture_rsi"):
            sys.modules.pop(name, None)


def test_hook_failure_never_leaves_a_partial_binding(module):
    hooks = module("implementation_identity")
    ns = {}
    exec("def a():return 1\ndef f():return a()", ns)
    original = ns["a"]

    def bad(func):
        raise LookupError("boom")

    with pytest.raises(ValueError, match="missing"):
        with hooks.hook_globals(ns["f"], {"a": bad, "absent": bad}):
            pass
    assert ns["a"] is original
    with pytest.raises(LookupError, match="boom"):
        with hooks.hook_globals(ns["f"], {"a": bad}):
            ns["f"]()
    assert ns["a"] is original
    with pytest.raises(RuntimeError, match="another writer"):
        with hooks.hook_globals(ns["f"], {"a": bad}):
            ns["a"] = bad
    assert ns["a"] is bad


def test_live_binding_differs_from_call_and_detects_file_replacement(tmp_path, module):
    engine = module("implementation_identity")
    path = tmp_path / "active.py"
    source = (
        "def observe_step(): return 'unused'\n"
        "def observe_step(): return capture(__file__)\n"
        "class Other:\n"
        "    def observe_step(self): return None\n"
        "if False: observe_step()\n"
    )
    path.write_text(source)
    ns = {"capture": engine.observe, "__file__": str(path), "__name__": "test"}
    exec(compile(source, str(path), "exec", dont_inherit=True), ns)
    loaded = ns["observe_step"]
    expected = hashlib.sha256(source.encode()).hexdigest()
    info = engine.inspect_source(path, ["observe_step", "absent"])
    assert info["possible_calls"] == {"observe_step": [5], "absent": []}
    assert info["repeated_definitions"] == {"observe_step": [1, 2]}
    assert info["definitions"]["Other.observe_step"] == [4]
    before = engine.observe(path, function=loaded, expected_sha256=expected)
    assert before["digest_matches"] and before["mode"] == "binding"
    assert before["line"] == 2 and before["code_matches_source"]
    actual = loaded()
    assert actual["mode"] == "entry" and actual["name"] == "observe_step"
    assert actual["same_path"] and actual["code_matches_source"]
    path.write_text(source.replace("capture(__file__)", "None"))
    changed = engine.observe(path, function=loaded, expected_sha256=expected)
    assert not changed["digest_matches"] and not changed["code_matches_source"]
    assert loaded()["code_matches_source"] is False
    stale = engine.observe(path, function=ns["Other"]().observe_step, expected_sha256=expected)
    assert not stale["digest_matches"] and stale["code_matches_source"]


def test_same_source_in_wrong_module_does_not_claim_a_match(tmp_path, module):
    engine = module("implementation_identity")
    source = "def hook(): return 1"
    path = tmp_path / "copy.py"
    path.write_text(source)
    ns = {"__name__": "original"}
    exec(compile(source, str(tmp_path / "original.py"), "exec"), ns)
    actual = engine.observe(path, function=ns["hook"])
    assert actual["same_path"] is False and actual["code_matches_source"] is None
    with pytest.raises(ValueError, match="Python function"):
        engine.observe(path, function=len)


def test_manifest_tracks_patch_and_settings_independently_of_directory(tmp_path, module):
    engine = module("implementation_identity")
    base, patch = tmp_path / "base.py", tmp_path / "override.py"
    base.write_text("def run(): pass\n")
    patch.write_text("original\n")
    files = {"entry": base, "override": patch}
    before = engine.manifest(files, {"size": 256})
    patch.write_text("revised\n")
    after = engine.manifest(files, {"size": 256})
    assert before["digest"] != after["digest"]
    assert before["files_digest"] != after["files_digest"]
    assert before["settings_digest"] == after["settings_digest"]
    assert before["files_sha256"]["entry"] == after["files_sha256"]["entry"]
    tuned = engine.manifest(files, {"size": 512})
    assert tuned["digest"] != after["digest"]
    assert tuned["settings_digest"] != after["settings_digest"]
    assert tuned["files_digest"] == after["files_digest"]
    other = tmp_path / "different_location.py"
    other.write_bytes(patch.read_bytes())
    copied = engine.manifest({"override": other, "entry": base}, {"size": 256})
    assert copied["paths"] != after["paths"] and copied["digest"] == after["digest"]
    patch.unlink()
    with pytest.raises(ValueError, match="regular"):
        engine.manifest(files)
