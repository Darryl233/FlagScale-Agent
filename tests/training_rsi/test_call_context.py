"""Static call-site context and signature-only probes; no training framework."""

import functools
import inspect
import json

from .test_native import call as call
from .test_runtime import rt as rt


def test_measure_explicit_symbols_get_lexical_conditions_and_call_shape(call, tmp_path):
    src = tmp_path / "search" / "observer.py"
    src.write_text(
        """raise RuntimeError("do not import")
def run():
    comm.exchange(x)
    if comm.get_rank() == 0:
        try:
            comm.exchange(y, group=group)
        finally:
            output(message, flush=flag)
    else:
        output(*pos, **keys)
    output(message) if enabled else output('not an argument name')
"""
    )
    args = dict(input="search/observer.py")
    ordinary = call("measure", "implementation", **args)
    assert "call_sites" not in ordinary
    view = call("measure", "implementation", symbols=["exchange", "output", "absent"], **args)
    assert view["possible_calls"] == {"exchange": [3, 6], "output": [8, 10, 11, 11], "absent": []}
    sites = view["call_sites"]
    assert sites["absent"] == []
    unconditional, conditional = sites["exchange"]
    assert unconditional["conditions"] == []
    assert conditional["scope"] == "run" and conditional["line"] == 6
    assert conditional["conditions"] == [
        {"line": 4, "branch": "then", "test": "comm.get_rank() == 0"}
    ]
    assert conditional["keywords"] == ["group"]
    first, second, left, right = sites["output"]
    assert first["positional_names"] == ["message"] and first["keywords"] == ["flush"]
    assert not first["unpacked"] and second["unpacked"]
    assert second["conditions"][0]["branch"] == "else"
    assert left["conditions"][-1]["branch"] == "then"
    assert right["conditions"][-1]["branch"] == "else"
    assert right["positional_names"] == [None]
    assert "not an argument name" not in json.dumps(view)


def test_definition_gate_does_not_become_runtime_condition(module, tmp_path):
    source = tmp_path / "nested.py"
    source.write_text(
        """if mode:
    def fn():
        if leader:
            if supported():
                library.collect(item)
        return lambda: library.collect(item) if ready else None
"""
    )
    result = module("implementation_identity").inspect_source(source, ["collect"])
    a, b = result["call_sites"]["collect"]
    assert [v["test"] for v in a["conditions"]] == ["leader", "supported()"]
    assert [v["test"] for v in b["conditions"]] == ["ready"]


def test_public_signature_check_never_calls_target_or_returns_arguments(module):
    bind = module("implementation_identity").bind_call

    def target(value, /, *, function, args, kwargs):
        raise AssertionError("signature check invoked the target")

    result = bind(target, "hidden", function=1, args=2, kwargs=3)
    assert result["bound"] is True
    assert result["arguments"] == ["value", "function", "args", "kwargs"]
    assert "hidden" not in json.dumps(result)
    assert bind(target, 1)["bound"] is False
    assert bind(len, "hidden", flush=False)["bound"] is False
    assert bind(functools.partial(target, 1, function=1), args=2, kwargs=3)["bound"] is True


def test_custom_signature_is_only_an_advertised_interface(module):
    bind = module("implementation_identity").bind_call

    def opaque(*args, **kwargs):
        raise AssertionError("never invoke")

    opaque.__signature__ = inspect.Signature()
    assert bind(opaque)["bound"] is True
    assert bind(opaque, extra=1)["bound"] is False
    opaque.__signature__ = object()
    assert bind(opaque)["bound"] is None


def test_previously_discoverable_helpers_are_still_in_the_quick_start(call):
    result = call("research", "helpers", modules=["implementation_identity"])
    recipe = result["measurement/implementation_identity.py"]
    for name in ("manifest", "observe", "inspect_source", "bind_call"):
        assert name + "(" in recipe


def test_unavailable_custom_signature_stays_unknown(module):
    class Provider:
        @property
        def __signature__(self):
            raise RuntimeError("not initialized")

        def __call__(self):
            raise AssertionError("must not invoke")

    result = module("implementation_identity").bind_call(Provider())
    assert result["bound"] is None and result["scope"] == "public_signature"


def test_static_callback_assignments_include_first_arg_calls_without_mapping_keys(call, tmp_path):
    path = tmp_path / "search" / "hooks.py"
    path.write_text(
        """raise RuntimeError("never import")
def around(original, /, *args, **kwargs):
    return original(*args, **kwargs)
def attach():
    target.run = around
    namespace["do_not_include"] = around
    target.bound = partial(around, target.bound)
"""
    )
    result = call("measure", "implementation", input="search/hooks.py")
    [item] = result["direct_callbacks"]
    assert item == dict(
        function="around",
        definition=2,
        first_parameter="original",
        called_at=[3],
        assignments=[dict(line=5, attribute="run"), dict(line=6, attribute=None)],
    )
    assert "do_not_include" not in json.dumps(result)
    match = call("measure", "implementation", input="search/hooks.py", symbols=["run"])
    assert match["direct_callbacks"][0]["assignments"] == [dict(line=5, attribute="run")]
    hidden = call("measure", "implementation", input="search/hooks.py", symbols=["unrelated"])
    assert "direct_callbacks" not in hidden


def test_static_callback_ignores_partial_decorated_nested_or_defaulted(module, tmp_path):
    path = tmp_path / "clean.py"
    path.write_text(
        """def outer(fn):
    def nested():
        fn()
    return nested
@wraps(old)
def decorated(fn):
    return fn()
def preset(fn=old):
    return fn()
def around(fn):
    return fn()
a.step = outer
b.step = decorated
c.step = preset
d.step = partial(around, old)
"""
    )
    assert "direct_callbacks" not in module("implementation_identity").inspect_source(path)
