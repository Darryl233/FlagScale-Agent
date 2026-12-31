"""Check Python definitions, static calls, live bindings and explicit call-site observations.

Quick start
identity = manifest({"entry": entry_path, "hook": hook_path}, effective_settings)
# Keep every setting affecting execution. Store run metadata separately (job name, log path).
# Save the full manifest per endpoint. Report identity["digest"] as the implementation digest.
observe(path, function=original)  # omit function to record entry inside a call
inspect_source(path, ["all_reduce", "log"])["call_sites"]  # lexical branches and argument names
bind_call(original, message, flush=False)  # public signature only, no target invocation
# With runpy or -m, hook the function the loop actually received, not an imported copy.
# with hook_globals(actual_forward, {"get_batch": around}) as counts: run_update()
# around(original, *args, **kwargs) must call the supplied original. Check counts afterwards.
"""

import ast
import hashlib
import inspect
import json
import re
import sys
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from types import CodeType


def _read(path):
    path = Path(path).absolute()
    if path.is_symlink() or not path.is_file():
        raise ValueError("provide a regular Python source file")
    source = path.read_bytes()
    return source, dict(path=str(path), sha256=hashlib.sha256(source).hexdigest())


@contextmanager
def hook_globals(caller, hooks):
    """Temporarily wrap named globals in one live Python function's namespace.

    For synchronous, exclusive use of this namespace. This affects every caller sharing
    the dictionary. A count only proves entry into the wrapper. Previously captured
    references, attributes and closures may bypass it.
    """
    if not inspect.isfunction(caller) or not isinstance(hooks, dict) or not hooks:
        raise ValueError("supply the live Python caller and a nonempty mapping of hooks")
    namespace = caller.__globals__
    originals, wrappers, counts = {}, {}, {}

    def bind(name, original, around):
        @wraps(original)
        def wrapped(*args, **kwargs):
            counts[name] += 1
            return around(original, *args, **kwargs)

        return wrapped

    for name, around in hooks.items():
        if not isinstance(name, str) or not name.isidentifier() or not callable(around):
            raise ValueError("expected Python names and callable hooks")
        original = namespace.get(name)
        if not inspect.isfunction(original):
            raise ValueError(f"{name}: missing Python function in caller globals")
        originals[name] = original
        wrappers[name] = bind(name, original, around)
        counts[name] = 0
    namespace.update(wrappers)
    try:
        yield counts
    finally:
        changed = []
        for name, wrapper in wrappers.items():
            if namespace.get(name) is wrapper:
                namespace[name] = originals[name]
            else:
                changed.append(name)
        if changed and sys.exc_info()[0] is None:
            raise RuntimeError(f"binding changed by another writer: {changed}")


def _canonical(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def manifest(files, settings=None):
    """Hash explicit components by stable name. Verify live bindings separately with observe."""
    if (
        not isinstance(files, dict)
        or not files
        or not all(isinstance(key, str) and key.strip() for key in files)
    ):
        raise ValueError("provide a nonempty mapping of component names to file paths")
    if settings is not None and not isinstance(settings, dict):
        raise ValueError("settings must be a JSON object")
    components = {name: _read(path)[1] for name, path in files.items()}
    identity = {
        "files_sha256": {name: row["sha256"] for name, row in components.items()},
        "settings": settings if settings is not None else {},
    }

    encoded = _canonical(identity)
    frozen = json.loads(encoded)
    return {
        "digest": hashlib.sha256(encoded).hexdigest(),
        "files_digest": hashlib.sha256(_canonical(frozen["files_sha256"])).hexdigest(),
        "settings_digest": hashlib.sha256(_canonical(frozen["settings"])).hexdigest(),
        "paths": {name: row["path"] for name, row in components.items()},
        **frozen,
    }


def bind_call(function, /, *args, **kwargs):
    """Try only the advertised signature, including wrappers and custom __signature__."""
    result = dict(scope="public_signature", bound=None)
    try:
        signature = inspect.signature(function)
    except Exception:  # A callable may supply a failing __signature__ descriptor.
        return dict(result, reason="signature unavailable")
    result["parameters"] = list(signature.parameters)
    try:
        binding = signature.bind(*args, **kwargs)
    except TypeError as exc:
        return dict(result, bound=False, reason=str(exc))
    return dict(result, bound=True, arguments=list(binding.arguments))


def _direct_callbacks(tree, names):
    """Find bare assignments of functions that call their first positional parameter."""
    targets = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Name):
            continue
        for target in node.targets:
            if not isinstance(target, (ast.Attribute, ast.Subscript)):
                continue
            attr = getattr(target, "attr", None)  # Never disclose mapping keys.
            if names is None or attr in names or node.value.id in names:
                targets.setdefault(node.value.id, []).append(dict(line=node.lineno, attribute=attr))

    class Uses(ast.NodeVisitor):
        def visit_Call(self, node):
            if isinstance(node.func, ast.Name) and node.func.id == first:
                sites.append(node.lineno)
            self.generic_visit(node)

        def skip(self, node):
            pass

        visit_FunctionDef = visit_AsyncFunctionDef = visit_Lambda = visit_ClassDef = skip

    for fn in tree.body:
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if fn.name not in targets or fn.decorator_list:
            continue
        args = fn.args.posonlyargs + fn.args.args
        if len(args) <= len(fn.args.defaults):
            continue
        first, sites = args[0].arg, []
        visitor = Uses()
        for statement in fn.body:
            visitor.visit(statement)
        if sites:
            yield dict(
                function=fn.name,
                definition=fn.lineno,
                first_parameter=first,
                called_at=sites,
                assignments=targets[fn.name],
            )


class ManifestIndex:
    """Contrast printed manifests only when they reproduce the recorded digest."""

    def __init__(self):
        self.count = 0
        self.invalid = False
        self.digest = None
        self.fields = {}

    def add(self, event):
        self.count += 1
        try:
            identity = {k: event[k] for k in ("files_sha256", "settings")}
            digest = hashlib.sha256(_canonical(identity)).hexdigest()
            if (
                self.digest not in (None, digest)
                or event.get("digest") != digest
                or not all(isinstance(v, dict) for v in identity.values())
                or not identity["files_sha256"]
                or not all(
                    isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v)
                    for v in identity["files_sha256"].values()
                )
            ):
                self.invalid = True
            elif not self.digest:
                self.digest = digest
                self.fields = {
                    k: {name: _canonical(v) for name, v in values.items()}
                    for k, values in identity.items()
                }
        except (KeyError, TypeError, ValueError, RecursionError, OverflowError):
            self.invalid = True

    def compare(self, other, before, after):
        if not (self.count or other.count or self.invalid or other.invalid):
            return None
        for index, markers in ((self, before), (other, after)):
            if index.invalid or len(markers) != 1 or index.digest != markers[0]["digest"]:
                return {"verified": False, "scope": "missing, inconsistent or unbound manifest"}
        result = dict(verified=True, reports=[self.count, other.count])
        for name in self.fields:
            a, b = self.fields[name], other.fields[name]
            changed = {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)}
            keys = sorted(k for k in changed if re.fullmatch(r"[a-zA-Z_]\w{0,95}", k))
            result[name] = dict(changed_count=len(changed), changed_keys=keys)
        return result


def direct_callback_lines(source):
    """Inspect a complete in-memory draft, without reading its target or executing it."""
    if not isinstance(source, str) or "def " not in source:
        return []
    try:
        return sorted(
            {
                site["line"]
                for callback in _direct_callbacks(ast.parse(source), None)
                for site in callback["assignments"]
            }
        )
    except (SyntaxError, ValueError, RecursionError, OverflowError):
        return []


def inspect_source(path, symbols=None):
    """List definition lines and possible calls by final name. No execution or import."""
    if symbols is not None and (
        not isinstance(symbols, (tuple, list))
        or not all(isinstance(name, str) and name.isidentifier() for name in symbols)
    ):
        raise ValueError("symbols must be a list of unqualified Python identifiers")
    source, info = _read(path)
    names = None if symbols is None else set(symbols)
    definitions = {}
    calls = {name: [] for name in symbols or []}
    sites = {name: [] for name in calls}

    class Index(ast.NodeVisitor):
        scope = ()
        conditions = ()

        def definition(self, node):
            previous, self.conditions = self.conditions, ()
            self.scope += (node.name,)
            if names is None or node.name in names:
                definitions.setdefault(".".join(self.scope), []).append(node.lineno)
            self.generic_visit(node)
            self.scope = self.scope[:-1]
            self.conditions = previous

        def visit_Lambda(self, node):
            previous, self.conditions = self.conditions, ()
            self.generic_visit(node)
            self.conditions = previous

        def visit_If(self, node):
            self.visit(node.test)
            for branch, body in (("then", node.body), ("else", node.orelse)):
                self.conditions += ((node, branch),)
                for child in body if isinstance(body, list) else [body]:
                    self.visit(child)
                self.conditions = self.conditions[:-1]

        visit_IfExp = visit_If
        visit_ClassDef = visit_FunctionDef = visit_AsyncFunctionDef = definition

        def visit_Call(self, node):
            target = node.func
            name = getattr(target, "id", None) or getattr(target, "attr", None)
            if name and (names is None or name in names):
                calls.setdefault(name, []).append(node.lineno)
                if name in sites:
                    conditions = []
                    for parent, arm in self.conditions:
                        test = parent.test
                        hidden = any(
                            isinstance(x, ast.Constant) and isinstance(x.value, (str, bytes))
                            for x in ast.walk(test)
                        )
                        conditions.append(
                            dict(
                                line=parent.lineno,
                                branch=arm,
                                test=None if hidden else ast.unparse(test),
                            )
                        )
                    sites[name].append(
                        dict(
                            scope=".".join(self.scope),
                            line=node.lineno,
                            conditions=conditions,
                            positional_names=[
                                a.id if isinstance(a, ast.Name) else None for a in node.args
                            ],
                            keywords=[k.arg for k in node.keywords if k.arg],
                            unpacked=any(isinstance(a, ast.Starred) for a in node.args)
                            or any(k.arg is None for k in node.keywords),
                        )
                    )
            self.generic_visit(node)

    tree = ast.parse(source, filename=str(path))
    Index().visit(tree)
    if callbacks := list(_direct_callbacks(tree, names)):
        info.update(
            direct_callbacks=callbacks,
            callback_scope="仅按名称匹配直接赋值和首参调用。若首参应为原函数，核实由谁传入。"
            "hook_globals 可在实际调用者的全局命名空间显式绑定。"
            "普通回调也可能符合此形式。未验证实际绑定与执行。",
        )
    if sites:
        info.update(
            call_sites=sites,
            call_scope="仅按名称末段列出同一作用域的 if 分支。含字符串的条件只保留行号和分支。未解析目标、展开参数或验证实际执行和参与者。",
        )
    return dict(
        **info,
        definitions=definitions,
        possible_calls=calls,
        repeated_definitions={k: v for k, v in definitions.items() if len(v) > 1},
    )


def _codes(code):
    yield code
    for value in code.co_consts:
        if isinstance(value, CodeType):
            yield from _codes(value)


def observe(path, *, function=None, expected_sha256=None):
    """Check an explicit Python binding, or call from inside a function to record entry.

    Only the supplied source file is read. Compares compiled code in this interpreter,
    without executing the file. Does not check closures, defaults, globals or callees.
    Capture once outside the timed window or in a separate diagnostic run.
    """
    if function is None:
        frame = sys._getframe(1)
        code, module = frame.f_code, frame.f_globals.get("__name__")
        del frame
        if code.co_name == "<module>":
            raise ValueError("record entry inside the observed function, or pass function=")
        mode = "entry"
    else:
        code = getattr(function, "__code__", None)
        if not isinstance(code, CodeType):
            raise ValueError("expected a Python function or bound method")
        mode, module = "binding", function.__module__
    source, info = _read(path)
    same_path = Path(code.co_filename).absolute() == Path(info["path"])
    matches = None
    if same_path:
        compiled = compile(source, code.co_filename, "exec", dont_inherit=True)
        matches = any(
            item.co_firstlineno == code.co_firstlineno and item == code for item in _codes(compiled)
        )
    return dict(
        **info,
        mode=mode,
        module=module,
        name=getattr(code, "co_qualname", code.co_name),
        line=code.co_firstlineno,
        loaded_path=code.co_filename,
        same_path=same_path,
        code_matches_source=matches,
        digest_matches=None if expected_sha256 is None else expected_sha256 == info["sha256"],
    )
