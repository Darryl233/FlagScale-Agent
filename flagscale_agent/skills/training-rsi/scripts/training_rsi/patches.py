"""Materialize explicit, scoped edits to individual Python modules without editing the checkout."""

from __future__ import annotations

from difflib import unified_diff
from hashlib import sha256

from .task import require


def freeze(spec, root):
    module = spec["module"]
    require(all(part.isidentifier() for part in module.split(".")), "invalid module")
    path = (root / spec["source"]).resolve(strict=True)
    require(path.name == module.split(".")[-1] + ".py", "expected a Python leaf module")
    original = path.read_bytes()
    before = original.decode()
    after = before
    for edit in spec["replace"]:
        old = edit["before"]
        require(old and after.count(old) == 1, f"ambiguous or missing patch context in {module}")
        after = after.replace(old, edit["after"], 1)
    return from_text(module, before, after, spec)


def from_text(module, before, after, spec):
    original = before.encode()
    require(after != before, "empty patch")
    compile(after, module, "exec")
    path = module.split(".")[-1] + ".py"
    diff = "".join(
        unified_diff(
            before.splitlines(True),
            after.splitlines(True),
            fromfile="a/" + path,
            tofile="b/" + path,
        )
    )
    return dict(
        module=module,
        original_sha256=sha256(original).hexdigest(),
        patched_sha256=sha256(after.encode()).hexdigest(),
        text=after,
        diff=diff,
        observation=spec["observation"],
        extra_gib=spec.get("extra_gib"),
        level=spec.get("level", "kernel"),
        requires=spec.get("requires", []),
        conflicts=spec.get("conflicts", []),
    )


def candidates(task, plan):
    for name, patch in task["search"].get("patches", {}).items():
        if plan["edits"].get("patch") == name:
            continue
        yield dict(
            name=name,
            type="compute",
            level=patch["level"],
            source=patch["module"],
            observation=patch["observation"],
            extra_gib=patch["extra_gib"],
            requires=patch["requires"],
            conflicts=patch["conflicts"],
            edits={"patch": name},
        )
