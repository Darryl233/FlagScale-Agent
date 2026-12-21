"""Read-only indexed Megatron input probe for the remote execution helper."""

import json
import os
from pathlib import Path


def inputs(req, *, fingerprint, inside):
    root = Path(req["inputs"])
    framework = Path(req["framework_root"])
    entry = Path(req["entrypoint"])
    if (
        not root.is_absolute()
        or root.resolve() != root
        or not framework.is_absolute()
        or framework.resolve() != framework
        or not entry.is_relative_to(framework)
        or entry.resolve() != entry
        or not entry.is_file()
    ):
        raise ValueError("input or entrypoint outside the authorized roots")
    blend = json.loads(inside(root, req["manifest"]).read_text())
    sources = blend["sources"]
    minimum = req.get("min_sources", 1)
    if (
        type(minimum) is not int
        or minimum < 1
        or blend.get("complete") is not True
        or len(sources) < minimum
    ):
        raise ValueError("complete mixed corpus manifest required")
    tokenizer = inside(root, blend["tokenizer"])
    files = {
        name: fingerprint(inside(tokenizer, name))
        for name in ("config.json", "tokenizer.json", "tokenizer_config.json")
    }
    config = json.loads((tokenizer / "config.json").read_text())
    model = config.get("text_config", config)
    for field in ("hidden_size", "num_attention_heads", "num_experts", "vocab_size"):
        if field in req["model"] and model.get(field) != req["model"][field]:
            raise ValueError("model definition mismatch: " + field)
    if model["num_hidden_layers"] != req["model"]["num_layers"]:
        raise ValueError("model layer count mismatch")
    data = []
    for source in sources:
        prefix = source["prefix"]
        sizes = []
        for suffix in (".idx", ".bin"):
            p = inside(root, prefix + suffix)
            if not p.is_file() or not os.access(p, os.R_OK) or not p.stat().st_size:
                raise ValueError("missing indexed dataset")
            sizes.append([p.stat().st_size, p.stat().st_mtime_ns])
        data.append({"prefix": prefix, "weight": source["weight"], "files": sizes})
    return dict(
        sources=data,
        tokenizer=blend["tokenizer"],
        files=files,
        entry=fingerprint(entry),
        manifest=fingerprint(root / req["manifest"]),
    )
