"""Extract data dependencies from versioned evidence or PyTorch execution traces."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def explicit(events, links, gaps):
    readers = defaultdict(list)
    writers = defaultdict(list)
    overwrites = defaultdict(list)
    for row in events:
        info = row.get("evidence", {})
        for key, index in (("reads", readers), ("writes", writers), ("overwrites", overwrites)):
            values = info.get(key, [])
            if not isinstance(values, list) or not all(isinstance(v, str) and v for v in values):
                raise ValueError("tensor references must be lists of versioned names")
            for token in set(values):
                index[row["scope"], row["rank"], token].append(row["id"])
    for key in sorted(readers.keys() | writers.keys() | overwrites.keys()):
        if len(writers[key]) != 1:
            gaps.append(dict(tensor=key, reason="missing_or_multiple_tensor_writers"))
            continue
        source = writers[key][0]
        for target in readers[key]:
            if source != target:
                links.append(
                    dict(
                        src=source,
                        dst=target,
                        kind="tensor_RAW",
                        tensor=key,
                        boundary="finish_start",
                    )
                )
        if len(overwrites[key]) > 1:
            gaps.append(dict(tensor=key, reason="ambiguous_storage_reuse"))
            continue
        for target in overwrites[key]:
            for src in [source, *readers[key]]:
                if src != target:
                    links.append(
                        dict(
                            src=src,
                            dst=target,
                            kind="tensor_WAW" if src == source else "tensor_WAR",
                            tensor=key,
                            boundary="finish_start",
                        )
                    )


def tensors(port):
    # PyTorch ExecutionTraceObserver leaf: tensor id, storage id, offset,
    # element count, element size and device. Never treat shape lists as IDs.
    def walk(value):
        if not isinstance(value, list):
            return
        if len(value) == 6 and all(type(v) is int for v in value[:5]) and isinstance(value[5], str):
            if value[1] and value[3] > 0:
                yield (value[5], value[1]), (value[2], value[3], value[4])
            return
        for child in value:
            yield from walk(child)

    for typ, value in zip(port["types"], port["values"]):
        if "Tensor" in typ:
            yield from walk(value)


def execution(events, scope, path, links, gaps):
    nodes = json.loads(Path(path).read_text())["nodes"]
    match = defaultdict(list)
    gpu = defaultdict(list)
    for event in events:
        if event["scope"] != scope:
            continue
        if event.get("category") == "cpu_op" and event.get("rf_id"):
            match[event["rf_id"]].append(event)
        elif event.get("external_id") and event.get("category") in (
            "kernel",
            "gpu_memcpy",
            "gpu_memset",
            "gpu_kernel",
        ):
            gpu[event["external_id"]].append(event)
    # Only one level of nested ATen calls can represent the work.
    matched = {}
    for node in nodes:
        attrs = {a["name"]: a["value"] for a in node.get("attrs", [])}
        rows = match.get(str(attrs.get("rf_id")), [])
        if not rows:
            continue
        if len(rows) != 1 or rows[0]["name"] != node["name"]:
            gaps.append(dict(reason="execution_record_mismatch", node=node["id"]))
            continue
        matched[node["id"]] = (rows[0], node, attrs)
    if not matched:
        gaps.append(dict(reason="no_matched_execution_records", scope=scope))
        return
    outer = [r for r in matched.values() if r[1].get("ctrl_deps") not in matched]
    outer.sort(key=lambda triple: triple[0]["start_ns"])
    versions = {}
    invalid = set()
    for host, node, attrs in outer:
        inputs = list(tensors(node["inputs"]))
        outputs = list(tensors(node["outputs"]))
        accesses = inputs + outputs
        if not accesses:
            continue
        device = any(key[0].split(":")[0] != "cpu" for key, _ in accesses)
        event = host
        if device:
            kernels = gpu.get(host.get("external_id"), [])
            if len(kernels) != 1:
                gaps.append(dict(event=host["id"], reason="execution_kernel_binding_required"))
                invalid.update(k for k, _ in outputs)
                continue
            event = kernels[0]

        def link(previous, kind, key, event=event):
            if previous["id"] == event["id"]:
                return
            if previous["start_ns"] + previous["duration_ns"] > event["start_ns"]:
                gaps.append(
                    dict(reason="overlapping_storage_access", events=[previous["id"], event["id"]])
                )
                return
            links.append(
                dict(
                    src=previous["id"],
                    dst=event["id"],
                    kind=kind,
                    boundary="finish_start",
                    storage=key,
                    scope=scope,
                )
            )

        for key, region in inputs:
            if key in invalid:
                gaps.append(
                    dict(event=event["id"], reason="unresolved_storage_version", storage=key)
                )
                continue
            if key not in versions:
                gaps.append(dict(event=event["id"], reason="input_outside_capture", storage=key))
                continue
            previous, identity, consumers = versions[key]
            if region != identity:
                gaps.append(dict(event=event["id"], reason="partial_storage_alias", storage=key))
                invalid.add(key)
                continue
            link(previous, "tensor_RAW", key)
            consumers.append(event)
        for key, region in outputs:
            if key in invalid:
                continue
            if key in versions:
                previous, identity, consumers = versions[key]
                if region != identity or "!" not in attrs.get("op_schema", ""):
                    gaps.append(
                        dict(event=event["id"], reason="alias_or_unproven_write", storage=key)
                    )
                    invalid.add(key)
                    continue
                link(previous, "tensor_WAW", key)
                for reader in consumers:
                    link(reader, "tensor_WAR", key)
            versions[key] = (event, region, [])


def extract(events, execution_files=()):
    links, gaps = [], []
    explicit(events, links, gaps)
    for scope, path in execution_files:
        execution(events, scope, path, links, gaps)
    return links, gaps


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path, help="Normalized event arrays from one step")
    parser.add_argument(
        "--execution",
        nargs=2,
        action="append",
        default=[],
        metavar=("SCOPE", "FILE"),
        help="Pair a scope with its PyTorch execution trace",
    )
    args = parser.parse_args()
    try:
        arrays = [file.read_bytes() for file in args.files]
        events = [row for raw in arrays for row in json.loads(raw)]
        if not events or len({e["id"] for e in events}) != len(events):
            raise ValueError("empty or duplicate events")
        links, gaps = extract(events, args.execution)
        print(
            json.dumps(
                dict(
                    source="tensor",
                    inputs=[hashlib.sha256(raw).hexdigest() for raw in arrays],
                    links=links,
                    gaps=gaps,
                ),
                allow_nan=False,
            )
        )
    except (
        AttributeError,
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        OverflowError,
    ) as exc:
        parser.error(str(exc))
