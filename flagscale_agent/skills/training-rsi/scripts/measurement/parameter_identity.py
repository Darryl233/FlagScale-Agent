"""Fingerprint caller-selected logical parameter tiles and join two observations.

Quick start
用 tile(name, phase=phase, replica=replica, global_shape=full, offset=start, shape=size) 描述逻辑区域和两侧真实分片。
plan = common_tiles(region, left_shards, right_shards) 仅产生公共分块。计时外每片调用 capture_shard(shard, local_tensor, plan)。
已单独声明完整逻辑张量清单 inventory 时，用 initial_marker(inventory, all_observations) 生成本次初态标记。两次执行须使用相同逻辑切片计划。
按执行分别展平各片返回值。result = align(plan, left_records, right_records)。
coverage[].full_tensor_compared 表示该张量覆盖，rows[].different 为 [] 表示相等，非空表示差异，None 表示缺失。
"""

import hashlib
import sys
from itertools import combinations
from math import prod


def tile(name, *, phase, replica, global_shape, offset, shape):
    """Describe a rectangular sample in logical coordinates, before collecting it."""
    if not all(isinstance(v, str) and v.strip() for v in (name, phase, replica)):
        raise ValueError("name, phase and replica must be explicit strings")
    whole, start, size = map(list, (global_shape, offset, shape))
    if not len(whole) == len(start) == len(size):
        raise ValueError("inconsistent tensor dimensions")
    for n, i, count in zip(whole, start, size):
        if any(type(v) is not int for v in (n, i, count)) or not (0 <= i < i + count <= n):
            raise ValueError("tile outside logical tensor")
    return dict(
        name=name, phase=phase, replica=replica, global_shape=whole, offset=start, shape=size
    )


def capture(spec, tensor):
    """Hash a local torch tensor already sliced by the caller. May synchronize the device."""
    import torch

    spec = tile(**spec)
    if list(tensor.shape) != spec["shape"]:
        raise ValueError("sample shape differs from the declared tile")
    sample = tensor.detach().reshape(-1)
    # Singletons can be "contiguous" while retaining a non-unit slice stride.
    if sample.stride(0) != 1:
        sample = sample.clone(memory_format=torch.contiguous_format)
    raw = sample.view(torch.uint8).cpu().numpy()
    return dict(
        tile=spec,
        dtype=str(sample.dtype),
        byteorder=sys.byteorder,
        nbytes=raw.nbytes,
        sha256=hashlib.sha256(raw).hexdigest(),
    )


def _key(spec):
    x = tile(**spec)
    return (
        x["name"],
        x["phase"],
        x["replica"],
        tuple(x["global_shape"]),
        tuple(x["offset"]),
        tuple(x["shape"]),
    )


def _intersection(a, b):
    """Intersect validated rectangles in the same logical coordinate system."""
    start = list(map(max, a["offset"], b["offset"]))
    size = [
        min(i + n, j + m) - k
        for i, n, j, m, k in zip(a["offset"], a["shape"], b["offset"], b["shape"], start)
    ]
    if any(n <= 0 for n in size):
        return None
    return dict(a, offset=start, shape=size)


def _overlaps(boxes):
    return any(_intersection(a, b) is not None for a, b in combinations(boxes, 2))


def _rectangles(base, specs):
    scope = _key(base)[:4]
    boxes = [tile(**s) for s in specs]
    if not boxes:
        raise ValueError("empty logical tile list")
    if any(_key(b)[:4] != scope for b in boxes):
        raise ValueError("different tensor name, phase, replica or global shape")
    if _overlaps(boxes):
        raise ValueError("overlapping logical rectangles")
    return boxes


def common_tiles(region, left_shards, right_shards):
    """Partition one requested tile by both shard maps, each supplied as tile descriptors.

    Shards must be disjoint within each layout and cover the requested region.
    Only this region is planned. No ownership, padding or replication is inferred.
    """
    region = tile(**region)

    def clip(shards):
        boxes = _rectangles(region, shards)
        parts = [part for box in boxes if (part := _intersection(region, box)) is not None]
        if sum(prod(p["shape"]) for p in parts) != prod(region["shape"]):
            raise ValueError("shards do not cover the requested region")
        return parts

    left, right = clip(left_shards), clip(right_shards)
    pieces = [piece for a in left for b in right if (piece := _intersection(a, b)) is not None]
    return sorted(pieces, key=lambda x: x["offset"])


def capture_shard(shard, tensor, expected):
    """Hash whole planned tiles owned locally. Supply an unpadded tensor in logical axis order.

    A disjoint shard yields no observations. A tile cut by a shard boundary is invalid.
    """
    shard = tile(**shard)
    if list(tensor.shape) != shard["shape"]:
        raise ValueError("local tensor shape differs from shard")
    local = []
    for spec in _rectangles(shard, expected):
        part = _intersection(shard, spec)
        if part is None:
            continue
        if part["shape"] != spec["shape"]:
            raise ValueError("partial tile in shard, recompute common tiles")
        local.append(spec)
    records = []
    for spec in local:
        start = [i - j for i, j in zip(spec["offset"], shard["offset"])]
        slices = tuple(slice(i, i + n) for i, n in zip(start, spec["shape"]))
        records.append(capture(spec, tensor[slices]))
    return records


def _index(items, *, observed):
    index = {}
    for item in items:
        spec = item["tile"] if observed else item
        key = _key(spec)
        if key in index:
            raise ValueError("duplicate tile for a replica and phase")
        if observed:
            digest = item["sha256"]
            if (
                not isinstance(digest, str)
                or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)
                or not isinstance(item["dtype"], str)
                or not item["dtype"]
                or item["byteorder"] not in ("little", "big")
                or type(item["nbytes"]) is not int
                or item["nbytes"] <= 0
                or item["nbytes"] % prod(spec["shape"])
            ):
                raise ValueError("invalid observation metadata")
        index[key] = item
    return index


def align(expected, left, right):
    """Full outer join. Missing observations have no comparison, even on both sides."""
    plan = _index(expected, observed=False)
    a = _index(left, observed=True)
    b = _index(right, observed=True)
    rows = []
    for k in sorted(plan.keys() | a.keys() | b.keys()):
        x, y = a.get(k), b.get(k)
        fields = ("dtype", "byteorder", "nbytes", "sha256")
        different = None if x is None or y is None else [f for f in fields if x[f] != y[f]]
        rows.append(
            dict(
                tile=plan[k] if k in plan else (x or y)["tile"],
                expected=k in plan,
                left=x is not None,
                right=y is not None,
                different=different,
            )
        )

    def summary(index):
        return dict(
            observed=len(index),
            in_plan=len(index.keys() & plan.keys()),
            sampled_bytes=sum(v["nbytes"] for v in index.values()),
        )

    return dict(
        expected=len(plan),
        left=summary(a),
        right=summary(b),
        rows=rows,
        coverage=_coverage(plan, a, b),
    )


def _coverage(plan, left, right):
    """Coverage of declared coordinates only, independent of equality or model completeness."""
    groups = {}
    for side, index in (("expected", plan), ("left", left), ("right", right)):
        for key, item in index.items():
            group = groups.setdefault(key[:4], dict(expected=[], left=[], right=[]))
            group[side].append(plan[key] if side == "expected" else item["tile"])
    result = []
    for (name, phase, replica, shape), group in sorted(groups.items()):
        overlaps = [side for side, items in group.items() if _overlaps(items)]
        planned = compared = None
        if "expected" not in overlaps:
            planned = sum(prod(s["shape"]) for s in group["expected"])
            compared = sum(
                prod(s["shape"]) for s in group["expected"] if _key(s) in left and _key(s) in right
            )
        result.append(
            dict(
                name=name,
                phase=phase,
                replica=replica,
                global_shape=list(shape),
                global_numel=prod(shape),
                planned_numel=planned,
                compared_numel=compared,
                overlaps=overlaps,
                full_tensor_compared=not overlaps and compared == prod(shape),
            )
        )
    return result


def initial_marker(inventory, observations):
    """Build one initial_identity event from an independent logical inventory and common tiles.

    Declare whole tensors with tile(..., offset=zeros, shape=global_shape).
    Use the same common tile plan across layouts. No collectives are performed.
    Full coverage concerns the declared tensors only, not model completeness.
    """
    import json

    def digest(payload):
        raw = json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode()).hexdigest()

    tensors = _index(inventory, observed=False)
    pieces = _index(observations, observed=True)
    if not tensors or not pieces:
        raise ValueError("expected an independent nonempty inventory and observations")
    if len({k[1] for k in tensors}) != 1:
        raise ValueError("one capture phase per inventory")
    declared = {}
    labels = set()
    for key in tensors:
        if key[3] != key[5] or any(key[4]):
            raise ValueError("inventory entries must describe whole logical tensors")
        if key[:3] in labels:
            raise ValueError("conflicting global shapes for an inventory entry")
        labels.add(key[:3])
        declared[key[:4]] = []
    payload = []
    formats = {}
    for key, sample in sorted(pieces.items()):
        if key[:4] not in declared:
            raise ValueError("sample outside declared inventory")
        declared[key[:4]].append(sample["tile"])
        storage = (sample["dtype"], sample["byteorder"], sample["nbytes"] // prod(key[5]))
        if formats.setdefault(key[:4], storage) != storage:
            raise ValueError("inconsistent storage for a logical tensor")
        payload.append((key, storage, sample["sha256"]))
    if any(_overlaps(boxes) for boxes in declared.values()):
        raise ValueError("overlapping observed tiles")
    total = sum(prod(key[3]) for key in declared)
    observed = sum(prod(key[5]) for key in pieces)
    inventory_id = digest(sorted(declared))
    return dict(
        kind="initial_identity",
        phase=next(iter(declared))[1],
        method="SHA-256 over common logical tiles including declared replica coordinates and storage type",
        initial_id=digest(["logical-tiles-v1", inventory_id, payload]),
        inventory_id=inventory_id,
        scope="full_declared" if observed == total else "partial",
        observed_numel=observed,
        total_numel=total,
    )
