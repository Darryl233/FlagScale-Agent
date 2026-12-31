"""Fingerprint registered PyTorch parameters and buffers in place on every rank.

Call once on the entire initialized WORLD before the first update, with the same
layout label, world_size and collective order everywhere. No model reconstruction,
logical shard alignment, optimizer, hidden state or RNG equivalence is inferred.

Quick start
同布局重复时，在初始化和副本同步完成后、训练计时和首步前，由整个 WORLD 同步调用一次。
用 ranked_identity.registered_coverage(model) 核查各块的注册对象与实际枚举是否一致，不能推断是否缺块。
覆盖清单单独保存，不要用 TRAINING_RSI 前缀或 observations.emit 输出 registered_coverage。
m = ranked_identity.initial_marker(model, layout=layout_label, world_size=expected, device=collective_device, full=verified_all_model_chunks)
model 是本 rank 的模块或按序模块列表。layout 为全组相同、可跨重跑复用的实际分片映射标签。
仅全局 rank 0 调 observations.emit(**m)。所有更新填 initial_id=m["initial_id"]。
full 默认 False。只核对已登记参数和 buffer，不含优化器、随机状态或逻辑分片转换。
"""

import hashlib
import json
import struct

_PACKET = struct.Struct(">BQQQ32s32s32s")


def _bytes(tensor, limit):
    """Stream logical C order, including scalars, without copying a whole shard."""
    import torch

    if tensor.layout != torch.strided or tensor.is_meta or tensor.is_quantized:
        raise ValueError("expected materialized dense, non-quantized tensors")
    if not tensor.numel():
        return
    if not tensor.is_contiguous() and tensor.numel() * tensor.element_size() > limit:
        dim = next(i for i, n in enumerate(tensor.shape) if n > 1)
        for part in tensor.split((tensor.size(dim) + 1) // 2, dim=dim):
            yield from _bytes(part, limit)
        return
    values = tensor.reshape(-1)
    for part in values.split(max(1, limit // values.element_size())):
        host = torch.empty(part.numel(), dtype=part.dtype, device="cpu")
        host.copy_(part)
        yield memoryview(host.view(torch.uint8).numpy())


def _encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def registered_coverage(model):
    """Compare each chunk's named iterators with its direct module registrations.

    Counts unique tensor objects per kind and chunk, including nonpersistent buffers.
    This cannot establish whether the caller supplied every expected chunk or shard.
    """
    import torch

    chunks = model if isinstance(model, (tuple, list)) else [model]
    reports = []
    for chunk in chunks:
        registered = {"parameters": set(), "buffers": set()}
        seen = set()
        stack = [chunk]
        while stack:
            sub = stack.pop()
            if sub is None or id(sub) in seen:
                continue
            seen.add(id(sub))
            stack.extend(sub._modules.values())
            for kind in registered:
                registered[kind].update(
                    id(t) for t in getattr(sub, "_" + kind).values() if t is not None
                )
        report = {}
        for kind, expected in registered.items():
            members = list(getattr(chunk, "named_" + kind)())
            actual = {id(t) for _, t in members}
            unsupported = sum(
                t.layout != torch.strided or t.is_meta or t.is_quantized for _, t in members
            )
            report[kind] = dict(
                registered=len(expected),
                enumerated=len(actual),
                missing=len(expected - actual),
                unexpected=len(actual - expected),
                duplicate_names=len(members) - len({n for n, _ in members}),
                unsupported=unsupported,
            )
        reports.append(report)
    matches = (
        bool(reports)
        and all(any(counts["registered"] for counts in chunk.values()) for chunk in reports)
        and not any(
            counts[field]
            for chunk in reports
            for counts in chunk.values()
            for field in ("missing", "unexpected", "duplicate_names", "unsupported")
        )
    )
    return dict(matches=matches, chunks=reports)


def _packet(model, layout, rank, full, chunk_bytes):
    if not isinstance(layout, str) or not layout.strip():
        raise ValueError("supply the same explicit layout label on every rank")
    if type(full) is not bool or type(chunk_bytes) is not int or chunk_bytes < 1:
        raise ValueError("full must be boolean and chunk_bytes positive")
    modules = model if isinstance(model, (list, tuple)) else [model]
    inventory = hashlib.sha256()
    content = hashlib.sha256()
    count = size = 0
    for index, module in enumerate(modules):
        for kind, members in (
            ("parameter", module.named_parameters()),
            ("buffer", module.named_buffers()),
        ):
            for name, tensor in sorted(members, key=lambda pair: pair[0]):
                info = [index, kind, name, str(tensor.dtype), list(tensor.shape)]
                inventory.update(_encode(info))
                digest = hashlib.sha256()
                for block in _bytes(tensor.detach(), chunk_bytes):
                    digest.update(block)
                content.update(digest.digest())
                count += 1
                size += tensor.numel()
    if not count or not size:
        raise ValueError("no registered tensor data on this rank")
    return _PACKET.pack(
        2 if full else 1,
        rank,
        count,
        size,
        hashlib.sha256(layout.encode()).digest(),
        inventory.digest(),
        content.digest(),
    )


def _merge(packets, world_size):
    if type(world_size) is not int or world_size < 1 or len(packets) != world_size:
        raise ValueError("WORLD size differs from the declared world_size")
    parts = [_PACKET.unpack(packet) for packet in packets]
    failed = [i for i, item in enumerate(parts) if not item[0]]
    if failed:
        raise ValueError(f"initial tensor capture failed on ranks {failed}")
    if [p[1] for p in parts] != list(range(world_size)):
        raise ValueError("duplicate, missing or unordered ranks")
    if len({p[4] for p in parts}) != 1:
        raise ValueError("inconsistent layout labels")
    inventory = hashlib.sha256(b"ranked-model-v1")
    content = hashlib.sha256()
    for _, rank, count, size, layout, names, data in parts:
        inventory.update(struct.pack(">QQQ", rank, count, size) + layout + names)
        content.update(data)
    return dict(
        kind="initial_identity",
        initial_id=hashlib.sha256(inventory.digest() + content.digest()).hexdigest(),
        inventory_id=inventory.hexdigest(),
        method="ranked-model-v1: registered parameters/buffers by WORLD rank, declared layout only",
        phase="before_first_update",
        scope="full_declared" if all(p[0] == 2 for p in parts) else "partial",
    )


def initial_marker(model, *, layout, world_size, device, full=False, chunk_bytes=8 << 20):
    """Collect one marker on all ranks. Emit it only once and use its ID on every update.

    model is one Module or the ordered local chunks. Set full=True only after
    checking that these enumerate the complete model state to be compared.
    device must support tensor collectives on the existing default process group.
    """
    import torch
    import torch.distributed as dist

    rank = dist.get_rank()
    error = None
    try:
        packet = _packet(model, layout, rank, full, chunk_bytes)
    except Exception as exc:
        # Preserve the collective even if an individual model cannot be read.
        error = exc
        packet = bytes(_PACKET.size)
    send = torch.tensor(list(packet), dtype=torch.uint8, device=device)
    received = [torch.empty_like(send) for _ in range(dist.get_world_size())]
    dist.all_gather(received, send)
    if error is not None:
        raise ValueError(f"initial tensor capture failed on rank {rank}") from error
    return _merge([bytes(t.cpu().tolist()) for t in received], world_size)
