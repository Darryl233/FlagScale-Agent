"""Fingerprint collated CPU tensors and reconstruct contiguous data-parallel batches."""

import hashlib
import json


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def sample_rows(batch, seq_length):
    """Digest only the collated CPU rows. No device reads or changes to the batch."""
    import numpy as np

    check(hasattr(batch, "get"), "training loader must return a map of CPU tensors")
    arrays = {}
    for key in ("tokens", "labels", "loss_mask", "position_ids"):
        value = batch.get(key)
        check(value is not None and value.device.type == "cpu", f"expected CPU {key}")
        data = value.detach().numpy()
        check(data.ndim == 2 and data.shape[1] == seq_length, f"unsupported {key} shape")
        arrays[key] = data
    check(len({x.shape for x in arrays.values()}) == 1, "inconsistent sample shapes")
    mask = arrays["loss_mask"]
    check(np.all((mask == 0) | (mask == 1)), "non-binary loss mask")

    def row_id(i, keys):
        digest = hashlib.sha256()
        for key in keys:
            row = arrays[key][i]
            digest.update(str((key, row.dtype.str, row.shape)).encode())
            digest.update(row.tobytes())
        return digest.hexdigest()

    return [
        dict(
            sample_id=row_id(i, ("tokens", "labels")),
            mask_id=row_id(i, ("loss_mask", "position_ids")),
            tokens=int(np.count_nonzero(mask[i])),
        )
        for i in range(mask.shape[0])
    ]


def merge_batches(replicas, *, dp, micro_batch, micro_batches):
    """Merge (DP rank, ordered rows) pairs for contiguous microbatch sharding.

    Supply one or more replicas per DP rank. Every replica must observe the
    complete local input, before any tensor/context/pipeline slicing.
    """
    check(
        all(type(n) is int and n > 0 for n in (dp, micro_batch, micro_batches)),
        "invalid batch dimensions",
    )
    shards = {}
    for rank, rows in replicas:
        check(type(rank) is int and 0 <= rank < dp, "invalid DP rank")
        check(len(rows) == micro_batch * micro_batches, "wrong local batch size")
        check(shards.setdefault(rank, rows) == rows, "replicas disagree")
    check(len(shards) == dp, "missing DP rank")
    flat = [
        row
        for i in range(micro_batches)
        for rank in range(dp)
        for row in shards[rank][i * micro_batch : (i + 1) * micro_batch]
    ]
    check(all(type(r["tokens"]) is int and r["tokens"] >= 0 for r in flat), "invalid token count")

    def digest(key):
        ids = [row[key] for row in flat]
        check(all(isinstance(i, str) and i for i in ids), "missing " + key)
        return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()

    return dict(
        sample_id=digest("sample_id"),
        mask_id=digest("mask_id"),
        samples=len(flat),
        tokens=sum(row["tokens"] for row in flat),
    )
