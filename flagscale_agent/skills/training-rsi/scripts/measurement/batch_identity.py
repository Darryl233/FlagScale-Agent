"""Snapshot loss observations, fingerprint rows and reconstruct contiguous DP batches.

Quick start
每个报告进程建一次 cap = batch_identity.BatchCapture(rank=rank, dp_rank=d, dp=dp, micro_batch=mbs, micro_batches=nmb, seq_length=length)。
计时中在真实取数、损失、更新三个位置分别调用 cap.inputs(i, j, batch)、cap.loss(i, j, used_mask, num_tokens)、cap.finish(i, updated=actual_success)。
i 从 1 起，j 从 0 起。需要完整本地行、归约前实际分母和真实布尔更新信号。直接传布尔值或标量布尔张量，在计时内转 bool 或 .item() 可能同步设备。已核实的全局初态可另传 initial_id。
计时结束后用 observations.emit_batch(cap) 输出一次。它等价于 for ev in cap.events(): observations.emit(**ev)，完整性失败时额外保留本地 finish 诊断。暂存 batch_identity 和 observations 即可。
measure.training 离线汇合各端日志，按逻辑 DP 去重并核对分母。无需手工生成全局 update、额外 all_reduce 或在训练端调用 replica_updates。
不能让单一报告者独自调用组通信，也不能用本地计数乘 DP 代替实测。独立全局损失和分母不可得时省略 update_loss。留意张量快照的显存开销。
"""

import hashlib
import json


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def loss_mask_rows(mask, seq_length):
    """Fingerprint individual binary rows independently of dtype and position IDs."""
    check(mask is not None and mask.device.type == "cpu", "expected CPU loss_mask")
    return _binary_rows(mask.detach().numpy(), seq_length)


def snapshot_loss(mask, num_tokens):
    """Save the mask and the framework's count on their current devices and streams.

    Call at the loss calculation, before either buffer is reused or reduced.
    No host read, implicit scalar conversion, or change to the original tensors.
    """
    saved_count = num_tokens
    if type(num_tokens) not in (int, float):
        check(hasattr(num_tokens, "numel") and num_tokens.numel() == 1, "expected one count")
        saved_count = num_tokens.detach().clone()
    return mask.detach().clone(), saved_count


def read_loss(snapshot, seq_length):
    """Materialize a contiguous binary microbatch after timing, keeping both counts."""
    mask, count = snapshot
    check(type(seq_length) is int and seq_length > 0, "invalid sequence length")
    if type(count) not in (int, float):
        count = count.item()
    check(
        (type(count) is int or (type(count) is float and count.is_integer())) and count >= 0,
        "invalid token count",
    )
    mask = mask.cpu()
    if mask.ndim == 1:
        check(mask.numel() % seq_length == 0, "unsupported flat loss_mask length")
        mask = mask.reshape(-1, seq_length)
    # NumPy cannot directly represent PyTorch bfloat16.
    if str(mask.dtype) == "torch.bfloat16":
        mask = mask.float()
    rows = loss_mask_rows(mask, seq_length)
    return dict(rows=rows, mask_tokens=sum(r["tokens"] for r in rows), reported_tokens=int(count))


def _binary_rows(data, seq_length):
    import numpy as np

    check(
        type(seq_length) is int
        and seq_length > 0
        and data.ndim == 2
        and data.shape[0] > 0
        and data.shape[1] == seq_length,
        "unsupported loss_mask shape",
    )
    check(np.all((data == 0) | (data == 1)), "non-binary loss mask")
    return [
        dict(
            loss_mask_id=hashlib.sha256(row.astype(np.uint8, copy=False).tobytes()).hexdigest(),
            positions=seq_length,
            tokens=int(np.count_nonzero(row)),
        )
        for row in data
    ]


def sample_rows(batch, seq_length):
    """Digest only the collated CPU rows. No device reads or changes to the batch."""
    check(hasattr(batch, "get"), "training loader must return a map of CPU tensors")
    arrays = {}
    for key in ("tokens", "labels", "loss_mask", "position_ids"):
        value = batch.get(key)
        check(value is not None and value.device.type == "cpu", f"expected CPU {key}")
        data = value.detach().numpy()
        check(data.ndim == 2 and data.shape[1] == seq_length, f"unsupported {key} shape")
        arrays[key] = data
    check(len({x.shape for x in arrays.values()}) == 1, "inconsistent sample shapes")
    masks = _binary_rows(arrays["loss_mask"], seq_length)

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
            **masks[i],
        )
        for i in range(len(masks))
    ]


def _ordered_rows(replicas, dp, micro_batch, micro_batches, *, validate=None):
    """Merge (DP rank, ordered rows) pairs for contiguous microbatch sharding.

    Supply one or more replicas per DP rank. Every replica must observe the
    complete local rows, before slicing or after reassembling the slices.
    """
    check(
        all(type(n) is int and n > 0 for n in (dp, micro_batch, micro_batches)),
        "invalid batch dimensions",
    )
    shards = {}
    for rank, rows in replicas:
        check(type(rank) is int and 0 <= rank < dp, "invalid DP rank")
        check(not isinstance(rows, (str, bytes, dict)), "expected a sequence of local rows")
        local = tuple(rows)
        check(len(local) == micro_batch * micro_batches, "wrong local batch size")
        # Dict equality alone accepts True == 1 == 1.0. Check each reporter
        # before discarding any copies, even when an earlier rank was valid.
        if validate is not None:
            for item in local:
                validate(item)
        check(shards.setdefault(rank, local) == local, "replicas disagree")
    check(len(shards) == dp, "missing DP rank")
    return [
        row
        for i in range(micro_batches)
        for rank in range(dp)
        for row in shards[rank][i * micro_batch : (i + 1) * micro_batch]
    ]


def align_stage_rows(fields, *, dp, micro_batch, micro_batches):
    """Join per-row IDs observed at different stages of one contiguous DP update.

    Each named field supplies its own (logical DP rank, local row IDs) pairs.
    Supply the same logical microbatch order for every field, after undoing any
    pipeline reordering. Keep duplicate rows and omit physical rank identities.
    """
    check(isinstance(fields, dict) and fields, "expected named stage fields")
    columns = {}
    for name, replicas in fields.items():
        check(isinstance(name, str) and name.strip(), "missing field name")
        ids = _ordered_rows(replicas, dp, micro_batch, micro_batches)
        check(all(isinstance(v, str) and v.strip() for v in ids), "missing row ID for " + name)
        columns[name] = ids
    return [dict(zip(columns, values)) for values in zip(*columns.values())]


def _check_counts(row, *, positions=True):
    check(
        isinstance(row, dict) and type(row.get("tokens")) is int and row["tokens"] >= 0,
        "invalid token count",
    )
    if positions:
        check(
            type(row.get("positions")) is int
            and 0 < row["positions"]
            and row["tokens"] <= row["positions"],
            "invalid position count",
        )


def _check_loss(obs, size):
    check(
        isinstance(obs, dict) and "rows" in obs and "reported_tokens" in obs,
        "expected one read_loss observation per microbatch",
    )
    actual = obs["rows"]
    check(len(actual) == size, "wrong number of loss rows")
    for row in actual:
        _check_counts(row)
    check(
        type(obs.get("mask_tokens")) is int
        and obs["mask_tokens"] == sum(r["tokens"] for r in actual),
        "inconsistent mask token count",
    )
    reported = obs["reported_tokens"]
    check(type(reported) is int and reported >= 0, "invalid reported token count")


def _digest(flat, key):
    ids = [row[key] for row in flat]
    check(all(isinstance(i, str) and i for i in ids), "missing " + key)
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def merge_loss_masks(replicas, *, dp, micro_batch, micro_batches):
    """Aggregate either input or loss observations for one contiguous DP update."""
    flat = _ordered_rows(replicas, dp, micro_batch, micro_batches, validate=_check_counts)
    return _mask_summary(flat)


def _mask_summary(flat):
    return dict(
        loss_mask_id=_digest(flat, "loss_mask_id"),
        samples=len(flat),
        positions=sum(row["positions"] for row in flat),
        tokens=sum(row["tokens"] for row in flat),
    )


def merge_batches(replicas, *, dp, micro_batch, micro_batches):
    """Aggregate full input observations for one contiguous DP update."""
    flat = _ordered_rows(
        replicas,
        dp,
        micro_batch,
        micro_batches,
        validate=lambda r: _check_counts(r, positions=False),
    )
    return _input_summary(flat)


def _input_summary(flat):

    return dict(
        sample_id=_digest(flat, "sample_id"),
        mask_id=_digest(flat, "mask_id"),
        samples=len(flat),
        tokens=sum(row["tokens"] for row in flat),
    )


def merge_update(replicas, *, dp, micro_batch, micro_batches, losses=None):
    """Join a complete input batch and optional independent observations at loss.

    replicas: (logical DP rank, concatenated sample_rows) pairs.
    losses: (logical DP rank, one read_loss result per ordered microbatch) pairs.
    Counts must be local to each microbatch, before DP reduction. Reassemble
    sequence shards and undo pipeline reordering first. Only fields is suitable
    for emit("update", **fields, ...). The caller supplies the actual update
    status, iteration and initial identity. Row indices and DP ranks are zero-based.
    """
    rows = _ordered_rows(replicas, dp, micro_batch, micro_batches, validate=_check_counts)
    batch = _input_summary(rows)
    inputs = _mask_summary(rows)
    fields = dict(
        sample_id=batch["sample_id"],
        mask_id=batch["mask_id"],
        samples=batch["samples"],
        positions=inputs["positions"],
    )
    result = dict(
        batch=batch,
        input_mask=inputs,
        fields=fields,
        loss=None,
        changed_rows=None,
        denominator_mismatches=None,
    )
    if losses is None:
        return result
    records = _ordered_rows(
        losses, dp, 1, micro_batches, validate=lambda obs: _check_loss(obs, micro_batch)
    )
    used, errors, total = [], [], 0
    for i, obs in enumerate(records):
        actual = obs["rows"]
        count, reported = obs["mask_tokens"], obs["reported_tokens"]
        if reported != count:
            errors.append(
                dict(
                    dp_rank=i % dp, microbatch=i // dp, mask_tokens=count, reported_tokens=reported
                )
            )
        total += reported
        used.extend(actual)
    loss = _mask_summary(used)
    changed = []
    for i, (before, after) in enumerate(zip(rows, used)):
        check(before["positions"] == after["positions"], "loss row positions differ")
        if before["loss_mask_id"] != after["loss_mask_id"]:
            changed.append(i)
        else:
            check(before["tokens"] == after["tokens"], "same mask but conflicting counts")
    fields.update(loss)
    # Opposite errors on two microbatches may cancel in a global sum.
    if not errors:
        fields["reported_tokens"] = total
    result.update(
        loss=dict(loss, reported_tokens=total), changed_rows=changed, denominator_mismatches=errors
    )
    return result


class BatchCapture:
    """Snapshot full local microbatches on their current streams. Call events after timing."""

    def __init__(self, *, rank, dp_rank, dp, micro_batch, micro_batches, seq_length):
        check(type(rank) is int and rank >= 0, "invalid global rank")
        check(
            all(type(n) is int and n > 0 for n in (dp, micro_batch, micro_batches, seq_length)),
            "invalid batch dimensions",
        )
        check(type(dp_rank) is int and 0 <= dp_rank < dp, "invalid DP rank")
        self._meta = dict(
            rank=rank,
            dp_rank=dp_rank,
            dp=dp,
            micro_batch=micro_batch,
            micro_batches=micro_batches,
            seq_length=seq_length,
        )
        self._shape = (micro_batch, seq_length)
        self._inputs, self._losses, self._updates = {}, {}, {}

    def _key(self, records, iteration, microbatch):
        check(type(iteration) is int and iteration >= 1, "invalid iteration")
        check(
            type(microbatch) is int and 0 <= microbatch < self._meta["micro_batches"],
            "invalid microbatch",
        )
        key = iteration, microbatch
        check(key not in records, f"duplicate observation at {key}")
        return key

    def inputs(self, iteration, microbatch, batch):
        key = self._key(self._inputs, iteration, microbatch)
        check(hasattr(batch, "get"), "expected a batch mapping")
        saved = {}
        for name in ("tokens", "labels", "loss_mask", "position_ids"):
            value = batch.get(name)
            check(getattr(value, "shape", None) == self._shape, f"expected full {name} shape")
            saved[name] = value.detach().clone()
        self._inputs[key] = saved

    def loss(self, iteration, microbatch, mask, num_tokens):
        key = self._key(self._losses, iteration, microbatch)
        flat = (self._shape[0] * self._shape[1],)
        check(getattr(mask, "shape", None) in (self._shape, flat), "expected full loss mask shape")
        self._losses[key] = snapshot_loss(mask, num_tokens)

    def finish(self, iteration, *, updated, initial_id=None):
        check(type(iteration) is int and iteration >= 1, "invalid iteration")
        check(iteration not in self._updates, f"duplicate finish at {iteration}")
        for i in range(self._meta["micro_batches"]):
            key = iteration, i
            check(key in self._inputs and key in self._losses, f"missing inputs or loss at {key}")
        check(
            initial_id is None or (isinstance(initial_id, str) and initial_id.strip()),
            "invalid initial_id",
        )
        if type(updated) is not bool:
            check(
                str(getattr(updated, "dtype", None)) == "torch.bool" and updated.ndim == 0,
                "updated must be a bool or scalar bool tensor",
            )
            updated = updated.detach().clone()
        self._updates[iteration] = updated, initial_id

    @staticmethod
    def _host(tensor, mask=False):
        value = tensor.cpu()
        if str(value.dtype) == "torch.bfloat16":
            if mask:
                check(((value == 0) | (value == 1)).all().item(), "non-binary loss mask")
            value = value.float()  # Exact widening for NumPy.
        return value

    def local_finishes(self):
        """Only explicit finish calls on this rank, even with an incomplete next step.

        Retain the original success signal, never derive it from optimizer names
        or loss. No reads of the much larger input and mask snapshots.
        """
        for iteration in sorted(self._updates):
            updated, _ = self._updates[iteration]
            if type(updated) is not bool:
                updated = updated.item()
            yield dict(rank=self._meta["rank"], iteration=iteration, updated=updated)

    def events(self):
        """Materialize in logical order; never emit a partial or inferred observation."""
        steps = len(self._updates)
        expected = steps * self._meta["micro_batches"]
        check(steps and max(self._updates) == steps, "missing iteration")
        check(len(self._inputs) == len(self._losses) == expected, "missing finish")
        events = []
        for iteration in range(1, steps + 1):
            updated, initial_id = self._updates[iteration]
            if type(updated) is not bool:
                updated = updated.item()
            for i in range(self._meta["micro_batches"]):
                key = iteration, i
                batch = {k: self._host(v, k == "loss_mask") for k, v in self._inputs[key].items()}
                mask, count = self._losses[key]
                event = dict(
                    kind="replica_microbatch",
                    iteration=iteration,
                    microbatch=i,
                    **self._meta,
                    inputs=sample_rows(batch, self._shape[1]),
                    loss=read_loss((self._host(mask, True), count), self._shape[1]),
                    updated=updated,
                )
                if initial_id is not None:
                    event["initial_id"] = initial_id
                events.append(event)
        return events
