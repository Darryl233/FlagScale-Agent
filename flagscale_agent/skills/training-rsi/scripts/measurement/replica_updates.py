"""Reassemble explicit, logically ordered BatchCapture records from endpoint logs."""

import re
from collections import defaultdict


def _check_rows(rows, size, length, hashes):
    if not isinstance(rows, list) or len(rows) != size:
        raise ValueError("expected one observation per local sample")
    for row in rows:
        if (
            not isinstance(row, dict)
            or type(row.get("positions")) is not int
            or row["positions"] != length
            or type(row.get("tokens")) is not int
            or not 0 <= row["tokens"] <= length
            or any(
                not isinstance(row.get(k), str) or not re.fullmatch("[0-9a-f]{64}", row[k])
                for k in hashes
            )
        ):
            raise ValueError("invalid replica row identity, length or token count")


def assemble(events, *, total, batches, seq_length=None):
    """Return global update markers and observation coverage. No rank order is inferred.

    Pass the installed batch_identity module as batches. Each reporter must see
    complete local rows at both the input and the loss, in logical microbatch order.
    """
    dims = ("dp", "micro_batch", "micro_batches", "seq_length")
    schema = initial = None
    groups = defaultdict(dict)
    sources, lines = {}, {}
    for event in events:
        fields = (*dims, "rank", "dp_rank", "iteration", "microbatch")
        if any(type(event.get(k)) is not int for k in fields):
            raise ValueError("replica coordinates must be integers")
        shape = tuple(event[k] for k in dims)
        dp, size, count, length = shape
        i, j = event["iteration"], event["microbatch"]
        r, shard = event["rank"], event["dp_rank"]
        if (
            min(shape) <= 0
            or r < 0
            or not 0 <= shard < dp
            or not 1 <= i <= total
            or not 0 <= j < count
            or (seq_length is not None and length != seq_length)
        ):
            raise ValueError("invalid replica coordinates or dimensions")
        if schema is None:
            schema, initial = shape, event.get("initial_id")
        if schema != shape or initial != event.get("initial_id"):
            raise ValueError("replicas disagree on dimensions or initial_id")
        if "initial_id" in event and (not isinstance(initial, str) or not initial.strip()):
            raise ValueError("invalid replica initial_id")
        if event.get("updated") is not True:
            raise ValueError(f"iteration {i} rank {r}: optimizer update not successful")
        origin = dict(dp_rank=shard, endpoint=event["endpoint"])
        if sources.setdefault(r, origin) != origin:
            raise ValueError(f"rank {r}: reporting endpoint or DP rank changed")
        line = event["line"]
        start, end = lines.get(r, (line, line))
        lines[r] = [min(start, line), max(end, line)]
        if (r, j) in groups[i]:
            raise ValueError(
                f"duplicate replica observation at iteration {i} rank {r} microbatch {j}"
            )
        loss = event.get("loss")
        if not isinstance(loss, dict):
            raise ValueError("missing loss observation")
        if "update_loss" in event or "update_loss" in loss:
            raise ValueError("use a separate update_loss marker with explicit reduction scope")
        _check_rows(event.get("inputs"), size, length, ("sample_id", "mask_id", "loss_mask_id"))
        _check_rows(loss.get("rows"), size, length, ("loss_mask_id",))
        groups[i][r, j] = event

    if len(groups) != total or not groups:
        raise ValueError("replica observations must cover every iteration")
    dp, size, count, length = schema
    reporters = sorted(sources)
    updates, changes = [], []
    for i in sorted(groups):
        block = groups[i]
        if len(block) != len(reporters) * count:
            raise ValueError(f"iteration {i}: missing replica or microbatch")
        inputs, losses = [], []
        for r in reporters:
            shard = sources[r]["dp_rank"]
            local = [block[r, j] for j in range(count)]
            inputs.append((shard, [row for part in local for row in part["inputs"]]))
            losses.append((shard, [part["loss"] for part in local]))
        try:
            result = batches.merge_update(
                inputs, dp=dp, micro_batch=size, micro_batches=count, losses=losses
            )
        except RuntimeError as exc:
            raise ValueError(f"iteration {i}: {exc}") from exc
        if mismatches := result["denominator_mismatches"]:
            raise ValueError(f"iteration {i}: local loss denominator mismatch {mismatches[0]}")
        if result["changed_rows"]:
            changes.append(dict(iteration=i, rows=result["changed_rows"]))
        row = dict(kind="update", iteration=i, updated=True, **result["fields"])
        if initial is not None:
            row["initial_id"] = initial
        updates.append(row)
    return updates, dict(
        **dict(zip(dims, schema)),
        reporters=[dict(rank=r, line_range=lines[r], **sources[r]) for r in reporters],
        mask_changes=changes,
    )
