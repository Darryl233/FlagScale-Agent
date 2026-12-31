"""Check the real CPU batch digest without importing a training framework."""

from types import SimpleNamespace

import numpy as np
import pytest


class Tensor:
    device = SimpleNamespace(type="cpu")

    def __init__(self, rows):
        self.data = np.array(rows)

    def detach(self):
        return self

    def numpy(self):
        return self.data


def test_collated_sample_identity(module):
    observer = module("batch_identity")
    batch = dict(
        tokens=Tensor([[1, 2], [2, 3]]),
        labels=Tensor([[2, 3], [3, 4]]),
        position_ids=Tensor([[0, 1], [0, 1]]),
        loss_mask=Tensor([[1, 0], [1, 1]]),
    )
    a, b = observer.sample_rows(batch, 2)
    assert a["sample_id"] != b["sample_id"]
    assert [a["tokens"], b["tokens"]] == [1, 2]
    for field in batch:
        data = batch[field].data
        data[0, 0] ^= 1
        changed, unchanged = observer.sample_rows(batch, 2)
        assert unchanged == b
        assert (changed["sample_id"] != a["sample_id"]) == (field in ("tokens", "labels"))
        assert (changed["mask_id"] != a["mask_id"]) == (field in ("position_ids", "loss_mask"))
        data[0, 0] ^= 1
    with pytest.raises(RuntimeError, match="shape"):
        observer.sample_rows(batch, 3)
    with pytest.raises(RuntimeError, match="binary"):
        observer.sample_rows(dict(batch, loss_mask=Tensor([[0, 2], [1, 1]])), 2)
    batch["tokens"].device = SimpleNamespace(type="cuda")
    with pytest.raises(RuntimeError, match="CPU tokens"):
        observer.sample_rows(batch, 2)


def test_binary_masks_do_not_require_both_values_per_row(module):
    observe = module("batch_identity").sample_rows
    batch = {
        key: Tensor([[1, 1, 1], [0, 0, 0]])
        for key in ("tokens", "labels", "position_ids", "loss_mask")
    }
    assert [row["tokens"] for row in observe(batch, 3)] == [3, 0]
    batch["loss_mask"] = Tensor([[0, 0.5, 1], [1, 1, 1]])
    with pytest.raises(RuntimeError, match="non-binary"):
        observe(batch, 3)


def test_final_mask_detects_moves_even_when_the_count_and_inputs_match(module):
    obs = module("batch_identity")
    batch = {
        key: Tensor([[1, 0], [0, 1], [1, 1], [0, 0]])
        for key in ("tokens", "labels", "position_ids", "loss_mask")
    }
    rows = obs.sample_rows(batch, 2)
    inputs = obs.merge_loss_masks([(0, rows)], dp=1, micro_batch=4, micro_batches=1)
    assert inputs["tokens"] == 4 and inputs["positions"] == 8

    def at_loss(mask):
        sampled = obs.loss_mask_rows(Tensor(mask), 2)
        return obs.merge_loss_masks(
            [(1, sampled[1::2]), (0, sampled[::2]), (0, sampled[::2])],
            dp=2, micro_batch=1, micro_batches=2,
        )

    actual = batch["loss_mask"].data.astype(np.float32)
    assert at_loss(actual) == inputs
    actual[0] = [0, 1]
    moved = at_loss(actual)
    assert moved["tokens"] == inputs["tokens"]
    assert moved["loss_mask_id"] != inputs["loss_mask_id"]
    assert batch["loss_mask"].data[0].tolist() == [1, 0]
    with pytest.raises(RuntimeError, match="position count"):
        obs.merge_loss_masks([(0, [dict(rows[0], tokens=3)])], dp=1, micro_batch=1, micro_batches=1)


@pytest.mark.parametrize("bad", [0.1, -1, 2, np.nan, np.inf])
def test_loss_mask_rejects_invalid_values_before_cast(module, bad):
    observe = module("batch_identity").loss_mask_rows
    with pytest.raises(RuntimeError, match="non-binary"):
        observe(Tensor([[0, bad, 1]]), 3)
    with pytest.raises(RuntimeError, match="shape"):
        observe(Tensor([1, 0]), 2)
    with pytest.raises(RuntimeError, match="shape"):
        observe(Tensor(np.empty((0, 2))), 2)


def test_snapshot_survives_buffer_reuse_and_preserves_gradients(module):
    torch = pytest.importorskip("torch")
    observe = module("batch_identity").loss_mask_rows
    values = torch.tensor([[2.0, 3.0]], requires_grad=True)
    mask = torch.tensor([[1.0, 0.0]])
    saved = mask.detach().clone()
    (values * mask).sum().backward()
    assert torch.equal(values.grad, mask)
    mask.zero_()
    assert observe(saved.cpu(), 2)[0]["tokens"] == 1
    assert observe(mask, 2)[0]["tokens"] == 0


def test_loss_snapshot_defers_reads_and_preserves_count_disagreement(module, monkeypatch):
    torch = pytest.importorskip("torch")
    obs = module("batch_identity")
    mask = torch.tensor([1., 0., 1., 1.], requires_grad=True, dtype=torch.bfloat16)
    count = torch.tensor([4], dtype=torch.int32)
    with monkeypatch.context() as m:
        for name in ("item", "numpy", "cpu", "tolist"):
            m.setattr(torch.Tensor, name, lambda *a: pytest.fail("read while capturing"))
        snapshot = obs.snapshot_loss(mask, count)
    assert not snapshot[0].requires_grad
    with torch.no_grad():
        mask.zero_()
        count.zero_()
    record = obs.read_loss(snapshot, 2)
    assert record["mask_tokens"] == 3 and record["reported_tokens"] == 4
    assert record["rows"] == obs.loss_mask_rows(torch.tensor([[1, 0], [1, 1]]), 2)
    with pytest.raises(RuntimeError, match="length"):
        obs.read_loss(snapshot, 3)


def test_loss_snapshot_rejects_missing_or_invalid_count(module):
    torch = pytest.importorskip("torch")
    obs = module("batch_identity")
    mask = torch.zeros(1, 2)
    assert obs.read_loss(obs.snapshot_loss(mask, 0), 2)["reported_tokens"] == 0
    for count in (None, True, torch.tensor([1, 2]), 0.5, -1, float("nan"), float("inf")):
        with pytest.raises(RuntimeError, match="count"):
            obs.read_loss(obs.snapshot_loss(mask, count), 2)
    with pytest.raises(RuntimeError, match="non-binary"):
        obs.read_loss(obs.snapshot_loss(torch.tensor([1., 0.8]), 2), 2)


def test_contiguous_shards_and_replica_deduplication(module):
    merge = module("batch_identity").merge_batches
    a, b, c, d = [dict(sample_id=str(i), mask_id="valid", tokens=i) for i in range(4)]
    actual = merge([(1, [b, d]), (0, [a, c]), (0, [a, c])], dp=2, micro_batch=1, micro_batches=2)
    simple = merge([(0, [a, b, c, d])], dp=1, micro_batch=4, micro_batches=1)
    assert actual == simple and actual["samples"] == 4 and actual["tokens"] == 6
    with pytest.raises(RuntimeError, match="replicas"):
        merge([(0, [a, b]), (0, [a, c])], dp=1, micro_batch=2, micro_batches=1)
    with pytest.raises(RuntimeError, match="missing"):
        merge([(0, [b, d])], dp=2, micro_batch=1, micro_batches=2)


def test_repartition_keeps_order_but_detects_swaps_with_equal_counts(module):
    merge = module("batch_identity").merge_batches
    rows = [dict(sample_id=f"s{i}", mask_id=f"m{i}", tokens=3) for i in range(8)]

    def regroup(items, dp):
        replicas = [(r, items[r::dp]) for r in reversed(range(dp))]
        return merge(replicas, dp=dp, micro_batch=1, micro_batches=len(items) // dp)

    ref = regroup(rows, 4)
    assert ref == regroup(rows, 2)
    swapped = regroup([rows[1], rows[0], *rows[2:]], 2)
    assert swapped["tokens"] == ref["tokens"]
    assert swapped["sample_id"] != ref["sample_id"]
    assert swapped["mask_id"] != ref["mask_id"]


def test_stage_alignment_preserves_pairing_order_and_repeated_rows(module):
    align = module("batch_identity").align_stage_rows
    fields = {
        "input": [(1, ["b", "c"]), (0, ["a", "b"]), (0, ["a", "b"])],
        "label": [(0, ["x", "y"]), (1, ["y", "z"])],
    }
    shape = dict(dp=2, micro_batch=1, micro_batches=2)
    ref = align(fields, **shape)
    assert ref == align(
        {"label": [(0, list("xyyz"))], "input": [(0, list("abbc"))]},
        dp=1, micro_batch=2, micro_batches=2,
    )
    assert len(ref) == 4 and ref[1] == ref[2] == {"input": "b", "label": "y"}
    moved = align(dict(fields, label=[(0, ["y", "x"]), (1, ["y", "z"])]), **shape)
    assert [r["input"] for r in ref] == [r["input"] for r in moved]
    assert sorted(r["label"] for r in ref) == sorted(r["label"] for r in moved)
    assert moved != ref


@pytest.mark.parametrize("labels, reason", [
    ([], "missing DP rank"),
    ([(0, ["x"])], "local batch size"),
    ([(0, "xy")], "sequence"),
    ([(0, ["x", None])], "missing row ID"),
    ([(0, ["x", "y"]), (0, ["y", "x"])], "replicas disagree"),
])
def test_stage_alignment_requires_complete_independent_fields(module, labels, reason):
    align = module("batch_identity").align_stage_rows
    with pytest.raises(RuntimeError, match=reason):
        align({"input": [(0, ["a", "b"])], "label": labels}, dp=1, micro_batch=1, micro_batches=2)


def test_merge_update_uses_actual_masks_and_logical_microbatch_order(module):
    obs = module("batch_identity")
    dims = dict(dp=2, micro_batch=2, micro_batches=2)
    masks = [[1, 0], [0, 1], [1, 1], [0, 0]] * 2
    batch = {k: Tensor(masks) for k in ("tokens", "labels", "position_ids", "loss_mask")}
    rows = obs.sample_rows(batch, 2)
    inputs = [(0, rows[:2] + rows[4:6]), (1, rows[2:4] + rows[6:])]
    masks[6] = [1, 0]
    masks[0] = [0, 1]
    used = obs.loss_mask_rows(Tensor(masks), 2)

    def observed(offset):
        group = used[offset:offset + 2]
        n = sum(r["tokens"] for r in group)
        return dict(rows=group, mask_tokens=n, reported_tokens=n)

    a, b = (0, [observed(0), observed(4)]), (1, [observed(2), observed(6)])
    result = obs.merge_update(inputs[::-1], losses=[b, a, b], **dims)
    assert result["changed_rows"] == [0, 6]
    assert result["denominator_mismatches"] == []
    assert result["input_mask"]["tokens"] == 8
    assert result["fields"]["tokens"] == result["fields"]["reported_tokens"] == 7
    assert result["fields"]["positions"] == 16 and result["fields"]["samples"] == 8
    assert result["fields"]["loss_mask_id"] == obs.merge_loss_masks(
        [(0, used)], dp=1, micro_batch=8, micro_batches=1
    )["loss_mask_id"]
    with pytest.raises(RuntimeError, match="missing DP"):
        obs.merge_update(inputs, losses=[b, b], **dims)
    with pytest.raises(RuntimeError, match="wrong local batch"):
        obs.merge_update(inputs, losses=[(0, [observed(0)]), b], **dims)
    with pytest.raises(RuntimeError, match="replicas disagree"):
        obs.merge_update(inputs, losses=[a, b, (1, a[1])], **dims)
    a[1][0]["reported_tokens"] += 1
    b[1][1]["reported_tokens"] -= 1
    result = obs.merge_update(inputs, losses=[a, b], **dims)
    assert result["loss"]["reported_tokens"] == result["loss"]["tokens"]
    assert [d["dp_rank"] for d in result["denominator_mismatches"]] == [0, 1]
    assert "reported_tokens" not in result["fields"]
