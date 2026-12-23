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
