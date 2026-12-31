"""One step with unequal DP counts and duplicate TP reporters, without collectives."""

import pytest

from .test_measurement_streams import PREFIX, logs
from .test_replica_updates import PRINT, SETTINGS
from flagscale_agent.react.training import measurements as m


@pytest.fixture
def observed(tmp_path, monkeypatch, capsys):
    torch = pytest.importorskip("torch")

    def forbid(*args, **kwargs):
        pytest.fail("observation attempted a distributed reduction")

    monkeypatch.setattr(torch.distributed, "all_reduce", forbid)
    # Counts are separate fixtures for framework return values, not computed from masks.
    batches = (
        (([1, 1, 1, 1], 4), ([0, 1, 1, 0], 2)),
        (([0, 0, 0, 0], 0), ([0, 0, 1, 0], 1)),
    )

    def run(global_count=None, swap_counts=False):
        files = {"train": [PRINT], "peer": []}
        for rank in range(4):
            shard = rank // 2
            cap = m.batches.BatchCapture(
                rank=rank, dp_rank=shard, dp=2, micro_batch=1, micro_batches=2, seq_length=4
            )
            for mb, (mask, count) in enumerate(batches[shard]):
                tokens = torch.arange(4).view(1, 4) + 4 * (2 * mb + shard)
                cap.inputs(
                    1,
                    mb,
                    dict(
                        tokens=tokens,
                        labels=tokens + 1,
                        position_ids=tokens % 4,
                        loss_mask=torch.ones_like(tokens),
                    ),
                )
                effective = torch.tensor([mask])
                denominator = torch.tensor(batches[shard][1 - mb][1] if swap_counts else count)
                cap.loss(1, mb, effective, denominator)
                effective.zero_()
                denominator.zero_()
            cap.finish(1, updated=True)
            for item in cap.events():
                m.observations.emit(**item)
            if rank == 0 and global_count is not None:
                m.observations.emit(
                    "update_loss",
                    iteration=1,
                    reduction="global",
                    loss_steps=1,
                    reported_tokens=global_count,
                    value=2.125,
                )
            files[("train", "peer")[shard]].extend(
                PREFIX + line for line in capsys.readouterr().out.splitlines()
            )
        return m.analyze(logs(tmp_path, **files), SETTINGS, [])

    return run


def test_unequal_dp_counts_offline_do_not_fabricate_a_global_loss(observed):
    result, (row,) = observed()
    # 6 + 1, not rank zero x DP (12), sum of replicas (14), or positions (16).
    assert row["tokens"] == row["reported_tokens"] == 7
    assert row["positions"] == 16 and result["performance"]["tokens_s"] == pytest.approx(500)
    assert "update_loss" not in row and row["loss"] == 2
    assert result["evidence"]["log_span"] == "unobserved"
    assert result["evidence"]["log_span_warning"]
    assert result["evidence"]["missing"] == ["initial_id"]
    assert not result["workload_complete"]


def test_independently_observed_loss_requires_matching_actual_denominator(observed):
    result, (row,) = observed(global_count=7)
    assert row["loss"] == 2 and row["update_loss"] == 2.125
    assert result["evidence"]["loss_source"] == "update_loss"
    assert result["evidence"]["log_span"] == "unobserved"
    for estimated in (6, 12, 14, 16):
        with pytest.raises(ValueError, match="matching denominator"):
            observed(global_count=estimated)


def test_local_mistakes_cannot_cancel_even_when_global_denominator_matches(observed):
    with pytest.raises(ValueError, match="local loss denominator mismatch"):
        observed(global_count=7, swap_counts=True)
