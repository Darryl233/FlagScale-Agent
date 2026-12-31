"""Device-free regression tests for one-layer GTP accounting."""

import math
from importlib import import_module

import pytest

gtp = import_module("flagscale_agent.skills.training-rsi.scripts.prediction.gtp")
MIB = 2**20
GIB = 2**30
HLE = dict(tokens=2048, hidden=2048, intermediate=512, experts=256, topk=8)


def test_paper_single_microbatch_and_continuous_stationary_point():
    # Eq. 2 with full parameter and activation re-materialization.
    s, h, i, t, c = 8192, 1024, 4096, 4, 2
    result = gtp.dense(
        tokens=s // c, hidden=h, intermediate=i, tp=t, shards=c, swiglu=False, grad_bytes=2
    )
    assert result["weight_ag_bytes"] + result["grad_rs_bytes"] == 2 * 6 * h * i / t * (1 - 1 / c)
    assert result["tp_ag_bytes"] + result["tp_rs_bytes"] == 2 * 5 * s * h / c * (1 - 1 / t)
    assert result["boundary_bytes"] == 2 * s * h // (t * c)
    assert result["weight_bytes"] == 2 * 2 * h * i // (t * c)
    optimum = gtp.optimal_tp(
        intermediate=i, local_tokens=s // (t * c), activation_bw=2, weight_bw=1
    )
    assert optimum == pytest.approx(math.sqrt(9.6))


def test_shared_expert_reuses_materialized_weights_through_backward():
    args = dict(tokens=8192, hidden=2048, intermediate=512, tp=4)
    sp = gtp.dense(**args)
    local = gtp.dense(
        tokens=2048, hidden=2048, intermediate=512, tp=1, shards=4, retain_weight=True
    )
    assert sp["flops"] == local["flops"]
    assert sp["weight_bytes"] == local["weight_bytes"] == 1.5 * MIB
    assert sp["tp_ag_bytes"] + sp["tp_rs_bytes"] == 120 * MIB
    assert local["weight_ag_bytes"] == 4.5 * MIB
    assert local["grad_rs_bytes"] == 9 * MIB
    assert local["view_bytes"] == 6 * MIB
    ar = gtp.dense(**args, sp=False)
    assert ar["tp_ag_bytes"] == ar["tp_rs_bytes"] == 0
    assert ar["tp_ar_bytes"] == 96 * MIB


@pytest.mark.parametrize("etp,ep,traffic", [(4, 4, 360), (2, 8, 120), (1, 16, 0)])
def test_independent_expert_groups(etp, ep, traffic):
    r = gtp.expert(**HLE, ep=ep, etp=etp)
    assert r["weight_bytes"] == 96 * MIB
    assert r["local_experts"] == 256 // ep
    assert r["fc1_shape"] == [1024, 1024 // etp, 2048]
    assert r["fc2_shape"] == [1024, 2048, 512 // etp]
    assert r["flops"] == 3 * (2 * 2048 * 8 * 3 * 2048 * 512)
    assert r["input_bytes"] == 64 * etp * MIB
    assert r["activation_bytes"] == 16 * MIB
    assert (r["etp_ag_bytes"] + r["etp_rs_bytes"]) * 40 * 8 == traffic * GIB
    assert r["ep_dispatch_bytes"] == r["ep_combine_bytes"] == 128 * MIB
    assert r["ep_prob_bytes"] == 2 * 2048 * 8 * 4
    assert r["etp_prob_bytes"] == (etp - 1) * r["ep_prob_bytes"]


@pytest.mark.parametrize("etp,egtp,x,w", [(4, 1, 360, 0), (2, 2, 120, 120), (1, 4, 0, 360)])
def test_weight_activation_tradeoff_at_fixed_ep(etp, egtp, x, w):
    r = gtp.expert(**HLE, ep=4, etp=etp, egtp=egtp)
    assert r["view_bytes"] == egtp * r["weight_bytes"] == egtp * 96 * MIB
    assert (r["etp_ag_bytes"] + r["etp_rs_bytes"]) * 40 * 8 == x * GIB
    assert (r["weight_ag_bytes"] + r["grad_rs_bytes"]) * 40 * 8 == w * GIB


def test_backward_inverts_collectives_and_replay_repeats_only_forward():
    r = gtp.expert(**HLE, ep=4, etp=2, egtp=2, replay=1)
    assert r["etp_ag_bytes"] == 2048 * 8 * 2048 * (2 * 2 + 4)
    assert r["etp_rs_bytes"] == 2048 * 8 * 2048 * (2 * 4 + 2)
    assert r["flops"] == 4 * r["fwd_flops"]
    assert r["recompute_flops"] == r["fwd_flops"]
    assert r["weight_ag_bytes"] == 3 * 96 * MIB
    assert r["grad_rs_bytes"] == 2 * 96 * MIB
    b = gtp.expert(**HLE, ep=4, etp=2, egtp=2, replay=1, y_bytes=2)
    assert b["etp_ag_bytes"] == b["etp_rs_bytes"] == 2048 * 8 * 2048 * 6
    assert b["ep_combine_bytes"] == r["ep_combine_bytes"]


def test_one_gemm_overlap_ratio():
    result = gtp.expert(**HLE, ep=8, etp=1, egtp=2)
    assert result["rows_per_expert"] == 512
    assert gtp.overlap_ratio(
        rows=result["rows_per_expert"], shards=2, flops_per_s=200e12, bytes_per_s=195.3125e9
    ) == pytest.approx(1)
    with pytest.raises(ValueError):
        gtp.overlap_ratio(rows=512, shards=1, flops_per_s=200e12, bytes_per_s=1e9)


@pytest.mark.parametrize("shards", [2, 3, 4, 6, 9, 16])
def test_inverse_overlap_thresholds_round_trip(shards):
    rates = dict(flops_per_s=200e12, weight_bytes=2)
    bw = gtp.min_overlap_bandwidth(rows=1000, shards=shards, **rates)
    assert gtp.overlap_ratio(rows=1000, shards=shards, bytes_per_s=bw, **rates) == pytest.approx(1)
    assert gtp.max_overlap_shards(rows=1000, bytes_per_s=bw, **rates) == shards
    rows = gtp.min_overlap_rows(shards=shards, bytes_per_s=50e9, **rates)
    assert gtp.max_overlap_shards(rows=rows, bytes_per_s=50e9, **rates) == shards
    assert gtp.max_overlap_shards(rows=rows * 0.999, bytes_per_s=50e9, **rates) == shards - 1


def test_overlap_shard_limits_and_fractional_mean_rows():
    rates = dict(flops_per_s=8, bytes_per_s=2, weight_bytes=1)
    assert gtp.max_overlap_shards(rows=0.99, **rates) == 1
    assert gtp.max_overlap_shards(rows=1, **rates) == 2
    assert gtp.max_overlap_shards(rows=2, **rates) == math.inf
    rows = gtp.min_overlap_rows(shards=2, flops_per_s=5, bytes_per_s=2)
    assert rows == 1.25
    assert (
        gtp.min_mbs_for_rows(
            rows=rows, tokens_per_sample=5, batch_per_replica=4, experts=8, topk=1, ep=2
        )
        == 1
    )


def test_hle_16_ranks_tp2_overlap_requires_a_larger_microbatch():
    # At MBS=1 EP16 would suffice for rows alone, but EP16 * EGTP2 needs 32 ranks.
    rates = dict(flops_per_s=200e12, bytes_per_s=50e9, shards=2)
    rows = gtp.min_overlap_rows(**rates)
    assert rows == 2000
    ep = dict(tokens=4096, experts=256, topk=8, egtp=2)
    assert gtp.min_ep_for_rows(rows=rows, **ep) == 16
    assert gtp.min_ep_for_rows(rows=rows, **ep, expert_ranks=16) is None
    assert gtp.min_ep_for_rows(rows=rows, **ep, expert_ranks=32) == 16
    mbs = dict(tokens_per_sample=4096, batch_per_replica=4, experts=256, topk=8, ep=8)
    assert gtp.min_mbs_for_rows(rows=rows, **mbs) == 2
    assert gtp.min_mbs_for_rows(rows=2049, **mbs) == 4
    assert gtp.min_mbs_for_rows(rows=4097, **mbs) is None
    for m in (1, 2):
        shape = gtp.expert(**{**HLE, "tokens": m * 4096}, ep=8, etp=1, egtp=2)
        assert shape["rows_per_expert"] == m * 1024
        assert gtp.overlap_ratio(rows=shape["rows_per_expert"], **rates) == pytest.approx(0.512 * m)


def test_etp_split_includes_probability_bytes_and_returns_all_ties():
    args = dict(**HLE, ep=4, group_size=4)
    assert gtp.optimal_etp(**args, activation_bw=50e9, weight_bw=50e9) == (2,)
    assert gtp.optimal_etp(**args, activation_bw=50e9, weight_bw=300e9) == (1,)
    assert gtp.optimal_etp(**args, activation_bw=300e9, weight_bw=50e9) == (4,)
    r = gtp.expert(**HLE, ep=4, etp=2, egtp=2)
    x = r["etp_ag_bytes"] + r["etp_rs_bytes"] + r["etp_prob_bytes"]
    w = r["weight_ag_bytes"] + r["grad_rs_bytes"]
    # ETP 1, 2, 4 transfer (0,3w), (x,w), (3x,0) respectively.
    assert gtp.optimal_etp(**args, activation_bw=x, weight_bw=2 * w) == (1, 2)
    assert gtp.optimal_etp(**args, activation_bw=2 * x, weight_bw=w) == (2, 4)
    args.update(intermediate=510)
    assert gtp.optimal_etp(**args, activation_bw=1e9, weight_bw=1) == (2,)


def test_weight_transfer_strict_crossover_with_replayed_forward():
    hle = {**HLE, "tokens": 4096, "etp": 1, "replay": 1}
    plain = gtp.expert(**hle, ep=16)
    sharded = gtp.expert(**hle, ep=8, egtp=2)
    # Half the hidden rows go off-node at EP16. Exclude probability metadata.
    x = (plain["ep_dispatch_bytes"] + plain["ep_combine_bytes"]) * 40 * 4 // 2
    w = (sharded["weight_ag_bytes"] + sharded["grad_rs_bytes"]) * 40
    assert (x / GIB, w / GIB) == (60, 18.75)
    args = dict(batch_per_replica=4, activation_bytes_per_step=x, weight_bytes_per_microbatch=w)
    assert gtp.min_mbs_for_weight_transfer(**args, activation_bw=1, weight_bw=1) == 2
    assert gtp.min_mbs_for_weight_transfer(**args, activation_bw=8, weight_bw=5) == 4
    assert gtp.min_mbs_for_weight_transfer(**args, activation_bw=16, weight_bw=5) is None


@pytest.mark.parametrize("x,w,mbs", [(3, 1, None), (0, 1, None), (3, 0, 1)])
def test_decimal_rate_tie_and_empty_traffic(x, w, mbs):
    assert (
        gtp.min_mbs_for_weight_transfer(
            batch_per_replica=4,
            activation_bytes_per_step=x,
            weight_bytes_per_microbatch=w,
            activation_bw=3.3,
            weight_bw=1.1,
        )
        == mbs
    )


def test_aligned_storage_bound_and_prefetch_have_separate_budgets():
    assert gtp.shard_rows(rows=224, shards=4, alignment=32) == 64
    for capacity, minimum in [(0, None), (31, None), (63, 7), (64, 4), (224, 1)]:
        assert (
            gtp.min_shards_for_memory(
                rows=224, row_bytes=128, budget_bytes=capacity * 128, alignment=32
            )
            == minimum
        )
    assert gtp.prefetch_bounds(
        transfer_ms=3, compute_ms=2, view_bytes=1024, headroom_bytes=2048
    ) == {
        "min_distance": 2,
        "max_distance": 2,
        "steady_state_bandwidth": False,
    }
    assert gtp.prefetch_bounds(
        transfer_ms=2, compute_ms=2, view_bytes=1024, headroom_bytes=1023
    ) == {
        "min_distance": 1,
        "max_distance": 0,
        "steady_state_bandwidth": True,
    }


def test_invalid_inverse_inputs():
    with pytest.raises(ValueError):
        gtp.min_overlap_rows(shards=1, flops_per_s=1, bytes_per_s=1)
    with pytest.raises(ValueError):
        gtp.min_overlap_bandwidth(shards=2, flops_per_s=math.nan, rows=10)
    with pytest.raises(ValueError):
        gtp.min_ep_for_rows(rows=10, tokens=1, experts=4, topk=5)
    with pytest.raises(ValueError):
        gtp.min_shards_for_memory(rows=12, row_bytes=2, budget_bytes=-1)
    with pytest.raises(ValueError):
        gtp.optimal_etp(**HLE, ep=4, group_size=4, activation_bw=0, weight_bw=1)


@pytest.mark.parametrize(
    "bad",
    [
        dict(ep=3),
        dict(etp=3),
        dict(topk=257),
        dict(tokens=True),
        dict(replay=-1),
        dict(grad_bytes=0),
        dict(swiglu="false"),
    ],
)
def test_invalid_settings_raise_instead_of_rounding(bad):
    with pytest.raises(ValueError):
        gtp.expert(**{**HLE, "ep": 4, "etp": 4, **bad})
