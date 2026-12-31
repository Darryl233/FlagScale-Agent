"""Full logical microbatches from two endpoints, no GPU, model, or process launcher."""

from copy import deepcopy

import pytest

from .test_measurement_streams import HEADER, OPTIONS, PREFIX, SPAN, UPDATE, event, logs
from flagscale_agent.react.training import measurements as m

SETTINGS = dict(OPTIONS, seq_length=4)
PRINT = PREFIX + HEADER.replace("samples: 1", "samples: 4").replace("size: 1", "size: 4")


def sample(i):
    return dict(
        sample_id=f"{i:064x}",
        mask_id=f"{i + 4:064x}",
        loss_mask_id="a" * 64,
        positions=4,
        tokens=3,
    )


def records(dp=2, copies=1, initial="p"):
    data = []
    for rank in range(dp * copies):
        for j in reversed(range(4 // dp)):
            x = sample(j * dp + rank % dp)
            row = {k: x[k] for k in ("loss_mask_id", "positions", "tokens")}
            data.append(
                dict(
                    kind="replica_microbatch",
                    iteration=1,
                    rank=rank,
                    dp_rank=rank % dp,
                    dp=dp,
                    micro_batch=1,
                    micro_batches=4 // dp,
                    seq_length=4,
                    microbatch=j,
                    inputs=[x],
                    loss=dict(rows=[row], mask_tokens=3, reported_tokens=3),
                    updated=True,
                    initial_id=initial,
                )
            )
    return data


def check(tmp_path, data, base=None, extra=()):
    train, peer = [PRINT, event(SPAN), *extra], []
    for entry in data:
        (peer if entry["rank"] % 2 else train).append(event(entry))
    options = dict(SETTINGS, atol=0, rtol=0) if base else SETTINGS
    return m.analyze(logs(tmp_path, train=train, peer=peer), options, [], base)


def test_reorder_dp_microbatches_dedup_replicas_preserve_global_row_order(tmp_path):
    control = check(tmp_path, records(dp=1))
    trial = records(dp=2, copies=2)
    result, rows = check(tmp_path, trial, control)
    assert result["status"] == "checked" and result["workload_complete"]
    assert rows[0]["tokens"] == rows[0]["reported_tokens"] == 12
    info = result["evidence"]["replica_observations"]
    assert info["reporters"][1] == dict(rank=1, dp_rank=1, endpoint="peer", line_range=[1, 2])
    assert len(info["reporters"]) == 4 and not info["mask_changes"]
    for entry in trial:
        if entry["dp_rank"] == 0:
            entry["inputs"] = [sample(2 - 2 * entry["microbatch"])]
    diff, _ = check(tmp_path, trial, control)
    assert diff["status"] == "failed" and diff["failed_steps"] == [1]
    assert set(diff["numerical"]["updates"][0]["mismatched"]) == {"sample_id", "mask_id"}


@pytest.mark.parametrize(
    "case,error",
    [
        ("missing", "missing replica"),
        ("missing_dp", "missing DP rank"),
        ("duplicate", "duplicate replica"),
        ("boolean", "integers"),
        ("miscount", "denominator mismatch"),
        ("changed", "replicas disagree"),
        ("zero", "optimizer update not successful"),
        ("scope", "initial_id"),
        ("stream", "duplicate global update"),
        ("rank", "endpoint or DP rank"),
        ("len", "invalid replica coordinates"),
        ("invalid", "row identity"),
        ("align", "dimensions"),
        ("iteration", "coordinates"),
    ],
)
def test_ambiguous_replica_observations_never_project_a_global_update(tmp_path, case, error):
    data = records(copies=2)
    extra = []
    if case == "missing":
        data.pop()
    if case == "missing_dp":
        data = [x for x in data if x["dp_rank"] == 0]
    if case == "duplicate":
        data.append(deepcopy(data[0]))
    if case == "boolean":
        data[0]["rank"] = False
    if case == "miscount":
        for x in data:
            x["loss"]["reported_tokens"] += (-1) ** x["microbatch"]
    if case == "changed":
        data[0]["inputs"][0]["sample_id"] = "b" * 64
    if case == "zero":
        data[-1]["updated"] = False
    if case == "scope":
        data[-1].pop("initial_id")
    if case == "stream":
        extra.append(event(UPDATE))
    if case == "rank":
        data[1]["dp_rank"] = 1
    if case == "len":
        data[0]["seq_length"] = 8
    if case == "invalid":
        data[0]["loss"]["rows"][0]["tokens"] = True
    if case == "align":
        data[1]["dp"] = 4
    if case == "iteration":
        data[1]["iteration"] = 2
    with pytest.raises(ValueError, match=error):
        check(tmp_path, data, extra=extra)


def test_initial_identity_stays_unknown_and_loss_mask_changes_stay_visible(tmp_path):
    data = records()
    for entry in data:
        del entry["initial_id"]
    data[0]["loss"]["rows"][0]["loss_mask_id"] = "c" * 64
    result, _ = check(tmp_path, data)
    assert result["evidence"]["missing"] == ["initial_id"] and not result["workload_complete"]
    assert result["evidence"]["replica_observations"]["mask_changes"] == [
        dict(iteration=1, rows=[2])
    ]


def test_deferred_torch_capture_through_real_emit_and_native_parser(tmp_path, capsys):
    torch = pytest.importorskip("torch")
    files = {"train": [PRINT, event(SPAN)], "peer": []}
    for rank, endpoint in enumerate(files):
        trace = m.batches.BatchCapture(
            rank=rank, dp=2, dp_rank=rank, micro_batches=2, micro_batch=1, seq_length=4
        )
        for mb in range(2):
            tokens = torch.arange(4).reshape(1, 4) + 10 * (mb * 2 + rank)
            mask = torch.tensor([[1.0, 0.0, 1.0, 1.0]])
            trace.inputs(
                1,
                mb,
                dict(tokens=tokens, labels=tokens + 1, position_ids=tokens % 4, loss_mask=mask),
            )
            trace.loss(1, mb, mask, torch.tensor(3))
            mask.zero_()
        trace.finish(1, updated=True, initial_id="common")
        for observation in trace.events():
            m.observations.emit(**observation)
        files[endpoint].extend(PREFIX + line for line in capsys.readouterr().out.splitlines())
    result, rows = m.analyze(logs(tmp_path, **files), SETTINGS, [])
    assert result["workload_complete"] and result["status"] == "reference"
    assert rows[0]["tokens"] == 12 and rows[0]["initial_id"] == "common"
