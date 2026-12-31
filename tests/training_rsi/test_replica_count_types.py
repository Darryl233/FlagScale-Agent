"""Identical numeric values of different JSON types must not survive replica deduplication."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from .test_native import call as call
from .test_replica_updates import check, records
from .test_runtime import rt as rt


@pytest.mark.parametrize("bad", [True, 1.0])
@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize(
    "field",
    [
        "input.tokens",
        "input.positions",
        "mask_tokens",
        "reported_tokens",
        "loss.tokens",
        "loss.positions",
    ],
)
def test_manual_measure_batch_checks_all_copies_before_dedup(call, bad, first, field):
    row = dict(loss_mask_id="mask", tokens=1, positions=1)
    sample = dict(row, sample_id="sample", mask_id="input")
    obs = dict(rows=[row], mask_tokens=1, reported_tokens=1)
    request = dict(
        dp=1,
        micro_batch=1,
        micro_batches=1,
        replicas=[[0, [sample]], [0, [deepcopy(sample)]]],
        losses=[[0, [obs]], [0, [deepcopy(obs)]]],
    )
    idx = 0 if first else 1
    item = request["losses"][idx][1][0]
    if field.startswith("input."):
        item = request["replicas"][idx][1][0]
    if field.startswith("loss."):
        item = item["rows"][0]
    item[field.split(".")[-1]] = bad
    path = Path("manual.json")
    path.write_text(json.dumps(request))
    call("measure", "batch", input=str(path), error="count")


@pytest.mark.parametrize("field", ["reported_tokens", "mask_tokens"])
@pytest.mark.parametrize("bad", [True, 1.0])
@pytest.mark.parametrize("index", [0, 4])
def test_megatron_replica_does_not_mask_bad_denominator_on_later_rank(tmp_path, field, bad, index):
    data = records(copies=2)
    for event in data:
        event["inputs"][0]["tokens"] = 1
        event["loss"]["rows"][0]["tokens"] = 1
        event["loss"]["mask_tokens"] = 1
        event["loss"]["reported_tokens"] = 1
    control = check(tmp_path, data)
    data[index]["loss"][field] = bad
    with pytest.raises(ValueError, match="token count"):
        check(tmp_path, data, control)
