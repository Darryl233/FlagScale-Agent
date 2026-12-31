"""Logical coverage can differ from both rank coverage and parameter equality."""

import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

from .test_native import call as call
from .test_runtime import rt as rt


def matrix(m, i=0, j=0, h=16, w=8):
    return m.tile(
        "embedding",
        phase="loaded",
        replica="dp0",
        global_shape=[16, 8],
        offset=[i, j],
        shape=[h, w],
    )


def capture_all(m, shards, value, plan):
    records = []
    for spec in shards:
        i, j = spec["offset"]
        h, w = spec["shape"]
        records.extend(m.capture_shard(spec, value[i : i + h, j : j + w], plan))
    return json.loads(json.dumps(records))


def test_tp4_tp8_preserves_logical_coordinates_and_detects_reordering(module):
    torch = pytest.importorskip("torch")
    m = module("parameter_identity")
    x = torch.arange(128, dtype=torch.bfloat16).reshape(16, 8).requires_grad_()
    a = [matrix(m, i, h=4) for i in range(0, 16, 4)]
    b = [matrix(m, i, h=2) for i in range(0, 16, 2)]
    expected = m.common_tiles(matrix(m), a[::-1], b)
    assert expected == b == m.common_tiles(matrix(m), b, a)
    left = capture_all(m, a, x, expected)
    right = capture_all(m, b, x.detach().clone(), expected)
    result = m.align(expected, left, right)
    assert all(r["different"] == [] for r in result["rows"])
    (cover,) = result["coverage"]
    assert cover["full_tensor_compared"] and cover["compared_numel"] == 128
    assert cover["planned_numel"] == cover["global_numel"] and cover["overlaps"] == []
    y = x.detach().clone()
    y[11, [0, 1]] = y[11, [1, 0]]
    assert torch.equal(x.sum(), y.sum())
    changed = m.align(expected, left, capture_all(m, b, y, expected))
    assert changed["coverage"] == result["coverage"]
    assert [(r["tile"]["offset"], r["different"]) for r in changed["rows"] if r["different"]] == [
        ([10, 0], ["sha256"])
    ]
    assert x.requires_grad and x[11, 0].item() == 88


def test_orthogonal_shards_partial_sampling_and_missing_observations(module):
    torch = pytest.importorskip("torch")
    m = module("parameter_identity")
    x = torch.arange(128, dtype=torch.float32).reshape(8, 16).T
    rows = [matrix(m, i, h=4) for i in range(0, 16, 4)]
    cols = [matrix(m, j=j, w=4) for j in range(0, 8, 4)]
    plan = m.common_tiles(matrix(m, 3, 2, 5, 4), rows, cols)
    assert plan == [
        matrix(m, 3, 2, 1, 2),
        matrix(m, 3, 4, 1, 2),
        matrix(m, 4, 2, 4, 2),
        matrix(m, 4, 4, 4, 2),
    ]
    assert m.capture_shard(rows[2], x[8:12], plan) == []
    a, b = capture_all(m, rows, x, plan), capture_all(m, cols, x, plan)
    match = m.align(plan, a, b)
    assert all(row["different"] == [] for row in match["rows"])
    (scope,) = match["coverage"]
    assert scope["planned_numel"] == scope["compared_numel"] == 20
    assert not scope["full_tensor_compared"] and scope["global_numel"] == 128
    short = m.align(plan, a[:-1], b)
    assert short["rows"][-1]["different"] is None
    assert short["coverage"][0]["compared_numel"] == 12
    assert m.align(plan, [], [])["coverage"][0]["compared_numel"] == 0


def test_reject_overlap_gap_partial_shard_and_shape_mismatch(module):
    torch = pytest.importorskip("torch")
    m = module("parameter_identity")
    full = matrix(m)
    head = matrix(m, h=8)
    overlap = matrix(m, i=6, h=8)
    x = torch.zeros((16, 8))
    with pytest.raises(ValueError, match="overlapping"):
        m.common_tiles(full, [head, overlap], [full])
    with pytest.raises(ValueError, match="cover"):
        m.common_tiles(full, [full], [head])
    with pytest.raises(ValueError, match="empty"):
        m.common_tiles(full, [], [full])
    with pytest.raises(ValueError, match="partial"):
        m.capture_shard(head, x[:8], [full])
    with pytest.raises(ValueError, match="shape"):
        m.capture_shard(head, x, [head])
    with pytest.raises(ValueError, match="overlapping"):
        m.capture_shard(full, x, [head, overlap])
    # Overlapping legacy samples remain inspectable but can never certify full coverage.
    pair = [m.capture(head, x[:8]), m.capture(overlap, x[6:14])]
    (scope,) = m.align([head, overlap], pair, pair)["coverage"]
    assert scope["overlaps"] == ["expected", "left", "right"]
    assert not scope["full_tensor_compared"] and scope["compared_numel"] is None
    whole = m.capture(full, x)
    (extra,) = m.align([full], [whole, pair[0]], [whole])["coverage"]
    assert not extra["full_tensor_compared"] and extra["overlaps"] == ["left"]


@pytest.mark.parametrize(
    "change",
    [
        {"name": "unrelated"},
        {"replica": "dp1"},
        {"phase": "before_load"},
        {"global_shape": [32, 8]},
        {"offset": [-1, 0]},
        {"offset": [0, 1]},
        {"offset": [False, 0]},
        {"shape": [0, 8]},
        {"shape": [1]},
        {"shape": [17, 8]},
    ],
)
def test_invalid_shard_coordinates_or_logical_scope(module, change):
    m = module("parameter_identity")
    full = matrix(m)
    with pytest.raises(ValueError):
        m.common_tiles(full, [dict(full, **change)], [full])


def test_single_staged_module_roundtrip_to_native_parameters(call):
    torch = pytest.importorskip("torch")
    bundle = call("research", "stage", directory="search", modules=["parameter_identity"])
    (path,) = bundle["artifacts"]
    m = SimpleNamespace(**runpy.run_path(path))
    full = matrix(m)
    parts = [matrix(m, h=8), matrix(m, i=8, h=8)]
    expected = m.common_tiles(full, [full], parts)
    x = torch.arange(128).reshape(16, 8)
    left = m.capture_shard(full, x, expected)
    right = m.capture_shard(parts[0], x[:8], expected)
    request = Path("search/tiles.json")
    request.write_text(json.dumps(dict(expected=expected, left=left, right=right)))
    report = call("measure", "parameters", input=str(request))
    assert report == m.align(expected, left, right)
    assert not report["coverage"][0]["full_tensor_compared"]
    assert report["coverage"][0]["compared_numel"] == 64


def test_initial_marker_is_stable_across_common_tiles_not_only_element_counts(module):
    torch = pytest.importorskip("torch")
    m = module("parameter_identity")
    whole = matrix(m)
    left = [matrix(m, i, h=4) for i in range(0, 16, 4)]
    right = [matrix(m, 0, j, w=4) for j in range(0, 8, 4)]
    expected = m.common_tiles(whole, left, right)
    x = torch.arange(128, dtype=torch.bfloat16).reshape(16, 8)
    a = capture_all(m, left, x, expected)
    b = capture_all(m, right, x, expected)
    value = m.initial_marker([whole], a)
    assert value == m.initial_marker([whole], b[::-1])
    assert value["scope"] == "full_declared" and value["observed_numel"] == 128
    x[3, 2] += 1
    assert (
        m.initial_marker([whole], capture_all(m, right, x, expected))["initial_id"]
        != value["initial_id"]
    )
    assert m.initial_marker([whole], a[:-1])["scope"] == "partial"
    extra = dict(whole, name="missing")
    missing = m.initial_marker([whole, extra], a)
    assert missing["scope"] == "partial" and missing["inventory_id"] != value["inventory_id"]
    with pytest.raises(ValueError, match="overlapping"):
        m.initial_marker([whole], a + [m.capture(whole, x)])
    with pytest.raises(ValueError, match="outside"):
        m.initial_marker([extra], a)
    with pytest.raises(ValueError, match="whole"):
        m.initial_marker([left[0]], a)
    with pytest.raises(ValueError, match="inconsistent"):
        m.initial_marker([whole], a[1:] + [dict(a[0], dtype="other")])
