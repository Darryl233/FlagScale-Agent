"""A sample covers its declared logical positions and observation phase only."""

import json

import pytest


def test_parameter_coverage(module):
    torch = pytest.importorskip("torch")
    observer = module("parameter_identity")

    def spec(replica, start=0, phase="first_use"):
        return observer.tile(
            "layer.weight",
            phase=phase,
            replica=replica,
            global_shape=[4, 3],
            offset=[start, 0],
            shape=[2, 3],
        )

    a, b, c = spec("a"), spec("b"), spec("c", 2)
    x = torch.arange(6, dtype=torch.bfloat16).view(3, 2).T.requires_grad_()
    y = x.detach().clone()
    y[0, 0], y[0, 1] = 3, 0  # Equal sums, different positions.
    left = [observer.capture(a, x), observer.capture(b, x)]
    right = [
        observer.capture(b, y),
        observer.capture(a, x.detach().contiguous()),
        observer.capture(spec("c", 2, "construct"), x),
    ]
    join = observer.align([a, b, c], json.loads(json.dumps(left)), right)
    assert join["expected"] == 3
    assert join["left"] == dict(observed=2, in_plan=2, sampled_bytes=24)
    assert join["right"] == dict(observed=3, in_plan=2, sampled_bytes=36)
    rows = {(r["tile"]["replica"], r["tile"]["phase"]): r for r in join["rows"]}
    assert rows["a", "first_use"]["different"] == []
    assert rows["b", "first_use"]["different"] == ["sha256"]
    absent = rows["c", "first_use"]
    assert absent["expected"] and not absent["left"] and not absent["right"]
    assert absent["different"] is None
    assert not rows["c", "construct"]["expected"]
    assert rows["c", "construct"]["right"] and not rows["c", "construct"]["left"]
    assert x.requires_grad and x[0, 0].item() == 0
    with pytest.raises(ValueError, match="duplicate"):
        observer.align([a], left + left, right)
    with pytest.raises(ValueError, match="outside"):
        spec("d", 3)
    with pytest.raises(ValueError, match="shape"):
        observer.capture(a, x.T)


def test_logical_positions_and_dtype(module):
    torch = pytest.importorskip("torch")
    observer = module("parameter_identity")
    p = observer.tile("p", phase="init", replica="0", global_shape=[4], offset=[0], shape=[1])
    q = dict(p, offset=[2])
    x = torch.zeros(4, dtype=torch.float32)
    a = observer.capture(p, x[:1])
    b = observer.capture(q, x[2::2])
    c = observer.capture(p, x[:1].view(torch.int32))
    report = observer.align([p, q], [a], [b, c])
    assert report["rows"][0]["different"] == ["dtype"]
    assert report["rows"][1]["different"] is None
    with pytest.raises(ValueError, match="metadata"):
        observer.align([p], [dict(a, sha256=None)], [a])
    assert observer.align([p], [], [])["rows"][0]["different"] is None
