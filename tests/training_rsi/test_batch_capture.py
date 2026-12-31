"""Staged batch observations, with no training framework or accelerator required."""

import json

import pytest

torch = pytest.importorskip("torch")

DIMS = dict(rank=9, dp_rank=1, dp=2, micro_batch=2, micro_batches=1, seq_length=3)


def batch():
    return dict(
        tokens=torch.tensor([[1, 2, 3], [4, 5, 6]]),
        labels=torch.tensor([[2, 3, 4], [5, 6, 7]]),
        position_ids=torch.tensor([[0, 1, 2], [0, 1, 2]]),
        loss_mask=torch.tensor([[1, 0, 1], [0, 0, 1]], dtype=torch.bfloat16),
    )


def test_capture_is_deferred_and_survives_reuse(module, monkeypatch, capsys):
    obs, writer = module("batch_identity"), module("observations")
    dims = dict(DIMS, micro_batches=2)
    capture = obs.BatchCapture(**dims)
    inputs = batch()
    effective = inputs["loss_mask"].flatten().clone().requires_grad_()
    count = torch.tensor(4)
    updated = torch.tensor(False)
    expected = []
    for i in (0, 1):
        sample = batch()
        sample["tokens"].add_(i)
        rows = obs.sample_rows(dict(sample, loss_mask=sample["loss_mask"].float()), 3)
        expected.append(
            dict(
                kind="replica_microbatch",
                iteration=1,
                microbatch=i,
                **dims,
                inputs=rows,
                loss=obs.read_loss(obs.snapshot_loss(effective, count), 3),
                updated=False,
                initial_id="initial",
            )
        )

    with monkeypatch.context() as m:

        def unexpected(*args, **kwargs):
            pytest.fail("host read during capture")

        for method in ("cpu", "numpy", "item", "tolist", "__bool__", "__int__", "__float__"):
            m.setattr(torch.Tensor, method, unexpected)
        for i in (0, 1):
            capture.inputs(1, i, inputs)
            inputs["tokens"].add_(1)
        for i in (1, 0):
            capture.loss(1, i, effective, count)
        capture.finish(1, updated=updated, initial_id="initial")

    assert torch.equal(inputs["labels"], batch()["labels"])
    assert torch.equal(effective, batch()["loss_mask"].flatten())
    assert effective.requires_grad and not updated.item() and count.item() == 4
    with torch.no_grad():
        for tensor in inputs.values():
            tensor.zero_()
        effective.zero_()
        count.zero_()
        updated.fill_(True)
    result = capture.events()
    assert result == expected
    assert result[0]["loss"]["mask_tokens"] == 3 and result[0]["loss"]["reported_tokens"] == 4
    for event in result:
        writer.emit(**event)
    assert [
        json.loads(line.removeprefix("TRAINING_RSI "))
        for line in capsys.readouterr().out.splitlines()
    ] == expected


def test_complete_iterations_and_optional_initial_id(module):
    cap = module("batch_identity").BatchCapture(**DIMS)
    for it in (1, 2):
        original = batch()
        cap.inputs(it, 0, original)
        cap.loss(it, 0, original["loss_mask"].float(), 3)
        cap.finish(it, updated=(it == 1))
    rows = cap.events()
    assert [(r["iteration"], r["updated"]) for r in rows] == [(1, True), (2, False)]
    assert all("initial_id" not in r for r in rows)


@pytest.mark.parametrize(
    "key,bad",
    [
        ("rank", -1),
        ("rank", True),
        ("dp_rank", -1),
        ("dp_rank", 2),
        ("dp", 0),
        ("micro_batch", 0),
        ("micro_batches", 1.0),
        ("seq_length", -2),
    ],
)
def test_dimensions(module, key, bad):
    with pytest.raises(RuntimeError):
        module("batch_identity").BatchCapture(**dict(DIMS, **{key: bad}))


def test_refuse_bad_indices_duplicates_missing_and_unfinished(module):
    cap = module("batch_identity").BatchCapture(**DIMS)
    data = batch()
    mask = data["loss_mask"]
    for it, mb in ((0, 0), (True, 0), (1, -1), (1, 1), (1, False)):
        with pytest.raises(RuntimeError):
            cap.inputs(it, mb, data)
        with pytest.raises(RuntimeError):
            cap.loss(it, mb, mask, 3)
    with pytest.raises(RuntimeError):
        cap.events()
    cap.inputs(2, 0, data)
    with pytest.raises(RuntimeError, match="duplicate"):
        cap.inputs(2, 0, data)
    with pytest.raises(RuntimeError, match="missing"):
        cap.finish(2, updated=True)
    cap.loss(2, 0, mask, 3)
    with pytest.raises(RuntimeError, match="duplicate"):
        cap.loss(2, 0, mask, 3)
    cap.finish(2, updated=False)
    with pytest.raises(RuntimeError, match="duplicate"):
        cap.finish(2, updated=True)
    with pytest.raises(RuntimeError, match="missing"):
        cap.events()
    cap.inputs(1, 0, data)
    cap.loss(1, 0, mask, 3)
    with pytest.raises(RuntimeError, match="missing"):
        cap.events()


def test_requires_entire_input_and_loss_rows(module):
    cap = module("batch_identity").BatchCapture(**DIMS)
    data = batch()
    for name in data:
        for value in (None, data[name][:1], data[name][:, :2], torch.zeros(2, 4)):
            with pytest.raises(RuntimeError, match=name):
                cap.inputs(1, 0, dict(data, **{name: value}))
    for shape in ((1, 3), (3, 2), (2, 4), (3,), (7,)):
        with pytest.raises(RuntimeError, match="shape"):
            cap.loss(1, 0, torch.zeros(shape), 3)


@pytest.mark.parametrize("side", ["inputs", "loss"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float64])
def test_reject_nonbinary_mask_before_any_narrowing(module, side, dtype):
    cap = module("batch_identity").BatchCapture(**DIMS)
    bad = batch()["loss_mask"].to(dtype)
    bad[0, 0] = 0.5 if dtype == torch.bfloat16 else 1 + 2**-40
    data = batch()
    cap.inputs(1, 0, dict(data, loss_mask=bad) if side == "inputs" else data)
    cap.loss(1, 0, bad if side == "loss" else data["loss_mask"], 3)
    cap.finish(1, updated=True)
    with pytest.raises(RuntimeError, match="non-binary"):
        cap.events()


def test_finish_requires_observed_boolean_and_valid_optional_id(module):
    cap = module("batch_identity").BatchCapture(**DIMS)
    data = batch()
    cap.inputs(1, 0, data)
    cap.loss(1, 0, data["loss_mask"], 3)
    for flag in (
        None,
        1,
        0.0,
        "yes",
        torch.tensor(1),
        torch.tensor([True]),
        torch.tensor([False, True]),
    ):
        with pytest.raises(RuntimeError, match="updated"):
            cap.finish(1, updated=flag)
    for bad in ("", " ", 3):
        with pytest.raises(RuntimeError, match="initial_id"):
            cap.finish(1, updated=True, initial_id=bad)


def test_interrupted_next_forward_keeps_diagnostic_local_finishes_only(module, capsys):
    from flagscale_agent.react.training import diagnostics, measurements, workflow

    cap = module("batch_identity").BatchCapture(**DIMS)
    writer = module("observations")
    for i in (1, 2):
        b = batch()
        cap.inputs(i, 0, b)
        cap.loss(i, 0, b["loss_mask"], torch.tensor(3))
        cap.finish(i, updated=torch.tensor(i == 1))
    cap.inputs(3, 0, batch())  # Next forward fails before its loss.
    with pytest.raises(RuntimeError, match="missing finish"):
        writer.emit_batch(cap)
    raw = capsys.readouterr().out.splitlines()
    assert len(raw) == 2 and not any(map(measurements._is_marker, raw))
    progress = {}
    list(diagnostics.with_progress([s.encode() for s in raw], progress))
    assert progress["diagnostic_local_finishes"] == [
        dict(rank=9, iteration=1, updated=True, line=1),
        dict(rank=9, iteration=2, updated=False, line=2),
    ]
    evidence = {
        "verified": ["receipt_sha256", "argv_sha256", "output_sha256"],
        "reported_progress": {"local": progress},
    }
    assert workflow.signals(evidence, False) == []
    [(kind, data)] = workflow.signals(evidence, True)
    assert kind == "update" and data["observed"][0]["scope"] == "local_finish_only"
    assert data["observed"][0]["iteration"] == 1
    with pytest.raises(RuntimeError, match="missing finish"):
        cap.events()


def test_emit_batch_preserves_normal_markers(module, capsys):
    cap = module("batch_identity").BatchCapture(**DIMS)
    b = batch()
    cap.inputs(1, 0, b)
    cap.loss(1, 0, b["loss_mask"], torch.tensor(3))
    cap.finish(1, updated=True)
    module("observations").emit_batch(cap)
    raw = capsys.readouterr().out.strip()
    assert raw.startswith("TRAINING_RSI ")
    assert json.loads(raw.split(" ", 1)[1]) == cap.events()[0]
