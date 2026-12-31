"""Only the matching endpoint and print stream can attest an iteration's span."""

import hashlib
import json

import pytest

from flagscale_agent.react.training import measurements

OPTIONS = dict(adapter="megatron", endpoint="train", total=1, window=[1, 1])
PREFIX = "[default7]:"
HEADER = (
    "[2026-12-25 02:24:01] iteration 1/1 | consumed samples: 1 | "
    "elapsed time per iteration (ms): 14 | global batch size: 1 | lm loss: 2 | "
    "number of skipped iterations: 0 | number of nan iterations: 0 |"
)
SPAN = dict(kind="log_span", iteration=1, time_steps=1, loss_steps=1)
UPDATE = dict(
    kind="update",
    iteration=1,
    updated=True,
    positions=4,
    tokens=4,
    reported_tokens=4,
    sample_id="s",
    mask_id="m",
    loss_mask_id="k",
    initial_id="init",
)


def event(data, prefix=PREFIX):
    return prefix + "TRAINING_RSI " + json.dumps(data)


def logs(tmp_path, **streams):
    result = {}
    for node, lines in streams.items():
        path = tmp_path / node
        path.write_bytes(("\r\n".join(lines) + "\r\n").encode())
        result[node] = path
    return result


def test_prefixed_observations_keep_the_original_bytes_and_lines(tmp_path):
    paths = logs(
        tmp_path,
        train=[
            event(dict(kind="peak", device="gpu", bytes=23, source="allocator")),
            event(dict(kind="implementation", digest="artifact")),
            event(SPAN, PREFIX + " "),
            PREFIX + HEADER,
            event(UPDATE),
        ],
    )
    result, rows = measurements.analyze(paths, OPTIONS, ["gpu"])
    assert rows[0]["line"] == 4 and rows[0]["updated"] is True
    assert result["logs"]["train"] == hashlib.sha256(paths["train"].read_bytes()).hexdigest()
    info = result["evidence"]
    assert result["workload_complete"] and info["log_span"] == "single_step"
    assert info["peak_bytes"] == {"allocator": {"gpu": 23}}
    assert info["implementations"] == {"train": "artifact"}
    assert info["log_span_sources"] == [
        dict(endpoint="train", stream="default7", iteration=1, line=3, header_line=4)
    ]
    assert info["update_sources"] == [
        dict(endpoint="train", stream="default7", iteration=1, line=5)
    ]


@pytest.mark.parametrize(
    "header, marker",
    [(PREFIX, "[default0]:"), (PREFIX, ""), ("", PREFIX)],
)
def test_span_from_another_print_stream_cannot_certify_loss(tmp_path, header, marker):
    paths = logs(tmp_path, train=[header + HEADER, event(SPAN, marker)])
    with pytest.raises(ValueError, match="log_span.*stream"):
        measurements.extract(paths, OPTIONS, [])


def test_span_from_another_endpoint_stays_invalid_even_with_the_same_label(tmp_path):
    paths = logs(tmp_path, train=[PREFIX + HEADER], peer=[event(SPAN)])
    with pytest.raises(ValueError, match="logging endpoint"):
        measurements.extract(paths, OPTIONS, [])


def test_global_update_can_be_emitted_elsewhere_but_must_be_unique(tmp_path):
    paths = logs(
        tmp_path, train=[PREFIX + HEADER, event(SPAN)], peer=[event(UPDATE, "[default1]:")]
    )
    result, _ = measurements.analyze(paths, OPTIONS, [])
    assert result["workload_complete"]
    assert result["evidence"]["update_sources"] == [
        dict(endpoint="peer", stream="default1", iteration=1, line=1)
    ]
    with paths["train"].open("a") as f:
        f.write(event(dict(UPDATE, updated=False), "") + "\n")
    with pytest.raises(ValueError, match="duplicate global update"):
        measurements.extract(paths, OPTIONS, [])


@pytest.mark.parametrize(
    "marker, error",
    [
        (event(dict(UPDATE, updated=False)), "optimizer update"),
        (event(dict(SPAN, time_steps=2)), "time_steps"),
        (event(dict(SPAN, loss_steps=2)), "loss_steps"),
        (PREFIX + "TRAINING_RSI {", "invalid observation"),
        (PREFIX + "TRAINING_RSI", "invalid observation"),
        (event(UPDATE) + event(SPAN, ""), "ambiguous log_span"),
    ],
)
def test_bad_prefixed_marker_never_disappears(tmp_path, marker, error):
    paths = logs(tmp_path, train=[PREFIX + HEADER, marker])
    with pytest.raises(ValueError, match=error):
        measurements.extract(paths, OPTIONS, [])


def test_unprefixed_legacy_and_glued_markers_keep_physical_line_numbers(tmp_path):
    paths = logs(tmp_path, train=[event(UPDATE, "") + event(SPAN, ""), HEADER])
    rows, info, _ = measurements.extract(paths, OPTIONS, [])
    assert rows[0]["line"] == 2 and rows[0]["updated"] is True
    assert info["log_span"] == "single_step"
    assert info["log_span_sources"][0]["ordinal"] == 2
    assert info["log_span_sources"][0]["stream"] is None
    assert measurements.markers.split_stream(b"[node7] text") == (None, b"[node7] text")
    assert measurements.markers.split_stream(b"[default7]:  x\n") == ("default7", b"  x\n")


def test_binding_is_per_iteration_and_does_not_infer_intervals_across_streams(tmp_path):
    first = PREFIX + HEADER.replace("1/1", "1/2")
    second = "[default3]:" + HEADER.replace("1/1", "2/2").replace(
        "samples: 1", "samples: 2"
    ).replace("01]", "02]")
    opts = dict(OPTIONS, total=2)
    paths = logs(tmp_path, train=[first, second])
    _, info, _ = measurements.extract(paths, opts, [])
    assert info["log_span"] == "unobserved" and not info["adjacent_headers"]
    with paths["train"].open("a") as stream:
        stream.write(event(SPAN) + "\n" + event(dict(SPAN, iteration=2)) + "\n")
    with pytest.raises(ValueError, match="log_span.*stream"):
        measurements.extract(paths, opts, [])


def test_update_loss_requires_its_own_stream_when_prefixed(tmp_path):
    loss = dict(
        kind="update_loss",
        iteration=1,
        value=2,
        reduction="global",
        reported_tokens=4,
        loss_steps=1,
    )
    train = [PREFIX + HEADER, event(SPAN)]
    paths = logs(tmp_path, train=train, peer=[event(UPDATE), event(loss, "[default1]:")])
    result, _ = measurements.analyze(paths, OPTIONS, [])
    assert result["evidence"]["update_loss_sources"] == [
        dict(endpoint="peer", stream="default1", line=2, iteration=1)
    ]
    # The torchrun prefix belongs only to the first marker. The second has no label.
    paths = logs(tmp_path, train=train, peer=[event(UPDATE) + event(loss, "")])
    with pytest.raises(ValueError, match="ambiguous update_loss stream"):
        measurements.analyze(paths, OPTIONS, [])


def test_mixed_manifest_line_replays_exact_old_receipts_without_upgrading_them(tmp_path):
    from flagscale_agent.react.training import diagnostics, measurement_compat as compat

    script = tmp_path / "main.py"
    script.write_text("pass")
    manifest = diagnostics.identity.manifest({"main": script}, {"mbs": 2})
    marker = event(dict(kind="implementation", digest=manifest["digest"]), "")
    prefix = "RSI_IMPLEMENTATION " + json.dumps(manifest)
    line = prefix + marker
    paths = logs(tmp_path, train=[PREFIX + HEADER, event(UPDATE)], peer=[line])
    result, _ = measurements.analyze(paths, OPTIONS, [])
    info = result["evidence"]
    assert info["implementations"] == {"peer": manifest["digest"]}
    assert info["joined_implementation_lines"] == {"peer": 1}
    assert diagnostics.interval_scan(paths["peer"])["marker_counts"]["implementation"] == {
        "first_line": 1,
        "count": 1,
    }
    assert result["logs"]["peer"] == hashlib.sha256(paths["peer"].read_bytes()).hexdigest()
    index = diagnostics.identity.ManifestIndex()
    facts = {}
    raw = paths["peer"].read_bytes()
    assert list(diagnostics.with_progress([raw], facts, manifest=index)) == [raw]
    assert index.digest == manifest["digest"] and not index.invalid
    assert facts["implementations"] == [dict(line=1, digest=index.digest)]
    for version in (compat._ORIGINAL, compat._HINT_REPLAY, compat._BEFORE_JOIN):
        previous = dict(result, parser=dict(result["parser"], measurements=version))
        old = compat.replay_format(result, previous)
        assert old["evidence"]["implementations"] == {}
        assert "joined_implementation_lines" not in old["evidence"]
        assert old["logs"] == result["logs"]
    assert info["implementations"] == {"peer": manifest["digest"]}
    for bad in (
        line + marker,
        line + " extra",
        "echo " + line,
        line.replace('"mbs": 2', '"mbs": 3'),
        line.replace('"mbs": 2', '"mbs": 2, "mbs": 2'),
        prefix + marker.replace(manifest["digest"], "f" * 64),
        prefix + event(UPDATE, ""),
        prefix + "noise " + marker,
    ):
        assert measurements.joined_implementation(bad) is None
    paths = logs(tmp_path, train=[PREFIX + HEADER, event(UPDATE)], peer=[line, marker])
    with pytest.raises(ValueError, match="duplicate implementation"):
        measurements.analyze(paths, OPTIONS, [])
