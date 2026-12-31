"""Profile-driven subjects are scoped and reproducible, not optimization decisions."""

import base64
import gzip
import hashlib
import json

import pytest

from .test_native import call as call, rt as rt
from flagscale_agent.react.training.survey import targets

GLOBAL = {"axis": "distributed", "target": "global"}


def test_raw_rank_no_layer_labels_no_fabricated_model_or_shape():
    trace = [
        dict(cat="kernel", ph="X", dur=6, name="SendRecv", args={"Collective name": "SendRecv"}),
        dict(cat="cpu_op", ph="X", dur=100, name="aten::op"),
        dict(cat="kernel", ph="X", dur=4, name="gemm", args={"grid": [64, 1, 1]}),
        dict(cat="kernel", ph="X", dur=3, name="gemm"),
        dict(cat="kernel", ph="X", dur=6, name="transpose"),
        dict(cat="kernel", ph="E", dur=100, name="ignore"),
        *[dict(cat="kernel", ph="X", dur=1, name=f"other{i}") for i in range(100)],
    ]
    expected = [
        GLOBAL,
        {"axis": "kernel", "target": "SendRecv"},
        {"axis": "kernel", "target": "gemm"},
    ]
    assert targets({"traceEvents": trace}) == expected
    assert targets({"traceEvents": trace[::-1]}) == expected


def test_query_modules_and_explicit_shape_distinctions():
    page = {
        "rows": [
            dict(layer="decoder.layers.2.mlp", category="kernel", name="A", sum_ns=7),
            dict(layer="decoder.layers[3].mlp", category="kernel", name="B", sum_ns=10),
            dict(layer="decoder.layers.7.mlp", category="kernel", name="A", sum_ns=7),
            dict(layer="decoder.layers.9.norm1", category="Kernel", name="C", sum_ns=7),
        ],
    }
    assert targets(page) == [
        GLOBAL,
        {"axis": "model", "target": "decoder.layers.*.mlp"},
        {"axis": "model", "target": "decoder.layers.*.norm1"},
        {"axis": "kernel", "target": "A"},
        {"axis": "kernel", "target": "C"},
    ]
    assert targets(
        page,
        modules=["Attention", "MoE", "Attention"],
        kernels=[
            {"name": "A", "shape": [32, 64]},
            {"name": "A", "shape": [64, 64]},
            {"name": "A", "shape": [32, 64]},
        ],
    ) == [
        GLOBAL,
        {"axis": "model", "target": "Attention"},
        {"axis": "model", "target": "MoE"},
        {"axis": "kernel", "target": "A shape=[32,64]"},
        {"axis": "kernel", "target": "A shape=[64,64]"},
    ]
    with pytest.raises(ValueError):
        targets(page, modules="Attention")
    with pytest.raises(ValueError):
        targets(page, kernels=[{"shape": [3]}])


def test_replay_sample_unknown_labels_and_counterfactual():
    event = dict(layer="block.4", kernel="gelu", replay_cost_ns=22)
    profile = dict(action="summary", path_sample=dict(events={"r0:7": event}))
    assert targets(profile) == [
        GLOBAL,
        {"axis": "model", "target": "block.*"},
        {"axis": "kernel", "target": "gelu"},
    ]
    assert targets(dict(profile, counterfactual=True)) == []
    assert targets(dict(profile, action="collective")) == []
    assert targets(dict(path_sample={"work_idx": [3]})) == [GLOBAL]
    assert targets(dict(profile, replay=dict(cost_ns={"r0:7": 1}))) == []
    assert targets(dict(rows=[dict(kernel="truncated…", duration_ns=1)])) == [GLOBAL]


def test_graph_native_receipt_and_mismatched_or_untrusted_paths(call, rt, tmp_path):
    shards = []
    for rank in (1, 2):
        path = tmp_path / f"rank{rank}.json"
        path.write_text(
            json.dumps(
                [
                    dict(
                        id=f"r{rank}:0",
                        rank=rank,
                        run="pilot",
                        step="4",
                        scope=f"r{rank}",
                        layer=f"block.{rank}.mlp",
                        category="kernel",
                        name="gemm",
                        shape=[32, 64],
                        start_ns=0,
                        duration_ns=8,
                    )
                ]
            )
        )
        shards.append([path.name])
    result = call("profile", "build", shards=shards, ranks=[1, 2], output="graph", sources=[])
    data = rt.store.lookup(result["ref"])["data"]
    expected = [
        GLOBAL,
        {"axis": "model", "target": "block.*.mlp"},
        {"axis": "kernel", "target": "gemm shape=[32,64]"},
    ]
    assert targets(data, root=tmp_path) == expected
    assert targets(dict(data, action="step", output="summary.json"), root=tmp_path) == expected
    replay = dict(data, action="replay", graph="graph")
    assert targets(replay, root=tmp_path) == expected
    assert targets(dict(replay, graph_id="another"), root=tmp_path) == [GLOBAL]
    assert targets(dict(replay, action="summary"), root=tmp_path) == [GLOBAL]
    assert targets(dict(replay, graph_verified=False), root=tmp_path) == [GLOBAL]
    (tmp_path / "other").mkdir()
    assert targets(dict(replay, graph=str(tmp_path / "graph")), root=tmp_path / "other") == [GLOBAL]
    db = tmp_path / "graph/1.sqlite"
    db.rename(tmp_path / "backup")
    db.symlink_to(tmp_path / "backup")
    assert targets(replay, root=tmp_path) == [GLOBAL]


@pytest.mark.parametrize("compressed", [False, True])
def test_trace_receipt_hash_streamed_rows_and_exact_sources(compressed, call, rt, tmp_path):
    origin = rt.store.record("main", "question", "trace", {"question": "What is exposed?"})
    sample = dict(
        name="GEMM",
        cat="kernel",
        ts=12.5,
        dur=2,
        ph="X",
        args={"layer": "layers.4.mlp", "shape": [64, 32]},
    )
    doc = dict(
        intro="fake traceEvents " + "x" * 70_000,
        traceEvents=[sample] * 4100
        + [
            dict(name="metadata", ph="M"),
            dict(sample, name="transpose", dur=80, sum_ns=1e12),
        ],
        graph_verified=True,
        subjects=[dict(axis="model", target="invented")],
        role="other",
    )
    path = tmp_path / ("trace.json.gz" if compressed else "trace.json")
    raw = json.dumps(doc).encode()
    raw = gzip.compress(raw) if compressed else raw
    path.write_bytes(raw)
    result = call("profile", "trace", input=str(path), sources=[origin])
    row = rt.store.lookup(result["ref"])
    assert row["links"]["input"] == [origin]
    assert row["data"]["role"] == "main"
    assert result["input_sha256"] == hashlib.sha256(raw).hexdigest()
    assert result["output"] == path.name and result["graph_verified"] is False
    assert (result["events"], result["complete_events"], result["kernel_events"]) == (
        4102,
        4101,
        4101,
    )
    assert result["hotspots"] == [
        dict(target="GEMM shape=[64,32]", calls=4100, inclusive_sum_us=8200)
    ]
    assert (
        targets(row["data"])
        == result["subjects"]
        == [
            GLOBAL,
            dict(axis="model", target="layers.*.mlp"),
            dict(axis="kernel", target="GEMM shape=[64,32]"),
        ]
    )
    assert call("profile", "trace", input=str(path), sources=[origin])["ref"] == result["ref"]
    assert call("profile", "trace", input=path.name)["ref"].startswith("profile/")


def test_native_raw_marker_array_separates_modules_from_device_labels(call, tmp_path):
    path = tmp_path / "events.json"
    encoded = base64.urlsafe_b64encode(b'{"on":"module","layer":"block.7.attn"}').decode()
    path.write_text(
        json.dumps(
            [
                dict(ph="X", cat="user_annotation", name=f"training-rsi:v1:{encoded}", ts=1, dur=9),
                dict(ph="X", cat="kernel", name="copy", ts=2, dur=3),
                dict(ph="X", cat="kernel", name="gemm", ts=4, dur=7),
            ]
        )
    )
    result = call("profile", "trace", input=path.name)
    assert result["subjects"] == [
        GLOBAL,
        dict(axis="model", target="block.*.attn"),
        dict(axis="kernel", target="gemm"),
    ]
    alias = tmp_path / "symlink.json"
    alias.symlink_to(path)
    call("profile", "trace", input=alias.name, error="workspace")
    call("profile", "trace", input=path.name, ranks=[0], error="accepts only")
    call("profile", "trace", input=path.name, sources=["settled/unknown@1"], error="out-of-scope")


@pytest.mark.parametrize(
    "raw",
    [
        b"{}",
        b'{"traceEvents":[]}',
        b'{"traceEvents":[{}]}',
        b'{"traceEvents":[{"ph":"X","ts":3,"name":"bad","dur":-1}]}',
        b'{"traceEvents":[{"ph":"X","ts":1,"dur":2,"name":"x"}]',
        b'{"traceEvents":[{"ph":"X","ts":1,"dur":2,"name":"x"}]} trailing',
        b'{"traceEvents":[{"ph":"X","ts":1,"dur":2,"name":"x"}],"traceEvents":[]}',
        gzip.compress(b'{"traceEvents":[]}')[:-4],
    ],
)
def test_trace_rejects_missing_invalid_or_partial_evidence(call, tmp_path, raw):
    (tmp_path / "in.json").write_bytes(raw)
    call("profile", "trace", input="in.json", error="profile.trace")
    assert not call("research", "board")["profile"]
