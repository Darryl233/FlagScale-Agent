"""Device-free fixtures for dependency, allocation, CUDA and microbenchmark helpers."""

import json
from types import SimpleNamespace

import pytest


def test_dependency_edges_parallelism_and_queue_order(tool):
    events = [
        dict(id="input", ms=2),
        dict(id="a", ms=8, after=["input"], resources=["q"]),
        dict(id="b", ms=9),
        dict(id="c", ms=1, resources=["q"]),
        dict(id="end", ms=2, after=["c", "b"]),
    ]
    data = json.dumps(events)
    base = json.loads(tool("critical_path", stdin=data))
    assert base["duration_ms"] == 13
    assert base["path"] == ["input", "a", "c", "end"]
    assert json.loads(tool("critical_path", "--zero", "a", stdin=data))["duration_ms"] == 11
    assert json.loads(tool("critical_path", "--zero", "b", stdin=data))["duration_ms"] == 13


@pytest.mark.parametrize(
    "events",
    [
        [],
        [dict(id="a", ms=0, after=["a"])],
        [dict(id="a", ms=3, after=["x"])],
        [dict(id="a", ms=3)] * 2,
        [dict(id="a", ms=-1)],
    ],
)
def test_incomplete_graph(module, events):
    with pytest.raises(ValueError):
        module("critical_path").replay(events)


def test_storage_alias_and_half_open_edges(tool):
    def row(key, start, end, n, rank=3):
        return dict(rank=rank, start=start, end=end, storage_id=key, bytes=n)

    trace = [
        row("a", 0, 5, 100),
        row("a", 1, 6, 100),
        row("b", 5, 7, 20),
        row("c", 6, 8, 60),
        row("a", 0, 1, 4, 7),
    ]
    assert json.loads(tool("live_memory", stdin=json.dumps(trace))) == {
        "peak_bytes": {"3": 120, "7": 4}
    }
    trace[1]["bytes"] = 10
    tool("live_memory", stdin=json.dumps(trace), code=2)


def test_local_shapes_and_peak_composition(module):
    live = module("live_memory")
    weights = dict(rank=0, start=0, end=5, storage_id="weights", shape=[4, 8, 16], itemsize=2)
    parent = [
        weights, dict(weights, start=1), dict(rank=0, start=2, end=3, storage_id="x", bytes=256),
        dict(rank=0, start=3, end=4, storage_id="y", bytes=256),
    ]
    result = live.compare(parent, [dict(weights, shape=[8, 8, 16])], breakdown=True)
    assert result["parent_breakdown"][0] == {"at": 2, "bytes_by_storage": {"weights": 1024, "x": 256}}
    assert result["breakdown"][0] == {"at": 0, "bytes_by_storage": {"weights": 2048}}
    assert result["delta_bytes"][0] == 768
    assert live.storage_bytes(dict(weights, bytes=1234)) == 1234
    for changes in ({"shape": [-1]}, {"shape": [True]}, {"shape": 4}, {"itemsize": 0}):
        with pytest.raises(ValueError):
            live.peaks([dict(weights, **changes)])


def test_cuda_ids_and_all_event_names_returned(module):
    device = module("cuda_observe")
    assert (
        device.gpu_uuid(SimpleNamespace(uuid=bytes(16)))
        == "GPU-00000000-0000-0000-0000-000000000000"
    )
    with pytest.raises(RuntimeError, match="UUID"):
        device.gpu_uuid(SimpleNamespace())
    events = [
        SimpleNamespace(device_type="DeviceType.CUDA", device_time_total=50, name=str(i))
        for i in range(100)
    ]
    result = device.hotspots(events + [events[1], SimpleNamespace(device_type="CPU")])
    assert len(result) == 100
    assert result[0] == dict(name="1", sum_ms=0.1, calls=2)
    with pytest.raises(RuntimeError, match="no CUDA"):
        device.hotspots([])


def test_paired_callables_clone_and_sync(module):
    bench = module("microbench")
    order = []

    def fn(name):
        def apply(values):
            order.append(name)
            values.append(2)
            return values

        return apply

    sample = [1]
    options = dict(
        original=fn("a"),
        candidate=fn("b"),
        inputs=lambda: ((sample,), {}),
        compare=lambda x, y: x == y,
        synchronize=lambda: order.append("sync"),
        signature="local",
        warmup=1,
        repeats=2,
    )
    result = bench.probe(**options)
    assert sample == [1] and [v for v in order if v != "sync"] == list("abbaab")
    assert order.count("sync") == 12 and [len(t) for t in result["samples_ms"]] == [2, 2]
    options["candidate"] = lambda values: values
    with pytest.raises(ValueError, match="numerics"):
        bench.probe(**options)
