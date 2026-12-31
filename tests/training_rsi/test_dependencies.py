"""Exercise independent evidence tools, including a real local CPU execution trace."""

import json

import pytest


def write(path, value):
    path.write_text(json.dumps(value))
    return path


def event(name, ts, dur, stream=None, cat="kernel", **args):
    if stream is not None:
        args.update(device=0, stream=stream, context=4)
    return dict(ph="X", cat=cat, name=name, pid=10, tid=20, ts=ts * 1000, dur=dur * 1000, args=args)


def normalize(tool, tmp_path, rank, events, extra=None):
    key = f"r{rank}"
    source = write(tmp_path / f"{key}.json", dict(traceEvents=events))
    args = [
        "--scope",
        key,
        "--run",
        "one",
        "--rank",
        rank,
        "--step",
        7,
        "--serial-streams",
        "--format",
        "chrome",
    ]
    if extra:
        args.extend(
            [
                "--annotations",
                write(tmp_path / f"meta{rank}", {f"{key}:{i}": m for i, m in extra.items()}),
            ]
        )
    path = tmp_path / f"{key}.normalized"
    path.write_text(tool("trace_events", source, *args))
    return path


def test_two_rank_graph_run_to_sink(tool, tmp_path):
    def transfer(side):
        return dict(
            pipeline=dict(
                side=side,
                microbatch=0,
                direction="fwd",
                message="activation",
                src=0,
                dst=1,
                group="pipe",
            )
        )

    def reduce():
        return {
            "Collective name": "all_reduce",
            "Process Group Ranks": "[0,1]",
            "Seq": 12,
            "Process Group Name": "world",
        }

    first = normalize(
        tool,
        tmp_path,
        0,
        [
            event("cudaLaunchKernel", 0, 2, cat="cuda_runtime", correlation=1),
            event("compute", 1, 8, 3, correlation=1),
            event("pack", 9, 1, 4),
            event("send", 10, 3, 4),
            event("allreduce", 13, 4, 4, **reduce()),
        ],
        {
            1: {"record": "flag@1", "writes": ["x@1"]},
            2: {"wait": "flag@1", "reads": ["x@1"]},
            3: transfer("send"),
        },
    )
    second = normalize(
        tool,
        tmp_path,
        1,
        [
            event("recv", 1, 2, 6),
            event("allreduce", 3, 4, 6, **reduce()),
            event("update", 7, 2, 6),
            event("unrelated", 8, 99, 19),
        ],
        {0: transfer("recv")},
    )
    reports = []
    for name in ("launch", "stream", "collective", "pipeline", "tensor"):
        report = tmp_path / name
        report.write_text(tool(name + "_dependencies", first, second))
        reports.extend(["--report", report])
    graph = tool("dependency_graph", first, second, *reports, "--sink", "r1:2", "--ranks", 0, 1)
    merged = json.loads(graph)
    counts = merged["analysis"]["link_types"]
    assert counts["collective"] == 2 and counts["pipeline"] == 1
    assert counts["tensor_RAW"] == counts["stream_wait"] == counts["launch"] == 1
    result = json.loads(tool("critical_path", stdin=graph))
    assert "r1:3" not in result["finish_ms"]
    # send starts at 9. recv.finish >= 9, rank 1 reduction can overlap rank 0.
    assert result["duration_ms"] == 15
    assert result["path_events"][-1]["name"] == "update"
    assert result["path_events"][-1]["rank"] == 1
    assert any(g["reason"] == "missing_dispatch" for g in result["evidence"]["gaps"])
    assert json.loads(tool("critical_path", "--zero", "r0:1", stdin=graph))["savings_ms"] == 7
    tool("dependency_graph", first, *reports, code=2)


def test_cross_stream_native_record_before_gpu_completion(tool, tmp_path):
    path = normalize(
        tool,
        tmp_path,
        0,
        [
            event("cudaLaunchKernel", 0, 0.1, cat="cuda_runtime", correlation=11),
            event("cudaEventRecord", 1, 0.1, cat="cuda_runtime", correlation=12),
            event("producer", 0.2, 5, 2, correlation=11),
            event(
                "Stream Wait Event",
                2,
                4,
                3,
                cat="cuda_sync",
                wait_on_stream=2,
                wait_on_cuda_event_record_corr_id=12,
            ),
            event("consumer", 6, 10, 3),
        ],
    )
    report = json.loads(tool("stream_dependencies", path))
    [link] = report["links"]
    assert not report["gaps"] and (link["src"], link["dst"]) == ("r0:2", "r0:4")
    rows = json.loads(path.read_text())
    rows[1]["correlation"] = "unrelated"
    result = json.loads(tool("stream_dependencies", write(path, rows)))
    assert result["gaps"] and not result["links"]


def test_sparse_contributions_and_incomplete_group(tool, tmp_path):
    def op(rank):
        return event(
            "comm",
            1,
            2,
            3,
            **{
                "Collective name": "all_to_all_single",
                "Process Group Ranks": [0, 1],
                "Process Group Name": "ep",
                "Seq": "2",
                "Out split size": [1, 0] if rank == 0 else [3, 4],
            },
        )

    a, b = [normalize(tool, tmp_path, r, [op(r)]) for r in range(2)]
    complete = json.loads(tool("collective_dependencies", a, b))
    assert [(l["src"], l["dst"]) for l in complete["links"]] == [("r0:0", "r1:0")]
    partial = json.loads(tool("collective_dependencies", a))
    assert partial["gaps"][0]["missing"] == [1] and not partial["links"]
    rows = json.loads(a.read_text())
    del rows[0]["evidence"]["collective"]["sources"]
    incomplete = json.loads(tool("collective_dependencies", write(a, rows), b))
    assert (
        not incomplete["links"] and incomplete["gaps"][0]["reason"] == "contribution_ranks_required"
    )


def test_missing_or_ambiguous_evidence_never_guesses(tool, tmp_path):
    path = normalize(
        tool,
        tmp_path,
        0,
        [
            event("cudaLaunchKernel", 0, 1, cat="cuda_runtime", correlation=7),
            event("cudaLaunchKernel", 1, 1, cat="cuda_runtime", correlation=7),
            event("k", 2, 1, 4, correlation=7),
            event("k", 3, 1, 4, **{"External id": 7}),
        ],
        {2: dict(wait="not-seen", reads=["unknown"]), 3: dict(pipeline=dict(side="recv"))},
    )
    for name in ["launch", "stream", "tensor", "pipeline"]:
        report = json.loads(tool(name + "_dependencies", path))
        assert report["gaps"] and not report["links"]


def test_pipeline_separates_microbatches_and_rejects_duplicate_or_wrong_size(module):
    extract = module("pipeline_dependencies").extract

    def endpoint(rank, microbatch, amount=42):
        data = dict(
            side=("send", "recv")[rank],
            group="pp",
            src=0,
            dst=1,
            direction="bwd",
            microbatch=microbatch,
            message="grad",
            bytes=amount,
        )
        return dict(
            run="one", step="7", rank=rank, id=f"{rank}-{microbatch}", evidence={"pipeline": data}
        )

    links, gaps = extract([endpoint(0, 1), endpoint(0, 2), endpoint(1, 2), endpoint(1, 1, 20)])
    assert [(e["src"], e["dst"]) for e in links] == [("0-2", "1-2")]
    assert gaps[0]["reason"] == "payload_mismatch"
    assert not extract([endpoint(0, 1), endpoint(1, 1), endpoint(1, 1)])[0]
    assert not extract([endpoint(0, 1), endpoint(1, 2)])[0]


def test_reuse_and_graph_validation(module, tool, tmp_path):
    path = normalize(
        tool,
        tmp_path,
        0,
        [event("a", 0, 1, 1), event("b", 1, 2, 2), event("c", 3, 1, 3)],
        {0: dict(writes=["v0"]), 1: dict(reads=["v0"]), 2: dict(writes=["v1"], overwrites=["v0"])},
    )
    rows = json.loads(path.read_text())
    links, gaps = module("tensor_dependencies").extract(rows)
    assert not gaps and {l["kind"] for l in links} == {"tensor_RAW", "tensor_WAR", "tensor_WAW"}
    assemble = module("dependency_graph").assemble
    envelope = dict(rows[0], id="capture", category="Trace", ms=999, evidence={})
    assert "capture" not in {r["id"] for r in assemble([*rows, envelope], [])["events"]}
    assert assemble(rows, [], ranks=[0, 1])["analysis"]["gaps"][0]["missing"] == [1]
    for field in ("step", "run"):
        with pytest.raises(ValueError, match="mixed"):
            assemble([rows[0], dict(rows[1], **{field: "other"})], [])
    with pytest.raises(ValueError):
        assemble([dict(rows[0], after=["bad"])], [])
    with pytest.raises(ValueError, match="cycle"):
        assemble([dict(rows[0], after=["r0:1"]), dict(rows[1], after=["r0:0"])], [])


def test_real_cpu_profiler_and_tensor_lineage(module, tmp_path, tool):
    torch = pytest.importorskip("torch")
    if not hasattr(torch.profiler, "ExecutionTraceObserver"):
        pytest.skip("local profiler lacks ExecutionTraceObserver")
    markers = module("trace_markers")
    mark = markers.mark
    directory = tmp_path / "capture"
    execution = directory / "execution.json"
    with markers.capture(directory, activities=[torch.profiler.ProfilerActivity.CPU]):
        with mark(on="host", record="cpu-point"):
            x = torch.ones(4)
        with mark(on="host", wait="cpu-point"):
            y = x + x
            y.mul_(2)
            z = y.relu()
    assert z.tolist() == [4] * 4
    src = directory / "trace.json"
    normalized = tmp_path / "events.json"
    normalized.write_text(
        tool(
            "trace_events",
            src,
            "--rank",
            0,
            "--scope",
            "cpu",
            "--run",
            "local",
            "--step",
            1,
            "--format",
            "chrome",
        )
    )
    names = {e["id"]: e["name"] for e in json.loads(normalized.read_text())}
    assert len(json.loads(tool("stream_dependencies", normalized))["links"]) == 1
    report = json.loads(tool("tensor_dependencies", normalized, "--execution", "cpu", execution))
    deps = {
        (names[r["src"]], names[r["dst"]]) for r in report["links"] if r["kind"] == "tensor_RAW"
    }
    assert {
        ("aten::ones", "aten::add"),
        ("aten::add", "aten::mul_"),
        ("aten::mul_", "aten::relu"),
    } <= deps


def test_four_node_equivalent_32_rank_synthetic_collective(module):
    events = []
    for r in range(32):
        local = dict(scope=f"scope-{r}", rank=r, run="one", step="1")
        events.append(
            dict(local, id=f"prep{r}", start_ns=0, duration_ns=(r + 1) * 1000000, ms=r + 1)
        )
        events.append(
            dict(
                local,
                id=f"comm{r}",
                start_ns=(r + 1) * 1000000,
                duration_ns=3000000,
                after=[f"prep{r}"],
                ms=3,
                evidence={
                    "collective": dict(
                        group="world", op="allgather", seq="s7", members=list(range(32))
                    )
                },
            )
        )
    links, gaps = module("collective_dependencies").extract(events)
    assert len(links) == 32 * 31 and not gaps
    graph = module("dependency_graph").assemble(
        events,
        [dict(links=links, gaps=gaps, source="collective")],
        ranks=range(32),
        sinks=["comm0"],
    )
    result = module("critical_path").estimate(graph)
    assert result["duration_ms"] == 32 and result["path"][0] == "prep31"
    assert result["slack_ms"]["prep0"] == 28


def test_user_marker_device_binding_and_missing_rank_diagnostics(module, tool, tmp_path):
    import base64

    payload = base64.urlsafe_b64encode(b'{"on":"device","writes":["T1"]}').decode()
    wrapper = event("training-rsi:v1:" + payload, 0, 1, cat="user_annotation")
    launch = event("cudaLaunchKernel", 0.3, 0.2, cat="cuda_runtime", correlation=5)
    kernel = event("write", 2, 3, 1, correlation=5)
    path = normalize(tool, tmp_path, 0, [wrapper, launch, kernel])
    rows = json.loads(path.read_text())
    assert rows[2]["evidence"] == {"writes": ["T1"]}
    path = normalize(
        tool, tmp_path, 0, [wrapper, launch, kernel, event("second", 6, 2, 1, correlation=5)]
    )
    assert json.loads(path.read_text())[0]["gap"] == "missing_or_ambiguous_device_binding"
