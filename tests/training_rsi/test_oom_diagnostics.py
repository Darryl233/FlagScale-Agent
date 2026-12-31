"""Keep CUDA log text, output streams and physical failure counts distinct."""

import hashlib
import json
from io import BytesIO
from types import SimpleNamespace

import pytest

from flagscale_agent.react.training import diagnostics as diag

MESSAGE = "CUDA out of memory. Tried to allocate 15.16 GiB. GPU 3 has a total capacity of 79 GiB."
HEADER = (
    "iteration 1/6 | elapsed time per iteration (ms): 500 | "
    "number of skipped iterations: 0 | number of nan iterations: 0"
)


def warning(message=MESSAGE):
    return "WARNING:megatron.core.utils:" + message


def trace(message=MESSAGE):
    return repr(
        [
            "Traceback (most recent call last):\n",
            '  File "/sensitive/path/example.py", line 44, in forward_step\n    opaque()\n',
            '  File "/sensitive/path/loss.py", line 28, in calculate_logits_max\n    allocate()\n',
            "torch.OutOfMemoryError: " + message + "\n",
        ]
    )


def line(stream, text):
    prefix = f"[{stream}]:" if stream else ""
    return (prefix + text + "\n").encode()


def inspect(tmp_path, raw, *, details=False):
    target = tmp_path / "output.log"
    target.write_bytes(raw)
    receipt = dict(
        path="exit.json",
        exit_code=1,
        argv_sha256=hashlib.sha256(b"train").hexdigest(),
        output_sha256=hashlib.sha256(raw).hexdigest(),
        sha256="receipt",
    )
    return diag._inspect_endpoint(
        SimpleNamespace(root=tmp_path),
        {"jobs": {"node": {"argv": ["train"]}}},
        "node",
        receipt,
        details=details,
    )


def test_interleaved_warning_and_trace_pairs_preserve_header_scope(tmp_path, monkeypatch):
    raw = b"".join(
        [
            line("default7", HEADER),
            line("default3", warning()),
            line("default7", warning()),
            line("default3", trace()),
            line("default7", trace()),
        ]
    )
    endpoint = inspect(tmp_path, raw, details=True)
    assert endpoint["output_sha256"] == hashlib.sha256(raw).hexdigest()
    assert endpoint["signal_lines"] == {"out of memory": 4}
    assert endpoint["allocator_oom"] == [] and endpoint["exception_ranks"] == {}
    assert all(e["rank"] is None for e in endpoint["events"])
    assert [e.get("matching_warning_line") for e in endpoint["events"]] == [None, None, 2, 3]
    assert endpoint["cuda_call_paths"] == [["forward_step", "calculate_logits_max"]]
    assert endpoint["events"][2]["call_path"] == endpoint["events"][3]["call_path"] == 0
    assert "sensitive" not in json.dumps(endpoint)
    brief = inspect(tmp_path, raw)
    assert "events" not in brief and brief["cuda_oom"] == endpoint["cuda_oom"]
    evidence = dict(
        endpoints={"node": brief},
        verified=[],
        watchdog_coverage={},
        investigation=None,
        bound_predictions=[],
        handoff_sources=[],
        device_observations={},
    )
    monkeypatch.setattr(diag, "inspect_run", lambda *a, **kw: evidence)
    view = diag.signal_summary(None, "example")
    info = view["cuda_oom"]["node"]
    assert info["first_line"] == 2 and info["streams"] == 2
    assert info["warning_lines"] == info["traceback_lines"] == info["same_message_pairs"] == 2
    assert info["requests"] == ["15.16 GiB"]
    assert info["sites"] == [{"function": "calculate_logits_max", "line": 28}]
    assert info["same_stream_as_last_header"] == {
        "stream": "default7",
        "header_line": 1,
        "iteration": 1,
        "first_oom_line": 3,
    }
    assert "cuda_call_paths" not in brief and "failed_iteration" not in info
    assert "calculate_logits_max" in json.dumps(view) and "forward_step" not in json.dumps(view)


@pytest.mark.parametrize(
    "sequence",
    [
        [(None, warning()), (None, trace())],
        [("default3", warning()), ("default5", trace())],
        [("default3", trace()), ("default3", warning())],
        [("default3", warning()), ("default3", trace(MESSAGE.replace("15.16", "15.15")))],
        [("default3", warning()), ("default3", warning()), ("default3", trace())],
    ],
)
def test_no_matching_by_adjacency_or_unlabelled_or_ambiguous_messages(tmp_path, sequence):
    raw = line("default7", HEADER) + b"".join(line(*pair) for pair in sequence)
    result = inspect(tmp_path, raw)
    assert result["cuda_oom"]["same_message_pairs"] == 0
    assert "same_stream_as_last_header" not in result["cuda_oom"]
    assert result["signal_lines"]["out of memory"] == len(sequence)


def test_list_lookalikes_are_not_executed_or_recovered_as_stacks(tmp_path):
    bogus = trace().replace("'  File", "unknown_call(), '  File", 1)
    raw = line("default3", bogus) + line("default3", trace()[:-1])
    result = inspect(tmp_path, raw)
    assert result["signal_lines"]["out of memory"] == 2
    assert "cuda_oom" not in result


def test_standalone_parser_handles_bare_warnings_without_a_stream_decoder():
    raw = line(None, warning()) + line(None, trace())
    result = diag.failure.scan(BytesIO(raw))
    assert result["cuda_oom"]["streams"] == result["cuda_oom"]["same_message_pairs"] == 0
    assert result["cuda_oom"]["traceback_lines"] == 1


def test_duplicate_allocator_warnings_are_not_rank_failures():
    from flagscale_agent.react.training.diagnostics import allocation_scope, failure

    line = b"memory allocation failed with OOM on device 1 while trying to allocate 2048 bytes (free: 128, total: 4096)\n"
    data = failure.scan(
        [
            b"[rank8]: " + line,
            b"[rank8]: " + line,
            b"[rank15]: " + line,
            line,
            b"[rank8]: torch.OutOfMemoryError: CUDA out of memory\n",
        ],
        details=False,
    )
    info = allocation_scope({"remote": data})
    assert info["distinct_exception_rank_labels"] == 1
    assert info["distinct_warning_rank_labels_by_request_bytes"] == {"2048": 2}
    endpoint = info["by_endpoint"]["remote"]
    assert endpoint["exception_rank_labels"] == [8]
    assert endpoint["allocator_warnings"] == [
        dict(request_bytes="2048", warning_lines=4, rank_labels=[8, 15], unlabelled_lines=1)
    ]


def test_cuda_call_error_kept_separate_from_oom():
    from flagscale_agent.react.training.diagnostics import allocation_scope, failure
    from flagscale_agent.react.training.workflow import signals

    sample = failure.scan(
        [
            b"[rank7]: ncclUnhandledCudaError: Call to CUDA function failed.\n",
            b"[rank7]: Failed to CUDA calloc async 104 bytes\n",
            b"example Failed to CUDA calloc async 104 bytes\n",
            b"Failed to CUDA calloc 2048 bytes\n",
        ],
        details=False,
    )
    scope = allocation_scope({"worker": sample})
    assert not scope["distinct_exception_rank_labels"]
    assert scope["by_endpoint"]["worker"]["cuda_allocation_call_errors"] == [
        dict(line=2, rank=7, operation="calloc", asynchronous=True, request_bytes="104"),
        dict(line=4, rank=None, operation="calloc", asynchronous=False, request_bytes="2048"),
    ]
    assert not signals(
        {"verified": ["receipt_sha256", "argv_sha256", "output_sha256"], "allocation_scope": scope},
        True,
    )


def test_parse_explicit_ibv_error_only_no_network_addresses():
    from flagscale_agent.react.training.diagnostics import failure

    call = b"Call to ibv_modify_qp failed with 110 Connection timed out, on dev net_0:1, curr state INIT, next state RTR, local GID index 0, local GID private\n"
    result = failure.scan(
        [
            b"ncclRemoteError: " + call,
            b"[rank3]: " + call,
            b"remote process exited or network error\n",
        ],
        details=False,
    )
    assert result["rdma_call_errors"] == [
        dict(
            line=2,
            rank=3,
            operation="ibv_modify_qp",
            error_code=110,
            interface="net_0",
            port=1,
            before="INIT",
            after="RTR",
        )
    ]
    assert "private" not in str(result)


def test_recurring_call_requires_same_devices_endpoint_and_current_versions():
    from flagscale_agent.react.training.diagnostics import recurring_calls

    rows, seen = [], {}
    for job, devices, endpoint in [
        ("first", ["a", "b"], "n1"),
        ("other", ["c", "d"], "n1"),
        ("moved", ["a", "b"], "n2"),
        ("missing", [], "n1"),
        ("again", ["b", "a"], "n1"),
    ]:
        receipt = "settled/" + job + "@1"
        rows.extend(
            [
                dict(ref="attempt/" + job + "@1", data=dict(devices=devices)),
                dict(ref=receipt, author="observer"),
            ]
        )
        seen[receipt] = {
            endpoint: [
                dict(line=idx, operation="ibv_modify_qp", error_code=110, interface="dev", port=1)
                for idx in (9, 12)
            ]
        }
    [repeat] = recurring_calls(rows, seen)
    assert repeat["first_lines"] == {"settled/first@1": 9, "settled/again@1": 9}
    assert not recurring_calls(rows[:-1], seen)
