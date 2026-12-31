"""Order facts depend on exact visible submission links, never arm names or prose."""

import hashlib
from copy import deepcopy

import pytest

from flagscale_agent.react.training.store import device_group, measurement_order


def rows_and_refs():
    rows, refs = [], []
    for i, tag in enumerate(("A1", "B1", "A2", "B2"), 1):
        src = f"attempt/{tag}@1"
        refs.append(f"measurement/{tag}@1")
        rows.extend(
            [
                dict(ref=src, revision=i, data=dict(devices=["d", "e"])),
                dict(
                    ref=refs[-1],
                    revision=10 - i,
                    data=dict(attempt=tag, window=[6, 10]),
                    links=dict(input=[src]),
                ),
            ]
        )
    return rows, refs


def test_order_is_submission_order_and_preserves_original_citations():
    rows, refs = rows_and_refs()
    sources = [refs[0], "comparison/elsewhere@1", refs[1], refs[3], refs[2]]
    before = deepcopy(rows)
    result = measurement_order(reversed(rows), sources)
    assert result == dict(
        source_order=[refs[0], refs[1], refs[3], refs[2]],
        submitted_order=refs,
        same_order=False,
        windows=[[6, 10]] * 4,
        device_groups=[device_group(["d", "e"])] * 4,
    )
    heads = {r["ref"].partition("@")[0]: r for r in rows}
    assert measurement_order(heads, sources) == result
    assert measurement_order(heads, refs)["same_order"] is True
    assert rows == before


def test_heterogeneous_windows_and_devices_stay_in_source_order():
    rows, refs = rows_and_refs()
    rows[0]["data"]["devices"] = []
    rows[1]["data"]["window"] = [True, 6]
    rows[2]["data"]["devices"] = ["f"]
    rows[3]["data"]["window"] = [2, 4]
    result = measurement_order(rows, [refs[1], refs[0]])
    assert result["device_groups"] == [device_group(["f"]), None]
    assert result["windows"] == [[2, 4], None]
    assert result["submitted_order"] == refs[:2] and result["same_order"] is False


@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "unbound",
        "wrong",
        "multiple",
        "repeated_run",
        "tied",
        "stale",
        "control",
        "missing_revision",
    ],
)
def test_unknown_order_never_relabels_a_subset(case):
    rows, refs = rows_and_refs()
    if case == "missing":
        rows.pop(1)
    elif case == "unbound":
        rows[1]["links"] = {}
    elif case == "wrong":
        rows[1]["links"] = rows[3]["links"]
    elif case == "multiple":
        rows[1]["links"]["input"] += rows[3]["links"]["input"]
    elif case == "repeated_run":
        rows[1]["data"]["attempt"] = "B1"
        rows[1]["links"] = rows[3]["links"]
    elif case == "tied":
        rows[0]["revision"] = rows[2]["revision"]
    elif case == "stale":
        rows.append(dict(rows[1], ref=refs[0].replace("@1", "@2"), revision=15))
    elif case == "control":
        rows[1]["links"]["input"].append("measurement/control@1")
        rows.append(dict(ref="measurement/control@2", revision=15, data={}))
    elif case == "missing_revision":
        rows[0].pop("revision")
    result = measurement_order(reversed(rows), refs)
    assert result["source_order"] == refs
    assert result["submitted_order"] is None and result["same_order"] is None


def test_fewer_than_two_distinct_direct_versions_need_no_history():
    def irrelevant():
        raise AssertionError("unrelated ledger scan")
        yield

    assert measurement_order(irrelevant(), ["comparison/x@1", "measurement/a@1"]) == {}
    assert measurement_order(irrelevant(), ["measurement/x@1", "measurement/x@1"]) == {}


def native_rows():
    rows, refs = rows_and_refs()
    terminals = []
    for i, (attempt, measurement) in enumerate(zip(rows[::2], rows[1::2])):
        # Host clocks have a large offset. Command order differs from submission order.
        run = measurement["data"]["attempt"]
        terminal_ref = f"settled/{run}@1"
        jobs, receipts, paths, logs = {}, {}, {}, {}
        for node, offset in (("left", 10000), ("right", 0)):
            host = "private-" + node
            start = offset + [10, 30, 20, 40][i]
            jobs[node] = dict(expected_host=host, argv=["run", run])
            logs[node] = hashlib.sha256(run.encode()).hexdigest()
            paths[node] = f"private/{run}/{node}"
            receipts[node] = dict(
                host=host,
                exit_code=0,
                submitted_ns=start,
                finished_ns=start + 5,
                argv_sha256=hashlib.sha256(b"run\0" + run.encode()).hexdigest(),
                output_sha256=logs[node],
                sha256="a" * 64,
                path=paths[node],
            )
        attempt["data"].update(jobs=jobs, endpoints=list(jobs))
        measurement["data"].update(logs=logs, settled=terminal_ref)
        measurement["links"]["input"].append(terminal_ref)
        terminals.append(
            dict(
                ref=terminal_ref,
                author="observer",
                revision=10 + i,
                links={"input": [attempt["ref"], f"process/{run}@2"]},
                data=dict(receipts=receipts, endpoints=paths),
            )
        )
        measurement["revision"] = 20 + i
    return rows + terminals, refs


def test_endpoint_timing_compares_within_hosts_only_and_keeps_all_three_orders():
    rows, refs = native_rows()
    cited = [refs[0], refs[1], refs[3], refs[2]]
    before = deepcopy(rows)
    result = measurement_order(reversed(rows), cited)
    assert result["source_order"] == cited and result["submitted_order"] == refs
    timing = result["endpoint_timing"]
    assert timing["order"] == [refs[0], refs[2], refs[1], refs[3]]
    assert timing["host_count"] == 2 and timing["overlap"] is False
    assert "private" not in str(result) and "10010" not in str(result)
    assert measurement_order({r["ref"].split("@")[0]: r for r in rows}, cited) == result
    assert rows == before


@pytest.mark.parametrize(
    "start, end, overlap",
    [(12, 14, True), (15, 18, False), (1, 8, False)],
    ids=["overlap-on-one-host", "touching-boundary", "hosts-disagree"],
)
def test_endpoint_order_requires_strict_separation_and_consensus(start, end, overlap):
    rows, refs = native_rows()
    rows[9]["data"]["receipts"]["right"].update(submitted_ns=start, finished_ns=end)
    result = measurement_order(rows, refs)
    assert result["submitted_order"] == refs and result["same_order"] is True
    assert result["endpoint_timing"]["overlap"] is overlap
    assert result["endpoint_timing"]["order"] is None


@pytest.mark.parametrize(
    "target, fields",
    [
        ("attempt", {"jobs": None}),
        ("attempt", {"devices": ["another"]}),
        ("attempt", {"endpoints": ["left"]}),
        ("job", {"expected_host": None}),
        ("job", {"argv": ["another"]}),
        ("measurement", {"links": {"input": ["attempt/A1@1"]}}),
        ("data", {"settled": None}),
        ("data", {"settled": "settled/A1@2"}),
        ("logs", {"right": "b" * 64}),
        ("terminal", {"author": "main"}),
        ("terminal", {"links": {"input": ["attempt/other@1"]}}),
        ("settled", {"receipts": {}}),
        ("settled", {"endpoints": {"left": "only"}}),
        ("receipt", {"host": "changed"}),
        ("receipt", {"receipt_provenance": "reconstructed"}),
        ("receipt", {"sha256": None}),
        ("receipt", {"child_spawned": False}),
        ("receipt", {"exit_code": 1}),
        ("receipt", {"submitted_ns": True}),
        ("receipt", {"submitted_ns": 0}),
        ("receipt", {"finished_ns": None}),
        ("receipt", {"finished_ns": 10}),
        ("receipt", {"finished_ns": 9}),
    ],
)
def test_ambiguous_or_unverified_receipt_never_orders_a_subset(target, fields):
    rows, refs = native_rows()
    attempt, measurement, terminal = rows[0]["data"], rows[1], rows[8]
    targets = {
        "attempt": attempt,
        "job": attempt["jobs"]["right"],
        "measurement": measurement,
        "data": measurement["data"],
        "logs": measurement["data"]["logs"],
        "terminal": terminal,
        "settled": terminal["data"],
        "receipt": terminal["data"]["receipts"]["right"],
    }
    targets[target].update(fields)
    result = measurement_order(rows, refs)
    assert "endpoint_timing" not in result
    assert result["submitted_order"] == refs


def test_changed_pinned_host_and_revised_terminal_do_not_establish_order():
    rows, refs = native_rows()
    rows[0]["data"]["jobs"]["right"]["expected_host"] = "other"
    rows[8]["data"]["receipts"]["right"]["host"] = "other"
    assert "endpoint_timing" not in measurement_order(rows, refs)
    rows, refs = native_rows()
    rows.append(dict(rows[8], ref="settled/A1@2", revision=100))
    result = measurement_order(rows, refs)
    assert result["submitted_order"] is None and "endpoint_timing" not in result
