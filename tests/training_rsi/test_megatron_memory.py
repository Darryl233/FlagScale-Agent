"""Distinguish sparse rank-labelled prints from per-device peak events."""

from .test_native import call as call, launch, rt as rt
from flagscale_agent.react.training.diagnostics import printed_memory as memory


def line(maximum, rank=0, step=1):
    return (
        f"[Rank {rank}] (after {step} iterations) memory (MB) | allocated: 2.125 "
        f"| max allocated: {maximum} | reserved: 4.0 | max reserved: 67000.0"
    )


def test_labels_and_unparseable_lines():
    for bad in ("NaN", "inf", "-1", "0", "2048 MiB", "3 | max allocated: 4"):
        assert memory.reading(line(bad).encode(), 4) is None
    assert memory.reading((line(3) + line(5)).encode(), 1) is None
    row = memory.reading(line(7).encode(), 3)
    data = {"endpoints": {"n": {"printed_memory_mb": [row]}}}
    other = {"endpoints": {"m": {"printed_memory_mb": [row]}}}
    assert not memory.compare(data, other, same_group=True, details=True)["pairs"]
    assert "pairs" not in memory.compare(data, data, same_group=False, details=True)


def test_sparse_duplicate_lines_and_conflicts_are_not_peaks(call):
    before = [line(64940.875), line(64940.875), line(45, 1), line(46, 1), line(22, 2, 2)]
    after = ["[default2]:" + line(45141.75), line(41, 1), line(20, 2)]
    launch(call, "earlier", "\n".join(before))
    launch(call, "later", "\n".join(after))
    args = dict(id="later", compare_id="earlier")
    detail = call("experiment", "diagnose", **args)
    assert not detail["device_observations"]
    assert "reported_peak_comparison" not in detail["submission_delta"]
    facts = detail["submission_delta"]["printed_memory_mb"]
    assert facts["matched_labels"] == facts["conflicting_labels"] == 1
    assert facts["reference_labels"] == facts["observed_labels"] == 3
    [pair] = facts.pop("pairs")
    assert pair["delta_max_allocated"] == -19799.125
    assert pair["reference_lines"] == [1, 2]
    assert pair["observed_lines"] == [1] and pair["rank"] == 0
    summary = call("experiment", "diagnose", view="summary", **args)
    assert summary["submission_delta"]["printed_memory_mb"] == facts
    assert "printed_memory_mb" not in summary["endpoints"]["a"]
    assert summary["endpoints"]["a"]["printed_memory_lines"] == 3
    assert len(detail["endpoints"]["a"]["printed_memory_mb"]) == 3
