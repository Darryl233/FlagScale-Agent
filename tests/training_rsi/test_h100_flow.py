"""Run the H100 CLI end to end with synthetic model decisions and hardware receipts."""

from contextlib import closing
from pathlib import Path
from uuid import UUID

import pytest
from training_rsi import agent, cli
from training_rsi.adapters import h100_pool, h100_ssh
from training_rsi.state import State, publish, read

TASK = Path(__file__).parents[2] / "tasks/training-rsi/qwen36-h100/task.yaml"


class Decisions:
    """Use only observations in the current role's view to choose the next action."""

    def __init__(self):
        self.roles = set()
        self.single = False

    def batch(self, views):
        return [dict(reason="synthetic decision", **self.decide(v)) for v in views]

    def decide(self, v):
        role = v["role"]
        self.roles.add(role)
        if role == "experiment":
            operation = v["assignment"]["operation"]
            if operation == "profile":
                return dict(
                    operation=operation,
                    capture=dict(global_ranks=[0, 8, 16, 24], skip_steps=3, steps=1),
                )
            return dict(operation=operation)
        if role == "attribution":
            key = "rank-8/step-4/op-0"
            assert v["evidence"][key]["name"] == "exchange"
            return dict(
                points=[
                    dict(
                        name="transport",
                        type="schedule",
                        level="distributed",
                        source=key,
                        observation="exposed exchange",
                        hypothesis="protocol matters",
                    )
                ]
            )
        if role == "design":
            return dict(
                opportunities=[v["opportunities"][0]["opportunity_id"]],
                edits={"NCCL_PROTO": "Simple"},
                estimate=dict(
                    peak_gib=[65] * 32,
                    step_ms=750,
                    uncertainty_ms=5,
                    basis="same workspaces, shorter exchange",
                ),
                validation="check effective protocol and compare whole steps",
            )
        assert role == "coordinator" and "layout_examples" not in v
        assert len(v["cluster"]["nodes"]) == 4
        assert "task/guide.md" in v["files"]
        if not v["plans"]:
            layouts = [
                dict(tp=2, pp=1, cp=1, ep=4, etp=2, mbs=mb, edits={"sequence_parallel": True})
                for mb in (1, 2)
            ]
            return dict(action="screen", layouts=layouts[:1] if self.single else layouts)
        if not v["baseline"]:
            if v["recent"][-1]["action"] == "baseline":
                assert self.single and "rejected" in v["recent"][-1]["result"]
                return dict(action="finish")
            return dict(action="baseline")
        if v["best"] != v["baseline"]:
            return dict(action="finish")
        assert v["used"]["decisions"] < 12, v["recent"][-1]
        job = dict(role="experiment", plan_id=v["baseline"], goal="inspect the measured branch")
        profile = next((r for r in v["runs"] if r["kind"] == "profile"), None)
        if not profile:
            job.update(operation="profile")
        elif not v["opportunities"]:
            job.update(role="attribution", run_id=profile["run_id"])
        elif not v["predictions"]:
            job.update(role="design")
        else:
            job.update(
                plan_id=v["predictions"][0]["plan_id"],
                operation="retest" if v["feedback"] else "trial",
            )
        return dict(action="dispatch", jobs=[job])


class Hardware:
    def __init__(self):
        self.orders = []
        self.devices = [f"GPU-{UUID(int=i)}" for i in range(32)]
        self.truncate_reference = False
        self.policy = Decisions()

    def discover(self, task, root):
        cluster = task["cluster"]
        nodes = cluster["hosts"][1::2]
        if "reproduce_nodes" in cluster:
            assert cluster["reproduce_nodes"] == nodes
        return dict(
            nodes=nodes,
            devices=self.devices,
            inventory=dict(entry="fixed-entry"),
            topology={"fixture": "synthetic"},
        )

    def execute(self, task, plan, order, work):
        root = work.parents[1]
        assert read(root / "orders" / order["order_id"] / "order.json") == order
        assert order["devices"] == self.devices and order["experiment_id"]
        ticket = h100_ssh.ticket_for(root, order)
        h100_pool.acquire(root, self.devices, ticket)
        self.orders.append(order)
        kind = order["kind"]
        ms = 800 if plan["parent_plan_id"] else {1: 1000, 2: 900, 4: 850}[plan["layout"]["mbs"]]
        m = order["measurement"]
        n = m["warmup_updates"] + m["timed_updates"]
        updates = [
            dict(
                iteration=i,
                samples=256,
                skipped=False,
                sample_id=f"s{i}",
                mask_id=f"m{i}",
                tokens=8000000,
                loss=12 - i / 100,
                step_ms=ms,
                tflops_per_gpu=125,
            )
            for i in range(1, n + 1)
        ]
        if kind == "reference" and self.truncate_reference:
            updates = updates[:8]
        receipt = dict(
            status="passed",
            run_id=order["run_id"],
            plan_id=plan["plan_id"],
            config_id=plan["config_id"],
            workload_id=task["workload_id"],
            layout=plan["layout"],
            edits=plan["edits"],
            initial_id="initial",
            environment="same-environment",
            tokenizer_id="tokenizer",
            entry_id="fixed-entry",
            devices=self.devices,
            ticket=ticket,
            terminal_nodes=list(range(4)),
            device_seconds=n * 32 * ms / 1000,
            peak_gib=[60] * 32,
            capacity_gib=[80] * 32,
            profiler=kind == "profile",
            updates=updates,
        )
        if kind == "profile":
            ranks = order["capture"]["global_ranks"]
            step = dict(step=4, hotspots=[dict(name="exchange", sum_ms=150, calls=2)])
            profiles = [dict(rank=r, steps=[step]) for r in ranks]
            receipt.update(captured_ranks=ranks, trace=dict(summary=dict(profiles=profiles)))
        else:
            receipt["window"] = dict(
                start=m["warmup_updates"] + 1,
                count=m["timed_updates"],
                drained=True,
                elapsed_ms=m["timed_updates"] * ms,
            )
        publish(work / "receipt.json", receipt)


@pytest.fixture
def hardware(monkeypatch, tmp_path):
    monkeypatch.setenv("TRAINING_RSI_STORAGE_ROOT", "/public-nvme/flagscale/liyuzhuo")
    hw = Hardware()
    monkeypatch.setattr(h100_pool, "LOCK_DIR", tmp_path / "locks")
    monkeypatch.setattr(h100_pool, "ssh", lambda *a, **k: pytest.fail("no live SSH in this test"))
    monkeypatch.setattr(h100_ssh, "discover", hw.discover)
    monkeypatch.setattr(h100_ssh, "execute", hw.execute)
    monkeypatch.setattr(agent, "AgentPolicy", lambda *a, **k: hw.policy)
    return hw


def test_h100_search_to_independent_reproduction(hardware, tmp_path):
    root, out, independent = [tmp_path / name for name in ("search", "out", "independent")]
    assert cli.main(["run", str(TASK), "--root", str(root)]) == 0
    assert hardware.policy.roles == {"coordinator", "attribution", "design", "experiment"}
    with closing(State(root)) as state:
        status = state.status()
        assert status["outcome"] == "stable_speedup" and status["failed"] == 0
        assert state.get("plans", status["baseline"])["layout"]["mbs"] == 2
        assert state.get("plans", status["best"])["parent_plan_id"] == status["baseline"]
        assert state.rows("feedback")[0]["residual_ms"] == 50
        assert state.rows("reviews") and len(state.rows("promotions")) == 1
        assert state.rows("opportunities")[0]["source"] == "rank-8/step-4/op-0"
    assert cli.main(["export", str(root), "--out", str(out)]) == 0
    metrics = read(out / "comparison/metrics.json")
    assert metrics["platform"] == "NVIDIA H100" and metrics["world_size"] == 32
    assert metrics["device_hours"] == pytest.approx(
        sum(r["device_seconds"] for r in metrics["measurements"]) / 3600
    )
    short, formal = metrics["screen_reference"], metrics["reference"]
    assert short and formal and short != formal
    assert [r["run_id"] for r in hardware.orders if r["kind"] == "reference"] == [formal]
    assert [r["arm"] for r in hardware.orders if r["kind"] == "retest"] == list("ABBAABBA")
    for row in metrics["measurements"]:
        if row["kind"] in ("trial", "screen"):
            assert row["reference"] == short and row["window"]["start"] == 4
        elif row["kind"] in ("retest", "reproduce"):
            assert row["reference"] == formal and row["window"]["start"] == 71
            assert row["window"]["count"] == 30
    assert metrics["comparisons"][-1]["purpose"] == "delivery"
    assert metrics["comparisons"][-1]["step_reduction"] == pytest.approx(1 / 9)
    assert metrics["measurements"][-1]["purpose"] == "winner_replay"
    bundle = out / "reproduce"
    reference = read(bundle / "reference.json")
    assert reference["run_id"] == formal and len(reference["updates"]) == 100
    assert len(read(bundle / "task.json")["cluster"]["reproduce_nodes"]) == 4
    launches = len(hardware.orders)
    assert cli.main(["reproduce", str(bundle), "--root", str(independent)]) == 0
    assert len(hardware.orders) == launches + 1
    assert hardware.orders[-1]["purpose"] == "independent"
    assert hardware.orders[-1]["reference"] == formal
    assert hardware.orders[-1]["experiment_id"] != hardware.orders[0]["experiment_id"]
    with closing(State(independent)) as state:
        assert state.status()["outcome"] == "reproduced"
        assert state.status()["best"] == metrics["best"]
    hardware.devices.reverse()
    assert cli.main(["reproduce", str(bundle), "--root", str(tmp_path / "different-devices")]) == 1
    hardware.devices.reverse()
    # A stale short reference copied into an otherwise intact bundle fails even
    # before discovery. Do not create an experiment or reserve any devices.
    stale = tmp_path / "stale"
    publish(bundle / "reference.json", read(out / "history/runs" / short / "receipt.json"))
    assert cli.main(["reproduce", str(bundle), "--root", str(stale)]) == 2
    assert not stale.exists()
    assert len(hardware.orders) == launches + 1


@pytest.mark.parametrize(
    "single,expected", [(True, "blocked_no_baseline"), (False, "blocked_reference")]
)
def test_h100_insufficient_evidence_cannot_ship(hardware, tmp_path, single, expected):
    hardware.policy.single = single
    hardware.truncate_reference = not single
    root, out = tmp_path / "search", tmp_path / "out"
    assert cli.main(["run", str(TASK), "--root", str(root)]) == 1
    with closing(State(root)) as state:
        assert state.status()["outcome"] == expected
        assert not state.status()["best"] and not state.rows("comparisons")
        if single:
            assert not state.get("refs", "baseline")
        else:
            assert state.get("decisions", "failed-reference")["reason"] == "incomplete_updates"
    assert not any(o["kind"] in ("retest", "reproduce") for o in hardware.orders)
    assert cli.main(["export", str(root), "--out", str(out)]) == 0
    assert not (out / "reproduce").exists()


def test_new_layout_can_win_without_overwriting_initial_baseline(hardware, tmp_path):
    class Branch(Decisions):
        def decide(self, v):
            if v["role"] != "coordinator" or not v["baseline"] or v["best"] != v["baseline"]:
                return super().decide(v)
            if len(v["plans"]) == 2:
                return dict(
                    action="screen",
                    layouts=[
                        dict(
                            tp=2, pp=1, cp=1, ep=4, etp=2, mbs=4, edits={"sequence_parallel": True}
                        )
                    ],
                )
            assert v["used"]["decisions"] < 5
            pid = next(p["plan_id"] for p in v["plans"] if p["layout"]["mbs"] == 4)
            return dict(
                action="dispatch",
                jobs=[
                    dict(
                        role="experiment",
                        plan_id=pid,
                        operation="retest",
                        goal="verify a new branch",
                    )
                ],
            )

    hardware.policy = Branch()
    root = tmp_path / "branch"
    assert cli.main(["run", str(TASK), "--root", str(root)]) == 0
    with closing(State(root)) as state:
        status = state.status()
        assert status["outcome"] == "stable_speedup"
        assert state.get("plans", status["baseline"])["layout"]["mbs"] == 2
        winner = state.get("plans", status["best"])
        assert winner["layout"]["mbs"] == 4 and winner["parent_plan_id"] is None
        assert len(state.rows("comparisons")) == 2
