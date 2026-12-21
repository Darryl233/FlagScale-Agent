"""Exercise the same remote lifecycle with multiple task-declared device models."""

import json
from contextlib import closing
from pathlib import Path
from uuid import UUID

import pytest
import yaml
from training_rsi import cli
from training_rsi.adapters import resource_pool, ssh_docker
from training_rsi.runner import Pending
from training_rsi.state import State, publish, read

TASK = Path(__file__).parents[2] / "tasks/training-rsi/qwen36-h100/task.yaml"


class Hardware:
    def __init__(self):
        self.orders = []
        self.devices = [f"GPU-{UUID(int=i)}" for i in range(32)]
        self.truncate_reference = False

    def discover(self, task, root):
        cluster = task["cluster"]
        nodes = cluster["hosts"][1::2]
        if "reproduce_nodes" in task["execution"]:
            assert task["execution"]["reproduce_nodes"] == nodes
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
        ticket = ssh_docker.ticket_for(root, order)
        resource_pool.acquire(root, self.devices, ticket)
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
    monkeypatch.setattr(resource_pool, "LOCK_DIR", tmp_path / "locks")
    monkeypatch.setattr(
        resource_pool, "ssh", lambda *a, **k: pytest.fail("no live SSH in this test")
    )
    monkeypatch.setattr(ssh_docker, "discover", hw.discover)
    monkeypatch.setattr(ssh_docker, "execute", hw.execute)
    return hw


class Session:
    """Issue one CLI request at a time and read the same JSON as the native agent."""

    def __init__(self, root, capsys, task=TASK):
        self.root = str(root)
        self.capsys = capsys
        self.command(["init", str(task), "--root", self.root])

    def command(self, args, expected=0):
        code = cli.main(args)
        captured = self.capsys.readouterr()
        assert code == expected, (args, captured)
        if code == 0:
            return json.loads(captured.out)

    def snapshot(self, role="coordinator", **fields):
        job = dict(role=role, **fields)
        return self.command(["snapshot", self.root, "--json", json.dumps(job)])

    def apply(self, key, action, reason, *, expected=0, **fields):
        request = dict(id=key, action=action, reason=reason, **fields)
        return self.command(["apply", self.root, "--json", json.dumps(request)], expected)

    def layout(self, mbs):
        result = self.apply(
            f"layout-{mbs}",
            "layout",
            "vary micro batch with fixed partition",
            layout=dict(tp=2, pp=1, cp=1, ep=4, etp=2, mbs=mbs),
            edits=dict(sequence_parallel=True),
        )
        return result["plan_id"]

    def measure(self, key, plan, kind, *, valid=True, **fields):
        run = self.apply(
            key, "measure", f"check {kind} for {plan}", plan_id=plan, kind=kind, **fields
        )
        assert run["valid"] is valid, run
        return run["run_id"]

    def first_screen(self):
        first = self.layout(1)
        self.measure("smoke-1", first, "smoke")
        self.measure("short", first, "screen_reference")
        self.measure("screen-1", first, "screen")
        return first

    def baseline(self):
        second = self.layout(2)
        self.measure("smoke-2", second, "smoke")
        self.measure("screen-2", second, "screen")
        self.apply("base", "baseline", "second screen was faster", plan_id=second)
        assert self.snapshot()["baseline"] == second
        return second

    def verify_speedup(self, base, candidate):
        series = self.apply(
            "candidate",
            "compare",
            "test against current best",
            control=base,
            candidate=candidate,
            purpose="candidate",
        )
        assert self.snapshot()["best"] == base
        self.apply(
            "promote",
            "promote",
            "stable paired improvement",
            plan_id=candidate,
            series_ids=[series["series_id"]],
        )
        assert self.snapshot()["best"] == candidate
        proof = self.apply(
            "delivery",
            "compare",
            "repeat comparison for delivery",
            control=base,
            candidate=candidate,
            purpose="delivery",
        )
        run = self.measure("winner-replay", candidate, "reproduce")
        self.apply(
            "finish",
            "finish",
            "independent replay verified",
            plan_id=candidate,
            outcome="stable_speedup",
            series_id=proof["series_id"],
            run_id=run,
        )


@pytest.mark.parametrize("model,peak", [("NVIDIA H100", 989.4), ("NVIDIA H200", 500.0)])
def test_remote_search_to_independent_reproduction(hardware, tmp_path, capsys, model, peak):
    root, out, independent = [tmp_path / name for name in ("search", "out", "independent")]
    brief = yaml.safe_load(TASK.read_text())
    # Synthetic peak to prove MFU is sourced from the task, not a model lookup.
    brief["hardware"].update(model=model, bf16_peak_tflops_per_device=peak)
    (tmp_path / brief["guide"]).write_text("Test guide")
    path = tmp_path / "task.yaml"
    path.write_text(yaml.safe_dump(brief))
    session = Session(root, capsys, path)
    initial = session.snapshot()
    assert initial["hardware"]["model"] == model
    assert not initial["plans"] and "layout_examples" not in initial
    assert len(initial["cluster"]["nodes"]) == 4
    assert Path(initial["files"]["task/guide.md"]).is_file()
    assert not hardware.orders
    first = session.first_screen()
    base = session.baseline()
    assert [r["kind"] for r in hardware.orders] == [
        "smoke",
        "screen_reference",
        "screen",
        "smoke",
        "screen",
    ]
    capture = dict(global_ranks=[0, 8, 16, 24], skip_steps=3, steps=1)
    profile = session.measure("profile", base, "profile", capture=capture)
    assert session.measure("profile", base, "profile", capture=capture) == profile
    assert sum(r["kind"] == "profile" for r in hardware.orders) == 1
    attribution = session.snapshot("attribution", plan_id=base, run_id=profile)
    source = "rank-8/step-4/op-0"
    assert attribution["evidence"][source]["name"] == "exchange"
    findings = session.apply(
        "attribute",
        "attribute",
        "test the communication bottleneck",
        plan_id=base,
        run_id=profile,
        points=[
            dict(
                name="transport",
                type="schedule",
                level="distributed",
                source=source,
                observation="exposed exchange",
                hypothesis="protocol matters",
                conditions="same topology and batch",
            )
        ],
    )
    design = session.snapshot("design", plan_id=base)
    assert findings["opportunities"] == [design["opportunities"][0]["opportunity_id"]]
    candidate = session.apply(
        "design",
        "design",
        "shorten exposed exchange",
        plan_id=base,
        opportunities=findings["opportunities"],
        edits={"NCCL_PROTO": "Simple"},
        estimate=dict(
            peak_gib=[65] * 32,
            step_ms=750,
            uncertainty_ms=5,
            basis="same workspaces, shorter exchange",
        ),
        validation="check effective protocol and compare whole steps",
    )["plan_id"]
    assert hardware.orders[-1]["kind"] == "profile"
    session.measure("trial", candidate, "trial")
    assert session.snapshot()["feedback_to_review"]
    session.measure("formal", first, "reference")
    session.verify_speedup(base, candidate)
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
    assert metrics["platform"] == model and metrics["world_size"] == 32
    assert metrics["bf16_peak_tflops_per_device"] == peak
    assert metrics["measurements"][-1]["mfu_pct"] == pytest.approx(125 / peak * 100)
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
    assert metrics["measurements"][-1]["purpose"] == "tool-winner-replay"
    bundle = out / "reproduce"
    reference = read(bundle / "reference.json")
    assert reference["run_id"] == formal and len(reference["updates"]) == 100
    assert len(read(bundle / "task.json")["execution"]["reproduce_nodes"]) == 4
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
def test_remote_insufficient_evidence_cannot_ship(hardware, tmp_path, capsys, single, expected):
    root, out = tmp_path / "search", tmp_path / "out"
    session = Session(root, capsys)
    first = session.first_screen()
    if single:
        session.apply("base", "baseline", "only one screen", plan_id=first, expected=2)
    else:
        session.baseline()
        hardware.truncate_reference = True
        failed = session.measure("formal", first, "reference", valid=False)
    session.apply("finish", "finish", "missing required evidence", outcome=expected, expected=1)
    assert session.snapshot()["best"] is None
    with closing(State(root)) as state:
        assert state.status()["outcome"] == expected
        assert not state.status()["best"] and not state.rows("comparisons")
        if single:
            assert not state.get("refs", "baseline")
        else:
            assert state.get("experiments", failed)["reason"] == "incomplete_updates"
            assert not state.get("refs", "formal_reference")
    assert not any(o["kind"] in ("retest", "reproduce") for o in hardware.orders)
    assert cli.main(["export", str(root), "--out", str(out)]) == 0
    assert not (out / "reproduce").exists()


def test_resume_only_completes_the_interrupted_measurement(hardware, tmp_path, capsys, monkeypatch):
    session = Session(tmp_path / "interrupted", capsys)
    plan = session.layout(1)
    assert not hardware.orders

    def disconnect(*args):
        hardware.execute(*args)
        raise Pending("connection lost after writing receipt")

    monkeypatch.setattr(ssh_docker, "execute", disconnect)
    session.apply("smoke", "measure", "verify startup", plan_id=plan, kind="smoke", expected=2)
    run = hardware.orders[0]["run_id"]
    pending = session.snapshot()
    assert pending["pending"] == [run]
    assert [req["id"] for req in pending["pending_requests"]] == ["smoke"]
    resumed = session.command(["resume", session.root])
    assert resumed["run_id"] == run and resumed["valid"]
    assert not session.snapshot()["pending_requests"]
    session.command(["resume", session.root])
    assert len(hardware.orders) == 1


def test_baseline_and_formal_reference_are_separate_explicit_requests(hardware, tmp_path, capsys):
    session = Session(tmp_path / "choice", capsys)
    first = session.first_screen()
    other = session.layout(2)
    session.measure("smoke-2", other, "smoke")
    session.measure("screen-2", other, "screen")
    before = len(hardware.orders)
    # The first screen is slower. It is still a valid explicit control.
    session.apply("base", "baseline", "keep original partition as control", plan_id=first)
    session.apply(
        "wrong", "measure", "different partition", plan_id=other, kind="reference", expected=2
    )
    session.apply(
        "compare",
        "compare",
        "formal evidence missing",
        control=first,
        candidate=other,
        purpose="candidate",
        expected=2,
    )
    view = session.snapshot()
    assert view["baseline"] == first and not view["formal_reference"]
    assert len(hardware.orders) == before


def test_bad_module_does_not_leave_a_partial_design_or_block_a_retry(hardware, tmp_path, capsys):
    task = yaml.safe_load(TASK.read_text())
    task.pop("guide")
    source = tmp_path / "layer.py"
    original = "def scale(x):\n    return x + x\n"
    source.write_text(original)
    task["search"]["editable_modules"] = {
        "model.layer": dict(source=source.name, extra_gib=[0] * 32)
    }
    task_file = tmp_path / "task.yaml"
    task_file.write_text(yaml.safe_dump(task))
    session = Session(tmp_path / "edit", capsys, task_file)
    session.first_screen()
    base = session.baseline()
    before = len(hardware.orders)
    screen = hardware.orders[-1]["run_id"]
    result = session.apply(
        "point",
        "attribute",
        "check local compute",
        plan_id=base,
        run_id=screen,
        points=[
            dict(
                name="scale",
                level="kernel",
                type="compute",
                source=screen,
                observation="two uses of the same input",
                hypothesis="fold duplicate reads",
                conditions="same dtype and shape",
            )
        ],
    )
    fields = dict(
        module="model.layer",
        plan_id=base,
        opportunities=result["opportunities"],
        validation="confirm loaded implementation and loss",
        estimate=dict(peak_gib=[65] * 32, step_ms=850, uncertainty_ms=5, basis="unchanged shapes"),
    )
    session.apply(
        "bad", "design", "compile invalid draft", replacement="def scale(", expected=2, **fields
    )
    rejected = session.snapshot("design", plan_id=base)
    assert not rejected["pending_requests"] and not rejected["patches"]
    assert not rejected["predictions"] and len(rejected["plans"]) == 2
    result = session.apply(
        "fixed",
        "design",
        "use a scalar factor",
        replacement=original.replace("x + x", "2 * x"),
        **fields,
    )
    accepted = session.snapshot("design", plan_id=base)
    diff = Path(accepted["files"]["patch/" + result["plan_id"]])
    assert "2 * x" in diff.read_text() and source.read_text() == original
    assert len(hardware.orders) == before


def test_new_layout_can_win_without_overwriting_initial_baseline(hardware, tmp_path, capsys):
    root = tmp_path / "branch"
    session = Session(root, capsys)
    first = session.first_screen()
    base = session.baseline()
    branch = session.layout(4)
    session.measure("smoke-4", branch, "smoke")
    session.measure("screen-4", branch, "screen")
    session.measure("formal", first, "reference")
    session.verify_speedup(base, branch)
    with closing(State(root)) as state:
        status = state.status()
        assert status["outcome"] == "stable_speedup"
        assert state.get("plans", status["baseline"])["layout"]["mbs"] == 2
        winner = state.get("plans", status["best"])
        assert winner["layout"]["mbs"] == 4 and winner["parent_plan_id"] is None
        assert len(state.rows("comparisons")) == 2
