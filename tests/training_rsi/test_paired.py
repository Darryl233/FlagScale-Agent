"""No device or network access. Simulate the external two-container CLI boundary."""

import json
import time
from pathlib import Path

import pytest
import yaml
from training_rsi.adapters import flagscale, paired_launcher
from training_rsi.layouts import check_layout, make_plan
from training_rsi.patches import freeze
from training_rsi.runner import ExperimentWorker
from training_rsi.state import State, publish, read
from training_rsi.task import load_task

LAUNCHER = r"""import sys,json,base64,hashlib,os,subprocess
from pathlib import Path
mode=sys.argv[1]
if mode=='peer':
    if sys.argv[3]=='python3':
        print(json.dumps(['other',[hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in sys.argv[6:]]]))
    elif sys.argv[3]=='cat':
        print(Path(sys.argv[4]).read_text())
    sys.exit()
if mode in ('dryrun','push'):
    sys.exit()
import yaml
def option(name):return sys.argv[sys.argv.index(name)+1]
path=Path(option('--config'))
cfg=yaml.safe_load(path.read_text())
control=json.loads(base64.b64decode(cfg['experiment']['envs']['TRAINING_RSI_OBSERVER']))
count=control['count']
warmup=control['warmup']
assert count==(3 if mode=='smoke' else int(option('--iters')))
assert Path(cfg['experiment']['task']['entrypoint']).is_file()
job=Path(option('--work-dir'))/'runs'/'fake'
job.mkdir(parents=True)
(job/'input.yaml').write_text(path.read_text())
world=cfg['train']['model']['global_batch_size']  # fixture: one sample per rank
if mode=='profile':
    for rank in range(world):
        env=dict(os.environ,**cfg['experiment']['envs'],RANK=str(rank),WORLD_SIZE=str(world))
        subprocess.run([sys.executable,cfg['experiment']['task']['entrypoint']],env=env,check=True)
    for rank in map(int,option('--ranks').split(',')):
        folder=Path(option('--out-dir'))/'traces'/f'rank-{rank}'
        folder.mkdir(parents=True)
        (folder/'capture.json').write_text(json.dumps(dict(global_rank=rank,status='complete',captured_steps=1)))
        (folder/'kernel_details.csv').write_text("Step Id,Start Time(us),Duration(us)\n1,10,2\n")
    sys.exit()
for rank in range(world):
    params={**cfg['train']['system'],**cfg['train']['model'],'recompute_granularity':None,'bf16':True,'fp16':False}
    indices=[[rank+i*world] for i in range(count)]
    row=dict(rank=rank,host='node'+str(rank//(world//2)),device=rank%(world//2),dp_rank=rank,world=world,
             initial='initial',source='entry',framework='torch',effective=params,
             peak_gib=20,capacity_gib=32,reserved_gib=21,indices=indices,profiler=False,
             consumed=[i*world for i in range(count)],elapsed_ms=100*(count-warmup))
    (path.parent/f'rank_{rank}.json').write_text(json.dumps(row))
result=dict(status='passed',worker_count=world,updates=[{'iteration':i+1,'step_ms':90,'loss':2} for i in range(count)])
(job/'validation.json').write_text(json.dumps(result))
"""


def paired(tmp_path, world=32):
    launcher = tmp_path / "run_from_master.py"
    launcher.write_text(LAUNCHER)
    base = tmp_path / "baseline"
    base.mkdir()
    for f in ("env.sh", "run.sh", "snapshot.py", "train_entry.py", "validate.py"):
        (base / f).write_text("# fixture")
    publish(
        base / "train.yaml",
        dict(
            experiment={"task": {"entrypoint": str(base / "train_entry.py")}},
            train=dict(system={}, model={}),
        ),
    )
    task = yaml.safe_load((Path(__file__).parent / "fixtures/replay.yaml").read_text())
    task.pop("replay")
    task.pop("template")
    task["search"].pop("layouts")
    task["cluster"] = dict(world_size=world, devices_per_node=world // 2, capacity_gib=32)
    task["hardware"] = dict(type="ascend", model="Test NPU")
    task["execution"] = dict(type="paired_launcher", launcher=launcher.name)
    task["framework"] = dict(type="flagscale", template="baseline/train.yaml")
    task["update"]["global_batch_size"] = world
    publish(tmp_path / "spec.yaml", task)
    return load_task(tmp_path / "spec.yaml")


@pytest.mark.parametrize("world", [4, 32])
def test_supervised_launcher(tmp_path, world):
    task = paired(tmp_path, world)
    facts = paired_launcher.discover(task)
    assert facts["peer"] == "other" and facts["world_size"] == world
    state = State(tmp_path / "live", task)
    state.put("refs", "start", time.time())
    worker = ExperimentWorker(state)
    plan = make_plan(task, check_layout(task, {}))
    ref = worker.execute(plan, "screen_reference", "reference")
    assert ref["valid"], ref
    assert ref["mean_ms"] == 100
    assert ref["peak_gib"] == [20] * world
    assert ref["device_seconds"] > 0
    work = state.root / "runs" / ref["run_id"]
    assert read(work / "receipt.json")["updates"][0]["step_ms"] == 90
    assert worker.execute(plan, "screen_reference", "reference") == ref
    records = [read(work / f"rank_{i}.json") for i in range(world)]
    records[-1]["effective"]["global_batch_size"] = 1
    with pytest.raises(ValueError, match=f"rank {world - 1}"):
        flagscale.normalize(
            task,
            plan,
            state.get("orders", ref["run_id"]),
            records,
            read(work / "job/runs/fake/validation.json"),
        )
    state.close()


@pytest.mark.parametrize("count", [2, 3])
def test_smoke_runs_requested_updates(tmp_path, count):
    task = paired(tmp_path, 4)
    task["measurement"]["smoke_updates"] = count
    plan = make_plan(task, check_layout(task, {}))
    order = dict(kind="smoke", run_id="smoke", timeout_s=10)
    receipt = paired_launcher.run(task, plan, order, tmp_path / "work")
    assert len(receipt["updates"]) == count


def test_peer_rank_boundary_and_cost(tmp_path, monkeypatch):
    task = paired(tmp_path, 4)
    for rank in (0, 1):
        publish(tmp_path / f"rank_{rank}.json", {"rank": rank})
    fetched = []

    def peer_read(launcher, *args):
        assert args[:3] == ("peer", "--", "cat")
        rank = int(args[3].stem.split("_")[-1])
        fetched.append(rank)
        return json.dumps({"rank": rank})

    monkeypatch.setattr(paired_launcher, "invoke", peer_read)
    assert paired_launcher.rank_records(task, tmp_path) == [{"rank": i} for i in range(4)]
    assert fetched == [2, 3]
    source = tmp_path / "job/runs/01/input.yaml"
    publish(source, {})
    end = source.stat().st_mtime + 10
    monkeypatch.setattr(paired_launcher.time, "time", lambda: end)
    assert paired_launcher.device_seconds(tmp_path, 20, 4) == 40


def test_profile_indices(tmp_path):
    task = paired(tmp_path)
    plan = make_plan(task, check_layout(task, {}), {"recompute": "full"})
    folder = tmp_path / "profile"
    order = dict(kind="profile", run_id="R1", capture={"global_ranks": [0, 16], "steps": 2})
    for rank in (0, 16):
        publish(
            folder / f"traces/rank-{rank}/capture.json",
            dict(global_rank=rank, status="complete", captured_steps=2),
        )
        publish(
            folder / f"traces/rank-{rank}/export/kernel_details.csv",
            "Rank ID,Step Id,Name,Start Time(us),Duration(us)\n"
            f"{rank},1,MatMul,1000,3000\n"
            f"{rank},1,Reduce,2000,1000\n"
            f"{rank},1,MatMul,5000,1000\n"
            f"{rank},2,MatMul,7000,2000\n",
        )
    receipt = paired_launcher.collect_trace(task, plan, order, folder)
    assert "opportunities" not in receipt["trace"]
    profiles = receipt["trace"]["summary"]["profiles"]
    assert [p["rank"] for p in profiles] == [0, 16]
    assert all(p["step_ids_verified"] for p in profiles)
    step = profiles[1]["steps"][0]
    assert step["span_ms"] == 5 and step["busy_union_ms"] == 4 and step["gap_ms"] == 1
    assert step["hotspots"][0] == dict(name="MatMul", calls=2, sum_ms=4, first_line=2)
    events = [dict(id="operator", ms=1, after=[])]
    publish(folder / "evidence.json", dict(summary={}, events=events, opportunities=["suggestion"]))
    supplemented = paired_launcher.collect_trace(task, plan, order, folder)
    assert supplemented["trace"] == dict(summary=receipt["trace"]["summary"], events=events)
    publish(
        folder / "traces/rank-16/export/kernel_details.csv",
        "Rank ID,Step Id,Name,Start Time(us),Duration(us)\n0,1,MatMul,0,1000\n",
    )
    with pytest.raises(ValueError, match="rank mismatch"):
        paired_launcher.collect_trace(task, plan, order, folder)
    assert receipt["profiler"] and receipt["captured_ranks"] == [0, 16]
    order["capture"]["steps"] = 3
    with pytest.raises(ValueError, match="incomplete"):
        paired_launcher.collect_trace(task, plan, order, folder)


@pytest.mark.parametrize("labels", [("1", "1"), ("1", "3"), ("", "")])
def test_profile_step_coverage(tmp_path, labels):
    task = paired(tmp_path, 2)
    plan = make_plan(task, check_layout(task, {}))
    folder = tmp_path / "profile"
    order = dict(kind="profile", run_id="R1", capture={"global_ranks": [0], "steps": 2})
    source = folder / "traces/rank-0"
    publish(source / "capture.json", dict(global_rank=0, status="complete", captured_steps=2))
    publish(
        source / "kernel_details.csv",
        f"Step Id,Start Time(us),Duration(us)\n{labels[0]},10,2\n{labels[1]},20,2\n",
    )
    if labels[0]:
        with pytest.raises(ValueError, match="kernel steps"):
            paired_launcher.collect_trace(task, plan, order, folder)
    else:
        receipt = paired_launcher.collect_trace(task, plan, order, folder)
        profile = receipt["trace"]["summary"]["profiles"][0]
        assert not profile["step_ids_verified"] and profile["steps"][0]["step"] == "unassigned"


def test_profile_patch_checks_every_rank(tmp_path):
    task = paired(tmp_path, 2)
    base = tmp_path / "baseline"
    (base / "compute.py").write_text("value = 1\n")
    (base / "train_entry.py").write_text("import compute\nassert compute.value == 2\n")
    spec = freeze(
        dict(
            module="compute",
            source="compute.py",
            replace=[dict(before="value = 1", after="value = 2")],
            observation="test",
            extra_gib=[0, 0],
        ),
        base,
    )
    task["search"]["patches"] = {"change": spec}
    plan = make_plan(task, check_layout(task, {}), {"patch": "change"})
    order = dict(
        kind="profile",
        run_id="R1",
        timeout_s=60,
        capture={"global_ranks": [0], "steps": 1, "skip_steps": 1},
    )
    work = tmp_path / "job"
    receipt = paired_launcher.run(task, plan, order, work)
    assert receipt["trace"]["patch"]["loaded_sha256"] == [spec["patched_sha256"]] * 2
    peer = work / "rank_1.json"
    publish(peer, dict(read(peer), loaded_sha256="other"))
    with pytest.raises(ValueError, match="patch proof on rank 1"):
        paired_launcher.collect_trace(task, plan, order, work / "profile")
    (base / "train_entry.py").write_text("# never imports the declared patch\n")
    with pytest.raises(ValueError, match="launcher_exit"):
        paired_launcher.run(task, plan, dict(order, run_id="R2"), tmp_path / "missing")
    assert "patch not loaded" in (tmp_path / "missing/launch.log").read_text()


def test_loader_identity():
    rows = [dict(dp_rank=i, indices=[[i, i + 2]]) for i in range(2)]
    layout = dict(mbs=1, dense_dp=2, num_microbatches=2)
    sig = flagscale.sample_digest(rows, layout, 0)
    assert sig == flagscale.sample_digest(
        [dict(dp_rank=0, indices=[[0, 1, 2, 3]])], dict(mbs=4, dense_dp=1, num_microbatches=1), 0
    )
    with pytest.raises(ValueError, match="missing global"):
        flagscale.sample_digest(rows[:1], layout, 0)
