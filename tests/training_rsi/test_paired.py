"""No device or network access. Simulate the external two-container CLI boundary."""

import time
from pathlib import Path

import pytest
import yaml
from training_rsi.adapters import ascend_pair
from training_rsi.layouts import check_layout, make_plan
from training_rsi.runner import ExperimentWorker
from training_rsi.state import State, publish, read
from training_rsi.task import load_task

LAUNCHER = """import sys,json,base64,hashlib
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
assert count==(int(option('--iters')) if mode=='bench' else 3)
assert Path(cfg['experiment']['task']['entrypoint']).is_file()
job=Path(option('--work-dir'))/'runs'/'fake'
job.mkdir(parents=True)
(job/'input.yaml').write_text(path.read_text())
for rank in range(32):
    params={**cfg['train']['system'],**cfg['train']['model'],'recompute_granularity':None,'bf16':True,'fp16':False}
    indices=[[rank+i*32] for i in range(count)]
    row=dict(rank=rank,host='node'+str(rank//16),device=rank%16,dp_rank=rank,world=32,
             initial='initial',source='entry',framework='torch',effective=params,
             peak_gib=20,capacity_gib=32,reserved_gib=21,indices=indices,profiler=False,
             consumed=[i*32 for i in range(count)],elapsed_ms=100*(count-warmup))
    (path.parent/f'rank_{rank}.json').write_text(json.dumps(row))
result=dict(status='passed',worker_count=32,updates=[{'iteration':i+1,'step_ms':90,'loss':2} for i in range(count)])
(job/'validation.json').write_text(json.dumps(result))
"""


def paired(tmp_path):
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
    task = yaml.safe_load(
        (
            Path(__file__).parents[2] / "flagscale_agent/skills/training-rsi/examples/task.yaml"
        ).read_text()
    )
    task.pop("replay")
    task["cluster"] = dict(
        backend="ascend_pair", launcher=launcher.name, world_size=32, capacity_gib=32
    )
    task["update"]["global_batch_size"] = 32
    publish(tmp_path / "spec.yaml", task)
    return load_task(tmp_path / "spec.yaml")


def test_supervised_launcher(tmp_path):
    task = paired(tmp_path)
    assert ascend_pair.discover(task)["peer"] == "other"
    state = State(tmp_path / "live", task)
    state.put("refs", "start", time.time())
    worker = ExperimentWorker(state)
    plan = make_plan(task, check_layout(task, {}))
    ref = worker.execute(plan, "screen", "reference")
    assert ref["valid"], ref
    assert ref["mean_ms"] == 100
    assert ref["peak_gib"] == [20] * 32
    assert ref["device_seconds"] > 0
    work = state.root / "runs" / ref["run_id"]
    assert read(work / "receipt.json")["updates"][0]["step_ms"] == 90
    assert worker.execute(plan, "screen", "reference") == ref
    records = [read(work / f"rank_{i}.json") for i in range(32)]
    records[19]["effective"]["global_batch_size"] = 1
    with pytest.raises(ValueError, match="rank 19"):
        ascend_pair.normalize(
            task,
            plan,
            state.get("orders", ref["run_id"]),
            records,
            read(work / "job/runs/fake/validation.json"),
        )
    state.close()


def test_profile_indices(tmp_path):
    task = paired(tmp_path)
    plan = make_plan(task, check_layout(task, {}))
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
    receipt = ascend_pair.collect_trace(task, plan, order, folder)
    profiles = receipt["trace"]["summary"]["profiles"]
    assert [p["rank"] for p in profiles] == [0, 16]
    step = profiles[1]["steps"][0]
    assert step["span_ms"] == 5 and step["busy_union_ms"] == 4 and step["gap_ms"] == 1
    assert step["hotspots"][0] == dict(name="MatMul", calls=2, sum_ms=4, first_line=2)
    publish(
        folder / "traces/rank-16/export/kernel_details.csv",
        "Rank ID,Step Id,Name,Start Time(us),Duration(us)\n0,1,MatMul,0,1000\n",
    )
    with pytest.raises(ValueError, match="rank mismatch"):
        ascend_pair.collect_trace(task, plan, order, folder)
    assert receipt["profiler"] and receipt["captured_ranks"] == [0, 16]
    order["capture"]["steps"] = 3
    with pytest.raises(ValueError, match="incomplete"):
        ascend_pair.collect_trace(task, plan, order, folder)


def test_loader_identity():
    rows = [dict(dp_rank=i, indices=[[i, i + 2]]) for i in range(2)]
    layout = dict(mbs=1, dense_dp=2, num_microbatches=2)
    sig = ascend_pair.sample_digest(rows, layout, 0)
    assert sig == ascend_pair.sample_digest(
        [dict(dp_rank=0, indices=[[0, 1, 2, 3]])], dict(mbs=4, dense_dp=1, num_microbatches=1), 0
    )
    with pytest.raises(ValueError, match="missing global"):
        ascend_pair.sample_digest(rows[:1], layout, 0)
