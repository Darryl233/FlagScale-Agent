"""Synthetic multi-node Megatron transcripts. No hardware, SSH, or training imports."""

from __future__ import annotations

import subprocess
import sys
from copy import deepcopy
from hashlib import sha256
from pathlib import Path, PurePosixPath
from uuid import UUID

import pytest
from training_rsi import layouts, verify
from training_rsi.adapters import megatron as training
from training_rsi.state import digest

INPUTS = "/fixtures/inputs"
RUN = PurePosixPath("/fixtures/work/test")


def build(kind="screen_reference", recompute="full", *, world=32, width=8, dense=False):
    task = dict(
        schema_version=2,
        workload_id="workload",
        hardware=dict(
            type="cuda",
            model="NVIDIA H200",
            bf16_peak_tflops_per_device=990.0,
            require_nvlink=True,
            require_rdma=True,
        ),
        cluster=dict(
            world_size=world,
            devices_per_node=width,
            hosts=[f"192.0.2.{i}" for i in range(1, world // width + 1)],
            capacity_gib=[141] * world,
        ),
        framework=dict(
            type="megatron",
            root="/opt/FlagScale",
            entry_module="flagscale.train.megatron.train_text",
        ),
        execution=dict(
            type="ssh_docker",
            inputs_dir=INPUTS,
            work_dir="/fixtures/work",
            python="/opt/env/bin/python",
            image_id="sha256:" + "a" * 64,
            container="fixture",
        ),
        model=dict(
            precision="bf16",
            enable_vision=False,
            add_bias_linear=False,
            attention_softmax_in_fp32=True,
            seq_length=32768,
            hidden_size=2048,
            num_layers=40,
            num_experts=256,
            num_attention_heads=16,
            vocab_size=248320,
        ),
        data=dict(
            manifest="blend.json",
            min_sources=2,
            tokenizer_type="HFTokenizerFS",
            reset_attention_mask=True,
            reset_position_ids=True,
            create_attention_mask_in_dataloader=False,
        ),
        initial_state=dict(mode="init", seed=233),
        update=dict(
            global_batch_size=256,
            optimizer="adam",
            lr=1e-5,
            calculate_per_token_loss=True,
            accumulate_allreduce_grads_in_fp32=True,
            gradient_accumulation_fusion=False,
        ),
        measurement=dict(
            warmup_updates=70, timed_updates=30, screen=dict(warmup_updates=1, timed_updates=2)
        ),
        numerics=dict(checks=[dict(metric="loss", atol=0.001, rtol=0.001)]),
    )
    if dense:
        task["model"] = dict(
            precision="bf16",
            seq_length=32768,
            num_layers=4,
            hidden_size=64,
            num_attention_heads=2,
            ffn_hidden_size=128,
            add_bias_linear=True,
        )
        task["data"] = dict(manifest="tokens.json", tokenizer_type="HFTokenizerFS")
        task["update"] = dict(global_batch_size=256, optimizer="sgd", lr=1e-3)
        task["framework"].update(
            root="/srv/flag", entry_module="flagscale.train.megatron.train_dense"
        )
    layout = layouts.check_layout(task, dict(tp=2, pp=1, cp=1, ep=1 if dense else 4, etp=2, mbs=2))
    edits = dict(
        sequence_parallel=True,
        recompute=recompute,
        cross_entropy_loss_fusion=True,
        NCCL_IB_HCA="mlx5_100,mlx5_101",
    )
    plan = layouts.make_plan(task, layout, edits)
    inventory = dict(
        sources=[dict(prefix="a/data", weight=0.4), dict(prefix="b/text", weight=0.6)],
        tokenizer="tokenizer",
        entry=sha256(b"trusted training entry").hexdigest(),
        files={"tokenizer.json": "tokenizer-file"},
    )
    if dense:
        inventory["sources"] = [dict(prefix="single/data", weight=1)]
    group = dict(
        devices=[f"GPU-{UUID(int=r)}" for r in range(world)],
        nodes=list(task["cluster"]["hosts"]),
        inventory=inventory,
    )
    window = (
        dict(warmup_updates=70, timed_updates=30)
        if kind == "reference"
        else dict(warmup_updates=1, timed_updates=2)
    )
    order = dict(run_id=f"test-{kind}", kind=kind, devices=group["devices"], measurement=window)
    if kind == "profile":
        order["capture"] = dict(global_ranks=list(range(0, world, width)), skip_steps=1, steps=2)
    return task, plan, order, group


def test_execution_options_and_immutable_workload():
    task, plan, order, group = build()
    before = deepcopy((task, plan, order, group))
    spec = training.command(task, plan, order, group["inventory"], RUN)
    assert before == (task, plan, order, group)
    args = spec["args"]
    for flag, expected in {
        "--seq-length": "32768",
        "--global-batch-size": "256",
        "--micro-batch-size": "2",
        "--expert-model-parallel-size": "4",
        "--tensor-model-parallel-size": "2",
        "--train-iters": "3",
        "--tokenizer-type": "HFTokenizerFS",
        "--tokenizer-path": f"{INPUTS}/tokenizer",
        "--seed": "233",
        "--cross-entropy-fusion-impl": "native",
        "--recompute-method": "uniform",
        "--recompute-num-layers": "1",
    }.items():
        assert args.count(flag) == 1 and args[args.index(flag) + 1] == expected
    assert {
        "--bf16",
        "--disable-bias-linear",
        "--no-gradient-accumulation-fusion",
        "--no-enable-vision",
        "--no-create-attention-mask-in-dataloader",
        "--reset-attention-mask",
        "--reset-position-ids",
        "--calculate-per-token-loss",
        "--accumulate-allreduce-grads-in-fp32",
    } <= set(args)
    assert not {"--profile", "--load", "--mock-data", "--NCCL-IB-HCA"} & set(args)
    assert args[args.index("--data-path") + 1 :][:4] == [
        "0.4",
        f"{INPUTS}/a/data",
        "0.6",
        f"{INPUTS}/b/text",
    ]
    assert spec["env"] == {"NCCL_IB_HCA": "mlx5_100,mlx5_101"}
    assert spec["expected"]["data_path"] == args[args.index("--data-path") + 1 :]
    assert spec["expected"]["mock_data"] is False
    assert spec["expected"]["add_bias_linear"] is False
    assert spec["control"]["entrypoint"] == "/opt/FlagScale/flagscale/train/megatron/train_text.py"
    assert spec["control"]["entry_sha256"] == group["inventory"]["entry"]
    plan["layout"]["mbs"] = 1
    with pytest.raises(ValueError, match="plan changed"):
        training.command(task, plan, order, group["inventory"], RUN)
    plan["layout"]["mbs"] = 2
    plan["config"]["train"]["model"]["seed"] = 1
    with pytest.raises(ValueError, match="plan changed"):
        training.command(task, plan, order, group["inventory"], RUN)


def test_deployment_has_only_bundled_observers_and_frozen_inputs():
    task, _, _, _ = build()
    bundle = training.deployment(task)
    root = task["framework"]["root"]
    assert bundle["pythonpath"] == f"{root}:{root}/flagscale/train:{root}/flagscale/train/megatron"
    assert bundle["log_marker"] == "elapsed time per iteration"
    adapters = Path(training.__file__).parent
    packaged = {
        "training_entry.py": "megatron_observe.py",
        "device_observe.py": "cuda_observe.py",
        "observe.py": "observe.py",
    }
    assert set(bundle["files"]) == set(packaged)
    for target, source in packaged.items():
        assert (
            sha256(bundle["files"][target].encode()).digest()
            == sha256((adapters / source).read_bytes()).digest()
        )
    assert training.input_probe(task) == (adapters / "megatron_inputs.py").read_text()
    assert training.input_fields(task) == dict(
        inputs=INPUTS,
        manifest=task["data"]["manifest"],
        model=task["model"],
        framework_root=root,
        entrypoint=training.entrypoint(task),
        min_sources=2,
    )
    task["execution"]["container"] = "other"
    task["hardware"]["model"] = "NVIDIA synthetic"
    assert training.deployment(task) == bundle


def test_recovering_in_new_interpreter_rebuilds_identical_launch_spec():
    # Submission and receipt validation can be separated by a Mac restart.
    code = """
import runpy, sys
sys.path.insert(0, sys.argv[1])
m = runpy.run_path(sys.argv[2])
task, plan, order, group = m['build']()
edits = dict(plan['edits'], moe_permute_fusion=True, attention_backend='flash', moe_grouped_gemm=True)
plan = m['layouts'].make_plan(task, plan['layout'], edits)
spec = m['training'].command(task, plan, order, group['inventory'], m['RUN'])
print(m['digest'](spec))
"""
    scripts = PurePosixPath(training.__file__).parents[2]
    cmd = [sys.executable, "-B", "-c", code, str(scripts), __file__]
    hashes = [
        subprocess.check_output(cmd, env={"PYTHONHASHSEED": seed}, text=True, timeout=30)
        for seed in ("1", "2")
    ]
    assert hashes[0] == hashes[1]


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("framework", "type", "arbitrary.module"),
        ("framework", "root", "relative"),
        ("framework", "root", "/root/../old"),
        ("framework", "root", "/opt/flag:/old"),
        ("framework", "entry_module", "flagscale.train.megatron.training"),
        ("framework", "entry_module", "flagscale.train.megatron.train_text.py"),
        ("framework", "entry_module", "flagscale.train.megatron.train_text;id"),
        ("framework", "entry_module", "external.train"),
        ("model", "num_layers", True),
        ("model", "num_layers", "--load"),
        ("model", "add_bias_linear", 1),
        ("model", "enable_vision", True),
        ("model", "tensor_model_parallel_size", 1),
        ("model", "precision", "fp16"),
        ("model", "mrope_section", [1, 2, "--load"]),
        ("model", "position_embedding_type", "rope --load /old"),
        ("update", "lr", "1e-4 --save"),
        ("update", "optimizer", "adam --load"),
        ("update", "load", "/history"),
        ("data", "tokenizer_path", "/history"),
        ("data", "tokenizer_type", "../custom"),
        ("data", "manifest", "../old.json"),
        ("data", "min_sources", 0),
    ],
)
def test_reject_untrusted_workload_at_launch(section, key, value):
    task, plan, order, group = build()
    task[section][key] = value
    with pytest.raises(ValueError):
        training.validate_workload(task)
    with pytest.raises(ValueError):
        training.command(task, plan, order, group["inventory"], RUN)


def test_fixed_entry_cannot_be_patched():
    task, plan, order, group = build()
    task["search"] = dict(
        patches=dict(test=dict(module=task["framework"]["entry_module"], patched_sha256="bad"))
    )
    plan = layouts.make_plan(task, plan["layout"], dict(plan["edits"], patch="test"))
    with pytest.raises(ValueError, match="fixed training entry"):
        training.command(task, plan, order, group["inventory"], RUN)


@pytest.mark.parametrize("mode", ["none", "selective"])
def test_no_incompatible_recompute_flags(mode):
    task, plan, order, group = build(recompute=mode)
    spec = training.command(task, plan, order, group["inventory"], RUN)
    args = spec["args"]
    assert "--recompute-method" not in args and "--recompute-num-layers" not in args
    assert ("--recompute-granularity" in args) == (mode == "selective")


@pytest.mark.parametrize(
    "bad", ["single", "duplicate", "absolute", "traversal", "zero", "nan", "fragment"]
)
def test_blend_rejected_before_launch(bad):
    task, plan, order, group = build()
    inventory = group["inventory"]
    sources = inventory["sources"]
    if bad == "single":
        sources.pop()
    elif bad == "duplicate":
        sources[1]["prefix"] = sources[0]["prefix"]
    elif bad == "absolute":
        inventory["tokenizer"] = "/tmp/tokenizer"
    elif bad == "traversal":
        sources[0]["prefix"] = "text/../../history"
    elif bad == "fragment":
        sources[0]["prefix"] = "data/part --load old"
    else:
        sources[1]["weight"] = 0 if bad == "zero" else float("nan")
    with pytest.raises(ValueError):
        training.command(task, plan, order, inventory, RUN)


def sample(index):
    return dict(sample_id=f"sample-{index}", mask_id=f"mask-{index}", tokens=32768 - index % 5)


def transcript(kind="screen_reference", *, world=32, width=8, dense=False, patch=False):
    task, plan, order, group = build(kind, world=world, width=width, dense=dense)
    if patch:
        task["search"] = dict(
            patches=dict(
                variant=dict(
                    module="flagscale.train.megatron.layer",
                    original_sha256=sha256(b"old").hexdigest(),
                    patched_sha256=sha256(b"new").hexdigest(),
                )
            )
        )
        plan = layouts.make_plan(task, plan["layout"], dict(plan["edits"], patch="variant"))
    spec = training.command(task, plan, order, group["inventory"], RUN)
    steps = 100 if kind == "reference" else 3
    records = []
    for rank in range(world):
        # Two TP replicas for each DP shard at microbatch size two.
        dp = rank // 2
        batches = [
            [
                sample(step * 256 + micro * world + dp * 2 + offset)
                for micro in range(256 // world)
                for offset in range(2)
            ]
            for step in range(steps)
        ]
        capture = rank in order.get("capture", {}).get("global_ranks", [])
        record = dict(
            rank=rank,
            world=world,
            dp_rank=dp,
            host=group["nodes"][rank // width],
            device=rank % width,
            uuid=group["devices"][rank],
            source={training.entrypoint(task): group["inventory"]["entry"]},
            tokenizer={"implementation": "HFTokenizerFS", "vocab_size": 248320, "eod": 248044},
            tokenizer_id="tokenizer-id",
            initial=f"initial-{rank}",
            framework="torch",
            env=dict(NCCL_IB_HCA="mlx5_100,mlx5_101"),
            effective=deepcopy(spec["expected"]),
            consumed=list(range(0, 256 * steps, 256)),
            batches=batches,
            profiler=capture,
            peak_gib=40 + rank / 10,
            reserved_gib=50 + rank / 10,
            capacity_gib=140.6,
            elapsed_ms=order["measurement"]["timed_updates"] * 1000 + rank,
        )
        if patch:
            record["loaded_sha256"] = spec["control"]["patch"]["patched_sha256"]
        if capture:
            record["profile"] = dict(
                rank=rank,
                steps=[
                    dict(step=i, hotspots=[dict(name="test-kernel", calls=2, sum_ms=15.0)])
                    for i in (2, 3)
                ],
            )
        records.append(record)
    results = [
        dict(
            host=group["nodes"][i],
            node=i,
            code=0,
            lines=[],
            records=records[width * i : width * (i + 1)][::-1],
        )
        for i in range(world // width)
    ]
    results[-1]["lines"] = [
        f"[worker] iteration {i:6} /  {steps} | consumed samples: {256 * i} | "
        f"elapsed time per iteration (ms): {9000 if i == 1 else 1000}.0 | "
        "throughput per GPU (TFLOP/s/GPU): 112.7 | global batch size: 256 | "
        f"lm loss: {12 - i / 100:.6E} | number of skipped iterations: 0 | "
        "number of nan iterations: 0 |"
        for i in range(1, steps + 1)
    ]
    return task, plan, order, group, spec, results


def test_full_window_receipt_from_four_nodes():
    args = transcript("reference")
    task, plan, order, group, spec, _ = args
    assert spec["control"]["warmup"] == 70 and spec["control"]["count"] == 100
    receipt = training.normalize(*args)
    assert receipt["devices"] == group["devices"]
    assert receipt["peak_gib"] == [40 + i / 10 for i in range(32)]
    assert receipt["window"] == dict(start=71, count=30, elapsed_ms=30031, drained=True)
    assert len(receipt["updates"]) == 100
    row = receipt["updates"][-1]
    last = [sample(i) for i in range(99 * 256, 100 * 256)]
    for key in ("sample_id", "mask_id"):
        assert row[key] == digest([s[key] for s in last])
    assert row["tokens"] == sum(s["tokens"] for s in last)
    assert row["loss"] == 11 and row["tflops_per_gpu"] == 112.7
    measured = verify.validate_run(task, plan, order, receipt)
    assert measured["mean_ms"] == pytest.approx(30031 / 30)
    assert measured["mfu_pct"] == pytest.approx(
        112.7 / task["hardware"]["bf16_peak_tflops_per_device"] * 100
    )
    tokens = sum(32768 - i % 5 for i in range(70 * 256, 100 * 256))
    assert measured["tokens_s"] == pytest.approx(tokens * 1000 / 30031)


def test_dense_single_source_two_nodes_two_devices_each():
    args = transcript(world=4, width=2, dense=True)
    task, plan, order, group, spec, results = args
    assert spec["control"]["entrypoint"] == "/srv/flag/flagscale/train/megatron/train_dense.py"
    assert spec["control"]["entry_module"] == task["framework"]["entry_module"]
    assert spec["expected"]["data_path"] == ["1", INPUTS + "/single/data"]
    assert spec["expected"]["add_bias_linear"] is True
    assert "--ffn-hidden-size" in spec["args"]
    assert not {
        "--num-experts",
        "--no-enable-vision",
        "--disable-bias-linear",
        "--reset-position-ids",
        "--no-gradient-accumulation-fusion",
    } & set(spec["args"])
    receipt = training.normalize(*args)
    assert len(receipt["devices"]) == 4 and len(receipt["updates"]) == 3
    assert receipt["updates"][0]["sample_id"] == digest(
        [sample(i)["sample_id"] for i in range(256)]
    )
    task["cluster"]["devices_per_node"] = 3
    with pytest.raises(ValueError, match="topology"):
        training.normalize(*args)


def test_profile_has_no_timing_result_and_needs_each_requested_rank():
    ref = training.normalize(*transcript())
    args = transcript("profile")
    task, plan, order, _, spec, results = args
    assert spec["control"]["capture"] == order["capture"]
    profile = training.normalize(*args)
    assert "window" not in profile
    assert profile["captured_ranks"] == [0, 8, 16, 24]
    measured = verify.validate_run(task, plan, order, profile, ref)
    assert measured["trace"] == profile["trace"] and "mean_ms" not in measured
    results[-1]["records"][-1].pop("profile")
    with pytest.raises(ValueError):
        verify.validate_run(task, plan, order, training.normalize(*args), ref)


def test_profile_from_a_different_rank_is_not_accepted():
    args = transcript("profile")
    results = args[-1]
    first, second = (node["records"][-1] for node in results[:2])
    first["profile"], second["profile"] = second["profile"], first["profile"]
    with pytest.raises(ValueError, match="misattributed"):
        training.normalize(*args)


def test_entry_sha_is_pinned_at_launch_and_collection():
    args = transcript()
    task, plan, order, group, spec, _ = args
    spec["control"]["entry_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="launch entry mismatch"):
        training.normalize(*args)
    group["inventory"].pop("entry")
    with pytest.raises(ValueError, match="SHA-256"):
        training.command(task, plan, order, group["inventory"], RUN)


def test_every_rank_must_apply_exact_frozen_patch():
    args = transcript(patch=True)
    assert training.normalize(*args)["edits"]["patch"] == "variant"
    args[-1][-1]["records"][0]["loaded_sha256"] = sha256(b"old").hexdigest()
    with pytest.raises(ValueError, match="patch not applied"):
        training.normalize(*args)


def test_environment_identity_ignores_reproduction_session_but_pins_image():
    args = transcript()
    task, _, _, group, _, _ = args
    expected = training.normalize(*args)["environment"]
    task["cluster"]["reproduce_nodes"] = group["nodes"]
    task["execution"]["origin_id"] = "independent"
    assert training.normalize(*args)["environment"] == expected
    task["execution"]["image_id"] = "sha256:" + "b" * 64
    assert training.normalize(*args)["environment"] != expected


@pytest.mark.parametrize(
    "failure",
    [
        "node",
        "rank",
        "wrong_host",
        "data_path",
        "uuid",
        "device",
        "tokenizer",
        "entry",
        "consumed",
        "effective",
        "env",
        "profiler",
        "replica",
        "missing_dp",
        "missing_mask",
        "skipped",
        "nan",
        "incomplete",
        "logged_batch",
        "nonfinite_loss",
        "duplicate",
    ],
)
def test_invalid_evidence_is_not_measurement(failure):
    args = transcript()
    task, plan, order, _, _, results = args
    rank = results[-1]["records"][0]
    lines = results[-1]["lines"]
    if failure == "node":
        results[1]["code"] = 1
    elif failure == "rank":
        rank["rank"] = 0
    elif failure == "wrong_host":
        results[1]["records"], results[2]["records"] = results[2]["records"], results[1]["records"]
    elif failure == "data_path":
        rank["effective"]["data_path"][0] = "0.5"
    elif failure == "uuid":
        rank["uuid"] = "GPU-different"
    elif failure == "device":
        rank["device"] = 0
    elif failure == "tokenizer":
        rank["tokenizer_id"] = "other"
    elif failure == "entry":
        rank["source"][training.entrypoint(task)] = "other"
    elif failure == "consumed":
        rank["consumed"][1] = 0
    elif failure == "effective":
        rank["effective"]["global_batch_size"] = 32
    elif failure == "env":
        rank["env"] = {}
    elif failure == "profiler":
        rank["profiler"] = True
    elif failure == "replica":
        rank["batches"][0][0]["tokens"] -= 1
    elif failure == "missing_dp":
        for r in results[-1]["records"][:2]:
            r["batches"][1] = []
    elif failure == "missing_mask":
        for r in results[-1]["records"][:2]:
            r["batches"][1][0]["mask_id"] = ""
    elif failure in ("skipped", "nan"):
        lines[1] = lines[1].replace(f"{failure} iterations: 0", f"{failure} iterations: 1")
    elif failure == "incomplete":
        lines[1] = lines[1].split("lm loss")[0]
    elif failure == "logged_batch":
        lines[1] = lines[1].replace("global batch size: 256", "global batch size: 32")
    elif failure == "nonfinite_loss":
        lines[1] = lines[1].replace("1.198000E+01", "1e999")
    else:
        lines[1] = lines[0]
    with pytest.raises(ValueError):
        verify.validate_run(task, plan, order, training.normalize(*args))
