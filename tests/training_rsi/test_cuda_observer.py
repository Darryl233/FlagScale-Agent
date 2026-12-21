"""Exercise the standalone observer with a tiny CPU implementation of the training API."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from training_rsi.adapters import (
    cuda_observe as device,
    megatron,
    megatron_observe as observer,
    observe,
)


class Tensor:
    device = SimpleNamespace(type="cpu")

    def __init__(self, rows):
        self.data = np.array(rows)

    def detach(self):
        return self

    def numpy(self):
        return self.data


def test_collated_sample_identity():
    batch = dict(
        tokens=Tensor([[1, 2], [2, 3]]),
        labels=Tensor([[2, 3], [3, 4]]),
        position_ids=Tensor([[0, 1], [0, 1]]),
        loss_mask=Tensor([[1, 0], [1, 1]]),
    )
    a, b = observer.sample_rows(batch, 2)
    assert a["sample_id"] != b["sample_id"]
    assert [a["tokens"], b["tokens"]] == [1, 2]
    for field in batch:
        data = batch[field].data
        data[0, 0] ^= 1
        changed, unchanged = observer.sample_rows(batch, 2)
        assert unchanged == b
        assert (changed["sample_id"] != a["sample_id"]) == (field in ("tokens", "labels"))
        assert (changed["mask_id"] != a["mask_id"]) == (field in ("position_ids", "loss_mask"))
        data[0, 0] ^= 1
    with pytest.raises(RuntimeError, match="shape"):
        observer.sample_rows(batch, 3)
    with pytest.raises(RuntimeError, match="binary"):
        observer.sample_rows(dict(batch, loss_mask=Tensor([[0, 2], [1, 1]])), 2)
    batch["tokens"].device = SimpleNamespace(type="cuda")
    with pytest.raises(RuntimeError, match="CPU tokens"):
        observer.sample_rows(batch, 2)


def test_capture_validation():
    cfg = dict(count=4, warmup=1, capture=dict(global_ranks=[0, 7], skip_steps=2, steps=2))
    assert list(observer.capture_window(cfg, 7, 8)) == [2, 3]
    assert not observer.capture_window(cfg, 3, 8)
    for change in ({"skip_steps": 3}, {"skip_steps": 0}, {"global_ranks": [8]}, {"steps": 0}):
        with pytest.raises(RuntimeError):
            observer.capture_window(dict(cfg, capture=dict(cfg["capture"], **change)), 0, 8)
    with pytest.raises(RuntimeError, match="no CUDA"):
        device.hotspots([SimpleNamespace(device_type="DeviceType.CPU")])
    with pytest.raises(RuntimeError, match="UUID"):
        device.gpu_uuid(SimpleNamespace())


@pytest.fixture
def job(tmp_path):
    tree = tmp_path / "FlagScale"
    task = dict(
        hardware=dict(
            type="cuda",
            model="NVIDIA H200",
            bf16_peak_tflops_per_device=990.0,
            require_nvlink=True,
            require_rdma=True,
        ),
        framework=dict(
            type="megatron", root=str(tree), entry_module="flagscale.train.megatron.train_text"
        ),
    )
    # Use exactly the sources the execution adapter will deploy.
    for name, source in megatron.deployment(task)["files"].items():
        (tmp_path / name).write_text(source)
    for name in (
        "flagscale/train/megatron",
        "megatron/training",
        "torch/utils/data/_utils",
    ):
        current = tree
        for part in name.split("/"):
            current /= part
            current.mkdir(parents=True)
            (current / "__init__.py").touch()
    (tree / "device_observe.py").write_text("raise RuntimeError('shadowed device probe')")
    (tree / "torch/__init__.py").write_text(
        """
from contextlib import nullcontext
from types import SimpleNamespace as NS
__version__ = "stub"
class dtype: pass
uint8 = dtype()
class cuda:
    def current_device(): return 3
    def get_device_properties(ordinal):
        return NS(total_memory=80*2**30, uuid=bytes(range(16)))
    def synchronize(): pass
    def max_memory_allocated(): return 3*2**30
    def max_memory_reserved(): return 5*2**30
class profiler:
    ProfilerActivity = NS(CUDA="CUDA")
    def profile(activities):
        assert activities == ["CUDA"]
        cpu = NS(device_type="DeviceType.CPU", name="host", device_time_total=9000)
        gpu = NS(device_type="DeviceType.CUDA", name="kernel", device_time_total=1100)
        return nullcontext(NS(events=lambda: [cpu, gpu, gpu]))
"""
    )
    (tree / "torch/distributed.py").write_text(
        "def get_rank(): return 3\ndef get_world_size(): return 32\ndef barrier(): pass\n"
    )
    (tree / "torch/utils/data/_utils/fetch.py").write_text(
        """
from types import SimpleNamespace
import numpy as np
class Sample:
    device = SimpleNamespace(type="cpu")
    def __init__(self, values):
        self.data = np.array([values], dtype=np.int64)
        self.shape, self.dtype = self.data.shape, self.data.dtype
    def detach(self): return self
    def contiguous(self): return self
    def view(self, *args): return self
    def split(self, *args): return [self]
    def cpu(self): return self
    def numpy(self): return self.data
class _MapDatasetFetcher:
    def fetch(self, ids):
        i = ids[0]
        return dict(tokens=Sample([i,i+1]), labels=Sample([i+1,i+2]),
                    position_ids=Sample([0,1]),loss_mask=Sample([1,0]))
"""
    )
    (tree / "megatron/core.py").write_text(
        "class parallel_state:\n    def get_data_parallel_rank(): return 1\n"
    )
    (tree / "megatron/training/__init__.py").write_text(
        """
import os
from enum import Enum
from types import SimpleNamespace
class Backend(Enum): fused = 1
args = SimpleNamespace(num_workers=int(os.environ.get("TEST_WORKERS", 0)), train_iters=3,
                       consumed_train_samples=0, seq_length=2, attention_backend=Backend.fused)
def get_args(): return args
class HFTokenizerFS:
    vocab_size, pad, eod = 32, 0, 2
def get_tokenizer(): return HFTokenizerFS()
"""
    )
    (tree / "megatron/training/training.py").write_text(
        """
from . import get_args
from torch.utils.data._utils.fetch import _MapDatasetFetcher, Sample
class Model:
    def named_parameters(self): return [("x", Sample([3,4]))]
def train_step(i):
    assert _MapDatasetFetcher().fetch([i])["tokens"].numpy()[0,0] == i
    return i
def train(model):
    for i in range(get_args().train_iters):
        assert train_step(i) == i
        get_args().consumed_train_samples += 32
"""
    )
    folder = tree / "flagscale/train/megatron"
    (folder / "layer.py").write_text("value=1\n")
    entry = folder / "train_text.py"
    entry.write_text(
        """
import sys
from .layer import value
from megatron.training.training import train, Model
assert sys.argv[1:] == ["--test-arg"]
assert __name__ == "__main__"
train([Model()])
"""
    )
    return dict(
        entrypoint=megatron.entrypoint(task),
        entry_sha256=observe.file_hash(entry),
        framework_root=task["framework"]["root"],
        entry_module=task["framework"]["entry_module"],
        warmup=1,
        count=3,
        fields=["attention_backend", "seq_length"],
        env={"OMP_NUM_THREADS": "4"},
    )


def launch(folder, job, *, workers=0):
    (folder / "control.json").write_text(json.dumps(job))
    node = folder / "node0"
    node.mkdir(exist_ok=True)
    return subprocess.run(
        [sys.executable, "-B", str(folder / "training_entry.py"), "--test-arg"],
        cwd=node,
        env=dict(OMP_NUM_THREADS="4", TEST_WORKERS=str(workers), PYTHONPATH=job["framework_root"]),
        capture_output=True,
        text=True,
        timeout=20,
    )


@pytest.mark.parametrize("rank", [None, 0, 3])
def test_standalone_training_and_capture(tmp_path, job, rank):
    entry = Path(job["entrypoint"])
    if rank is not None:
        job["capture"] = dict(global_ranks=[rank], skip_steps=1, steps=2)
    variant = tmp_path / "variant.py"
    variant.write_text("value=2\n")
    job["patch"] = dict(
        module="flagscale.train.megatron.layer",
        original_sha256=observe.file_hash(entry.with_name("layer.py")),
        patched_sha256=observe.file_hash(variant),
    )
    result = launch(tmp_path, job)
    assert result.returncode == 0, result.stderr
    rec = json.loads((tmp_path / "rank_3.json").read_text())
    assert rec["device"] == 3 and rec["world"] == 32 and rec["dp_rank"] == 1
    assert rec["uuid"] == "GPU-00010203-0405-0607-0809-0a0b0c0d0e0f"
    assert rec["loaded_sha256"] == job["patch"]["patched_sha256"]
    assert rec["source"][str(entry)] == observe.file_hash(entry)
    assert rec["tokenizer_id"] and rec["initial"] and rec["tokenizer"]["vocab_size"] == 32
    assert rec["effective"] == dict(seq_length=2, attention_backend="fused")
    assert rec["env"] == job["env"]
    assert rec["consumed"] == [0, 32, 64]
    assert [x[0]["tokens"] for x in rec["batches"]] == [1, 1, 1]
    assert len({x[0]["sample_id"] for x in rec["batches"]}) == 3
    assert rec["elapsed_ms"] > 0
    assert [rec[k] for k in ("capacity_gib", "peak_gib", "reserved_gib")] == [80, 3, 5]
    assert rec["profiler"] is (rank == 3)
    if rank == 3:
        assert rec["profile"] == dict(
            rank=3,
            steps=[
                dict(step=i, hotspots=[dict(name="kernel", sum_ms=2.2, calls=2)]) for i in (2, 3)
            ],
        )
    else:
        assert "profile" not in rec


def test_reject_nonzero_workers_without_receipt(tmp_path, job):
    result = launch(tmp_path, job, workers=1)
    assert result.returncode and "num_workers=0" in result.stderr
    assert not list(tmp_path.glob("rank_*.json"))


def test_missing_training_hook_does_not_publish(tmp_path, job):
    Path(job["entrypoint"]).write_text("pass\n")
    job["entry_sha256"] = observe.file_hash(job["entrypoint"])
    result = launch(tmp_path, job)
    assert result.returncode and "train() not reached" in result.stderr
    assert not list(tmp_path.glob("rank_*.json"))


@pytest.mark.parametrize("bad", ["entry", "symlink", "module", "patch", "root"])
def test_only_designated_module_under_framework_root(tmp_path, job, bad):
    entry = Path(job["entrypoint"])
    old = tmp_path / "another.py"
    old.write_text("raise RuntimeError('executed unapproved training code')")
    if bad == "entry":
        job["entrypoint"] = str(old)
    elif bad == "symlink":
        entry.unlink()
        entry.symlink_to(old)
    elif bad == "module":
        job["entry_module"] = "other.train"
    elif bad == "patch":
        job["patch"] = {"module": job["entry_module"]}
    else:
        job["framework_root"] = str(tmp_path)
    with pytest.raises(RuntimeError, match="entry|module"):
        observer.training_entry(job)


def test_changed_entry_is_rejected_before_import(tmp_path, job):
    Path(job["entrypoint"]).write_text("raise AssertionError('unexpected import')\n")
    result = launch(tmp_path, job)
    assert result.returncode and "entrypoint digest mismatch" in result.stderr
    assert "unexpected import" not in result.stderr
    assert not list(tmp_path.glob("rank_*.json"))


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("original", "wrong base version"),
        ("variant", "bad overlay digest"),
        ("missing", "patch not loaded"),
        ("changed", "loaded patch changed"),
    ],
)
def test_only_measured_patch_is_accepted(tmp_path, job, failure, message):
    entry = Path(job["entrypoint"])
    original = entry.with_name("layer.py")
    variant = tmp_path / "variant.py"
    variant.write_text("value=2\n")
    job["patch"] = dict(
        module="flagscale.train.megatron.layer",
        original_sha256=observe.file_hash(original),
        patched_sha256=observe.file_hash(variant),
    )
    if failure == "original":
        original.write_text("value=0\n")
    elif failure == "variant":
        variant.write_text("value=3\n")
    elif failure == "missing":
        job["patch"]["module"] = "flagscale.train.megatron.unused"
    elif failure == "changed":
        entry.write_text(
            entry.read_text().replace(
                "train([Model()])",
                "from pathlib import Path\nfrom . import layer\nPath(layer.__file__).write_text('value=4')\ntrain([Model()])",
            )
        )
        job["entry_sha256"] = observe.file_hash(entry)
    result = launch(tmp_path, job)
    assert result.returncode and message in result.stderr
    assert not list(tmp_path.glob("rank_*.json"))


def test_no_general_environment_access(tmp_path, job):
    job["env"] = {"PATH": "/opt/bin"}
    result = launch(tmp_path, job)
    assert result.returncode and "unsupported environment field" in result.stderr
    assert not list(tmp_path.glob("rank_*.json"))
