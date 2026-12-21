"""Standalone Megatron entry wrapper deployed to both training nodes.

Imports torch only after the original entrypoint has installed its patches.
All heavyweight checksums are computed outside the measurement window.
"""

import base64
import functools
import hashlib
import importlib.machinery
import importlib.util
import json
import os
import runpy
import socket
import sys
import time
from pathlib import Path


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as src:
        for piece in iter(lambda: src.read(1024 * 1024), b""):
            h.update(piece)
    return h.hexdigest()


def model_hash(models, torch):
    h = hashlib.sha256()
    for model in models if isinstance(models, (tuple, list)) else [models]:
        for name, p in model.named_parameters():
            h.update(str((name, tuple(p.shape), str(p.dtype))).encode())
            # Bound host memory for large embeddings.
            for part in p.detach().contiguous().view(-1).split(4 * 1024 * 1024):
                h.update(part.view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


class Overlay:
    """Only redirect a declared module whose actual source matches the expected version."""

    def __init__(self, spec, location):
        self.spec = spec
        self.location = location

    def find_spec(self, fullname, path=None, target=None):
        if fullname != self.spec["module"]:
            return None
        source = importlib.machinery.PathFinder.find_spec(fullname, path)
        if source is None or file_hash(source.origin) != self.spec["original_sha256"]:
            raise ImportError(f"wrong base version of {fullname}")
        if file_hash(self.location) != self.spec["patched_sha256"]:
            raise ImportError(f"bad overlay digest for {fullname}")
        return importlib.util.spec_from_file_location(fullname, self.location)


def loaded_patch(spec):
    loaded = sys.modules.get(spec["module"])
    path = getattr(loaded, "__file__", None)
    if not path or Path(path).resolve() != Path(__file__).with_name("variant.py").resolve():
        raise RuntimeError(f"patch not loaded for {spec['module']}")
    checksum = file_hash(path)
    if checksum != spec["patched_sha256"]:
        raise RuntimeError(f"loaded patch changed for {spec['module']}")
    return checksum


def write_rank(rec):
    output = Path(__file__).parent / f"rank_{rec['rank']}.json"
    tmp = output.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, allow_nan=False))
    tmp.replace(output)


def install(frame, target, control):
    import torch
    import torch.distributed as dist
    from megatron.core import parallel_state
    from megatron.training import get_args

    ns = frame.f_globals
    args = get_args()
    device = getattr(torch, control["device_api"])
    rank = dist.get_rank()
    orig = ns["train_step"]
    fields = [
        "tensor_model_parallel_size",
        "pipeline_model_parallel_size",
        "context_parallel_size",
        "expert_model_parallel_size",
        "expert_tensor_parallel_size",
        "micro_batch_size",
        "global_batch_size",
        "seq_length",
        "recompute_granularity",
        "num_layers",
        "hidden_size",
        "num_attention_heads",
        "num_experts",
        "overlap_grad_reduce",
        "overlap_param_gather",
        "tp_comm_overlap",
        "bf16",
        "fp16",
        "seed",
        "mock_data",
        "num_workers",
    ]
    rec = dict(
        rank=rank,
        host=socket.gethostname(),
        device=device.current_device(),
        dp_rank=parallel_state.get_data_parallel_rank(),
        world=dist.get_world_size(),
        effective={k: getattr(args, k, None) for k in fields},
        source={str(path): file_hash(path) for path in (target, ns["__file__"])},
        initial=model_hash(frame.f_locals["model"], torch),
        framework=str(torch.__version__),
        indices=[],
        consumed=[],
        profiler=sys.getprofile() is not None,
    )
    # Collect actual dataset indices without copying tensors or synchronizing at each step.
    # Multi-process loaders require an explicit sample_id from the training validator.
    collected = []
    if getattr(args, "num_workers", None) == 0:
        from torch.utils.data._utils.fetch import _MapDatasetFetcher

        fetch = _MapDatasetFetcher.fetch

        def track(self, indices):
            batch = fetch(self, indices)
            collected.extend(int(i) for i in indices)
            return batch

        _MapDatasetFetcher.fetch = track

    def sync():
        device.synchronize()
        dist.barrier()
        device.synchronize()
        return time.monotonic_ns()

    @functools.wraps(orig)
    def step(*a, **kw):
        collected.clear()
        i = len(rec["consumed"])
        rec["consumed"].append(int(args.consumed_train_samples))
        if i == control["warmup"]:
            rec["start_ns"] = sync()
        result = orig(*a, **kw)
        rec["indices"].append(collected.copy())
        if i + 1 == control["count"]:
            rec["elapsed_ms"] = (sync() - rec["start_ns"]) / 1e6
            if "patch" in control:
                rec["loaded_sha256"] = loaded_patch(control["patch"])
            rec["peak_gib"] = device.max_memory_allocated() / 2**30
            rec["reserved_gib"] = device.max_memory_reserved() / 2**30
            rec["capacity_gib"] = (
                device.get_device_properties(device.current_device()).total_memory / 2**30
            )
            write_rank(rec)
        return result

    ns["train_step"] = step


def main():
    control = json.loads(base64.b64decode(os.environ["TRAINING_RSI_OBSERVER"]))
    target = Path(control["entrypoint"]).resolve(strict=True)
    if "patch" in control:
        sys.meta_path.insert(0, Overlay(control["patch"], Path(__file__).with_name("variant.py")))
    if control.get("profile"):
        sys.path[0] = str(target.parent)
        try:
            runpy.run_path(str(target), run_name="__main__")
        except SystemExit as exc:
            if exc.code not in (None, 0):
                raise
        # Profiling uses the launcher's hooks instead of the timed train_step
        # wrapper. Every training rank still needs to attest its loaded variant.
        if "patch" in control:
            write_rank(
                dict(
                    rank=int(os.environ["RANK"]),
                    world=int(os.environ["WORLD_SIZE"]),
                    run_id=control["run_id"],
                    profiler=True,
                    loaded_sha256=loaded_patch(control["patch"]),
                )
            )
        return
    if sys.getprofile() is not None or "FLAGSCALE_PROFILE_ORIGINAL_ENTRYPOINT" in os.environ:
        raise RuntimeError("profiling enabled in timing run")

    def attach(frame, event, arg):
        if (
            event == "call"
            and frame.f_code.co_name == "train"
            and frame.f_globals.get("__name__") == "megatron.training.training"
        ):
            sys.setprofile(None)
            install(frame, target, control)

    sys.path[0] = str(target.parent)
    sys.setprofile(attach)
    try:
        runpy.run_path(str(target), run_name="__main__")
    finally:
        if sys.getprofile() is attach:
            sys.setprofile(None)
            raise RuntimeError("Megatron train() not reached")


if __name__ == "__main__":
    main()
