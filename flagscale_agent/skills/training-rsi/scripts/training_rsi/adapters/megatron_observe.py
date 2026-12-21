"""torchrun target deployed beside observe.py and control.json in a private run.

Install the observers at Megatron train() so the FlagScale entrypoint controls
framework imports. Observe CPU batches before broadcast and shard parameters
before the first update. Only explicit capture runs enable the device profiler.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import json
import os
import re
import runpy
import socket
import sys
import time
from contextlib import ExitStack
from enum import Enum
from pathlib import Path

if __package__:
    from .observe import Overlay, file_hash, loaded_patch, model_hash, write_rank
else:
    from observe import Overlay, file_hash, loaded_patch, model_hash, write_rank


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def training_entry(control):
    """Recheck the actual mounted package before importing any training code."""
    module = control["entry_module"]
    root = Path(control["framework_root"])
    check(
        re.fullmatch(r"flagscale[.]train[.]megatron[.]train_[a-zA-Z0-9_]+", module)
        and re.fullmatch(r"(?:/[a-zA-Z0-9_.-]+)+", control["framework_root"])
        and root.resolve(strict=True) == root,
        "invalid FlagScale module or root",
    )
    target = root.joinpath(*module.split(".")).with_suffix(".py")
    check(
        str(target) == control["entrypoint"]
        and target.is_file()
        and target.resolve(strict=True) == target,
        "bad training entrypoint",
    )
    check(file_hash(target) == control["entry_sha256"], "training entrypoint digest mismatch")
    if "patch" in control:
        patch = control["patch"]["module"]
        check(patch != module and not module.startswith(patch + "."), "cannot patch training entry")
    return root, module, target


def sample_rows(batch, seq_length):
    """Digest only the collated CPU rows. No device reads or changes to the batch."""
    import numpy as np

    check(hasattr(batch, "get"), "training loader must return a map of CPU tensors")
    arrays = {}
    for key in ("tokens", "labels", "loss_mask", "position_ids"):
        value = batch.get(key)
        check(value is not None and value.device.type == "cpu", f"expected CPU {key}")
        data = value.detach().numpy()
        check(data.ndim == 2 and data.shape[1] == seq_length, f"unsupported {key} shape")
        arrays[key] = data
    check(len({x.shape for x in arrays.values()}) == 1, "inconsistent sample shapes")
    mask = arrays["loss_mask"]
    check(np.all((mask == 0) | (mask == 1)), "non-binary loss mask")

    def row_id(i, keys):
        digest = hashlib.sha256()
        for key in keys:
            row = arrays[key][i]
            digest.update(str((key, row.dtype.str, row.shape)).encode())
            digest.update(row.tobytes())
        return digest.hexdigest()

    return [
        dict(
            sample_id=row_id(i, ("tokens", "labels")),
            mask_id=row_id(i, ("loss_mask", "position_ids")),
            tokens=int(np.count_nonzero(mask[i])),
        )
        for i in range(mask.shape[0])
    ]


def tokenizer_info(tokenizer):
    def get(*names):
        for obj in (tokenizer, getattr(tokenizer, "tokenizer", None)):
            for name in names:
                try:
                    value = getattr(obj, name)
                except (AttributeError, NotImplementedError):
                    continue
                if value is not None and not callable(value):
                    return int(value)
        return None

    info = dict(
        implementation=f"{type(tokenizer).__module__}.{type(tokenizer).__qualname__}",
        vocab_size=get("vocab_size"),
        pad=get("pad", "pad_token_id"),
        eod=get("eod", "eos_token_id"),
    )
    check(info["vocab_size"] and info["eod"] is not None, "unverified tokenizer")
    return info


def effective_value(value, torch):
    if isinstance(value, Enum):
        return value.name
    if isinstance(value, torch.dtype):
        return str(value).removeprefix("torch.")
    return value


def capture_window(control, rank, world):
    n, warmup = control["count"], control["warmup"]
    check(type(n) is int and type(warmup) is int and 0 <= warmup < n, "bad timing window")
    cap = control.get("capture")
    if cap is None:
        return range(0)
    ranks, skip, steps = cap["global_ranks"], cap["skip_steps"], cap["steps"]
    check(
        ranks
        and len(set(ranks)) == len(ranks)
        and all(type(r) is int and 0 <= r < world for r in ranks),
        "invalid capture ranks",
    )
    check(
        type(skip) is int
        and type(steps) is int
        and skip >= warmup
        and steps > 0
        and skip + steps <= n,
        "bad capture window",
    )
    return range(skip, skip + steps) if rank in ranks else range(0)


def install(frame, target, control, stack, observer):
    import torch
    import torch.distributed as dist
    from megatron.core import parallel_state
    from megatron.training import get_args, get_tokenizer
    from torch.utils.data._utils.fetch import _MapDatasetFetcher

    args = get_args()
    check(args.num_workers == 0, "sample identity requires num_workers=0")
    check(not getattr(args, "profile", False), "native profiling conflicts with observation")
    check(args.train_iters == control["count"], "unexpected training length")
    ns = frame.f_globals
    orig = ns["train_step"]
    device = observer(torch)
    rank, world = dist.get_rank(), dist.get_world_size()
    selected = capture_window(control, rank, world)
    tokenizer = tokenizer_info(get_tokenizer())
    rec = dict(
        rank=rank,
        world=world,
        host=socket.gethostname(),
        dp_rank=parallel_state.get_data_parallel_rank(),
        initial=model_hash(frame.f_locals["model"], torch),
        framework=str(torch.__version__),
        source={str(path): file_hash(path) for path in (target, Path(ns["__file__"]).resolve())},
        effective={key: effective_value(getattr(args, key), torch) for key in control["fields"]},
        env=device.environment(control.get("env", {})),
        tokenizer=tokenizer,
        tokenizer_id=hashlib.sha256(json.dumps(tokenizer, sort_keys=True).encode()).hexdigest(),
        consumed=[],
        batches=[],
        profiler=bool(selected),
        **device.identity(),
    )
    check(rec["initial"] != hashlib.sha256().hexdigest(), "no parameters to fingerprint")
    # Fail on unsupported attribute representations before consuming a training batch.
    json.dumps(rec, allow_nan=False)
    if selected:
        rec["profile"] = dict(rank=rank, steps=[])
    if control.get("patch"):
        rec["loaded_sha256"] = loaded_patch(control["patch"])

    fetched = []
    fetch = _MapDatasetFetcher.fetch

    def track(self, indices):
        batch = fetch(self, indices)
        fetched.extend(sample_rows(batch, args.seq_length))
        return batch

    def sync():
        device.synchronize()
        dist.barrier()
        device.synchronize()
        return time.monotonic_ns()

    @functools.wraps(orig)
    def step(*a, **kw):
        i = len(rec["consumed"])
        check(i < control["count"], "unexpected extra training update")
        rec["consumed"].append(int(args.consumed_train_samples))
        fetched.clear()
        if i == control["warmup"]:
            rec["start_ns"] = sync()
        if i in selected:
            result, events = device.profile_step(orig, *a, **kw)
            rec["profile"]["steps"].append(dict(step=i + 1, hotspots=events))
        else:
            result = orig(*a, **kw)
        if i + 1 == control["count"]:
            rec["elapsed_ms"] = (sync() - rec["start_ns"]) / 1e6
            rec.update(device.peaks())
        rec["batches"].append(fetched.copy())
        return result

    stack.callback(setattr, _MapDatasetFetcher, "fetch", fetch)
    stack.callback(ns.__setitem__, "train_step", orig)
    _MapDatasetFetcher.fetch = track
    ns["train_step"] = step
    return rec


def main():
    # deployment() places this trusted adapter beside the entry script. Import
    # before adding the framework to sys.path to avoid resolving a namesake.
    from device_observe import DeviceObserver

    folder = Path(__file__).resolve().parent
    control = json.loads((folder / "control.json").read_text())
    root, module, target = training_entry(control)
    check(
        sys.getprofile() is None and "FLAGSCALE_PROFILE_ORIGINAL_ENTRYPOINT" not in os.environ,
        "profiling already active",
    )
    rec = None
    with ExitStack() as stack:

        def attach(frame, event, arg):
            nonlocal rec
            if (
                event == "call"
                and frame.f_code.co_name == "train"
                and frame.f_globals.get("__name__")
                in ("megatron.training.training", "flagscale.train.megatron.training")
            ):
                sys.setprofile(None)
                rec = install(frame, target, control, stack, DeviceObserver)

        if control.get("patch"):
            overlay = Overlay(control["patch"], folder / "variant.py")
            sys.meta_path.insert(0, overlay)
            stack.callback(sys.meta_path.remove, overlay)
        original = sys.path[:]
        stack.callback(sys.path.__setitem__, slice(None), original)
        sys.path[:0] = [str(root), str(target.parent.parent), str(target.parent)]
        stack.callback(sys.setprofile, None)
        sys.setprofile(attach)
        try:
            spec = importlib.util.find_spec(module)
            check(
                spec and spec.origin and Path(spec.origin).resolve(strict=True) == target,
                "wrong FlagScale entrypoint",
            )
            runpy.run_module(module, run_name="__main__", alter_sys=True)
        except SystemExit as exc:
            if exc.code not in (None, 0):
                raise
    check(rec is not None, "Megatron train() not reached")
    check(len(rec["batches"]) == control["count"], "incomplete training updates")
    write_rank(rec)


if __name__ == "__main__":
    main()
