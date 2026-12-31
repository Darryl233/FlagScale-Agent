"""Check participants, a rank sum and a broadcast in the caller's actual PyTorch group.

Quick start
Use experiment(submit) with the same launcher and device mapping as the intended job.
Replace only the entry with group_probe.py --attempt RUN_ID --backend BACKEND --device-type TYPE.
For an initialized default process group call check(attempt, device, local_rank, device_id)
on every rank. Keep rank-zero stdout in the endpoint log. experiment(diagnose) checks
collective_observation against the registered devices and host receipts. Optionally benchmark
one collective with --collective, --payload-bytes, --dtype, --warmup and --repeats.
"""

import argparse
import json
import os
import secrets
import socket
import time

OPS = ("all_reduce", "all_gather", "reduce_scatter", "all_to_all")
WIDTH = {"float32": 4, "bfloat16": 2, "float16": 2}


def _shape(options, world):
    if not isinstance(options, dict) or set(options) != {
        "collective",
        "dtype",
        "payload_bytes",
        "warmup",
        "repeats",
    }:
        raise ValueError("specify collective, dtype, payload_bytes, warmup and repeats together")
    op, dtype = options["collective"], options["dtype"]
    if op not in OPS or not isinstance(dtype, str) or dtype not in WIDTH:
        raise ValueError("unsupported collective or dtype")
    for key in ("payload_bytes", "warmup", "repeats"):
        if type(options[key]) is not int or options[key] < (0 if key == "warmup" else 1):
            raise ValueError(f"invalid {key}")
    n, extra = divmod(options["payload_bytes"], WIDTH[dtype])
    if extra or (op != "all_reduce" and n % world):
        raise ValueError("require whole elements and equal partitions")
    return n


def _timing(device, options, world):
    """One synchronized wall-clock batch. Exclude setup, barriers and report exchange."""
    import torch
    import torch.distributed as dist

    n = _shape(options, world)
    op = options["collective"]
    kw = dict(device=device, dtype=getattr(torch, options["dtype"]))
    src = torch.zeros(n // world if op == "all_gather" else n, **kw)
    if op == "all_reduce":
        call, args = dist.all_reduce, (src,)
    else:
        dst = torch.empty(n // world if op == "reduce_scatter" else n, **kw)
        call = {
            "all_gather": dist.all_gather_into_tensor,
            "reduce_scatter": dist.reduce_scatter_tensor,
            "all_to_all": dist.all_to_all_single,
        }[op]
        args = (dst, src)

    def synchronize():
        if device.type != "cpu":
            torch.get_device_module(device.type).synchronize(device)

    for _ in range(options["warmup"]):
        call(*args)
    synchronize()
    dist.barrier()
    synchronize()
    start = time.perf_counter_ns()
    for _ in range(options["repeats"]):
        call(*args)
    synchronize()
    return dict(options=options, elapsed_ns=time.perf_counter_ns() - start)


def _rates(rows, world):
    trials = [row.get("timing") for row in rows]
    if not all(isinstance(t, dict) for t in trials):
        raise ValueError("missing participant timing")
    options = trials[0].get("options")
    _shape(options, world)
    elapsed = []
    for t in trials:
        value = t.get("elapsed_ns")
        if type(value) is not int or value <= 0 or t.get("options") != options:
            raise ValueError("inconsistent collective timing or options")
        _shape(t["options"], world)
        elapsed.append(value)
    longest = max(elapsed)
    # Bytes/ns equals decimal GB/s. The normalization uses a logical traffic
    # volume, not NIC counters or knowledge of the transport implementation.
    rate = options["payload_bytes"] * options["repeats"] / longest
    factor = 2 if options["collective"] == "all_reduce" else 1
    return dict(
        **options,
        slowest_rank_mean_ms=longest / options["repeats"] / 1e6,
        slowest_ranks=[i for i, t in enumerate(elapsed) if t == longest],
        payload_GBps=rate,
        normalized_GBps=rate * factor * (world - 1) / world,
        scope="One group, equal splits. Slowest batch wall time, no physical link attribution.",
    )


def validate(report, attempt):
    """Recompute every result. Participant identity is independently checked by the harness."""
    if not isinstance(report, dict) or report.get("probe") != "torch-group-v1":
        raise ValueError("unknown collective format")
    if report.get("attempt") != attempt or not isinstance(attempt, str) or not attempt:
        raise ValueError("different attempt")
    world = report.get("world")
    rows = report.get("participants")
    if type(world) is not int or world < 2 or not isinstance(rows, list) or len(rows) != world:
        raise ValueError("incomplete group")
    expected = world * (world + 1) // 2
    root = report.get("broadcast_input")
    backend = report.get("backend")
    if type(root) is not int or root <= 0 or not isinstance(backend, str) or not backend:
        raise ValueError("missing source value or backend")
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or row.get("backend") != backend:
            raise ValueError("different or missing participant backend")
        for field, value in (
            ("rank", i),
            ("input", i + 1),
            ("sum", expected),
            ("sent", root if i == 0 else 0),
            ("received", root),
        ):
            if type(row.get(field)) is not int or row[field] != value:
                raise ValueError(f"missing or inconsistent rank {i} {field}")
    result = dict(world=world, backend=backend, all_reduce_sum=expected, broadcast_value=root)
    if any("timing" in row for row in rows):
        result["benchmark"] = _rates(rows, world)
    return result


def check(attempt, device, local_rank, device_id, *, benchmark=None):
    """All callers must have selected their own device before invoking this helper."""
    import torch
    import torch.distributed as dist

    rank, world = dist.get_rank(), dist.get_world_size()
    backend = str(dist.get_backend())
    sent = 1 + secrets.randbelow(2**53) if rank == 0 else 0
    total = torch.tensor([rank + 1], dtype=torch.int64, device=device)
    payload = torch.tensor([sent], dtype=torch.int64, device=device)
    dist.all_reduce(total, op=dist.ReduceOp.SUM)
    dist.broadcast(payload, src=0)
    local = dict(
        rank=rank,
        local_rank=local_rank,
        device=device_id,
        hostname=socket.gethostname(),
        backend=backend,
        input=rank + 1,
        sum=total.item(),
        sent=sent,
        received=payload.item(),
    )
    # Agree on the optional workload before any rank enters its first timed
    # collective. A mixed invocation must fail rather than hang another rank.
    members = [None] * world
    if benchmark is not None:
        local["benchmark"] = benchmark
    dist.all_gather_object(members, local)
    options = [member.pop("benchmark", None) for member in members]
    if any(opt != options[0] for opt in options):
        raise ValueError("all ranks must request the same benchmark")
    if benchmark is not None:
        timings = [None] * world
        dist.all_gather_object(timings, _timing(total.device, benchmark, world))
        for member, timing in zip(members, timings):
            member["timing"] = timing
    report = dict(
        probe="torch-group-v1",
        attempt=attempt,
        backend=backend,
        world=world,
        broadcast_input=members[0]["sent"],
        participants=members,
    )
    try:
        validate(report, attempt)
        report["ok"] = True
    except ValueError:
        report["ok"] = False
        raise
    finally:
        if rank == 0:
            print("TRAINING_RSI_CHECK " + json.dumps(report, separators=(",", ":")), flush=True)
    return report


def main():
    import torch
    import torch.distributed as dist

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", required=True)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--device-type", required=True)
    parser.add_argument("--collective", choices=OPS)
    parser.add_argument("--payload-bytes", type=int)
    parser.add_argument("--dtype", choices=WIDTH)
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--repeats", type=int)
    args = parser.parse_args()
    options = {
        k: getattr(args, k)
        for k in ("collective", "dtype", "payload_bytes", "warmup", "repeats")
        if getattr(args, k) is not None
    }
    if options:
        _shape(options, int(os.environ["WORLD_SIZE"]))
    slot = int(os.environ["LOCAL_RANK"])
    kind = args.device_type
    if kind == "cpu":
        device = torch.device("cpu")
        device_id = f"{socket.gethostname()}:cpu:{slot}"
    else:
        module = torch.get_device_module(kind)
        module.set_device(slot)
        device = torch.device(kind, slot)
        uuid = getattr(module.get_device_properties(slot), "uuid", None)
        if not uuid:
            raise ValueError("use check() with a verified device identifier for this backend")
        device_id = str(uuid)
        if kind == "cuda" and not device_id.startswith(("GPU-", "MIG-")):
            device_id = "GPU-" + device_id
    dist.init_process_group(backend=args.backend)
    try:
        check(args.attempt, device, slot, device_id, benchmark=options or None)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
