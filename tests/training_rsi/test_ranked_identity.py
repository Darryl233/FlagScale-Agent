"""Rank layout and model state are distinct from full training semantics."""

import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from .test_native import call as call
from .test_runtime import rt as rt


def test_local_shards_and_collective_coverage(module):
    torch = pytest.importorskip("torch")
    helper = module("ranked_identity")
    model = torch.nn.Module()
    matrix = torch.arange(12, dtype=torch.bfloat16).view(3, 4).T
    model.register_parameter("weight", torch.nn.Parameter(matrix))
    model.register_buffer("flag", torch.tensor(2, dtype=torch.int64))

    def packet(rank, name="layoutA", chunk=1, full=True):
        return helper._packet([model], name, rank, full, chunk)

    p0, p1 = packet(0), packet(1)
    assert packet(0, chunk=1024) == p0
    pair = helper._merge([p0, p1], 2)
    assert pair["scope"] == "full_declared"
    partial = helper._merge([p0, packet(1, full=False)], 2)
    assert partial["scope"] == "partial" and partial["initial_id"] == pair["initial_id"]
    assert pair["initial_id"] != helper._merge([packet(0, "B"), packet(1, "B")], 2)["initial_id"]
    model.flag.fill_(3)
    other = helper._merge([p0, packet(1)], 2)
    assert pair["inventory_id"] == other["inventory_id"]
    assert pair["initial_id"] != other["initial_id"]
    with torch.no_grad():
        model.weight[0, 0] += 1
        model.weight[1, 0] -= 1
    marker = helper._merge([p0, packet(1)], 2)
    assert other["initial_id"] != marker["initial_id"]
    assert (
        module("observations")._initial_identity(marker, [{"initial_id": marker["initial_id"]}])[
            "scope"
        ]
        == "full_declared"
    )
    for packets in ([p0], [p0, p0], [p1, p0], [p0, packet(1, "B")], [p0, bytes(len(p0))]):
        with pytest.raises(ValueError):
            helper._merge(packets, 2)
    with pytest.raises(ValueError):
        helper._packet(torch.nn.Module(), "test", 0, True, 32)


def test_two_rank_identity_on_cpu(call, tmp_path):
    pytest.importorskip("torch")
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        except PermissionError:
            pytest.skip("loopback sockets unavailable")
    bundle = call("research", "stage", modules=["ranked_identity"], directory="search")
    script = tmp_path / "distributed_initial.py"
    script.write_text(
        """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import torch
import torch.distributed as dist
from ranked_identity import initial_marker
dist.init_process_group("gloo")
rank = dist.get_rank()
torch.manual_seed(200 + rank)
model = torch.nn.Linear(13, 11, dtype=torch.bfloat16)
def sample():
    return initial_marker(model, world_size=2, layout="test", device="cpu", full=True)["initial_id"]
first = sample()
assert first == sample()
if rank == 1:
    with torch.no_grad():
        model.weight.data[0, 0] += 1
second = sample()
assert first != second
if rank == 1:
    model = torch.nn.Module()
try:
    sample()
except ValueError as exc:
    assert "failed on rank" in str(exc)
else:
    raise AssertionError("one rank failed but a marker was returned")
# torchrun multiplexes both ranks onto stdout and can interleave a single print.
Path(__file__).with_name(f"identity-{rank}.txt").write_text(f"{first} {second}")
dist.destroy_process_group()
"""
    )
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nnodes=1",
        "--nproc-per-node=2",
        "--rdzv-backend=static",
        "--master-addr=127.0.0.1",
        f"--master-port={port}",
        "--local-addr=127.0.0.1",
        str(script),
        str(Path(bundle["directory"]).resolve()),
    ]
    env = dict(os.environ, GLOO_SOCKET_IFNAME="lo0" if sys.platform == "darwin" else "lo")
    run = subprocess.run(command, env=env, text=True, capture_output=True, timeout=90)
    assert not run.returncode, run.stderr[-1200:]
    rows = [(tmp_path / f"identity-{rank}.txt").read_text().split() for rank in (0, 1)]
    assert rows[0] == rows[1] and len(rows[0]) == 2
    assert rows[0][0] != rows[0][1]


def test_chunk_inventory_does_not_assume_iterators_are_exhaustive(module):
    torch = pytest.importorskip("torch")
    helper = module("ranked_identity")
    a = torch.nn.Linear(2, 3)
    a.register_buffer("tmp", torch.zeros(2), persistent=False)
    a.register_buffer("unused", None)
    model = torch.nn.Sequential(a, a)
    b = torch.nn.Linear(3, 2)
    result = helper.registered_coverage([model, b])
    assert result["matches"] is True
    assert result["chunks"][0]["parameters"]["registered"] == 2
    assert result["chunks"][0]["buffers"]["enumerated"] == 1
    assert not helper.registered_coverage([])["matches"]
    assert not helper.registered_coverage([model, torch.nn.Module()])["matches"]
    b.named_parameters = lambda: iter([("weight", b.weight), ("bias", a.bias)])
    bad = helper.registered_coverage([model, b])
    assert not bad["matches"]
    assert bad["chunks"][1]["parameters"]["missing"] == 1
    assert bad["chunks"][1]["parameters"]["unexpected"] == 1
    b.named_parameters = lambda: iter([("weight", b.weight), ("weight", b.bias)])
    assert not helper.registered_coverage(b)["matches"]
    model.named_buffers = lambda: iter([])
    assert helper.registered_coverage(model)["chunks"][0]["buffers"]["missing"] == 1
    meta = torch.nn.Linear(2, 3, device="meta")
    assert not helper.registered_coverage(meta)["matches"]
