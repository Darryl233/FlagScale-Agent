"""Build and replay a single profiled update from the completed rank captures."""

import argparse
import json
import math
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _run(command, output=None):
    """Stream large event arrays to disk, keeping only errors or summaries in memory."""
    result = subprocess.run(command, stdout=output or subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode:
        raise ValueError(result.stderr.decode(errors="replace").strip() or f"failed: {command}")
    return result.stdout


def _script(name, *args, output=None):
    cmd = [sys.executable, "-I", "-B", HERE / f"{name}.py", *map(str, args)]
    if output is None:
        return json.loads(_run(cmd))
    with output.open("xb") as stream:
        _run(cmd, stream)
    return output


def replay(graph, output, options):
    """Compile the bundled C++17 replay tool, then run it on the specified graph."""
    source = HERE / "parallel_replay.cpp"  # Flat deployment via research(stage).
    if not source.is_file():
        source = HERE.parent / "prediction" / "parallel_replay.cpp"
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "replay"
        _run(["c++", "-O3", "-std=c++17", "-pthread", source, "-o", binary])
        return json.loads(_run([binary, graph, output, *options]))


def _captures(root, ranks):
    if (
        not ranks
        or any(type(r) is not int or r < 0 for r in ranks)
        or len(set(ranks)) != len(ranks)
    ):
        raise ValueError("expected distinct nonnegative ranks")
    samples = []
    for rank in sorted(ranks):
        directory = root / f"rank-{rank}"

        def source(name, parent=directory):
            path = parent / name
            if path.resolve() != path or not path.is_file():
                raise ValueError(f"missing or indirect capture file: {path}")
            return path

        sample = json.loads(source("ready.json").read_bytes())
        if sample["rank"] != rank or sample["ranks"] != sorted(ranks):
            raise ValueError(f"capture rank inventory mismatch at {rank}")
        if not sample["run"] or not sample["step"] or type(sample["tensors"]) is not bool:
            raise ValueError(f"invalid capture metadata at {rank}")
        if "sampled_scope_ns" in sample and (
            type(sample["sampled_scope_ns"]) is not int or sample["sampled_scope_ns"] < 0
        ):
            raise ValueError(f"invalid sampled_scope_ns at {rank}")
        samples.append(
            (sample, source("trace.json"), source("execution.json") if sample["tensors"] else None)
        )
    if len({(s["run"], s["step"]) for s, _, _ in samples}) != 1:
        raise ValueError("mixed runs or steps")
    return samples


def build_step(directory, output, ranks, *, workers=1, measured_ms=None, clip_overlaps=False):
    """Normalize completed captures, extract dependencies, build and replay. Never start a job."""
    if type(clip_overlaps) is not bool:
        raise ValueError("clip_overlaps must be a boolean")
    if type(workers) is not int or workers < 1:
        raise ValueError("expected a positive worker count")
    if measured_ms is not None and (
        type(measured_ms) not in (int, float) or not math.isfinite(measured_ms) or measured_ms <= 0
    ):
        raise ValueError("expected a positive measured step time")
    samples = _captures(Path(directory).resolve(), ranks)
    out = Path(output).absolute()
    out.mkdir(mode=0o700, exist_ok=False)
    graph, observed = out / "graph", out / "replay"
    parallel = ["--workers", str(workers)]
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        work = Path(tmp)

        def shard(sample):
            meta, trace, execution = sample
            rank = meta["rank"]
            scope = f"r{rank}"
            clip = ["--clip-overlaps", out / f"{scope}-overlaps.json"] if clip_overlaps else []
            events = _script(
                "trace_events",
                trace,
                "--format",
                "chrome",
                "--scope",
                scope,
                "--rank",
                rank,
                "--run",
                meta["run"],
                "--step",
                meta["step"],
                "--serial-streams",
                *clip,
                output=work / f"{scope}.json",
            )
            files = [events]
            for kind in ("launch", "stream", "tensor"):
                extra = ["--execution", scope, execution] if kind == "tensor" and execution else []
                files.append(
                    _script(
                        f"{kind}_dependencies", events, *extra, output=work / f"{scope}-{kind}.json"
                    )
                )
            return files

        with ThreadPoolExecutor(max_workers=workers) as pool:
            shards = list(pool.map(shard, samples))
        args = ["--serial-launches", *parallel, "--ranks", *ranks]
        for files in shards:
            args.extend(["--shard", *files])
        for kind in ("collective", "pipeline"):
            report = _script(
                f"{kind}_dependencies",
                *parallel,
                *(s[0] for s in shards),
                output=work / f"{kind}.json",
            )
            args.extend(["--report", report])
        _script("parallel_graph", *args, "--output", graph)

    options = parallel + (["--measured-ms", str(measured_ms)] if measured_ms is not None else [])
    replay(graph, observed, options)
    result = _script("profile_query", graph, "overview", "--replay", observed)
    result.update(graph=str(graph), replay_dir=str(observed), clip_overlaps=clip_overlaps)
    # A rank-local span includes profiling and any caller-supplied synchronization.
    # It does not calibrate the graph against a clean training run.
    spans = {
        str(m["rank"]): m["sampled_scope_ns"] for m, _, _ in samples if "sampled_scope_ns" in m
    }
    if spans:
        result["sampled_scope_ns"] = spans
    partial = out / "summary.tmp"
    partial.write_text(json.dumps(result, allow_nan=False))
    partial.rename(out / "summary.json")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ranks", nargs="+", required=True, type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--measured-ms", type=float)
    parser.add_argument("--clip-overlaps", action="store_true")
    try:
        print(json.dumps(build_step(**vars(parser.parse_args())), allow_nan=False))
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.error(str(exc))
