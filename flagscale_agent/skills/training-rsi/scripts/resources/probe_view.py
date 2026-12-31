"""Project recorded probe output into observations. No scheduling or idle threshold."""

import csv
import io
import json
import re
import sys
from datetime import datetime, timezone


def table(raw, required):
    """Distinguish a header-only result from a missing, failed or unreadable query."""
    if not isinstance(raw, dict) or raw.get("returncode") != 0:
        return None
    try:
        reader = csv.reader(io.StringIO(raw["stdout"]), skipinitialspace=True, strict=True)
        header = next(reader)
        keys = [key.partition(" [")[0].strip() for key in header]
        if not set(required) <= set(keys) or len(keys) != len(set(keys)):
            return None
        rows = []
        for values in reader:
            if len(values) != len(keys):
                return None
            row = dict(zip(keys, values))
            if any(not row[key].strip() for key in required):
                return None
            rows.append(row)
        return rows
    except (KeyError, TypeError, StopIteration, csv.Error):
        return None


def _shm_counters(raw):
    """Linux stat -f output. An unsupported query is unknown, never zero."""
    if not isinstance(raw, dict) or raw.get("returncode") != 0 or "error" in raw:
        return None
    text = raw.get("stdout")
    if not isinstance(text, str) or not re.fullmatch(
        r"[0-9]{1,20}(?: [0-9]{1,20}){4}", text.strip()
    ):
        return None
    unit, blocks, available, inodes, free = map(int, text.split())
    if not unit or not blocks or available > blocks or free > inodes:
        return None
    return dict(
        total_bytes=unit * blocks,
        available_bytes=unit * available,
        total_inodes=inodes or None,
        free_inodes=free if inodes else None,
    )


def view(sample):
    errors = {}
    for name, result in sample.items():
        if name in ("inside", "shm_stat") or not isinstance(result, dict):
            continue
        if "error" in result or result.get("returncode", 0) != 0:
            errors[name] = result.get("error") or result.get("stderr") or result.get("returncode")
    observations = {"sampled_ns": sample.get("sampled_ns"), "errors": errors}
    if "shm_stat" in sample:
        observations["shm"] = _shm_counters(sample["shm_stat"])
    stamp = observations["sampled_ns"]
    if type(stamp) is int:
        try:
            instant = datetime.fromtimestamp(stamp // 1_000_000_000, timezone.utc)
            observations["sampled_at"] = instant.astimezone().isoformat()
        except (OverflowError, OSError, ValueError):
            errors["sampled_ns"] = "timestamp outside supported range"
    if "devices" in sample or "compute" in sample:
        devices = table(sample.get("devices"), ("uuid",))
        processes = table(sample.get("compute"), ("gpu_uuid", "pid"))
        if not devices or len({item["uuid"] for item in devices}) != len(devices):
            errors.setdefault("devices", "missing, duplicate or unreadable device identifiers")
            devices = None
        if processes is None or any(not item["pid"].isdigit() for item in processes):
            errors.setdefault("compute", "missing or unreadable process observation")
            processes = None
        observations["devices"] = devices
        observations["processes"] = processes
    else:
        observations.update(devices=None, processes=None, device_query="not_requested")
    if sample.get("hostname", {}).get("returncode") == 0:
        observations["hostname"] = sample["hostname"]["stdout"].strip()
    return observations


def _memory_mib(view):
    values = {}
    for device in (view or {}).get("devices") or ():
        raw = device.get("memory.used", "").split()
        value = int(raw[0]) if len(raw) == 2 and raw[0].isdecimal() and raw[1] == "MiB" else None
        values[device["uuid"]] = value
    return values


def summarize(facts):
    result = []
    for sample in facts.get("samples", [facts]):
        outer = view(sample)
        outer["hostname"] = sample.get("host")
        row = {"probe_endpoint": outer}
        if "container" in sample:
            row["container"] = None
            inspect = sample["container"]
            if inspect.get("returncode") == 0:
                try:
                    info = json.loads(inspect["stdout"])
                    row["container"] = {k: info[k] for k in ("id", "image", "running") if k in info}
                except (KeyError, TypeError, ValueError):
                    outer["errors"]["container"] = "unreadable container facts"
            inner = view(sample["inside"]) if "inside" in sample else None
            row["inside"] = inner
            host_memory, inside_memory = _memory_mib(outer), _memory_mib(inner)
            row["memory_used_mib"] = {
                uid: dict(probe_endpoint=host_memory.get(uid), inside=inside_memory.get(uid))
                for uid in sorted(host_memory.keys() | inside_memory.keys())
            }
            if inner and outer.get("devices") and inner.get("devices"):
                a, b = ({d["uuid"] for d in v["devices"]} for v in (outer, inner))
                row["uuid_difference"] = {
                    "endpoint_only": sorted(a - b),
                    "inside_only": sorted(b - a),
                }
        result.append(row)
    return result


def process_identity(sample):
    """Return the endpoint, devices and compute processes, or None if unobserved.

    A process change is neither proof of availability nor permission to submit.
    Container-local process lists can omit jobs on the host.
    """
    row = summarize(sample)[0]
    outer = row["probe_endpoint"]
    host = outer.get("hostname")
    if not host or outer["errors"] or not outer["devices"] or outer["processes"] is None:
        return None
    if "container" in row:
        container = row["container"] or {}
        if not container.get("id") or container.get("running") is not True:
            return None
        if "inside" in sample and (not row["inside"] or row["inside"]["errors"]):
            return None
    return (
        host,
        (row.get("container") or {}).get("id"),
        tuple(sorted(d["uuid"] for d in outer["devices"])),
        tuple(sorted((p["gpu_uuid"], p["pid"]) for p in outer["processes"])),
    )


def _raw_status(raw, *, rdma=False):
    if raw is None:
        return "missing"
    if not isinstance(raw, dict) or "error" in raw:
        return "error"
    if rdma and "returncode" not in raw:  # Host RDMA is a mapping of sysfs paths to observations.
        if not raw:
            return "empty"
        return (
            "recorded" if all(isinstance(v, str) and v.strip() for v in raw.values()) else "partial"
        )
    if raw.get("returncode") != 0 or not isinstance(raw.get("stdout"), str):
        return "error"
    return "recorded" if raw["stdout"].strip() else "empty"


def _number(text, unit=""):
    if isinstance(text, str) and (match := re.fullmatch(r"([0-9]+)\s*" + unit, text.strip())):
        return int(match[1])
    return None


def _name(text):
    return text if isinstance(text, str) and re.fullmatch(r"[\w.+:-]+", text) else None


def _integer(value):
    return value if type(value) is int else None


def _container(raw, aliases):
    """Project only declared fields. Path aliases are local to a single response."""
    if _raw_status(raw) != "recorded" or raw.get("returncode") != 0:
        return None
    try:
        info = json.loads(raw["stdout"])
    except ValueError:
        return None
    if not isinstance(info, dict):
        return None

    def alias(path):
        return aliases.setdefault(path, len(aliases)) if isinstance(path, str) and path else None

    result = {k: _name(info.get(k)) for k in ("id", "image", "network_mode", "ipc_mode")}
    result["shm_size_bytes"] = _integer(info.get("shm_size_bytes"))
    for k in ("running", "privileged"):
        result[k] = info.get(k) if type(info.get(k)) is bool else None
    limits, mounts = info.get("ulimits"), info.get("mounts")
    result["ulimits"] = (
        [
            dict(
                name=_name(x.get("Name")),
                soft=_integer(x.get("Soft")),
                hard=_integer(x.get("Hard")),
            )
            for x in limits
            if isinstance(x, dict)
        ]
        if isinstance(limits, list)
        else None
    )
    result["mounts"] = None
    if isinstance(mounts, list):
        result["mounts"] = []
        for item in mounts:
            m = item if isinstance(item, dict) else {}
            src, dest = alias(m.get("Source")), alias(m.get("Destination"))
            result["mounts"].append(
                dict(
                    source_key=src,
                    destination_key=dest,
                    rw=m.get("RW") if type(m.get("RW")) is bool else None,
                    same_path=src == dest if None not in (src, dest) else None,
                )
            )
    return result


def series(samples):
    """Join exact probe versions without inferring freshness, availability or synchronized clocks."""
    if not isinstance(samples, dict) or not samples:
        raise ValueError("provide exact probe versions")
    uuids, models, containers, aliases, rows, empty = [], [], [], {}, [], []

    def key(pool, value):
        if value is None:
            return None
        if value not in pool:
            pool.append(value)
        return pool.index(value)

    def endpoint(raw):
        # Never project stderr, process arguments, free-form output or extra CSV columns.
        obs = view({k: raw[k] for k in ("devices", "compute") if k in raw})
        devices, processes = obs["devices"], obs["processes"]
        if processes and any(not p["pid"].isascii() for p in processes):
            processes = None
        memory = _memory_mib(obs)
        cards = []
        for d in devices or ():
            model = [d.get("name"), _number(d.get("memory.total"), "MiB"), d.get("driver_version")]
            cards.append(
                [
                    key(uuids, d["uuid"]),
                    _number(d.get("index")),
                    memory[d["uuid"]],
                    _number(d.get("utilization.gpu"), "%"),
                    key(models, model) if any(x is not None for x in model) else None,
                ]
            )
        tasks = (
            [
                [
                    key(uuids, p["gpu_uuid"]),
                    int(p["pid"]),
                    _number(p.get("used_gpu_memory", p.get("used_memory")), "MiB"),
                ]
                for p in processes
            ]
            if processes is not None
            else None
        )
        host = raw.get("host")
        if _raw_status(raw.get("hostname")) == "recorded":
            host = raw["hostname"].get("stdout", "").strip()
        return dict(
            hostname=_name(host),
            sampled_ns=_integer(raw.get("sampled_ns")),
            **({"shm": _shm_counters(raw["shm_stat"])} if "shm_stat" in raw else {}),
            devices=cards or None,
            processes=tasks,
            raw={
                k: _raw_status(raw.get(k), rdma=k == "rdma") for k in ("topology", "nvlink", "rdma")
            },
        )

    for ref, facts in samples.items():
        if (
            not isinstance(ref, str)
            or not re.fullmatch(r"probe/[^/@\s]+@[1-9][0-9]*", ref)
            or not isinstance(facts, dict)
        ):
            raise ValueError("provide exact probe versions and their recorded facts")
        readings = facts.get("samples", [facts])
        if not isinstance(readings, list) or not all(isinstance(r, dict) for r in readings):
            raise ValueError("expected a list of probe samples")
        if not readings:
            empty.append(ref)
        for i, reading in enumerate(readings):
            inside = reading.get("inside")
            rows.append(
                dict(
                    ref=ref,
                    path=["samples", i] if "samples" in facts else [],
                    probe_endpoint=endpoint(reading),
                    container=key(containers, _container(reading.get("container"), aliases)),
                    inside=endpoint(inside) if isinstance(inside, dict) else None,
                )
            )
    return dict(
        columns=dict(
            devices=["uuid_idx", "local_index", "used_mib", "util_pct", "model_idx"],
            processes=["uuid_idx", "pid", "used_mib"],
            models=["name", "total_mib", "driver"],
        ),
        uuids=uuids,
        models=models,
        containers=containers,
        samples=rows,
        empty_refs=empty,
        scope="下标从 0 开始。container 指向 containers，挂载路径仅在表内以编号对照。null 表示未知，空进程表仅表示该次未观察到。按输入和采样顺序排列，不对齐时钟。inspect 的 path 从每行 path 追加原件字段，容器内先追加 inside。",
    )


if __name__ == "__main__":
    print(json.dumps(summarize(json.load(sys.stdin)), ensure_ascii=False, allow_nan=False))
