"""Normalize complete Chrome events or a kernel_details.csv export, without losing timestamps."""

import argparse
import base64
import csv
import json
from decimal import Decimal, InvalidOperation
from pathlib import Path


def ns(us):
    x = Decimal(str(us)) * 1000
    if not x.is_finite():
        raise ValueError("nonfinite timestamp")
    return int(x)


def field(row, *keys):
    for key in keys:
        if row.get(key) is not None and str(row[key]).strip():
            return str(row[key]).strip()
    return None


def evidence(args):
    """Only retain linkage fields. External ID is not a CUDA correlation ID."""
    result = {}
    for key, aliases in {
        "context": ("context", "Context Id"),
        "external_id": ("External id",),
        "rf_id": ("Record function id",),
        "layer": ("layer", "layer_id", "Layer", "Layer ID"),
        "phase": ("phase",),
        "microbatch": ("microbatch",),
        "record_correlation": ("wait_on_cuda_event_record_corr_id",),
        "record_stream": ("wait_on_stream",),
    }.items():
        value = field(args, *aliases)
        if value is not None:
            result[key] = value
    if "Collective name" in args:
        members = args.get("Process Group Ranks")
        if isinstance(members, str):
            try:
                members = json.loads(members)
            except ValueError:
                members = None
        splits = args.get("Out split size")
        if isinstance(splits, str):
            try:
                splits = json.loads(splits)
            except ValueError:
                splits = None
        result["comms"] = dict(
            op=field(args, "Collective name"),
            group=field(args, "Process Group Name"),
            seq=field(args, "Seq"),
            members=members,
            src=field(args, "Src Rank"),
            dst=field(args, "Dst Rank"),
        )
        if (
            isinstance(members, list)
            and isinstance(splits, list)
            and len(members) == len(splits)
            and all(type(i) is int and i >= 0 for i in splits)
        ):
            result["comms"]["sources"] = [rank for rank, count in zip(members, splits) if count]
    return result


def _label_modules(markers, calls, devices, by_id):
    """Resolve explicit host module scopes inside one normalized rank/step."""
    import bisect
    from collections import Counter

    launches = Counter(
        by_id[key].get("correlation") for group in calls.values() for _, key in group
    )
    selected = {}
    for marker, layer in markers:
        thread = marker.get("pid"), marker.get("tid")
        if None in thread or marker.get("category") != "user_annotation":
            marker.setdefault("gap", "missing_module_thread")
            continue
        entries = calls.get(thread, ())
        start = marker["start_ns"]
        end = start + marker["duration_ns"]
        left = bisect.bisect_left(entries, (start,))
        right = bisect.bisect_left(entries, (end,))
        for ts, key in entries[left:right]:
            launch = by_id[key]
            if ts + launch["duration_ns"] > end:
                continue
            corr = launch.get("correlation")
            targets = devices.get(corr, ())
            if not targets:
                continue
            if launches[corr] != 1 or len(targets) != 1:
                marker.setdefault("gap", "ambiguous_module_correlation")
                continue
            if ts > targets[0]["start_ns"]:
                marker.setdefault("gap", "dispatch_after_device_start")
                continue
            # Refuse nested/overlapping scopes even when their labels match.
            gid = targets[0]["id"]
            selected[gid] = None if gid in selected else (layer, marker["id"], key)

    for gid, match in selected.items():
        gpu = by_id[gid]
        info = gpu.get("evidence", {})
        if match is None:
            gpu.setdefault("gap", "ambiguous_module_scope")
            continue
        layer, marker, key = match
        if "module_binding" in info or any(
            v is not None and str(v) != layer for v in (gpu.get("layer"), info.get("layer"))
        ):
            gpu.setdefault("gap", "conflicting_module_layer")
            continue
        info = gpu.setdefault("evidence", {})
        info.setdefault("layer", layer)
        info["module_binding"] = dict(marker=marker, launch=key)


def annotate(events, extra):
    """Bind recorded host ranges to unique dispatches. Never infer from nearest time."""
    import bisect
    from collections import defaultdict

    by_id = {e["id"]: e for e in events}
    external = defaultdict(list)
    devices = defaultdict(list)
    calls = defaultdict(list)
    modules = []
    for event in events:
        if event.get("category") in ("cuda_runtime", "cuda_driver", "hip_runtime", "hip_driver"):
            calls[event["pid"], event["tid"]].append((event["start_ns"], event["id"]))
        elif event.get("category") in (
            "kernel",
            "gpu_kernel",
            "gpu_memcpy",
            "gpu_memset",
            "Kernel",
        ):
            if event.get("correlation") not in (None, "-1", "0"):
                devices[event["correlation"]].append(event)
            if event.get("external_id") not in (None, "-1", "0"):
                external[event["external_id"]].append(event)
    for entries in calls.values():
        entries.sort()

    def bind(target, values):
        if not isinstance(values, dict):
            raise ValueError("expected evidence object")
        for key, value in values.items():
            evidence = target.setdefault("evidence", {})
            if isinstance(evidence.get(key), dict) and isinstance(value, dict):
                for field_name, datum in value.items():
                    before = evidence[key].get(field_name)
                    if before is None:
                        evidence[key][field_name] = datum
                    elif datum is not None and before != datum:
                        raise ValueError(f"conflicting {key}.{field_name} for {target['id']}")
            elif key in evidence and evidence[key] != value:
                raise ValueError(f"conflicting {key} evidence for {target['id']}")
            else:
                evidence[key] = value

    for event in events:
        label = event["name"]
        spec = None
        if label.startswith("training-rsi:v1:") and event.get("category") != "gpu_user_annotation":
            spec = json.loads(base64.urlsafe_b64decode(label.split(":", 2)[2]))
        elif "comms" in event:
            info = event["comms"]
            side = (info["op"] or "").lower()
            if side in ("send", "recv", "isend", "irecv"):
                # Group-local P2P sequence numbers are not a shared message identity.
                event["gap"] = "p2p_message_identity_required"
                continue
            spec = {"on": "device", "collective": info}
        if spec is None:
            continue
        on = spec.pop("on")
        if on == "host":
            bind(event, spec)
            continue
        if on == "module":
            layer = spec.get("layer")
            if set(spec) != {"layer"} or not isinstance(layer, str) or not layer.strip():
                raise ValueError("module marker requires only a nonempty layer name")
            modules.append((event, layer))
            continue
        if on != "device":
            raise ValueError("unknown marker target")
        if event.get("category") in ("kernel", "gpu_kernel", "gpu_memcpy", "gpu_memset", "Kernel"):
            targets = [event]
        else:
            targets = external.get(event.get("external_id"), [])
            if not targets:
                entries = calls[event.get("pid"), event.get("tid")]
                start = event["start_ns"]
                left = bisect.bisect_left(entries, (start,))
                right = bisect.bisect_left(entries, (start + event["duration_ns"],))
                targets = [
                    gpu
                    for _, key in entries[left:right]
                    for gpu in devices.get(by_id[key].get("correlation"), [])
                ]
        if len(targets) == 1:
            bind(targets[0], spec)
        else:
            event["gap"] = "missing_or_ambiguous_device_binding"
    for key, values in extra.items():
        bind(by_id[key], values)
    if modules:
        _label_modules(modules, calls, devices, by_id)
    return events


def chrome(stream, categories):
    raw = json.load(stream, parse_float=Decimal)
    events = raw["traceEvents"] if isinstance(raw, dict) else raw
    for index, event in enumerate(events):
        if event.get("ph") != "X" or (categories and event.get("cat") not in categories):
            continue
        args = event.get("args", {})
        yield (
            index,
            dict(
                name=event["name"],
                category=event.get("cat"),
                pid=event.get("pid"),
                tid=event.get("tid"),
                device=field(args, "device", "Device Id", "device_id"),
                stream=field(args, "stream", "Stream Id", "stream_id"),
                correlation=field(args, "correlation", "Correlation ID"),
                **evidence(args),
                step=field(args, "step", "Step Id", "Step ID"),
                rank=field(args, "rank", "Rank ID"),
                start_ns=ns(event["ts"]),
                duration_ns=ns(event["dur"]),
            ),
        )


def kernel_csv(stream):
    rows = csv.DictReader(stream)
    if not {"Start Time(us)", "Duration(us)"}.issubset(rows.fieldnames or []):
        raise ValueError("expected Start Time(us) and Duration(us)")
    for row in rows:
        yield (
            rows.line_num,
            dict(
                name=field(row, "Name", "Op Name", "Type") or "unknown",
                layer=field(row, "Layer", "Layer ID", "layer", "layer_id"),
                rank=field(row, "Rank ID", "Rank Id", "Rank_id", "Rank"),
                device=field(row, "Device_id", "Device ID", "Device Id"),
                stream=field(row, "Stream ID", "Stream Id", "Stream_id"),
                step=field(row, "Step Id", "Step ID", "Step"),
                start_ns=ns(row["Start Time(us)"]),
                duration_ns=ns(row["Duration(us)"]),
            ),
        )


def in_window(rows, label):
    """Use an explicit CPU annotation, not a step number or a nearby kernel."""
    rows = list(rows)
    markers = [
        (index, row)
        for index, row in rows
        if row["category"] == "user_annotation" and row["name"] == label
    ]
    if len(markers) != 1:
        raise ValueError("expected one matching user_annotation")
    index, marker = markers[0]
    start = marker["start_ns"]
    end = start + marker["duration_ns"]
    return ((i, row) for i, row in rows if i != index and start <= row["start_ns"] < end)


def normalize(rows, scope, rank, step=None, serial_streams=False, overlaps=None):
    if not scope.strip() or rank < 0:
        raise ValueError("expected a unique source label and nonnegative rank")
    events = []
    for i, row in rows:
        if row["rank"] is not None and int(row["rank"]) != rank:
            raise ValueError(f"rank mismatch at {i}")
        if row["duration_ns"] < 0:
            raise ValueError(f"negative duration at {i}")
        if step is not None and row["step"] not in (None, step):
            raise ValueError(f"step mismatch at {i}")
        events.append(
            dict(
                row,
                id=f"{scope}:{i}",
                scope=scope,
                rank=rank,
                step=row["step"] or step or "unassigned",
                ms=row["duration_ns"] / 1e6,
                after=[],
            )
        )
    if not events:
        raise ValueError("no matching events")
    events.sort(key=lambda r: r["start_ns"])
    if serial_streams:
        previous = {}
        for row in events:
            if row["stream"] is None or row["device"] is None:
                continue
            if row.get("category") in (
                "cuda_runtime",
                "cuda_driver",
                "hip_runtime",
                "hip_driver",
                "cuda_sync",
                "gpu_user_annotation",
                "cpu_op",
                "user_annotation",
            ):
                continue
            key = row.get("pid"), row.get("context"), row["device"], row["stream"]
            before = previous.get(key)
            if before is not None:
                overlap = before["start_ns"] + before["duration_ns"] - row["start_ns"]
                if overlap > 0:
                    if overlaps is None or overlap >= min(
                        before["duration_ns"], row["duration_ns"]
                    ):
                        raise ValueError(
                            f"overlap on declared serial stream: {before['id']}, {row['id']}"
                        )
                    overlaps.append(
                        {
                            "src": before["id"],
                            "dst": row["id"],
                            "overlap_ns": overlap,
                            "src_start_ns": before["start_ns"],
                            "dst_start_ns": row["start_ns"],
                            "src_duration_ns": before["duration_ns"],
                            "dst_duration_ns": row["duration_ns"],
                        }
                    )
                    before["duration_ns"] -= overlap
                    before["ms"] = before["duration_ns"] / 1e6
                row["after"].append(before["id"])
            previous[key] = row
    return events


if __name__ == "__main__":
    import gc

    # JSON records are acyclic. Avoid rescanning large live arrays on every GC pass.
    gc.disable()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--format", choices=["chrome", "kernel-csv"], required=True)
    parser.add_argument("--scope", required=True, help="Unique label for this capture and rank")
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--step", help="Label a known single-step capture")
    parser.add_argument(
        "--category", action="append", help="Include this Chrome category (repeatable)"
    )
    parser.add_argument(
        "--serial-streams",
        action="store_true",
        help="Connect successive events on each known serial device stream",
    )
    parser.add_argument("--run", help="Shared capture/run identifier for cross-rank joins")
    parser.add_argument(
        "--window-label", help="Keep events starting inside a unique Chrome user_annotation"
    )
    parser.add_argument(
        "--clip-overlaps",
        type=Path,
        metavar="AUDIT",
        help="Explicitly count partial same-stream overlaps once, writing original intervals to a new file",
    )
    parser.add_argument(
        "--annotations", type=Path, help="Additional evidence keyed by normalized event ID"
    )
    args = parser.parse_args()
    try:
        if (args.category or args.window_label) and args.format != "chrome":
            parser.error("--category and --window-label are for Chrome exports")
        if args.clip_overlaps and not args.serial_streams:
            parser.error("--clip-overlaps requires --serial-streams")
        audit = [] if args.clip_overlaps else None
        with args.source.open(encoding="utf-8-sig", newline="") as stream:
            rows = (
                chrome(stream, None if args.window_label else args.category)
                if args.format == "chrome"
                else kernel_csv(stream)
            )
            if args.window_label:
                rows = in_window(rows, args.window_label)
                if args.category:
                    rows = ((i, row) for i, row in rows if row["category"] in args.category)
            events = normalize(rows, args.scope, args.rank, args.step, args.serial_streams, audit)
            if args.run:
                for event in events:
                    event["run"] = args.run
            extra = json.loads(args.annotations.read_text()) if args.annotations else {}
            annotate(events, extra)
            if args.clip_overlaps:
                with args.clip_overlaps.open("x") as log:
                    json.dump(audit, log, allow_nan=False)
            print(json.dumps(events, allow_nan=False))
    except (
        OSError,
        AttributeError,
        ValueError,
        KeyError,
        TypeError,
        InvalidOperation,
        OverflowError,
        csv.Error,
    ) as exc:
        parser.error(str(exc))
