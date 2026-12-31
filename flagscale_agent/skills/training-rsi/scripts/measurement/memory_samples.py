"""Read allocator snapshots in bytes without inferring external usage or device-wide peaks."""

from __future__ import annotations

import hashlib
import json


def peak_changes(before, after, before_devices, after_devices):
    """Compare reported peaks only for identical sources and participating device IDs."""
    result = {}
    for source in sorted(before.keys() | after.keys()):
        a, b = before.get(source, {}), after.get(source, {})
        left, right = set(before_devices), set(after_devices)
        matched = a.keys() & b.keys() & left & right
        result[source] = dict(
            observed_minus_reference_bytes={d: b[d] - a[d] for d in sorted(matched)},
            missing_reference=sorted(left - a.keys()),
            missing_observed=sorted(right - b.keys()),
            unmatched_reference=sorted(a.keys() - matched),
            unmatched_observed=sorted(b.keys() - matched),
        )
    return result


def summarize_changes(changes):
    """Reduce paired differences, never differences between independently sorted peaks."""
    result = {}
    for source, item in changes.items():
        deltas = item["observed_minus_reference_bytes"]
        summary = result[source] = dict(matched_devices=len(deltas))
        if deltas:
            values = deltas.values()
            summary.update(
                minimum_bytes=min(values),
                maximum_bytes=max(values),
                mean_bytes=sum(values) / len(values),
            )
    return result


def pair_reported_peaks(reference, observed, *, details=True):
    """Pair unique explicit peaks by device and source, even for truncated runs."""

    def index(coverage):
        groups = {}
        for device, row in coverage.get("by_device", {}).items():
            for peak in row.get("reported_peaks", ()):
                key = (peak["source"], device)
                groups.setdefault(key, []).append(dict(rank=row["rank"], **peak))
        return groups

    before, after = index(reference), index(observed)
    result = dict(
        diagnostic_only=True,
        note="仅并列同卡同来源的唯一上报，未对齐阶段和工作量。失败前的峰值不能验证每层代价、容量或失败原因。可比测量的差值见 research.compare。",
    )
    for side, coverage in (("reference", reference), ("observed", observed)):
        if not coverage.get("by_device"):
            result[side + "_mapping_error"] = coverage.get("mapping_error", "no participant check")
    pairs, unpaired = [], []
    for source, device in sorted(before.keys() | after.keys()):
        a = before.get((source, device), [])
        b = after.get((source, device), [])
        if len(a) != 1 or len(b) != 1:
            unpaired.append(
                dict(source=source, device=device, reference_count=len(a), observed_count=len(b))
            )
            continue
        pairs.append(dict(device=device, reference=a[0], observed=b[0]))
    result.update(matched_pairs=len(pairs), unpaired_count=len(unpaired))
    if details:
        result.update(pairs=pairs, unpaired=unpaired)
    return result


def _unique(pairs):
    row = {}
    for key, value in pairs:
        if key in row:
            raise ValueError("duplicate memory field")
        row[key] = value
    return row


def sample(event, line):
    """Normalize one rank's explicit counters. Keep peak counters distinct from current values."""
    if not isinstance(event, dict) or not isinstance(event.get("tag"), str) or not event["tag"]:
        raise ValueError("expected a named measurement site")
    values = {}
    for key in (
        "rank",
        "local_rank",
        "step",
        "call",
        "allocated",
        "reserved",
        "max_allocated",
        "max_reserved",
        "device_free",
        "device_total",
    ):
        if key not in ("rank", "allocated") and key not in event:
            continue
        value = event.get(key)
        if type(value) is not int or value < 0:
            raise ValueError(f"invalid {key}")
        values[key] = value
    if event.get("unit", "bytes") not in ("B", "bytes"):
        raise ValueError("expected byte counts")
    counters = {
        key: values.pop(key)
        for key in (
            "allocated",
            "reserved",
            "max_allocated",
            "max_reserved",
            "device_free",
            "device_total",
        )
        if key in values
    }
    if "device_total" in counters and (
        not counters["device_total"] or counters.get("device_free", 0) > counters["device_total"]
    ):
        raise ValueError("invalid device memory counters")
    return dict(
        line=line,
        tag=event["tag"],
        **values,
        bytes=counters,
        GiB={key: value / (1 << 30) for key, value in counters.items()},
    )


def sample_line(raw, line):
    """Read adjacent, separately prefixed memory reports atomically on one physical line."""
    prefix = "TRAINING_RSI_MEM "
    text = raw.decode("utf-8").rstrip(" \t\r\n")
    decoder = json.JSONDecoder(object_pairs_hook=_unique)
    rows = []
    offset = 0
    while True:
        if not text.startswith(prefix, offset):
            raise ValueError("expected memory marker")
        offset += len(prefix)
        while offset < len(text) and text[offset] in " \t":
            offset += 1
        event, offset = decoder.raw_decode(text, offset)
        json.dumps(event, allow_nan=False, ensure_ascii=False).encode()
        rows.append(sample(event, line))
        while offset < len(text) and text[offset] in " \t":
            offset += 1
        if offset == len(text):
            break
    if len(rows) > 1:
        for ordinal, row in enumerate(rows, 1):
            row["ordinal"] = ordinal
    return rows


def scan(stream):
    """Read one endpoint. Skip unrelated lines and preserve malformed marker locations."""
    digest = hashlib.sha256()
    samples, invalid = [], []
    for line, raw in enumerate(stream, 1):
        digest.update(raw)
        if raw.startswith(b"TRAINING_RSI_MEM "):
            try:
                samples.extend(sample_line(raw, line))
            except (ValueError, TypeError, OverflowError, RecursionError):
                invalid.append(line)
    return dict(
        sha256=digest.hexdigest(),
        diagnostic_only=True,
        observed_ranks=sorted({r["rank"] for r in samples}),
        samples=samples,
        invalid_marker_lines=invalid,
    )


def _rank_map(check, devices, hosts):
    if not isinstance(check, dict) or check.get("ok") is not True:
        raise ValueError("missing or unsuccessful participant check")
    members = check.get("participants")
    world = check.get("world")
    if (
        type(world) is not int
        or world < 1
        or not isinstance(members, list)
        or len(members) != world
        or world != len(devices)
    ):
        raise ValueError("incomplete participant check")
    ranks, local = {}, set()
    for entry in members:
        if not isinstance(entry, dict):
            raise ValueError("invalid participant")
        rank, slot = entry.get("rank"), entry.get("local_rank")
        host, device = entry.get("hostname"), entry.get("device")
        if (
            type(rank) is not int
            or not 0 <= rank < world
            or rank in ranks
            or type(slot) is not int
            or slot < 0
            or not isinstance(host, str)
            or not host
            or host not in hosts
            or (host, slot) in local
            or not isinstance(device, str)
            or ("world" in entry and (type(entry["world"]) is not int or entry["world"] != world))
        ):
            raise ValueError("invalid or conflicting rank, host or local rank")
        local.add((host, slot))
        ranks[rank] = dict(device=device, hostname=host, local_rank=slot)
    if (
        {v["device"] for v in ranks.values()} != set(devices)
        or len(set(devices)) != world
        or {v["hostname"] for v in ranks.values()} != hosts
    ):
        raise ValueError("participant devices or hosts differ from submission and receipts")
    return ranks


def correlate(devices, hosts, checks, samples, peaks):
    """Match only explicit identities. A snapshot maximum is not a reported peak."""
    result = dict(diagnostic_only=True, device_count=len(devices))
    try:
        if not checks:
            raise ValueError("no participant check")
        ranks = _rank_map(checks[0][2], devices, set(hosts.values()))
        for _, _, check in checks[1:]:
            if _rank_map(check, devices, set(hosts.values())) != ranks:
                raise ValueError("conflicting participant checks")
    except ValueError as exc:
        return dict(result, mapping_error=str(exc))
    by_device = {entry["device"]: dict(rank=rank, **entry) for rank, entry in ranks.items()}
    invalid = []
    for node, item in samples:
        entry = ranks.get(item["rank"])
        if (
            not entry
            or entry["hostname"] != hosts[node]
            or item.get("local_rank", entry["local_rank"]) != entry["local_rank"]
        ):
            invalid.append(dict(endpoint=node, line=item["line"], reason="sample identity"))
            continue
        row = by_device[entry["device"]]
        row["sample_count"] = row.get("sample_count", 0) + 1
        prior = row.get("largest_sampled_allocation")
        if not prior or item["bytes"]["allocated"] > prior["bytes"]["allocated"]:
            row["largest_sampled_allocation"] = dict(endpoint=node, **item)
        free = item["bytes"].get("device_free")
        if free is not None:
            prior = row.get("least_sampled_device_free")
            if not prior or free < prior["bytes"]["device_free"]:
                row["least_sampled_device_free"] = dict(endpoint=node, **item)
    # A collector can print other devices' reported peaks. Keep its endpoint
    # and each separate source, without attributing peaks to the collector.
    for node, line, event in peaks:
        device, size, source = event.get("device"), event.get("bytes"), event.get("source")
        if (
            not isinstance(device, str)
            or device not in by_device
            or type(size) is not int
            or size < 0
            or not isinstance(source, str)
            or not source
        ):
            invalid.append(dict(endpoint=node, line=line, reason="peak identity or units"))
            continue
        by_device[device].setdefault("reported_peaks", []).append(
            dict(endpoint=node, line=line, bytes=size, GiB=size / (1 << 30), source=source)
        )
    free_observations = [
        dict(device=device, **row["least_sampled_device_free"])
        for device, row in by_device.items()
        if "least_sampled_device_free" in row
    ]
    if free_observations:
        result["device_free_scope"] = dict(
            sampled_devices=len(free_observations),
            minimum_sample=min(free_observations, key=lambda x: x["bytes"]["device_free"]),
            note="Samples only. Device free, reserved cache and allocator peaks have different "
            "scopes. Neither total minus peak nor sampled free gives a future allocation limit.",
        )
    return dict(
        result,
        checks=[dict(endpoint=node, line=line) for node, line, _ in checks],
        by_device=by_device,
        sampled_devices=sum("sample_count" in row for row in by_device.values()),
        devices_reporting_peak=sum("reported_peaks" in row for row in by_device.values()),
        rejected=invalid,
    )
