"""Extract rank-local error locations from a binary log without deciding causality."""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from decimal import Decimal

_RANK = re.compile(r"^\s*\[rank\s*(\d+)\]\s*:?\s*", re.I)
_FRAME = re.compile(r'File "([^"]+)", line (\d+)(?:, in ([\w.<>]+))?')
_EXCEPTION = re.compile(r"^([\w.]*(?:Error|Exception))(?::|$)")
_TRITON_OOM = re.compile(r"RuntimeError:\s*Triton Error \[CUDA\]:\s*out of memory\.?", re.I)
_MEMORY = re.compile(r"\bout of memory\b", re.I)
_ALLOCATOR = re.compile(
    r"memory allocation failed with OOM on device (\d+) while trying to allocate "
    r"(\d+) bytes \(free: (\d+), total: (\d+)\)"
)
_WARNING_TIME = re.compile(r"^\[W(\d{4} \d\d:\d\d:\d\d(?:\.\d+)?)\s+")
_CUDA = re.compile(r"^Cuda failure (\d+)", re.I)
_CUDA_OOM_STATUS = re.compile(r"Cuda failure 2 'out of memory'", re.I)
_ADDRESS_WARNING = re.compile(
    r"(?:\[W[^\]\r\n]*socket\.cpp:\d+\]\s+)?\[c10d\] The IPv[46] network addresses of "
    r"\([^()\r\n]+, \d+\) cannot be retrieved \(gai error: -?\d+ - [^\r\n]+\)\."
)
_CALLOC = re.compile(r"Failed to CUDA calloc( async)? ([0-9]{1,20}) bytes")
_SHM_ENOSPC = re.compile(
    r"Error while creating shared memory segment /dev/shm/[^/\s]+ "
    r"\(size [0-9]+\), error: No space left on device \(28\)"
)
_VERB = re.compile(
    r"^Call to (ibv_[a-z0-9_]+) failed with (\d{1,10}) [^,\n]*, "
    r"on dev ([a-zA-Z0-9_.-]+):(\d{1,6})(?=,|$)"
    r"(?:, curr state ([A-Z_]+), next state ([A-Z_]+)(?=,|$))?"
)
_WATCHDOG = re.compile(
    r"^(?:\[E[^]]*ProcessGroupNCCL[^]]*\]\s*)?"
    r"\[PG (?:ID \d+ )?GUID (\d+)(?:\(([^)]*)\))? Rank (\d+)\]\s*"
    r"Watchdog caught collective operation timeout:\s*WorkNCCL\("
    r"SeqNum=(\d+), OpType=([\w.]+), NumelIn=(\d+), NumelOut=(\d+), Timeout\(ms\)=(\d+)\)"
    r"(?: ran for (\d+) milliseconds)?"
)
_SIZE = r"(\d+(?:\.\d+)?) (bytes?|[KMGT]i?B)"
_FIELDS = {
    key: re.compile(expr, re.I)
    for key, expr in {
        "request": "tried to allocate " + _SIZE,
        "capacity": "total capacity of " + _SIZE,
        "free": "of which " + _SIZE + " is free",
        "process": "this process has " + _SIZE + " memory in use",
        "torch_allocated": _SIZE + " is allocated by PyTorch",
        "torch_reserved_unused": _SIZE + " is reserved by PyTorch but unallocated",
    }.items()
}


def printed_losses(reference, observed):
    """Join unique printed losses by iteration for diagnostics, including partial runs."""

    def index(endpoints):
        result = defaultdict(list)
        for node, endpoint in endpoints.items():
            for row in endpoint.get("printed_iterations", []):
                if "loss" in row:
                    result[row["iteration"]].append(
                        dict(endpoint=node, line=row["line"], loss=row["loss"])
                    )
        return result

    before, after = index(reference), index(observed)
    rows = []
    for i in sorted(before.keys() | after.keys()):
        left, right = before.get(i, []), after.get(i, [])
        item = dict(iteration=i, reference=left, observed=right)
        if len(left) == len(right) == 1:
            delta = Decimal(str(right[0]["loss"])) - Decimal(str(left[0]["loss"]))
            item["observed_minus_reference"] = str(delta)
        rows.append(item)
    return dict(diagnostic_only=True, printed_only=True, iterations=rows)


def watchdog_coverage(endpoints, world_ranks=None):
    """Count direct reports only. A checked world does not identify PG members."""
    keys = ("group_guid", "group_name", "sequence", "operation", "timeout_ms")
    groups = defaultdict(list)
    for endpoint in endpoints.values():
        for event in endpoint["collective_timeouts"]:
            groups[tuple(event[k] for k in keys)].extend(event["reports"])
    rows = []
    for key, reports in groups.items():
        groups_by_rank = defaultdict(set)
        ranks_by_group_rank = defaultdict(set)
        for report in reports:
            rank = report["rank"]
            if rank is not None:
                groups_by_rank[rank].add(
                    (report["group_rank"], report["numel_in"], report["numel_out"])
                )
                ranks_by_group_rank[report["group_rank"]].add(rank)
        ranks = set(groups_by_rank)
        ambiguous = {
            rank
            for rank, values in groups_by_rank.items()
            if len(values) != 1 or any(len(ranks_by_group_rank[v[0]]) != 1 for v in values)
        }
        counted = ranks - ambiguous
        if world_ranks is not None:
            counted.intersection_update(world_ranks)
        values = [next(iter(groups_by_rank[r])) for r in counted]
        row = dict(zip(keys, key))
        row.update(
            reported_world_ranks=sorted(ranks),
            unlabelled_reports=sum(r["rank"] is None for r in reports),
            ambiguous_world_ranks=sorted(ambiguous),
            group_membership=None,
            numel_scope="Distinct unambiguous labelled reports only. No traffic inferred for other ranks.",
            counted_world_ranks=sorted(counted),
            observed_numel_in=sum(v[1] for v in values) if values else None,
            observed_numel_out=sum(v[2] for v in values) if values else None,
        )
        if world_ranks is not None:
            row.update(
                world_size=len(world_ranks),
                world_ranks_without_report=sorted(set(world_ranks) - ranks),
                outside_world=sorted(ranks - set(world_ranks)),
            )
        rows.append(row)
    return rows


_STRING = re.compile(r"'(?:[^'\\]|\\.)*'" r'|"(?:[^"\\]|\\.)*"')


def _cuda_print(raw, split_stream):
    """Read a plain warning or a literal traceback list. Never interpret expressions."""
    stream, body = split_stream(raw) if split_stream else (None, raw)
    text = body.decode(errors="surrogateescape").strip()
    if match := re.fullmatch(r"WARNING:[\w.]+:\s*(CUDA out of memory\..*)", text):
        return stream, match[1], None
    if not text.startswith(("['Traceback (", '["Traceback (')) or not text.endswith("]"):
        return None
    # Require a flat list of quoted strings. Only read explicit frame markers,
    # never the source lines, messages, or paths as part of a diagnostic.
    parts, offset = [], 1
    while offset < len(text) - 1:
        token = _STRING.match(text, offset)
        if not token:
            return None
        parts.append(token[0][1:-1])
        offset = token.end()
        if offset < len(text) - 1:
            if not text.startswith(", ", offset):
                return None
            offset += 2
    if not parts or parts[0] != r"Traceback (most recent call last):\n":
        return None
    error = re.fullmatch(
        r"torch(?:\.cuda)?\.OutOfMemoryError: (CUDA out of memory\..*)\\n", parts[-1]
    )
    if not error:
        return None
    frames = []
    for part in parts[1:-1]:
        frame = _FRAME.match(part.lstrip().replace(r"\"", '"'))
        if frame and frame[3]:
            try:
                frames.append((frame[3], int(frame[2])))
            except ValueError:
                return None
    return stream, error[1], frames


def _cuda_summary(reports, call_paths):
    """Match identical printed text, never infer ranks, updates or unique failures."""
    first, pairs, requests, sites = {}, defaultdict(list), set(), set()
    warnings = 0
    for event, (stream, message, frames) in reports:
        printing = "warning" if frames is None else "traceback"
        event["cuda_print"] = printing
        if stream is not None:
            event["stream"] = stream
            first.setdefault(stream, event["line"])
            pairs[stream, message].append(event)
        if request := _FIELDS["request"].search(message):
            requests.add(f"{request[1]} {request[2]}")
        if frames is None:
            warnings += 1
        elif frames:
            sites.add(frames[-1])
            path = tuple(name for name, _ in frames)
            event["call_path"] = call_paths.setdefault(path, len(call_paths))
    matched = 0
    for group in pairs.values():
        if [e["cuda_print"] for e in group] == ["warning", "traceback"]:
            group[1]["matching_warning_line"] = group[0]["line"]
            matched += 1
    return dict(
        first_line=reports[0][0]["line"],
        warning_lines=warnings,
        traceback_lines=len(reports) - warnings,
        streams=len(first),
        first_line_by_stream=first,
        same_message_pairs=matched,
        requests=sorted(requests),
        sites=[dict(function=f, line=n) for f, n in sorted(sites)],
    )


def scan(stream, *, details=True, split_stream=None):
    """Scan once. Line numbers start at one. Keep reported units and decimal precision."""
    digest = hashlib.sha256()
    events, frames, counts = [], {}, Counter()
    locations = defaultdict(set)
    stacks = {}
    exceptions = defaultdict(set)
    allocator_lines = defaultdict(list)
    allocator_requests = defaultdict(Counter)
    cuda_reports = []
    cuda_oom_status = {}
    failed_calls = []
    verbs = []
    timeouts = {}
    for number, raw in enumerate(stream, 1):
        digest.update(raw)
        text = raw.decode("utf-8", errors="replace").strip()
        prefix = _RANK.match(text)
        rank = int(prefix[1]) if prefix else None
        if prefix:
            text = text[prefix.end() :]
        if text.startswith("Traceback ("):
            frames.pop(rank, None)
            continue
        frame = _FRAME.match(text)
        if frame:
            frames.setdefault(rank, []).append(
                dict(file=frame[1], line=int(frame[2]), function=frame[3], log_line=number)
            )
            continue
        error = _EXCEPTION.match(text)
        cuda = _CUDA.match(text)
        allocation = _ALLOCATOR.search(text)
        signals = []
        if match := _CALLOC.fullmatch(text):
            failed_calls.append(
                dict(
                    line=number,
                    rank=rank,
                    operation="calloc",
                    asynchronous=bool(match[1]),
                    request_bytes=match[2],
                )
            )
            signals.append("cuda_allocation_call_error")
        if match := _VERB.match(text):
            operation, code, device, port, before, after = match.groups()
            verbs.append(
                dict(
                    line=number,
                    rank=rank,
                    operation=operation,
                    error_code=int(code),
                    interface=device,
                    port=int(port),
                    before=before,
                    after=after,
                )
            )
            signals.append("rdma_call_error")
        if match := _WATCHDOG.match(text):
            guid, group, local_rank, seq, op, size_in, size_out, limit, elapsed = match.groups()
            # Variable-split collectives can have different local tensor sizes.
            key = (guid, group, seq, op, limit)
            info = timeouts.setdefault(
                key,
                dict(
                    group_guid=int(guid),
                    group_name=group,
                    sequence=int(seq),
                    operation=op,
                    timeout_ms=int(limit),
                    reports=[],
                ),
            )
            info["reports"].append(
                dict(
                    line=number,
                    rank=rank,
                    group_rank=int(local_rank),
                    numel_in=int(size_in),
                    numel_out=int(size_out),
                    elapsed_ms=int(elapsed) if elapsed else None,
                )
            )
            signals.append("collective_timeout")
        if error:
            signals.append(error[1])
            if rank is not None:
                exceptions[error[1]].add(rank)
        if text == "OSError: AF_UNIX path too long":
            signals.append("unix_socket_path_too_long")
        if text.startswith(
            "Exception: Failed to write dataset materials to the data cache directory."
        ):
            signals.append("dataset_cache_write_failed")
        if _SHM_ENOSPC.fullmatch(text):
            signals.append("shm_enospc")
        if _ADDRESS_WARNING.fullmatch(text):
            signals.append("c10d_address_warning")
        if cuda:
            signals.append("Cuda failure " + cuda[1])
            # Backend status lines can follow a DistBackendError with no
            # Python OutOfMemoryError. Keep them distinct from allocator warnings.
            if rank is not None and _CUDA_OOM_STATUS.fullmatch(text):
                cuda_oom_status.setdefault(rank, number)
        if _MEMORY.search(text):
            signals.append("out of memory")
        if allocation:
            signals.append("allocator_oom")
            allocator_lines[rank].append(number)
            allocator_requests[allocation[2]][rank] += 1
        if not signals:
            continue
        counts.update(signals)
        event = dict(rank=rank, line=number, signals=signals)
        if "out of memory" in signals and (report := _cuda_print(raw, split_stream)):
            cuda_reports.append((event, report))
        # Never attach an endpoint's unlabelled stack frame to a labelled rank.
        if error and rank in frames:
            trace = frames.pop(rank)
            event["frame"] = trace[-1]
            if rank is not None:
                frame = event["frame"]
                # Preserve the exception class. Do not promote allocator warnings or
                # other RuntimeErrors at the same launch site to an OOM diagnosis.
                reason = "triton_cuda_oom" if _TRITON_OOM.fullmatch(text) else None
                locations[error[1], frame["file"], frame["line"], frame["function"], reason].add(
                    rank
                )
                path = tuple((f["file"], f["line"], f["function"]) for f in trace)
                key = error[1], path
                if key not in stacks:
                    stacks[key] = dict(
                        error=error[1], calls=[f["function"] for f in trace], reports=[]
                    )
                report = dict(rank=rank, first_frame_line=trace[0]["log_line"], error_line=number)
                if details:
                    event["stack"] = trace
                stacks[key]["reports"].append(report)
        if details:
            memory = {
                key: dict(value=match[1], unit=match[2])
                for key, pattern in _FIELDS.items()
                if (match := pattern.search(text))
            }
            if allocation:
                event["device_index"] = int(allocation[1])
                if stamp := _WARNING_TIME.match(text):
                    event["warning_local_stamp"] = stamp[1]
                memory.update(
                    {
                        key: dict(value=value, unit="bytes")
                        for key, value in zip(
                            ("request", "free", "capacity"), allocation.groups()[1:]
                        )
                    }
                )
            if memory:
                event["memory"] = memory
            events.append(event)
    result = dict(output_sha256=digest.hexdigest(), signal_lines=dict(counts))
    if cuda_oom_status:
        result["cuda_oom_status"] = [
            dict(rank=rank, first_line=line) for rank, line in cuda_oom_status.items()
        ]
    if verbs:
        result["rdma_call_errors"] = verbs
    if failed_calls:
        result["cuda_allocation_call_errors"] = failed_calls
    if cuda_reports:
        call_paths = {}
        result["cuda_oom"] = _cuda_summary(cuda_reports, call_paths)
        if details and call_paths:
            result["cuda_call_paths"] = [list(path) for path in call_paths]
    result["collective_timeouts"] = list(timeouts.values())
    result["exception_stacks"] = list(stacks.values())
    result["exception_ranks"] = {error: sorted(ranks) for error, ranks in exceptions.items()}
    result["allocator_oom"] = [
        dict(rank=rank, first_line=lines[0], last_line=lines[-1], count=len(lines))
        for rank, lines in allocator_lines.items()
    ]
    if allocator_requests:
        result["allocator_requests"] = [
            dict(
                request_bytes=size,
                warning_lines=sum(counts.values()),
                rank_labels=sorted(r for r in counts if r is not None),
                unlabelled_lines=counts[None],
            )
            for size, counts in allocator_requests.items()
        ]
    result["exception_sites"] = [
        dict(
            error=error,
            file=file,
            line=line,
            function=function,
            ranks=sorted(ranks),
            **({"reason": reason} if reason else {}),
        )
        for (error, file, line, function, reason), ranks in locations.items()
    ]
    if details:
        result["events"] = events
    return result
