"""Verify local evidence of a terminal attempt. No resource or ledger mutations."""

from __future__ import annotations

import hashlib
import re
from importlib import import_module
from pathlib import Path

from .endpoints import evidence as endpoint_paths, workspace_file
from .measurements import STUDY, joined_implementation, parse, steps, terminal
from .receipts import read_receipt
from .store import SCRIPTS, device_group, objects

failure = import_module(SCRIPTS + "measurement.failure_evidence")
memory = import_module(SCRIPTS + "measurement.memory_samples")
printed_memory = import_module(SCRIPTS + "measurement.megatron_memory")
marker_events = import_module(SCRIPTS + "measurement.marker_events")
identity = import_module(SCRIPTS + "measurement.implementation_identity")
timers = import_module(SCRIPTS + "measurement.megatron_timers")
arguments = import_module(SCRIPTS + "measurement.megatron_arguments")
group_probe = import_module(SCRIPTS + "resources.group_probe")


def with_progress(
    stream,
    observations,
    *,
    endpoint=None,
    device_events=None,
    printed=None,
    snapshots=None,
    manifest=None,
):
    """Index printed markers only. Failed runs never enter the measurement table."""
    checks, samples, peaks = device_events if device_events is not None else ([], [], [])
    ranks = set()
    prior = None
    observed_event = observed_header = None
    for number, raw in enumerate(stream, 1):
        yield raw
        if b"RSI_IMPLEMENTATION" in raw and b"TRAINING_RSI" in raw:
            label, body = marker_events.split_stream(raw)
            if label:
                body = body.lstrip(b" \t")
            if pair := joined_implementation(body.decode("utf-8", errors="replace")):
                if manifest is not None:
                    manifest.add(pair[0])
                observations.setdefault("implementations", []).append(
                    dict(line=number, digest=pair[1]["digest"])
                )
                observations.setdefault("joined_implementation_lines", []).append(number)
                continue
        if manifest is not None and raw.startswith(
            (b"RSI_IMPLEMENTATION ", b"RSI_IMPLEMENTATION\t")
        ):
            try:
                for event in marker_events.decode_line(raw, "RSI_IMPLEMENTATION"):
                    manifest.add(event)
            except (ValueError, RecursionError, OverflowError):
                manifest.invalid = True
            continue
        try:
            if (
                b"RuntimeWarning:" in raw
                and b"found in sys.modules after import of package" in raw
                and b"prior to execution" in raw
            ):
                observations.setdefault("preimport_warning_line", number)
            if snapshots is not None and b"memory (MB) | allocated:" in raw:
                _, body = marker_events.split_stream(raw)
                if snapshot := printed_memory.reading(body, number):
                    snapshots.append(snapshot)
                    continue
            if raw.startswith(b"TRAINING_RSI_CHECK "):
                checks.append((endpoint, number, parse(raw.partition(b" ")[2])))
                continue
            if raw.startswith(b"TRAINING_RSI_LOCAL "):
                row = parse(raw.partition(b" ")[2])
                if not (
                    isinstance(row, dict)
                    and row.keys() == {"rank", "iteration", "updated"}
                    and type(row["rank"]) is int
                    and row["rank"] >= 0
                    and type(row["iteration"]) is int
                    and row["iteration"] > 0
                    and type(row["updated"]) is bool
                ):
                    raise ValueError("invalid diagnostic finish")
                observations.setdefault("diagnostic_local_finishes", []).append(
                    dict(line=number, **row)
                )
                continue
            if raw.startswith(b"TRAINING_RSI_MEM "):
                for item in memory.sample_line(raw, number):
                    samples.append((endpoint, item))
                    ranks.add(item["rank"])
                    group = observations.setdefault("allocator_samples", {})
                    site = group.setdefault(item["tag"], dict(count=0))
                    site["count"] += 1
                    previous = site.get("largest_observed_allocation")
                    if not previous or item["bytes"]["allocated"] > previous["bytes"]["allocated"]:
                        site["largest_observed_allocation"] = item
                continue
            if match := re.match(rb"^(TRAINING_RSI_[A-Z0-9_]+_(?:ERROR|FAILED))(?:\s|$)", raw):
                reports = observations.setdefault("reported_collection_errors", {})
                label = match[1].decode("ascii")
                item = reports.setdefault(label, dict(first_line=number, count=0))
                item["count"] += 1
                continue
            if raw.startswith(b"TRAINING_RSI "):
                decoded = marker_events.decode_line(raw)
                if len(decoded) > 1:
                    observations.setdefault("multi_event_lines", []).append(
                        dict(line=number, count=len(decoded))
                    )
                for event in decoded:
                    kind = event.get("kind")
                    if kind in ("initial_identity", "replica_microbatch", "update"):
                        counts = observations.setdefault("identity_records", {})
                        counts[kind] = counts.get(kind, 0) + 1
                        if kind == "initial_identity":
                            counts.setdefault("first_identity_line", number)
                        elif (
                            isinstance(event.get("initial_id"), str) and event["initial_id"].strip()
                        ):
                            counts["rows_with_id"] = counts.get("rows_with_id", 0) + 1
                    if event.get("kind") == "implementation":
                        if manifest is not None and "files_sha256" in event:
                            manifest.add(event)
                        digest = event.get("digest")
                        if not isinstance(digest, str) or not digest.strip():
                            raise ValueError("invalid implementation digest")
                        observations.setdefault("implementations", []).append(
                            dict(line=number, digest=digest)
                        )
                    elif event.get("kind") == "peak":
                        peaks.append((endpoint, number, event))
                    elif event.get("kind") == "update":
                        if type(event.get("iteration")) is not int:
                            raise ValueError("invalid iteration")
                        updated = event.get("updated")
                        observations["last_update_event"] = dict(
                            line=number,
                            iteration=event["iteration"],
                            updated=updated if type(updated) is bool else None,
                        )
                        if updated is True and event["iteration"] > 0:
                            observed_event = observations["last_update_event"]
                continue
            elif raw.startswith(b"{") and b'"step_ms"' in raw:
                try:
                    row = parse(raw)
                except ValueError:
                    continue
                if isinstance(row, dict) and type(row.get("iteration")) is int:
                    observations["jsonl_step_line"] = number
                continue
            elif timers.is_header(raw):
                observations.setdefault("max_timer_header_lines", []).append(number)
                continue
            elif b"elapsed time per iteration (ms)" in raw:
                row = next(steps.extract([raw.decode()]), None)
                if row is None:
                    continue
                row["line"] = number
                if printed is not None:
                    printed.append(row)
                if prior:
                    pair = next(steps.intervals((prior, row)), None)
                    if pair is not None:
                        observations.setdefault("first_adjacent_headers", pair)
                prior = row
                item = dict(line=number, iteration=row["iteration"], skipped=row.get("skipped"))
                if row.get("step_ms", 0) > 0:
                    # A timing line may summarize an interval. Keep the same-line fields,
                    # without extrapolating to any other rank or assigning an update ID.
                    item["printed_interval"] = {
                        k: row[k]
                        for k in (
                            "step_ms",
                            "consumed",
                            "samples",
                            "loss",
                            "grad_norm",
                            "skips",
                            "nan",
                        )
                        if k in row
                    }
                label, _ = marker_events.split_stream(raw)
                if label:
                    item["stream"] = label
                field = "last_iteration_header"
            else:
                continue
            if type(item["iteration"]) is not int:
                raise ValueError("invalid iteration")
            observations[field] = item
            if (
                item.get("skipped") is False
                and item["iteration"] > 0
                and "printed_interval" in item
            ):
                observed_header = item
        except (ValueError, TypeError, OverflowError, RecursionError):
            if raw.startswith(b"TRAINING_RSI_CHECK "):
                checks.append((endpoint, number, None))
            observations.setdefault("invalid_marker_lines", []).append(number)
    if ranks:
        observations["allocator_sample_ranks"] = sorted(ranks)
    # Keep eligibility for investigation after a *different* skipped step.
    # Prefer explicit markers to printed headers, never reinterpret skipped work.
    current = observations.get("last_update_event") or observations.get("last_iteration_header")
    prior_success = observed_event if "last_update_event" in observations else observed_header
    if prior_success and current and prior_success["iteration"] < current["iteration"]:
        observations["earlier_update_observation"] = prior_success


def _verified_log_path(store, attempt, node, receipt):
    job = attempt["jobs"][node]
    argv_hash = hashlib.sha256(b"\0".join(s.encode() for s in job["argv"])).hexdigest()
    if receipt.get("argv_sha256") != argv_hash:
        raise ValueError(f"{node}: command differs from submission")
    return workspace_file(store.root, Path(receipt["path"]).with_name("output.log"))


def _inspect_endpoint(
    store,
    attempt,
    node,
    receipt,
    *,
    details=False,
    include_printed=False,
    markers=None,
    device_events=None,
    argument_tables=None,
    manifests=None,
):
    path = _verified_log_path(store, attempt, node, receipt)
    progress = {}
    snapshots = []
    printed = [] if details or include_printed else None
    index = marker_events.MarkerIndex(markers) if markers is not None else None
    with path.open("rb") as stream:
        raw = index.index(stream) if index else stream
        if argument_tables is not None:
            table = argument_tables[node] = arguments.ArgumentTable()
            raw = table.index(raw, split_stream=marker_events.split_stream)
        lines = with_progress(
            raw,
            progress,
            endpoint=node,
            device_events=device_events,
            printed=printed,
            snapshots=snapshots,
            manifest=manifests.setdefault(node, identity.ManifestIndex())
            if manifests is not None
            else None,
        )
        evidence = failure.scan(lines, details=details, split_stream=marker_events.split_stream)
    if evidence["output_sha256"] != receipt.get("output_sha256"):
        raise ValueError(f"{node}: log digest missing or changed")
    result = dict(
        exit_code=receipt["exit_code"],
        path=str(path.relative_to(store.root)),
        reported_progress=progress,
        **evidence,
    )
    if snapshots:
        result["printed_memory_mb"] = snapshots
    if oom := result.get("cuda_oom"):
        first = oom.pop("first_line_by_stream")
        header = progress.get("last_iteration_header", {})
        stream = header.get("stream")
        if stream in first:
            # Physical order in one labelled log stream, not a causal or step assignment.
            oom["same_stream_as_last_header"] = dict(
                stream=stream,
                header_line=header["line"],
                iteration=header["iteration"],
                first_oom_line=first[stream],
            )
    if index:
        result["marker_events"] = index.events
    if printed:
        result["printed_iterations"] = printed
    queries = {}
    for marker, action in (
        ("allocator_sample_ranks", "memory_samples"),
        ("first_adjacent_headers", "intervals"),
        ("max_timer_header_lines", "timers"),
    ):
        if marker in progress:
            queries[action] = {"tool": "measure", "action": action, "log": result["path"]}
    if queries:
        progress["read_only_queries"] = queries
    if details:
        result.update(
            receipt_sha256=receipt["sha256"],
            argv_sha256=receipt["argv_sha256"],
            submitted_ns=receipt.get("submitted_ns"),
            finished_ns=receipt.get("finished_ns"),
            host=receipt.get("host"),
        )
    return result


def interval_scan(path):
    reader = import_module(SCRIPTS + "measurement.interval_diagnostics")
    with path.open("rb") as stream:
        return reader.scan(
            stream, steps=steps, markers=marker_events, joined_implementation=joined_implementation
        )


def marker_review(store, experiment):
    """Expose concurrent marker problems after a rejected measurement, without scoring."""
    attempt, settled = terminal(store, experiment)
    counts, invalid, aggregate = {}, {}, {}
    losses = 0
    for node, receipt in settled["data"]["receipts"].items():
        report = interval_scan(_verified_log_path(store, attempt, node, receipt))
        if report["sha256"] != receipt.get("output_sha256"):
            raise ValueError(f"{node}: log digest missing or changed")
        counts[node] = report["marker_counts"]
        losses += counts[node].get("update_loss", {}).get("count", 0)
        for event in report["explicit_spans"]:
            if event.get("unbound") == "invalid_counts":
                invalid.setdefault(node, []).append(event["line"])
            elif type(event["loss_steps"]) is int and event["loss_steps"] > 1:
                aggregate.setdefault(node, []).append(event["line"])
    review = dict(experiment=experiment, marker_counts=counts, diagnostic_only=True)
    if invalid:
        review["invalid_span_lines"] = invalid
    if aggregate and not losses:
        review["aggregate_loss_lines"] = aggregate
        review["missing_update_loss"] = (
            "发现跨步损失且各端均未见 update_loss。包括预热在内，每步需独立记录全局归约损失。"
            "不可从累计打印值反推。"
        )
    return review


def timer_query(store, *, log=None, experiment=None, window=None, symbols=None):
    """An explicit single log stays local. An experiment query rechecks each endpoint."""
    if bool(log) == bool(experiment):
        raise ValueError("timers requires exactly one of log or experiment")
    if log:
        path = workspace_file(store.root, log)
        with path.open("rb") as stream:
            result = timers.scan(stream, window, symbols)
        relative = path.relative_to(store.root)
        scope = dict(
            log=str(relative),
            other_logs_checked=False,
            note="只查本文件。计时表可能由其他执行端打印。全作业查询传 experiment 代替 log。",
        )
        parts = relative.parts
        if len(parts) == 5 and parts[:2] == ("search", "runs") and parts[4] == "output.log":
            _, _, name, node, _ = parts
            try:
                attempt = store.lookup(f"attempt/{name}@1")["data"]
            except ValueError:
                attempt = {}
            if node in attempt.get("jobs", {}):
                query = dict(tool="measure", action="timers", experiment=name)
                if window is not None:
                    query["window"] = window
                if symbols is not None:
                    query["symbols"] = symbols
                scope.update(
                    endpoint=node,
                    unchecked_endpoints=sorted(set(attempt["jobs"]) - {node}),
                    read_only_query=query,
                )
        return dict(query_scope=scope, **result)
    # Reject invalid filters even when all receipts are missing.
    timers.scan((), window, symbols)
    attempt = store.lookup(f"attempt/{experiment}@1")["data"]
    if not attempt.get("jobs"):
        raise ValueError("timers by experiment requires a native submission")
    settled = store.describe(f"settled/{experiment}")
    receipts = settled["data"]["receipts"]
    expected = set(attempt["jobs"])
    if expected != set(attempt["endpoints"]) or set(receipts) - expected:
        raise ValueError("unexpected receipt or inconsistent submission endpoints")
    checked, errors = {}, {}
    for node in sorted(expected):
        try:
            if node not in receipts:
                raise ValueError("missing terminal receipt")
            receipt = receipts[node]
            if read_receipt(store.root, receipt["path"], experiment, node, native=True) != receipt:
                raise ValueError("terminal receipt changed")
            path = _verified_log_path(store, attempt, node, receipt)
            with path.open("rb") as stream:
                data = timers.scan(stream, window, symbols)
            if data["sha256"] != receipt.get("output_sha256"):
                raise ValueError("log digest missing or changed")
            checked[node] = dict(
                log=str(path.relative_to(store.root)), exit_code=receipt["exit_code"], **data
            )
        except (OSError, KeyError, ValueError, TypeError, OverflowError) as exc:
            errors[node] = str(exc)
    return dict(
        diagnostic_only=True,
        attempt=f"attempt/{experiment}@1",
        settled=settled["ref"],
        expected_endpoints=sorted(expected),
        all_logs_verified=not errors,
        unverified_endpoints=errors,
        header_counts={n: len(v["header_lines"]) for n, v in checked.items()},
        selected_table_counts={n: v["selected_tables"] for n, v in checked.items()},
        note="按日志打印端分列。缺失或校验失败不计零。打印端无法确定各计时项最大值所在的 rank。",
        endpoints=checked,
    )


_TRANSPORT_SIGNALS = ("unix_socket_path_too_long", "shm_enospc", "c10d_address_warning")


def _pending_signals(root, receipt_path):
    """Summarize complete lines in one local transport tail. No live text enters the ledger."""
    folder = (root / receipt_path).parent
    try:
        if folder.resolve(strict=True) != folder or root not in folder.parents:
            return {}
        receipt = root / receipt_path
        if receipt.is_symlink() or receipt.exists():
            return {}  # The receipt channel takes precedence, even during a rename.
        paths = list(folder.glob("partial-*.log"))
        if len(paths) != 1:
            return {}
        with workspace_file(root, paths[0]).open("rb") as stream:
            start = max(0, stream.seek(0, 2) - 65536)
            stream.seek(start)
            chunk = stream.read(65536)
        if start:
            chunk = chunk.partition(b"\n")[2]
        lines = chunk.split(b"\n")[:-1]
        counts = failure.scan(lines, details=False)["signal_lines"]
        # Exception identifiers in arbitrary stdout can contain user data.
        return {
            key: counts[key]
            for key in (
                *_TRANSPORT_SIGNALS,
                "dataset_cache_write_failed",
                "collective_timeout",
                "out of memory",
                "RuntimeError",
                "FileNotFoundError",
                "AssertionError",
                "ValueError",
            )
            if key in counts
        }
    except (OSError, RuntimeError, ValueError, OverflowError):
        return {}


def _environment_hints(signals):
    hints = {}
    failed = sorted(
        node for node, counts in signals.items() if "dataset_cache_write_failed" in counts
    )
    if failed:
        hints["dataset_cache"] = dict(
            endpoints=failed,
            scope="日志报告数据集索引缓存写入失败。核对原始异常、各 rank 实际 path_to_cache"
            "（Megatron 的 --data-cache-path）和本作业专属目录的写入权限。"
            "编译缓存和 TMPDIR 不决定索引缓存位置。保留输入只读，避免多作业并发写同一缓存。",
        )
    unresolved = sorted(
        node for node, counts in signals.items() if "c10d_address_warning" in counts
    )
    if unresolved:
        hints["address_resolution"] = dict(
            endpoints=unresolved,
            scope="c10d 地址解析告警。核对对端实际收到的地址、容器内解析与后续进度。"
            "启动时的 rendezvous 地址和发布给各 rank 的地址可能不同。"
            "某一地址族失败后仍可回退，单凭告警无法判断网络中断或作业失败。",
        )
    if any("unix_socket_path_too_long" in counts for counts in signals.values()):
        hints["socket_probe"] = (
            "日志出现 AF_UNIX path too long。核对实际 rank 的 TMPDIR 与 multiprocessing 生成的"
            "套接字路径。可在同一环境用 loader_ipc 验证。缓存或临时目录调整后旧探针结果未必适用。"
        )
    nodes = sorted(node for node, counts in signals.items() if "shm_enospc" in counts)
    if nodes:
        hints["shared_memory"] = dict(
            endpoints=nodes,
            scope="创建 /dev/shm 共享内存段报 ENOSPC。可在对应容器内只读核对 df -h /dev/shm "
            "和 df -i /dev/shm。不能据此判断 GPU 显存、数据盘空间或占用归属。",
        )
    return hints


def _tail_preview(root, name, pending):
    hints = {
        node: signals
        for node, path in endpoint_paths(name, pending).items()
        if (signals := _pending_signals(root, path))
    }
    if hints:
        return dict(
            signal_lines=hints,
            scope="未核验的本地日志尾部，仅供排查。行数不能证明远端状态、失败原因或作业终态。",
            **_environment_hints(hints),
        )


def pending_preview(root, ref, name, jobs, seen, *, transport_only=False):
    """Read one local tail snapshot. Do not publish text, receipts or job state."""
    if not isinstance(jobs, dict) or not (tail := _tail_preview(root, name, jobs)):
        return None
    signals = {(ref, signal) for counts in tail["signal_lines"].values() for signal in counts}
    if transport_only:
        signals = {item for item in signals if item[1] in _TRANSPORT_SIGNALS}
    if not signals - seen:
        return None
    seen.update(signals)
    return dict(
        unverified_tail=tail,
        read_only_query=dict(tool="experiment", action="status", id=name),
    )


def pending_previews(store, issue, seen):
    """Yield once per attempt and symptom, without writing evidence or deciding what to stop."""
    current, _ = store.delivery_index(issue, "main")
    previews = {}
    for key, ref in current.items():
        kind, _, name = key.partition("/")
        if (
            kind != "attempt"
            or f"settled/{name}" in current
            or f"observation_lost/{name}" in current
        ):
            continue
        jobs = store.lookup(ref)["data"].get("jobs")
        if preview := pending_preview(store.root, ref, name, jobs, seen):
            previews[ref] = preview
    return previews


def endpoint_progress(store, name, attempt):
    """Keep verified receipts separate from untrusted local previews."""
    verified, pending, errors = {}, [], {}
    for node, path in endpoint_paths(name, attempt["jobs"]).items():
        try:
            receipt = read_receipt(store.root, path, name, node, native=True)
        except FileNotFoundError:
            pending.append(node)
            continue
        except (OSError, ValueError, RuntimeError) as error:
            errors[node] = str(error)
            continue
        try:
            expected = attempt["jobs"][node].get("expected_host")
            if expected is not None and receipt.get("host") != expected:
                raise ValueError("receipt host differs from expected_host")
            verified[node] = _inspect_endpoint(store, attempt, node, receipt)
            verified[node]["receipt_sha256"] = receipt["sha256"]
        except (ValueError, OSError, RuntimeError, KeyError, TypeError) as error:
            errors[node] = str(error)
    preview = {}
    if tail := _tail_preview(store.root, name, pending):
        preview["unverified_tail"] = tail
    return dict(
        **preview,
        **_environment_hints({node: data["signal_lines"] for node, data in verified.items()}),
        verified_endpoints=verified,
        missing_receipts=pending,
        invalid_receipts=errors,
        note="No group settlement observed. Missing receipts do not establish remote liveness.",
    )


def _collective_observation(name, checks, hosts, coverage):
    """A zero exit, a printed 'ok', and a participant map alone prove no operation."""
    probes = [
        (endpoint, line, r)
        for endpoint, line, r in checks
        if isinstance(r, dict) and r.get("probe") == "torch-group-v1"
    ]
    if not probes:
        return dict(status="not_observed", reason="no group_probe result in returned logs")
    if len(probes) != 1:
        return dict(status="unverified", reason="multiple group_probe results")
    node, line, report = probes[0]
    position = dict(endpoint=node, line=line)
    try:
        values = group_probe.validate(report, name)
        if report.get("ok") is not True or coverage.get("mapping_error"):
            raise ValueError(coverage.get("mapping_error") or "incomplete participant check")
        if report["participants"][0].get("hostname") != hosts[node]:
            raise ValueError("rank zero output on a different host")
    except ValueError as exc:
        return dict(status="unverified", reason=str(exc), **position)
    return dict(
        status="reported_consistent",
        **values,
        **position,
        scope=(
            "组内报告与设备、回执主机相符。benchmark 只反映该组该负载的通信时间和有效速率，无法确定物理链路或训练性能。"
            if "benchmark" in values
            else "单次组内报告与登记设备、回执主机相符。未验证物理链路、带宽或训练可行性。"
        ),
    )


def _identity_records(endpoints):
    rows = {
        node: item["reported_progress"].get("identity_records", {})
        for node, item in endpoints.items()
    }
    if not any(rows.values()):
        return None
    markers = sum(v.get("initial_identity", 0) for v in rows.values())
    records = sum(v.get("replica_microbatch", 0) + v.get("update", 0) for v in rows.values())
    with_id = sum(v.get("rows_with_id", 0) for v in rows.values())
    notes = []
    if markers > 1:
        notes.append("全组仅一份 initial_identity，由一个报告者输出。重复时不能直接去重。")
    if with_id and not markers:
        notes.append("有初态 ID 但未见覆盖声明。字符串相同不能证明全量采集。核对采集器报错。")
    if with_id < records:
        notes.append(
            "有记录缺 initial_id。核实提交的入口、参数传递和实际钩子命中。"
            "同布局可用 ranked_identity，跨布局用 parameter_identity 核对逻辑分片。"
        )
    return dict(
        by_endpoint=rows,
        markers=markers,
        records=records,
        rows_with_id=with_id,
        notes=notes,
        scope="只计日志中的标记、update 与微批行，不代表独立更新数或初态一致。",
    )


def _output_notes(name, purpose, endpoints, checks, hosts, coverage, *, receipts=None):
    notes = _environment_hints({node: e.get("signal_lines", {}) for node, e in endpoints.items()})
    if checks or purpose in ("diagnostic", "probe"):
        notes["collective_observation"] = _collective_observation(name, checks, hosts, coverage)
    if receipts and all(r.get("child_spawned") is False for r in receipts.values()):
        return notes
    if purpose == "training" and (identity := _identity_records(endpoints)):
        notes["identity_records"] = identity
    errors = {
        name: report
        for name, endpoint in endpoints.items()
        if (report := endpoint["reported_progress"].get("reported_collection_errors"))
    }
    if errors:
        notes["reported_collection_errors"] = errors
    warnings = {
        node: item["reported_progress"]["preimport_warning_line"]
        for node, item in endpoints.items()
        if "preimport_warning_line" in item["reported_progress"]
    }
    if warnings:
        notes["entry_binding"] = dict(
            lines=warnings,
            note="发现模块执行前已导入的警告。runpy 或 -m 可能另建 __main__ 命名空间。"
            "检查实际调用者的 __globals__ 和钩子命中次数。可用 implementation_identity.hook_globals。"
            "警告本身不能证明漏采。",
        )
    if purpose == "training" and not any(
        endpoint["reported_progress"].keys()
        - {"preimport_warning_line", "identity_records", "reported_collection_errors"}
        or endpoint.get("signal_lines")
        or endpoint.get("exception_sites")
        or endpoint.get("cuda_oom")
        or endpoint.get("collective_timeouts")
        for endpoint in endpoints.values()
    ):
        notes["training_output"] = dict(
            status="no_recognized_progress",
            note="所有回执的 output.log 均未识别到训练进度或典型报错。检查入口是否执行、"
            "日志格式和重定向。原生测量和自动归因只能使用回传的输出。"
            "保留训练进程 stdout/stderr，另存日志可用 tee 并透传真实退出码。"
            "不能据此认定没有训练或训练成功。",
        )
    return notes


def inspect_run(
    store,
    name,
    *,
    details=True,
    markers=None,
    include_printed=False,
    keep_devices=False,
    argument_tables=None,
    manifests=None,
):
    attempt, settled = terminal(store, name)
    if not attempt.get("jobs"):
        raise ValueError("diagnostics require native jobs with output and argv digests")
    result = {}
    device_events = ([], [], [])
    hosts = {}
    for node, receipt in settled["data"]["receipts"].items():
        hosts[node] = receipt.get("host")
        result[node] = _inspect_endpoint(
            store,
            attempt,
            node,
            receipt,
            details=details,
            include_printed=include_printed,
            markers=markers,
            device_events=device_events,
            argument_tables=argument_tables,
            manifests=manifests,
        )
    source = store.lookup(f"attempt/{name}@1")
    inputs = objects.inputs(source)
    bound = [ref for ref in inputs if ref.startswith("prediction/")]
    related = [ref for ref in inputs if ref.startswith(("candidate/", "prediction/"))]
    coverage = {}
    participants = None
    if any(device_events):
        coverage = memory.correlate(attempt.get("devices", []), hosts, *device_events)
        participants = {v["rank"] for v in coverage.get("by_device", {}).values()}
        if participants:
            errors = {}
            for endpoint in result.values():
                for error, ranks in endpoint["exception_ranks"].items():
                    errors.setdefault(error, set()).update(ranks)
            coverage["exception_coverage"] = {
                name: dict(
                    reported=sorted(ranks & participants),
                    not_reported=sorted(participants - ranks),
                    outside_mapping=sorted(ranks - participants),
                )
                for name, ranks in errors.items()
            }
        if not details and not keep_devices:
            coverage.pop("by_device", None)
    hints = {}
    if (
        argument_tables
        and attempt.get("purpose", "training") == "training"
        and any(t.starts or t.ends for t in argument_tables.values())
    ):
        conditions = STUDY.automatic(argument_tables, include_partition=True)
        if "unavailable" not in conditions:
            hints["formula_inputs"] = dict(
                conditions=conditions,
                read_only_query=dict(tool="measure", action="bounds", experiment=name),
                scope="打印实参。专家权重不含梯度、优化器或激活。可用同一 experiment 做 cost 对照。预测不能计分。"
                + (
                    "OOM 单次申请量不能推出完整显存缺口。"
                    if any(e.get("cuda_oom") for e in result.values())
                    else ""
                ),
            )
    return dict(
        **hints,
        attempt=source["ref"],
        settled=settled["ref"],
        investigation=attempt.get("issue"),
        bound_predictions=bound,
        handoff_sources=[source["ref"], settled["ref"], *related],
        verified=["receipt_sha256", "argv_sha256", "output_sha256"],
        watchdog_coverage=failure.watchdog_coverage(result, participants or None),
        submitted_artifacts=attempt.get("artifacts", {}),
        candidate=attempt.get("candidate"),
        device_observations=coverage,
        endpoints=result,
        **_output_notes(
            name,
            attempt.get("purpose", "training"),
            result,
            device_events[0],
            hosts,
            coverage,
            receipts=settled["data"]["receipts"],
        ),
    )


def oom_sites(facts):
    """Only rank-labelled exception locations, never allocator retries or warnings."""
    for node, entries in facts.get("exception_sites", {}).items():
        for site in entries:
            if (
                str(site.get("error", "")).split(".")[-1] == "OutOfMemoryError"
                or site.get("reason") == "triton_cuda_oom"
            ):
                yield node, site


def allocation_scope(endpoints):
    """Keep rank-labelled exceptions distinct from warnings and local device numbers."""
    groups = {}
    labels = set()
    sizes = {}
    for node, data in endpoints.items():
        ranks = {
            rank
            for error, values in data.get("exception_ranks", {}).items()
            if error.rsplit(".", 1)[-1] == "OutOfMemoryError"
            for rank in values
            if type(rank) is int
        }
        ranks.update(
            rank
            for site in data.get("exception_sites", ())
            if site.get("reason") == "triton_cuda_oom"
            for rank in site["ranks"]
        )
        cuda = data.get("cuda_oom", {})
        calls = data.get("cuda_allocation_call_errors", [])
        warnings = data.get("allocator_requests", [])
        for item in warnings:
            observed = sizes.setdefault(item["request_bytes"], set())
            observed.update(item["rank_labels"])
        if not ranks and not cuda and not warnings and not calls:
            continue
        labels.update(ranks)
        groups[node] = dict(
            exception_rank_labels=sorted(ranks),
            allocator_warnings=warnings,
            **({"cuda_allocation_call_errors": calls} if calls else {}),
            **{k: cuda[k] for k in ("warning_lines", "traceback_lines", "requests") if k in cuda},
        )
    if not groups:
        return {}
    return dict(
        distinct_exception_rank_labels=len(labels),
        distinct_warning_rank_labels_by_request_bytes={
            key: len(values) for key, values in sizes.items()
        },
        by_endpoint=groups,
        scope="显式 OOM 异常的 rank 标签。allocator_warnings 按申请字节数分组，"
        "CUDA 分配调用失败单列，不能单独证明显存耗尽。"
        "重试告警与最终异常不同。告警和回溯可能重复。local GPU 编号不是全局 rank。"
        "缺少报告不能推出成功或失败。分配请求大小不代表单层峰值，也不能确定层号。",
    )


def output_notes(evidence):
    fields = (
        "formula_inputs",
        "socket_probe",
        "address_resolution",
        "dataset_cache",
        "shared_memory",
        "training_output",
        "collective_observation",
        "entry_binding",
        "printed_train_iters",
        "identity_records",
        "reported_collection_errors",
    )
    return {k: evidence[k] for k in fields if k in evidence}


def signal_summary(store, name):
    """A damaged diagnostic must not hide a terminal receipt or another job."""
    try:
        tables = {}
        evidence = inspect_run(store, name, details=False, argument_tables=tables)
        lengths = {
            node: count
            for node, table in tables.items()
            if (count := table.training_settings().get("train_iters"))
        }
        if lengths:
            evidence["printed_train_iters"] = lengths
    except (ValueError, OSError, KeyError, TypeError) as exc:
        return dict(diagnostic_error=str(exc))
    oom = {n: e["cuda_oom"] for n, e in evidence["endpoints"].items() if "cuda_oom" in e}
    scope = allocation_scope(evidence["endpoints"])
    rdma = _rdma_labels(evidence)
    return {
        **output_notes(evidence),
        **({"rdma_call_errors": rdma} if rdma else {}),
        **({"allocation_scope": scope} if scope else {}),
        **(
            dict(
                cuda_oom=oom,
                cuda_oom_scope="同流同文配对。行序不能确定失败步号，打印流不代表进程或全局 rank。",
            )
            if oom
            else {}
        ),
        "verified": evidence["verified"],
        "watchdog_coverage": evidence["watchdog_coverage"],
        "investigation": evidence["investigation"],
        "bound_predictions": evidence["bound_predictions"],
        "handoff_sources": evidence["handoff_sources"],
        "device_observations": evidence["device_observations"],
        **{
            field: {n: e[field] for n, e in evidence["endpoints"].items()}
            for field in (
                "signal_lines",
                "exception_sites",
                "reported_progress",
                "allocator_oom",
                "collective_timeouts",
                "exception_stacks",
            )
        },
    }


def run_facts(store, name):
    """A single submission, not a feasibility verdict or a speed comparison."""
    tables = {}
    evidence = inspect_run(store, name, details=False, argument_tables=tables)
    endpoints = {}
    for node, raw in evidence["endpoints"].items():
        progress = raw["reported_progress"]
        item = endpoints[node] = {
            "exit_code": raw["exit_code"],
            "output_sha256": raw["output_sha256"],
            "allocator_warning_lines": raw["signal_lines"].get("allocator_oom", 0),
        }
        for field in (
            "last_update_event",
            "last_iteration_header",
            "implementations",
            "invalid_marker_lines",
            "read_only_queries",
        ):
            if field in progress:
                item[field] = progress[field]
        if "cuda_oom" in raw:
            item["cuda_oom"] = raw["cuda_oom"]
        for field in ("exception_sites", "exception_stacks"):
            if raw[field]:
                item[field] = raw[field]
        if raw["collective_timeouts"]:
            item["collective_timeouts"] = [
                {k: v for k, v in entry.items() if k != "reports"}
                for entry in raw["collective_timeouts"]
            ]
    coverage = evidence["device_observations"]
    result = dict(
        attempt=evidence["attempt"],
        settled=evidence["settled"],
        **output_notes(evidence),
        verified=evidence["verified"],
        watchdog_coverage=evidence["watchdog_coverage"],
        scope="一次提交。实现标记为日志自报。告警行数不等于失败次数。未验证因果、可重复性或提速。",
        endpoints=endpoints,
        device_coverage={
            k: coverage[k]
            for k in (
                "device_count",
                "sampled_devices",
                "devices_reporting_peak",
                "device_free_scope",
                "mapping_error",
                "rejected",
            )
            if k in coverage
        },
        read_only_query=dict(tool="experiment", action="diagnose", id=name),
    )
    if settings := printed_settings(tables):
        result["printed_settings"] = settings
    return result


def compare_peaks(store, control, observed):
    """Two verified runs. Device identity is independent of the numerical reference."""

    def devices(record):
        return store.lookup(f"attempt/{record['attempt']}@1")["data"]["devices"]

    changes = memory.peak_changes(
        control["evidence"]["peak_bytes"],
        observed["evidence"]["peak_bytes"],
        devices(control),
        devices(observed),
    )
    return dict(
        matched_peak_deltas=memory.summarize_changes(changes),
        reported_peak_changes=changes,
        peak_scope="Full-log peak markers, not restricted to the timing window. "
        "Check reset intervals, roles and phase before attributing a change.",
    )


def entry_change(rows, attempt):
    """Compare the immediately preceding same-group submission, never open argv paths."""
    group = device_group(attempt.get("devices"))
    if not group or attempt.get("purpose", "training") != "training":
        return None
    previous = max(
        (
            r
            for r in rows
            if r["ref"].startswith("attempt/")
            and r["data"].get("jobs")
            and r["data"].get("purpose") == "training"
            and device_group(r["data"].get("devices")) == group
        ),
        key=lambda r: r["revision"],
        default=None,
    )
    if not previous:
        return None

    def scripts(argv):
        return {
            index: token
            for index, token in enumerate(argv)
            if isinstance(token, str)
            and token.startswith("/")
            and token.endswith((".sh", ".py", ".bash"))
            and not any(ch.isspace() for ch in token)
        }

    changes = {}
    for name, job in attempt["jobs"].items():
        before = previous["data"]["jobs"].get(name, {}).get("argv", [])
        after = job["argv"]
        if not before:
            continue
        left, right = scripts(before), scripts(after)
        if (left or right) and (left != right or len(before) != len(after)):
            changes[name] = dict(
                argv_lengths=[len(before), len(after)],
                changed_script_positions=sorted(
                    i for i in left.keys() | right.keys() if left.get(i) != right.get(i)
                ),
            )
    if changes:
        return dict(
            previous=previous["ref"],
            endpoints=changes,
            note="与同设备组上次训练提交相比，脚本路径参数或 argv 长度有变化。"
            "位置从 0 起。核对新参数是否被实际入口接收。未读取脚本，未验证生效。",
        )


def submission_delta(a, b):
    """Compare literal inputs only. No inference of implementation equivalence."""
    names = a["jobs"].keys() | b["jobs"].keys()
    files = a.get("artifacts", {}).keys() | b.get("artifacts", {}).keys()
    group = device_group(a.get("devices"))
    return dict(
        same_declared_device_group=bool(group and group == device_group(b.get("devices"))),
        argv_changed=[
            n
            for n in sorted(names)
            if a["jobs"].get(n, {}).get("argv") != b["jobs"].get(n, {}).get("argv")
        ],
        artifacts_recorded_in_both=bool(a.get("artifacts") and b.get("artifacts")),
        artifact_differences={
            f: [a.get("artifacts", {}).get(f), b.get("artifacts", {}).get(f)]
            for f in sorted(files)
            if a.get("artifacts", {}).get(f) != b.get("artifacts", {}).get(f)
        },
    )


def _progress_scope(run):
    return {
        node: dict(
            exit_code=item["exit_code"],
            last_update_event=item["reported_progress"].get("last_update_event"),
        )
        for node, item in run["endpoints"].items()
    }


def printed_settings(tables):
    """Keep endpoint identity and line numbers. An absent table says nothing about its peers."""
    if not any(t.starts or t.ends for t in tables.values()):
        return None
    return dict(
        note="仅列各端唯一参数表中的部分训练字段。候选编号来自提交，打印参数不证明实际执行分支。",
        endpoints={
            node: dict(single_table=t.scope()["single_table"], fields=t.training_settings())
            for node, t in tables.items()
        },
    )


def printed_arguments(before, after):
    """Return locations of differing printed fields without arbitrary values."""
    if not any(t.starts or t.ends for tables in (before, after) for t in tables.values()):
        return None
    return dict(
        note="逐端核对 Megatron 打印参数，行号顺序为对照、本次。缺表、重复或单侧字段不推定相同。打印参数不能证明代码路径生效。",
        endpoints={
            node: arguments.compare(
                before.get(node, arguments.ArgumentTable()),
                after.get(node, arguments.ArgumentTable()),
            )
            for node in sorted(before.keys() | after.keys())
        },
    )


def _rdma_labels(evidence):
    return {
        node: r["rdma_call_errors"]
        for node, r in evidence["endpoints"].items()
        if r.get("rdma_call_errors")
    }


def recurring_calls(rows, observed):
    """Count distinct failed attempts, not repeated log lines or rank labels."""
    from .store import device_group

    current = {r["ref"]: r for r in rows}
    matches = {}
    for ref, endpoints in observed.items():
        receipt = current.get(ref)
        if not receipt or receipt["author"] != "observer":
            continue
        name = ref.partition("/")[2].partition("@")[0]
        attempt = current.get("attempt/" + name + "@1")
        if not attempt or not (group := device_group(attempt["data"].get("devices"))):
            continue
        for endpoint, errors in endpoints.items():
            for error in errors:
                identity = dict(device_group=group, endpoint=endpoint)
                for key in ("operation", "error_code", "interface", "port", "before", "after"):
                    identity[key] = error.get(key)
                found = matches.setdefault(tuple(identity.items()), {})
                found.setdefault(ref, error["line"])
    return [
        {**dict(fields), "attempt_count": len(by_attempt), "first_lines": by_attempt}
        for fields, by_attempt in matches.items()
        if len(by_attempt) > 1
    ]


def compare_observations(
    store, other, evidence, delta, *, details, argument_tables, manifests=None
):
    """Contrast reported markers, keeping aborted runs separate from measurements."""
    changed = [name for name, pair in delta["artifact_differences"].items() if all(pair)]
    printed = any("printed_iterations" in item for item in evidence["endpoints"].values())
    coverage = evidence["device_observations"]
    has_table = any(t.starts or t.ends for t in argument_tables.values())
    prior_tables = {}
    prior_manifests = {} if manifests is not None else None
    try:
        earlier = inspect_run(
            store,
            other,
            details=False,
            include_printed=printed,
            keep_devices=True,
            argument_tables=prior_tables,
            manifests=prior_manifests,
        )
    except (ValueError, OSError, KeyError, TypeError) as exc:
        delta["implementation_comparison_error"] = str(exc)
        if coverage:
            delta["reported_peak_comparison_error"] = str(exc)
        if has_table:
            delta["printed_arguments_error"] = str(exc)
        return
    if snapshots := printed_memory.compare(
        earlier, evidence, same_group=delta["same_declared_device_group"], details=details
    ):
        delta["printed_memory_mb"] = snapshots
    if tables := printed_arguments(prior_tables, argument_tables):
        delta["printed_arguments"] = tables
    before_calls, after_calls = _rdma_labels(earlier), _rdma_labels(evidence)
    if before_calls or after_calls:
        delta["rdma_call_errors"] = dict(
            reference=before_calls,
            observed=after_calls,
            scope="仅列显式报错的调用和端点标签。相同设备名或错误码不证明同一物理设备或根因。",
        )
    if coverage:
        delta["reported_peak_comparison"] = dict(
            reference_progress=_progress_scope(earlier),
            observed_progress=_progress_scope(evidence),
            **memory.pair_reported_peaks(earlier["device_observations"], coverage, details=details),
        )
    if printed:
        delta["printed_loss_comparison"] = failure.printed_losses(
            earlier["endpoints"], evidence["endpoints"]
        )
    comparison = {}
    for node in earlier["endpoints"].keys() | evidence["endpoints"].keys():
        before, after = (
            run["endpoints"].get(node, {}).get("reported_progress", {}).get("implementations", [])
            for run in (earlier, evidence)
        )
        same = None
        if len(before) == len(after) == 1:
            same = before[0]["digest"] == after[0]["digest"]
        if not changed and not before and not after:
            continue
        item = comparison[node] = dict(before=before, after=after, same_digest=same)
        if manifests is not None and node in manifests and node in prior_manifests:
            if diff := prior_manifests[node].compare(manifests[node], before, after):
                item["manifest"] = diff
    if not comparison:
        return
    delta["implementation_comparison"] = comparison
    if changed and any(v["same_digest"] for v in comparison.values()):
        delta["coverage_review"] = {
            "changed_files": changed,
            "unchanged_digest_endpoints": sorted(
                k for k, v in comparison.items() if v["same_digest"]
            ),
            "note": "提交文件改变，部分端的实现摘要相同。核对摘要覆盖、实际加载路径与调用标记。不能据此认定实现相同或补丁未生效。",
        }
