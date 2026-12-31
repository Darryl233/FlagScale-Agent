"""Bind the Skill's deterministic parsers to terminal attempts. Replay before use."""

from __future__ import annotations

import hashlib
import json
import re
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

from .endpoints import fingerprint, workspace_file
from .measurement_compat import replay_format
from .receipts import read_receipt
from .store import SCRIPTS, records

steps, checks, perf, observations, pairs, times, batches, params = (
    import_module(SCRIPTS + "measurement." + name)
    for name in (
        "megatron_steps",
        "compare_updates",
        "performance",
        "observations",
        "paired_stats",
        "attempt_times",
        "batch_identity",
        "parameter_identity",
    )
)
STUDY = import_module(SCRIPTS + "prediction.cost_study")
PREDICT = import_module(SCRIPTS + "prediction.live_memory")
RESIDUALS = import_module(SCRIPTS + "prediction.residuals")
markers = import_module(SCRIPTS + "measurement.marker_events")
arguments = import_module(SCRIPTS + "measurement.megatron_arguments")
replicas = import_module(SCRIPTS + "measurement.replica_updates")
# A long-lived session may outlive an on-disk update. Never label its in-memory
# parser with the digest of a newer file at measurement time.
PARSER_VERSIONS = {
    m.__name__.split(".")[-1]: fingerprint(Path(m.__file__))
    for m in (steps, checks, perf, observations, markers, batches, replicas, arguments)
}
PARSER_VERSIONS["measurements"] = fingerprint(Path(__file__))
OPTIONS = {
    "adapter",
    "endpoint",
    "total",
    "window",
    "reference",
    "atol",
    "rtol",
    "peak",
    "seq_length",
}


def parse(line):
    return json.loads(line, object_pairs_hook=records.unique_object)


def _is_marker(line):
    return (
        line.startswith(("TRAINING_RSI ", "TRAINING_RSI\t"))
        or line.rstrip("\r\n") == "TRAINING_RSI"
    )


def joined_implementation(line):
    """Recognize one complete manifest immediately followed by its matching marker."""
    if (
        not line.startswith(("RSI_IMPLEMENTATION ", "RSI_IMPLEMENTATION\t"))
        or "TRAINING_RSI" not in line
    ):
        return None
    try:
        body = line[len("RSI_IMPLEMENTATION") :].lstrip(" \t")
        manifest, end = json.JSONDecoder(object_pairs_hook=records.unique_object).raw_decode(body)
        if not isinstance(manifest, dict):
            return None
        (marker,) = markers.decode_line(body[end:].lstrip(" \t"))
        files = manifest.get("files_sha256")
        if not (
            isinstance(files, dict)
            and files
            and all(isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v) for v in files.values())
            and isinstance(manifest.get("settings"), dict)
        ):
            return None
        identity = dict(files_sha256=files, settings=manifest["settings"])
        encoded = json.dumps(identity, allow_nan=False, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(encoded.encode()).hexdigest()
        if manifest.get("digest") == digest and marker == dict(
            kind="implementation", digest=digest
        ):
            return manifest, marker
    except (ValueError, TypeError, RecursionError, OverflowError):
        pass
    return None


def extract(logs, options, devices, *, required_arguments=None):
    node = options["endpoint"]
    adapter = options["adapter"]
    if node not in logs or adapter not in ("megatron", "jsonl"):
        raise ValueError("select a logging endpoint and adapter megatron or jsonl")
    if required_arguments and adapter != "megatron":
        raise ValueError("计分必传参数需要 Megatron 原始参数表，请使用 megatron 适配器")
    tables = {}
    total = options["total"]
    if type(total) is not int or total <= 0:
        raise ValueError("expected positive total")
    events, rows, hashes, joined, fragments = [], [], {}, [], []
    header_streams = {}
    joined_implementations = {}
    loss_tokens = {}
    sources = {"update": [], "log_span": [], "update_loss": [], "initial_identity": []}
    for key, path in logs.items():
        h = hashlib.sha256()

        def lines(path=path, h=h, key=key):
            with path.open("rb") as stream:
                raw_lines = stream
                if adapter == "megatron":
                    tables[key] = arguments.ArgumentTable()
                    raw_lines = tables[key].index(stream, split_stream=markers.split_stream)
                for number, raw in enumerate(raw_lines, 1):
                    h.update(raw)
                    label, body = (
                        markers.split_stream(raw) if adapter == "megatron" else (None, raw)
                    )
                    if label is not None:
                        body = body.lstrip(b" \t")
                        nested, inner = markers.split_stream(body)
                        if nested:
                            text = inner.lstrip(b" \t").decode("utf-8")
                            if _is_marker(text) or (
                                key == node and re.search(steps.FIELDS["iteration"][0], text)
                            ):
                                raise ValueError(f"{key}:{number}: ambiguous nested print stream")
                    line = body.decode("utf-8")
                    if adapter == "megatron" and (pair := joined_implementation(line)):
                        joined_implementations[key] = number
                        events.append(dict(pair[1], endpoint=key))
                        if key == node:
                            yield ""
                        continue
                    if _is_marker(line):
                        try:
                            decoded = markers.decode_line(line)
                        except (ValueError, OverflowError, RecursionError) as exc:
                            raise ValueError(f"{key}:{number}: invalid observation: {exc}") from exc
                        if len(decoded) > 1:
                            joined.append(dict(endpoint=key, line=number, count=len(decoded)))
                        for ordinal, event in enumerate(decoded, 1):
                            kind = event.get("kind")
                            if kind == "log_span" and key != node:
                                raise ValueError(
                                    "log_span must come from the selected logging endpoint"
                                )
                            if kind in ("update_loss", "initial_identity") or (
                                adapter == "megatron" and kind in ("log_span", "update")
                            ):
                                # A second glued object has no stream label of its own.
                                if (
                                    kind in ("log_span", "update_loss", "initial_identity")
                                    and ordinal > 1
                                    and label is not None
                                ):
                                    raise ValueError(f"{key}:{number}: ambiguous {kind} stream")
                                source = dict(
                                    endpoint=key,
                                    line=number,
                                    iteration=event.get("iteration"),
                                    stream=label if ordinal == 1 else None,
                                )
                                if len(decoded) > 1:
                                    source["ordinal"] = ordinal
                                sources[kind].append(source)
                            event["endpoint"] = key
                            if kind == "replica_microbatch":
                                observations.reject_inline_observations(event)
                                event["line"] = number
                                fragments.append(event)
                            else:
                                events.append(event)
                        if key == node and adapter == "megatron":
                            yield ""  # Keep physical line numbers in Megatron's extractor.
                    elif key == node:
                        if label is not None and "iteration" in line:
                            header_streams[number] = label
                        yield line

        if adapter == "megatron":
            rows.extend(
                steps.extract(
                    lines(),
                    str(path),
                    expected_total=total,
                    loss_tokens=loss_tokens,
                    required=("loss", "step_ms", "skipped", "samples", "consumed"),
                )
            )
        else:
            rows.extend(parse(line) for line in lines())
        hashes[key] = h.hexdigest()
    if len(rows) != total:
        raise ValueError(f"expected {total} iterations, found {len(rows)}")
    prior = None
    for row in rows:
        perf.positive(row["step_ms"], "step_ms")
        if "total_iterations" in row and row["total_iterations"] != total:
            raise ValueError("declared length differs from requested total")
        if prior is not None and row["consumed"] != prior + row["samples"]:
            raise ValueError("consumed samples do not match batch size")
        prior = row["consumed"]
    if fragments:
        updates, coverage = replicas.assemble(
            fragments, total=total, batches=batches, seq_length=options.get("seq_length")
        )
        events.extend(updates)
    info = observations.join(
        rows,
        events,
        devices,
        options.get("seq_length"),
        loss_tokens=loss_tokens,
        timing_window=options.get("window"),
    )
    if joined_implementations:
        info["joined_implementation_lines"] = joined_implementations
    if any(t.starts or t.ends for t in tables.values()):
        info["gtp_bounds"] = STUDY.automatic(tables)
    if required_arguments:
        info["scoring_arguments"] = arguments.check_tables(tables, required_arguments)
    if fragments:
        info["replica_observations"] = coverage
    if sources["initial_identity"]:
        info["initial_identity"]["source"] = sources["initial_identity"][0]
    if sources["update"]:
        info["update_sources"] = sources["update"]
    if sources["update_loss"]:
        info["update_loss_sources"] = sources["update_loss"]
    if sources["log_span"]:
        headers = {row["iteration"]: row["line"] for row in rows}
        if len(headers) != len(rows):
            raise ValueError("log_span requires a unique header for each iteration")
        for source in sources["log_span"]:
            line = headers[source["iteration"]]
            if header_streams.get(line) != source["stream"]:
                raise ValueError(
                    f"{node}:{source['line']}: log_span stream differs from header {line}"
                )
            source["header_line"] = line
        info["log_span_sources"] = sources["log_span"]
    if joined:
        info["multi_event_lines"] = joined
    if info["log_span"] == "unobserved" and (adapter == "megatron" or sources["update_loss"]):
        info["log_span_warning"] = (
            "Unknown timer reset scope. Global update_loss is independent of the printed loss."
            if sources["update_loss"]
            else "No per-iteration timer/loss counts. Compare logged values only. "
            "Verify accumulator resets before claiming single-step equivalence."
        )
    if adapter == "megatron" and info["log_span"] == "unobserved":
        info["adjacent_headers"] = [
            pair
            for pair in steps.intervals(rows)
            if header_streams.get(pair["line"]) == header_streams.get(pair["previous_line"])
        ]
    return rows, info, hashes


def analyze(logs, options, devices, control=None, *, required_arguments=None):
    total = options["total"]
    first, last = options["window"]
    if not all(type(i) is int for i in (first, last, total)) or not 1 <= first <= last <= total:
        raise ValueError("invalid measurement window")
    rows, info, hashes = extract(logs, options, devices, required_arguments=required_arguments)
    fields = [k for k in observations.EQUAL if k not in info["missing"]]
    p = perf.summarize(rows, first, last, peak=options.get("peak"))
    if {"tokens", "reported_tokens", "loss_mask_id"}.intersection(info["missing"]):
        p.pop("tokens_s", None)
        p.pop("tokens", None)
    result = dict(
        metric="step",
        unit="ms",
        value=p["mean_step_ms"],
        window=[first, last],
        settings=options,
        performance=p,
        evidence=info,
        logs=hashes,
        failed_steps=[],
        status="reference",
        workload_complete=not info["missing"],
        parser=PARSER_VERSIONS.copy(),
    )
    with TemporaryDirectory() as tmp:

        def write(name, data):
            path = Path(tmp) / name
            path.write_text("".join(records.encode(r) + "\n" for r in data), encoding="utf-8")
            return path

        actual = write("observed", rows)
        checks.read(actual, 1, total, fields, "loss")
        if control is not None:
            base, ref_rows = control
            metric = info.get("loss_source", "loss")
            if metric != base["evidence"].get("loss_source", "loss"):
                raise ValueError(
                    "mismatched loss sources: cannot compare update_loss to printed loss"
                )
            if total > len(ref_rows):
                raise ValueError("reference does not cover the complete observed run")
            if base["evidence"]["missing"]:
                info["reference_missing"] = list(base["evidence"]["missing"])
            if "initial_identity" in base["evidence"]:
                info["reference_initial_identity"] = base["evidence"]["initial_identity"]
            fields = [k for k in fields if k not in base["evidence"]["missing"]]
            numerical = checks.compare(
                write("reference", ref_rows),
                actual,
                1,
                total,
                fields,
                metric,
                options["atol"],
                options["rtol"],
                reference_last=len(ref_rows),
            )
            failed = [
                r["iteration"]
                for r in numerical["updates"]
                if r["mismatched"] or not r["within_tolerance"]
            ]
            result.update(
                numerical=numerical,
                failed_steps=failed,
                status="failed" if failed else "checked",
                workload_complete=result["workload_complete"] and base["workload_complete"],
            )
            if "log_span_warning" in base["evidence"]:
                info["reference_span_warning"] = base["evidence"]["log_span_warning"]
            if "aggregate_spans" in base["evidence"]:
                info["reference_aggregate_spans"] = base["evidence"]["aggregate_spans"]
    return result, rows


def terminal(store, run):
    from .receipts import unverified_native_receipts

    attempt = store.lookup(f"attempt/{run}@1")["data"]
    settled = store.describe(f"settled/{run}")
    receipts = settled["data"]["receipts"]
    if not attempt.get("endpoints") or set(receipts) != set(attempt["endpoints"]):
        raise ValueError(f"{run}: incomplete endpoints")
    if unverified := unverified_native_receipts(store.root, run, attempt, receipts):
        raise ValueError(f"{run}: unverified native endpoint receipts {sorted(unverified)}")
    if not attempt.get("jobs"):
        for node, entry in receipts.items():
            if read_receipt(store.root, entry["path"], run, node) != entry:
                raise ValueError(f"{run}: receipt changed")
    return attempt, settled


class Replay:
    """A single verification pass memoizes shared controls, never between tool calls."""

    def __init__(self, store):
        self.store = store
        self.cache = {}

    def compute(self, run, options):
        a, settled = terminal(self.store, run)
        if a.get("purpose", "training") != "training":
            raise ValueError("use preview for diagnostic or profile runs")
        receipts = settled["data"]["receipts"]
        if any(v["exit_code"] for v in receipts.values()):
            raise ValueError("nonzero endpoint exit, use preview")
        logs = {
            k: workspace_file(self.store.root, Path(v["path"]).with_name("output.log"))
            for k, v in receipts.items()
        }
        ref = options.get("reference")
        control = self.verify(ref, control=True) if ref else None
        if control and control[0]["attempt"] == run:
            raise ValueError("a run cannot be its own reference")
        result, rows = analyze(
            logs, options, a["devices"], control, required_arguments=self.store.required_arguments()
        )
        for node, info in receipts.items():
            if info.get("output_sha256") != result["logs"][node]:
                raise ValueError(f"{node}: log digest missing or changed")
            if "jobs" in a:
                command = a["jobs"][node]["argv"]
                if (
                    info.get("argv_sha256")
                    != hashlib.sha256(b"\0".join(s.encode() for s in command)).hexdigest()
                ):
                    raise ValueError("command differs from submission")
        result.update(attempt=run, settled=settled["ref"])
        return result, rows

    def verify(self, ref, control=False):
        if not ref.startswith("measurement/") or "@" not in ref:
            raise ValueError("expected measurement/id@version")
        record = self.store.describe(ref)
        if record["current"] != ref:
            raise ValueError(f"superseded {ref}, remeasure against {record['current']}")
        data = record["data"]
        if control and data["settings"].get("reference"):
            raise ValueError("use an independent numerical reference")
        if ref not in self.cache:
            measured, rows = self.compute(data["attempt"], data["settings"])
            measured = replay_format(measured, data)
            if records.encode(measured) != records.encode(data):
                raise ValueError(f"{ref}: evidence or parser changed, remeasure")
            self.cache[ref] = measured, rows
        return self.cache[ref]


def measure(rt, args):
    run = args["experiment"]
    key = args.get("id", run)
    options = {k: v for k, v in args.items() if k in OPTIONS}
    result, _ = Replay(rt.store).compute(run, options)
    expected = args.get("expected", 0)
    if expected and rt.store.lookup(f"measurement/{key}@{expected}")["data"]["attempt"] != run:
        raise ValueError("a correction must refer to the same attempt")
    sources = [f"attempt/{run}@1", result["settled"]]
    if options.get("reference"):
        sources.append(options["reference"])
    if rt.actor != "main":
        sources.append(f"delegation/{rt.actor}@1")
    ref = rt.store.record(
        rt.actor,
        "measurement",
        key,
        result,
        expected=expected,
        sources=sources,
        issue=None if rt.actor == "main" else rt.issue,
        write_id=args.get("write_id"),
    )
    return dict(ref=ref, **result)


def preview(rt, args):
    opts = {k: v for k, v in args.items() if k in OPTIONS}
    opts["endpoint"] = "local"
    if "reference" in opts:
        raise ValueError("preview uses reference_log, not an official measurement")
    base = None
    if "reference_log" in args:
        base = analyze(
            {"local": workspace_file(rt.store.root, args["reference_log"])},
            dict(opts, total=args.get("reference_total", opts["total"]), window=[1, 1]),
            [],
        )
    data, _ = analyze({"local": workspace_file(rt.store.root, args["log"])}, opts, [], base)
    return dict(diagnostic_only=True, **data)
