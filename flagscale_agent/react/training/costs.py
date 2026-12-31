"""Link scoped, reproducible formula calls to the existing research ledger."""

import hashlib
import os
import re
from importlib import import_module
from pathlib import Path

from . import endpoints, measurements as m
from .store import SCRIPTS

study = import_module(SCRIPTS + "prediction.cost_study")
model = study.model
VERSIONS = {
    name: endpoints.fingerprint(Path(study.__file__).with_name(name + ".py"))
    for name in ("cost_study", "cost_model", "gtp", "flagscale_memory")
}


def _observed_args(store, data):
    # Use the rank that printed the parameter table, not necessarily the one
    # printing the last iteration. Verify the same bytes that we actually index.
    _, settled = m.terminal(store, data["attempt"])
    settings = {}
    for node, receipt in settled["data"]["receipts"].items():
        path = endpoints.workspace_file(store.root, Path(receipt["path"]).with_name("output.log"))
        table = m.arguments.ArgumentTable()
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for raw in table.index(f, split_stream=m.markers.split_stream):
                digest.update(raw)
        if digest.hexdigest() != data["logs"][node]:
            raise ValueError(f"{node}: log changed while reading cost inputs")
        if table.starts or table.ends:
            settings[node] = table
    return study.common_args(settings)


def _inputs(replay, request, observed, log):
    if not isinstance(request, dict):
        raise ValueError("model expects a JSON object")
    if observed is not None and log is not None:
        raise ValueError("use observed or log, not both")
    if observed is not None:
        if "args" in request:
            raise ValueError("keep observed inputs intact; change settings under variants")
        data, _ = replay.verify(observed)
        return dict(request, args=_observed_args(replay.store, data))
    if log is not None:
        table = m.arguments.ArgumentTable()
        with endpoints.workspace_file(replay.store.root, log).open("rb") as stream:
            for _ in table.index(stream, split_stream=m.markers.split_stream):
                pass
        return dict(request, args=model.arguments(table) | request.get("args", {}))
    return dict(request)


def _printed_inputs(store, experiment):
    from . import diagnostics

    if not isinstance(experiment, str) or not experiment:
        raise ValueError("experiment requires the ID of a settled run")
    tables = {}
    facts = diagnostics.inspect_run(store, experiment, details=False, argument_tables=tables)
    basis = dict(
        attempt=facts["attempt"],
        settled=facts["settled"],
        exit_codes={node: data["exit_code"] for node, data in facts["endpoints"].items()},
        scope="Printed arguments only. No performance, feasibility or correctness claim.",
    )
    oom = {
        node: data["cuda_oom"]["first_line"]
        for node, data in facts["endpoints"].items()
        if "first_line" in data.get("cuda_oom", {})
    }
    if oom:
        basis["cuda_oom_first_line"] = oom
    allocation = diagnostics.allocation_scope(facts["endpoints"])
    labels = {
        node: details["exception_rank_labels"]
        for node, details in allocation.get("by_endpoint", {}).items()
        if basis["exit_codes"][node] and details["exception_rank_labels"]
    }
    if labels:
        basis["nonzero_oom_rank_labels"] = labels
    status = {
        node: data["cuda_oom_status"]
        for node, data in facts["endpoints"].items()
        if basis["exit_codes"][node] and data.get("cuda_oom_status")
    }
    if status:
        basis["nonzero_cuda_oom_status"] = status
    return study.common_args(tables), basis


def _observed_variant(replay, ref, reference):
    from .reporting import measurement_scope

    if not reference or not isinstance(ref, str):
        raise ValueError("an observed variant requires a top-level observed measurement")
    data, _ = replay.verify(ref)
    if data["settings"].get("reference") != reference:
        raise ValueError(f"{ref} was not checked against {reference}")
    scope = measurement_scope(data)
    return _observed_args(replay.store, data), dict(
        observed=ref,
        reference=reference,
        numerical_use=scope["numerical_use"],
        workload_complete=scope["workload_complete"],
        initial_identity=scope["initial_identity"],
        printed_only=scope["printed_only"],
        mismatched_fields=scope["mismatched_fields"],
        failed_steps=scope["failed_steps"],
        compared_steps=scope["compared_steps"],
    )


def _resolve_variants(replay, inputs, observed):
    """Expand exact printed alternatives without inheriting missing flags or policy."""
    variants = inputs.get("variants")
    if not isinstance(variants, dict):
        return inputs, {}, {}
    base = inputs.get("args")
    changes, sources, checks = {}, {}, {}
    for label, item in variants.items():
        if not isinstance(item, dict) or not {"experiment", "observed"}.intersection(item):
            changes[label] = item
            continue
        if not isinstance(base, dict) or not changes or next(iter(changes.values())) != {}:
            raise ValueError(
                "for printed alternatives provide base args and unchanged first variant {}"
            )
        if set(item) == {"observed"}:
            args, checks[label] = _observed_variant(replay, item["observed"], observed)
        elif set(item) == {"experiment"}:
            args, sources[label] = _printed_inputs(replay.store, item["experiment"])
        else:
            raise ValueError("use a separate hypothetical variant for changes to a printed run")
        if args.keys() != base.keys():
            raise ValueError(
                f"{label}: printed cost fields differ: {sorted(args.keys() ^ base.keys())}"
            )
        changes[label] = {"args": args}
    return dict(inputs, variants=changes), sources, checks


def evaluate(
    rt, action, request, *, observed=None, log=None, experiment=None, use_printed_base=False
):
    replay = m.Replay(rt.store)
    basis = None
    base_check = None
    if type(use_printed_base) is not bool or (
        use_printed_base and (action != "cost" or not experiment)
    ):
        raise ValueError("use_printed_base requires cost and an explicit settled experiment")
    if experiment is not None:
        if log is not None or observed is not None:
            raise ValueError("experiment, observed and log are mutually exclusive")
        if not isinstance(request, dict) or ("args" in request and not use_printed_base):
            raise ValueError(
                "keep experiment inputs intact; vary settings under variants. "
                "To replace a cost file's assumed args entirely, pass use_printed_base=true."
            )
        args, basis = _printed_inputs(rt.store, experiment)
        if use_printed_base:
            if not request.get("args") or not request.get("variants"):
                raise ValueError("use_printed_base needs explicit args and named variants")
            # Check the old base separately. Only the printed table supplies defaults
            # for the new variants; never mix fields from two different workloads.
            base_check = study.check_inputs({"args": request["args"]}, "reference", args)
        inputs = dict(request, args=args)
    else:
        inputs = _inputs(replay, request, observed, log)
    if action == "bounds":
        if inputs.keys() - {"args", "rates", "queries", "target_rows"}:
            raise ValueError(
                "bounds expects args or observed/log, optional rates, target_rows and queries"
            )
        result = {}
        if "args" in inputs:
            try:
                result["layout"] = study.layout_bounds(
                    inputs["args"], target_rows=inputs.get("target_rows"), **inputs.get("rates", {})
                )
            except model.UnsupportedLayout as exc:
                if "queries" not in inputs:
                    raise
                # Keep the evidence link. Queries take explicit arguments only.
                # Never fall back to a synthetic PP=1 layout or inferred stage partition.
                result["layout_unavailable"] = dict(
                    reason=str(exc),
                    scope="只返回独立 queries 的解。参数由调用者给定，未按实际布局核验，"
                    "不含整步预测。布局的 rates 和 target_rows 未参与计算。",
                )
        elif "rates" in inputs or "target_rows" in inputs:
            raise ValueError("rates and target_rows need layout args, observed or log")
        if "queries" in inputs:
            result["solutions"] = study.solve(inputs["queries"])
        if not result:
            raise ValueError("provide observed, log, args or queries")
    else:
        root = os.getenv("FLAGSCALE_SOURCE_ROOT")
        inputs, variants, checks = _resolve_variants(replay, inputs, observed)
        payload = dict(inputs)
        capacity = payload.pop("capacity_bytes", None)
        if "variants" in inputs:
            if (observed or basis) and (
                not isinstance(payload["variants"], dict)
                or next(iter(payload["variants"].values()), None) != {}
            ):
                raise ValueError("first variant must be the unchanged reference {}")
            result = study.screen(payload, flagscale_root=root, capacity_bytes=capacity)
        else:
            result = model.compare(payload, flagscale_root=root, capacity_bytes=capacity)
        # Only exact printed layouts carry observed OOM signals. A hypothetical
        # change never inherits a failure, even when its predicted size ties.
        if "screen" in result:
            printed = {result["reference"]: basis, **variants}
            conflicts = {
                label: row.get("headroom_bytes")
                for label, row in result["rows"].items()
                if (source := printed.get(label))
                and (source.get("nonzero_oom_rank_labels") or source.get("nonzero_cuda_oom_status"))
            }
            if conflicts:
                result["screen"]["oom_vs_headroom_bytes"] = conflicts
                result["limitations"].append(
                    "oom_vs_headroom_bytes: nonzero endpoint with rank-labelled OOM exception "
                    "or explicit CUDA out-of-memory status "
                    "versus estimated spare bytes (null without capacity). Not a measured peak, "
                    "correction, or future feasibility verdict."
                )
        if checks:
            result["observed_variants"] = checks
            result["limitations"].append(
                "Formula ranking is independent of observed_variants. Check numerical_use "
                "before citing actual results. A matching estimate does not imply equivalent runs."
            )
        if variants:
            result["printed_variants"] = variants
            result["limitations"].append(
                "One shared hardware profile. Neither transport, implementation nor realized work "
                "is inferred from printed arguments. Check nonzero exits and OOM reports separately."
            )
    if basis:
        result["printed_basis"] = basis
    if base_check is not None:
        result["base_check"] = dict(base_check, variant=result["reference"])
        result["limitations"].append(
            "Recomputed under the printed base. Variant names are labels only. Check "
            "base_check and explicit overrides before interpreting the new order. "
            "No speedup across different workloads is implied."
        )
    return inputs, result


def _sources(observed, result):
    refs = [observed] if observed else []
    refs.extend(item["observed"] for item in result.get("observed_variants", {}).values())
    for source in [result.get("printed_basis"), *result.get("printed_variants", {}).values()]:
        if source:
            refs.extend([source["attempt"], source["settled"]])
    return list(dict.fromkeys(refs))


def _read_request(store, path):
    """Parse and fingerprint the same bytes even if the working file is replaced later."""
    raw = endpoints.workspace_file(store.root, path).read_bytes()
    return m.parse(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()


def _formula_env():
    return {x: os.getenv(x, "1") for x in ("NVTE_FLASH_ATTN", "NVTE_FUSED_ATTN")}


def assessment(action, inputs, result, observed, *, input_sha256=None):
    """Retain original order explicitly: canonical JSON sorts mapping keys."""
    record = dict(action=action, inputs=inputs, observed=observed, versions=VERSIONS, result=result)
    if input_sha256 is not None:
        record["input_sha256"] = input_sha256
    if action == "cost":
        record["order"] = list(inputs.get("variants", result["rows"]))
        record["formula_env"] = _formula_env()
    return record


def _registered_cost(store, ref):
    if not isinstance(ref, str) or "@" not in ref:
        raise ValueError("reference requires an exact version of a registered cost study")
    row = store.lookup(ref)
    saved = row["data"].get("cost_study")
    if not isinstance(saved, dict) or saved.get("action") != "cost":
        raise ValueError("no registered cost study at that version")
    return row, saved


def cost_table(rt, args):
    """Quote one immutable study, without refreshing its model or opening a training log."""
    if args.keys() - {"reference", "variant"}:
        raise ValueError("cost_table is read-only: use reference and optional variant")
    ref = args.get("reference")
    _, saved = _registered_cost(rt.store, ref)
    result = saved["result"]
    current = rt.store.current(ref.partition("@")[0])
    names = saved["order"]
    screen = result.get("screen", {})
    excluded = screen.get("not_comparable", {})
    if "variant" in args:
        if args["variant"] not in names:
            raise ValueError("variant not in the requested cost version")
        names = [args["variant"]]

    def cell(value):
        # Preserve distinct labels without letting file-supplied Markdown add columns or links.
        return re.sub(r"[^\w .@/+:=-]", lambda m: f"&#{ord(m[0])};", value)

    lines = [f"公式估算（未实测） · {cell(ref)} · {cell(result['memory_basis'])}"]
    if current != ref:
        lines.append(f"本表引用历史版本，当前版本为 {cell(current)}。")
    if source := result.get("sensitivity"):
        lines.append(f"沿用 {cell(source['source'])} 的候选，未重新核查日志。")
    hw = result["hardware"]
    lines.append(
        f"假设每机 {hw['devices_per_node']} 卡，每卡 {hw['tflops']} TFLOP/s，"
        f"HBM、机内、机间有效带宽分别为 {hw['hbm_gbps']}、{hw['intra_gbps']}、"
        f"{hw['inter_gbps']} GB/s。"
    )
    if latency := [f"{key}={hw[key]}" for key in sorted(model.HARDWARE_LATENCIES & hw.keys())]:
        lines.append("延迟假设 " + "、".join(latency))
    if screen.get("capacity_bytes") is not None:
        lines.append(f"假设容量 {screen['capacity_bytes']} B，余量为容量减估计峰值。")
    lines.extend(
        [
            "",
            "| 方案 | 步时 ms | 峰值 B | 峰值 GB | 峰值 GiB | 余量 B | 记录限制 |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for name in names:
        if name in excluded:
            lines.append(f"| {cell(name)} | — | — | — | — | — | 不可比，{cell(excluded[name])} |")
            continue
        row = result["rows"][name]
        peak = row["peak_bytes"]
        notes = []
        if name in screen.get("oom_vs_headroom_bytes", {}):
            notes.append("原作业有 OOM 信号")
        if check := result.get("observed_variants", {}).get(name):
            notes.append(cell(check["numerical_use"]))
        lines.append(
            f"| {cell(name)} | {row['step_ms']:.3f} | {peak} | {peak / 10**9:.3f} | "
            f"{peak / 2**30:.3f} | {row.get('headroom_bytes', '—')} | {'，'.join(notes) or '—'} |"
        )
    lines.extend(["", "峰值以字节为准。估算无法证明容量可行、数值等价或实测收益。"])
    return dict(reference=ref, current=current, markdown="\n".join(lines))


def _sensitivity(rt, args):
    """Vary assumptions on frozen inputs. Do not silently rebuild candidate rows from logs."""
    if args.keys() - {
        "reference",
        "model",
        "id",
        "sources",
        "write_id",
        "investigation",
        "expected",
    }:
        raise ValueError("cost with reference takes model overrides only, no new input sources")
    ref = args["reference"]
    _, saved = _registered_cost(rt.store, ref)
    if saved.get("versions") != VERSIONS or saved.get("formula_env") != _formula_env():
        raise ValueError("cost formula or environment changed since the referenced study")
    overrides = args.get("model", {})
    if (
        not isinstance(overrides, dict)
        or overrides.keys() - {"hardware", "capacity_bytes"}
        or not isinstance(overrides.get("hardware", {}), dict)
        or ("capacity_bytes" in overrides and overrides["capacity_bytes"] is None)
    ):
        raise ValueError("only model.hardware fields and capacity_bytes can vary with reference")
    original, prior = saved["inputs"], saved["result"]
    request = original | overrides
    request["hardware"] = original["hardware"] | overrides.get("hardware", {})
    if "variants" in original:
        variants, order = original["variants"], saved["order"]
        if set(order) != set(variants) or len(order) != len(variants):
            raise ValueError("inconsistent stored cost variant order")
        request["variants"] = {name: variants[name] for name in order}
    inputs, result = evaluate(rt, "cost", request)
    if any(result[k] != prior[k] for k in ("formula", "memory_basis")):
        raise ValueError("memory formula changed since the referenced study")
    # Keep the original numerical and failure caveats visible. Only the parent
    # version is a direct source here. No original receipt has been reverified.
    for key in ("printed_basis", "printed_variants", "observed_variants", "base_check"):
        if key in prior:
            result[key] = prior[key]
    conflicts = prior.get("screen", {}).get("oom_vs_headroom_bytes")
    if conflicts:
        result["screen"]["oom_vs_headroom_bytes"] = {
            label: result["rows"].get(label, {}).get("headroom_bytes") for label in conflicts
        }
    result["sensitivity"] = dict(
        source=ref,
        previous_hardware=original["hardware"],
        previous_capacity_bytes=original.get("capacity_bytes"),
        previous_by_step_ms=prior.get("screen", {}).get("by_step_ms"),
        scope="Stored inputs only. Original observations and OOM warnings are historical. "
        "No new measurement or log verification.",
    )
    return inputs, result


def check_inputs(rt, args):
    """Read only. A post-run comparison must not become a pre-run forecast."""
    if args.keys() - {"experiment", "variant", "reference", "model", "input"}:
        raise ValueError("cost_inputs is read-only: use experiment, variant and one input source")
    if len(args.keys() & {"reference", "model", "input"}) != 1:
        raise ValueError("choose exactly one of reference, input or model")
    variant = args.get("variant")
    if not isinstance(variant, str) or not variant:
        raise ValueError("specify an exact variant name")
    if "reference" in args:
        ref = args["reference"]
        row, saved = _registered_cost(rt.store, ref)
        if variant not in saved["result"]["rows"]:
            raise ValueError("variant has no computed row in this study")
        request = saved["inputs"]
        source = dict(reference=ref)
        if "input_sha256" in saved:
            source["input_sha256"] = saved["input_sha256"]
    elif "input" in args:
        request, digest = _read_request(rt.store, args["input"])
        source = dict(input_sha256=digest, registered=False)
    else:
        request = args["model"]
        source = dict(inline=True, registered=False)
    printed, basis = _printed_inputs(rt.store, args.get("experiment"))
    check = study.check_inputs(request, variant, printed)
    if "reference" in args:
        attempt = rt.store.lookup(basis["attempt"])
        source["recorded_before_attempt"] = row["at"] < attempt["at"]
        # A matching layout or file hash cannot establish which version was cited.
        source["direct_attempt_input"] = ref in attempt["links"].get("input", ())
        source["link_scope"] = (
            "Exact study version only. A direct link does not establish why a variant was chosen. "
            "Indirect references are not checked."
        )
    return dict(check, source=source, printed_basis=basis)


def measure(rt, action, args):
    if "input" in args and "model" in args:
        raise ValueError("supply either input or model")
    request, digest = args.get("model", {}), None
    observed = args.get("observed")
    if action == "cost" and "reference" in args:
        inputs, result = _sensitivity(rt, args)
        derived = [args["reference"]]
    else:
        if "input" in args:
            request, digest = _read_request(rt.store, args["input"])
        inputs, result = evaluate(
            rt,
            action,
            request,
            observed=observed,
            log=args.get("log"),
            experiment=args.get("experiment"),
            use_printed_base=args.get("use_printed_base", False),
        )
        derived = _sources(observed, result)
    if "id" not in args:
        return result
    sources = [*args.get("sources", []), *derived]
    ref = rt.record(
        dict(
            kind="evidence",
            id=args["id"],
            investigation=args.get("investigation"),
            expected=args.get("expected", 0),
            sources=sources,
            write_id=args.get("write_id"),
            data=dict(
                summary="Formula estimate only: " + action,
                cost_study=assessment(action, inputs, result, observed, input_sha256=digest),
            ),
        )
    )
    return dict(result, ref=ref)


def attach(rt, kwargs):
    """An explicit request on a proposal runs before recording, never at launch."""
    data = kwargs["data"]
    spec = dict(data["cost_request"])
    observed = spec.pop("observed", None)
    experiment = spec.pop("experiment", None)
    use_printed_base = spec.pop("use_printed_base", False)
    digest = None
    if "input" in spec:
        if set(spec) != {"input"}:
            raise ValueError("use cost_request.input or inline settings, not both")
        spec, digest = _read_request(rt.store, spec["input"])
    action = "cost" if kwargs["kind"] == "candidate" else "bounds"
    inputs, result = evaluate(
        rt,
        action,
        spec,
        observed=observed,
        experiment=experiment,
        use_printed_base=use_printed_base,
    )
    kwargs["sources"] = [*kwargs.get("sources", []), *_sources(observed, result)]
    kwargs["data"] = dict(
        data, cost_study=assessment(action, inputs, result, observed, input_sha256=digest)
    )
    return result
