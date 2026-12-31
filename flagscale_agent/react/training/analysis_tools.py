"""Native bindings to the same Skill graph tools available on collection hosts."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
import re
import subprocess
import sys
from collections import Counter
from importlib import import_module
from pathlib import Path

from .endpoints import workspace_file
from .helpers import check_writable, stage
from .native import INT, OBJ, STR, STRINGS, Native, schema
from .store import SCRIPTS, records, refs
from .survey import trace_inventory

profile_step = import_module(SCRIPTS + "profile.profile_step")
profile_query = import_module(SCRIPTS + "profile.profile_query")
SCRIPTS_DIR = Path(profile_step.__file__).parent.parent


def directory(root, value, *, new=False):
    path = root / value
    if (
        path.resolve() != path
        or root not in path.parents
        or (path.exists() if new else not path.is_dir())
    ):
        raise ValueError("expected a workspace directory, new for outputs")
    return str(path)


def invoke(command, root):
    p = subprocess.run(command, cwd=root, capture_output=True, text=True)
    if p.returncode:
        raise ValueError(p.stderr or "profile command failed")
    return p.stdout


def _binding(rt, supplied):
    """Validate exact input versions before running an expensive local analysis."""
    sources = refs(supplied)
    role = "main"
    with rt.store.connection() as db:
        if rt.actor != "main":
            assignment = f"delegation/{rt.actor}@1"
            row = db.execute("SELECT data FROM records WHERE ref=?", (assignment,)).fetchone()
            if not row or (contract := json.loads(row[0]))["issue"] != rt.issue:
                raise ValueError("profile outside this worker's investigation")
            role = contract["role"]
            sources = refs([*sources, assignment])
        if (
            sources
            and db.execute(
                """SELECT 1 FROM json_each(?) WHERE NOT EXISTS (
                   SELECT 1 FROM tr_mail WHERE issue=? AND ref=json_each.value
               ) LIMIT 1""",
                (json.dumps(sources), rt.issue),
            ).fetchone()
        ):
            raise ValueError("unknown or out-of-scope profile sources")
    return role, sources


def _dag_scope(graph):
    """Separate capture inventory from retained rows after an optional sink restriction."""
    rows = graph["events"] if isinstance(graph, dict) else graph
    metadata = graph.get("analysis", {}) if isinstance(graph, dict) else {}
    scope, partial = {}, {}

    def label(value):
        if value is None or str(value).strip() in ("", "unassigned"):
            return None
        return str(value)

    for key in ("run", "step"):
        declared = label(metadata.get(key))
        values = Counter(label(row.get(key)) for row in rows)
        missing = values.pop(None, 0)
        if declared is not None:
            values[declared] += 1
        if len(values) > 1:
            raise ValueError("mixed runs or steps in one profile graph")
        if 0 < missing < len(rows):
            partial[key] = len(rows) - missing
        # An assembled graph carries its verified label in analysis, not on each
        # row. In a raw DAG, one labeled event cannot identify an unlabeled path.
        if declared is not None or (values and not missing):
            scope[key] = next(iter(values))

    def rank(value):
        if type(value) is not int or value < 0:
            raise ValueError("expected nonnegative integer rank")
        return value

    observed = Counter(rank(row["rank"]) for row in rows if "rank" in row)
    labeled = sum(observed.values())
    if 0 < labeled < len(rows):
        partial["rank"] = labeled
    if "ranks" in metadata:
        inventory = metadata["ranks"]
        if not isinstance(inventory, list):
            raise ValueError("expected a list of nonnegative integer ranks")
        ranks = {rank(value) for value in inventory}
        if len(ranks) != len(inventory) or not observed.keys() <= ranks:
            raise ValueError("rank inventory mismatch in profile graph")
    else:
        ranks = set(observed)
    if ranks or "ranks" in metadata:
        scope["ranks"] = sorted(ranks)
        scope["included_ranks"] = sorted(observed)
    coverage = metadata.get("coverage", {})
    if isinstance(coverage, dict) and "rank_inventory_supplied" in coverage:
        supplied = coverage["rank_inventory_supplied"]
        if type(supplied) is not bool:
            raise ValueError("rank_inventory_supplied must be a boolean")
        scope["rank_inventory_supplied"] = supplied
    if partial:
        scope["partial_labels"] = partial
    return scope


def _check_copied_sample(sample, step, ranks, count, counterfactual):
    """A path excerpt must describe this replay, even when the graph stays remote."""
    if not isinstance(sample, dict) or sample.get("counterfactual") is not counterfactual:
        raise ValueError("inconsistent path_sample replay")
    if sample.get("connection") == "oversize_labels":
        indices = sample.get("work_idx")
        if (
            not isinstance(indices, list)
            or any(type(i) is not int or not 0 <= i < count for i in indices)
            or sample.keys() - {"scope", "counterfactual", "work_idx", "connection"}
        ):
            raise ValueError("invalid compact path_sample")
        return
    details = sample.get("events")
    if sample.get("step") != step or not isinstance(details, dict):
        raise ValueError("inconsistent path_sample step")
    for row in details.values():
        if (
            not isinstance(row, dict)
            or type(row.get("rank")) is not int
            or row["rank"] not in ranks
            or type(row.get("idx")) is not int
            or not 0 <= row["idx"] < count
        ):
            raise ValueError("inconsistent path_sample event")
    work = sample.get("work")
    if not isinstance(work, list) or any(not isinstance(k, str) or k not in details for k in work):
        raise ValueError("invalid path_sample work")
    links = sample.get("links")
    if not isinstance(links, list) or any(
        not isinstance(edge, dict)
        or any(not isinstance(edge.get(k), str) or edge[k] not in details for k in ("src", "dst"))
        for edge in links
    ):
        raise ValueError("invalid path_sample links")


def _chrome_events(stream):
    """Decode one traceEvents member at a time, including compact one-line JSON."""
    buf, pos, eof = "", 0, False
    space = re.compile(r"[ \r\n\t]*")

    def reject(value):
        raise ValueError(f"non-finite Chrome JSON number: {value}")

    decoder = json.JSONDecoder(object_pairs_hook=records.unique_object, parse_constant=reject)

    def refill():
        nonlocal buf, pos, eof
        part = stream.read(64 * 1024)
        buf, pos, eof = buf[pos:] + part, 0, not part

    def peek():
        nonlocal pos
        while True:
            pos = space.match(buf, pos).end()
            if pos < len(buf) or eof:
                return buf[pos : pos + 1]
            refill()

    def take(token):
        nonlocal pos
        if peek() != token:
            raise ValueError(f"invalid Chrome JSON, expected {token!r}")
        pos += 1

    def value():
        nonlocal pos
        peek()
        while True:
            try:
                obj, end = decoder.raw_decode(buf, pos)
            except json.JSONDecodeError as exc:
                # A malformed value must not cause us to buffer the rest of a large trace.
                if eof or (exc.pos < len(buf) - 6 and not exc.msg.startswith("Unterminated")):
                    raise
            else:
                if eof or end < len(buf) and buf[end] not in ".eE":
                    pos = end
                    return obj
                if end < len(buf) - 3:
                    raise ValueError("invalid Chrome JSON number")
            refill()

    def array():
        take("[")
        if peek() != "]":
            yield value()
            while peek() == ",":
                take(",")
                yield value()
        take("]")

    # Chrome also exports a bare event array without the metadata envelope.
    if peek() == "[":
        yield from array()
        if peek():
            raise ValueError("unexpected trailing Chrome JSON data")
        return
    take("{")
    keys = set()
    while peek() != "}":
        if keys:
            take(",")
        key = value()
        if not isinstance(key, str) or key in keys:
            raise ValueError("invalid or duplicate Chrome JSON key")
        keys.add(key)
        take(":")
        if key != "traceEvents":
            value()
            continue
        yield from array()
    take("}")
    if "traceEvents" not in keys or peek():
        raise ValueError("expected one Chrome JSON object with traceEvents")


def _trace(root, path):
    """Hash exactly the original bytes while streaming, including gzip headers."""
    digest = hashlib.sha256()

    class Reader(io.RawIOBase):
        def readable(self):
            return True

        def readinto(self, b):
            n = raw.readinto(b)
            digest.update(memoryview(b)[:n])
            return n

    with path.open("rb") as raw, io.BufferedReader(Reader()) as src:
        data = gzip.GzipFile(fileobj=src, mode="rb") if src.peek(2)[:2] == b"\x1f\x8b" else src
        with io.TextIOWrapper(data, encoding="utf-8-sig") as stream:
            result = trace_inventory(_chrome_events(stream))
    return dict(
        result,
        input_sha256=digest.hexdigest(),
        graph_verified=False,
        output=str(path.relative_to(root)),
        scope_note="单文件 Chrome Trace。热点为各模块显式通信与其他 Kernel 各自的累计时长首项，"
        "含重叠。缺失标签需另查，未验证全体 rank、关键路径或端到端收益。",
    )


def _copied_summary(raw):
    """Check the reported shape, never resolve paths or claim the source graph was verified."""
    item = json.loads(raw, object_pairs_hook=records.unique_object)
    if not isinstance(item, dict) or not isinstance(item.get("replay"), dict):
        raise ValueError("expected profile_step summary.json with replay")
    timing = item["replay"]
    events = item.get("events")
    if (
        not isinstance(item.get("graph_id"), str)
        or not item["graph_id"]
        or not item.get("run")
        or not isinstance(item["run"], str)
        or type(item.get("step")) not in (int, str)
        or item["step"] == ""
        or type(events) is not int
        or events <= 0
        or timing.get("graph_id") != item["graph_id"]
        or type(timing.get("events")) is not int
        or timing["events"] != events
        or type(timing.get("path_events")) is not int
        or not 0 <= timing["path_events"] <= events
    ):
        raise ValueError("inconsistent profile summary and replay")
    ranks = item.get("ranks")
    included = item.get("included_ranks", [])
    for ids in (ranks, included):
        if (
            not isinstance(ids, list)
            or any(type(i) is not int or i < 0 for i in ids)
            or len(ids) != len(set(ids))
        ):
            raise ValueError("invalid summary rank inventory")
    if not ranks or not set(included) <= set(ranks):
        raise ValueError("invalid summary rank coverage")
    if "labeled_layers" in item and (
        type(item["labeled_layers"]) is not int or not 0 <= item["labeled_layers"] <= events
    ):
        raise ValueError("invalid summary labeled_layers event count")
    if "sampled_scope_ns" in item:
        spans = item["sampled_scope_ns"]
        if (
            not isinstance(spans, dict)
            or not spans
            or not spans.keys() <= {str(r) for r in ranks}
            or any(type(n) is not int or n < 0 for n in spans.values())
        ):
            raise ValueError("invalid sampled_scope_ns rank or duration")
    for key in (
        "duration_ms",
        "parent_ms",
        "measured_parent_ms",
        "delta_ms",
        "replay_error_ms",
        "savings_ms",
    ):
        if key in timing or key == "duration_ms":
            val = timing.get(key)
            if (
                type(val) not in (int, float)
                or not math.isfinite(val)
                or (key not in ("delta_ms", "savings_ms") and val < 0)
            ):
                raise ValueError(f"invalid {key} in summary")
    nanos = timing.get("duration_ns")
    if type(nanos) is not int or not math.isclose(nanos / 1e6, timing["duration_ms"], abs_tol=1e-6):
        raise ValueError("inconsistent summary duration")
    if "measured_parent_ms" in timing:
        delta = timing.get("parent_ms", timing["duration_ms"]) - timing["measured_parent_ms"]
        if not math.isclose(timing.get("delta_ms", delta), delta, abs_tol=1e-6) or not math.isclose(
            timing.get("replay_error_ms", abs(delta)), abs(delta), abs_tol=1e-6
        ):
            raise ValueError("inconsistent summary delta_ms")
    elif "delta_ms" in timing or "replay_error_ms" in timing:
        raise ValueError("summary error requires measured_parent_ms")
    if "path_sample" in item:
        _check_copied_sample(
            item["path_sample"],
            item["step"],
            set(item.get("included_ranks", ranks)),
            events,
            bool(timing.get("cost_ns")),
        )
    # The uploaded file has no authority to provide an actor, ref, receipt or local paths.
    fields = (
        "graph_id",
        "run",
        "step",
        "events",
        "ranks",
        "included_ranks",
        "rank_inventory_supplied",
        "included",
        "cross_rank_links",
        "labeled_layers",
        "sampled_scope_ns",
        "serial_launches",
        "links",
        "gaps",
        "replay",
        "path_sample",
        "clip_overlaps",
    )
    return dict(
        {k: item[k] for k in fields if k in item},
        input_sha256=hashlib.sha256(raw).hexdigest(),
        graph_verified=False,
        scope_note="仅登记拷回的摘要。未读取或验证原图、原始事件或实测步时。事件和依赖需在原图所在端查询。",
    )


def _receipt(root, action, args, result, role):
    """Keep scope and output references without copying DAG paths or event arrays."""
    data = dict(action=action, role=role)
    if action == "trace":
        return dict(data, **result, input=result["output"])
    if action == "collective":
        return dict(data, **result, input=args["input"], graph_verified=False)
    summary = result.get("replay", result)
    scope = result.get("evidence", result)
    if action == "critical_path" and (
        "candidate" in args or args.get("filters", {}).get("candidate") is not None
    ):
        # Duration and path describe the alternate DAG. Only the calibration is for the parent.
        data["parent_scope"] = {
            k: scope[k]
            for k in (
                "run",
                "step",
                "ranks",
                "included_ranks",
                "rank_inventory_supplied",
                "partial_labels",
            )
            if k in scope
        }
        scope = result.get("candidate_evidence", {})
    if action == "replay":
        manifest = workspace_file(root, Path(args["graph"]) / "manifest.json")
        scope = json.loads(manifest.read_bytes())
        if scope.get("graph_id") != result["graph_id"]:
            raise ValueError("graph manifest changed during replay")
    for key in (
        "graph_id",
        "run",
        "step",
        "ranks",
        "events",
        "included",
        "serial_launches",
        "cross_rank_links",
        "labeled_layers",
        "included_ranks",
        "rank_inventory_supplied",
        "partial_labels",
    ):
        if key in scope:
            data[key] = scope[key]
    if "path_sample" in result:
        data["path_sample"] = result["path_sample"]
    if "sampled_scope_ns" in result:
        spans = result["sampled_scope_ns"].values()
        data["sampled_rank_spans_ns"] = dict(count=len(spans), min=min(spans), max=max(spans))
    if "ranks" in data:
        data["rank_count"] = len(data["ranks"])
    if "included_ranks" in data:
        data["included_rank_count"] = len(data["included_ranks"])
    if "gaps" in scope:
        gaps = scope["gaps"]
        if isinstance(gaps, list):
            gaps = dict(
                Counter(
                    g.get("reason", "unspecified") if isinstance(g, dict) else "unspecified"
                    for g in gaps
                )
            )
        data["gaps"] = gaps
    for key in (
        "duration_ms",
        "parent_ms",
        "savings_ms",
        "measured_parent_ms",
        "replay_error_ms",
        "delta_ms",
    ):
        if key in summary:
            data[key] = summary[key]
    if "measured_parent_ms" in data and "delta_ms" not in data:
        data["delta_ms"] = data.get("parent_ms", data["duration_ms"]) - data["measured_parent_ms"]
    if action == "critical_path":
        data.update(events=len(result["finish_ms"]), path_size=len(result["path"]), output="inline")
        if "partial_labels" in data:
            data["gaps"] = {
                **data.get("gaps", {}),
                **{
                    f"partial_{key}_labels": data["events"] - n
                    for key, n in data["partial_labels"].items()
                },
            }
        data["scenarios"] = len(result.get("scenarios", {}))
        data["counterfactual"] = "parent_ms" in result
    elif action == "summary":
        data.update(
            graph_verified=False,
            input_sha256=result["input_sha256"],
            counterfactual=bool(summary.get("cost_ns")),
            path_size=summary["path_events"],
            output=args["input"],
        )
    else:
        name = {"step": "summary.json", "build": "manifest.json", "replay": "result.json"}[action]
        data["output"] = str(Path(args["output"]) / name)
        if action != "build":
            data["counterfactual"] = bool(summary.get("cost_ns"))
            if "path_events" in summary:
                data["path_size"] = summary["path_events"]
    if action == "build":
        data["shard_count"] = len(args["shards"])
        data["report_count"] = len(args.get("reports", []))
    for key in ("input", "graph", "candidate", "clip_overlaps"):
        if key in args:
            data[key] = args[key]
    data["summary"] = {
        k: data[k]
        for k in (
            "run",
            "step",
            "rank_count",
            "included_rank_count",
            "rank_inventory_supplied",
            "partial_labels",
            "cross_rank_links",
            "labeled_layers",
            "sampled_rank_spans_ns",
            "events",
            "duration_ms",
            "parent_ms",
            "delta_ms",
            "measured_parent_ms",
            "replay_error_ms",
            "counterfactual",
            "graph_verified",
        )
        if k in data
    }
    return data


def _prepare(rt, args):
    """Stage a portable binding as evidence only, never as an executed profile."""
    from .native import require_fields

    require_fields(args, "input", "directory", "function")
    if set(args) - {
        "input",
        "directory",
        "function",
        "step_parameter",
        "step_offset",
        "step_pair",
        "sources",
    }:
        raise ValueError(
            "prepare binds a function only. Set target_step, ranks and run at capture time"
        )
    root = rt.store.root
    role, sources = _binding(rt, args.get("sources", []))
    path = workspace_file(root, args["input"])
    if path.suffix != ".py":
        raise ValueError("expected a local Python source file")
    markers = import_module(SCRIPTS + "profile.trace_markers")
    pair, offset = args.get("step_pair"), args.get("step_offset")
    if pair is not None:
        if not (
            isinstance(pair, list)
            and len(pair) == 2
            and all(type(x) is int and x >= 0 for x in pair)
        ):
            raise ValueError("step_pair requires [actual argument, corresponding update ID]")
        difference = pair[1] - pair[0]
        if offset is not None and (type(offset) is not int or offset != difference):
            raise ValueError("step_offset disagrees with step_pair: update = argument + offset")
        offset = difference
    binding = markers.prepare_step(
        path.read_bytes(),
        args["function"],
        step_parameter=args.get("step_parameter"),
        step_offset=offset,
    )
    bundle = stage(rt, ["profile_step"], args["directory"])
    encoded = records.encode(binding).encode()
    digest = hashlib.sha256(encoded).hexdigest()
    binding_path = Path(bundle["directory"]).parent / f"step-{digest}.json"
    if not binding_path.exists() and not binding_path.is_symlink():
        with binding_path.open("xb") as f:
            f.write(encoded)
    if (
        binding_path.is_symlink()
        or not binding_path.is_file()
        or binding_path.read_bytes() != encoded
    ):
        raise ValueError("binding file changed")
    relative = str(binding_path.relative_to(root))
    data = dict(
        title="Profile 接入准备，尚未采集",
        status="prepared_only",
        source=str(path.relative_to(root)),
        role=role,
        binding=binding,
        update_mapping=(
            dict(
                parameter=binding["step_parameter"],
                offset=offset,
                caller_pair=pair,
                rule="target_step 使用更新编号，即实参值加 offset。仍需核对真实调用点。",
            )
            if offset is not None
            else dict(rule="缺少更新编号读取器。外层循环或整次训练不能冒充一次更新。")
        ),
        binding_file=relative,
        binding_sha256=digest,
        bundle=str(Path(bundle["directory"]).relative_to(root)),
        unresolved=["actual_call", "target_step", "ranks", "activities", "capture"]
        + (["read_step"] if binding["step_parameter"] is None else []),
    )
    key = (
        "prepare-"
        + hashlib.sha256(records.encode([rt.actor, data, sources]).encode()).hexdigest()[:24]
    )
    ref = rt.store.record(
        rt.actor,
        "evidence",
        key,
        data,
        sources=sources,
        issue=rt.issue if rt.actor != "main" else None,
        write_id=key,
    )
    return dict(
        ref=ref,
        **data,
        artifacts=[relative, *bundle["artifacts"]],
        usage="在独立采样作业中核验 JSON 摘要，传 parsed JSON 给 trace_markers.bind_step(function, binding, **wrap_step_options)。替换循环实际调用的函数。绑定不会启动采样。",
    )


class Profile(Native):
    name = "profile"
    description = (
        "prepare 指定本轮 Python 源码 input、函数名 function 和已有可写 directory，暂存采集与回放包。已知调用口径时传 step_parameter 和 step_pair=[实参值,日志更新编号]，自动算偏移。不要用整轮入口代替单次更新。"
        "summary 传 input=已拷回的 summary.json，只登记摘要和指纹，不读取原图。"
        "trace 传 input=本轮单份 Chrome trace.json 或 .json.gz，登记文件指纹、模块和热点调查对象，返回 ref。"
        "collective 传 input=events JSON，可传 event=事件ID 选同组同序号同操作。缺显式成员时传 ranks。核对完整性和起止跨度，缺成员按 query 补查。"
        "step 处理 profile_step 已采集的 input 目录，传 ranks 和新 output，一次构图回放。采集钩子随 research(stage) 的 profile_step 部署。"
        "build 分片构图，replay 回放。path_sample 给出回放路径样例和可核查边，不代表实测等待。query/events 查概览、事件、分组、依赖或缺口。"
        "critical_path 传 input=本轮 JSON DAG，按可选 filters.measured_ms 核对整步。"
        "可传 filters.scenarios={情景名:{事件ID:假定毫秒数}} 批量回放、对照路径转移。"
        "更换依赖用 candidate 传另一图。筛选条件和调查范围自选。"
    )
    parameters = schema(
        "prepare step summary trace build replay query events collective critical_path",
        directory=STR,
        function=STR,
        step_parameter=STR,
        step_offset=INT,
        step_pair={
            "type": "array",
            "items": INT,
            "minItems": 2,
            "maxItems": 2,
            "description": "同一次更新的函数实参值和日志更新编号，按此顺序。",
        },
        sources={
            **STRINGS,
            "description": "step/summary/trace/build/replay/collective/critical_path 可关联本调查的精确版本。传 sources（含 []）时返回回执 ref。",
        },
        ranks={
            "type": "array",
            "items": INT,
            "description": "step/build 采集的全局 rank 清单，不代表完整世界规模",
        },
        measured_ms={
            "type": "number",
            "description": "step/replay/critical_path 可选的同口径无采样步时",
        },
        clip_overlaps={"type": "boolean", "description": "step 显式裁剪同流部分重叠并记录原区间"},
        graph=STR,
        output=STR,
        replay=STR,
        workers=INT,
        input=STR,
        event={**STR, "description": "collective 在混合 events 页上选一个事件 ID，例如 r2:123"},
        candidate=STR,
        shards={"type": "array", "items": STRINGS},
        reports=STRINGS,
        view={"type": "string", "enum": ["overview", "events", "links", "group", "gaps"]},
        filters={
            **OBJ,
            "description": "profile_query.py 选项，例如 rank:[0,2], phase:'forward', microbatch:0, limit:30, path:true 或 by:['rank','layer','phase','microbatch']。",
        },
        options={**STRINGS, "description": "构图或回放的非路径选项，例如 ['--measured-ms','421']"},
    )

    def call(self, action, args):
        if action == "prepare":
            return _prepare(self.rt, args)
        if action in ("query", "events"):
            return self._analyze(action, args)
        rt = self.rt
        if action in ("step", "build", "replay"):
            check_writable(rt, Path(directory(rt.store.root, args["output"], new=True)))
        role, sources = _binding(rt, args.get("sources", []))
        fingerprints = {}
        result = self._analyze(action, args, fingerprints)
        try:
            data = _receipt(rt.store.root, action, args, result, role)
            data.update(fingerprints)
            # The ID binds the request, exact links and result, not just a directory name.
            request = {k: v for k, v in args.items() if k != "sources"}
            digest = hashlib.sha256(records.encode([rt.actor, data, sources, request]).encode())
            key = digest.hexdigest()[:24]
            ref = rt.store.record(
                rt.actor,
                "profile",
                key,
                data,
                sources=sources,
                write_id="profile:" + key,
                issue=rt.issue if rt.actor != "main" else None,
            )
        except Exception as exc:
            # Output directories are one-shot. Never report a completed build as failed.
            return {
                "receipt_warning": f"Analysis completed. Receipt unconfirmed: {exc}. Do not rerun.",
                **result,
            }
        return dict(ref=ref, **result) if "sources" in args or action == "trace" else result

    def _analyze(self, action, args, fingerprints=None):
        root = self.rt.store.root

        def file(path):
            return str(workspace_file(root, path))

        def script(name):
            return [sys.executable, "-I", "-B", str(SCRIPTS_DIR / "profile" / name)]

        options = args.get("options", [])
        if action == "trace":
            if set(args) - {"input", "sources"}:
                raise ValueError("trace accepts only input and sources")
            return _trace(root, workspace_file(root, args["input"]))
        if action == "collective":
            if set(args) - {"input", "ranks", "sources", "event"}:
                raise ValueError("collective accepts only input, ranks, event and sources")
            raw = Path(file(args["input"])).read_bytes()
            return dict(
                profile_query.collective(
                    json.loads(raw), args.get("ranks"), event=args.get("event")
                ),
                input_sha256=hashlib.sha256(raw).hexdigest(),
            )
        if action == "summary":
            if set(args) - {"input", "sources"}:
                raise ValueError("summary accepts only input and sources")
            return _copied_summary(Path(file(args["input"])).read_bytes())
        if action == "step":
            source = directory(root, args["input"])
            output = Path(directory(root, args["output"], new=True))
            return profile_step.build_step(
                source,
                output,
                args["ranks"],
                workers=args.get("workers", 1),
                measured_ms=args.get("measured_ms"),
                clip_overlaps=args.get("clip_overlaps", False),
            )
        if action == "critical_path":
            module = import_module(SCRIPTS + "prediction.critical_path")

            def graph_data(key):
                raw = Path(file(args[key])).read_bytes()
                fingerprints[key + "_sha256"] = hashlib.sha256(raw).hexdigest()
                return json.loads(raw)

            extra = dict(args.get("filters", {}))
            if "candidate" in args:
                extra["candidate"] = graph_data("candidate")
                if extra["candidate"] is None:
                    raise ValueError("expected candidate event graph")
            if "measured_ms" in args:
                if "measured_ms" in extra:
                    raise ValueError("specify measured_ms only once")
                extra["measured_ms"] = args["measured_ms"]
            original = graph_data("input")
            scopes = {"evidence": _dag_scope(original)}
            if extra.get("candidate") is not None:
                scopes["candidate_evidence"] = _dag_scope(extra["candidate"])
            result = module.estimate(original, **extra)
            for key, scope in scopes.items():
                if scope:
                    result.setdefault(key, {}).update(scope)
            return result
        if "workers" in args:
            options = [*options, "--workers", str(args["workers"])]
        if action == "build":
            if "ranks" in args:
                if "--ranks" in options:
                    raise ValueError("specify ranks only once")
                options = [*options, "--ranks", *map(str, args["ranks"])]
            if any(
                k.startswith("-")
                and k not in ("--workers", "--ranks", "--serial-launches", "--allow-unbound")
                for k in options
            ):
                raise ValueError("pass file paths via shards, reports and output")
            cmd = script("parallel_graph.py") + [
                "--output",
                directory(root, args["output"], new=True),
            ]
            for shard in args["shards"]:
                cmd.extend(["--shard", *map(file, shard)])
            for report in args.get("reports", []):
                cmd.extend(["--report", file(report)])
            return json.loads(invoke(cmd + options, root))
        graph = directory(root, args["graph"])
        if action == "replay":
            target = directory(root, args["output"], new=True)
            if "measured_ms" in args:
                if "--measured-ms" in options:
                    raise ValueError("specify measured_ms only once")
                options = [*options, "--measured-ms", str(args["measured_ms"])]
            result = profile_step.replay(graph, target, options)
            # The replay is already published. A failed read-only sample must
            # not turn an existing output directory into a failed replay.
            try:
                overview = self._analyze("query", dict(graph=args["graph"], replay=args["output"]))
                result["path_sample"] = overview["path_sample"]
            except (OSError, ValueError, KeyError) as exc:
                result["sample_warning"] = str(exc)
            return result
        view = "events" if action == "events" else args.get("view", "overview")
        cmd = script("profile_query.py") + [graph, view]
        if "replay" in args:
            cmd.extend(["--replay", directory(root, args["replay"])])
        filters = dict(args.get("filters", {}))
        if "workers" in args:
            filters["workers"] = args["workers"]
        for key, value in filters.items():
            flag = "--" + key.replace("_", "-")
            if "--replay".startswith(flag.partition("=")[0]):
                raise ValueError("pass replay directory separately")
            values = value if isinstance(value, list) else [value]
            if key in ("phase", "microbatch") and (
                not values or any(type(v) not in (str, int) or not str(v).strip() for v in values)
            ):
                raise ValueError(f"expected a nonempty {key} label or label list")
            if isinstance(value, bool):
                if value:
                    cmd.append(flag)
                continue
            for i, v in enumerate(values):
                if str(v).startswith("--"):
                    raise ValueError("expected a filter value")
                if not i or flag != "--by":
                    cmd.append(flag)
                cmd.append(str(v))
        return json.loads(invoke(cmd, root))
