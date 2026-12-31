"""Scoped training tools. Agent-selected actions only, no policy for what to try next."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import threading
import time
from importlib import import_module
from pathlib import Path

from ..tools.base import Tool
from . import diagnostics, endpoints, measurements as m, observer, reporting
from .metrics import forecast_check
from .store import ATTEMPT_PURPOSES, SCRIPTS, device_group, measurement_devices, records

STR = {"type": "string"}
STRINGS = {"type": "array", "items": STR}
INT = {"type": "integer"}
NUM = {"type": "number"}
OBJ = {"type": "object"}


def schema(actions, **fields):
    return {
        "type": "object",
        "required": ["action"],
        "properties": {"action": {"type": "string", "enum": actions.split()}, **fields},
    }


def require_fields(args, *names):
    """Report the complete argument gap before reading files or executing a job."""
    missing = [name for name in names if args.get(name) is None]
    if missing:
        raise ValueError("missing arguments: " + ", ".join(missing))


class Native(Tool):
    def __init__(self, rt):
        self.rt = rt

    def execute(self, action, **kwargs):
        kwargs.pop("_override_reason", None)
        try:
            self.rt.ensure()
            if action not in self.parameters["properties"]["action"]["enum"]:
                raise ValueError(f"unsupported {self.name} action")
            return json.dumps(self.call(action, kwargs), allow_nan=False, ensure_ascii=False)
        except Exception as exc:
            return f"ERROR: {self.name}.{action}: {exc}"


def probe(args, env):
    module = import_module(SCRIPTS + "resources.probe_devices")
    program = Path(module.__file__).read_text()
    options = args.get("options", [])
    transport = args.get("transport", [sys.executable, "-I", "-B", "-"])
    if not transport or transport[-1] != "-":
        raise ValueError("use a Python stdin transport")
    code = f"import sys\nsys.argv={['probe_devices.py', *options]!r}\n" + program
    result = subprocess.run(transport, input=code, env=env, capture_output=True, text=True)
    if result.returncode:
        raise ValueError(result.stderr)
    return json.loads(result.stdout)


def watch_processes(rt, args, env):
    """Wait for an observed change, never assign an idle state or start work."""
    options = args.get("options", [])
    watch = args["watch"]
    if not isinstance(watch, dict):
        raise ValueError("watch must specify samples and interval")
    require_fields(watch, "samples", "interval")
    count, interval = watch["samples"], watch["interval"]
    if (
        type(count) is not int
        or count < 2
        or not (type(interval) in (int, float) and math.isfinite(interval) and interval >= 0)
    ):
        raise ValueError("watch needs samples >= 2 and nonnegative interval seconds")
    if "--nvidia" not in options or any(
        a.partition("=")[0] in ("--samples", "--interval") for a in options
    ):
        raise ValueError("use --nvidia and specify sampling cadence in watch only")
    view = import_module(SCRIPTS + "resources.probe_view")
    samples = []
    previous = None
    deadline = time.monotonic()
    for _ in range(count):
        while True:
            remaining = rt.remaining()
            if rt.interrupted() or (remaining is not None and remaining <= 0):
                return dict(
                    samples=samples,
                    watch=dict(samples=count, interval=interval, event="interrupted"),
                )
            delay = deadline - time.monotonic()
            if delay <= 0:
                break
            time.sleep(min(delay, 1.0))
        sample = probe(args, env)
        if "samples" in sample:
            raise ValueError("watch requires one reading per probe")
        samples.append(sample)
        current = view.process_identity(sample)
        if current is None:
            event = "unknown"
            break
        if previous is not None and current != previous:
            event = "changed"
            break
        previous = current
        deadline = time.monotonic() + interval
    else:
        event = "unchanged"
    return dict(samples=samples, watch={"samples": count, "interval": interval, "event": event})


def probe_summary(ref, facts):
    view = import_module(SCRIPTS + "resources.probe_view")
    if "watch" in facts:
        samples = facts["samples"]
        endpoints = samples if len(samples) <= 2 else [samples[0], samples[-1]]
        return dict(
            ref=ref,
            watch=facts["watch"],
            observed=len(samples),
            samples=view.summarize({"samples": endpoints}),
        )
    return dict(ref=ref, samples=view.summarize(facts))


class Experiment(Native):
    name = "experiment"
    description = (
        "占卡作业用 submit，自动保留命令、逐端日志与终态，禁止命令含密钥。device_group 只标识声明的设备集合。"
        "训练与探针的原始输出需传回 stdout/stderr，不能只重定向到远端。进程组检查可暂存 group_probe。"
        "SSH、容器通道放 transport，argv 直接启动前台作业。若 argv 只启动代理客户端，stop 不适用。"
        "probe 默认在本机采样，远端须传 transport。推荐传 id 和 view=summary 分开查看宿主与容器的设备、进程和采集错误。"
        "source 批量快照明确授权的 Python 文件。首次传 id、transport、python_files、directory。传 ref 和 symbols 查已有索引，不访问远端。"
        "probe 可传 watch 等待设备或计算进程变化，失败不表示空闲。"
        "inspect 只读已有 probe 版本，用 ref 展开单份原件或 refs 对照多机多次采样，不连远端。主 Agent 用 show 无参数找回本轮租约。"
        "acquire/show/release 指定 owner 和完整 devices 数组核对设备锁。status/wait 按 id 查看。"
        "多端 wait 在首次核验到局部失败时也会返回，未见 settled 不可当作整组终态。"
        "主会话的默认 wait 也可因新传输告警、调查或作业回执提前返回，不改变被等待作业。"
        "until_settled=true 等整组，until_any 指定执行端列表。endpoint_progress 中 unverified_tail 仅为本地日志排查线索，不是回执。"
        "非零退出先用 diagnose(id) 核验各端日志，查看 rank、报错位置和显存线索。device_observations 按设备核对样本与峰值覆盖。传 compare_id 对照同卡峰值、打印时点显存 printed_memory_mb、执行进度和提交输入。"
        "identity(id,endpoint) 沿原提交通道只核实回执中的直接子进程身份，无需扫描进程表。"
        "获准停止本轮作业时由主 Agent 用 stop(id,endpoint) 逐端请求原包装器终止其独立子进程组。随后核对回执和设备。"
        "collect 仅重取断连回执，不重启。提交须有 id、owner、devices、jobs。"
        "候选试跑关联 candidate 和 prediction 版本。主 Agent 亦可直接用 trial 一次登记改动和事前预测，或显式自由探索。"
    )
    parameters = schema(
        "probe inspect source acquire show release submit status wait identity stop collect diagnose",
        id=STR,
        python_files={
            **OBJ,
            "description": "source 专用，别名到获准的绝对 .py 文件路径。逐个指定，不扫描目录。",
        },
        directory={**STR, "description": "source 使用的本轮已有可写产物目录。"},
        symbols={**STRINGS, "description": "source 要查的静态定义、类型注解或命令行选项。"},
        endpoint={**STR, "description": "identity 指定本次作业登记的执行端标识"},
        compare_id={**STR, "description": "diagnose 对照的另一项已提交作业编号"},
        until_any={**STRINGS, "description": 'wait 提前返回的执行端名，例如 ["a","b"]'},
        until_settled={
            "type": "boolean",
            "description": "wait 忽略局部失败通知，等待整组回执。仍响应超时、中断和观察丢失。",
        },
        markers={
            **STRINGS,
            "description": "diagnose 按需查本次各端 JSON 事件标记名，返回行号、前缀和内容，核对补丁运行分支。",
        },
        ref=STR,
        refs={
            **STRINGS,
            "description": "inspect 对照已登记的探查版本，如 ['probe/x@1','probe/y@1']。",
        },
        view={"type": "string", "enum": ["summary", "raw"]},
        watch={
            "type": "object",
            "description": "配合 --nvidia 观察宿主机。传采样次数和间隔秒数，状态变化或缺测即返回。只报告事实。",
            "required": ["samples", "interval"],
            "properties": {"samples": INT, "interval": NUM},
        },
        path={
            "type": "array",
            "items": {"type": ["integer", "string"]},
            "description": "inspect 从 facts 开始的原始字段路径，如 ['samples',0,'devices']",
        },
        owner=STR,
        devices=STRINGS,
        investigation={**STR, "description": "可选的调查编号，不含 / 或 @。投递到该调查。"},
        sources={**STRINGS, "description": "提交依据的精确版本，如 question/latency@2。"},
        baseline=STR,
        candidate=STR,
        trial={
            "oneOf": [{"type": "string", "enum": ["explore"]}, {"type": "object"}],
            "description": "主 Agent 新候选用 trial={changes:任意改动描述, forecast:{window:[首步,末步],metrics:{mean_step_ms:预计值,peak_bytes:{来源:{设备ID:字节}}}}}，无逐卡依据可省略显存。sources 引用实际使用的优化点或模型估算版本。已有 candidate 只传 forecast。无预测试探用 explore。",
        },
        prediction={
            **STR,
            "description": "复用预测可将 submit_fields 展开为顶层 candidate、prediction，省略 trial。sources 中的 prediction/ 也绑定预测，candidate/ 只引用，不选定候选。",
        },
        seconds={**NUM, "minimum": 0, "description": "wait 最长等待秒数，超时只返回当前状态"},
        timeout={**NUM, "minimum": 0, "description": "wait 的 seconds 别名，不可同时传入"},
        artifacts={**STRINGS, "description": "本轮相对路径清单，记录提交时摘要"},
        question={**STR, "description": "本次实验能检验的问题与改动范围，可省略"},
        gaps={**STRINGS, "description": "当前试验无法回答的问题，可省略"},
        purpose={
            "type": "string",
            "enum": list(ATTEMPT_PURPOSES),
        },
        expected=INT,
        transport={
            **STRINGS,
            "description": "probe/source 在目标运行 Python 的命令数组，以 '-' 接收标准输入。id 只是记录名，不指定主机。",
        },
        options={
            **STRINGS,
            "description": "probe_devices.py 参数。NVIDIA 设备和进程需传 --nvidia。容器内外对照另加 --container 名称 --inside。",
        },
        job_file={
            **STR,
            "description": "submit 可传工作区相对路径 JSON，顶层 jobs 必填，可含 id、owner、devices、purpose。文件内字段无需重复传，设备顺序也须一致。另传 job_sha256、sources 和预测。",
        },
        job_sha256=STR,
        jobs={
            "type": "object",
            "description": "逐端前台命令。远端 transport 用接收 Python 源码的通道，结尾为 python -B -，directory 为新回执目录的绝对路径。可用 expected_host 绑定实测执行端 hostname。",
            "additionalProperties": {
                "type": "object",
                "required": ["argv"],
                "properties": {
                    "argv": {
                        **STRINGS,
                        "description": "前台程序参数数组。逐端传非敏感环境变量可用 ['env','NODE_RANK=0','bash','/path/run.sh']。",
                    },
                    "transport": STRINGS,
                    "directory": STR,
                    "expected_host": STR,
                },
            },
        },
    )

    def __init__(self, rt):
        super().__init__(rt)
        # Local delivery cursor only. Receipts remain readable by every observer,
        # including an actor restored in a new process.
        self._reported = set()
        self._delivery_lock = threading.Lock()

    def _new_failures(self, name, progress):
        with self._delivery_lock:
            new = []
            for node, item in progress["verified_endpoints"].items():
                key = name, node, item["receipt_sha256"]
                if item["exit_code"] != 0 and key not in self._reported:
                    new.append(node)
                    self._reported.add(key)
            return new

    def call(self, action, args):
        rt, s = self.rt, self.rt.store
        env = observer.shell_environment(os.environ)
        if action == "source":
            from .source_snapshot import snapshot

            if "ref" not in args:
                require_fields(args, "id", "directory", "transport", "python_files")
            return snapshot(rt, args, env)
        if "refs" in args:
            from .store import refs

            if (
                action != "inspect"
                or set(args) - {"refs", "view"}
                or args.get("view", "summary") != "summary"
            ):
                raise ValueError(
                    "refs requires inspect summary, without ref, path or probe options"
                )
            selected = refs(args["refs"])
            if not selected or any(not ref.startswith("probe/") for ref in selected):
                raise ValueError("expected exact probe/id@version references")
            view = import_module(SCRIPTS + "resources.probe_view")
            return view.series({ref: s.lookup(ref)["data"]["facts"] for ref in selected})
        if action == "inspect":
            require_fields(args, "ref")
            ref = args["ref"]
            if not ref.startswith("probe/") or "@" not in ref:
                raise ValueError("expected an exact probe/id@version")
            record = s.lookup(ref)["data"]
            facts = record["facts"]
            if args.get("path") or args.get("view") == "raw":
                for key in args.get("path", []):
                    if isinstance(facts, dict) and isinstance(key, str):
                        if key not in facts:
                            raise ValueError(
                                f"{key!r} not recorded here; available fields: {sorted(facts)}. "
                                f"Path starts inside facts. Probe options: {record.get('options', [])}. "
                                "NVIDIA device and compute fields require --nvidia."
                            )
                        facts = facts[key]
                    elif isinstance(facts, list) and type(key) is int and key >= 0:
                        facts = facts[key]
                    else:
                        raise ValueError("use object names or nonnegative array indices")
                return dict(ref=ref, facts=facts)
            return probe_summary(ref, facts)
        if action == "probe":
            facts = watch_processes(rt, args, env) if "watch" in args else probe(args, env)
            ref = None
            if "id" in args:
                ref = rt.record(
                    dict(
                        kind="probe",
                        id=args["id"],
                        expected=args.get("expected", 0),
                        investigation=args.get("investigation"),
                        data={"facts": facts, "options": args.get("options", [])},
                    )
                )
            if args.get("view") == "summary":
                return probe_summary(ref, facts)
            if ref is not None:
                return dict(ref=ref, facts=facts)
            return facts
        if action in ("acquire", "release", "show"):
            if action == "show" and not args:
                if rt.actor != "main":
                    raise ValueError("only coordinator can list leases; use owner and devices")
                return dict(leases=observer.held_by(s.root))
            if not args.get("owner") or not args.get("devices"):
                raise ValueError(
                    "provide owner and devices (full physical ID list); "
                    "coordinator can recover this workspace's leases with action=show alone"
                )
            devices = args["devices"]
            if action != "show" and rt.actor != "main":
                raise ValueError("coordinator manages device leases")
            if action == "release":
                if any(set(d["devices"]) & set(devices) for d in rt.summary()["unsettled"]):
                    raise ValueError("unsettled devices")
            return observer.lease(
                s.root, devices, args["owner"], action, distinguish_local=rt.actor == "main"
            )
        if action == "submit":
            args = endpoints.submission(s.root, args)
            require_fields(args, "id", "owner", "devices", "jobs")
        else:
            require_fields(args, "id")
        name = args["id"]
        if action == "submit":
            jobs = args["jobs"]
            if (
                rt.actor == "main"
                and getattr(rt.workflow, "declare_trials", False)
                and args.get("purpose", "training") == "training"
                and not args.get("trial")
                and (
                    args.get("candidate")
                    or any(
                        isinstance(x, str) and x.startswith("point/")
                        for x in args.get("sources", [])
                    )
                )
                and not (args.get("candidate") and args.get("prediction"))
            ):
                raise ValueError(
                    "未提交。已选候选可传 trial={forecast:事前预测对象} 或用顶层 candidate、prediction 复用已有版本。"
                    "sources 中的 prediction/ 也绑定预测，不能和 trial 共用。"
                    "只有优化点时传 trial={changes:改动,forecast:事前预测对象}。"
                    "无预测的排查和探索可直接传 trial='explore'。"
                )
            endpoints.validate(jobs)
            attempt = dict(args, endpoints=list(jobs))
            attempt["artifacts"] = {
                path: endpoints.fingerprint(endpoints.workspace_file(s.root, path))
                for path in args.get("artifacts", [])
            }
            issue = args.get("investigation") if rt.actor == "main" else rt.issue
            if issue == "main" and rt.actor == "main":
                issue = None
            change = None
            if rt.actor == "main" and rt.workflow:
                change = diagnostics.entry_change(s.heads("main"), attempt)
            result = json.loads(
                observer.submit(
                    s, rt.actor, issue, endpoints.commands(jobs), attempt, env, grant=rt.grant
                )
            )
            if change:
                result["entry_change"] = change
            if clients := [node for node, job in jobs.items() if endpoints.client_only(job)]:
                result["client_endpoints"] = clients
                result["stop_scope"] = (
                    "这些端点的直接子进程是客户端。终止客户端未必能停止实际作业，"
                    "stop 不适用。等待原回执并核对真实占用。下次用 transport 在执行环境内运行包装器。"
                )
            return s.with_routing(result, result["attempt"])
        record = s.lookup(f"attempt/{name}@1")
        attempt = record["data"]
        if action == "stop":
            if rt.actor != "main" or set(args) != {"id", "endpoint"}:
                raise ValueError("coordinator only, stop accepts only id and endpoint")
            node = args["endpoint"]
            if node not in attempt.get("jobs", {}):
                raise ValueError("expected an endpoint registered for this native job")
            if s.history("settled/" + name):
                raise ValueError("already settled, no stop request sent")
            observer.verify(s, attempt["devices"], attempt["owner"])
            status = endpoints.request_stop(s.root, name, node, attempt["jobs"][node], env)
            return dict(
                attempt=name,
                endpoint=node,
                status=status,
                scope="请求不等于退出。核对所有端点的 status、终态与设备。观察中断时用原 id collect。",
            )
        if action == "identity":
            require_fields(args, "endpoint")
            if set(args) != {"id", "endpoint"}:
                raise ValueError("identity uses only id and endpoint from an existing submission")
            if rt.actor != "main" and rt.actor != record["author"]:
                raise ValueError(
                    "only the coordinator or the submitting worker can inspect identity"
                )
            node = args["endpoint"]
            if node not in attempt.get("jobs", {}):
                raise ValueError("expected an endpoint registered for this native job")
            return endpoints.inspect_identity(s.root, name, node, attempt["jobs"][node], env)
        if action == "diagnose":
            details = args.get("view") != "summary"
            other = args.get("compare_id")
            tables = {}
            manifests = {} if other else None
            evidence = diagnostics.inspect_run(
                s,
                name,
                details=details,
                markers=args.get("markers"),
                keep_devices=bool(other),
                argument_tables=tables,
                manifests=manifests,
            )
            if settings := diagnostics.printed_settings(tables):
                evidence = dict(printed_settings=settings, **evidence)
            if other:
                ref = f"attempt/{other}@1"
                previous = s.lookup(ref)["data"]
                if not previous.get("jobs"):
                    raise ValueError("compare_id requires a native job")
                delta = dict(relative_to=ref, **diagnostics.submission_delta(previous, attempt))
                diagnostics.compare_observations(
                    s,
                    other,
                    evidence,
                    delta,
                    details=details,
                    argument_tables=tables,
                    manifests=manifests,
                )
                if not details:
                    evidence["device_observations"].pop("by_device", None)
                # Put the explicitly requested comparison before verbose per-endpoint stacks.
                evidence = dict(submission_delta=delta, **evidence)
            else:
                evidence["comparison_hint"] = (
                    "传 compare_id 对照同卡峰值、同 rank 同步号的显存打印、进度、argv 和附件。附件未验证实际加载。"
                )
            if not details:
                for endpoint in evidence["endpoints"].values():
                    if rows := endpoint.pop("printed_memory_mb", None):
                        endpoint["printed_memory_lines"] = len(rows)
            return evidence
        if action == "collect":
            if rt.actor != "main":
                raise ValueError("coordinator reconciles disconnected endpoints")
            process = s.describe(f"process/{name}")["data"]
            if process["status"] != "local_exited":
                raise ValueError("wait for local observer exit")
            received = endpoints.batch(
                s.root,
                name,
                attempt["jobs"],
                env,
                collect=True,
                confirmed=process.get("confirmed_receipts"),
            )
            return dict(ref=observer.settle(s, name, attempt, received))
        watch = args.get("until_any", [])
        if "until_settled" in args and (
            action != "wait"
            or type(args["until_settled"]) is not bool
            or (args["until_settled"] and "until_any" in args)
        ):
            raise ValueError("until_settled is for wait only and cannot be combined with until_any")
        if "until_any" in args and (
            action != "wait"
            or not isinstance(watch, list)
            or not watch
            or not all(isinstance(n, str) and n in attempt.get("jobs", {}) for n in watch)
        ):
            raise ValueError("until_any requires named endpoints of this native attempt")
        paths = endpoints.evidence(name, watch)
        monitor = (
            action == "wait"
            and not paths
            and not args.get("until_settled")
            and len(attempt.get("jobs", {})) > 1
        )
        candidates = endpoints.evidence(name, attempt["jobs"]) if monitor else {}
        examined = set()
        if "timeout" in args and (action != "wait" or "seconds" in args):
            raise ValueError("wait accepts either seconds or timeout")
        timeout = args.get("seconds", args.get("timeout"))
        if ("seconds" in args or "timeout" in args) and (
            type(timeout) not in (float, int) or not math.isfinite(timeout) or timeout < 0
        ):
            raise ValueError("wait duration must be finite nonnegative seconds")
        deadline = time.monotonic() + timeout if timeout is not None else None
        next_check = 0.0
        next_preview = 0.0
        while True:
            rows = {
                k: history[-1]["data"]
                for k in ("process", "settled", "observation_lost")
                if (history := s.history(f"{k}/{name}"))
            }
            remaining = rt.remaining()
            done = (
                action == "status"
                or "settled" in rows
                or "observation_lost" in rows
                or any((s.root / path).exists() for path in paths.values())
                or rt.interrupted()
                or (remaining is not None and remaining <= 0)
                or (deadline is not None and deadline <= time.monotonic())
                or (
                    not attempt.get("jobs")
                    and rows.get("process", {}).get("status") == "local_exited"
                )
            )
            if not done and candidates:
                available = {n for n, path in candidates.items() if (s.root / path).is_file()}
                # A complete set is being settled by the observer. Never race it
                # by synthesizing a group result in the waiting process.
                if available - examined and len(available) < len(candidates):
                    examined.update(available)
                    progress = diagnostics.endpoint_progress(s, name, attempt)
                    if progress["missing_receipts"]:
                        failed = self._new_failures(name, progress)
                        if failed:
                            return dict(
                                id=name,
                                **rows,
                                observation="partial_failure",
                                newly_failed_endpoints=failed,
                                endpoint_progress=progress,
                                identity_queries=[
                                    dict(action="identity", id=name, endpoint=node)
                                    for node in progress["missing_receipts"]
                                ],
                                note="整组未结算。核实其余端状态，不重提、不释放设备。可继续 wait。",
                            )
            if done:
                receipts = rows.get("settled", {}).get("receipts", {})
                if attempt.get("jobs") and "settled" not in rows:
                    rows["endpoint_progress"] = diagnostics.endpoint_progress(s, name, attempt)
                    if action == "wait":
                        self._new_failures(name, rows["endpoint_progress"])
                if attempt.get("jobs") and receipts:
                    from .receipts import unverified_native_receipts

                    unverified = unverified_native_receipts(s.root, name, attempt, receipts)
                    if unverified:
                        rows.update(
                            unverified_endpoints=unverified,
                            note="账本保留旧终态。无法核实为原生端点原件，不得据此确认作业结果或用量。",
                        )
                        return dict(id=name, **rows)
                    rows["diagnostic_query"] = dict(action="diagnose", id=name)
                    if any(r["exit_code"] for r in receipts.values()):
                        rows.update(diagnostics.signal_summary(s, name))
                    elif action == "wait":
                        notes = diagnostics.signal_summary(s, name)
                        if "diagnostic_error" in notes:
                            rows["diagnostic_error"] = notes["diagnostic_error"]
                        rows.update(diagnostics.output_notes(notes))
                return dict(id=name, **rows)
            if (
                rt.actor == "main"
                and not paths
                and not args.get("until_settled")
                and attempt.get("jobs")
                and time.monotonic() >= next_preview
            ):
                next_preview = time.monotonic() + 5
                preview = diagnostics.pending_preview(
                    s.root,
                    record["ref"],
                    name,
                    attempt["jobs"],
                    rt._previewed_signals,
                    transport_only=True,
                )
                if preview:
                    return dict(
                        id=name,
                        **rows,
                        observation="unverified_tail",
                        **preview,
                        note="仅有本地日志提示，整组未结算。可继续等待或查状态，保留租约，勿重复提交。",
                    )
            if (
                rt.workflow
                and not paths
                and not args.get("until_settled")
                and time.monotonic() >= next_check
            ):
                # Preserve explicit endpoint/group waits. Only the coordinator loop
                # acknowledges the update and dispatches work, never this waiter.
                next_check = time.monotonic() + 1
                if changed := rt.shell_wait_update():
                    return dict(
                        id=name,
                        **rows,
                        observation="research_update",
                        changed=changed,
                        note="另有新证据待处理。当前作业尚未核实终态，保留租约，勿重复提交。",
                    )
            pause = 0.25 if deadline is None else min(0.25, max(0, deadline - time.monotonic()))
            time.sleep(pause if remaining is None else min(pause, max(0, remaining)))


def _forecast_result(prediction, attempt, measurement):
    check = forecast_check(prediction, attempt["devices"], measurement)
    if prediction.get("candidate") != attempt.get("candidate"):
        check["warnings"].append("forecast and attempt do not identify the same candidate version")
    if check["window_matches"] and isinstance(prediction.get("metrics"), dict):
        actual = dict(
            peak_bytes=measurement["evidence"]["peak_bytes"], mean_step_ms=measurement["value"]
        )
        usable = {
            k: v for k, v in prediction["metrics"].items() if k not in check["excluded_metrics"]
        }
        check.update(m.RESIDUALS.compare(usable, actual))
    return check


def bound_forecasts(store, measurement, attempt=None):
    """Join against the immutable submission, even when a newer forecast exists."""
    if attempt is None:
        attempt = store.lookup(f"attempt/{measurement['attempt']}@1")
    inputs = attempt["links"].get("input", [])
    result = {}
    for ref in inputs:
        if ref.startswith("prediction/") and ref not in result:
            data = store.lookup(ref)["data"]
            check = _forecast_result(data, attempt["data"], measurement)
            if check["matched_metrics"]:
                check["query"] = dict(
                    tool="measure", action="residual", forecast=ref, observed=measurement["ref"]
                )
            result[ref] = check
    return result


def _timing(result, rows):
    """Bind each duration to its iteration, before printing any surrounding log context."""
    first, last = result["window"]
    return dict(
        mean_step_ms=result["performance"]["mean_step_ms"],
        steps_ms=[[r["iteration"], r["step_ms"]] for r in rows if first <= r["iteration"] <= last],
    )


def _common_window(replay, measured, args):
    """Recheck two completed runs without redefining either recorded measurement."""
    require_fields(args, "reference", "atol", "rtol", "window")
    ref = args["reference"]
    reference, _ = replay.verify(ref, control=True)
    window = args["window"]
    control, base_rows = replay.compute(
        reference["attempt"], dict(reference["settings"], window=window)
    )
    observed, trial_rows = replay.compute(
        measured["attempt"],
        dict(
            measured["settings"], window=window, reference=ref, atol=args["atol"], rtol=args["rtol"]
        ),
    )

    baseline = _timing(control, base_rows)
    trial = _timing(observed, trial_rows)
    return dict(
        diagnostic_only=True,
        observed=args["observed"],
        reference=ref,
        timing=dict(
            observed=trial,
            reference=baseline,
            observed_over_reference=trial["mean_step_ms"] / baseline["mean_step_ms"],
        ),
        scope=reporting.measurement_scope(observed),
        numerical=observed["numerical"],
        reference_performance=control["performance"],
        observed_performance=observed["performance"],
        **diagnostics.compare_peaks(replay.store, control, observed),
    )


def _record_measurement(rt, args):
    try:
        return m.measure(rt, args)
    except ValueError as error:
        if not str(error).startswith("version conflict measurement/"):
            raise
        key = args.get("id", args["experiment"])
        prior = rt.store.describe(f"measurement/{key}")
        data = prior["data"]
        ref = prior["ref"]
        suggestion = dict(action="verify", observed=ref, window=args["window"])
        detail = (
            f"{ref} 当前作业 {data['attempt']}，窗口 {data['window']}，对照 "
            f"{data['settings'].get('reference')}。"
        )
        if data["attempt"] == args["experiment"]:
            detail += (
                f"只读查询同一作业的窗口请用 measure {json.dumps(suggestion, ensure_ascii=False)}。"
            )
        raise ValueError(
            f"{error}. {detail}另存测量请传新 id。仅在修正原记录时传 expected，"
            "修订会取代该 id 当前的窗口和对照，依赖旧版的报告需要复核。"
        ) from error


def _measurement_view(store, result):
    run = result["attempt"]
    attempt = store.lookup(f"attempt/{run}@1")
    devices = measurement_devices(store.lookup(result["ref"]), attempt)
    group = device_group(devices)
    result = dict(
        result,
        device_group=group,
        scope=reporting.measurement_scope(result),
        bound_forecasts=bound_forecasts(store, result, attempt),
    )
    scope = result["scope"]
    if hint := reporting.measurement_cost_hint(result["ref"], result):
        research = result["research"] = dict(basis=result["ref"], conditions=hint["gtp_bounds"])
        if "bounds_query" in hint:
            research.update(
                before_design="measure(bounds, observed=basis)",
                compare=hint["compare_inputs"],
                bounds_query=hint["bounds_query"],
            )
    if (
        result["performance"].get("mean_tflops_per_gpu") is not None
        and result["settings"].get("peak") is None
    ):
        result["mfu_note"] = (
            "有单卡日志 TFLOP/s，但本测量没有指定 peak，未折算 MFU。"
            "需要 MFU 时按任务核实单卡峰值，向 measure(training) 传 peak，另存新 id 或按版本修订。"
            "不可沿用另一作业的比例。"
        )
    if gaps := reporting.implementation_gaps(result, attempt["data"]):
        result["pair_implementation"] = dict(
            **gaps,
            note="本次 implementation 摘要与端点未对齐。若用于 pairs，每端需有实际实现摘要。"
            "可用 implementation_identity.manifest 和 observations.emit('implementation', digest=...)。"
            "初态 ID 与实现摘要分别核对。本次测量已保留。",
        )
    if attempt["data"].get("candidate") and not result["settings"].get("reference"):
        result["independent_candidate"] = (
            "本次候选登记为独立数值参考。若要比较，在 measure(pairs) 里指定共同的 "
            "reference、atol、rtol 和按真实提交顺序排列的 groups，自动复核已登记测量。"
            "两组 AB 不含反向 BA，核对各臂实现摘要。"
        )
    if scope.get("missing") or scope.get("reference_missing"):
        result["collection_help"] = dict(
            read_only_query=dict(
                tool="research",
                action="helpers",
                modules=["batch_identity", "observations", "parameter_identity", "ranked_identity"],
            ),
            note="本次与参考缺项分别见 scope.missing、reference_missing。checked 仅表示已核对可见字段。"
            "补采本次数据不能弥补参考缺项。需要完整独立参考时，选定证据齐全的运行再核对。"
            "同布局模型初态可用 ranked_identity，全局逻辑切片用 parameter_identity。"
            "正式测量读取各端 output.log 的 TRAINING_RSI 事件，不会自动导入旁路文件。",
        )
    if common := result.get("common_window"):
        ref = store.lookup(common["reference"])
        source = store.lookup(f"attempt/{ref['data']['attempt']}@1")
        other = measurement_devices(ref, source)
        reference_group = device_group(other)
        same = set(devices) == set(other) if group and reference_group else None
        result["common_window"] = dict(
            observed_device_group=group,
            reference_device_group=reference_group,
            same_declared_devices=same,
            device_note={
                True: "声明设备同组，实际绑定与性能可比性须另核。",
                False: "声明设备跨组，性能差异仅供诊断。",
                None: "缺少完整的设备声明或关联，组别未知。",
            }[same],
            **common,
        )
    name, _, version = result["ref"].rpartition("@")
    if result["settings"].get("adapter") == "megatron":
        intent = attempt["data"]
        if intent.get("jobs"):
            tables = {}
            try:
                diagnostics.inspect_run(store, run, details=False, argument_tables=tables)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                result["printed_settings_error"] = str(exc)
            else:
                if settings := diagnostics.printed_settings(tables):
                    result["printed_settings"] = dict(
                        candidate=intent.get("candidate"),
                        prediction=intent.get("prediction"),
                        **settings,
                    )
    if int(version) > 1:
        old = store.lookup(f"{name}@{int(version) - 1}")
        prior = old["data"]
        if prior["settings"] != result["settings"]:
            result["superseded_scope"] = dict(
                ref=old["ref"],
                window=prior["window"],
                reference=prior["settings"].get("reference"),
                note="Previous scope kept in history only. Check downstream uses of this version.",
            )
    # Keep the source identity, result and observed settings ahead of detailed update rows.
    front = (
        "ref",
        "attempt",
        "device_group",
        "value",
        "unit",
        "scope",
        "independent_candidate",
        "collection_help",
        "alternate_window",
        "common_window",
        "printed_settings",
        "printed_settings_error",
    )
    return {k: result[k] for k in front if k in result} | result


class Measure(Native):
    name = "measure"
    description = (
        "已有测量先用 verify 传 observed=measurement/id@版本，只读重算原件与提交时绑定的预测残差。"
        "只查另一窗口用 verify 加 window，保留原对照。需同窗诊断时再传 reference、atol、rtol，reference 全长须覆盖 observed。"
        "正式 training 传 experiment、endpoint、adapter、total、window。对照再传 reference=measurement/id@版本、atol、rtol。"
        "scope 列出全长、窗口、初态比对和日志口径。reference 状态只表示未传数值对照。device_group 只标识声明的设备集合。"
        "按证据统计有效吞吐、显存，传单卡峰值 peak 时按日志折算 MFU。修正传 expected。"
        "诊断用 preview，传 log、adapter、total、window。total 是完整步数，window 是含首尾的 [起始步,结束步]。"
        "intervals 传 log 查看单端 Megatron 迭代行间隔与 log_span，支持未跑完的日志。"
        "timers 传 experiment 查已结束作业所有端的 Megatron max 或 (min, max) 计时表，或传 log 仅查一个文件。可选 window 和 symbols 计时器名数组。"
        "memory_samples 传 log 查看 TRAINING_RSI_MEM 逐 rank 探测点、字节与 GiB。"
        "方向形成前 bounds 传 observed=measurement/id@版本或 log 反解 GTP，model.queries 可按函数名独立求解。"
        "首轮无日志也可用 model.queries.expert_storage 对照 EP、ETP、专家 DP 分片与常驻显存。"
        "已结算作业可改传 experiment，核验回执后从打印实参计算 bounds 或 cost，允许非零退出，仅作诊断。"
        "方案成形后 cost 用同一参照加 model={hardware,variants} 对比耗时、显存与风险。variants 中可用 {experiment:作业ID} 引用实参。"
        "二者均可用 input=本轮 JSON 路径替代 model，传 id 时保存为可引用的 evidence。"
        "cost 加 reference=已有成本版本，沿用原序和方案，只传 model.hardware 变化项或 capacity_bytes 做敏感性对照。"
        "引用估算用 cost_table 加 reference=精确成本版本，可选 variant，直接取步时、字节、GB、GiB 报告表。"
        "cost_inputs 用 experiment、variant 和 reference=成本版本或 input/model，只读核对预测参数与打印实参。"
        "AB/BA、重复配对及其差值直接用 pairs。只读复盘传 diagnostic_only=true 和 groups，不需要 id。"
        "若各次单独登记未对照，pairs 同传 reference、atol、rtol 一次补核全程，无需另建测量。"
        "memory 用本地 shape 各维乘积 × itemsize（每元素字节数）估算逐卡峰值，显式 bytes 优先。"
        "同一 rank 按 storage_id 和生存期去重，结果为字节（GiB 除以 2^30，GB 除以 10^9）。residual 计算预测偏差。"
        "batch 调用 batch_identity.merge_update，分别提供输入 replicas 和损失现场 losses。"
        "有效吞吐需最终 loss_mask_id、tokens 与独立分母 reported_tokens。parameters 核对初态分片。"
        "initial_identity 标明指纹覆盖，抽样相同仅供诊断。"
        "implementation 查本轮 Python 源码及直接赋值的回调首参，指定 symbols 看调用点与条件。公开签名试绑定用 implementation_identity.bind_call，实际命中用 observe。"
    )
    parameters = schema(
        "training verify preview intervals timers pairs bounds cost cost_inputs cost_table memory memory_samples residual batch parameters implementation",
        experiment=STR,
        variant=STR,
        id=STR,
        endpoint=STR,
        adapter={"type": "string", "enum": ["megatron", "jsonl"]},
        window={"type": "array", "items": INT},
        total=INT,
        reference=STR,
        expected=INT,
        write_id=STR,
        atol=NUM,
        rtol=NUM,
        seq_length=INT,
        peak={**NUM, "description": "单设备峰值 TFLOP/s"},
        log=STR,
        reference_log=STR,
        reference_total=INT,
        observed=STR,
        model={
            **OBJ,
            "description": "bounds 可传 rates、target_rows、queries。queries 以 GTP 函数名为键，多组参数用 函数名.cases={名称:完整参数}，布局名放在 expert_storage.layouts 下。cost 的 hardware 需 devices_per_node、tflops、hbm_gbps、intra_gbps、inter_gbps，按单卡有效 TFLOP/s 和 GB/s，注明假设。variants 首项 {}，后续用 args、options、experiment 或 observed（同一参考的实测版本）。可加 capacity_bytes。见 references/cost.md",
        },
        sources=STRINGS,
        investigation=STR,
        forecast=STR,
        use_printed_base={
            "type": "boolean",
            "description": "仅 cost。用 experiment 打印实参整体替换输入文件的 args，保留 variants 显式改动并重新排序。",
        },
        diagnostic_only={
            "type": "boolean",
            "description": "仅 pairs 使用。true 时只读核对各组候选、附件覆盖、运行摘要和日志，不创建 comparison。",
        },
        input={
            **STR,
            "description": "本轮文件相对路径。implementation 为 Python 源码。其他为 JSON，memory 为生命周期数组或包含 allocations、candidate 两版生命周期及可选 capacity 的对象，batch/parameters 为核对参数对象。",
        },
        symbols={**STRINGS, "description": "implementation 的函数或类名，或 timers 的完整计时器名"},
        groups={
            "type": "array",
            "description": '按实际分组与执行顺序，如 [[["measurement/A1@1","A"],["measurement/B1@1","B"]],[["measurement/B2@1","B"],["measurement/A2@1","A"]]]',
            "items": {"type": "array", "items": STRINGS},
        },
    )

    def call(self, action, args):
        if "use_printed_base" in args and action != "cost":
            raise ValueError("use_printed_base is only available for cost")
        rt = self.rt
        if "diagnostic_only" in args and (
            action != "pairs" or type(args["diagnostic_only"]) is not bool
        ):
            raise ValueError("diagnostic_only is a boolean for pairs only")
        if action in ("bounds", "cost", "cost_inputs", "cost_table"):
            from . import costs

            if action == "cost_table":
                return costs.cost_table(rt, args)
            if action == "cost_inputs":
                return costs.check_inputs(rt, args)
            return costs.measure(rt, action, args)
        if action == "verify":
            require_fields(args, "observed")
            ref = args["observed"]
            replay = m.Replay(rt.store)
            measured, _ = replay.verify(ref)
            result = dict(measured, ref=ref)
            if args.keys() & {"reference", "atol", "rtol"}:
                result["common_window"] = _common_window(replay, measured, args)
            elif "window" in args:
                alternate, rows = replay.compute(
                    measured["attempt"], dict(measured["settings"], window=args["window"])
                )
                result["alternate_window"] = dict(
                    diagnostic_only=True,
                    observed=ref,
                    timing=dict(observed=_timing(alternate, rows)),
                    scope=reporting.measurement_scope(alternate),
                    performance=alternate["performance"],
                )
            view = rt.store.with_questions(rt.issue, _measurement_view(rt.store, result))
            if (
                rt.actor == "main"
                and view.get("common_window")
                and getattr(rt.workflow, "screen_rule", None)
            ):
                from .screening import tuple_request

                query = {
                    key: args[key] for key in ("observed", "reference", "window", "atol", "rtol")
                }
                rt.workflow.window_requests[tuple_request(query)] = query
            if rt.research_guard:
                if common := view.get("common_window"):
                    rt.research_guard.note_diagnostic(common, args)
                elif alternate := view.get("alternate_window"):
                    rt.research_guard.note_window(alternate, view["device_group"])
            return view
        if action == "memory_samples":
            require_fields(args, "log")
            reader = import_module(SCRIPTS + "measurement.memory_samples")
            with endpoints.workspace_file(rt.store.root, args["log"]).open("rb") as stream:
                return reader.scan(stream)
        if action == "intervals":
            require_fields(args, "log")
            return diagnostics.interval_scan(endpoints.workspace_file(rt.store.root, args["log"]))
        if action == "timers":
            return diagnostics.timer_query(rt.store, **args)
        if action in ("training", "preview"):
            inputs = ("experiment", "endpoint") if action == "training" else ("log",)
            control = "reference" if action == "training" else "reference_log"
            tolerance = ("atol", "rtol") if args.get(control) else ()
            require_fields(args, *inputs, "adapter", "total", "window", *tolerance)
        elif action == "pairs":
            if args.get("diagnostic_only"):
                require_fields(args, "groups")
            else:
                require_fields(args, "id", "groups")
        elif action == "residual":
            require_fields(args, "forecast", "observed")
        else:
            require_fields(args, "input")
        if action in ("training", "preview"):
            try:
                result = (
                    _record_measurement(rt, args) if action == "training" else m.preview(rt, args)
                )
            except ValueError as exc:
                # Keep diagnostics outside the fingerprinted measurement parser.
                if str(exc) == "unknown observation type":
                    tip = (
                        "用 measure(intervals, log=...) 查各端 marker_counts 的类型和首行。"
                        "TRAINING_RSI 仅接收 update、replica_microbatch、initial_identity、"
                        "log_span、update_loss、peak、implementation。registered_coverage 等"
                        "自定义诊断请另存，保留现有日志原件。"
                    )
                elif str(exc) == "missing or duplicate implementation evidence":
                    tip = "每个执行端只上报一次 implementation 和非空 digest。多 rank 明细另存。"
                elif "log_span " in str(exc) and "expected a positive count" in str(exc):
                    tip = "核查实际打印分支在本步计入后、计数重置前使用的两个分母。不要用打印频率推定分母。"
                else:
                    raise
                if action == "training" and not args.get("reference"):
                    try:
                        review = diagnostics.marker_review(rt.store, args["experiment"])
                    except (ValueError, OSError, KeyError, TypeError) as error:
                        tip += f" 标记复核失败 {error}"
                    else:
                        tip += "\nmarker_review=" + json.dumps(review, ensure_ascii=False)
                raise ValueError(f"{exc}. {tip}") from exc
            if action == "preview" and "reference_log" in args:
                result["settings"]["reference_log"] = args["reference_log"]
            if action == "training":
                view = rt.store.with_questions(rt.issue, _measurement_view(rt.store, result))
                return rt.store.with_routing(view, result["ref"])
            return dict(result, scope=reporting.measurement_scope(result))
        if action == "pairs":
            groups = args["groups"]
            diagnostic = args.get("diagnostic_only", False)
            request = None
            fields = ("reference", "atol", "rtol")
            if any(k in args for k in fields):
                require_fields(args, *fields)
                request = {k: args[k] for k in fields}
            try:
                result = reporting.paired(
                    m.Replay(rt.store),
                    groups,
                    diagnostic_only=diagnostic,
                    control_request=request,
                    require_declared_initial=reporting.requires_declared_initial(rt),
                )
            except ValueError as exc:
                view = reporting.pair_request_scope(rt.store.heads(rt.issue), groups)
                if view:
                    raise ValueError(
                        f"{exc}\npair_request_scope={json.dumps(view, ensure_ascii=False)}"
                    ) from exc
                raise
            if diagnostic:
                if rt.actor == "main" and hasattr(rt.workflow, "pair_requests"):
                    query = records.encode(dict(groups=groups, control_request=request))
                    rt.workflow.pair_requests[query] = json.loads(query)
                return result
            sources = [r for group in groups for r, _ in group]
            if request and request["reference"] not in sources:
                sources.append(request["reference"])
            if rt.actor != "main":
                sources.append(f"delegation/{rt.actor}@1")
            ref = rt.store.record(
                rt.actor,
                "comparison",
                args["id"],
                dict(groups=groups, **result),
                sources=sources,
                expected=args.get("expected", 0),
                issue=None if rt.actor == "main" else rt.issue,
            )
            return dict(ref=ref, **result)
        if action == "residual":
            ref = args["forecast"]
            if not ref.startswith("prediction/"):
                raise ValueError("use prediction/id@version")
            observed, _ = m.Replay(rt.store).verify(args["observed"])
            prediction = rt.store.lookup(ref)["data"]
            if "window" not in prediction or not isinstance(prediction.get("metrics"), dict):
                raise ValueError(
                    "residual needs prediction data.window and data.metrics in observed units "
                    "(mean_step_ms, peak_bytes by source and device). Use numbers or "
                    "{lower, upper} for each value. Free-form estimates remain in the ledger."
                )
            source = rt.store.lookup("attempt/" + observed["attempt"] + "@1")
            check = _forecast_result(prediction, source["data"], observed)
            if not check["window_matches"]:
                raise ValueError(" ".join(check["warnings"]))
            check.setdefault("differences", [])
            return dict(
                check,
                forecast=ref,
                observed=args["observed"],
                scope=reporting.measurement_scope(observed),
                bound_before_intent=ref in source["links"].get("input", []),
            )
        path = endpoints.workspace_file(rt.store.root, args["input"])
        if action == "implementation":
            identity = import_module(SCRIPTS + "measurement.implementation_identity")
            return identity.inspect_source(path, args.get("symbols"))
        data = m.parse(path.read_text())
        if action == "memory":
            if isinstance(data, list):
                return m.PREDICT.compare(data, breakdown=True)
            if not isinstance(data, dict) or set(data) - {"allocations", "candidate", "capacity"}:
                raise ValueError(
                    "memory expects a lifetime list or allocations, candidate, capacity"
                )
            if not isinstance(data.get("allocations"), list) or not isinstance(
                data.get("candidate"), list
            ):
                raise ValueError("provide both allocations and candidate lifetime lists")
            return m.PREDICT.compare(**data, breakdown=True)
        if action == "batch":
            return m.batches.merge_update(**data)
        if action == "parameters":
            return m.params.align(**data)


class Report(Native):
    name = "report"
    description = (
        "generate 从回执和日志重算测量表、配对统计并列出全部缺测训练。"
        "audit 用 settings_from 指定的测量版本只读复查缺测原因，不登记成绩。"
    )
    parameters = schema("generate audit", settings_from=STR)

    def call(self, action, args):
        if action == "audit":
            require_fields(args, "settings_from")
            return reporting.audit(self.rt, args["settings_from"])
        return reporting.publish(self.rt)
