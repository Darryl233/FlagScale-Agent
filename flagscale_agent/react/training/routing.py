"""Audit native transports via the existing shell guards. Keep exploratory code open."""

import ast
import re
import shlex
from dataclasses import replace
from importlib import import_module
from pathlib import Path

from ..display import has_override_completion, trailing_sentinel
from ..guard import Guard, GuardVerdict
from ..guard.utils import _inner_command
from ..guard.vcs_backup import (
    _inquote_mask,
    _quote_mask,
    _split_heredocs,
    _split_segments_quoted,
    _substitution_spans,
)
from .endpoints import commands, submission, validate
from .store import SCRIPTS

_PID_GLOB = r"(?:\[0-9\]|\[\[:digit:\]\])?\*"
_FIELD = r"(?:cmdline|environ|fd)\b"
_PRIVATE = r"(?:cmdline|environ)(?![\w./-])"
_FIXED = re.compile(rf"(?:^|[<'\"\s(])/proc/(\d+)/{_PRIVATE}")


def _read_path(node):
    """Keep dynamic components symbolic; flatten literal pathlib joins."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        return _read_path(node.left) + "/" + _read_path(node.right)
    if isinstance(node, ast.Call) and ast.unparse(node.func).split(".")[-1] == "Path":
        return "/".join(_read_path(a) for a in node.args)
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return ast.unparse(node)


def _loop_bindings(target, single=None):
    """Names assigned by unpacking, except a directly known single non-init PID."""
    if isinstance(target, ast.Name):
        if not (
            isinstance(single, ast.Constant) and re.fullmatch(r"[2-9]|[1-9]\d+", str(single.value))
        ):
            yield target.id
    elif isinstance(target, ast.Starred):
        yield from _loop_bindings(target.value)
    elif isinstance(target, (ast.Tuple, ast.List)):
        items = single.elts if isinstance(single, (ast.Tuple, ast.List)) else ()
        for i, element in enumerate(target.elts):
            yield from _loop_bindings(element, items[i] if len(items) == len(target.elts) else None)


def _python_scan(code):
    """Inspect reads only, including loops over previously selected GPU PIDs."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return False
    reads = {}
    fixed = set()
    for call in ast.walk(tree):
        if not isinstance(call, ast.Call) or not re.search(
            r"\b(?:open|listdir|scandir|iterdir|read_bytes|read_text|readlink|glob)$",
            ast.unparse(call.func),
        ):
            continue
        if (
            isinstance(call.func, ast.Attribute)
            and call.func.attr
            in (
                "read_bytes",
                "read_text",
                "iterdir",
                "open",
                "readlink",
                "glob",
            )
            and isinstance(call.func.value, (ast.Call, ast.BinOp))
        ):
            operand = call.func.value
        else:
            operand = call.args[0] if call.args else call
        path = _read_path(operand)
        reads[call] = path, operand
        fixed.update(_FIXED.findall(path))
    if "1" in fixed or len(fixed) > 1:
        return True
    for block in ast.walk(tree):
        loops = [block] if isinstance(block, ast.For) else getattr(block, "generators", [])
        for loop in loops:
            items = loop.iter.elts if isinstance(loop.iter, (ast.List, ast.Tuple, ast.Set)) else ()
            names = set(_loop_bindings(loop.target, items[0] if len(items) == 1 else None))
            if not names:
                continue
            src = ast.unparse(loop.iter)
            enumerates = re.search(
                rf"(?:listdir|scandir)\('/proc/?'\)|Path\('/proc/?'\)\.(?:iterdir\(|glob\('{_PID_GLOB})"
                rf"|glob\('/proc/{_PID_GLOB}",
                src,
            )
            for call in ast.walk(block):
                if call not in reads:
                    continue
                path, operand = reads[call]
                sensitive = (
                    re.search(rf"[/']{_FIELD}", src + path)
                    if enumerates
                    else "/proc" in path and re.search(rf"[/']{_PRIVATE}", path)
                )
                if sensitive and any(
                    isinstance(x, ast.Name) and x.id in names for x in ast.walk(operand)
                ):
                    return True
    return False


def _process_scan(text, python=False, *, outer=()):
    if "/proc" not in text or not re.search(_FIELD, text):
        return False
    if python:
        return _python_scan(text)
    # Keep quoted text as data. Re-enter only commands, interpreters and executable scripts.
    targets = []
    fixed = set()
    header = ""
    # Normalize both redirection orders when writing a shell or Python helper.
    text = re.sub(
        r"""(?m)^([ \t]*cat\s+)(<<-?['"]?\w+['"]?)[ \t]*(>>?[ \t]*\S+\.(?:sh|bash|zsh|py))$""",
        r"\1\3 \2",
        text,
    )
    for kind, chunk in _split_heredocs(text)[0]:
        if kind != "code":
            if re.search(r"\bpython[\d.]*\b|\.py\b", header):
                if _python_scan(chunk):
                    return True
            elif re.search(r"\b(?:ba|z|da)?sh\b", header) and _process_scan(chunk, outer=outer):
                return True
            continue
        for header in _split_segments_quoted(chunk):
            try:
                args = shlex.split(header, comments=True)
            except ValueError:
                continue
            if args and args[0] in {"do", "then"}:
                args = args[1:]
            if args and args[0] == "done" and targets:
                targets.pop()
            if not args:
                continue
            mask = _inquote_mask(header)
            code = header[
                : next((i for i, c in enumerate(header) if c == "#" and not mask[i]), len(header))
            ]
            # Command substitutions still execute in double-quoted echo/printf.
            active = (*outer, *targets)
            if any(_process_scan(body, outer=active) for _, _, body in _substitution_spans(code)):
                return True
            if args[0] in {"echo", "printf"}:
                continue
            if inner := _inner_command(args):
                if _process_scan(inner.replace("\\$", "$"), outer=active):
                    return True
                continue
            for prog, option, body in zip(args, args[1:], args[2:]):
                if re.fullmatch(r"-\w*c", option) and re.search(
                    r"\b(?:python[\d.]*|(?:ba|z|da)?sh)$", prog
                ):
                    if _process_scan(body.replace("\\$", "$"), "python" in prog, outer=active):
                        return True
            if loop := re.match(
                rf"for\s+(\w+)\s+in\s+(\$\(ls\s+(?:-\w+\s+)*/proc/?(?=\s|\)|$)"
                rf"|/proc/{_PID_GLOB}(/{_FIELD})?)",
                header,
            ):
                prefix = "/proc/" if loop[2].startswith("$") else ""
                suffix = r"(?=$|[\s\"')/])" if loop[3] else rf"/{_FIELD}"
                targets.append(prefix + rf"\$\{{?{loop[1]}\}}?" + suffix)
            elif loop := re.match(
                r"for\s+(\w+)(?:\s+in\s+(.+)|$)|while\s+read\s+(?:-\w+\s+)*(\w+)", header
            ):
                name = loop[1] or loop[3]
                single = re.fullmatch(r"[2-9]|[1-9]\d+", loop[2] or "")
                targets.append(None if single else rf"/proc/\$\{{?{name}\}}?/{_PRIVATE}")
            if re.search(
                r"(?:^|\bdo\s+|\$\(|^docker\s+exec\s+.+?\s+)(?:/[\w.-]+)*/?"
                r"(?:cat|tr|head|tail|ls|readlink|strings|read|grep|rg|awk|sed)\s|<\s*",
                code,
            ):
                # Quoted globs and trailing comments are data, not expanded filenames.
                glob = rf"[\s<(]/proc/{_PID_GLOB}/{_FIELD}"
                if any(not mask[m.start() + 1] for m in re.finditer(glob, code)):
                    return True
                # A search pattern or program is data, not a file operand.
                if args[0] in {"grep", "rg", "awk", "sed"}:
                    first = next((i for i, a in enumerate(args[1:], 1) if not a.startswith("-")), 0)
                    args = args[first + 1 :]
                    code = " ".join(args)
                fixed.update(_FIXED.findall(" ".join(args)))
                if "1" in fixed or len(fixed) > 1:
                    return True
                literal = _quote_mask(code)
                if any(
                    not literal[m.start(1)]
                    for target in active
                    if target
                    for m in re.finditer(rf"(?:^|[\s<'\"(])({target})", code)
                ):
                    return True
    return False


class ProcessScope(Guard):
    name = "training_process_scope"
    priority = 11

    def check_pre(self, ctx):
        args = ctx.tool_args
        path = ""
        if ctx.tool_name == "shell":
            text = args.get("command")
        elif ctx.tool_name == "read_file":
            path = args.get("path") or args.get("file_path")
            if not isinstance(path, str) or not re.fullmatch(rf"/proc/1/{_PRIVATE}", path):
                return None
            text = "cat " + path
        elif ctx.tool_name in ("write_file", "edit_file"):
            path = str(args.get("path", ""))
            if not path.endswith((".py", ".sh", ".bash", ".zsh")):
                return None
            text = args.get("content") or args.get("new_string")
        else:
            return None
        if isinstance(text, str) and _process_scan(text, path.endswith(".py")):
            return GuardVerdict.block(
                "禁止批量读取命令行或环境、遍历进程 fd，或读取 PID 1 的命令行或环境。"
                "核对目标 PID 可使用 comm、stat 中的启动时间和 status 中的 UID。"
                "本轮作业用 experiment(action='identity', id=作业号, endpoint=端点名)，"
                "占卡进程用 experiment(action='probe')，仅核实相关 PID。",
                reason="bulk process inspection",
                category="training",
                overridable=False,
            )
        return None


class EndpointSafety(Guard):
    name = "training_transport"
    priority = 12

    def __init__(self, guards, root=None):
        self.guards = guards
        self.root = root

    def check_all_pre(self, ctx):
        if ctx.tool_name != "experiment":
            return []
        args = ctx.tool_args
        if args.get("action") == "submit":
            try:
                args = submission(self.root, args)
                validate(args.get("jobs"))
            except (ValueError, TypeError, KeyError, OSError) as error:
                if "job_file" in args or "job_sha256" in args:
                    return [
                        GuardVerdict.block(
                            f"无法校验端点文件，未提交。{error}",
                            reason="unverified job file",
                            category="training",
                            overridable=False,
                        )
                    ]
                return []  # malformed inline jobs also rejected at execution
            cmd = commands(args["jobs"])
        elif args.get("action") in {"probe", "source"} and args.get("transport"):
            cmd = shlex.join(args["transport"])
        else:
            return []
        shell = replace(ctx, tool_name="shell", tool_args={"command": cmd})
        return [v for g in self.guards for v in g.check_all_pre(shell)]


def _untracked_control(rt, text):
    """Protect a registered writer and surface specific lost-receipt recovery paths."""
    if not getattr(rt, "ready", False):
        return None
    if re.match(r"^\s*(?:grep|rg|cat|head|tail)\s+", text) and not re.search(
        r"[;\n|&\x60]|\$\(", text
    ):
        return None
    signal_group = re.search(
        r"\bos\.killpg\s*\(|\bos\.kill\s*\(\s*-|\bkill\s+(?:(?:-\w+\s+)(?:--\s+)?|--\s+)-[\d$]",
        text.replace("\\$", "$"),
    )
    detached = re.search(r"\bdocker\s+exec\s+(?:--detach\b|-[a-zA-Z]*d[a-zA-Z]*\b)", text)
    launch = re.search(
        r"(?:^|[;&|\s])(?:\S*/)?(?:python[\d.]*|bash|sh|zsh)\s+(?:-[\w]+\s+)*\S+\.(?:py|sh)\s+(?:launch|submit)\b",
        text,
    )
    if not (signal_group or detached or launch):
        return None
    heads, _ = rt.store.delivery_index(rt.issue, rt.actor)
    pending = {
        k.partition("/")[2]
        for k in heads
        if k.startswith("attempt/") and "settled/" + k.partition("/")[2] not in heads
    }
    if pending and signal_group:
        return GuardVerdict.block(
            "本轮存在未结算作业。不要按进程组发信号或把停止命令改写成脚本，可能一并杀死回执进程。"
            "由主 Agent 在确认本轮归属及停止授权后，使用 experiment(stop, id, endpoint) 请求原包装器停止。"
            "原件无法回收时保留该组租约，报告 blocked 或改用其他已核实的空闲设备。",
            reason="preserve endpoint receipt writer",
            category="training",
            overridable=False,
        )
    if (detached or launch) and any("observation_lost/" + name in heads for name in pending):
        return GuardVerdict.block(
            "端点失联且尚未收回终态。先用 experiment(identity/collect) 核实原作业。"
            "禁止另建后台驱动绕开互斥。其他空闲组仍可用 experiment(submit) 或 shell(attempt=...) 前台提交。",
            reason="lost endpoint cannot be bypassed with a background launch",
            category="training",
            overridable=False,
        )
    return None


def _explicit_outputs(command, cwd):
    """Recognize literal shell destinations. This is not a sandbox for arbitrary programs."""

    def literal(value):
        if not value or value.startswith("~") or any(c in value for c in "$`*?{}[]"):
            return None
        path = Path(value)
        if path.is_absolute():
            return path
        return cwd / path if cwd else None

    for kind, chunk in _split_heredocs(command)[0]:
        if kind != "code":
            continue
        for command_line in _split_segments_quoted(chunk):
            mask = _inquote_mask(command_line)
            comment = next(
                (
                    i
                    for i, c in enumerate(command_line)
                    if c == "#" and not mask[i] and (not i or command_line[i - 1].isspace())
                ),
                None,
            )
            line = command_line[:comment]
            try:
                for redirect in re.finditer(r"(?<![\\>])>>?\s*", line):
                    if not mask[redirect.start()]:
                        dest = shlex.split(line[redirect.end() :])
                        if dest:
                            yield literal(dest[0])
                words = shlex.split(line)
            except ValueError:
                continue
            if not words:
                continue
            tool = Path(words[0]).name
            args = [x for x in words[1:] if not x.startswith("-")]
            if tool == "cd":
                cwd = literal(args[0]) if len(args) == 1 else None
            elif tool in ("cp", "mv", "ln") and len(args) >= 2:
                yield literal(args[-1])
                if tool == "mv":
                    for name in args[:-1]:
                        yield literal(name)
            elif tool in ("mkdir", "tee", "touch") and args:
                yield literal(args[-1])


def _contract_write(rt, name, args):
    """Keep routine artifact publication inside the investigation that produced it."""
    if not getattr(rt, "focused", False) or rt.actor == "main":
        return None
    worker = rt.ledger.get(rt.actor)
    writable = worker.contract.constraints.get("writable", ()) if worker and worker.contract else ()
    roots = [Path(p) for p in writable if Path(p).is_absolute()]
    if name == "shell":
        paths = _explicit_outputs(args.get("command") or "", Path.cwd())
    else:
        value = args.get("path") or args.get("file_path")
        paths = [Path(value)] if isinstance(value, str) else []
    for path in paths:
        if path is None or (
            name == "shell" and str(path) in ("/dev/null", "/dev/stderr", "/dev/stdout")
        ):
            continue
        full = path.resolve()
        if any(full.is_relative_to(p) for p in roots):
            continue
        return GuardVerdict.block(
            f"目标 {path} 超出本调查可写目录 {writable}。将报告、代码和试验附件直接写在本调查目录，"
            "向主 Agent 交回实际路径。委托中的建议路径不会扩大授权，无需把文件复制到主目录。",
            reason="outside investigation writable directory",
            category="training",
            overridable=False,
        )
    return None


class TrainingRoute(Guard):
    name = "training_route"
    priority = 15

    def __init__(self, rt):
        self.rt = rt
        self._dag_hint_shown = False
        self._peak_hint_shown = False
        self._binding_hint_shown = False

    def check_post(self, ctx):
        if (
            not self._binding_hint_shown
            and ctx.tool_name == "write_file"
            and ctx.tool_args.get("mode", "write") == "write"
            and str(ctx.tool_args.get("path", "")).endswith(".py")
            and str(ctx.tool_result).startswith("Wrote ")
        ):
            identity = import_module(SCRIPTS + "measurement.implementation_identity")
            if lines := identity.direct_callback_lines(ctx.tool_args.get("content")):
                self._binding_hint_shown = True
                positions = "、".join(map(str, lines[:4]))
                return GuardVerdict.inject(
                    f"第 {positions} 行直接赋值的函数会调用首参。若它应是被替换的原函数，"
                    "直接赋值不会自动传入原函数，实参可能错位。可用 measure(implementation) "
                    "查赋值和调用点，或用 implementation_identity.hook_globals 显式绑定并计次。"
                    "若调用方本来就传回调，可忽略。",
                    reason="check callback binding before instrumentation",
                    category="training",
                )
        if ctx.tool_name in {"write_file", "edit_file", "shell"} and self.rt.actor == "main":
            from .reporting import cited_order_note

            field = {"write_file": "content", "edit_file": "new_string", "shell": "command"}[
                ctx.tool_name
            ]
            if note := cited_order_note(self.rt, ctx.tool_args.get(field)):
                return GuardVerdict.inject(
                    note + " 请核对刚写的报告与交付摘要，若顺序标注有误请更正。",
                    reason="cited comparison submission order",
                    category="training",
                )
        if ctx.tool_name == "profile" and ctx.tool_args.get("action") == "critical_path":
            self._dag_hint_shown = True
        if ctx.tool_name == "experiment" and ctx.tool_args.get("action") == "diagnose":
            if ctx.tool_args.get("compare_id") and not str(ctx.tool_result).startswith("ERROR"):
                self._peak_hint_shown = True
        if ctx.tool_name not in {"read_file", "shell"}:
            return None
        text = ctx.tool_result
        if not isinstance(text, str):
            return None
        if not self._peak_hint_shown and re.search(
            r'\bTRAINING_RSI\s+\{[^\n]*?"kind"\s*:\s*"peak"', text
        ):
            self._peak_hint_shown = True
            return GuardVerdict.inject(
                "日志中出现了设备峰值。已结算的作业可用 experiment(action='diagnose', "
                "id=作业编号, compare_id=对照编号)。submission_delta.reported_peak_comparison "
                "核验两端回执，并列同设备同来源的峰值、rank、日志行和执行进度。仅查一次作业可省略 "
                "compare_id。打印端和行序无法确定设备，执行阶段须另行核实。",
                reason="verified device peak query available",
                category="training",
            )
        if self._dag_hint_shown or not (
            re.search(r'"id"\s*:\s*"', text)
            and re.search(r'"ms"\s*:\s*\d', text)
            and re.search(r'"(?:after|edges|resources)"\s*:\s*\[', text)
        ):
            return None
        self._dag_hint_shown = True
        return GuardVerdict.inject(
            "若读到的是同一步的 id/ms/after 事件图，可直接用 profile(action='critical_path', "
            "input=本轮图路径)。filters.measured_ms 核对回放，filters.scenarios 可同时传多组"
            "事件毫秒数，返回每组节省量和路径。确认终点和必需依赖，额外假设可独立建模。",
            reason="native event graph replay available",
            category="training",
        )

    def check_pre(self, ctx):
        if (
            self.rt.actor == "main"
            and not ctx.tool_name
            and ctx.llm_responded
            and (
                trailing_sentinel(ctx.assistant_text) == "[TASK_COMPLETE]"
                or has_override_completion(ctx.assistant_text)
            )
        ):
            return GuardVerdict.block(
                "请单独用 research(action='finish', outcome='complete', summary=定性结论) 核验并交付。无法完成用 blocked 或 paused。",
                reason="formal training finish",
                category="training",
                overridable=False,
            )
        args = ctx.tool_args
        if ctx.tool_name in ("shell", "read_file", "write_file", "edit_file"):
            for key in ("command", "path", "file_path", "content", "new_string"):
                value = args.get(key)
                if isinstance(value, str) and re.search(
                    r"(?:training-rsi[/\\].*locks|\.flagscale.*locks).*devices\.sqlite\b",
                    value,
                    re.S,
                ):
                    return GuardVerdict.block(
                        "共享锁库含其他任务的记录。主 Agent 用 experiment(action='show') 找回本轮租约。"
                        "按指定设备查询时传 owner 和 devices。Worker 使用本次委托授权。",
                        reason="scoped lease lookup available",
                        category="training",
                        overridable=False,
                    )
        if ctx.tool_name not in ("shell", "write_file", "edit_file"):
            return None
        text = args.get("command") or args.get("content") or args.get("new_string") or ""
        if not isinstance(text, str):
            return None
        if verdict := _contract_write(self.rt, ctx.tool_name, args):
            return verdict
        if ctx.tool_name == "shell" and "attempt" not in args:
            if verdict := _untracked_control(self.rt, text):
                return verdict
        if (
            ctx.tool_name == "shell"
            and "attempt" not in args
            and re.search(
                r"(?:^|[;&|]\s*|\b(?:exec|nohup|env)\s+)(?:\S+=\S+\s+)*(?:\S*/)?(?:torchrun|python[\d.]*\s+-m\s+torch\.distributed\.run)\s+(?!--help\b|-h\b)",
                text,
            )
        ):
            return GuardVerdict.block(
                "占卡训练请用 experiment(action='submit',jobs=...)，自定义启动器可用 shell(attempt=...)。",
                reason="untracked training submit",
                category="training",
                overridable=False,
            )
        if (
            ctx.tool_name == "shell"
            and re.search(r"\bsearch[/\\]state\.sqlite\b", text)
            and re.search(r"\bsqlite3(?:\.connect\s*\(|\s)", text)
        ):
            return GuardVerdict.inject(
                "账本直查不会校验原件和版本。用 research(board) 查看当前关联，get/history/related "
                "追溯版本。按 read_only_query 调 measure(verify, observed=measurement/id@版本) "
                "核实回执、窗口、数值对照和提交时绑定的预测残差。仅对未覆盖的问题补做只读分析。",
                reason="native ledger queries available",
                category="training",
            )
        if re.search(r"time across ranks|forward-backward|all-grads-sync", text) and re.search(
            r"\b(?:re\.(?:findall|search|compile)|awk|statistics\.mean|np\.mean)\b", text
        ):
            return GuardVerdict.inject(
                "解析 Megatron 跨 rank max 和 (min, max) 表可用 measure(timers, log=本轮日志, window=[首步,末步])。"
                "查看 evidence_scope 中缺失的关系，独占或暴露时间需另有证据。可继续自定义探查。",
                reason="native timer parser available",
                category="training",
            )
        if re.search(
            r"lm loss:|elapsed time per iteration|throughput per GPU", text, re.I
        ) and re.search(
            r"\b(?:re\.(?:findall|search|compile)|awk|statistics\.mean|np\.mean)\b", text
        ):
            return GuardVerdict.inject(
                "已入账的测量用 measure(verify) 复核。新测量用 measure(training)，临时日志用 measure(preview)。"
                "自定义分析可用于探索，正式指标取自原件复核。",
                reason="native log parser available",
                category="training",
            )
        return None
