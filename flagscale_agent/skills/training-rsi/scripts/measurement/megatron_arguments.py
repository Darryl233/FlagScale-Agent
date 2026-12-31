"""Contrast printed argument tables. Expose only typed public training settings."""

import re
import shlex
from decimal import Decimal
from pathlib import Path

_START = re.compile(rb"^-+ arguments -+$")
_END = re.compile(rb"^-+ end of arguments -+$")
_FIELD = re.compile(rb"^  ([A-Za-z_][A-Za-z_0-9.-]*) (?:\.+ | +)(.*)$")

# Output projection only. All fields, including custom ones, still participate in compare().
_COUNTS = frozenset(
    """
    train_iters micro_batch_size global_batch_size seq_length num_layers timing_log_level seed
    tensor_model_parallel_size pipeline_model_parallel_size expert_model_parallel_size
    expert_tensor_parallel_size context_parallel_size data_parallel_size recompute_num_layers
""".split()
)
_RATES = {"attention_dropout", "hidden_dropout"}
_NUMBER = re.compile(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,3})?")
_ENUMS = {
    "recompute_method": {b"uniform", b"block"},
    "recompute_granularity": {b"full", b"selective"},
    "use_precision_aware_optimizer": {b"True", b"False"},
}


def _numeric(name, value):
    if name in _COUNTS and re.fullmatch(r"[0-9]{1,19}", value):
        return int(value)
    if name in _RATES and len(value) <= 64 and _NUMBER.fullmatch(value):
        number = Decimal(value)
        if 0 <= number <= 1:
            return number
    return None


def requirements(lines):
    """Read only explicit public numeric flags from the task's scoring row."""
    result = {}
    for line in lines:
        if not re.match(r"^\s*\|\s*计分必传参数\s*\|", line):
            continue
        cells = line.strip().split("|")
        if result or len(cells) != 4 or cells[-1]:
            raise ValueError("任务书只能包含一行「计分必传参数」")
        for item in cells[2].split("、"):
            match = re.fullmatch(r"`([a-z_0-9]+)=([^`]+)`", item.strip())
            if not match or match[1] in result or _numeric(*match.groups()) is None:
                raise ValueError("计分必传参数缺失、重复或不是受支持的数值参数")
            result[match[1]] = match[2]
    return result


def _check(required, fields, where):
    errors = []
    for name, target in required.items():
        values = fields.get(name, [])
        if len(values) != 1:
            errors.append(f"{name}={target} 要求恰好一次，找到 {len(values)} 次")
        else:
            actual = _numeric(name, values[0])
            if actual is None or actual != _numeric(name, target):
                errors.append(
                    f"{name} 要求 {target}，实际 {actual if actual is not None else '无法核实'}"
                )
    if errors:
        raise ValueError(f"{where} 计分必传参数不符，" + "，".join(errors))


def check_launch(jobs, required):
    """Check literal flags per endpoint. Never expand variables or run the command."""
    for node, job in jobs.items():
        argv = job["argv"]
        if (
            len(argv) >= 3
            and Path(argv[0]).name in {"sh", "bash", "zsh"}
            and argv[1] in ("-c", "-lc")
        ):
            shell = shlex.shlex(argv[2].replace("\\\n", ""), posix=True, punctuation_chars=True)
            shell.whitespace_split = True
            argv = [*shell, *argv[3:]]
        fields = {}
        for i, token in enumerate(argv):
            key, sep, value = token.partition("=")
            name = key[2:].replace("-", "_")
            if name in required and key == "--" + name.replace("_", "-"):
                if not sep:
                    value = argv[i + 1] if i + 1 < len(argv) else ""
                fields.setdefault(name, []).append(value)
        _check(required, fields, f"{node} 启动命令")


def check_tables(tables, required):
    """Accept rank-zero-only printing, but verify every observed argument table."""
    evidence = {}
    for endpoint, table in tables.items():
        if not table.starts and not table.ends:
            continue
        if not table.scope()["single_table"]:
            raise ValueError(f"{endpoint} 需要一张完整的 Megatron 参数表")
        fields = {
            name: [raw.decode("ascii", "replace").strip() for _, raw in table.fields.get(name, [])]
            for name in required
        }
        _check(required, fields, f"{endpoint} Megatron 参数表")
        evidence[endpoint] = {
            name: dict(line=table.fields[name][0][0], value=values[0])
            for name, values in fields.items()
        }
    if not evidence:
        raise ValueError("未找到 Megatron 参数表，无法核对计分必传参数")
    return dict(required=required, observed=evidence)


class ArgumentTable:
    """Observe a verified byte stream without changing its contents or ordering."""

    def __init__(self):
        self.starts, self.ends, self.unknown = [], [], []
        self.fields = {}

    def index(self, stream, *, split_stream=None):
        active = False
        for number, raw in enumerate(stream, 1):
            yield raw
            if not active and b"arguments" not in raw:
                continue
            label, raw = split_stream(raw) if split_stream else (None, raw)
            line = raw.rstrip(b"\r\n")
            if _START.fullmatch(line):
                self.starts.append(number)
                source = label
                active = True
            elif _END.fullmatch(line):
                if not active or label == source:
                    self.ends.append(number)
                active = False
            elif active and label == source and line.strip():
                field = _FIELD.fullmatch(line)
                if field:
                    name = field[1].decode("ascii")
                    self.fields.setdefault(name, []).append((number, field[2]))
                else:
                    self.unknown.append(number)

    def scope(self):
        return dict(
            starts=self.starts,
            ends=self.ends,
            single_table=len(self.starts) == len(self.ends) == 1 and self.starts[0] < self.ends[0],
            unparsed_lines=self.unknown,
            distinct_names=len(self.fields),
        )

    def training_settings(self):
        """Do not guess, merge repeated keys or echo arbitrary strings from logs."""
        if not self.scope()["single_table"]:
            return {}
        values = {}
        for name, rows in self.fields.items():
            if len(rows) != 1:
                continue
            line, value = rows[0]
            if name in _COUNTS and re.fullmatch(rb"[0-9]{1,19}", value):
                parsed = int(value)
            elif name in _RATES and _numeric(name, value.decode("ascii", "replace")) is not None:
                parsed = value.decode("ascii")
            elif name in _ENUMS and value in _ENUMS[name]:
                parsed = value.decode("ascii")
            else:
                continue
            values[name] = dict(line=line, value=parsed)
        return values


def compare(reference, observed):
    """Compare unique rows within one delimited table per log, never by row offset."""
    a, b = reference.scope(), observed.scope()
    result = dict(reference=a, observed=b)
    if not a["single_table"] or not b["single_table"]:
        return result
    changes, unpaired = {}, {}
    for key in sorted(reference.fields.keys() | observed.fields.keys()):
        left, right = reference.fields.get(key, []), observed.fields.get(key, [])
        if len(left) != 1 or len(right) != 1:
            unpaired[key] = dict(reference=[i for i, _ in left], observed=[i for i, _ in right])
        elif left[0][1] != right[0][1]:
            changes[key] = dict(reference=left[0][0], observed=right[0][0])
    return dict(result, changed_lines=changes, unpaired_lines=unpaired)
