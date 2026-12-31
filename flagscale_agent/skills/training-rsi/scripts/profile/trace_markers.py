"""Optional, local PyTorch ranges for evidence missing from the native trace.

Quick start
仅在独立 Profile 作业中，把训练循环实际调用的函数换成以下包装。read_step 从调用参数
或框架状态读取真实更新编号，不要把调用次数当作更新。同步边界按目标设备选择，可省略。

from trace_markers import wrap_step
loop.train_step = wrap_step(
    loop.train_step, directory=capture_dir, run=attempt_id,
    target_step=target_step, read_step=read_step, rank=global_rank, ranks=sampled_ranks,
    activities=activities, synchronize=torch.cuda.synchronize, defer=True,
)

defer=True 在所有采样进程退出后单独构图，避免最后发布的进程拖延后续通信。
处理命令为 python3 profile_step.py CAPTURE_DIR NEW_DIR --ranks RANK... --workers N 。
省略 defer 则由最后一个发布者处理。仅处理确认执行了真实更新的样本，核对损失和跳步。
可向 profile_step 传 modules={"block.7": block}，或向 wrap_step 传同签名 read_modules。
只追踪指定 forward 作用域中同线程、唯一关联的设备活动，未绑定部分保留未知。
"""

import ast
import base64
import hashlib
import inspect
import json
import subprocess
import sys
import time
from contextlib import contextmanager
from functools import wraps
from pathlib import Path


def mark(*, on, **observations):
    """Mark a single device event, a host span, or a multi-launch module scope."""
    from torch.profiler import record_function

    if on not in ("device", "host", "module"):
        raise ValueError("expected on='device', 'host' or 'module'")
    if on == "module" and (
        set(observations) != {"layer"}
        or not isinstance(observations["layer"], str)
        or not observations["layer"].strip()
    ):
        raise ValueError("module marker requires only a nonempty layer name")
    # Some Kineto writers put range names into JSON without escaping quotes.
    payload = json.dumps(dict(on=on, **observations), allow_nan=False, separators=(",", ":"))
    return record_function("training-rsi:v1:" + base64.urlsafe_b64encode(payload.encode()).decode())


@contextmanager
def module_ranges(named_modules):
    """Temporarily instrument selected eager forward calls, including recomputation."""
    from collections import Counter
    from contextlib import ExitStack

    counts = Counter()

    def instrument(name, forward):
        @wraps(forward)
        def traced(*args, **kwargs):
            with mark(on="module", layer=name):
                counts[name] += 1
                return forward(*args, **kwargs)

        return traced

    seen = set()
    with ExitStack() as stack:
        for name, module in named_modules.items():
            if not isinstance(name, str) or not name.strip() or id(module) in seen:
                raise ValueError("expected a distinct module per nonempty layer name")
            seen.add(id(module))
            forward = module.forward
            previous = vars(module)
            restore = (
                (setattr, module, "forward", previous["forward"])
                if "forward" in previous
                else (delattr, module, "forward")
            )
            module.forward = instrument(name, forward)
            stack.callback(*restore)
        yield counts


@contextmanager
def capture(directory, *, activities, cuda_sync=False, tensors=True):
    """Export CPU/device spans and tensor identities for exactly the enclosed work."""
    from torch.profiler import profile

    options = {}
    if cuda_sync:
        try:
            from torch.profiler import _ExperimentalConfig

            options["experimental_config"] = _ExperimentalConfig(enable_cuda_sync_events=True)
        except (ImportError, TypeError) as exc:
            raise RuntimeError(
                "this PyTorch build cannot request CUDA synchronization events"
            ) from exc
    directory = Path(directory)
    directory.mkdir(mode=0o700, exist_ok=False)
    observer = None
    if tensors:
        from torch.profiler import ExecutionTraceObserver

        observer = ExecutionTraceObserver().register_callback(str(directory / "execution.json"))
        options.update(execution_trace_observer=observer, record_shapes=True)
    try:
        with profile(activities=activities, **options) as prof:
            yield prof
        prof.export_chrome_trace(str(directory / "trace.json"))
    finally:
        if observer is not None:
            observer.unregister_callback()


def prepare_step(source, function, *, step_parameter=None, step_offset=None):
    """Describe one explicit top-level Python function without importing the file."""
    matches = [
        n
        for n in ast.parse(source).body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == function
    ]
    if (
        len(matches) != 1
        or not isinstance(matches[0], ast.FunctionDef)
        or matches[0].decorator_list
    ):
        raise ValueError("expected one undecorated synchronous function at module scope")
    node = matches[0]
    params = [p.arg for p in node.args.posonlyargs + node.args.args + node.args.kwonlyargs]
    if step_parameter is not None or step_offset is not None:
        if step_parameter not in params or type(step_offset) is not int:
            raise ValueError(
                "provide a declared step_parameter and explicit integer step_offset together"
            )
    return dict(
        function=function,
        line=node.lineno,
        source_sha256=hashlib.sha256(source).hexdigest(),
        parameters=params,
        step_parameter=step_parameter,
        step_offset=step_offset,
    )


def bind_step(function, binding, *, read_step=None, **options):
    """Bind only at the caller's request. No import or invocation of the target here."""
    code = getattr(function, "__code__", None)
    if (
        not inspect.isfunction(function)
        or code is None
        or function.__qualname__ != binding["function"]
        or code.co_name != binding["function"]
        or code.co_firstlineno != binding["line"]
        or inspect.isgeneratorfunction(function)
    ):
        raise ValueError("runtime function differs from prepared synchronous step")
    path = Path(code.co_filename)
    if not path.is_absolute() or not path.is_file():
        raise ValueError("expected an absolute file for the runtime function")
    name, offset = binding["step_parameter"], binding["step_offset"]
    if (
        prepare_step(
            path.read_bytes(), binding["function"], step_parameter=name, step_offset=offset
        )
        != binding
    ):
        raise ValueError("step source or binding changed")
    if name is not None:
        if read_step is not None:
            raise ValueError("choose either the prepared step parameter or a custom reader")
        signature = inspect.signature(function, follow_wrapped=False)
        if name not in signature.parameters:
            raise ValueError("step parameter missing at runtime")

        def read_step(*args, **kwargs):
            current = signature.bind(*args, **kwargs).arguments.get(name)
            if type(current) is not int:
                raise ValueError("the caller did not pass an integer update ID")
            return current + offset

    return wrap_step(function, read_step=read_step, **options)


def wrap_step(
    function,
    *,
    directory,
    run,
    target_step,
    read_step,
    rank,
    ranks,
    activities,
    synchronize=None,
    read_modules=None,
    **capture_options,
):
    """Wrap a synchronous callable using the caller's actual update ID and rank selection.

    read_step receives the same arguments as function before the call. The optional
    synchronize() runs just before capture and at the end of the sampled call.
    read_modules(*args, **kwargs) optionally selects named modules on the captured update.
    The caller decides which function and boundaries represent one update.
    """
    selected = tuple(ranks)
    if (
        type(target_step) is not int
        or target_step < 0
        or type(rank) is not int
        or rank < 0
        or not selected
        or any(type(r) is not int or r < 0 for r in selected)
        or len(set(selected)) != len(selected)
    ):
        raise ValueError("expected an update ID and distinct nonnegative global ranks")
    if (
        not callable(function)
        or not callable(read_step)
        or (synchronize is not None and not callable(synchronize))
        or (read_modules is not None and not callable(read_modules))
    ):
        raise ValueError(
            "expected callable step, ID reader and optional synchronization or module reader"
        )
    if read_modules is not None and "modules" in capture_options:
        raise ValueError("choose either modules or read_modules")
    if rank not in selected:
        return function

    @wraps(function)
    def sampled(*args, **kwargs):
        current = read_step(*args, **kwargs)
        if type(current) is not int or current < 0:
            raise ValueError("read_step must return a nonnegative update ID")
        if current != target_step:
            return function(*args, **kwargs)
        if synchronize is not None:
            synchronize()
        if read_modules is not None:
            capture_options_local = dict(capture_options, modules=read_modules(*args, **kwargs))
        else:
            capture_options_local = capture_options
        with profile_step(
            directory,
            run=run,
            step=current,
            rank=rank,
            ranks=selected,
            activities=activities,
            **capture_options_local,
        ):
            value = function(*args, **kwargs)
            if synchronize is not None:
                synchronize()
            return value

    return sampled


@contextmanager
def profile_step(
    directory,
    *,
    run,
    step,
    rank,
    ranks,
    activities,
    cuda_sync=False,
    tensors=False,
    defer=False,
    workers=1,
    measured_ms=None,
    clip_overlaps=False,
    modules=None,
):
    """Capture one update. The last publisher runs profile_step.py unless deferred.

    All sampled ranks use a fresh shared directory and the same global ranks.
    No process barrier or guess about missing ranks. Only analysis/summary.json
    attests to a completed replay. A deferred capture can be processed offline.
    """
    if any(type(v) is not bool for v in (clip_overlaps, tensors, defer, cuda_sync)):
        raise ValueError("expected boolean capture options")
    ranks = sorted(ranks)
    if (
        type(rank) is not int
        or rank not in ranks
        or len(set(ranks)) != len(ranks)
        or any(type(r) is not int or r < 0 for r in ranks)
    ):
        raise ValueError("expected distinct global ranks including this rank")
    if not isinstance(run, str) or not run.strip() or type(step) is not int or step < 0:
        raise ValueError("expected run identifier and nonnegative update number")
    root = Path(directory).absolute()
    root.mkdir(mode=0o700, exist_ok=True)
    if root.is_symlink() or (root / "analysis").exists() or (root / "replay.claim").exists():
        raise ValueError("expected a dedicated capture directory")
    local = root / f"rank-{rank}"
    with module_ranges({} if modules is None else modules) as counts:
        with capture(local, activities=activities, cuda_sync=cuda_sync, tensors=tensors) as prof:
            start = time.perf_counter_ns()
            yield prof
            elapsed = time.perf_counter_ns() - start

    # An exception during training, export or observer teardown never publishes a rank.
    receipt = dict(run=run, step=str(step), rank=rank, ranks=ranks, tensors=tensors)
    receipt["sampled_scope_ns"] = elapsed
    if modules is not None:
        receipt["module_calls"] = {name: counts[name] for name in modules}
    pending = local / "ready.tmp"
    pending.write_text(json.dumps(receipt))
    pending.rename(local / "ready.json")
    if defer or not all((root / f"rank-{r}" / "ready.json").is_file() for r in ranks):
        return
    try:
        (root / "replay.claim").touch(mode=0o600, exist_ok=False)
    except FileExistsError:
        return  # Another rank saw the same complete set.
    cmd = [
        sys.executable,
        "-I",
        "-B",
        Path(__file__).with_name("profile_step.py"),
        root,
        root / "analysis",
        "--ranks",
        *map(str, ranks),
        "--workers",
        str(workers),
    ]
    if measured_ms is not None:
        cmd.extend(["--measured-ms", str(measured_ms)])
    if clip_overlaps:
        cmd.append("--clip-overlaps")
    subprocess.run(cmd, check=True)
