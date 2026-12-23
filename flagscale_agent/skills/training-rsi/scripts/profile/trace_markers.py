"""Optional, local PyTorch ranges for evidence missing from the native trace."""

import base64
import json
from contextlib import contextmanager
from pathlib import Path


def mark(*, on, **observations):
    """Use 'device' for a single correlated kernel or 'host' for synchronous work."""
    from torch.profiler import record_function

    if on not in ("device", "host"):
        raise ValueError("expected on='device' or on='host'")
    # Some Kineto writers put range names into JSON without escaping quotes.
    payload = json.dumps(dict(on=on, **observations), allow_nan=False, separators=(",", ":"))
    return record_function("training-rsi:v1:" + base64.urlsafe_b64encode(payload.encode()).decode())


@contextmanager
def capture(directory, *, activities, cuda_sync=False):
    """Export CPU/device spans and tensor identities for exactly the enclosed work."""
    from torch.profiler import ExecutionTraceObserver, profile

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
    observer = ExecutionTraceObserver().register_callback(str(directory / "execution.json"))
    try:
        with profile(
            activities=activities, execution_trace_observer=observer, record_shapes=True, **options
        ) as prof:
            yield prof
        prof.export_chrome_trace(str(directory / "trace.json"))
    finally:
        observer.unregister_callback()
