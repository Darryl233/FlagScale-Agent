"""Standalone CUDA measurements for a deployed training observer."""

import math
import uuid


def gpu_uuid(props):
    value = getattr(props, "uuid", None)
    if value is None:
        raise RuntimeError("cannot verify the physical CUDA device UUID")
    if isinstance(value, (bytes, bytearray, memoryview, list, tuple)) and len(value) == 16:
        return "GPU-" + str(uuid.UUID(bytes=bytes(value)))
    return "GPU-" + str(uuid.UUID(str(value).removeprefix("GPU-")))


def hotspots(events):
    """Sum raw CUDA event durations, excluding overlapping CPU dispatch events."""
    totals = {}
    for event in events:
        if str(event.device_type).split(".")[-1] != "CUDA":
            continue
        ms = float(event.device_time_total) / 1000
        if ms <= 0 or not math.isfinite(ms):
            continue
        name = str(event.name)
        row = totals.setdefault(name, dict(name=name, sum_ms=0.0, calls=0))
        row["calls"] += 1
        row["sum_ms"] += ms
    if not totals:
        raise RuntimeError("no CUDA kernel events in captured step")
    return sorted(totals.values(), key=lambda r: -r["sum_ms"])


class DeviceObserver:
    """Use the framework's existing device and stream. Never initialize a new device."""

    def __init__(self, torch):
        self.device = torch.cuda
        self.torch = torch

    def identity(self):
        ordinal = self.device.current_device()
        props = self.device.get_device_properties(ordinal)
        return dict(device=ordinal, uuid=gpu_uuid(props), capacity_gib=props.total_memory / 2**30)

    def synchronize(self):
        self.device.synchronize()

    def peaks(self):
        return dict(
            peak_gib=self.device.max_memory_allocated() / 2**30,
            reserved_gib=self.device.max_memory_reserved() / 2**30,
        )

    def profile_step(self, step, /, *args, **kwargs):
        self.synchronize()
        profiler = self.torch.profiler
        with profiler.profile(activities=[profiler.ProfilerActivity.CUDA]) as prof:
            result = step(*args, **kwargs)
            self.synchronize()
        return result, hotspots(prof.events())

    def capture_step(self, path, step, /, *args, **kwargs):
        """Run one caller-selected step and publish a new Chrome trace without overwriting."""
        import os
        import tempfile
        from pathlib import Path

        path = Path(path)
        if path.suffix != ".json" or os.path.lexists(path):
            raise ValueError("expected a fresh .json trace path")
        profiler = self.torch.profiler
        self.synchronize()
        with profiler.profile(
            activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.CUDA]
        ) as prof:
            result = step(*args, **kwargs)
            self.synchronize()
        with tempfile.TemporaryDirectory(dir=path.parent) as directory:
            source = Path(directory) / "trace.json"
            prof.export_chrome_trace(str(source))
            os.link(source, path)
        return result
