"""Paired local probes. Callers supply representative input factories and a device sync."""

from __future__ import annotations

from copy import deepcopy
from statistics import median
from time import perf_counter_ns

from .task import require


def probe(
    original,
    candidate,
    inputs,
    compare,
    synchronize,
    *,
    signature,
    warmup=3,
    repeats=10,
    workspace=None,
    clone=deepcopy,
):
    """Measure the same callable boundary, with fresh identical inputs outside each timed span.

    compare must check semantic equivalence and raise on error. Synchronization
    and peak workspace access belong to the selected device backend. Provide
    clone for device-specific tensors that cannot be deep-copied.
    """
    require(repeats > 0 and warmup >= 0 and signature, "invalid probe")
    timings = [[], []]
    high = [None, None]
    for i in range(warmup + repeats):
        outputs = {}
        sample = inputs()
        for arm in (0, 1) if i % 2 == 0 else (1, 0):
            args, kwargs = clone(sample)
            synchronize()
            if workspace:
                workspace.reset()
                before = workspace.peak_bytes()
            start = perf_counter_ns()
            outputs[arm] = (original, candidate)[arm](*args, **kwargs)
            synchronize()
            elapsed = (perf_counter_ns() - start) / 1e6
            if i >= warmup:
                timings[arm].append(elapsed)
                if workspace:
                    high[arm] = max(high[arm] or 0, workspace.peak_bytes() - before)
            del args, kwargs
        require(compare(outputs[0], outputs[1]) is not False, "microbenchmark numerics failed")
        del sample, outputs
    return dict(
        signature=signature,
        original_ms=median(timings[0]),
        candidate_ms=median(timings[1]),
        samples_ms=timings,
        workspace_bytes=high,
        scope="microbenchmark",
    )
