<!-- Copyright 2026 FlagOS Contributors. SPDX-License-Identifier: Apache-2.0 -->

# Run an Ascend profile collection

Use this only when collection is requested. Offline analysis and wrapper generation
do not need a training launch. Start from a working Ascend recipe and its verified
launcher, Python environment, working directory, module paths, and allocated NPUs.

## Preflight and launch

- Verify `torch`, `torch_npu`, and the training stack in the existing environment.
  Use `npu-smi info` and the scheduler/container allocation to check the intended
  devices; global ranks are not physical NPU IDs. Do not apply the CUDA-specific
  `nvidia-smi`, Apex, or FlashAttention prerequisites in the generic `train-run`
  guide to an Ascend job.
- Follow [wrapper generation](wrapper-generation.md) to create a separate recipe
  and output directory. Preserve the model, data, checkpoint, parallel strategy,
  and environment. Keep profiler settings out of the normal performance recipe.
- Set a bounded iteration count covering wait + warmup + active normal
  `train_step` returns, accounting for checkpoint resume and any earlier exit.
  Use the existing scheduler or launcher's wall-time limit to bound hangs.
- Reuse the known working FlagScale command with the collection recipe. If its
  launch mode supports dryrun, inspect the generated argv and entrypoint first.
  Immediately monitor the job's logs and all worker states after launch; use
  `flagscale_train_monitor(output_dir=...)` when available.

## Completion and evidence

Record the command, resolved recipe, source versions, global ranks, schedule,
output paths, job identity, and launcher/worker exit evidence. Training continues
after the wrapper's collection window ends. Wait for all workers or stop only
this job through its verified launcher/scheduler; preserve partial outputs.

Read `wrapper-status.json` for each selected rank and validate the actual NPU
events using the [profiling workflow](../SKILL.md). A callback, an output directory,
or a zero launcher exit alone is insufficient evidence of a complete profile.
Report the original failure and partial scope if collection did not finish.
