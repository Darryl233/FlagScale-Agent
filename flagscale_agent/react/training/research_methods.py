"""Small, optional research prompts selected from typed observations, never from prose."""

from __future__ import annotations

import re

# All messages are constants. Kernel names, logs and other untrusted strings are
# signals only, never instructions copied into the guard channel.
START = {
    "distributed": (
        "分布式研究可从理想并行步时和实际差距入手。有图时用 profile(query) 按 rank、phase、microbatch 查拖尾与空泡，"
        "区分负载、传输与依赖。重计算或 offload 也会改变重叠窗口。"
    ),
    "model": (
        "模型研究可从模块的必要计算、读写量和依赖建立预期。有图时用 profile(query) 按 layer、phase、microbatch 对照重复实例，"
        "再核对源码中的形状、物化和重算。"
    ),
    "kernel": (
        "有图时可用 profile(events) 锁定实际调用和耗时，核对 Shape、dtype 与操作数布局。"
        "比较理论下界、同形状实测和该调用在关键路径上的暴露量。"
    ),
}

ROOFLINE = (
    "可用 Roofline 估算耗时下界 max(FLOPs/同精度峰值算力, 必要读写字节/对应层带宽)。"
    "缺少 Shape 时可追调用点。research(helpers, module='microbench') 提供同输入配对微基准，"
    "可检验 tiling、对齐或尾块假设。仅在任务授权时查知识库或公开技术资料。"
)
TRANSFER = (
    "可按局部 Shape 和 dtype 计算必要搬运字节，区分 view 与实际复制。"
    "用 profile(query, view='links') 追生产者和消费者，检查布局、融合、重复物化的等价替代。"
)
COMMUNICATION = (
    "通信累计耗时不能直接换算成收益。可用 profile(events) 查同一步的组、序号和操作，"
    "集合通信可用 profile(collective) 核对成员。对照最晚到达端、消费者等待和可重叠窗口。"
)
COLLECTIVE = (
    "跨机时钟未校准时起止跨度不能直接解释为等待。"
    "可沿 profile(query, view='links') 对照上下游依赖，"
    "用 research(helpers, module='group_probe') 查同组同规模带宽测试方法。"
)
MEMORY = (
    "可核对 breakdown 在各 rank 峰值时刻仍存活的 storage，检查别名和峰值转移。"
    "比较细粒度重算、分块、offload 释放的峰值与新增计算、传输暴露。"
)
OOM = (
    "核实首个 OOM 的阶段和存活量，申请字节不能代表总缺口。"
    "可保留原收益假设，用 measure(memory) 验证同阶段降峰，再用 measure(cost) 比较补偿后的净收益。"
)
RESIDUAL = (
    "可用 measure(residual, forecast=预测版本, observed=测量版本) 按同窗口、同设备和同来源查残差。"
    "对照负载、有效带宽及峰值时刻，考虑能区分这些解释的短测。"
)
DEVIATION = (
    "有可配对指标偏离预测，可对比重复测量的噪声范围。"
    "用 measure(cost) 做敏感性分析，检查带宽、负载和峰值同时驻留假设，保留反例。"
)
BOUNDS = {
    "distributed": (
        "可用 measure(bounds) 反解优化成立的条件。例如 min_overlap_bandwidth 针对一次 GEMM 覆盖"
        "一次专家权重 AllGather，不能直接套用到 AllToAll。"
    ),
    "model": (
        "可用 measure(bounds) 查工作量和容量约束。例如未融合交叉熵的 loss_chunk_bound "
        "区分 FP32 分块工作区和仍驻留的 BF16 张量。其他模块可按实际计算图推导边界。"
    ),
    "kernel": (
        "可用同 Shape 微基准检验性能预期，涉及专家行数时 measure(bounds, observed=测量版本, model={'target_rows':实测目标行数}) "
        "可在给定布局下反推微批等条件。"
    ),
}
COST = (
    "可用 measure(cost) 或 data.cost_request 比较计算、通信暴露、峰值与整步净收益。"
    "模型未覆盖的改动可用局部实测结合路径回放估计，并标明假设。"
)

_COMM = re.compile(
    r"nccl|hccl|rccl|broadcast|all[ _-]?(reduce|gather|to[ _-]?all)|reduce[ _-]?scatter|sendrecv|collective",
    re.I,
)
_COPY = re.compile(r"memcpy|transpose|permute|contiguous|reorder|copy_|cast|layout", re.I)
_GEMM = re.compile(r"gemm|matmul|cublas|cutlass|matrix_multiply", re.I)


def trace_hint(data, layer, target=None):
    """An imported Chrome trace alone does not provide a queryable graph."""
    if layer == "kernel":
        if target and _COMM.search(target):
            return "单份轨迹可按实际通信量和有效带宽估计传输下界，区分发射、传输和等待。多端对齐后再判断整步暴露。"
        if data.get("hotspots"):
            return "累计时长可能包含并发，单次均值还要核对 Shape 分布。" + ROOFLINE
        return "可用 research(helpers, module='trace_events') 核查设备活动、形状和标签口径，区分主机发射与设备执行。"

    if layer == "model":
        return "可用 research(helpers, module='trace_events') 查原始事件，按源码和张量形状核对模块归属。缺层标签时勿凭算子名推算模块总耗时。"
    return "单份轨迹不能证明跨 rank 等待。可用 research(helpers, module='collective_dependencies') 查同一步集合通信依赖的构建方法。"


def profile_hints(facts, layer):
    """Return the applicable methods once per family, irrespective of page or sort order."""
    rows = facts.get("rows")
    if not isinstance(rows, list):
        return {}
    found = {}
    for row in rows:
        if not isinstance(row, dict) or not any(
            type(row.get(k)) in (int, float) and row[k] > 0 for k in ("duration_ns", "sum_ns")
        ):
            continue
        label = " ".join(str(row.get(k) or "") for k in ("category", "op", "name"))
        if row.get("comm_group") not in (None, "") or _COMM.search(label):
            found["communication"] = COMMUNICATION
        elif _GEMM.search(label):
            found["roofline"] = ROOFLINE
        elif _COPY.search(label):
            found["transfer"] = TRANSFER
        elif layer == "kernel" and row.get("category") in ("kernel", "Kernel", "gpu_kernel"):
            found["roofline"] = ROOFLINE
    # A mixed page can contain many unrelated operations. Prefer the investigator's
    # domain, but allow an isolated finding at a different layer to surface.
    primary = {"distributed": "communication", "model": "transfer", "kernel": "roofline"}.get(layer)
    if primary in found:
        return {primary: found[primary]}
    return found


def collective_hints(facts):
    graph = facts.get("graph_id")
    if any(facts.get(k) for k in ("missing", "repeated", "unexpected", "duplicate_idx")):
        return {
            (
                "members",
                graph,
            ): "成员或事件对应不完整。可按返回的 query 复查同组同序号，避免将缺失成员当成零等待。"
        }
    if "raw_start_span_ns" in facts:
        return {("collective", graph): COLLECTIVE}
    return {}


def measurement_hint(action, facts):
    if action == "memory" and facts.get("breakdown"):
        return MEMORY
    if action == "memory_samples" and facts.get("samples"):
        return (
            "离散采样可能漏过瞬时峰值。可用 measure(memory) 输入 storage 生命周期，"
            "对照采样、分配器峰值与设备余量各自的口径。"
        )
    if action == "timers" and (
        facts.get("selected_tables") or any((facts.get("selected_table_counts") or {}).values())
    ):
        return (
            "计时表各项最大值可能来自不同 rank。可用 profile(events) 对齐同一步同一微批，"
            "用 replay 和路径事件区分串行等待与重叠。"
        )
    if (
        action == "residual"
        and facts.get("bound_before_intent")
        and any(
            d.get("within_interval") is False or d.get("absolute_error")
            for d in facts.get("differences", [])
            if isinstance(d, dict)
        )
    ):
        return DEVIATION
