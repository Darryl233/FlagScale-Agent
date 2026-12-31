"""Per-rank MLP costs and inverse bounds (GTP, arXiv:2611.32057 §§2–4).

Communication counts bytes sent, including backward and extra forward passes.
Storage sizes describe individual logical tensors. GEMM shapes are [M, N, K]
with mean M for experts. DP synchronization is counted outside this module.
"""

import math
from fractions import Fraction


def _sizes(**values):
    for key, value in values.items():
        if type(value) is not int or value <= 0:
            raise ValueError(f"{key} must be a positive integer")


def _rates(*values):
    if any(type(v) not in (float, int) or not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError("expected positive finite rates and token counts")


def _exact(value):
    """Keep decimal input rates exact at discrete crossovers and ties."""
    return Fraction(str(value))


def _divisors(n):
    small = [d for d in range(1, math.isqrt(n) + 1) if n % d == 0]
    return small + [n // d for d in reversed(small) if d * d != n]


def _budget(**values):
    for key, value in values.items():
        if type(value) is not int or value < 0:
            raise ValueError(f"{key} must be a nonnegative integer")


def optimal_tp(*, intermediate, local_tokens, activation_bw, weight_bw):
    """Eq. 3, continuous bandwidth-only stationary point at fixed tokens per GPU.

    Assumes a two-matrix MLP, single microbatch, equal precision, SP and full
    weight sharding. This value need not be a legal parallelism degree.
    """
    _sizes(intermediate=intermediate)
    _rates(local_tokens, activation_bw, weight_bw)
    return math.sqrt(1.2 * intermediate / local_tokens * activation_bw / weight_bw)


def _overlap_product(shards, flops_per_s, weight_bytes):
    """Eq. 4 at equality, rows * bandwidth. Keep exact shard boundaries."""
    _sizes(shards=shards, weight_bytes=weight_bytes)
    _rates(flops_per_s)
    if shards == 1:
        raise ValueError("a single weight shard has no all-gather")
    return _exact(flops_per_s) * weight_bytes * (shards - 1) / (2 * shards)


def overlap_ratio(*, rows, shards, flops_per_s, bytes_per_s, weight_bytes=2):
    """Eq. 4, one GEMM time / one weight AG time, with matching effective rates."""
    _rates(rows, bytes_per_s)
    return float(
        _exact(rows) * _exact(bytes_per_s) / _overlap_product(shards, flops_per_s, weight_bytes)
    )


def min_overlap_rows(*, shards, flops_per_s, bytes_per_s, weight_bytes=2):
    """Mean GEMM rows needed for one weight AG. Round only when sizing batches."""
    _rates(bytes_per_s)
    return float(_overlap_product(shards, flops_per_s, weight_bytes) / _exact(bytes_per_s))


def min_overlap_bandwidth(*, rows, shards, flops_per_s, weight_bytes=2):
    """Minimum effective bytes/s for one weight AG to fit in one GEMM."""
    _rates(rows)
    return float(_overlap_product(shards, flops_per_s, weight_bytes) / _exact(rows))


def max_overlap_shards(*, rows, flops_per_s, bytes_per_s, weight_bytes=2):
    """Largest shard count at fixed rates. 1 rules out AG, inf means no bound."""
    _sizes(weight_bytes=weight_bytes)
    _rates(rows, flops_per_s, bytes_per_s)
    limit = 2 * _exact(rows) * _exact(bytes_per_s) / (weight_bytes * _exact(flops_per_s))
    if limit >= 1:
        return math.inf
    count = math.floor(1 / (1 - limit))
    # A recurring threshold such as 2/3 may round down in either inverse.
    product = _overlap_product(count + 1, flops_per_s, weight_bytes)
    if bytes_per_s == float(product / _exact(rows)) or rows == float(product / _exact(bytes_per_s)):
        return count + 1
    return count


def _local_experts(tokens, experts, topk, ep, etp):
    _sizes(tokens=tokens, experts=experts, topk=topk, ep=ep, etp=etp)
    if experts % ep or topk > experts:
        raise ValueError("expected equal expert partitions and topk <= experts")
    return experts // ep


def min_mbs_for_rows(*, rows, tokens_per_sample, batch_per_replica, experts, topk, ep, etp=1):
    """Smallest divisor of GBS/DP meeting the mean expert row target, or None.

    tokens_per_sample is local before dispatch, after any sequence partition.
    """
    _rates(rows)
    _sizes(batch_per_replica=batch_per_replica)
    local = _local_experts(tokens_per_sample, experts, topk, ep, etp)
    routes = tokens_per_sample * topk * etp
    return next((m for m in _divisors(batch_per_replica) if m * routes / local >= rows), None)


def min_ep_for_rows(*, rows, tokens, experts, topk, etp=1, egtp=1, expert_ranks=None):
    """Minimum EP dividing experts and the available expert grid, or None.

    tokens counts local positions in the whole microbatch before dispatch.
    If given, expert_ranks = EP * ETP * EGTP * expert data replicas.
    """
    _rates(rows)
    _sizes(egtp=egtp)
    _local_experts(tokens, experts, topk, 1, etp)
    routes = tokens * topk * etp
    grid = experts
    if expert_ranks is not None:
        _sizes(expert_ranks=expert_ranks)
        if expert_ranks % (etp * egtp):
            return None
        grid = math.gcd(experts, expert_ranks // (etp * egtp))
    return next((ep for ep in _divisors(grid) if ep * routes / experts >= rows), None)


def min_mbs_for_weight_transfer(
    *,
    batch_per_replica,
    activation_bytes_per_step,
    weight_bytes_per_microbatch,
    activation_bw,
    weight_bw,
):
    """First legal MBS where repeated weight traffic costs less than activations.

    Fixed step workload, no weight caching across microbatches. Pass only the
    traffic that changes on each path. Ties do not count as savings.
    """
    _sizes(batch_per_replica=batch_per_replica)
    _rates(activation_bw, weight_bw)
    for size in (activation_bytes_per_step, weight_bytes_per_microbatch):
        if type(size) not in (int, float) or not math.isfinite(size) or size < 0:
            raise ValueError("expected nonnegative finite traffic volumes")
    x = _exact(activation_bytes_per_step) / _exact(activation_bw)
    w = _exact(weight_bytes_per_microbatch) / _exact(weight_bw)
    return next((m for m in _divisors(batch_per_replica) if (batch_per_replica // m) * w < x), None)


def shard_rows(*, rows, shards, alignment=1):
    """Eq. 5, stored rows per rank for one post-TP matrix including padding."""
    _sizes(rows=rows, shards=shards, alignment=alignment)
    return alignment * math.ceil(Fraction(rows, alignment * shards))


def min_shards_for_memory(*, rows, row_bytes, budget_bytes, alignment=1):
    """Minimum shard count for one aligned persistent matrix. None if infeasible."""
    _sizes(rows=rows, row_bytes=row_bytes, alignment=alignment)
    _budget(budget_bytes=budget_bytes)
    capacity = budget_bytes // (alignment * row_bytes) * alignment
    return math.ceil(Fraction(rows, capacity)) if capacity else None


def prefetch_bounds(*, transfer_ms, compute_ms, view_bytes, headroom_bytes):
    """Lead blocks for one AG and buffer slots for equally sized extra views.

    steady_state_bandwidth checks one serialized transfer per compute block.
    More lead time cannot remove a sustained bandwidth deficit.
    """
    _rates(transfer_ms, compute_ms)
    _sizes(view_bytes=view_bytes)
    _budget(headroom_bytes=headroom_bytes)
    return dict(
        min_distance=math.ceil(_exact(transfer_ms) / _exact(compute_ms)),
        max_distance=headroom_bytes // view_bytes,
        steady_state_bandwidth=transfer_ms <= compute_ms,
    )


def _matrix_sizes(hidden, intermediate, tp, groups, swiglu):
    if intermediate % tp:
        raise ValueError("intermediate size must be divisible by tensor parallelism")
    width = intermediate // tp
    first = 2 * width if swiglu else width
    return first, width, groups * hidden * (first + width)


def expert_storage(
    *,
    experts,
    hidden,
    intermediate,
    swiglu,
    local_layers,
    expert_ranks,
    layouts,
    weight_bytes,
    grad_bytes=None,
    optimizer_bytes_per_param=None,
    distributed_optimizer=None,
    budget_bytes=None,
):
    """Routed MLP parameters on one stage, no runtime rates or training log needed.

    expert_ranks = EP * ETP * expert DP. The optional budget covers only the
    supplied components. Optimizer state includes any master copy, not gradients.
    """
    _sizes(
        experts=experts,
        hidden=hidden,
        intermediate=intermediate,
        local_layers=local_layers,
        expert_ranks=expert_ranks,
        weight_bytes=weight_bytes,
    )
    if type(swiglu) is not bool or not isinstance(layouts, dict) or not layouts:
        raise ValueError("specify boolean swiglu and named layouts with ep and etp")
    if grad_bytes is not None:
        _sizes(grad_bytes=grad_bytes)
    if optimizer_bytes_per_param is not None or distributed_optimizer is not None:
        _sizes(optimizer_bytes_per_param=optimizer_bytes_per_param)
        if type(distributed_optimizer) is not bool:
            raise ValueError("specify distributed_optimizer when estimating optimizer state")
    if budget_bytes is not None:
        _budget(budget_bytes=budget_bytes)

    def size(ep, etp):
        if experts % ep or expert_ranks % (ep * etp):
            raise ValueError("require equal expert partitions and EP * ETP dividing expert_ranks")
        edp = expert_ranks // (ep * etp)
        count = experts // ep
        _, _, per_layer = _matrix_sizes(hidden, intermediate, etp, count, swiglu)
        n = local_layers * per_layer
        parts = {"weights": n * weight_bytes}
        if grad_bytes is not None:
            parts["gradients"] = n * grad_bytes
        if optimizer_bytes_per_param is not None:
            copies = edp if distributed_optimizer else 1
            parts["optimizer"] = ((n + copies - 1) // copies) * optimizer_bytes_per_param
        return dict(
            ep=ep,
            etp=etp,
            expert_dp=edp,
            experts_per_layer=count,
            parameters=n,
            component_bytes=parts,
            subtotal_bytes=sum(parts.values()),
        )

    basis = dict(local_layers=local_layers, expert_ranks=expert_ranks)
    if budget_bytes is not None:
        basis.update(budget_bytes=budget_bytes, budget_GiB=budget_bytes / 2**30)
    rows = {}
    for name, split in layouts.items():
        if not isinstance(split, dict) or set(split) != {"ep", "etp"}:
            raise ValueError(f"{name} requires explicit ep and etp")
        _sizes(**split)
        row = size(**split)
        row["subtotal_GiB"] = row["subtotal_bytes"] / 2**30
        if budget_bytes is not None:
            ep = split["ep"]
            choices = _divisors(math.gcd(intermediate, expert_ranks // ep))
            row["min_etp_at_fixed_ep"] = next(
                (t for t in choices if size(ep, t)["subtotal_bytes"] <= budget_bytes), None
            )
            row["budget_minus_subtotal_bytes"] = budget_bytes - row["subtotal_bytes"]
            row["within_component_budget"] = row["subtotal_bytes"] <= budget_bytes
        rows[name] = row
    return dict(
        basis=dict(basis, components=list(next(iter(rows.values()))["component_bytes"])),
        rows=rows,
        scope="Routed expert MLP matrices only. Ideal even optimizer sharding. "
        "Excludes shared/dense, padding, buffers and activations. Not total peak or feasibility.",
    )


def _mlp(
    *,
    rows,
    groups,
    hidden,
    intermediate,
    tp,
    shards,
    swiglu,
    replay,
    x_bytes,
    weight_bytes,
    grad_bytes,
    retain_weight,
):
    """Local projections after activation gather and before weight sharding."""
    _sizes(
        hidden=hidden,
        intermediate=intermediate,
        shards=shards,
        x_bytes=x_bytes,
        weight_bytes=weight_bytes,
        grad_bytes=grad_bytes,
    )
    if type(replay) is not int or replay < 0:
        raise ValueError("replay must count extra full forward passes")
    if type(swiglu) is not bool or type(retain_weight) is not bool:
        raise ValueError("expected boolean swiglu and retain_weight")

    fc1_width, width, params = _matrix_sizes(hidden, intermediate, tp, groups, swiglu)
    m = rows // groups if rows % groups == 0 else rows / groups
    if params % shards:
        raise ValueError("weight sharding requires equal shards without padding")
    shard = params // shards
    # Forward and dgrad read W. Wgrad reads X and dY, then reduces dW.
    reads = 1 if retain_weight else 2 + replay
    fwd = 2 * rows * hidden * (fc1_width + width)
    return dict(
        fc1_shape=[m, fc1_width, hidden],
        fc2_shape=[m, hidden, width],
        fwd_flops=fwd,
        bwd_flops=2 * fwd,
        recompute_flops=replay * fwd,
        flops=(3 + replay) * fwd,
        input_bytes=rows * hidden * x_bytes,
        activation_bytes=rows * width * x_bytes,
        weight_bytes=shard * weight_bytes,
        view_bytes=params * weight_bytes,
        weight_ag_bytes=reads * (params - shard) * weight_bytes,
        grad_rs_bytes=(params - shard) * grad_bytes,
    )


def dense(
    *,
    tokens,
    hidden,
    intermediate,
    tp,
    sp=True,
    swiglu=True,
    replay=0,
    x_bytes=2,
    weight_bytes=2,
    grad_bytes=4,
    regather=True,
    shards=1,
    retain_weight=False,
):
    """Eq. 2 generalized to gated MLPs and distinct element widths.

    tokens is the whole TP group's microbatch. With SP, regather includes the
    extra input AG for wgrad. retain_weight keeps one weight view until dgrad.
    For a sequence-local shared expert, pass local tokens, tp=1 and shards
    equal to the size of the original TP group.
    """
    _sizes(tokens=tokens, tp=tp)
    if type(sp) is not bool or type(regather) is not bool:
        raise ValueError("expected boolean sp and regather")
    if sp and tokens % tp:
        raise ValueError("SP requires equally partitioned tokens")
    result = _mlp(
        rows=tokens,
        groups=1,
        hidden=hidden,
        intermediate=intermediate,
        tp=tp,
        shards=shards,
        swiglu=swiglu,
        replay=replay,
        x_bytes=x_bytes,
        weight_bytes=weight_bytes,
        grad_bytes=grad_bytes,
        retain_weight=retain_weight,
    )
    # A ring AllReduce sends twice the payload of one AG or RS.
    traffic = result["input_bytes"] * (tp - 1) / tp
    passes = 2 + replay
    result.update(
        boundary_bytes=result["input_bytes"] // tp if sp else result["input_bytes"],
        tp_ag_bytes=(passes + regather) * traffic if sp else 0,
        tp_rs_bytes=passes * traffic if sp else 0,
        tp_ar_bytes=0 if sp else 2 * passes * traffic,
    )
    return result


def expert(
    *,
    tokens,
    hidden,
    intermediate,
    experts,
    topk,
    ep,
    etp,
    egtp=1,
    swiglu=True,
    replay=0,
    x_bytes=2,
    y_bytes=4,
    weight_bytes=2,
    grad_bytes=4,
    prob_bytes=4,
):
    """Dropless MoE with balanced routing. tokens is local *before* dispatch.

    Each EP payload includes self routes. Apply the sender's actual peer
    fractions when pricing it. ETP ring traffic excludes self. Probability
    traffic is returned separately. Only the output RS and its backward AG
    use y_bytes. Expert wgrad reuses the gathered input.
    """
    _sizes(y_bytes=y_bytes, prob_bytes=prob_bytes)
    local = _local_experts(tokens, experts, topk, ep, etp)
    routes = tokens * topk
    result = _mlp(
        rows=routes * etp,
        groups=local,
        hidden=hidden,
        intermediate=intermediate,
        tp=etp,
        shards=egtp,
        swiglu=swiglu,
        replay=replay,
        x_bytes=x_bytes,
        weight_bytes=weight_bytes,
        grad_bytes=grad_bytes,
        retain_weight=False,
    )
    # After dispatch each ETP rank has routes rows on average. Gathering the
    # full input sends (etp - 1) copies. Backward interchanges AG and RS.
    elements = routes * (etp - 1) * hidden
    fwd = 1 + replay
    ep_hidden = (fwd + 1) * routes * hidden * x_bytes
    prob = (fwd + 1) * routes * prob_bytes
    result.update(
        local_experts=local,
        rows_per_expert=result["fc1_shape"][0],
        etp_ag_bytes=elements * (fwd * x_bytes + y_bytes),
        etp_rs_bytes=elements * (fwd * y_bytes + x_bytes),
        etp_prob_bytes=prob * (etp - 1),
        ep_dispatch_bytes=ep_hidden,
        ep_combine_bytes=ep_hidden,
        ep_prob_bytes=prob,
    )
    return result


def optimal_etp(*, group_size, intermediate, activation_bw, weight_bw, **expert_args):
    """All minimum-time ETP degrees at fixed EP and group_size = ETP * EGTP.

    Pass expert() inputs except etp and egtp. Compare only ETP activation
    (including probabilities) and EGTP weight/gradient traffic. EP routing
    is held constant. Bandwidths are fixed across the legal splits.
    """
    _sizes(group_size=group_size, intermediate=intermediate)
    _rates(activation_bw, weight_bw)
    costs = {}
    for t in _divisors(math.gcd(group_size, intermediate)):
        r = expert(intermediate=intermediate, etp=t, egtp=group_size // t, **expert_args)
        x = r["etp_ag_bytes"] + r["etp_rs_bytes"] + r["etp_prob_bytes"]
        w = r["weight_ag_bytes"] + r["grad_rs_bytes"]
        costs[t] = x / _exact(activation_bw) + w / _exact(weight_bw)
    best = min(costs.values())
    return tuple(t for t, cost in costs.items() if cost == best)
