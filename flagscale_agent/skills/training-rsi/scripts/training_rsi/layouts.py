"""Dense and expert groups must each tile the same device set."""

from __future__ import annotations

from copy import deepcopy

from .environment import framework_adapter
from .state import digest
from .task import number, require

FIELDS = {
    "tp": "tensor_model_parallel_size",
    "pp": "pipeline_model_parallel_size",
    "cp": "context_parallel_size",
    "ep": "expert_model_parallel_size",
    "etp": "expert_tensor_parallel_size",
}


def check_layout(task, raw):
    world = task["cluster"]["world_size"]
    require(not set(raw) - set(FIELDS) - {"mbs"}, "unknown layout axis")
    layout = {k: number(raw.get(k, 1), k, integer=True, minimum=1) for k in (*FIELDS, "mbs")}
    tp, pp, cp, ep, etp, mbs = (layout[k] for k in (*FIELDS, "mbs"))
    dp, rem = divmod(world, tp * pp * cp)
    require(not rem and dp, "invalid dense groups")
    edp, rem = divmod(world, etp * ep * pp)
    require(not rem and edp, "invalid expert groups")
    model = {**task.get("template", {}).get("train", {}).get("model", {}), **task["model"]}
    for field, axis in (
        ("num_experts", ep),
        ("num_attention_heads", tp),
        ("hidden_size", tp),
        ("num_layers", pp),
        ("seq_length", cp),
    ):
        if model.get(field) is not None:
            require(model[field] % axis == 0, f"{field} not divisible by {axis}")
    require(ep == 1 or model.get("num_experts"), "EP requires experts")
    n, rem = divmod(task["update"]["global_batch_size"], mbs * dp)
    require(not rem and n, "global batch incompatible with micro batch")
    return dict(**layout, dense_dp=dp, expert_dp=edp, num_microbatches=n)


def render(task, layout, edits):
    cfg = deepcopy(task.get("template", {}))
    train = cfg.setdefault("train", {})
    model = train.setdefault("model", {})
    system = train.setdefault("system", {})
    train.setdefault("data", {}).update(task["data"])
    model.update({k: v for k, v in task["model"].items() if k != "precision"})
    model.update(task["update"])
    model["micro_batch_size"] = layout["mbs"]
    prec = system.setdefault("precision", {})
    for key in ("bf16", "fp16"):
        if key in prec or key == task["model"]["precision"]:
            prec[key] = key == task["model"]["precision"]
    init = task["initial_state"]
    if init["mode"] == "init":
        model["seed"] = init["seed"]
        require(not system.get("checkpoint", {}).get("load"), "init cannot load a checkpoint")
    else:
        system.setdefault("checkpoint", {})["load"] = init["checkpoint"]
    for axis, key in FIELDS.items():
        system[key] = layout[axis]
    return framework_adapter(task).render_edits(task, cfg, layout, edits)


def make_plan(task, layout, edits=None, parent=None, opps=()):
    edits = {**(parent or {}).get("edits", {}), **(edits or {})}
    config = render(task, layout, edits)
    fingerprint = digest(config)
    return dict(
        plan_id="p-" + digest([fingerprint, (parent or {}).get("plan_id"), list(opps)])[:16],
        parent_plan_id=(parent or {}).get("plan_id"),
        opportunities=list(opps),
        layout=layout,
        edits=edits,
        config=config,
        config_id=fingerprint,
    )
