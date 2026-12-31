"""Both formula use sites, including a real local ledger/measurement round trip."""

import hashlib
import json
from pathlib import Path

import pytest

from .test_cost_model import GIB, HW, inputs
from .test_native import call as call, launch
from .test_runtime import rt as rt
from flagscale_agent.react.training import costs, focus, measurements, runtime


def arg_log(args):
    header = [
        "--- arguments ---",
        *(f"  {k} .... {v}" for k, v in args.items()),
        "--- end of arguments ---",
    ]
    return "\n".join(
        header
        + [
            "iteration 1/1 | consumed samples: 32 | global batch size: 32 | "
            "elapsed time per iteration (ms): 8240 | lm loss: 2.55 | "
            "number of skipped iterations: 0 | number of nan iterations: 0 |"
        ]
    )


def test_revising_a_question_does_not_repeat_or_merge_formula_requests(rt, call):
    query = dict(min_shards_for_memory=dict(rows=10, row_bytes=20, budget_bytes=40))
    initial = call(
        "research",
        "question",
        id="why",
        data=dict(question="What fits?", cost_request=dict(queries=query)),
    )
    before = initial["ref"]
    assert initial["cost_study"]["solutions"] == {"min_shards_for_memory": 5}
    note = call("research", "evolve", ref=before, data=dict(judgment="Inspect the live interval"))
    assert "cost_study" not in note
    assert not {"cost_study", "cost_request"} & rt.store.lookup(note["ref"])["data"].keys()
    assert before in rt.store.lookup(note["ref"])["links"]["input"]
    after = call("research", "evolve", ref=note["ref"], data=dict(cost_request=dict(queries=query)))
    changed = call(
        "research",
        "evolve",
        ref=after["ref"],
        data=dict(cost_request=dict(args=inputs(), target_rows=2048)),
    )
    assert "layout" in changed["cost_study"] and "solutions" not in changed["cost_study"]
    history = call("research", "decisions")["cost_history"]["recorded"]
    assert set(history) == {before, after["ref"], changed["ref"]}
    assert not history[before]["cited_by"]


def test_handwritten_results_do_not_impersonate_formula_tools(rt, call):
    call(
        "research",
        "record",
        kind="evidence",
        id="pasted",
        data=dict(summary="assumption", cost_study=dict(action="cost", result=dict(rows={}))),
        error="cost_study",
    )
    assert not rt.store.history("evidence/pasted")


def test_unfused_loss_bound_and_explicit_implementation_are_consistent(rt, call):
    args = dict(inputs(), cross_entropy_loss_fusion=False, chunked_cross_entropy=True)
    seq = args["seq_length"]
    assert seq % 2 == 0
    args["cross_entropy_chunk_size"] = seq // 2
    log = Path("printed.log")
    log.write_text(arg_log(args))
    bound = call("measure", "bounds", log=str(log))["layout"]["loss_chunk_bound"]
    limit = bound["max_chunk_for_lower_loss_storage"]
    assert limit == seq // 2 - 1
    variants = dict(
        printed={},
        half={"options": {"loss_chunk_size": seq // 2}},
        smaller={"options": {"loss_chunk_size": limit}},
    )
    rows = call("measure", "cost", log=str(log), model=dict(hardware=HW, variants=variants))["rows"]
    assert rows["printed"]["chunked_ce_flag"]["configured_size"] == seq // 2
    whole = rows["printed"]["loss_storage"]
    assert whole["assumed_chunk_size"] is None
    assert bound["whole_fp32_bytes"] == whole["fp32_tensor_bytes"]
    half = rows["half"]["loss_storage"]
    assert half["fp32_tensor_bytes"] * 2 == whole["fp32_tensor_bytes"]
    assert half["bf16_live_bytes"] == whole["bf16_live_bytes"] * 2
    assert half["delta_vs_whole_bytes"] == rows["half"]["delta_bytes"] == 0
    assert rows["half"]["delta_ms"] > 0
    assert rows["smaller"]["loss_storage"]["delta_vs_whole_bytes"] < 0
    assert "loss_chunk_bound" not in costs.study.layout_bounds(
        dict(args, cross_entropy_loss_fusion=True, chunked_cross_entropy=False)
    )


def test_original_gtp_measurement_replays_without_trusting_its_hints(rt, call, monkeypatch):
    from flagscale_agent.react.training import measurement_compat

    launch(call, "original", arg_log(inputs()))
    automatic = costs.study.automatic

    def legacy(tables):
        hint = automatic(tables)
        del hint["row_bounds"]
        hint["scope"] = "ETP/EGTP traffic only, fixed EP, balanced routing. Verify implementation."
        return hint

    with monkeypatch.context() as ctx:
        ctx.setitem(measurements.PARSER_VERSIONS, "measurements", measurement_compat._ORIGINAL)
        ctx.setattr(costs.study, "automatic", legacy)
        ref = call(
            "measure",
            "training",
            experiment="original",
            endpoint="a",
            adapter="megatron",
            total=1,
            window=[1, 1],
        )["ref"]
    stored = rt.store.lookup(ref)["data"]
    assert measurements.Replay(rt.store).verify(ref)[0] == stored
    assert "row_bounds" in call("measure", "bounds", observed=ref)["layout"]
    for component in ("measurements", "observations"):
        with monkeypatch.context() as ctx:
            ctx.setitem(measurements.PARSER_VERSIONS, component, "unreviewed-version")
            with pytest.raises(ValueError, match="evidence or parser changed"):
                measurements.Replay(rt.store).verify(ref)
    describe = rt.store.describe
    for change in (dict(mean_rows=1), dict(scope="unknown"), dict(row_bounds={})):
        with monkeypatch.context() as ctx:

            def altered(key, change=change):
                record = describe(key)
                if key == ref:
                    record["data"]["evidence"]["gtp_bounds"].update(change)
                return record

            ctx.setattr(rt.store, "describe", altered)
            with pytest.raises(ValueError, match="evidence or parser changed"):
                measurements.Replay(rt.store).verify(ref)


def test_only_audited_replay_hooks_are_compatible():
    from flagscale_agent.react.training import measurement_compat as compat

    current = dict(parser=measurements.PARSER_VERSIONS.copy(), value=9, evidence={})
    for historical in (compat._ORIGINAL, compat._HINT_REPLAY):
        stamp = dict(current["parser"], measurements=historical)
        original = dict(current, parser=stamp)
        assert compat.replay_format(current, original) == original
        assert compat.replay_format(current, dict(original, value=8)) == original
        unknown = dict(current, parser=dict(stamp, measurements="unknown"))
        assert compat.replay_format(current, unknown) == current
        assert compat.replay_format(unknown, original) == unknown
    assert current["parser"]["measurements"] == compat._CURRENT


def test_gtp_before_design_and_cost_before_submission(rt, call):
    launch(call, "first", arg_log(inputs()))
    m = call(
        "measure",
        "training",
        experiment="first",
        endpoint="a",
        adapter="megatron",
        total=1,
        window=[1, 1],
    )
    ref = m["ref"]
    hint = m["research"]["conditions"]
    assert hint["mean_rows"] == 1024
    assert 0.49 < hint["min_Bw_over_Bx_exclusive"]["etp2_egtp2"] < 0.51
    record = rt.store.describe(ref)
    before = rt.store.heads("main")
    worker = focus._details(ref, record["data"])
    lead = runtime.preview(record)[3]
    assert worker["gtp_bounds"] == lead["gtp_bounds"] == hint
    assert lead["read_only_query"]["action"] == "verify"
    query = m["research"]["bounds_query"]
    assert worker["bounds_query"] == lead["bounds_query"] == query
    assert worker["compare_inputs"] == lead["compare_inputs"]
    assert query == dict(tool="measure", action="bounds", observed=ref)
    assert call(**query)["layout"]["current"]["mean_rows"] == hint["mean_rows"]
    assert rt.store.heads("main") == before
    spec = dict(tflops=200, weight_gbps=50, activation_gbps=200)
    result = call("measure", "bounds", observed=ref, model={"rates": spec}, id="why")
    assert result["layout"]["min_traffic_time_etp"] == [4]
    assert result["layout"]["hypothetical"][1]["one_ag_min_mbs"] == 4
    assert rt.store.lookup(result["ref"])["links"]["input"] == [ref]
    point = call(
        "research",
        "point",
        id="traffic",
        data=dict(title="communication pressure", cost_request=dict(observed=ref, rates=spec)),
    )
    assert point["cost_study"]["layout"] == result["layout"]
    variants = {
        "original": {},
        "mb2": {"args": {"micro_batch_size": 2}},
        "checkpoint": {
            "args": {
                "micro_batch_size": 2,
                "recompute_granularity": "selective",
                "recompute_modules": ["moe_act"],
            }
        },
        "drift": {"args": {"global_batch_size": 64}},
    }
    request = dict(hardware=HW, variants=variants, capacity_bytes=1)
    answer = call(
        "measure", "cost", observed=ref, model=request, id="pressure", sources=[point["ref"]]
    )
    rows = answer["rows"]
    assert rows["mb2"]["peak_bytes"] - rows["checkpoint"]["peak_bytes"] == 1.25 * GIB
    screen = answer["screen"]
    assert set(screen["not_comparable"]) == {"drift"}
    assert screen["by_step_ms"] == sorted(rows, key=lambda key: rows[key]["step_ms"])
    assert set(screen["over_estimated_capacity"]) == set(rows)
    candidate = call(
        "research",
        "candidate",
        id="replay",
        data=dict(
            title="more work per microbatch",
            changes="test activation savings",
            points=[point["ref"]],
            cost_request=dict(observed=ref, **request),
        ),
    )
    assert candidate["cost_study"]["screen"] == screen
    saved = rt.store.lookup(candidate["ref"])
    assert ref in saved["links"]["input"]
    assert saved["data"]["cost_study"]["order"][0] == "original"
    assert focus._details(candidate["ref"], saved["data"])["formula_estimate"]["observed"] == ref
    assert not any(k["ref"].startswith("prediction/") for k in rt.store.heads("main"))
    call("measure", "cost", observed=ref, model=dict(request, args=inputs()), error="intact")
    call("measure", "bounds", observed=ref, log="new.log", error="not both")
    call(
        "measure",
        "cost",
        observed=ref,
        model=dict(request, variants={"a": variants["mb2"]}),
        error="unchanged",
    )
    path = Path("search/runs/first/a/output.log")
    path.write_text(path.read_text() + "tamper\n")
    call("measure", "bounds", observed=ref, error="changed")


def test_formula_errors_explain_nested_layouts_without_choosing_one():
    with pytest.raises(ValueError) as error:
        costs.study.solve({"resident_ep16": {"layouts": {}}})
    assert "queries.expert_storage.layouts" in str(error.value)
    assert "min_mbs_for_rows" in str(error.value)
    with pytest.raises(ValueError) as error:
        costs.study.solve({"expert_storage": {"experts": 256}})
    for key in ("expert_ranks", "layouts", "weight_bytes", "etp"):
        assert key in str(error.value)


def test_memory_input_hint_distinguishes_boolean_null_and_absent_fields():
    fs = costs.model.fs
    args = dict(qk_layernorm_hidden_dim=None, sequence_parallel=1, mtp_num_layers=None)
    with pytest.raises(ValueError) as error:
        fs._arguments(args)
    message = str(error.value)
    assert "qk_layernorm_hidden_dim expects bool" in message
    assert "sequence_parallel expects bool" in message
    assert "multi_latent_attention" in message
    assert "mtp_num_layers" not in message
    assert args == dict(qk_layernorm_hidden_dim=None, sequence_parallel=1, mtp_num_layers=None)
    config, _ = fs._arguments(dict(global_batch_size=1, data_parallel_size=1, micro_batch_size=1))
    with pytest.raises(ValueError) as error:
        _ = config.multi_latent_attention
    assert "mtp_num_layers" in str(error.value)
    assert "qk_layernorm_hidden_dim" in str(error.value)
    assert "global_batch_size" not in str(error.value)


def test_solver_does_not_need_config_or_write_ledger(rt, call):
    result = call(
        "measure",
        "bounds",
        model={
            "queries": {
                "min_overlap_rows": dict(shards=2, flops_per_s=200e12, bytes_per_s=50e9),
                "max_overlap_shards": dict(rows=2048, flops_per_s=100e12, bytes_per_s=100e9),
                "min_shards_for_memory": dict(rows=10, row_bytes=20, budget_bytes=19),
            }
        },
    )
    assert result["solutions"] == dict(
        min_overlap_rows=2000, max_overlap_shards="unbounded", min_shards_for_memory=None
    )
    call("measure", "bounds", model={"queries": {"__dict__": {}}}, error="expected a GTP")
    assert not rt.store.heads("main")


def test_named_solver_cases_keep_independent_results_and_rejected_conditions(rt, call):
    rates = dict(flops_per_s=400e12, bytes_per_s=100e9)
    cases = {
        "two": dict(shards=2, **rates),
        "one": dict(shards=1, **rates),
        "fast": dict(shards=2, **dict(rates, bytes_per_s=200e9)),
    }
    queries = {
        "min_overlap_rows": dict(cases=cases),
        "min_shards_for_memory": {
            "cases": {"impossible": dict(rows=10, row_bytes=20, budget_bytes=19)}
        },
        "max_overlap_shards": {
            "cases": {"fast": dict(rows=2048, flops_per_s=100e12, bytes_per_s=100e9)}
        },
    }
    res = call("measure", "bounds", model={"queries": queries}, id="multiple-rates")
    answers = res["solutions"]
    assert answers["min_overlap_rows"]["cases"] == {"two": 2000, "fast": 1000}
    assert "no all-gather" in answers["min_overlap_rows"]["errors"]["one"]
    assert answers["min_shards_for_memory"] == {"cases": {"impossible": None}}
    assert answers["max_overlap_shards"] == {"cases": {"fast": "unbounded"}}
    row = rt.store.lookup(res["ref"])["data"]
    assert row["cost_study"]["inputs"]["queries"] == queries
    assert focus.study_brief(row)["solutions"] == answers


@pytest.mark.parametrize(
    "bad",
    [
        {"cases": {}},
        {"cases": []},
        {"cases": {"": {}}},
        {"cases": {"no-rate": {"shards": 2}}},
        {"cases": {"other": {}}, "flops_per_s": 200e12},
    ],
)
def test_reject_malformed_or_unusable_solver_batches_without_a_record(rt, call, bad):
    call(
        "measure",
        "bounds",
        model={"queries": {"min_overlap_rows": bad}},
        id="rejected",
        error="cases",
    )
    assert not rt.store.heads("main")


def test_mixed_storage_and_overlap_survive_the_same_research_handoff():
    rates = dict(flops_per_s=400e12, bytes_per_s=100e9)
    partitions = [(16, 1), (8, 1), (8, 2), (4, 1), (4, 2), (2, 1)]
    query = dict(
        expert_storage=dict(
            experts=256,
            hidden=2048,
            intermediate=512,
            swiglu=True,
            local_layers=40,
            expert_ranks=16,
            weight_bytes=2,
            budget_bytes=64 * GIB,
            layouts={f"ep{p}_etp{t}": dict(ep=p, etp=t) for p, t in partitions},
        ),
        min_overlap_rows=dict(
            cases={
                "min_overlap_rows_ep16": dict(shards=2, **rates),
                "min_overlap_rows_ep8etp2": dict(shards=1, **rates),
            }
        ),
    )
    answers = costs.study.solve(query)
    brief = focus.study_brief({"cost_study": {"result": {"solutions": answers}}})
    assert brief["solutions"]["min_overlap_rows"] == answers["min_overlap_rows"]
    table = brief["expert_storage_table"]
    assert len(table["rows"]) == len(partitions)
    for label, row in table["rows"].items():
        assert row == [answers["expert_storage"]["rows"][label][k] for k in table["columns"]]


def test_rate_change_switches_conditional_split_without_choosing_a_job():
    for bw, which in [(50, 4), (200, 2), (500, 1)]:
        b = costs.study.layout_bounds(inputs(), activation_gbps=200, weight_gbps=bw)
        assert b["min_traffic_time_etp"] == [which]
    assert not costs.study.layout_bounds(inputs("base6_f"))["hypothetical"]
    with pytest.raises(ValueError):
        costs.study.layout_bounds(inputs(), tflops=0)


def test_check_inputs_compares_explicit_variant_without_defaulting_or_inferring_effects():
    request = dict(
        args=dict(ffn_hidden_size=512, moe_grouped_gemm=False, recompute_granularity=None),
        variants=dict(
            base={},
            fast=dict(args=dict(moe_grouped_gemm=True), options=dict(loss_chunk_size=4096)),
        ),
    )
    printed = dict(
        ffn_hidden_size=5440, moe_grouped_gemm=False, hidden_dropout=0.0, unrelated="private"
    )
    answer = costs.study.check_inputs(request, "fast", printed)
    assert answer["compared"] == 2
    assert answer["differences"] == {
        "ffn_hidden_size": {"expected": 512, "printed": 5440},
        "moe_grouped_gemm": {"expected": True, "printed": False},
    }
    assert answer["workload_differences"] == ["ffn_hidden_size"]
    assert answer["not_printed"] == ["recompute_granularity"]
    assert answer["not_specified"] == ["hidden_dropout"]
    assert answer["unchecked_options"] == ["loss_chunk_size"]
    assert "private" not in str(answer)
    base = costs.study.check_inputs(request, "base", printed)
    assert set(base["differences"]) == {"ffn_hidden_size"}
    assert not base["unchecked_options"]
    with pytest.raises(ValueError, match="exact variant"):
        costs.study.check_inputs(request, "other", printed)
    with pytest.raises(ValueError, match="resolved variant"):
        costs.study.check_inputs(dict(variants=dict(v=dict(experiment="x"))), "v", printed)


def test_cost_inputs_distinguishes_registered_study_from_unversioned_or_late_input(rt, call):
    args = dict(inputs(), moe_grouped_gemm=True)
    req = dict(
        hardware=HW,
        args=args,
        variants={"before": {}, "off": {"args": {"moe_grouped_gemm": False}}},
    )
    prior = call("measure", "cost", model=req, id="estimate")["ref"]
    launch(call, "trial", arg_log(dict(args, moe_grouped_gemm=False)))
    later = call("measure", "cost", model=req, id="after")["ref"]
    path = Path("study.json")
    path.write_text(json.dumps(req))
    heads = rt.store.heads("main")

    def check(**kwargs):
        return call("measure", "cost_inputs", experiment="trial", **kwargs)

    result = check(variant="before", reference=prior)
    assert result["source"]["reference"] == prior
    assert result["source"]["recorded_before_attempt"]
    assert not result["source"]["direct_attempt_input"]
    assert result["printed_basis"]["settled"] == "settled/trial@1"
    assert result["differences"] == {"moe_grouped_gemm": {"expected": True, "printed": False}}
    assert not check(variant="off", reference=later)["source"]["recorded_before_attempt"]
    assert not check(variant="off", reference=prior)["differences"]
    direct = check(variant="before", input="study.json")
    assert direct["source"] == dict(
        input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), registered=False
    )
    assert direct["differences"] == result["differences"]
    assert check(variant="before", model=req)["source"] == dict(inline=True, registered=False)
    check(variant="bad", reference=prior, error="no computed row")
    check(variant="off", reference="evidence/estimate", error="exact version")
    check(variant="off", reference="attempt/trial@1", error="no registered cost")
    check(variant="off", reference=prior, model=req, error="exactly one")
    check(variant="off", id="fake", model=req, error="read-only")
    assert rt.store.heads("main") == heads
    (rt.store.root / "search/runs/trial/a/output.log").write_text("changed")
    check(variant="before", reference=prior, error="changed")


def test_cost_request_file_keeps_original_version_after_agent_reuses_path(rt, call):
    path = Path("study.json")
    query = dict(min_shards_for_memory=dict(rows=10, row_bytes=20, budget_bytes=40))
    path.write_text(json.dumps(dict(queries=query)))
    question = call(
        "research",
        "question",
        id="limit",
        data=dict(question="Which shard counts fit?", cost_request=dict(input=path.name)),
    )
    assert question["cost_study"]["solutions"] == {"min_shards_for_memory": 5}
    assert (
        rt.store.lookup(question["ref"])["data"]["cost_study"]["input_sha256"]
        == hashlib.sha256(path.read_bytes()).hexdigest()
    )
    spec = dict(
        args=inputs(),
        hardware=HW,
        variants={"start": {}, "alt": {"args": {"moe_grouped_gemm": True}}},
    )
    path.write_text(json.dumps(spec))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    evidence = call("measure", "cost", input=path.name, id="screen")
    candidate = call(
        "research",
        "candidate",
        id="trial",
        data=dict(
            title="Keep original screen", changes="grouping", cost_request=dict(input=path.name)
        ),
    )
    assert candidate["cost_study"]["rows"] == evidence["rows"]
    path.write_text("{}")
    launch(
        call,
        "printed",
        arg_log(dict(inputs(), moe_grouped_gemm=False)),
        sources=[evidence["ref"]],
    )
    for ref in (candidate["ref"], evidence["ref"]):
        check = call("measure", "cost_inputs", reference=ref, experiment="printed", variant="alt")
        assert (
            check["source"]["input_sha256"] == digest and check["source"]["recorded_before_attempt"]
        )
        assert check["source"]["direct_attempt_input"] == (ref == evidence["ref"])
        assert "Indirect" in check["source"]["link_scope"]
        assert check["differences"]["moe_grouped_gemm"] == {"expected": True, "printed": False}
        assert rt.store.lookup(ref)["data"]["cost_study"]["order"] == ["start", "alt"]
    call(
        "research",
        "candidate",
        id="bad",
        data=dict(
            title="Ambiguous", changes="grouping", cost_request=dict(input=path.name, **spec)
        ),
        error="or inline settings",
    )
    assert not rt.store.history("candidate/bad")


def test_cost_table_cites_exact_rows_without_repricing_or_rewriting(rt, call, monkeypatch):
    name = "b|plan\n[link](fake)"
    req = dict(
        hardware=HW,
        args=inputs(),
        capacity_bytes=80_000_000_000,
        variants={
            "z": {},
            name: {"args": {"micro_batch_size": 2}},
            "a": {"args": {"global_batch_size": 64}},
        },
    )
    old = call("measure", "cost", model=req, id="study")
    current = call("measure", "cost", model=dict(req, variants={"new": {}}), id="study", expected=1)
    before = rt.store.heads("main")
    monkeypatch.setattr(costs, "evaluate", lambda *args, **kw: pytest.fail("unexpected recompute"))
    ref = old["ref"]
    table = call("measure", "cost_table", reference=ref)
    assert table["reference"] == ref and table["current"] == current["ref"]
    text = table["markdown"]
    assert ref in text and current["ref"] in text and "历史版本" in text
    assert "80000000000 B" in text and "不可比" in text
    assert text.index("| z |") < text.index("b&#124;plan") < text.index("| a |")
    assert "[link]" not in text and "plan\n" not in text
    row = old["rows"][name]
    peak = row["peak_bytes"]
    expected = (
        f"| {row['step_ms']:.3f} | {peak} | {peak / 1e9:.3f} | {peak / GIB:.3f} | "
        f"{80_000_000_000 - peak} |"
    )
    assert expected in text
    partial = call("measure", "cost_table", reference=ref, variant=name)["markdown"]
    assert expected in partial and "| z |" not in partial and "| a |" not in partial
    call("measure", "cost_table", reference=ref, variant="new", error="not in")
    call("measure", "cost_table", reference=ref, id="extra", error="read-only")
    call("measure", "cost_table", reference="evidence/study", error="exact version")
    assert rt.store.heads("main") == before


def test_cost_sensitivity_uses_exact_version_and_original_variant_order(rt, call):
    path = Path("plans.json")
    request = dict(
        args=inputs(),
        hardware=HW,
        capacity_bytes=80 * GIB,
        variants={
            "z": {},
            "a": {"args": {"micro_batch_size": 2}},
            "m": {"options": {"bf16_rs": True}},
            "incompatible": {"args": {"global_batch_size": 64}},
        },
    )
    path.write_text(json.dumps(request))
    original = call("measure", "cost", input=path.name, id="study")
    path.write_text("{}")
    ref = original["ref"]
    call("measure", "cost", id="study", expected=1, model=dict(request, variants={"other": {}}))
    before = rt.store.heads("main")
    slow = call("measure", "cost", reference=ref, model={"hardware": {"inter_gbps": 12.5}})
    assert rt.store.heads("main") == before
    manual = call("measure", "cost", model=dict(request, hardware=dict(HW, inter_gbps=12.5)))
    assert slow["rows"] == manual["rows"] and slow["screen"] == manual["screen"]
    assert slow["reference"] == "z" and list(slow["rows"]) == ["z", "a", "m"]
    assert "incompatible" in slow["screen"]["not_comparable"]
    assert slow["sensitivity"]["previous_by_step_ms"] == original["screen"]["by_step_ms"]
    assert slow["sensitivity"]["previous_hardware"] == HW
    assert slow["sensitivity"]["source"] == ref
    low = call("measure", "cost", reference=ref, model={"capacity_bytes": 1}, id="small")
    assert set(low["screen"]["over_estimated_capacity"]) == set(original["rows"])
    registered = rt.store.lookup(low["ref"])
    assert registered["links"]["input"] == [ref]
    brief = focus.study_brief(registered["data"])
    assert brief["frozen_inputs_from"] == ref and not brief["logs_reverified"]
    assert ref in call("measure", "cost_table", reference=low["ref"])["markdown"]
    study = registered["data"]["cost_study"]
    assert "input_sha256" not in study and study["order"] == list(request["variants"])
    assert study["inputs"] == dict(request, capacity_bytes=1)
    restored = call("measure", "cost", reference=low["ref"], model={"capacity_bytes": 80 * GIB})
    assert restored["rows"] == original["rows"]
    assert restored["sensitivity"]["previous_capacity_bytes"] == 1


def test_cost_sensitivity_rejects_mixed_sources_or_formula_drift(rt, call, monkeypatch):
    req = dict(args=inputs(), hardware=HW, variants={"control": {}})
    ref = call("measure", "cost", model=req, id="fixed")["ref"]
    before = rt.store.heads("main")
    for field in ("log", "input", "experiment", "observed", "use_printed_base"):
        call("measure", "cost", reference=ref, **{field: "other"}, error="no new input sources")
    for change in (req, {"variants": {}}, {"hardware": []}, {"capacity_bytes": None}):
        call("measure", "cost", reference=ref, model=change, error="only model.hardware")
    call("measure", "cost", reference="evidence/fixed", error="exact version")
    with monkeypatch.context() as patch:
        patch.setitem(costs.VERSIONS, "cost_model", "other")
        call("measure", "cost", reference=ref, id="bad", error="formula or environment")
    with monkeypatch.context() as patch:
        original = costs.study.screen
        patch.setattr(
            costs.study, "screen", lambda *a, **kw: dict(original(*a, **kw), formula="other")
        )
        call("measure", "cost", reference=ref, id="bad", error="memory formula changed")
    with monkeypatch.context() as patch:
        patch.setenv(
            "NVTE_FLASH_ATTN", "0" if costs._formula_env()["NVTE_FLASH_ATTN"] == "1" else "1"
        )
        call("measure", "cost", reference=ref, id="bad", error="formula or environment")
    assert rt.store.heads("main") == before


def test_rescreen_on_verified_inputs_requires_opt_in_and_retains_overrides(rt, call):
    original = dict(inputs(), moe_grouped_gemm=True)
    actual = dict(original, moe_grouped_gemm=False, ffn_hidden_size=5440)
    original["ffn_hidden_size"] = 512
    variants = {"control": {}, "grouped": {"args": {"moe_grouped_gemm": True}}}
    request = dict(hardware=HW, args=original, variants=variants)
    path = Path("options.json")
    path.write_text(json.dumps(request))
    launch(call, "printed", arg_log(actual))
    source = dict(experiment="printed", input=path.name)
    call("measure", "cost", **source, error="keep experiment inputs intact")
    call("measure", "cost", input=path.name, use_printed_base=True, error="explicit settled")
    call("measure", "bounds", **source, use_printed_base=True, error="only available")
    answer = call("measure", "cost", **source, use_printed_base=True, id="again")
    manual = call(
        "measure", "cost", experiment="printed", model=dict(hardware=HW, variants=variants)
    )
    assert answer["rows"] == manual["rows"]
    assert answer["base_check"]["workload_differences"] == ["ffn_hidden_size"]
    assert answer["base_check"]["variant"] == "control"
    assert answer["base_check"]["differences"]["moe_grouped_gemm"]["printed"] is False
    saved = rt.store.lookup(answer["ref"])["data"]
    assert saved["cost_study"]["inputs"]["args"]["ffn_hidden_size"] == 5440
    assert saved["cost_study"]["inputs"]["variants"] == variants
    assert focus.study_brief(saved)["base_check"]["replaced_with_printed"]
    assert json.loads(path.read_bytes()) == request
    trial = call(
        "research",
        "candidate",
        id="reuse",
        data=dict(
            title="Replay", changes="grouped", cost_request=dict(source, use_printed_base=True)
        ),
    )
    assert trial["cost_study"]["base_check"] == answer["base_check"]
    bad = dict(request, variants={"changed": {"args": {"moe_grouped_gemm": True}}})
    call(
        "measure", "cost", experiment="printed", model=bad, use_printed_base=True, error="unchanged"
    )


def test_unsupported_layout_stays_measurable(rt, call):
    launch(call, "pipeline", arg_log(dict(inputs(), pipeline_model_parallel_size=2)))
    m = call(
        "measure",
        "training",
        experiment="pipeline",
        endpoint="a",
        adapter="megatron",
        total=1,
        window=[1, 1],
    )
    assert m["value"] == 8240 and "unavailable" in m["research"]["conditions"]
    assert set(m["research"]) == {"conditions", "basis"}
    assert "bounds_query" not in focus._details(m["ref"], m)
    call("measure", "bounds", observed=m["ref"], error="PP=CP=1")
    query = dict(min_shards_for_memory=dict(rows=10, row_bytes=20, budget_bytes=40))
    response = call("measure", "bounds", observed=m["ref"], model=dict(queries=query), id="stage")
    assert response["solutions"] == {"min_shards_for_memory": 5}
    assert "layout" not in response and "PP=CP=1" in response["layout_unavailable"]["reason"]
    assert m["ref"] in rt.store.lookup(response["ref"])["links"]["input"]


def test_stage_query_keeps_actual_receipt_without_inventing_layout_bounds(rt, call):
    launch(call, "pipeline", arg_log(dict(inputs(), pipeline_model_parallel_size=2)))
    query = dict(
        expert_storage=dict(
            hidden=2048,
            intermediate=512,
            experts=256,
            swiglu=True,
            local_layers=20,
            expert_ranks=8,
            weight_bytes=2,
            grad_bytes=4,
            optimizer_bytes_per_param=12,
            distributed_optimizer=True,
            layouts={"example": dict(ep=4, etp=2)},
        )
    )
    alone = call("measure", "bounds", model=dict(queries=query))
    record = call(
        "research",
        "question",
        id="stage",
        data=dict(
            question="What if this stage has 20 expert layers?",
            cost_request=dict(experiment="pipeline", queries=query),
        ),
    )
    answer = record["cost_study"]
    assert "layout" not in answer and answer["solutions"] == alone["solutions"]
    assert answer["solutions"]["expert_storage"]["rows"]["example"]["subtotal_bytes"] == 33.75 * GIB
    version = rt.store.lookup(record["ref"])
    assert set(version["links"]["input"]) == {"attempt/pipeline@1", "settled/pipeline@1"}
    study = version["data"]["cost_study"]
    assert study["inputs"]["args"]["pipeline_model_parallel_size"] == 2
    assert study["inputs"]["queries"] == query
    brief = focus.study_brief(version["data"])
    assert "PP=CP=1" in brief["layout_unavailable"]["reason"]
    assert brief["expert_storage_only"]["example"]["subtotal_bytes"] == 33.75 * GIB
    assert "mean_rows" not in brief
    assert brief["printed_basis"]["settled"] == "settled/pipeline@1"
    _, replay = costs.evaluate(rt, "bounds", dict(queries=query), experiment="pipeline")
    assert replay == study["result"]
    call("measure", "bounds", experiment="pipeline", model=dict(queries={}), error="nonempty map")
    invalid = dict(inputs(), pipeline_model_parallel_size=2, bf16="True")
    call("measure", "bounds", model=dict(args=invalid, queries=query), error="must be boolean")


def test_etp_one_rows_have_independent_inverse_bounds(call):
    # These are arithmetic targets for the fixture, not throughput recommendations.
    model = dict(args=inputs("base6_f"), target_rows=4097)
    answer = call("measure", "bounds", model=model)["layout"]
    assert answer["current"]["etp"] == 1 and answer["hypothetical"] == []
    bounds = answer["row_bounds"]
    assert bounds["min_mbs_at_fixed_ep"] == 2 and bounds["rows_at_max_mbs"] == 8192
    assert bounds["min_ep_at_fixed_mbs"] is None and bounds["rows_at_max_ep"] == 4096
    model["target_rows"] = 2048
    b = call("measure", "bounds", model=model)["layout"]["row_bounds"]
    assert (b["min_mbs_at_fixed_ep"], b["min_ep_at_fixed_mbs"]) == (1, 8)
    call("measure", "bounds", model={"target_rows": 20}, error="need layout")
    x = costs.study.layout_bounds(inputs(), activation_gbps=200, weight_gbps=50)
    assert [r["traffic_min_mbs"] for r in x["hypothetical"]] == [4, 2]


def test_file_input_screen_and_single_pass_pricing(call, monkeypatch):
    import json

    calls = []
    original = costs.model.estimate

    def count(*args, **kwargs):
        calls.append(args[0]["micro_batch_size"])
        return original(*args, **kwargs)

    monkeypatch.setattr(costs.model, "estimate", count)
    request = dict(
        args=inputs(),
        hardware=HW,
        variants={
            "z": {},
            "a": {"args": {"micro_batch_size": 2}},
            "drift": {"args": {"seq_length": 64}},
        },
    )
    Path("options.json").write_text(json.dumps(request))
    result = call("measure", "cost", input="options.json")
    assert calls == [1, 2] and result["reference"] == "z"
    assert "drift" in result["screen"]["not_comparable"]
    for row in result["rows"].values():
        assert sum(row["delta_time_ms"].values()) == pytest.approx(row["delta_ms"])
    result = call("measure", "cost", model=dict(request, capacity_bytes=80 * GIB))
    assert result["rows"]["a"]["headroom_bytes"] == 80 * GIB - result["rows"]["a"]["peak_bytes"]


def test_staged_study_is_self_contained(call):
    import subprocess
    import sys

    artifacts = call("research", "stage", modules=["cost_study"], directory="search")
    assert {Path(f).name for f in artifacts["artifacts"]} == {
        "cost_study.py",
        "cost_model.py",
        "gtp.py",
        "flagscale_memory.py",
    }
    script = """import runpy
solve = runpy.run_path("cost_study.py")["solve"]
print(solve(dict(min_shards_for_memory=dict(rows=10, row_bytes=20, budget_bytes=40)))["min_shards_for_memory"])"""
    assert (
        subprocess.check_output(
            [sys.executable, "-I", "-c", script], cwd=artifacts["directory"]
        ).strip()
        == b"5"
    )


def test_researcher_to_coordinator_study_keeps_answers_in_context(rt, call, monkeypatch):
    """The real ledger sorts keys. Slicing raw JSON used to lose the inverse answer."""
    import json
    from types import SimpleNamespace

    from flagscale_agent.react.tools import ToolRegistry
    from flagscale_agent.react.training.profile import training_tools

    launch(call, "measured", arg_log(inputs()))
    measurement = call(
        "measure",
        "training",
        experiment="measured",
        endpoint="a",
        adapter="megatron",
        total=1,
        window=[1, 1],
    )
    ref = measurement["ref"]
    c = SimpleNamespace(
        id="analyst",
        constraints=dict(role="researcher", investigation="traffic", sources=[ref]),
        goal="explain expert shape",
    )
    for key, value in rt.child_env(c).items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("FLAGSCALE_TASK_ID", c.id)
    worker = runtime.TrainingRuntime(rt.store.root / c.id)
    registry = training_tools(ToolRegistry(), worker)
    rates = dict(activation_gbps=200, weight_gbps=50)
    request = registry.execute(
        "measure",
        action="bounds",
        id="before",
        observed=ref,
        model=dict(target_rows=2048, rates=rates),
    )
    assert not request.startswith("ERROR"), request
    before = json.loads(request)["ref"]
    variants = {
        "z": {},
        "a": dict(args=dict(micro_batch_size=2)),
        "drift": dict(args=dict(seq_length=32)),
    }
    reply = registry.execute(
        "measure",
        action="cost",
        id="after",
        observed=ref,
        sources=[before],
        model=dict(variants=variants, hardware=HW),
    )
    assert not reply.startswith("ERROR"), reply
    after = json.loads(reply)["ref"]
    messages = []
    rt.deliver(messages)
    updates = {
        x[0]: x[3]
        for msg in messages
        if msg.get("_training_event")
        for x in json.loads(msg["content"].split("\n", 1)[1]).get("new", [])
    }
    direction = updates[before]["formula_estimate"]
    assert direction["row_bounds"]["min_mbs_at_fixed_ep"] == 2
    assert direction["min_traffic_time_etp"] == [4] and direction["rates"] == rates
    comparison = updates[after]["formula_estimate"]
    assert comparison["hardware"] == HW
    assert comparison["reference"] == "z" and comparison["not_comparable"] == ["drift"]
    assert comparison["vs_reference"]["a"]["delta_ms"] < 0
    for source in (before, after):
        saved = rt.store.lookup(source)
        assert saved["author"] == c.id
        handoff = focus._details(source, saved["data"])
        assert handoff["formula_estimate"] == updates[source]["formula_estimate"]
        assert handoff["read_only_query"]["ref"] == source
    assert before in rt.store.lookup(after)["links"]["input"]


def test_cost_handoff_preserves_offsets_and_communication_without_netting():
    changes = {"tp": 11, "dispatch": -9, "dp": -3, "etp": 1, "experts": 6, "routing": -6}
    rows = {
        "base": dict(delta_ms=0, delta_bytes=0, delta_time_ms={}),
        "trial": dict(delta_ms=0, delta_bytes=-128, delta_time_ms=changes),
    }
    result = dict(reference="base", rows=rows, screen=dict(by_step_ms=list(rows)))
    study = dict(cost_study=dict(result=result))
    brief = focus.study_brief(study)
    assert brief["vs_reference"]["trial"] == {"delta_ms": 0, "delta_bytes": -128}
    assert brief["signed_delta_ms"] == {
        "trial": dict(comm_added=12, comm_saved=-12, other_added=6, other_saved=-6)
    }
    tie = dict(gbps=5.75, candidate_faster="above")
    rows["trial"]["inter_break_even"] = dict(tie, delta_link_bytes=512)
    result["screen"]["capacity_bytes"] = 80 * GIB
    assert focus.study_brief(study)["capacity_bytes"] == 80 * GIB
    assert focus.study_brief(study)["inter_break_even"] == {"trial": tie}
    changes["tp"] = None
    assert "signed_delta_ms" not in focus.study_brief(study)
    changes["tp"] = 1
    rows["trial"]["delta_bytes"] = 10**670
    short = focus.study_brief(study)
    assert {"signed_delta_ms", "vs_reference", "inter_break_even"} <= set(short["omitted"])


def test_comparison_table_keeps_ranking_with_labels_and_exact_costs():
    names = [f"candidate_layout_{n:02d}" for n in range(9)]
    rows = {
        label: dict(
            step_ms=1500.12345 + i // 2,
            peak_bytes=100000000001 - i,
            delta_ms=i // 2,
            delta_bytes=-i,
            time_ms=dict(tp=1.25, etp=i, dispatch=2, dp=3, experts=4),
        )
        for i, label in enumerate(names)
    }
    del rows[names[1]]["time_ms"]["dp"]
    screen = dict(
        by_step_ms=names,
        time_memory_frontier=names[:2],
        over_estimated_capacity=names[:3],
        not_comparable={"skip": "workload"},
    )
    result = dict(reference=names[0], rows=dict(reversed(list(rows.items()))), screen=screen)
    data = dict(cost_study=dict(result=result))
    details = focus._details("evidence/sweep@1", data)
    brief = details["formula_estimate"]
    assert "vs_reference" in brief["omitted"]
    assert "by_step_ms" not in brief
    assert brief["over_estimated_capacity"] == names[:3]
    assert brief["not_comparable"] == ["skip"]
    assert brief["time_memory_frontier"] == names[:2]
    assert details["read_only_query"]["ref"] == "evidence/sweep@1"
    table = brief["ordered_tradeoffs"]
    assert table["columns"] == ["variant", "step_ms", "serial_comm_ms", "peak_bytes"]
    assert table["rows"] == [
        [name, rows[name]["step_ms"], None if i == 1 else 6.25 + i, rows[name]["peak_bytes"]]
        for i, name in enumerate(names)
    ]
    screen["by_step_ms"] = names[:-1]
    assert "ordered_tradeoffs" not in focus.study_brief(data)
    screen["by_step_ms"] = names
    rows[names[0]]["peak_bytes"] = None
    assert "ordered_tradeoffs" not in focus.study_brief(data)


def test_long_comparisons_do_not_clip_labels_or_drop_warning():
    names = ["variant" * 100 + "a", "variant" * 100 + "b"]
    details = focus._details(
        "evidence/check@1",
        dict(
            cost_study=dict(
                result=dict(
                    reference="ref",
                    screen=dict(
                        by_step_ms=names, over_estimated_capacity=["ref"], not_comparable={}
                    ),
                )
            )
        ),
    )
    brief = details["formula_estimate"]
    assert "by_step_ms" not in brief and "by_step_ms" in brief["omitted"]
    assert brief["over_estimated_capacity"] == ["ref"]
    assert details["read_only_query"] == dict(tool="research", action="get", ref="evidence/check@1")


def test_preflight_expert_storage_needs_no_log_or_rates(rt, call):
    model = inputs()
    spec = dict(
        hidden=model["hidden_size"],
        intermediate=model["moe_ffn_hidden_size"],
        experts=model["num_experts"],
        swiglu=True,
        local_layers=model["num_layers"],
        expert_ranks=model["world_size"],
        weight_bytes=2,
        layouts=dict(
            L1=dict(ep=8, etp=1), L2=dict(ep=8, etp=2), L3=dict(ep=4, etp=4), L4=dict(ep=16, etp=1)
        ),
        budget_bytes=4 * GIB,
    )
    output = call("measure", "bounds", model={"queries": {"expert_storage": spec}}, id="resident")
    rows = output["solutions"]["expert_storage"]["rows"]
    assert rows["L1"]["experts_per_layer"] == rows["L2"]["experts_per_layer"] == 32
    assert rows["L1"]["expert_dp"] == 2 and rows["L2"]["expert_dp"] == 1
    assert rows["L1"]["min_etp_at_fixed_ep"] == 2
    basis = output["solutions"]["expert_storage"]["basis"]
    assert basis["components"] == ["weights"]
    assert basis["budget_bytes"] == 4 * GIB and basis["budget_GiB"] == 4
    assert not rows["L1"]["within_component_budget"]
    assert rows["L2"]["within_component_budget"]
    for name, split in spec["layouts"].items():
        expected = costs.model.gtp.expert(
            **split,
            experts=spec["experts"],
            hidden=spec["hidden"],
            intermediate=spec["intermediate"],
            tokens=8192,
            topk=8,
        )
        weight = expected["weight_bytes"] * spec["local_layers"]
        assert rows[name]["component_bytes"] == {"weights": weight}
        assert weight / GIB == (7.5 if name == "L1" else 3.75)
    state = rt.store.lookup(output["ref"])["data"]["cost_study"]
    assert state["inputs"]["queries"]["expert_storage"] == spec
    brief = focus.study_brief({"cost_study": state})["expert_storage_only"]
    assert brief["L2"]["subtotal_bytes"] == 3.75 * GIB
    assert brief["L2"]["subtotal_GiB"] == 3.75
    assert focus.study_brief({"cost_study": state})["expert_storage_basis"] == basis
    extra = dict(spec, grad_bytes=4, optimizer_bytes_per_param=12, distributed_optimizer=True)
    more = costs.model.gtp.expert_storage(**extra)["rows"]
    assert more["L1"]["component_bytes"]["optimizer"] == more["L2"]["component_bytes"]["optimizer"]
    assert more["L1"]["subtotal_bytes"] == 45 * GIB
    assert more["L1"]["min_etp_at_fixed_ep"] is None
    assert more["L2"]["subtotal_bytes"] == 33.75 * GIB
    tied = costs.model.gtp.expert_storage(**dict(extra, budget_bytes=45 * GIB))
    assert tied["rows"]["L1"]["within_component_budget"]
    under = costs.model.gtp.expert_storage(**dict(extra, budget_bytes=45 * GIB - 1))
    assert not under["rows"]["L1"]["within_component_budget"]
    assert under["rows"]["L1"]["budget_minus_subtotal_bytes"] == -1
    for bad in (dict(ep=8), dict(ep=8, etp=3), dict(ep=0, etp=2), dict(ep=True, etp=2)):
        with pytest.raises(ValueError):
            costs.model.gtp.expert_storage(**dict(spec, layouts={"bad": bad}))
    with pytest.raises(ValueError, match="distributed_optimizer"):
        costs.model.gtp.expert_storage(**spec, optimizer_bytes_per_param=12)


@pytest.mark.parametrize(
    "error", ["torch.OutOfMemoryError: CUDA out of memory.", "Cuda failure 2 'out of memory'"]
)
def test_failed_run_supplies_only_verified_printed_inputs(rt, call, error):
    import sys

    lease = dict(owner="test", devices=["d0", "d1"])
    call("experiment", "acquire", **lease)
    header = arg_log(inputs()).split("iteration 1/1")[0]
    log = header + "[rank4]: " + error
    jobs = {
        "a": {"argv": [sys.executable, "-c", f"print({log!r}); raise SystemExit(1)"]},
        "b": {
            "argv": [
                sys.executable,
                "-c",
                "print('WARNING:runtime:CUDA out of memory. Retry'); raise SystemExit(2)",
            ]
        },
    }
    call("experiment", "submit", id="broken", jobs=jobs, **lease)
    done = call("experiment", "wait", id="broken", seconds=15)
    call("experiment", "release", **lease)
    query = done["formula_inputs"]["read_only_query"]
    assert query == dict(tool="measure", action="bounds", experiment="broken")
    b = call(**query, id="what")
    storage = done["formula_inputs"]["conditions"]["routed_experts_per_rank"]
    assert storage == b["layout"]["routed_experts_per_rank"]
    assert storage["bf16_weights_bytes"] == 2 * storage["parameters"]
    assert storage["expert_dp"] == inputs()["world_size"] // (
        inputs()["expert_model_parallel_size"] * inputs()["expert_tensor_parallel_size"]
    )
    assert b["printed_basis"]["exit_codes"] == {"a": 1, "b": 2}
    assert b["layout"]["current"]["mean_rows"] == 1024
    if error.startswith("Cuda failure"):
        assert "nonzero_oom_rank_labels" not in b["printed_basis"]
        assert b["printed_basis"]["nonzero_cuda_oom_status"] == {
            "a": [{"rank": 4, "first_line": len(log.splitlines())}]
        }
    else:
        assert b["printed_basis"]["nonzero_oom_rank_labels"] == {"a": [4]}
    assert (
        focus.study_brief(rt.store.lookup(b["ref"])["data"])["printed_basis"] == b["printed_basis"]
    )
    spec = dict(
        experiment="broken",
        hardware=HW,
        variants={"original": {}, "larger": {"args": {"micro_batch_size": 2}}},
    )
    c = call(
        "research",
        "candidate",
        id="retry",
        data=dict(title="recheck", changes="mbs", cost_request=spec),
    )
    assert c["cost_study"]["printed_basis"] == b["printed_basis"]
    assert c["cost_study"]["screen"]["oom_vs_headroom_bytes"] == {"original": None}
    history = call("research", "decisions")["cost_history"]
    assert "bound_receipts" not in history
    for ref in (b["ref"], c["ref"]):
        assert history["recorded"][ref]["printed_basis"]["exit_codes"] == {"a": 1, "b": 2}
        assert set(rt.store.lookup(ref)["links"]["input"]) == {
            "attempt/broken@1",
            "settled/broken@1",
        }
    assert not [r for r in rt.store.heads("main") if r["ref"].startswith("measurement/")]
    call(
        "measure",
        "training",
        experiment="broken",
        endpoint="a",
        adapter="megatron",
        total=1,
        window=[1, 1],
        error="nonzero",
    )
    call("measure", "cost", experiment="broken", model={"args": inputs()}, error="intact")
    call(
        "measure",
        "bounds",
        experiment="broken",
        observed="measurement/other@1",
        error="mutually exclusive",
    )
    call("measure", "bounds", experiment="broken", log="elsewhere", error="mutually exclusive")
    # The failed submission supplies only inputs. A separate launch tests the plan.
    launch(call, "second", arg_log(dict(inputs(), micro_batch_size=2)), **c["submit_fields"])
    observed = call(
        "measure",
        "training",
        experiment="second",
        endpoint="a",
        adapter="megatron",
        total=1,
        window=[1, 1],
    )
    history = call("research", "decisions")["cost_history"]
    receipts = history["bound_receipts"]
    assert list(receipts) == ["attempt/second@1"]
    end = receipts["attempt/second@1"]["settled/second@1"]
    assert end["exit_codes"] == {"a": 0, "b": 0}
    assert list(end["measurements"]) == [observed["ref"]]
    assert end["measurements"][observed["ref"]]["window"] == [1, 1]
    assert history["recorded"][c["ref"]]["printed_basis"]["settled"] == "settled/broken@1"
    # Reference and alternatives have separate receipts. Printed inputs must
    # represent a complete observed variant, not a patch over missing fields.
    compare = dict(
        hardware=HW,
        variants={
            "new": {},
            "earlier": {"experiment": "broken"},
            "test": {"args": {"micro_batch_size": 1}},
        },
    )
    compare["capacity_bytes"] = 256 * GIB
    cross = call("measure", "cost", observed=observed["ref"], model=compare, id="cross")
    assert cross["rows"]["earlier"] == cross["rows"]["test"]
    room = cross["rows"]["earlier"]["headroom_bytes"]
    assert room > 0 and not cross["screen"]["over_estimated_capacity"]
    assert cross["screen"]["oom_vs_headroom_bytes"] == {"earlier": room}
    partial = call("measure", "cost", reference=cross["ref"], model={"capacity_bytes": 255 * GIB})
    assert partial["screen"]["oom_vs_headroom_bytes"] == {"earlier": room - GIB}
    assert partial["printed_variants"] == cross["printed_variants"]
    table = call("measure", "cost_table", reference=cross["ref"])["markdown"]
    assert table.count("原作业有 OOM 信号") == 1
    info = cross["printed_variants"]["earlier"]
    assert info["settled"] == "settled/broken@1" and info["exit_codes"] == {"a": 1, "b": 2}
    stored = rt.store.lookup(cross["ref"])
    assert focus.study_brief(stored["data"])["oom_vs_headroom_bytes"] == {"earlier": room}
    historical = call("research", "decisions")["cost_history"]["recorded"][cross["ref"]]
    assert historical["printed_variants"]["earlier"]["settled"] == info["settled"]
    assert "submission_bindings" not in historical
    assert set(stored["links"]["input"]) == {
        observed["ref"],
        "attempt/broken@1",
        "settled/broken@1",
    }
    assert (
        focus.study_brief(stored["data"])["printed_variants"]["earlier"]["settled"]
        == info["settled"]
    )
    expanded = stored["data"]["cost_study"]["inputs"]["variants"]["earlier"]
    assert expanded == {"args": inputs()}
    workload = dict(inputs(), global_batch_size=64)
    mismatch = call("measure", "cost", model=dict(compare, args=workload))
    assert "global_batch_size" in mismatch["screen"]["not_comparable"]["earlier"]
    assert "oom_vs_headroom_bytes" not in mismatch["screen"]
    missing = inputs()
    missing.pop("tensor_model_parallel_size")
    call("measure", "cost", model=dict(compare, args=missing), error="fields differ")
    change = dict(experiment="broken", args={"micro_batch_size": 2})
    call(
        "measure",
        "cost",
        experiment="second",
        model=dict(hardware=HW, variants={"ref": {}, "t": change}),
        error="separate hypothetical",
    )
    call(
        "measure",
        "cost",
        model=dict(hardware=HW, variants={"ref": {"experiment": "second"}}),
        error="unchanged first variant",
    )
    # Even a peer without an arguments table must still match its receipt.
    Path("search/runs/broken/b/output.log").write_text("changed")
    call("measure", "bounds", experiment="broken", error="changed")
    call("measure", "cost", observed=observed["ref"], model=compare, error="changed")


def test_focused_failure_brief_is_verified_once_and_scoped_to_its_experiment(rt, call, monkeypatch):
    import json
    import sys
    from types import SimpleNamespace

    from flagscale_agent.react.training import diagnostics

    header = arg_log(inputs()).split("iteration 1/1")[0]
    rdma = (
        "[rank3]: Call to ibv_modify_qp failed with 110 Connection timed out, "
        "on dev mlx5_100:1, curr state INIT, next state RTR, local GID index 3"
    )
    text = header + rdma + "\nprivate unstructured payload"
    lease = dict(owner="test", devices=["d0"])
    call("experiment", "acquire", **lease)
    jobs = {"a": {"argv": [sys.executable, "-c", f"print({text!r}); raise SystemExit(1)"]}}
    call("experiment", "submit", id="transport", investigation="ipc_issue", jobs=jobs, **lease)
    call("experiment", "wait", id="transport", seconds=15)
    call("experiment", "release", **lease)
    store = rt.store
    ref = "settled/transport@1"
    store.delegate(
        "owner",
        dict(role="researcher", investigation="ipc_issue", sources=["attempt/transport@1"]),
        "investigate the failure",
    )
    store.delegate("other", dict(role="researcher", investigation="ipc_issue"), "independent work")
    row = next(r for r in store.heads("ipc_issue") if r["ref"] == ref)

    def deliver(actor="owner", restore=False):
        child = SimpleNamespace(
            store=store, actor=actor, issue="ipc_issue", recover=restore, _context_revision=1
        )
        history = []
        focus.deliver(child, history, [] if restore else [dict(row)], 1)
        if not history:
            return {}
        assert "private unstructured payload" not in str(history)
        return json.loads(history[0]["content"].split("\n", 1)[1])

    facts = deliver()["records"][ref]
    assert facts["read_only_query"] == dict(tool="research", action="get", ref=ref)
    brief = facts["failure_evidence"]
    assert brief["rdma_first_report"]["a"]["error_code"] == 110
    assert brief["formula_inputs"]["conditions"]["mean_rows"] == 1024
    assert brief["formula_inputs"]["read_only_query"]["experiment"] == "transport"
    Path("search/runs/transport/a/output.log").write_text("changed")
    damaged = deliver()["records"][ref]
    assert damaged["unverified"] and "failure_evidence" not in damaged
    monkeypatch.setattr(diagnostics, "signal_summary", lambda *a: pytest.fail("unnecessary rescan"))
    assert not deliver(actor="other")
    store.delegate(
        "resume",
        dict(role="researcher", investigation="ipc_issue", sources=[ref]),
        "resume from the explicit settlement",
    )
    restored = deliver(actor="resume", restore=True)["records"][ref]
    assert (
        restored["read_only_query"] == facts["read_only_query"]
        and "failure_evidence" not in restored
    )


@pytest.mark.parametrize("field", ["attention_dropout", "hidden_dropout"])
def test_same_shape_different_dropout_is_not_a_speed_candidate(rt, call, field):
    base = dict(inputs(), attention_dropout=0.0, hidden_dropout=0.0)
    other = dict(base, **{field: 0.1})
    launch(call, "control", arg_log(base))
    launch(call, "different", arg_log(other))
    response = call(
        "measure",
        "cost",
        experiment="control",
        model=dict(
            hardware=HW,
            variants={
                "original": {},
                "printed": {"experiment": "different"},
                "theory": {"args": {field: 0.1}},
                "unchanged": {"args": {field: 0}},
            },
        ),
    )
    assert response["dropout_rates"] == {"attention_dropout": 0, "hidden_dropout": 0}
    screen = response["screen"]
    assert set(screen["by_step_ms"]) == set(response["rows"]) == {"original", "unchanged"}
    assert set(screen["not_comparable"]) == {"printed", "theory"}
    assert all(field in error for error in screen["not_comparable"].values())
    # Mismatched configurations remain available for independent estimation.
    alone = call("measure", "cost", experiment="different", model=dict(hardware=HW))
    assert alone["dropout_rates"][field] == 0.1


def test_unspecified_dropout_is_not_zero_and_invalid_probabilities_are_rejected():
    args = inputs()
    for key in ("attention_dropout", "hidden_dropout"):
        args.pop(key, None)
    result = costs.study.screen(
        dict(
            hardware=HW, args=args, variants={"ref": {}, "known": {"args": {"hidden_dropout": 0.0}}}
        )
    )
    assert result["dropout_rates"] == {"hidden_dropout": None, "attention_dropout": None}
    assert "hidden_dropout" in result["screen"]["not_comparable"]["known"]
    for value in (False, -0.1, 1.01, "0", None):
        with pytest.raises(ValueError, match="attention_dropout"):
            costs.model.compare(dict(hardware=HW, args=dict(args, attention_dropout=value)))


def test_cost_pairs_preserve_checked_identity_without_changing_formula_rank(rt, call):
    import json

    def run(name, identity, **options):
        marker = dict(
            kind="update",
            iteration=1,
            initial_id=identity,
            sample_id="batch",
            mask_id="mask",
            loss_mask_id="active",
            tokens=256,
            reported_tokens=256,
            updated=True,
        )
        launch(call, name, arg_log(inputs()) + "\nTRAINING_RSI " + json.dumps(marker))
        return call(
            "measure",
            "training",
            experiment=name,
            endpoint="a",
            adapter="megatron",
            total=1,
            window=[1, 1],
            seq_length=8,
            **options,
        )

    base = run("anchor", "A")["ref"]
    opts = dict(reference=base, atol=0.001, rtol=0.001)
    bad = run("changed", "B", **opts)
    good = run("restored", "A", **opts)
    assert bad["failed_steps"] == [1] and not good["failed_steps"]
    hint = bad["research"]["compare"]
    assert base in hint and bad["ref"] in hint
    assert hint == focus._details(bad["ref"], bad)["compare_inputs"]
    variants = {
        "ref": {},
        "bad": {"observed": bad["ref"]},
        "good": {"observed": good["ref"]},
        "proposal": {"args": {"micro_batch_size": 2}},
    }
    req = dict(hardware=HW, variants=variants)
    result = call("measure", "cost", observed=base, model=req, id="measured")
    assert result["rows"]["bad"] == result["rows"]["good"]
    checks = result["observed_variants"]
    revisit = call("measure", "cost", reference=result["ref"], model={"hardware": {"tflops": 300}})
    assert revisit["observed_variants"] == checks
    table = call("measure", "cost_table", reference=result["ref"])["markdown"]
    assert "逐步核对未通过" in table
    assert set(checks) == {"bad", "good"}
    assert checks["bad"]["mismatched_fields"] == ["initial_id"]
    assert checks["bad"]["failed_steps"] == [1]
    assert checks["good"]["failed_steps"] == []
    record = rt.store.lookup(result["ref"])
    assert set(record["links"]["input"]) == {base, bad["ref"], good["ref"]}
    brief = focus.study_brief(record["data"])
    assert brief["observed_variants"]["bad"]["mismatched_fields"] == ["initial_id"]
    history = call("research", "decisions")["cost_history"]["recorded"][result["ref"]]
    assert history["observed_variants"] == {k: variants[k] for k in ("bad", "good")}
    call("measure", "cost", observed=good["ref"], model=req, error="not checked against")
    call("measure", "cost", experiment="anchor", model=req, error="top-level observed")
    variants["bad"]["args"] = {"micro_batch_size": 2}
    call("measure", "cost", observed=base, model=req, error="separate hypothetical")
    del variants["bad"]["args"]
    changed = call(
        "measure",
        "training",
        experiment="changed",
        expected=1,
        endpoint="a",
        adapter="megatron",
        total=1,
        window=[1, 1],
        seq_length=8,
        **opts,
    )
    call("measure", "cost", observed=base, model=req, error="superseded")
    revised = call("research", "decisions")["cost_history"]["recorded"][result["ref"]]
    assert revised["observed_variants"]["bad"] == dict(
        observed=bad["ref"], replaced_by=changed["ref"]
    )
    assert revised["observed_variants"]["good"] == variants["good"]
