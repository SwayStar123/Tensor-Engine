"""DeepSeek-V4 replica: the Adam and Muon derivations and its trace structure (see `test_frontier_replicas.py`)."""

import pytest

from experiments.models import deepseek
from tensor_engine import MUON, derive_for, parameterize
from tests import frontier_replicas_shared as shared
from tests.frontier_replicas_shared import registry, rules, traced


shared.define_tests(globals())


def test_replica_granularity_trades_expert_width_for_count_and_keeps_exposure(replica_tier):
    model = registry(replica_tier)["deepseek_v4"].build(width=64, depth=1, experts=4, granularity=2)
    moe = model.blocks[0].moe1.body
    assert moe.w_gate.shape == (8, 16, 64)
    assert moe.shared_gate.weight.shape == (32, 64)
    assert moe.shared_up.weight.shape == (32, 64)
    assert moe.shared_down.weight.shape == (64, 32)
    assert moe.k == 4
    graph = traced("deepseek_v4", replica_tier).graph
    route_op = next(op for op in graph.ops if op.kind == "route")
    assert route_op.inputs[0].dims[-1].size.get("granularity") == 1
    for name in ("shared_gate.weight", "shared_up.weight", "shared_down.weight"):
        param = graph.params[f"blocks.0.moe1.body.{name}"]
        assert all(dim.size.get("granularity") == 0 for dim in param.out_dims + param.in_dims)


def test_deepseek_attention_traces_partial_rope_on_every_kv_path_and_output(replica_tier):
    graph = traced("deepseek_v4", replica_tier).graph
    consumers = {}
    for index, op in enumerate(graph.ops):
        for value in op.inputs:
            consumers.setdefault(id(value), []).append(index)

    def descendants(tensor):
        found, pending = set(), [id(tensor)]
        while pending:
            for index in consumers.get(pending.pop(), ()):
                if index not in found:
                    found.add(index)
                    pending.append(id(graph.ops[index].output))
        return found

    for prefix, ratio in (("blocks.0.csa.body", 4), ("blocks.0.hca.body", 16)):
        q_projection_index = next(i for i, op in enumerate(graph.ops) if op.param is not None
                                  and op.param.name == f"{prefix}.wq_b.weight")
        k_projection_index = next(i for i, op in enumerate(graph.ops) if op.param is not None
                                  and op.param.name == f"{prefix}.wkv.weight")
        compressed_projection_index = next(i for i, op in enumerate(graph.ops) if op.param is not None
                                           and op.param.name == f"{prefix}.wkv_c.weight")
        q_projection, k_projection = graph.ops[q_projection_index], graph.ops[k_projection_index]
        q_rope_index = next(i for i in sorted(descendants(q_projection.output))
                            if graph.ops[i].kind == "rope" and not graph.ops[i].attrs.get("inverse"))
        k_rope_index = next(i for i in sorted(descendants(k_projection.output))
                            if graph.ops[i].kind == "rope" and not graph.ops[i].attrs.get("inverse"))
        compressed_rope_index = next(i for i in sorted(descendants(graph.ops[compressed_projection_index].output))
                                     if graph.ops[i].kind == "rope" and not graph.ops[i].attrs.get("inverse"))
        assert q_projection_index < q_rope_index < k_projection_index < k_rope_index
        q_rope, k_rope = graph.ops[q_rope_index], graph.ops[k_rope_index]
        rotary_dim = f"f{deepseek.Dims().rotary_dim}"
        assert q_rope.output.dims[-1].name == rotary_dim
        assert k_rope.output.dims[-1].name == rotary_dim
        assert graph.ops[compressed_rope_index].output.dims[-1].name == rotary_dim
        assert graph.ops[compressed_rope_index].attrs["position_scale"] == ratio
        attend = next(graph.ops[i] for i in sorted(descendants(q_rope.output) & descendants(k_rope.output))
                      if graph.ops[i].kind == "attend")
        inverse = next(graph.ops[i] for i in sorted(descendants(attend.output))
                       if graph.ops[i].kind == "rope" and graph.ops[i].attrs.get("inverse"))
        assert inverse.output.dims[-1].name == rotary_dim
        output_index = next(i for i, op in enumerate(graph.ops) if op.param is not None
                            and op.param.name == f"{prefix}.out.wo_b.weight")
        assert output_index in descendants(inverse.output)

    v41 = traced("deepseek_v41", replica_tier).graph
    v41_consumers = {}
    for index, op in enumerate(v41.ops):
        for value in op.inputs:
            v41_consumers.setdefault(id(value), []).append(index)

    def v41_descendants(tensor):
        found, pending = set(), [id(tensor)]
        while pending:
            for index in v41_consumers.get(pending.pop(), ()):
                if index not in found:
                    found.add(index)
                    pending.append(id(v41.ops[index].output))
        return found

    projection = next(op for op in v41.ops if op.param is not None and op.param.name == "wkv_global.weight")
    global_rope = next(v41.ops[i] for i in v41_descendants(projection.output)
                       if v41.ops[i].kind == "rope" and not v41.ops[i].attrs.get("inverse"))
    assert global_rope.output.dims[-1].name == f"f{deepseek.Dims().rotary_dim}"
    decoder_projection = next(op for op in v41.ops if op.param is not None
                              and op.param.name == "dec.0.attn.body.out.wo_b.weight")
    assert v41.ops.index(global_rope) < v41.ops.index(decoder_projection)


@pytest.mark.slow
@pytest.mark.full_replica
def test_deepseek_v4_capture_is_not_inferred_from_feedback_reachability():
    """The exported certificates apply the propagated input law, not a feedback-name proxy."""
    import json

    from tensor_engine import export_rules, load_rules
    from tensor_engine.capture import DICTIONARY_GAP, NORMALISATION_FLOOR, Law, Outcome

    feedback = (
        "blocks.0.csa.hc.fn.weight",
        "blocks.0.hca.hc.fn.weight",
        "blocks.0.moe1.hc.fn.weight",
        "blocks.0.moe2.hc.fn.weight",
    )
    controls = (
        "blocks.0.csa.body.wkv.weight",
        "blocks.0.csa.body.wgate_c.weight",
        "blocks.0.hca.body.wkv.weight",
        "blocks.0.hca.body.wgate_c.weight",
        "collapse.fn.weight",
    )

    derivation = rules("deepseek_v4", "muon", "full")[0]
    renamed = traced("deepseek_v4", "full").graph
    targets = feedback + controls
    names = list(renamed.params)
    ordered = [*targets, *(name for name in names if name not in targets)]
    shift = len(targets)
    if len(ordered) < 2 * shift:
        raise ValueError("DeepSeek-V4 graph has too few non-target parameters for the rename probe")
    rename = dict(zip(ordered, ordered[shift:] + ordered[:shift]))
    renamed.params = {rename[name]: param for name, param in renamed.params.items()}
    for name, param in renamed.params.items():
        param.name = name
    renamed.depth_tied = {rename[name] for name in renamed.depth_tied}

    renamed_derivation = derive_for(renamed, MUON, init_independent_of=())
    muon_rules = parameterize(derivation, MUON)
    renamed_rules = parameterize(renamed_derivation, MUON)
    exported = json.loads(json.dumps(export_rules(
        derivation, muon_rules, optimizer=MUON,
        base_sizes={"width": 32, "depth": 1, "experts": 1, "granularity": 1})))
    renamed_exported = json.loads(json.dumps(export_rules(
        renamed_derivation, renamed_rules, optimizer=MUON,
        base_sizes={"width": 32, "depth": 1, "experts": 1, "granularity": 1})))
    loaded = load_rules(exported)
    renamed_loaded = load_rules(renamed_exported)
    for name in targets:
        certificate = derivation.capture[name]
        renamed_name = rename[name]
        assert renamed_name not in targets
        assert renamed_derivation.capture[renamed_name] == certificate
        assert certificate.law is Law.FRAME
        assert not certificate.position_null
        assert certificate.population.outcome is Outcome.CONDITIONAL
        assert certificate.population.stated == (DICTIONARY_GAP, NORMALISATION_FLOOR)

        serialized = exported["parameters"][name]["capture"]
        assert renamed_exported["parameters"][renamed_name]["capture"] == serialized
        assert serialized["law"] == Law.FRAME.value
        assert serialized["position_null"] is False
        assert serialized["population"]["outcome"] == Outcome.CONDITIONAL.value
        assert serialized["population"]["rests_on"] == [
            {"name": item.name, "statement": item.statement, "consequence": list(item.consequence),
             "special_cases": list(item.special_cases)} for item in (DICTIONARY_GAP, NORMALISATION_FLOOR)]

        round_tripped = loaded.rules[name].capture
        assert renamed_loaded.rules[renamed_name].capture == round_tripped
        assert round_tripped is not None
        assert round_tripped.law is Law.FRAME
        assert not round_tripped.position_null
        assert round_tripped.population.outcome is Outcome.CONDITIONAL
        assert round_tripped.population.stated == (DICTIONARY_GAP, NORMALISATION_FLOOR)
