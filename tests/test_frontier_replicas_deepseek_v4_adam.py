"""DeepSeek-V4 replica: the Adam derivation, its trace structure (see `test_frontier_replicas.py`) and the damping
experiment run on it."""
import json
import re
from fractions import Fraction

import numpy as np
import pytest

from experiments import damping_regime
from experiments.frontier_rules import OPTIMIZERS
from experiments.models import deepseek
from tensor_engine.exponents import Mono
from tests import frontier_replicas_shared as shared
from tests.frontier_replicas_shared import reading, registry, rules, traced

# the tests taking more than ~10 s, marked `slow` by tests/conftest.py (with parameters: that case only)
SLOW_TESTS = frozenset({
    # the same reading of V4's fused mHC block (replica classes, MLP body) is fast under every optimizer in
    # test_mhc_depth.py::test_fused_mhc_projection_has_no_upper_bound_gradient_under_every_frontier_optimizer;
    # the replica's attention / MoE bodies stay fast only in the Muon replica's case
    "test_mhc_mixing_only_gradients_are_upper_bounds",
    "test_replica_issues_are_exactly_the_known_degenerate_reads",
    "test_sinkhorn_reads_are_unknown_not_vanishing_or_nondegenerate",
})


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
@reading("deepseek_v4", "adam")
def test_registered_damping_case_derives_sinkhorn_eps_at_inverse_composed_depth(monkeypatch, tmp_path, capsys):
    """The full V4 damping run uses inverse-depth Sinkhorn epsilon, pins no built shares, and reports a finite P3.2
    failure. Its CLI traces the replica as the shared derivation did (`traced`), and its one Adam derivation is that
    shared one (the experiment's own `derive_for` call would cost ~45 CPU-min and is not run)."""
    monkeypatch.setattr(damping_regime, "REGISTERED", {"P3.2": damping_regime.REGISTERED["P3.2"]})
    derivation, _ = rules("deepseek_v4", "adam", "full")
    monkeypatch.setattr("experiments.tp_frontier_check.traced", lambda model: traced(model, "full"))
    asked = []

    def derive(graph, opt):
        assert [(op.kind, op.output.name) for op in graph.ops] == [(op.kind, op.output.name)
                                                                    for op in derivation.graph.ops]
        assert graph.params.keys() == derivation.graph.params.keys()
        asked.append(opt)
        return derivation

    monkeypatch.setattr(damping_regime, "derive_for", derive)
    monkeypatch.chdir(tmp_path)
    assert damping_regime.main([
        "--case", "deepseek_v4", "--ratios", "0.5", "1", "2", "--seeds", "1", "--steps", "3",
    ]) == 0
    assert asked == [OPTIMIZERS["adam"]]
    (ratios,) = re.findall(r"^  EXPECTED-FAIL P3\.2: ratios ([^;]+);", capsys.readouterr().out, re.MULTILINE)
    assert np.isfinite([float(value) for value in ratios.split(", ")]).all()
    result = tmp_path / "results" / "damping_regime_deepseek_v4_adam_lr0.02_eps1_k3_s0.json"
    assert set(json.loads(result.read_text())["registered"]) == {"P3.2"}

    # its issues: the grown maps whose update's operator norm outgrows its tested gain (`solve._grown_operator_issues`)
    refuted = {name for name, reading in derivation.grown_operators.items() if reading is None}
    assert sorted(str(i).split(": its ", 1)[0] for i in derivation.unresolved) == sorted(refuted), derivation.unresolved
    # nothing pinned: the over-cap built sweeps fit with coarsened ratios (`provenance._coarsened`, `RATIO_READ`)
    assert derivation.capped_shares == {} and derivation.under_read == {}
    sinkhorns = [op for op in derivation.graph.ops if op.kind == "sinkhorn"]
    assert sinkhorns and all(op.attrs["eps"] > 0 for op in sinkhorns)
    eps = [derivation.numeric_scales[(op.output.name, "eps")][0] for op in sinkhorns]
    assert eps == [Mono.of(depth=Fraction(-1))] * len(sinkhorns)
