"""DeepSeek-V4 replica: the Adam and Muon derivations and its trace structure (see `test_frontier_replicas.py`)."""
import pytest

from experiments.models.frontier import REPLICAS
from experiments.models import deepseek
from tests import frontier_replicas_shared as shared
from tests.frontier_replicas_shared import traced


PAIRS = [("deepseek_v4", "adam"),
         ("deepseek_v4", "muon")]


@pytest.mark.parametrize("model,optimizer", PAIRS)
def test_replica_issues_are_exactly_the_known_degenerate_reads(model, optimizer):
    shared.check_replica_issues(model, optimizer)


@pytest.mark.parametrize("model,optimizer", PAIRS)
def test_sinkhorn_reads_are_unknown_not_vanishing_or_nondegenerate(model, optimizer):
    shared.check_sinkhorn_reads(model, optimizer)


@pytest.mark.parametrize("model", ["deepseek_v4"])
def test_moe_replica_runs_and_traces_along_each_axis(model):
    shared.check_moe_replica_runs_and_traces_along_each_axis(model)


@pytest.mark.parametrize("model", ["deepseek_v4"])
def test_liveness_matches_the_replica_modules_gradients(model):
    shared.check_liveness_matches_the_replica_modules_gradients(model)


@pytest.mark.parametrize("model, prefix", [("deepseek_v4", "blocks.0.csa.hc")])
def test_mhc_replicas_first_block_read_and_mixing_gates_are_null_by_copy_symmetry(model, prefix):
    shared.check_mhc_first_block_gates_are_null(model, prefix)


@pytest.mark.parametrize("model, prefix", [("deepseek_v4", "blocks.0.csa.hc")])
def test_mhc_replicas_first_block_mixing_logits_are_not_copy_symmetric(model, prefix):
    shared.check_mhc_first_block_logits_are_not_copy_symmetric(model, prefix)


def test_replica_granularity_trades_expert_width_for_count_and_keeps_exposure():
    model = REPLICAS["deepseek_v4"].build(width=64, depth=1, experts=4, granularity=2)
    moe = model.blocks[0].moe1.body
    assert moe.w_gate.shape == (8, 16, 64)
    assert moe.shared_gate.weight.shape == (32, 64)
    assert moe.shared_up.weight.shape == (32, 64)
    assert moe.shared_down.weight.shape == (64, 32)
    assert moe.k == 4
    graph = traced("deepseek_v4").graph
    route_op = next(op for op in graph.ops if op.kind == "route")
    assert route_op.inputs[0].dims[-1].size.get("granularity") == 1
    for name in ("shared_gate.weight", "shared_up.weight", "shared_down.weight"):
        param = graph.params[f"blocks.0.moe1.body.{name}"]
        assert all(dim.size.get("granularity") == 0 for dim in param.out_dims + param.in_dims)


def test_deepseek_attention_traces_partial_rope_on_every_kv_path_and_output():
    graph = traced("deepseek_v4").graph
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

    v41 = traced("deepseek_v41").graph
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
