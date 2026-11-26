"""DeepSeek-V4.1-Flash replica: the head-wise Muon derivation and optimizer assignment."""
import math

import pytest
import torch

from experiments.models.deepseek import DeepSeekV41
from tensor_engine import ADAM, Graph, Mono, validate
from tensor_engine.geometry import BLOCK_UNIT_RMS, DEEPSEEK_V41
from tensor_engine.newton_schulz import orthogonalise
from tensor_engine.param_geometry import is_class_readout, is_vector, param_geometry, reads_ids
from tensor_engine.torch_model import param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.update_norms import Balanced, UnitRMS
from tests import frontier_replicas_shared as shared

# the tests taking more than ~10 s, marked `slow` by tests/conftest.py (with parameters: that case only)
SLOW_TESTS = frozenset({
    "test_mhc_mixing_only_gradients_are_upper_bounds",
    "test_replica_issues_are_exactly_the_known_degenerate_reads",
    "test_sinkhorn_reads_are_unknown_not_vanishing_or_nondegenerate",
})


shared.define_tests(globals())


def test_headwise_query_projection_preserves_replica_logits():
    torch.manual_seed(0)
    dense = DeepSeekV41(width=32).double()
    headwise = DeepSeekV41(width=32, headwise_muon=True).double()
    weights = dict(dense.named_parameters())
    idx = torch.randint(0, 256, (1, 16))
    with torch.no_grad():
        for name, p in headwise.named_parameters():
            if name.endswith((".wq_b", ".indexer.wq")):
                p.copy_(weights[f"{name}.weight"].view_as(p))
            else:
                p.copy_(weights[name])
        torch.testing.assert_close(headwise(idx), dense(idx), rtol=1e-12, atol=1e-12)


def test_headwise_replica_traces_both_query_stacks_and_the_matrix_assignment():
    traced = shared.traced("deepseek_v41_headwise", "reduced")
    graph = traced.graph
    geometry = param_geometry(graph)
    embed, head = (traced.engine_name(f"{name}.weight") for name in ("embed", "head"))
    assert {name for name, p in graph.params.items() if reads_ids(p, geometry[name])} == {embed}
    assert {name for name, p in graph.params.items() if is_class_readout(p, geometry[name])} == {head}
    replica = shared.registry("reduced")["deepseek_v41_headwise"].build(**traced.bases)
    for stage, block in (("enc", replica.enc[0]), ("dec", replica.dec[0])):
        prefix = f"{stage}.0.attn.body."
        name = traced.engine_name(prefix + "wq_b")
        p, g = graph.params[name], geometry[name]
        (heads,) = p.group_dims
        attn = block.attn.body
        assert heads.base_size == attn.heads and heads.size == p.fan_in == Mono.of(width=1)
        assert not g.fan_out_grows
        assert (g.base_fan_out, g.base_fan_in) == (attn.dims.head_dim, attn.wq_a.out_features)
        name = traced.engine_name(prefix + "indexer.wq")
        p, g = graph.params[name], geometry[name]
        (index_heads,) = p.group_dims
        assert index_heads.base_size == attn.dims.index_heads and index_heads.size == Mono()
        assert p.fan_in == Mono.of(width=1) and not g.fan_out_grows
        assert (g.base_fan_out, g.base_fan_in) == (attn.dims.index_dim, attn.wq_a.out_features)
        for leaf in ("wkv", "indexer.wk", "indexer.weights"):
            assert graph.params[traced.engine_name(prefix + leaf + ".weight")].group_dims == ()
    for name, p in graph.params.items():
        g = geometry[name]
        step = DEEPSEEK_V41.transform_for(p, g)
        if is_vector(p, g):
            assert step == ADAM.transform_for(p, g), name
        elif name in (embed, head):
            assert isinstance(step, Balanced) and step.side == ("out" if name == embed else "in"), name
        else:
            assert isinstance(step, UnitRMS) and step.gamma == 0.18, name


PER_HEAD_BASE, PER_HEAD_BATCH, PER_HEAD_SEQ = {"width": 32, "heads": 16, "head_dim": 4, "classes": 16}, 2, 16


def _per_head_graph():
    """A broadcast stack of heads (growing count, fixed head_dim) read by a class readout: one member's sqrt(max(rows,
    cols)) is width's, the stacked matrix's heads x head_dim's."""
    graph = Graph()
    width, heads = graph.dim("width", width=1), graph.dim("heads", heads=1)
    head_dim, classes = graph.dim("head_dim"), graph.dim("classes")
    q = graph.grouped(graph.input("x", width, encoding="dense"), heads, head_dim, "query")
    graph.loss(graph.linear(q, classes, "readout"))
    return graph


def test_per_head_unit_rms_executes_member_by_member():
    """The shipped step of each preset's stack member is gamma sqrt(max(rows, cols)) NS(M) of that member alone; the
    stacked matrix's step (another multiplier and cross-head orthogonalisation) is not it."""
    graph, base, batch, seq = _per_head_graph(), PER_HEAD_BASE, PER_HEAD_BATCH, PER_HEAD_SEQ
    for optimizer, gamma in ((DEEPSEEK_V41, 0.18), (BLOCK_UNIT_RMS, 0.2)):
        model, inputs = validate._model_and_inputs(graph, optimizer, base, {}, batch=batch, seq=seq, seed=0,
                                                   base_depth=None, data=None, derivation=None, init_independent_of=())
        logits, _ = model(None, inputs=inputs)
        validate.mean_loss(graph, logits, None, batch).backward()
        opt = EngineOptimizer(param_groups(model, 1e-2, 1e-8, optimizer=optimizer, base_betas=(0.9, 0.99)))
        group = next(g for g in opt.param_groups if g["name"] == "query__0")
        assert isinstance(group["transform"], UnitRMS)
        (weight,) = group["params"]
        before = weight.detach().clone()
        grad = weight.grad
        momentum = (1 + group["transform"].inner.momentum) * grad      # the first Nesterov step: G + mu M, M = G
        rows, cols = grad.shape[1:]
        lr, eps = group["lr"], group["eps"]
        expected = lr * gamma * math.sqrt(max(rows, cols)) * torch.stack(
            [orthogonalise(member, eps=eps) for member in momentum])
        whole = momentum.flatten(0, 1)
        flat_step = lr * gamma * math.sqrt(max(whole.shape)) * orthogonalise(whole, eps=eps)
        opt.step()
        change = before - weight.detach()
        roundoff = 8 * torch.finfo(change.dtype).eps * (before.abs() + expected.abs()).max().item()
        torch.testing.assert_close(change, expected, rtol=0, atol=roundoff)
        assert not torch.allclose(change, flat_step.view_as(change), rtol=0, atol=roundoff)


@pytest.mark.slow
@pytest.mark.parametrize("axis", ["heads", "width"])
def test_per_head_unit_rms_conforms_to_ratio_16(axis):
    """The stack's measured forward, gradient, change and parameter slopes under BLOCK_UNIT_RMS match the derivation."""
    checks = validate.conformance(_per_head_graph(), BLOCK_UNIT_RMS, axis, ratios=(1, 2, 4, 8, 16), base=PER_HEAD_BASE,
                                  batch=PER_HEAD_BATCH, seq=PER_HEAD_SEQ, seeds=12, gradient_scale="init")
    query = [check for check in checks if check.name == "query"]
    assert {check.quantity for check in query} == {"forward", "grad", "delta", "param"}
    assert validate.off(query, validate.SMALL_SIZES) == []
