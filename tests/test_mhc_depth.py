"""mHC depth transfer: the executed Sinkhorn's column sums and consensus form (p21 Lemma 1, 4), the engine's stated
consensus and leakage, and upper-bound gradients (mHC's mixing-only parameters, a weight behind a zero-init one) with
the coefficients stated one-sided because they read them."""
from __future__ import annotations

from dataclasses import fields, replace

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, SGD, Graph, Mono, parameterize, parts
from tensor_engine.assumptions import NotDerived, one_sided_gradient_coefficients
from tensor_engine.bounds import UPPER, bounds
from tensor_engine.calculus import MUON, RowBlocks
from tensor_engine.exponents import ONE, mono_max
from tensor_engine.frontend import trace
from tensor_engine.model_zoo import models as M
from tensor_engine.parameterization import Rule
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.primitives.sinkhorn import Sinkhorn
from tensor_engine.provenance import scoped, zero_set
from tensor_engine.solve import derive_for, upstream_params
from tensor_engine.torch_ops import sinkhorn

from experiments.frontier_rules import OPTIMIZERS
from experiments.models.deepseek import STREAMS, Collapse, Sublayer


def _logits(n, scale):
    z = torch.randn(64, n, n, dtype=torch.float64, generator=torch.Generator().manual_seed(0)) * scale
    sharp = torch.zeros(1, n, n, dtype=torch.float64)
    sharp[..., :, 0] = 40.0
    return torch.cat([z, sharp, 40 * z])


@pytest.mark.parametrize("n", [2, 4, 8])
@pytest.mark.parametrize("eps", [1e-6, 1e-3, 1e-1])
@pytest.mark.parametrize("iters", [1, 2, 20])
def test_executed_column_sums_bounds(n, eps, iters):
    sums = sinkhorn(_logits(n, 2.0), iters, eps).sum(-2)
    assert sums.max() <= 1 - eps / (n * (1 + n * eps) + eps)
    if iters >= 2:
        assert sums.max() <= n / (n + eps)


@pytest.mark.parametrize("n", [2, 4, 8])
@pytest.mark.parametrize("eps", [1e-3, 1e-1])
def test_one_iteration_can_exceed_the_two_iteration_bound(n, eps):
    sharp = torch.zeros(n, n, dtype=torch.float64)
    sharp[:, 0] = 60.0                       # all mass in one column
    total = sinkhorn(sharp, 1, eps).sum(-2).max()
    assert total == pytest.approx(n * (1 + eps) / (n * (1 + eps) + eps), abs=1e-12)
    assert total > n / (n + eps)


@pytest.mark.parametrize("n", [2, 3, 5])
@pytest.mark.parametrize("eps", [1e-6, 1e-2, 1e-1])
@pytest.mark.parametrize("iters", [1, 2, 7])
@pytest.mark.parametrize("d0", [0.0, 0.7, -1.3])
def test_symmetric_logits_give_the_closed_form(n, eps, iters, d0):
    z = d0 * torch.eye(n, dtype=torch.float64)
    j = torch.full((n, n), 1 / n, dtype=torch.float64)
    q = torch.eye(n, dtype=torch.float64) - j
    s = (1 - eps) / (1 - (n + 1) * eps ** (2 * iters) / (1 + n * eps))
    e = torch.exp(torch.tensor(d0, dtype=torch.float64))
    r = s * (e - 1) / ((1 + n * eps) * (e + n - 1))
    assert torch.allclose(sinkhorn(z, iters, eps), s * j + r * q, atol=1e-12, rtol=0)


def _leakage(iters, depth):
    g = Graph()
    n = g.dim("n")
    op = g.sinkhorn(g.input("z", (n, n), encoding="dense"), n, n, "B", iters=iters, eps=1e-6).producer
    bound = Sinkhorn().mixing_bound(op, n.name, depth)
    return next(s.statement for s in bound.stated if s.name == "Sinkhorn leakage over depth")


def test_stated_consensus_and_leakage():
    positive = {s.name: s.statement for s in derive_for(conformance_graph(eps=1e-6), ADAM).stated}
    assert "stream consensus" in positive
    assert "eps=1e-06" in positive["Sinkhorn leakage over depth"]
    exact = {s.name for s in derive_for(conformance_graph(eps=0.0), ADAM).stated}
    assert "stream consensus" in exact
    assert "Sinkhorn leakage over depth" not in exact


def test_leakage_cap_depends_on_the_iteration_count():
    many, one = _leakage(20, Mono.of(depth=1)), _leakage(1, Mono.of(depth=1))
    assert "n/(n+eps) (SINKHORN_LEAKAGE)" in many
    assert "n/(n+eps)" not in one and "and 1 - eps/(n(1+n eps)+eps) (m >=" in one
    assert all("loss is <= eta if 4 exp(8H) L eps <= eta" in text for text in (many, one))


def test_leakage_transfer_clause_needs_a_composed_depth():
    composed, plain = _leakage(20, Mono.of(depth=1)), _leakage(20, Mono())
    assert "composed depth fixed" in composed and "loss grows with L" not in composed
    assert "composed depth fixed" not in plain and "loss grows with L" in plain


def mixing_logits(graph):
    return [op.inputs[0] for op in graph.ops if op.kind == "sinkhorn"]


def behind_sinkhorns(graph):
    """The trainable parameters every path from the loss to which enters a sinkhorn (generated from the graph)."""
    past = upstream_params(list(graph.loss_inputs), {id(op) for op in graph.ops if op.kind != "sinkhorn"})
    return {name for name in upstream_params(mixing_logits(graph)) - past if graph.params[name].trainable}


def mhc_projections(graph):
    """Per Sinkhorn, the linear its logits are sliced from (mHC's coefficient projection), generated from the graph."""
    found = []
    for sinkhorn_op in (op for op in graph.ops if op.kind == "sinkhorn"):
        pending = [sinkhorn_op.inputs[0]]
        while pending:
            op = pending.pop(0).producer
            if op is None:
                continue
            if op.kind == "linear" and op.param is not None:
                found.append(op.param.name)
                break
            pending += op.inputs
    return found


def upper_gradients(d):
    """The parameters whose gradient the derivation reports as an upper bound only (`bounds`)."""
    return {name for (what, name), bound in bounds(d, d, "depth", None).items()
            if what == "param" and bound.side == UPPER}


def lowered(d, names, shift: Mono):
    """``d`` with every gradient reading of ``names`` moved by ``shift``: the training-scale one, the peak a
    gradient-linear lr is sized at and the smallest reading eps is sized at (`onset.peak_gradients`,
    `solve.size_eps`), all read through the same backward."""
    def moved(scale):
        return None if scale is None else scale + shift
    return replace(d, params={name: replace(p, grad=p.grad + shift, grad_peak=moved(p.grad_peak),
                                            eps_gradient=moved(p.eps_gradient)) if name in names else p
                              for name, p in d.params.items()})


@pytest.mark.parametrize("eps", [0.0, 1e-6])
@pytest.mark.parametrize("optimizer", [SGD, ADAM, MUON], ids=lambda o: o.name)
def test_mixing_only_gradients_are_upper_bounds_and_only_gradient_readers_rest_on_them(optimizer, eps):
    """The mixer's depth leverage is not attained (the disagreement contracts): its gradient is reported an upper bound
    (`SINKHORN_STEP_DERIVATIVE.unattained`), at eps = 0 and > 0 alike. The logits' change is pinned at their forward
    scale (Sinkhorn's BOUNDED_CHANGE), so moving that gradient moves exactly the coefficients the optimizer reads it
    for: the lr of a step not homogeneous of degree 0 in the gradient (SGD's) and the epsilon (it tracks the gradient),
    on those parameters only."""
    d = derive_for(conformance_graph(random_biases=True, eps=eps), optimizer)
    behind = behind_sinkhorns(d.graph)
    assert behind and upper_gradients(d) == behind
    assert all(d.delta[t.name] == d.forward[t.name] for t in mixing_logits(d.graph))
    shift = Mono.of(depth=-1)
    rules = parameterize(d, optimizer)
    moved = parameterize(lowered(d, behind, shift), optimizer)
    assert {name for name in rules if moved[name] != rules[name]} == behind
    for name in behind:
        transform = optimizer.transform_for(d.graph.params[name], d.params[name].geometry)
        assert (moved[name].lr == rules[name].lr) == transform.gradient_free_step
        assert moved[name].eps == (None if rules[name].eps is None else rules[name].eps + shift)


class _Body(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.up, self.down = nn.Linear(d, 2 * d, bias=False), nn.Linear(2 * d, d, bias=False)

    def forward(self, x):
        return self.down(torch.relu(self.up(x)))


class _Block(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.sub = Sublayer(d, _Body(d))

    def forward(self, X):
        return self.sub(X)


class _FusedMHC(nn.Module):
    """DeepSeek V4's mHC stream around an MLP body, built from the replica's own `Sublayer` and `Collapse`: each
    Sinkhorn's logits, the read gate and the write gate are slices of one projection (`HyperConnection.fn`)."""

    def __init__(self, width: int, depth: int, vocab: int = 64):
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList([_Block(width) for _ in range(depth)])
        self.collapse, self.norm = Collapse(width), nn.RMSNorm(width)
        self.head = nn.Linear(width, vocab, bias=False)

    def forward(self, idx):
        X = self.embed(idx).unsqueeze(2).expand(-1, -1, STREAMS, -1)
        for block in self.blocks:
            X = block(X)
        return self.head(self.norm(self.collapse(X)))


@pytest.fixture(scope="module")
def fused_mhc():
    torch.manual_seed(0)
    return trace(lambda **kw: _FusedMHC(**kw), lambda m: (torch.randint(0, 64, (2, 8)),), None, {"idx": "BT"},
                 axes={"width": (32, 64), "depth": (1, 2)}).graph


@pytest.mark.parametrize("name", sorted(OPTIMIZERS))
def test_fused_mhc_projection_has_no_upper_bound_gradient_under_every_frontier_optimizer(fused_mhc, name):
    """The DeepSeek replicas' `test_mhc_mixing_only_gradients_are_upper_bounds` on V4's mHC block alone (the replica's
    classes and Sinkhorn eps, an MLP body), under each frontier optimizer: exactly the mixing-only parameters have an
    upper-bound gradient. The fused projection also feeds the gates and keeps its gradient derived. Slice-step issues
    occur exactly for the same optimizer declarations as on the replicas."""
    d = derive_for(fused_mhc, OPTIMIZERS[name])
    behind = behind_sinkhorns(d.graph)
    (fused,) = mhc_projections(d.graph)
    assert fused in upstream_params(mixing_logits(d.graph)) - behind
    assert behind and upper_gradients(d) == behind
    assert all(d.delta[t.name] == d.forward[t.name] for t in mixing_logits(d.graph))
    from tests.frontier_replicas_shared import ROW_COUPLED     # it imports this module
    assert [issue.params for issue in d.unresolved] == ([(fused,)] if name in ROW_COUPLED else [])
    assert all(isinstance(issue, NotDerived) and ROW_COUPLED[name] in issue for issue in d.unresolved)
    assert_mhc_ratio_steps(d, OPTIMIZERS[name], [fused])


def assert_mhc_ratio_steps(d, optimizer, projections):
    """Every non-refused projection declaring a ratio moves each slice by its gradient over the largest's."""
    refused = {name for issue in d.unresolved if isinstance(issue, NotDerived) for name in issue.params}
    ratios = {name for name in projections if name not in refused
              and optimizer.transform_for(d.params[name].param, d.params[name].geometry).row_blocks is RowBlocks.RATIO}
    if not ratios:
        return
    with scoped(zero_set(d)):
        blocks = dict(parts._slice_gradients(d, optimizer, parts.slices_of(d.graph), ratios, parts.RowBlockSteps()))
    for name in ratios:
        largest = mono_max(g for g, _ in blocks[name].values())
        expected = {reader: g - largest for reader, (g, _) in blocks[name].items()}
        assert 0 < list(expected.values()).count(ONE) < len(expected)      # a largest and a smaller slice
        assert d.row_steps[1].shifts[name] == expected


GRAPHS = {"mhc": lambda: conformance_graph(random_biases=True, eps=1e-6), "readout_stack": M.readout_into_stack}


@pytest.mark.parametrize("graph", sorted(GRAPHS))
@pytest.mark.parametrize("optimizer", [SGD, ADAM, MUON], ids=lambda o: o.name)
def test_one_sided_coefficients_are_exactly_the_rule_fields_that_read_an_upper_bound_gradient(optimizer, graph):
    """Shifting every upper-bound gradient (an unattained claim on mHC's mixer; `readout_stack`'s `mid.up`, reached only
    through the zero-init `mid.down`) moves exactly the rule fields the statement lists, on exactly those parameters."""
    d = derive_for(GRAPHS[graph](), optimizer)
    weak = upper_gradients(d)
    assert weak
    rules = parameterize(d, optimizer)
    moved = parameterize(lowered(d, weak, Mono.of(depth=-1, width=-1)), optimizer)
    changed = {name: {f.name for f in fields(Rule) if getattr(moved[name], f.name) != getattr(rules[name], f.name)}
               for name in rules}
    assert {name for name, fs in changed.items() if fs} == weak
    readers = {name: tuple(f for f in ("lr", "weight_decay", "eps") if f in changed[name]) for name in weak}
    assert all(changed[name] == set(readers[name]) for name in weak)
    (stated,) = [s for s in d.stated if s.name == "one-sided gradient coefficients"]
    assert stated == one_sided_gradient_coefficients(readers)
    assert {name for name, rule in rules.items() if stated in rule.assumes} == weak
