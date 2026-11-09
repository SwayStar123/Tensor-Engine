"""mHC depth transfer: the executed Sinkhorn's column sums and consensus form (p21 Lemma 1, 4), the engine's stated
consensus and leakage, and upper-bound gradients (mHC's mixing-only parameters, a weight behind a zero-init one) with
the coefficients stated one-sided because they read them."""
from __future__ import annotations

from dataclasses import fields, replace

import pytest
import torch

from tensor_engine import ADAM, SGD, Graph, Mono, parameterize
from tensor_engine.assumptions import one_sided_gradient_coefficients
from tensor_engine.bounds import UPPER, bounds
from tensor_engine.model_zoo import models as M
from tensor_engine.parameterization import Rule
from tensor_engine.calculus import MUON
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.primitives.sinkhorn import Sinkhorn
from tensor_engine.solve import derive_for, upstream_params
from tensor_engine.torch_ops import sinkhorn

from experiments.frontier_rules import OPTIMIZERS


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
    assert "stream consensus" in positive and "uniform init mixing" in positive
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


def upper_gradients(d):
    """The parameters whose gradient the derivation reports as an upper bound only (`bounds`)."""
    return {name for (what, name), bound in bounds(d, d, "depth", False).items()
            if what == "param" and bound.side == UPPER}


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
    moved = parameterize(replace(d, params={name: replace(p, grad_out=p.grad_out + shift) if name in behind else p
                                            for name, p in d.params.items()}), optimizer)
    assert {name for name in rules if moved[name] != rules[name]} == behind
    for name in behind:
        transform = optimizer.transform_for(d.graph.params[name], d.params[name].geometry)
        assert (moved[name].lr == rules[name].lr) == transform.gradient_free_step
        assert moved[name].eps == (None if rules[name].eps is None else rules[name].eps + shift)


@pytest.mark.parametrize("eps", [0.0, 1e-6])
@pytest.mark.parametrize("name", sorted(OPTIMIZERS))
def test_mixing_only_gradients_are_upper_bounds_under_every_frontier_optimizer(name, eps):
    """The test above's reading under each frontier replica optimizer (dual's and hyperp's geometries included): with
    the Muon replica's case, the fast tier's cover of the replica files' `test_mhc_mixing_only_gradients_are_upper_bounds`."""
    d = derive_for(conformance_graph(random_biases=True, eps=eps), OPTIMIZERS[name])
    behind = behind_sinkhorns(d.graph)
    assert behind and upper_gradients(d) == behind
    assert all(d.delta[t.name] == d.forward[t.name] for t in mixing_logits(d.graph))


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
    moved = parameterize(replace(d, params={name: replace(p, grad_out=p.grad_out + Mono.of(depth=-1, width=-1))
                                            if name in weak else p for name, p in d.params.items()}), optimizer)
    changed = {name: {f.name for f in fields(Rule) if getattr(moved[name], f.name) != getattr(rules[name], f.name)}
               for name in rules}
    assert {name for name, fs in changed.items() if fs} == weak
    readers = {name: tuple(f for f in ("lr", "weight_decay", "eps") if f in changed[name]) for name in weak}
    assert all(changed[name] == set(readers[name]) for name in weak)
    (stated,) = [s for s in d.stated if s.name == "one-sided gradient coefficients"]
    assert stated == one_sided_gradient_coefficients(readers)
    assert {name for name, rule in rules.items() if stated in rule.assumes} == weak
