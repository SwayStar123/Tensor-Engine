"""mHC depth transfer: the executed Sinkhorn's column sums and consensus form (p21 Lemma 1, 4), the engine's stated
consensus and leakage, and upper-bound gradients (mHC's mixing-only parameters, a weight behind a zero-init one) with
the coefficients stated one-sided because they read them."""
from __future__ import annotations

from dataclasses import fields, replace

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, SGD, Graph, Mono, parameterize, parts
from tensor_engine.assumptions import EPS_UPPER_READING, GradientScale, NotDerived, one_sided_gradient_coefficients
from tensor_engine.bounds import UPPER, bounds
from tensor_engine.calculus import MUON, Assignment, Chain
from tensor_engine.claims import positivity
from tensor_engine.claims.attainment import attains_table
from tensor_engine.exponents import mono_max
from tensor_engine.frontend import trace
from tensor_engine.model_zoo import models as M
from tensor_engine.newton_schulz import ROW_BLOCK_SATURATION
from tensor_engine.parameterization import Rule
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.primitives.sinkhorn import Sinkhorn
from tensor_engine.provenance import scoped, zero_set
from tensor_engine.solve import derive_for, eps_sized_for, upstream_params
from tensor_engine.torch_ops import sinkhorn
from tensor_engine.update_norms import Balanced
from tensor_engine.validate import _unrefused, module_conformance, upper_only_eps
from tensor_engine.grad_reading import mapped

from experiments.frontier_rules import OPTIMIZERS
from experiments.models.deepseek import STREAMS, Collapse, Sublayer
from tests.slope_null import Mean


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
    return replace(d, params={name: replace(p, reading=mapped(p.reading, moved), grad_peak=moved(p.grad_peak),
                                            eps_gradient=moved(p.eps_gradient)) if name in names else p
                              for name, p in d.params.items()})


# the upper_only ATTAINS rows beside the Sinkhorn's that leave mHC gradients upper bounds: a gain's and a norm gain's own
# gradient (their coherent terms may cancel) and the stream sum's coherent backward into the block (training alignment)
OTHER_UPPER_ROWS = (("gain", "param_activation", "gain_param_gradient", 0, "x0"),
                    ("norm", "param_activation", "gain_param_gradient", 0, "1"),
                    ("hyper_residual", "backward", "weighted_sum_coherent", 0, "in3: factor+g+x2"))


def sinkhorn_only(monkeypatch):
    """Read `OTHER_UPPER_ROWS` attained: what remains upper rests on the Sinkhorn alone."""
    for key in OTHER_UPPER_ROWS:
        assert attains_table()[key][0] == "upper_only", key
        monkeypatch.setitem(positivity.ATTAINS, key, "exact")


@pytest.mark.parametrize("eps", [0.0, 1e-6])
@pytest.mark.parametrize("optimizer", [SGD, ADAM, MUON], ids=lambda o: o.name)
def test_mixing_only_gradients_are_upper_bounds_and_only_gradient_readers_rest_on_them(optimizer, eps, monkeypatch):
    """The mixer's depth leverage is not attained (the disagreement contracts): its gradient is reported an upper bound
    (`SINKHORN_STEP_DERIVATIVE.unattained`), at eps = 0 and > 0 alike; other gradients are upper bounds by their own
    rows (`OTHER_UPPER_ROWS`), read attained below. The logits' change is pinned at their forward
    scale (Sinkhorn's BOUNDED_CHANGE), so moving that gradient moves exactly the coefficients the optimizer reads it
    for: the lr of a step not homogeneous of degree 0 in the gradient (SGD's) and the epsilon (it tracks the gradient),
    on those parameters only."""
    shipped = derive_for(conformance_graph(random_biases=True, eps=eps), optimizer)
    assert behind_sinkhorns(shipped.graph) < upper_gradients(shipped)
    sinkhorn_only(monkeypatch)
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
def test_fused_mhc_projection_has_no_upper_bound_gradient_under_every_frontier_optimizer(fused_mhc, name,
                                                                                         monkeypatch):
    """The DeepSeek replicas' `test_mhc_mixing_only_gradients_are_upper_bounds` on V4's mHC block alone (the replica's
    classes and Sinkhorn eps, an MLP body), under each frontier optimizer: beside the parameters upper by
    `OTHER_UPPER_ROWS`, exactly the mixing-only parameters have an upper-bound gradient. The fused projection also feeds
    the gates and keeps its gradient derived. Slice-step issues occur exactly for the same optimizer declarations as on
    the replicas."""
    optimizer = OPTIMIZERS[name]
    shipped = derive_for(fused_mhc, optimizer)
    assert behind_sinkhorns(shipped.graph) < upper_gradients(shipped)
    sinkhorn_only(monkeypatch)
    d = derive_for(fused_mhc, optimizer)
    behind = behind_sinkhorns(d.graph)
    (fused,) = mhc_projections(d.graph)
    assert fused in upstream_params(mixing_logits(d.graph)) - behind
    assert behind and upper_gradients(d) == behind
    assert all(d.delta[t.name] == d.forward[t.name] for t in mixing_logits(d.graph))
    assert_mhc_row_steps(d, name, [fused], d.unresolved)


# per frontier optimizer, the fused mHC projection's one step over its unequal slices (L^-2, L^-1, L^-1): "rule" (each
# row's own step, no premise), "band" (Muon's polar branch: the rule under `ROW_BLOCK_SATURATION`), or the refusal;
# V4.1's own optimizer steps the projection by RMS-matched Muon (`UnitRMS`), which declares no share
MHC_ROW_STEPS = {"adam": "rule", "moonlight": "rule", "muon": "band", "dual": "declares no share (`RowBlocks`)",
                 "hyperp": "manifold's retraction couples them", "deepseek_v41": "declares no share (`RowBlocks`)"}


def assert_mhc_row_steps(d, optimizer, projections, issues):
    """``issues``: the row-block refusals among ``d``'s, checked against `MHC_ROW_STEPS[optimizer]`."""
    expected = MHC_ROW_STEPS[optimizer]
    if expected in ("rule", "band"):
        assert issues == []
        for name in projections:
            assert name not in d.row_steps[1].shifts
            assert (ROW_BLOCK_SATURATION in d.param_stated.get(name, ())) == (expected == "band")
    else:
        assert [issue.params for issue in issues] == [(name,) for name in projections]
        assert all(isinstance(issue, NotDerived) and expected in issue for issue in issues)


def test_eps_sized_on_upper_only_readings_is_stated(fused_mhc):
    """eps is sized at the smallest gradient reading of its run, which needs at each state it reads an attained or lower
    reading (`bound_types.SIZING`). The mixing-only parameters' readings are all upper bounds, and so are the fused
    projection's mixing slice's, though its whole gradient is attained (so `one-sided gradient coefficients` misses
    it): both state `EPS_UPPER_READING`; a parameter no unattained backward cut reaches (`Derivation.unattained_cuts`)
    does not. The projection's short states include the init scale, so a conformance run's damped row of it is open
    (`validate.upper_only_eps`). Sizing them again for Adam from an SGD derivation (`eps_sized_for`) states the same."""
    d = derive_for(fused_mhc, ADAM)
    stated = {name for name, s in d.param_stated.items() if EPS_UPPER_READING in s}
    (fused,) = mhc_projections(d.graph)
    assert fused not in upper_gradients(d)
    assert upper_only_eps(d.params[fused], {GradientScale.INIT}, 1) is not None
    ops = {op.output.name: op for op in d.graph.ops}
    reached = upstream_params([ops[o].inputs[i] for o, i in d.unattained_cuts])
    assert behind_sinkhorns(d.graph) | {fused} <= stated <= reached < set(d.params)
    resized = eps_sized_for(derive_for(fused_mhc, SGD), ADAM)
    assert {name for name, s in resized.param_stated.items() if EPS_UPPER_READING in s} == stated
    short = {name: r.eps_short for name, r in d.params.items()}
    assert {name: r.eps_short for name, r in resized.params.items()} == short


@pytest.fixture
def float64():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)


@pytest.mark.slow
@pytest.mark.parametrize("step", [MUON, Chain(Balanced())], ids=lambda o: o.name)
def test_fused_mhc_slice_deltas_follow_the_rule_along_depth(float64, step):
    """Traced along width and depth, so the projection's fixed rows give unit rows: Muon derives every slice at the rule
    under `ROW_BLOCK_SATURATION` (no issue), and along depth (2-16, through `validate`) the weak slice measures at the
    rule and rejects its gradient-ratio end; under Balanced it is reported zeroed in the limit and measures below the
    rule. The gap-zero slices' ~0.1 depth bias is the base rule's, not the share's, and is not asserted."""
    def build(width, depth):
        return _FusedMHC(width=width, depth=depth)

    def example(_model):
        return (torch.randint(0, 64, (2, 16)),)

    traced = trace(build, example, None, {"idx": "BT"}, axes={"width": (32, 64), "depth": (1, 2)})
    (fused,) = mhc_projections(traced.graph)
    optimizer = MUON if step is MUON else Assignment(
        [(lambda param, _: param.name == fused, step, None), (lambda *_: True, ADAM, None)], "balanced_mhc")
    d = derive_for(traced.graph, optimizer)
    assert fused not in d.row_steps[1].shifts
    split = parts.slices_of(d.graph)
    with scoped(zero_set(d)):
        blocks = dict(parts._slice_gradients(d, optimizer, split, {fused}, parts.RowBlockSteps()))[fused]
    largest = mono_max(g for g, _ in blocks.values())
    gaps = {reader: g - largest for reader, (g, _) in blocks.items()}
    (weak,) = [reader for reader, gap in gaps.items() if gap.get("depth") < 0]
    issues = [i for i in d.row_steps[1].issues if i.params == (fused,)]
    rules = parameterize(d, optimizer)
    if step is MUON:
        assert issues == [] and ROW_BLOCK_SATURATION in d.param_stated[fused] and rules[fused].refused == ()
    else:
        (issue,) = issues
        assert isinstance(issue, NotDerived) and f"{weak} takes no step in the limit" in issue
        assert rules[fused].refused == (str(issue),)

    # Use the six individual seed slopes: module_conformance fits log RMS separately for each seed. Balanced's refused
    # rule is executed as rendered (`_unrefused`) to measure the weak slice below it.
    result = module_conformance(build, example, traced, d, _unrefused(rules), optimizer,
                                ratios={"width": (1, 2, 4), "depth": (2, 4, 8, 16)}, seeds=6)
    (check,) = [c for c in result["depth"] if (c.quantity, c.name) == ("delta", weak)]
    mean = Mean(check.measured, check.se, check.seeds - 1)
    if step is MUON:
        ratio_end = check.engine + float(gaps[weak].get("depth"))
        assert mean.within(check.engine), (weak, mean, check.engine)
        assert mean.rejects(ratio_end, at=check.engine), (weak, mean, ratio_end)
    else:
        assert mean.value + mean.band < check.engine, (weak, mean, check.engine)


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
