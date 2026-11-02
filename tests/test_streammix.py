"""Multi-stream residuals (DeepSeek's mHC) as general primitives: mix, sinkhorn, hyper_residual (and expand's execution).


(a) the rules on tiny graphs (coherent vs orthogonal mixes from provenance, Sinkhorn's bounded-input requirement, the
    multi-stream depth bound, the mixing change acting on the stream's deviation, the solver's ordering);
(b) the executor against closed forms (DeepSeek's Sinkhorn order, the update, the copies);
(c) the torch frontend: an mHC model (an attention and an MLP sublayer per block) traced along width and depth and
    derived under Adam and Muon; the MLA pattern (one rope key per position shared by every head).
"""
from __future__ import annotations

from dataclasses import replace as dc_replace
from fractions import Fraction

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import ADAM, Assumptions, Graph, Mono, parameterize, roles, rules
from tensor_engine.calculus import MUON
from tensor_engine.codegen import generate
from tensor_engine.assumptions import GradientScale
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import ONE, mono_max
from tensor_engine.frontend import FrontendError, _build_check_graph, trace
from tensor_engine.primitives import of
from tensor_engine.primitives.expand import copy_map, expand_copies
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.primitives.mix import mix, mix_values
from tensor_engine.primitives.sinkhorn import Sinkhorn
from tensor_engine.torch_ops import hyper_residual, hyper_update, mix_streams, sinkhorn
from tensor_engine.torch_ops import norm as norm_op
from tensor_engine.solve import (_along_assumptions, _evaluate, attained_grads, derive, derive_for,
                                 resolve_assumptions)
from tensor_engine.torch_model import GraphModel, Shape

L = Mono.of(depth=1)
W = Mono.of(width=1)


# ----- (a) rules -----------------------------------------------------------------------------------------------

class _Ctx:
    channel = "shared"

    def __init__(self, assumptions):
        self.assumptions = assumptions

    def factor(self, op):
        return Mono()

    def require_le(self, *args):
        pass

    def regime(self, *args):
        pass


def _mix_graph(shared: bool):
    """A mix over a growing n whose weights are a coordinatewise function of the values (a slice: sharing their
    random source coordinate by coordinate) or of another random projection of the input."""
    g = Graph()
    vocab, d, n, m = g.dim("vocab"), g.dim("d", width=1), g.dim("n", width=1), g.dim("m")
    x = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False)
    v = g.linear(x, (n, m), "W_v")
    w = g.act(g.slice(v, (n,), "v0") if shared else g.linear(x, (n,), "W_w"), "relu", name="w")
    g.loss(g.linear(g.mix(w, v, n, "mix"), vocab, "head"))
    return g


def test_mix_forward_reads_provenance():
    """Weights from another random projection: E[w_i x_i] = 0 (odd under the values' weight), orthogonal terms (CLT);
    weights a coordinatewise function of the values: a coherent sum (LLN), as a contraction of operands sharing a
    source. (A fresh random projection of the values would not do: its Gaussian part is independent of the values'
    own coordinates, `provenance.source`.)"""
    from tensor_engine.provenance import init_coherence
    assert [c.coherent for c in init_coherence(_mix_graph(False)) if c.kind == "mix"] == [False]
    assert [c.coherent for c in init_coherence(_mix_graph(True)) if c.kind == "mix"] == [True]
    for shared in (False, True):
        assert derive(_mix_graph(shared)).issues == []


def test_mix_rules_compute_from_the_claims():
    g = Graph()
    n, m = g.dim("n", width=1), g.dim("m", width=1)
    y = g.mix(g.input("w", (n,), encoding="dense"), g.input("x", (n, m), encoding="dense"), n, "y")
    op = y.producer
    ws, xs, gs = Mono.of(width=-1), Mono(), Mono.of(width=-1)
    assert of(op).forward(op, [ws, xs], None, _Ctx(Assumptions(init_coherent=()))) == [Mono.of(width="1/2") + ws]
    assert of(op).forward(op, [ws, xs], None, _Ctx(Assumptions(init_coherent=(op.output,)))) == [Mono.of(width=1) + ws]
    # change: aligned over n (activation_alignment)
    assert of(op).delta(op, [ws, xs], [ws, None], None, _Ctx(Assumptions())) == [Mono.of(width=1) + ws]
    # backward: the values get s w g; the weights a sum over m (aligned in training, CLT at init)
    gw, gx = of(op).backward(op, [ws, xs], gs, None, Mono(), Assumptions())
    assert gx == gs + ws and gw == gs + Mono.of(width=1)
    gw0, _ = of(op).backward(op, [ws, xs], gs, None, Mono(), Assumptions(gradient_scale="init"))
    assert gw0 == gs + Mono.of(width="1/2")


def test_mix_weights_shape_errors():
    g = Graph()
    n, m = g.dim("n"), g.dim("m", width=1)
    x = g.input("x", (n, m), encoding="dense")
    with pytest.raises(ValueError, match="summed dims"):
        g.mix(g.input("w", (m,), encoding="dense"), x, m, "bad")


def test_sinkhorn_requires_bounded_logits():
    """Like softmax, the projection needs O(1) logits: a logit growing with width is refused."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    x = g.linear(g.input("tokens", vocab), d, "embed")
    logits = g.linear(x, (n, n), "W", scale=Mono.of(width="1/2"))        # an O(sqrt(width)) logit, fixed
    b = g.sinkhorn(logits, n, n, "B", eps=0)
    g.loss(g.linear(g.mix(b, g.linear(x, (n, n, d), "V"), (n, n), "y"), vocab, "head"))
    d_ = derive(g)
    assert d_.params["W"].sigma.get("width") <= -1                         # the engine shrinks W to keep logits O(1)


def test_hyper_residual_needs_a_substochastic_product_bound():
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    X = g.stream(g.expand(g.linear(g.input("tokens", vocab), d, "embed"), (n, d), "copies"), "s", depth=L)
    c = g.act(g.linear(X, (n,), "Wc"), "sigmoid", name="c")
    m = g.act(g.linear(X, (n, n), "Wm"), "sigmoid", name="m")            # not doubly stochastic
    with pytest.raises(ValueError, match="mixing_bound"):
        g.hyper_residual(X, m, c, g.mix(c, X, n, "read"), "res")


def _assert_sinkhorn_reads_unknown(d):
    """No issue, and every Sinkhorn read is neither vanishing nor attained nondegenerate (`Derivation.regimes`): its
    backward is an upper bound only (`SINKHORN_STEP_DERIVATIVE.unattained`), so no scale of the logits is attained and
    the read is never enforced."""
    assert d.issues == []
    reads = [read for read in d.reads if read.kind == "sinkhorn"]
    assert reads and {d.regimes()[read] for read in reads} == {"unknown"}
    assert not any(read.enforced for read in reads)


def test_hyper_residual_derived_multiplier_and_depth_rules():
    for opt in (ADAM, MUON):
        d = derive_for(conformance_graph(), opt)
        _assert_sinkhorn_reads_unknown(d)
        assert d.factors["res"] == Mono.of(depth=-1)
        assert d.params["W_res"].sigma == Mono.of(width=-1)
        assert d.params["W_res"].mu == Mono.of(width=-1)
        assert d.params["W_down"].sigma == Mono.of(width="-1/2")
        assert d.params["W_post"].mu == Mono.of(width=-1)
    d = derive_for(conformance_graph(), ADAM, init_independent_of=("depth",))
    _assert_sinkhorn_reads_unknown(d)
    assert d.params["W_res"].sigma == Mono.of(width=-1)


def test_hyper_residual_structural_tie_selects_the_stated_prop_policy():
    """The graph-derived selector makes the stated PROP policy aligned for tied blocks and independent otherwise."""
    graphs = [conformance_graph(), conformance_graph()]
    block = roles.blocks(graphs[1])["stream"]
    graphs[1].tie_depth(*{op.param.name for op in block.ops if op.param is not None})
    untied, tied = (derive_for(g, ADAM) for g in graphs)
    assert untied.assumptions.depth_tied == ()
    assert tied.assumptions.depth_tied == ("res",)

    cases = (
        (untied, rules.Coherence.INDEPENDENT, Mono.of(depth="-1/2")),
        (tied, rules.Coherence.ALIGNED, Mono()),
    )
    for derivation, coherence, expected in cases:
        op = next(op for op in derivation.graph.ops if op.kind == "hyper_residual")
        is_tied = rules.stream_depth_tied(op, derivation.assumptions)
        assert rules.depth_coherence(rules.Channel.PROP, is_tied) == coherence
        ctx = _Ctx(derivation.assumptions)
        ctx.channel = rules.Channel.PROP
        assert of(op).delta(
            op, [Mono()] * 4, [None, None, None, Mono.of(depth=-1)], None, ctx
        ) == [expected]

    # A solver-visible consequence of the selected independent/aligned depth reading (the read gate's gradient is
    # first order in the streams' deviation from copies, `copies`).
    assert untied.params["W_pre"].grad == Mono.of(depth=-2)
    assert tied.params["W_pre"].grad == Mono.of(depth=-1)


def test_hyper_residual_matches_a_residual_without_mixing_structure():
    d = derive_for(conformance_graph(scale=Mono()), ADAM)
    _assert_sinkhorn_reads_unknown(d)
    assert (d.params["W_down"].sigma, d.params["W_down"].mu) == (
        Mono.of(depth=-1, width="-1/2"), Mono.of(depth=-1, width=-1))

def test_mixing_change_acts_on_the_deviation():
    """Streams started as copies (an expand along the stream dim) are on a copy flow (`copies`): the copies exact, the
    stream deviating through the per-stream gates; the mixing's change reads that deviation (`ctx.deviation`)."""
    from tensor_engine import copies
    g = conformance_graph()
    assert of(g.tensors["copies"].producer).copy_axes(g.tensors["copies"].producer) == (0,)
    (flow,) = copies.flows(g)
    assert flow.axis == "n" and "copies" in flow.exact and {"stream", "res"} <= flow.derived - flow.exact
    d = derive_for(g, ADAM)
    assert d.deviation[("res", "n")] == Mono.of(depth=-1)


def test_mixing_parameters_are_ordered_after_the_write():
    from tensor_engine.solve import _objective_order
    g = conformance_graph()
    order = [str(v) for v in _objective_order(g, set())]
    assert order.index("alpha[res]") < order.index("sigma[W_res]") < order.index("mu[S_res]")
    assert order.index("mu[W_down]") < order.index("alpha[res]")
    assert order.index("mu[W_pre]") < order.index("alpha[res]")     # the read vector is upstream of the branch


# ----- (b) execution ---------------------------------------------------------------------------------------------

def test_sinkhorn_follows_deepseeks_kernel_order():
    torch.manual_seed(0)
    logits = torch.randn(3, 5, 4, 4)
    eps = 0.0
    x = logits.softmax(-1)
    x = x / x.sum(-2, keepdim=True)
    for _ in range(19):
        x = x / x.sum(-1, keepdim=True)
        x = x / x.sum(-2, keepdim=True)
    p = sinkhorn(logits, eps=eps)
    assert torch.allclose(p, x)
    assert torch.allclose(p.sum(-2), torch.ones(3, 5, 4), atol=1e-5)          # columns: exact up to eps
    assert torch.allclose(p.sum(-1), torch.ones(3, 5, 4), atol=1e-3)          # rows: approximately
    assert torch.equal(sinkhorn(logits, eps=eps), p)
    # near-converged entries within [1/(n kappa^2), kappa^2/n] (numeric; the proved bound is claims.SINKHORN_EXECUTED)
    kappa = (logits.amax((-1, -2)) - logits.amin((-1, -2))).exp()[..., None, None]
    assert (p >= 1 / (4 * kappa ** 2) - 1e-6).all() and (p <= kappa ** 2 / 4 + 1e-6).all()


@pytest.mark.parametrize("eps", [0.0, 1e-6])
def test_executed_sinkhorn_is_exactly_row_logit_gauge_invariant(eps):
    """The initial row softmax removes one additive constant per logits row, including with positive epsilon."""
    torch.manual_seed(11)
    logits = torch.randn(3, 4, 4, dtype=torch.float64)
    row_shift = torch.randn(3, 4, 1, dtype=torch.float64)
    actual = sinkhorn(logits + row_shift, iters=5, eps=eps)
    expected = sinkhorn(logits, iters=5, eps=eps)
    assert torch.allclose(actual, expected, rtol=2e-14, atol=2e-14)


def test_positive_eps_executed_sinkhorn_has_no_column_logit_gauge():
    """Finite positive-epsilon Sinkhorn does not inherit exact Sinkhorn's additive column-logit gauge."""
    logits = torch.tensor([[0.2, -0.4], [0.7, 0.1]], dtype=torch.float64)
    column_shift = torch.tensor([[0.3, -0.2]], dtype=torch.float64)
    base = sinkhorn(logits, iters=2, eps=0.02)
    shifted = sinkhorn(logits + column_shift, iters=2, eps=0.02)
    assert torch.linalg.vector_norm(shifted - base).item() > 1e-6


def test_copied_stream_mixing_gradient_is_column_constant_not_a_row_softmax_gauge():
    """Copied sources make the mixing cotangent constant over sources, not targets. Exact column normalisation
    kills it; positive epsilon retains a nonzero row-centred logit gradient."""
    torch.manual_seed(41)
    n, d = 3, 5
    stream = torch.randn(d, dtype=torch.float64).expand(n, d).clone()
    upstream = torch.randn(n, d, dtype=torch.float64)
    logits = torch.randn(n, n, dtype=torch.float64, requires_grad=True)
    mixing = sinkhorn(logits, iters=4, eps=1e-3)
    loss = (mix_streams(mixing, stream) * upstream).sum()
    mixing_grad, logit_grad = torch.autograd.grad(loss, (mixing, logits))

    assert torch.allclose(mixing_grad, mixing_grad[:1].expand_as(mixing_grad), atol=1e-14, rtol=0)
    assert not torch.allclose(mixing_grad, mixing_grad[:, :1].expand_as(mixing_grad), atol=1e-14, rtol=0)
    assert torch.allclose(logit_grad.sum(dim=-1), torch.zeros(n, dtype=torch.float64), atol=1e-14, rtol=0)
    assert logit_grad.square().sum().item() > 1e-16

    exact_logits = logits.detach().clone().requires_grad_()
    exact_loss = (mix_streams(sinkhorn(exact_logits, iters=4, eps=0), stream) * upstream).sum()
    (exact_grad,) = torch.autograd.grad(exact_loss, exact_logits)
    assert exact_grad.abs().max().item() < 1e-14


@pytest.mark.parametrize("state", ["uniform", "diagonal"])
def test_permutation_symmetric_logits_keep_a_contracting_copy_defect_only_with_positive_eps(state):
    """Copies are identical, so the loss sees the mixing only through its column sums. At permutation-symmetric logits
    exact normalisation makes the response exactly zero for every iteration count; with eps > 0 the symmetry does not
    (the column sums are s / (s + eps)), and the response is a nonzero defect contracting per iteration (eps C rho^(K-1);
    docs/research/spectral_view.md 1.5)."""
    n = 4
    z0 = torch.zeros(n, n, dtype=torch.float64) if state == "uniform" else 0.7 * torch.eye(n, dtype=torch.float64)
    h = torch.randn(n, dtype=torch.float64, generator=torch.Generator().manual_seed(5))

    def response(iters, eps):
        z = z0.clone().requires_grad_()
        (sinkhorn(z, iters, eps).sum(-2) * h).sum().backward()
        return z.grad.abs().max().item()

    assert [response(k, 0.0) for k in (1, 2, 3, 4, 5)] == [0.0] * 5
    defect = [response(k, 1e-2) for k in (1, 2, 3, 4, 5)]
    assert all(value > 0 for value in defect)
    assert all(later < 0.1 * earlier for earlier, later in zip(defect, defect[1:]))


def test_sinkhorn_states_the_copy_defect_by_the_iteration_declaration():
    g = Graph()
    n = g.dim("n")
    logits = g.input("logits", (n, n), encoding="dense")
    exact = g.sinkhorn(logits, n, n, "exact", eps=0).producer
    regularised = g.sinkhorn(logits, n, n, "regularised", eps=1e-6, iters=7).producer
    primitive = Sinkhorn()
    names = lambda op, a=None: {s.name: s.statement for s in primitive.stated(op, a)}      # noqa: E731
    assert not {name for name in names(exact) if "iteration" in name}
    fixed = names(regularised)
    assert "declared Sinkhorn iteration growth" not in fixed
    assert "K=7" in fixed["fixed Sinkhorn iteration count"]
    assert "sinkhorn_column_sum_sensitivity" in fixed["fixed Sinkhorn iteration count"]
    assert "row sum" in fixed["Sinkhorn marginal contraction"] and "not formalised" in fixed["Sinkhorn marginal contraction"]
    declared = names(regularised, Assumptions(sinkhorn_defect_decay=Mono.of(width="1/2")))
    assert "fixed Sinkhorn iteration count" not in declared
    assert "width: 1/2" in declared["declared Sinkhorn iteration growth"]


def test_sinkhorn_defect_bound_reads_the_matrix_size_from_structure():
    """The eps-tightened defect bound (claims.SINKHORN_EXECUTED) needs the size factors constant: a fixed-size matrix
    gets it, a width-growing one the whole-change bound, said in its mixing statement. Neither states an assumption
    about the size; the growing one, whose copy defect the whole gradient bounds, states none about the iteration
    count either."""
    g = Graph()
    fixed, growing = g.dim("n"), g.dim("m", width=1)
    ops = [g.sinkhorn(g.input(f"z_{d.name}", (d, d), encoding="dense"), d, d, f"B_{d.name}", eps=1e-6).producer
           for d in (fixed, growing)]
    stated = [tuple(s.name for s in Sinkhorn().stated(op)) for op in ops]
    assert stated[0] == ("bounded sinkhorn logits", "Sinkhorn marginal contraction", "positive sinkhorn epsilon transfer",
                         "fixed Sinkhorn iteration count")
    assert stated[1] == ("bounded sinkhorn logits", "Sinkhorn marginal contraction", "positive sinkhorn epsilon transfer")
    declared = Sinkhorn().stated(ops[1], Assumptions(sinkhorn_defect_decay=Mono.of(width=1)))
    assert "declared Sinkhorn iteration growth" in {s.name for s in declared}      # the bound the decay supplies
    tight, whole = (Sinkhorn().mixing_bound(op, op.attrs["rows"].name, Mono.of(depth=1)) for op in ops)
    assert tight.defect == Mono.of(depth=-1) and "the matrix size is constant" in tight.stated.statement
    assert whole.defect == ONE and "the whole-change bound is used" in whole.stated.statement


@pytest.mark.parametrize("bad", [Mono.of(width=-1), "width", None])
def test_sinkhorn_defect_decay_must_be_positive_exponents(bad):
    with pytest.raises(ValueError, match="sinkhorn_defect_decay"):
        Assumptions(sinkhorn_defect_decay=bad)


@pytest.mark.parametrize("random_biases", [False, True])
def test_declared_sinkhorn_iteration_growth_contracts_the_mixing_gradient(random_biases):
    """With a fixed iteration count the copy rule's source-constant term is eps + cotangent (L^-1 L^0: eps * L fixed),
    no longer the raw gradient (L^0); a declared growth contracts it further, below the copies' first-order centered
    part (L^-1), which then sets the logits' gradient and so Adam's epsilon either way."""
    def scales(eps, decay):
        d = derive_for(conformance_graph(random_biases=random_biases, eps=eps), ADAM,
                       Assumptions(sinkhorn_defect_decay=decay))
        r = parameterize(d, ADAM)
        return {name: (str(d.params[name].grad_out), str(r[name].eps)) for name in ("W_res", "S_res")}

    assert scales(1e-6, Mono()) == scales(1e-6, Mono.of(width="1/2")) == {name: ("L^-1", "L^-1")
                                                                           for name in ("W_res", "S_res")}


def test_sinkhorn_defect_decay_is_refused_where_it_cannot_apply():
    exact = conformance_graph(eps=0.0)
    with pytest.raises(DerivationError, match="no Sinkhorn with eps > 0"):
        derive_for(exact, ADAM, Assumptions(sinkhorn_defect_decay=Mono.of(width=1)))
    with pytest.raises(DerivationError, match="not a scaling axis"):
        derive_for(conformance_graph(eps=1e-6), ADAM, Assumptions(sinkhorn_defect_decay=Mono.of(batch=1)))


@pytest.mark.parametrize("rates, expected", [({"width": Fraction(2), "depth": Fraction(1)}, Mono.of(t=2)),
                                              ({"depth": Fraction(1)}, Mono())])
def test_sinkhorn_defect_decay_projects_onto_the_sampled_ray(rates, expected):
    graph = conformance_graph(eps=1e-6)
    assumptions = Assumptions(sinkhorn_defect_decay=Mono.of(width=1))
    projected = graph.along(rates)
    along = _along_assumptions(resolve_assumptions(graph, assumptions), rates, graph, projected)
    assert along.sinkhorn_defect_decay == expected


@pytest.mark.parametrize("grows", [False, True])
def test_copy_rule_source_constant_takes_the_eps_scale_minus_the_declared_decay(grows):
    g = Graph()
    n = g.dim("n", width=1) if grows else g.dim("n")
    op = g.sinkhorn(g.input("logits", (n, n), encoding="dense"), n, n, "B", eps=1e-6).producer
    gradient, change, eps_scale, decay = Mono(), Mono.of(depth=-1), Mono.of(depth=-1), Mono.of(width="1/2")
    undeclared = Sinkhorn._source_constant(op, gradient, change, eps_scale, Mono())
    declared = Sinkhorn._source_constant(op, gradient, change, eps_scale, decay)
    if grows:
        assert undeclared == [gradient] and declared == [gradient + eps_scale - decay]
    else:
        assert [term - decay for term in undeclared] == declared


def _init_reading(graph):
    d = derive_for(graph, ADAM, init_independent_of=())
    return _evaluate(graph, d.scales, dc_replace(d.assumptions, gradient_scale=GradientScale.INIT), d.evaluated_factors)


def _mhc_block(g, X, n, d, tag=""):
    """One mHC sublayer on the stream ``X``: read gate, write gate and Sinkhorn mixing from its norm."""
    xh = g.norm(X, "xh" + tag, gain=False)
    A = g.act(g.linear(xh, (n,), "W_pre" + tag), "sigmoid", name="A" + tag)
    C = g.act(g.linear(xh, (n,), "W_post" + tag), "sigmoid", name="C" + tag)
    B = g.sinkhorn(g.linear(xh, (n, n), "W_res" + tag), n, n, "B" + tag, eps=1e-6)
    branch = g.linear(g.norm(g.mix(A, X, n, "read" + tag), "ln" + tag), d, "W_down" + tag)
    return g.hyper_residual(X, B, C, branch, "res" + tag)


def _norm_read_stream(final_norm: bool, chained: bool = False) -> Graph:
    """One mHC sublayer per block; the stream is read through norms, and at its end through a norm or (not) directly;
    ``chained``: it continues into a second stream of one block (depth-constant)."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    X = g.stream(g.expand(g.linear(g.input("tokens", vocab), d, "embed"), (n, d), "copies"), "stream", depth=L)
    X = _mhc_block(g, X, n, d)
    if chained:
        X = _mhc_block(g, g.stream(X, "stream2", depth=ONE), n, d, "2")
    pre = g.act(g.linear(g.norm(X, "xf", gain=False), (n,), "W_head_pre"), "sigmoid", name="head_pre")
    y = g.mix(pre, X, n, "collapse")
    g.loss(g.linear(g.norm(y, "ln_f") if final_norm else y, vocab, "head"))
    return g


def test_radial_stream_gradient_identity_holds_on_the_executed_updates():
    """claims.RADIAL_STREAM_GRADIENT on the executed ops: a stream of mHC updates (`torch_ops.hyper_update`, Sinkhorn
    mixing) read only through norms has <G_l, X_l> = -sum_(m >= l) <G_(m+1), write_m> to roundoff, and the sum is not
    trivially zero."""
    torch.manual_seed(3)
    n, d, blocks = 4, 16, 5
    dt = torch.float64

    def norm(x):
        return x / x.pow(2).mean().sqrt()
    weights = [(torch.randn(n * n, n * d, dtype=dt) / d, torch.randn(n, n * d, dtype=dt) / d,
                torch.randn(d, d, dtype=dt) / d ** 0.5) for _ in range(blocks)]
    head = torch.randn(n * d, dtype=dt)
    streams, writes = [torch.randn(d, dtype=dt).expand(n, d).clone().requires_grad_()], []
    for w_res, w_post, w_down in weights:
        X = streams[-1]
        xh = norm(X.flatten())
        mixing = sinkhorn((w_res @ xh).reshape(n, n), 20, 1e-6)
        write, branch = 2 * torch.sigmoid(w_post @ xh), torch.tanh(w_down @ norm(X.mean(0)))
        writes.append(write[:, None] * branch)
        streams.append(hyper_update(X, mixing, write, branch))
        streams[-1].retain_grad()
    (head @ norm(streams[-1].flatten())).pow(2).backward()
    for first in range(blocks):
        radial = (streams[first].grad * streams[first]).sum()
        later = -sum((streams[m + 1].grad * writes[m]).sum() for m in range(first, blocks))
        assert abs(radial.item()) > 1e-3
        assert abs((radial - later).item()) < 1e-12 * abs(radial.item())


def _radial_parts(blocks: int, continuations: int, seed: int) -> tuple[float, float, float]:
    """An executed mHC stream of ``blocks`` blocks (1/L writes, `torch_ops.hyper_update`, Sinkhorn mixing, every read
    through `torch_ops.norm`) whose final state continues into ``continuations`` plain residual streams of one block
    each (a fork for two), all read through norms: (<G_1, A_0 x_0>, minus the stream's own writes' terms, minus the
    continuations')."""
    torch.manual_seed(seed)
    n, d, dt = 4, 32, torch.float64

    def norm(x):
        return norm_op(x, tuple(range(x.dim())))
    X = torch.randn(d, dtype=dt).expand(n, d).clone()
    states, writes, moved = [], [], None
    for _ in range(blocks):
        w_res, w_post, w_down = (torch.randn(n * n, n * d, dtype=dt) / (n * d) ** .5,
                                 torch.randn(n, n * d, dtype=dt) / (n * d) ** .5, torch.randn(d, d, dtype=dt) / d ** .5)
        xh = norm(X.flatten())
        mixing = sinkhorn((w_res @ xh).reshape(n, n), 20, 1e-6)
        write, branch = 2 * torch.sigmoid(w_post @ xh), (w_down @ norm(X.mean(0))) / blocks
        if moved is None:          # A_0 x_0 as its own leaf: the transported part the engine reads
            moved = mix_streams(mixing, X).detach().requires_grad_()
            X = moved + (hyper_update(X, mixing, write, branch) - mix_streams(mixing, X)).detach()
        else:
            X = hyper_update(X, mixing, write, branch)
        writes.append(write[:, None] * branch)
        X.retain_grad()
        states.append(X)
    ends, branch_writes = [], []
    for _ in range(continuations):
        w = torch.randn(n * d, n * d, dtype=dt) / (n * d) ** .5
        branch_writes.append((w @ norm(X.flatten())).reshape(n, d))
        ends.append(X + branch_writes[-1])
        ends[-1].retain_grad()
    loss = sum((torch.randn(n * d, dtype=dt) @ norm(Y.flatten())).pow(2) for Y in ends or [X])
    loss.backward()
    own = -sum((s.grad * w).sum() for s, w in zip(states, writes)).item()
    later = -sum((Y.grad * w).sum() for Y, w in zip(ends, branch_writes)).item()
    return (moved.grad * moved).sum().item(), own, later


@pytest.mark.parametrize("continuations", [1, 2])
def test_a_continued_streams_transported_gradient_keeps_the_continuations_writes(continuations):
    """Executed float64 (claims.RADIAL_STREAM_GRADIENT on a chain and a fork): <G_1, A_0 x_0> is minus every later write,
    the continuations' included, to roundoff. From L = 4 to 32 the stream's own writes' part shrinks like independent
    blocks (L^-1/2: a ratio of 0.35; below 0.6 here) while a depth-constant continuation's does not (ratio within
    [0.5, 2], seed noise of products of Gaussians), and at L = 32 it dominates: the continued stream's radial part is
    L^0 at init (the engine's sum over the chain), not its own stream's L^-1/2."""
    import numpy as np
    seeds = range(24)
    rms = {}
    for blocks in (4, 32):
        parts = np.array([_radial_parts(blocks, continuations, seed) for seed in seeds])
        assert np.allclose(parts[:, 0], parts[:, 1] + parts[:, 2], rtol=1e-9, atol=0)
        rms[blocks] = np.sqrt((parts ** 2).mean(0))
    _, own, later = rms[32] / rms[4]
    assert own < 0.6 and 0.5 < later < 2 and rms[32][2] > 1.5 * rms[32][1]


def test_a_fork_reads_every_continuation_whatever_the_build_order():
    """A stream forking into two streams (one depth-constant, one of depth L) sums both continuations' writes: its
    mixing gradient is L^0 at init in either build order (before: the last-built continuation only, L^-1/2)."""
    def fork(order):
        g = Graph()
        vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
        X = g.stream(g.expand(g.linear(g.input("tokens", vocab), d, "embed"), (n, d), "copies"), "stream", depth=L)
        X = _mhc_block(g, X, n, d)
        outs = []
        for name, depth in order:
            Y = _mhc_block(g, g.stream(X, name, depth=depth), n, d, name)
            y = g.mix(g.act(g.linear(g.norm(Y, "xf" + name, gain=False), (n,), "W_head" + name), "sigmoid",
                            name="pre" + name), Y, n, "collapse" + name)
            outs.append(g.linear(g.norm(y, "ln_f" + name), vocab, "head" + name))
        g.loss(g.add(outs[0], outs[1], "sum"))
        return g
    for order in ((("sA", ONE), ("sB", L)), (("sA", L), ("sB", ONE))):
        assert _init_reading(fork(order)).grad["B"].get("depth") == 0


def test_streams_without_a_linear_update_or_continued_mid_stream_are_not_radial():
    """Only updates declaring a linear transport plus a write (`Primitive.radial_terms`) and continuations from the
    stream's final state keep the radial reading: a continuation into an nGPT-normalised stream, or one started from
    the stream's first state, leaves the stream out."""
    from tensor_engine import copies
    from tensor_engine.onset import invariances

    def graph(kind):
        g = Graph()
        vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
        X0 = g.stream(g.expand(g.linear(g.input("tokens", vocab), d, "embed"), (n, d), "copies"), "stream", depth=L)
        X = _mhc_block(g, X0, n, d)
        Y = g.stream(X0 if kind == "first" else X, "s2", depth=ONE)
        Y = g.residual(Y, g.linear(g.norm(Y, "pn", gain=False), (n, d), "W_plain"), "pres",
                       normalized="alpha" if kind == "ngpt" else None)
        ends = [Y] if kind != "first" else [Y, X]
        g.loss(g.add(*[g.linear(g.norm(g.mix(g.act(g.linear(g.norm(E, f"xf{i}", gain=False), (n,), f"W_h{i}"),
                                                         "sigmoid", name=f"p{i}"), E, n, f"c{i}"), f"lf{i}"),
                                 vocab, f"head{i}") for i, E in enumerate(ends)], "sum") if len(ends) > 1 else
               g.linear(g.norm(g.mix(g.act(g.linear(g.norm(Y, "xf", gain=False), (n,), "W_h"), "sigmoid", name="p"),
                                     Y, n, "c"), "lf"), vocab, "head"))
        return g
    expected = {"plain": {"stream": ("s2",), "s2": ()}, "ngpt": {}, "first": {"s2": ()}}
    for kind, radial in expected.items():
        g = graph(kind)
        assert copies.radial_streams(g, invariances(g)[0]) == radial


def _plain_stream(end: str) -> Graph:
    """A residual stream read through norms whose final state is a loss input (``end`` "loss"), a returned output read
    by a norm ("returned") or read only by a norm ("norm")."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    X = g.stream(g.linear(g.input("tokens", vocab), d, "embed"), "stream", depth=L)
    X = g.residual(X, g.linear(g.norm(X, "ln"), d, "W"), "res")
    g.loss(X if end == "loss" else g.linear(g.norm(X, "ln_f"), vocab, "head"))
    if end == "returned":
        g.return_inputs.append(X)
    return g


def test_a_stream_update_forgets_distant_deviations_by_its_transports_contraction():
    """A multi-stream update's `mixing_bound` over its stream axis is its Sinkhorn mixing's (contracting), from which
    `copies.distant_reads` derives the readers outside its block; a plain residual transports by none."""
    from tensor_engine import copies
    g = conformance_graph()
    op = g.tensors["res"].producer
    bound = of(op).mixing_bound(op, "n")
    assert bound.contracting and bound.stated == op.attrs["mixing_bound"] and of(op).mixing_bound(op, "d") is None
    assert copies.distant_reads(g) == {("xf", 0), ("collapse", 1)}
    plain = _plain_stream("norm")
    assert of(plain.tensors["res"].producer).mixing_bound(plain.tensors["res"].producer, "d") is None
    assert not copies.distant_reads(plain)


def test_radial_streams_are_those_read_only_through_scale_invariant_readers():
    """A loss input or a returned output reads the stream's scale, like a reader that is not scale-invariant."""
    from tensor_engine import copies
    from tensor_engine.onset import invariances
    for final_norm, chained, expected in ((True, False, {"stream": ()}), (False, False, {}),
                                          (True, True, {"stream": ("stream2",), "stream2": ()}), (False, True, {})):
        g = _norm_read_stream(final_norm, chained)
        assert copies.radial_streams(g, invariances(g)[0]) == expected
    for end, expected in (("norm", {"stream": ()}), ("loss", {}), ("returned", {})):
        g = _plain_stream(end)
        assert copies.radial_streams(g, invariances(g)[0]) == expected, end


def test_a_stream_continuing_into_another_reads_the_later_streams_writes_too():
    """The stream's radial part sums every later write of the chain: through a degree-one start op the first stream's
    last state is not scale-invariant, its gradient's radial part is minus the second stream's writes. With a second
    stream of one depth-constant block that write term is L^0, so the first stream's mixing gradient is L^0 at init
    (its own depth sum alone would read L^-1/2)."""
    d = _init_reading(_norm_read_stream(True, chained=True))
    assert d.grad["B"].get("depth") == 0 and d.grad["B2"].get("depth") == 0
    assert _init_reading(_norm_read_stream(True)).grad["B"].get("depth") == Fraction(-1, 2)


@pytest.mark.parametrize("eps", [0.0, 1e-6])
def test_copied_stream_res_path_reads_radial_and_reports_the_attained_second_order_part(eps):
    """At the init reading the mixing's gradient is the radial depth sum of the writes' terms, sqrt(L) * (L^-1 n^-1/2)
    (was L^0, stream-gradient independence); the res logits' gradient is reported as an upper bound (the first-order
    source-centered part and, for eps > 0, the column defect at eps + cotangent) over its attained, doubly centered
    part <c_k, X_j - mean X>: n^-3/2 L^-2 (the attn rows of DeepSeek's res chain, findings 2026-10-31)."""
    d = _init_reading(conformance_graph(eps=eps))
    assert d.grad["B"] == Mono.of(depth="-1/2", width="-1/2")
    bound = Mono.of(depth=-1, width=-1)
    assert d.grad["S_res"] == (bound if eps == 0 else mono_max([bound, Mono.of(depth="-3/2", width="-1/2")]))
    attained = attained_grads(d)
    assert attained[("grad", "S_res")] == attained[("param", "S_res")] == Mono.of(depth=-2, width="-3/2")
    assert ("grad", "B") not in attained


def test_the_attained_reading_is_computed_on_request_not_by_every_evaluation(monkeypatch):
    """`solve.attained_grads` runs the attained backward pass for `validate`; an evaluation (run in every propagation
    fixed-point iteration) does not."""
    from tensor_engine import solve
    attained = []
    backward = solve._backward

    def recording(*args, symmetry=None, **kwargs):
        attained.append(symmetry is not None and symmetry.attained)
        return backward(*args, symmetry=symmetry, **kwargs)
    monkeypatch.setattr(solve, "_backward", recording)
    d = _init_reading(conformance_graph())
    assert attained and not any(attained)
    assert attained_grads(d) and attained[-1]


def test_a_gradient_without_attained_terms_is_compared_as_its_bound(monkeypatch):
    """A tensor whose attained backward gives no term, and a parameter none of whose uses gets one, are both absent from
    `solve.attained_grads` (compared as a point at the bound), never open below."""
    from tensor_engine import solve
    backward = solve._backward

    def dropping(graph, *args, symmetry=None, **kwargs):
        grad, rest = backward(graph, *args, symmetry=symmetry, **kwargs)
        if symmetry is not None and symmetry.attained:
            grad[graph.tensors["S_res"]] = None
        return grad, rest
    graph = conformance_graph()
    d = _init_reading(graph)
    monkeypatch.setattr(solve, "_backward", dropping)
    attained = attained_grads(d)
    assert ("grad", "S_res") not in attained and ("param", "S_res") not in attained
    assert attained[("grad", "W_res")] != d.grad["W_res"]
    assert "Sinkhorn marginal contraction" in {s.name for s in d.stated}


@pytest.mark.parametrize("axis", ["width", "depth"])
def test_mhc_res_path_conforms_to_the_attained_interval(axis):
    """Measured, the res logits' gradient is second order in the copy deviations (n^-3/2 along width, L^-1.4 here along
    depth) and the mixing's gradient radial (L^-1/2): inside the engine's [attained, bound] at the conformance
    tolerance. Before: the raw Sinkhorn gradient (n^-1/2, L^0) and the independence reading of <g, X> (L^0)."""
    from tensor_engine.validate import conformance
    checks = conformance(conformance_graph(eps=1e-6), ADAM, axis, ratios=(1, 2, 4, 8),
                         base={"vocab": 64, "d": 32, "n": 4, "d_ff": 64}, base_depth={"stream": 2}, batch=4, seq=8,
                         seeds=4, init_independent_of=())
    res = {(c.quantity, c.name): c for c in checks if c.name in ("W_res", "S_res", "B", "xh")
           and c.quantity in ("grad", "param")}
    assert len(res) == 6
    assert all(res[q, name].bound is not None for q in ("grad", "param") for name in ("W_res", "S_res"))
    assert not [str(c) for c in res.values() if c.exceeds(0.25)]


def test_float32_measures_a_copy_cancelled_logit_gradient_at_its_rounding_floor():
    """The res logits' gradient of near-copies is the doubly centered part, second order in the copies' deviation; the
    copy-constant cotangent the Sinkhorn's marginals cancel leaves a float32 residue of the order of u |cotangent| (u =
    2^-24), which is what float32 measures once the second-order part falls below it (DeepSeek's MoE sublayers along
    depth: float32 -0.76, float64 -1.81, findings 2026-10-31). Float64 resolves it."""
    gen = torch.Generator().manual_seed(0)
    n, d = 4, 256
    x, g, logits = torch.randn(d, generator=gen), torch.randn(d, generator=gen), 0.1 * torch.randn(n, n, generator=gen)
    noise = torch.randn(2, n, d, generator=gen)

    def logit_grad(deviation, dtype):
        X = (x + deviation * noise[0]).to(dtype)
        G = (g + deviation * noise[1]).to(dtype)
        z = logits.to(dtype).detach().clone().requires_grad_()
        (mix_streams(sinkhorn(z, 20, 1e-6), X) * G).sum().backward()
        return z.grad.double().norm().item()
    cotangent = (x @ g).abs().item()
    for deviation in (1e-1, 1e-2):
        assert logit_grad(deviation, torch.float32) == pytest.approx(logit_grad(deviation, torch.float64), rel=1e-2)
    exact, measured = logit_grad(1e-5, torch.float64), logit_grad(1e-5, torch.float32)
    assert exact < 1e-3 * 2 ** -24 * cotangent < measured < 1e3 * 2 ** -24 * cotangent


@pytest.mark.parametrize("iters", [1, 2, 5, 20])
def test_finite_sinkhorn_obeys_schur_bound(iters):
    torch.manual_seed(10 + iters)
    m = sinkhorn(torch.randn(12, 5, 5) * 2, iters=iters)
    bound = m.sum(-1).amax(-1).sqrt()
    assert torch.all(torch.linalg.matrix_norm(m, ord=2) <= bound + 1e-6)

    x = torch.randn(12, 5, 7)
    x = x - x.mean(-2, keepdim=True)
    mixed = mix_streams(m, x)
    centered = mixed - mixed.mean(-2, keepdim=True)
    ratio = centered.norm(dim=(-2, -1)) / x.norm(dim=(-2, -1))
    assert torch.all(ratio <= bound + 1e-6)


def test_hyper_residual_reports_the_executed_mixing():
    exact = derive_for(conformance_graph(eps=0.0), ADAM)
    assert "finite Sinkhorn mixing" in {s.name for s in exact.stated}
    positive = conformance_graph(eps=1e-6)
    derived = derive_for(positive, ADAM)
    assert derived.issues == []
    assert "finite Sinkhorn mixing with eps" in {s.name for s in derived.stated}


@pytest.mark.parametrize("iters", [1, 2, 20])
@pytest.mark.parametrize("eps", [0.0, 1e-6])
def test_finite_sinkhorn_depth_products_have_uniform_operator_bound(iters, eps):
    torch.manual_seed(123)
    k = 5
    product = torch.eye(k, dtype=torch.float64)
    for depth in range(1, 65):
        logits = torch.randn(k, k, dtype=torch.float64)
        matrix = sinkhorn(logits, iters=iters, eps=eps)
        assert (matrix >= 0).all()
        assert (matrix.sum(0) <= 1 + 1e-12).all()
        if eps == 0:
            assert torch.allclose(matrix.sum(0), torch.ones(k, dtype=torch.float64), atol=1e-12, rtol=0)
        product = matrix @ product
        assert torch.linalg.matrix_norm(product, ord=1) <= 1 + 1e-10
        assert torch.linalg.matrix_norm(product, ord=float("inf")) <= k + 1e-10
        assert torch.linalg.matrix_norm(product, ord=2) <= k ** 0.5 + 1e-10
        if depth in (1, 2, 8, 64) and eps == 0:
            assert torch.allclose(product.sum(0), torch.ones(k, dtype=torch.float64), atol=1e-10, rtol=0)


@pytest.mark.parametrize("iters", [1, 2, 5])
@pytest.mark.parametrize("reverse", [False, True])
def test_varying_finite_sinkhorn_has_two_sided_nonnegative_write_order(iters, reverse):
    """Bounded positive writes have L-order energy under adversarial varying kernels."""
    streams = 5
    base = torch.linspace(-1, 1, streams, dtype=torch.float64)
    patterns = [base[:, None] - base[None, :],
                torch.outer(base, base).roll(1, 0),
                torch.eye(streams, dtype=torch.float64) * 2 - 1]
    energies = []
    for layers in (2, 8, 32, 128):
        logits = [patterns[(3 * layer + (layer // 2)) % len(patterns)] * (-1 if layer % 2 else 1)
                  for layer in range(layers)]
        matrices = [sinkhorn(x, iters=iters, eps=0) for x in logits]
        if reverse:
            matrices.reverse()
        state = torch.zeros(streams, layers, dtype=torch.float64)
        for layer, matrix in enumerate(matrices):
            write = 0.25 + (torch.arange(streams, dtype=torch.float64) + layer) % streams / streams
            branch = torch.zeros(layers, dtype=torch.float64)
            branch[layer] = 1
            state = hyper_update(state, matrix, write, branch)
        energies.append(state.square().sum().item() / layers)

    assert all(streams * 0.25 ** 2 <= energy <= streams * 1.25 ** 2 for energy in energies)


def test_minorised_mixing_geometrically_forgets_worst_case_deviation():
    k, delta, layers = 6, 0.02, 128
    rate = 1 - k * delta
    matrix = rate * torch.eye(k, dtype=torch.float64) + delta * torch.ones(k, k, dtype=torch.float64)
    write = torch.tensor([1.0, -1.0] + [0.0] * (k - 2), dtype=torch.float64)
    state = write.clone()
    for depth in range(1, layers + 1):
        state = matrix.T @ state
        assert torch.allclose(state.abs().sum(), write.abs().sum() * rate ** depth, atol=1e-12, rtol=0)

    state = torch.zeros_like(write)
    for _ in range(layers):
        state = matrix.T @ state + write
    coefficient = state.abs().sum() / write.abs().sum()
    assert coefficient <= 1 / (1 - rate)
    assert coefficient == pytest.approx((1 - rate ** layers) / (1 - rate))


def test_asymmetric_finite_sinkhorn_contracts_only_after_recentering():
    logits = torch.log(torch.tensor([[0.9, 0.2], [0.1, 0.8]], dtype=torch.float64))
    matrix = sinkhorn(logits, iters=1, eps=0)
    one = torch.ones(2, dtype=torch.float64)
    assert torch.allclose(matrix.sum(0), one, atol=1e-15, rtol=0)
    assert not torch.allclose(matrix.sum(1), one, atol=1e-3, rtol=0)

    state = torch.tensor([1.0, -1.0], dtype=torch.float64)
    bound = state.abs().sum()
    rate = 1 - 2 * matrix.min()
    for layer in range(8):
        mixed = mix_streams(matrix, state)
        if layer == 0:
            assert mixed.sum().abs() > 1e-2
        state = mixed - mixed.mean()
        bound *= rate
        assert state.abs().sum() <= bound + 1e-12


def _positive_eps_stream():
    g = Graph()
    d, n = g.dim("d", width=1), g.dim("n")
    stream = g.stream(g.input("x", (n, d), encoding="dense"), "stream", depth=L)
    mixing = g.sinkhorn(g.input("logits", (n, n), encoding="dense"), n, n, "mixing")
    write = g.act(g.input("write_logits", (n,), encoding="dense"), "sigmoid", name="write")
    return g, stream, mixing, write, g.input("branch", (d,), encoding="dense")


def test_positive_epsilon_hyper_residual_leak_budget_holds_at_the_derived_scale():
    g, stream, mixing, write, branch = _positive_eps_stream()
    assert mixing.producer.attrs["eps"] == 1e-6
    result = g.hyper_residual(stream, mixing, write, branch, "res")
    g.loss(result)
    d = derive(g)
    assert d.numeric_scales[("mixing", "eps")][0] == Mono.of(depth=-1)
    op = result.producer
    assert op.attrs["defect"] == Mono.of(depth=-1)
    assert (op.attrs["defect"] + op.attrs["depth"]).le(ONE)


def test_a_fixed_epsilon_scale_over_growing_depth_leaks_the_stream(monkeypatch):
    # not constructible through the public API (the engine always derives eps at the inverse composed depth): the
    # derived scale is replaced by a fixed one
    monkeypatch.setattr(Sinkhorn, "_eps_scale", staticmethod(lambda composition_depth: ONE))
    g, stream, mixing, write, branch = _positive_eps_stream()
    g.loss(g.hyper_residual(stream, mixing, write, branch, "res"))
    with pytest.raises(ValueError, match="leaks the stream over"):
        derive(g)


def test_numeric_constant_rejects_conflicting_consumer_depths():
    g, stream, mixing, write, branch = _positive_eps_stream()
    first = g.hyper_residual(stream, mixing, write, branch, "first")
    other = g.stream(g.input("other", stream.dims, encoding="dense"), "other_stream", depth=Mono.of(other_depth=1))
    second = g.hyper_residual(other, mixing, write, branch, "second")
    g.loss(g.add(first, second, "out"))
    with pytest.raises(DerivationError, match="sinkhorn mixing: conflicting composed-depth requirements"):
        derive(g)


def test_growing_stream_count_is_explicitly_undetermined():
    g = Graph()
    d, n = g.dim("d", width=1), g.dim("n", width=1)
    stream = g.stream(g.input("x", (n, d), encoding="dense"), "stream", depth=L)
    mixing = g.sinkhorn(g.input("logits", (n, n), encoding="dense"), n, n, "mixing", eps=0)
    with pytest.raises(ValueError, match=r"hyper_residual res.*sqrt\(k\).*undetermined"):
        g.hyper_residual(stream, mixing,
                         g.act(g.input("write_logits", (n,), encoding="dense"), "sigmoid", name="write"),
                         g.input("branch", (d,), encoding="dense"), "res")


def test_zero_sum_write_does_not_get_a_two_sided_forward_depth_reading():
    g = Graph()
    d, n = g.dim("d", width=1), g.dim("n")
    stream = g.stream(g.input("x", (n, d), encoding="dense"), "stream", depth=L)
    mixing = g.sinkhorn(g.input("logits", (n, n), encoding="dense"), n, n, "mixing", eps=0)
    write = g.input("zero_sum_write", (n,), encoding="dense")
    with pytest.raises(ValueError, match="forward scale coefficient is undetermined.*not copy-constant.*not structurally"):
        g.hyper_residual(stream, mixing, write, g.input("branch", (d,), encoding="dense"), "res")

    matrix = torch.full((2, 2), 0.5)
    assert torch.equal(matrix.T @ torch.tensor([1.0, -1.0]), torch.zeros(2))


def test_noncancelling_write_gets_a_two_sided_forward_depth_reading():
    g = Graph()
    d, n = g.dim("d", width=1), g.dim("n")
    stream = g.stream(g.input("x", (n, d), encoding="dense"), "stream", depth=L)
    mixing = g.sinkhorn(g.input("logits", (n, n), encoding="dense"), n, n, "mixing", eps=0)
    write = g.act(g.input("write_logits", (n,), encoding="dense"), "sigmoid", name="write")
    result = g.hyper_residual(stream, mixing, write, g.input("branch", (d,), encoding="dense"), "res")
    g.loss(result)
    assert derive(g).forward["res"] == Mono()


def test_hyper_update_and_mix_against_einsum():
    torch.manual_seed(2)
    X, M, c, b = torch.randn(2, 3, 4, 5), torch.rand(2, 3, 4, 4), torch.rand(2, 3, 4), torch.randn(2, 3, 5)
    want = torch.einsum("btjk,btjd->btkd", M, X) + 0.5 * c[..., None] * b[..., None, :]
    assert torch.allclose(hyper_update(X, M, c, b, factor=0.5), want, atol=1e-6)
    assert torch.allclose(hyper_residual(X, M, c, b), torch.einsum("btjk,btjd->btkd", M, X) + c[..., None] * b[..., None, :],
                          atol=1e-6)
    w = torch.rand(2, 3, 4)
    assert torch.allclose(mix(w, X), torch.einsum("btj,btjd->btd", w, X), atol=1e-6)
    assert torch.allclose(mix_values(w, X, 1, 2.0), 2 * torch.einsum("btj,btjd->btd", w, X), atol=1e-6)
    assert torch.allclose(mix_values(M, X, 1, n_targets=1), torch.einsum("btjk,btjd->btkd", M, X), atol=1e-6)
    scores = torch.randn(2, 3, 3, 4)                 # (batch, query, key, heads)
    assert torch.allclose(mix_values(w, scores, 1, pairs=True), torch.einsum("bqh,bqkh->bqk", w, scores), atol=1e-6)
    assert torch.allclose(mix(w[:, :, None, :], scores), torch.einsum("bqh,bqkh->bqk", w, scores), atol=1e-6)


def test_expand_executes_copies_and_repeats():
    g = Graph()
    d, n, kv, h = g.dim("d"), g.dim("n"), g.dim("kv"), g.dim("h")
    assert copy_map((d,), (n, d)) == [None, 0]
    assert copy_map((kv, d), (h, d)) == [0, 1]
    assert copy_map((kv,), (kv, n)) == [0, None]
    sizes = {"d": 3, "n": 2, "kv": 2, "h": 4}
    size = lambda dim: sizes[dim.name]      # noqa: E731
    x = torch.randn(2, 5, 3)
    assert torch.equal(expand_copies(x, (d,), (n, d), size), x[:, :, None].expand(2, 5, 2, 3))
    y = torch.randn(2, 5, 2, 3)
    assert torch.equal(expand_copies(y, (kv, d), (h, d), size), y.repeat_interleave(2, dim=2))


def test_conformance_graph_executes():
    g = conformance_graph()
    d = derive_for(g, ADAM)
    model = GraphModel(g, d, parameterize(d, ADAM),
                       Shape({"vocab": 64, "d": 32, "n": 4, "d_ff": 64},
                             {"width": 1, "depth": 1}, {"stream": 3}))
    (logits,), rec = model(torch.randint(0, 64, (2, 6)), record=True)
    assert logits.shape == (2, 6, 64) and torch.isfinite(logits).all()
    assert len(rec["res"]) == 3 and rec["copies"][0].shape == (2, 6, 4, 32)

class HyperConnection(nn.Module):
    """One mHC sublayer's coefficients from the normalised stream: a read vector A = sigmoid(.) + eps, a write vector
    C = 2 sigmoid(.) and a Sinkhorn mixing B, each a gated (alpha) projection plus a static bias (DeepSeek-V4)."""

    def __init__(self, n: int, d: int):
        super().__init__()
        self.n, self.nd = n, n * d
        self.fn = nn.Linear(n * d, (2 + n) * n, bias=False)
        self.alpha_pre, self.alpha_post, self.alpha_res = (nn.Parameter(torch.full((1,), 0.01)) for _ in range(3))
        self.base_pre, self.base_post = nn.Parameter(torch.zeros(n)), nn.Parameter(torch.zeros(n))
        self.base_res = nn.Parameter(torch.zeros(n, n))

    def forward(self, X):
        B, T = X.shape[0], X.shape[1]
        n = self.n
        mixes = self.fn(F.rms_norm(X.flatten(-2), (self.nd,)))
        pre = torch.sigmoid(mixes[..., :n] * self.alpha_pre + self.base_pre) + 1e-6
        post = 2 * torch.sigmoid(mixes[..., n:2 * n] * self.alpha_post + self.base_post)
        res = mixes[..., 2 * n:].reshape(B, T, n, n) * self.alpha_res + self.base_res
        return pre, post, sinkhorn(res)


class MHCBlock(nn.Module):
    def __init__(self, n: int, d: int, head_dim: int = 16):
        super().__init__()
        self.heads, self.head_dim, self.d = d // head_dim, head_dim, d
        self.hc_attn, self.hc_mlp = HyperConnection(n, d), HyperConnection(n, d)
        self.attn_norm, self.mlp_norm = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.up = nn.Linear(d, 4 * d, bias=False)
        self.down = nn.Linear(4 * d, d, bias=False)

    def attention(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(self.d, dim=2)
        q = q.view(B, T, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(y.transpose(1, 2).contiguous().view(B, T, C))

    def forward(self, X):
        pre, post, comb = self.hc_attn(X)
        X = hyper_residual(X, comb, post, self.attention(self.attn_norm(mix(pre, X))))
        pre, post, comb = self.hc_mlp(X)
        return hyper_residual(X, comb, post, self.down(F.relu(self.up(self.mlp_norm(mix(pre, X))))))


class MHC(nn.Module):
    """A miniature mHC language model: the embedding copied into n streams, blocks of (attention, MLP) sublayers
    each with its own hyper-connection, the streams collapsed by a sigmoid-weighted mix, a final norm and the head."""

    def __init__(self, width: int, depth: int = 1, n: int = 4, vocab: int = 64):
        super().__init__()
        self.n, self.nd = n, n * width
        self.embed = nn.Embedding(vocab, width)
        self.h = nn.ModuleList([MHCBlock(n, width) for _ in range(depth)])
        self.head_fn = nn.Linear(n * width, n, bias=False)
        self.head_alpha = nn.Parameter(torch.full((1,), 0.01))
        self.head_base = nn.Parameter(torch.zeros(n))
        self.norm = nn.RMSNorm(width)
        self.lm_head = nn.Linear(width, vocab, bias=False)

    def forward(self, idx):
        X = self.embed(idx).unsqueeze(2).expand(-1, -1, self.n, -1)
        for block in self.h:
            X = block(X)
        pre = torch.sigmoid(self.head_fn(F.rms_norm(X.flatten(-2), (self.nd,))) * self.head_alpha
                            + self.head_base) + 1e-6
        return self.lm_head(self.norm(mix(pre, X)))


TOKENS = lambda m: (torch.randint(0, 64, (2, 8)),)       # noqa: E731


def traced_mhc():
    return trace(lambda width, depth: MHC(width, depth), TOKENS, None, {"idx": "BT"},
                 axes={"width": (32, 64), "depth": (1, 2)})


def test_mhc_model_runs():
    model = MHC(32, depth=2)
    assert model(torch.randint(0, 64, (2, 8))).shape == (2, 8, 64)


def test_mhc_traces_as_a_stream_along_width_and_depth():
    t = traced_mhc()
    assert t.stacks == {"h": "depth"}
    kinds = [op.kind for op in t.graph.ops]
    assert kinds.count("hyper_residual") == 2 and kinds.count("sinkhorn") == 2 and kinds.count("mix") == 3
    assert kinds.count("stream") == 1 and "expand" in kinds and "residual" not in kinds
    sinkhorn_ops = [op for op in t.graph.ops if op.kind == "sinkhorn"]
    assert all(op.attrs["eps"] > 0 for op in sinkhorn_ops)
    from tensor_engine import copies
    (flow,) = copies.flows(t.graph)
    residuals = [op for op in t.graph.ops if op.kind == "hyper_residual"]
    assert flow.exact == frozenset({"expand"})
    assert {op.output.name for op in residuals} <= flow.derived
    assert residuals[0].inputs[0].name == "h.stream"
    assert residuals[1].inputs[0] is residuals[0].output
    (block,) = roles.blocks(t.graph).values()
    assert block.residuals == 2
    assert t.engine_name("h.5.hc_mlp.fn.weight") == "h.0.hc_mlp.fn.weight"
    assert derive_for(t.graph, ADAM).issues == []


def test_codegen_keeps_derived_sinkhorn_constants_end_to_end():
    traced = traced_mhc()
    derivation = derive_for(traced.graph, ADAM)
    model = MHC(64, depth=4)
    generated = generate(traced, model, parameterize(derivation, ADAM), {"width": 64, "depth": 4}, 1e-3, 1e-8,
                         numeric_scales=derivation.numeric_scales).load()
    constants = generated["NUMERIC_CONSTANTS"]
    assert constants
    for key, value in constants.items():
        assert key.endswith(".eps")
        assert value["value"] == 0.25e-6
        assert value["scale"] == "L^-1"


def test_codegen_rejects_incomplete_sinkhorn_constants():
    traced = traced_mhc()
    derivation = derive_for(traced.graph, ADAM)
    with pytest.raises(ValueError, match="complete derived numeric constants"):
        generate(traced, MHC(64, depth=4), parameterize(derivation, ADAM), {"width": 64, "depth": 4}, 1e-3, 1e-8,
                 numeric_scales={})


@pytest.mark.parametrize("opt", [ADAM, MUON], ids=lambda o: o.name)
def test_mhc_derives_without_issues_and_leaves_its_mixing_reads_unknown(opt):
    t = traced_mhc()
    d = derive_for(t.graph, opt)
    _assert_sinkhorn_reads_unknown(d)
    r = parameterize(d, opt)
    n = lambda p: Mono.of(width=p)      # noqa: E731
    # the code's residual adds carry no multiplier (DeepSeek: none): the branches' out-projections take the depth
    # bound in their init and their lr, as for an ordinary pre-norm residual written without a multiplier
    for name in ("h.0.o.weight", "h.0.down.weight"):
        assert r[name].init_std.get("depth") == -1 and r[name].lr.get("depth") == -1, name
    # the coefficient projection reads the normalised stream into a fixed number of outputs: readout-like (muP's
    # 1/width init); one matrix for the read, write and mixing coefficients, so the mixing's depth exponents land on
    # its gate alpha_res and static bias (the mixing contracts the streams' deviation, so they carry no depth exponent)
    assert r["h.0.hc_attn.fn.weight"].init_std == n(-1)
    assert d.params["h.0.hc_attn.alpha_res"].sigma == Mono() and d.params["h.0.hc_attn.alpha_res"].mu == Mono()
    assert d.params["h.0.hc_mlp.base_res"].mu == Mono()
    assert d.params["h.0.hc_attn.alpha_post"].mu == Mono() and d.params["h.0.hc_attn.alpha_pre"].mu == Mono()


class MLAKey(nn.Module):
    """MLA's decoupled rope key: one rope key per position, shared by every head (broadcast), concatenated with the
    per-head no-rope keys."""

    def __init__(self, width: int, head_dim: int = 8, rope: int = 4):
        super().__init__()
        self.heads, self.head_dim, self.rope = width // head_dim, head_dim, rope
        self.emb = nn.Embedding(64, width)
        self.q = nn.Linear(width, width // head_dim * (head_dim + rope), bias=False)
        self.k_nope = nn.Linear(width, width, bias=False)
        self.k_pe = nn.Linear(width, rope, bias=False)
        self.v = nn.Linear(width, width // head_dim * (head_dim + rope), bias=False)
        self.out = nn.Linear(width // head_dim * (head_dim + rope), 64, bias=False)

    def forward(self, idx):
        x = self.emb(idx)
        B, T, _ = x.shape
        H = self.heads
        q = self.q(x).view(B, T, H, self.head_dim + self.rope)
        k_nope = self.k_nope(x).view(B, T, H, self.head_dim)
        k_pe = self.k_pe(x).unsqueeze(2).expand(B, T, H, self.rope)
        k = torch.cat([k_nope, k_pe], dim=-1)
        v = self.v(x).view(B, T, H, self.head_dim + self.rope)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        return self.out(y.transpose(1, 2).reshape(B, T, -1))


def test_mla_shared_rope_key_derives_without_a_per_copy_gradient():
    from tensor_engine import copies

    t = trace(MLAKey, TOKENS, (32, 64), {"idx": "BT"})
    expands = [op for op in t.graph.ops if op.kind == "expand"]
    assert len(expands) == 1 and of(expands[0]).copy_axes(expands[0]) == (0,)
    heads = expands[0].output.dims[0]
    assert heads.size == Mono.of(width=1)                               # copies along the (growing) heads
    (flow,) = copies.flows(t.graph)
    softmax = next(op for op in t.graph.ops if op.kind == "softmax")
    for opt, shared_lr in ((ADAM, Mono.of(width=-1)), (MUON, Mono.of(width="-1/2"))):
        d = derive_for(t.graph, opt)
        rules = parameterize(d, opt)
        assert d.issues == []
        assert d.deviation[(expands[0].output.name, flow.axis)] is None
        assert d.deviation[(softmax.output.name, flow.axis)] == Mono()
        assert d.params["k_pe.weight"].grad == Mono()
        assert rules["k_pe.weight"].init_std == Mono.of(width=-1)
        assert rules["k_pe.weight"].lr == shared_lr


def test_score_clip_rejects_a_one_sided_decoupled_split():
    """A component decomposition must be represented on both operands."""
    from tensor_engine.score_clip import ScoreClip

    traced = trace(MLAKey, TOKENS, (32, 64), {"idx": "BT"})
    model, _ = _build_check_graph(traced, MLAKey(32))
    (score,) = [op for op in traced.graph.ops if of(op).bilinear_score]
    with pytest.raises(ValueError, match="contracted feature concatenations must occur on both score operands"):
        ScoreClip(model, tau=1.0)


class Ambiguous(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.emb, self.head = nn.Embedding(64, width), nn.Linear(width, 64)

    def forward(self, idx):
        x = self.emb(idx).mean(dim=1)                    # (B, d): no position axis left
        return self.head(x.unsqueeze(1).expand(-1, 4, -1))


def test_copies_without_a_position_axis_are_refused():
    with pytest.raises(FrontendError, match="ambiguous"):
        trace(Ambiguous, TOKENS, (32, 64), {"idx": "BT"})


def _indexer_graph():
    """A lightning-indexer-style score I = sum_h w_h ReLU(q_h . k) (one key head shared by every query head, weights
    per query position), used as the logits of an attention over the keys."""
    g = Graph(seq=Mono.of(seq=1))
    vocab, d, heads, hd = g.dim("vocab"), g.dim("d", width=1), g.dim("heads", width=1), g.dim("hd")
    x = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False)
    q = g.linear(x, (heads, hd), "W_q")
    k = g.expand(g.linear(x, (hd,), "W_k"), (heads, hd), "k_shared")
    scores = g.act(g.contract(q, k, hd, "scores"), "relu", name="relu")
    w = g.linear(x, (heads,), "W_w")
    index = g.mix(w, scores, heads, "index", scale=None, keys=g.seq)
    o = g.attend(g.softmax(index, "probs"), g.linear(x, (d,), "W_v"), "attn")
    g.loss(g.linear(o, vocab, "head"))
    return g


def test_head_sum_over_pair_scores_derives_and_executes():
    g = _indexer_graph()
    d = derive_for(g, ADAM)
    read = next(read for read in d.reads if read.op == "probs")
    assert d.regimes()[read] is None and d.unmet() == {}
    model = GraphModel(g, d, parameterize(d, ADAM),
                       Shape({"vocab": 64, "d": 32, "heads": 4, "hd": 8}, {"width": 1, "seq": 1}, {}))
    (logits,), rec = model(torch.randint(0, 64, (2, 5)), record=True)
    assert rec["index"][0].shape == (2, 5, 5) and logits.shape == (2, 5, 64)
    # the weight gradient sums over the keys too (pair-valued values)
    op = next(o for o in g.ops if o.kind == "mix")
    from tensor_engine.primitives.mix import _summed
    assert _summed(op) == g.seq
