"""Grown-map operator norms (P44), executed: each update is the step its optimizer descriptor runs
(`torch_optim.update_config`, `EngineOptimizer`) on an executed use (`torch_ops.linear`), each block Jacobian is
autograd's through `torch_ops`, and each example is checked against the derivation's per-use decision
(`Derivation.grown_operators`: () certified at the tested gain, the stated readings, None refuted) and against
`grown-map near identity` staying stated."""
import math
import sys

import pytest
import torch

from tensor_engine import ADAM, MUON, SGD, Assumptions, Graph, Mono, derive, derive_for, rules, torch_ops
from tensor_engine.assumptions import (FRACTIONAL_UPDATE_OPERATOR, GROWN_MAP_NEAR_IDENTITY, INDEPENDENT_UPDATE_OPERATOR,
                                       SIGN_UPDATE_OPERATOR, ExactRank, Structure)
from tensor_engine.calculus import (CAPPED_RANK_GRADIENT, FULL_RANK_GRADIENT, Assignment, Chain, Elementwise, Grafted,
                                   Orthogonal, Sphere, with_rank_premise)
from tensor_engine.exponents import mono_max
from tensor_engine.graph import DENSE
from tensor_engine.param_geometry import is_matrix
from tensor_engine.parameterization import parameterize
from tensor_engine.primitives.linear import read_fans
from tensor_engine.relative import Relative
from tensor_engine.update_norms import ADAMUON, NORMUON, UnitRMS
from tensor_engine.torch_optim import DEFAULT_BETAS, DEFAULT_EPS, EngineOptimizer, update_config

EPS = sys.float_info.epsilon
DOUBLE = dict(dtype=torch.float64)
N = Mono.of(width=1)
OPERATOR_READINGS = {SIGN_UPDATE_OPERATOR, INDEPENDENT_UPDATE_OPERATOR, FRACTIONAL_UPDATE_OPERATOR}
CAP = Mono.of(width="1/2")       # a flat update's rank cap
EXACT_POLAR = Orthogonal(orthogonaliser="exact_polar")
EXACT_MUON = Chain(EXACT_POLAR, "muon_exact_polar")    # a flat spectrum exactly
EXACT_GRAFT = Chain(Grafted(Elementwise(), EXACT_POLAR), "adam#muon")
# flat steps whose entries a norm of their own fixes (`Transform.pins_flat_rank`): their operator carries the rank
CAPPED_POLAR = Orthogonal(orthogonaliser="exact_polar", rank=CAP)
EXECUTED_PINNED = {
    "adam#muon": (EXACT_GRAFT, FULL_RANK_GRADIENT),
    "unit_rms(muon)": (Chain(UnitRMS(EXACT_POLAR, 0.2, by="actual"), "unit_rms(muon)"), FULL_RANK_GRADIENT),
    "normuon": (NORMUON, FULL_RANK_GRADIENT),
    "relative(muon)": (Chain(Relative(EXACT_POLAR), "relative(muon)"), FULL_RANK_GRADIENT),
    "adamuon#muon": (Chain(Grafted(ADAMUON.transform, EXACT_POLAR), "adamuon#muon"), FULL_RANK_GRADIENT),
    "adam#muon[cap]": (Chain(Grafted(Elementwise(), CAPPED_POLAR), "adam#muon[cap]"), CAPPED_RANK_GRADIENT),
    "adam#muon[exact]": (Chain(Grafted(Elementwise(), Orthogonal(orthogonaliser="exact_polar", rank=ExactRank(CAP))),
                               "adam#muon[exact]"), CAPPED_RANK_GRADIENT),
    "unit_rms(muon[cap])": (Chain(UnitRMS(CAPPED_POLAR, 0.2, by="actual"), "unit_rms(muon[cap])"), CAPPED_RANK_GRADIENT),
    "relative(muon[cap])": (Chain(Relative(CAPPED_POLAR), "relative(muon[cap])"), CAPPED_RANK_GRADIENT)}
# a sphere's retraction adds a multiple of W to its step: executed on declared counts, stated on undeclared ones
PINNED = {**EXECUTED_PINNED, "sphere(adam#muon, raw)": (Sphere(EXACT_GRAFT, step="raw"), FULL_RANK_GRADIENT)}


def _op(u: torch.Tensor) -> float:
    return torch.linalg.matrix_norm(u, 2).item()


def _rms_operator(u: torch.Tensor) -> float:
    """||U||_R = sqrt(fan_in / fan_out) ||U||_op for U of shape (fan_out, fan_in)."""
    m, n = u.shape
    return math.sqrt(n / m) * _op(u)


def _svd_slack(u: torch.Tensor) -> float:
    """The rounding of `_rms_operator`: LAPACK's SVD is backward stable, its singular values within p(m, n) eps
    ||U||_2 for a modest p; p = max(m, n) is a heuristic choice of it, not a derived constant."""
    m, n = u.shape
    return math.sqrt(n / m) * max(m, n) * EPS * _op(u)


def _branch(act: str = "tanh", wide: str = "1") -> Graph:
    """A pre-norm residual block x -> x + L^-1/2 W_b act(W_a rms(x)), W_a: d -> f (f = N^wide), W_b: f -> d."""
    graph = Graph()
    d_in, d, f, d_out = graph.dim("in"), graph.dim("d", width=1), graph.dim("f", width=wide), graph.dim("out")
    stream = graph.stream(graph.linear(graph.input("x", d_in, encoding=DENSE), d, "W_e"), "stream",
                          depth=Mono.of(depth=1))
    hidden = graph.act(graph.linear(graph.norm(stream, "ln", gain=False), f, "W_a"), act, name="act")
    out = graph.residual(stream, graph.linear(hidden, d, "W_b"), "res", scale=Mono.of(depth="-1/2"))
    graph.loss(graph.linear(graph.norm(out, "ln_f", gain=False), d_out, "W_out"))
    return graph


def _executed_step(optimizer, d, name: str, w: torch.Tensor, x: torch.Tensor, delta: torch.Tensor,
                   lr: float) -> torch.Tensor:
    """One step of the update ``optimizer`` runs on parameter ``name`` of derivation ``d`` (`update_config`), at weight
    ``w``, on the executed use y = W x (rows of ``x``: positions) with output gradient ``delta``: W_after - W_before."""
    p = torch.nn.Parameter(w.clone())
    (torch_ops.linear(x, p, 1, 1) * delta).sum().backward()
    config = update_config(optimizer, d.graph.params[name], d.params[name].geometry)
    EngineOptimizer([{**config, "params": [p], "lr": lr, "betas": DEFAULT_BETAS, "eps": DEFAULT_EPS}]).step()
    return p.detach() - w


def _block(x, w1, w2, act: str, kappa: float):
    """`_branch`'s block, executed: x + kappa W2 act(W1 rms(x))."""
    pre = torch_ops.linear(torch_ops.norm(x, (-1,)), w1, 1, 1)
    return torch_ops.residual(x, torch_ops.linear(torch_ops.act(pre, act), w2, 1, 1), kappa)


@pytest.mark.parametrize("depth", (64, 256))
def test_the_engines_step_budget_leaves_the_full_jacobian_change_above_inverse_depth(depth):
    """P44 open answer (3) at the engine's coefficients (kappa = L^-1/2, N = L): SGD's grown maps are certified and the
    tested change is <= 3 / L, yet one engine-sized step on a row with pre-activation in [0, 1/4] moves its tanh gate by
    >= c0, so ||Delta A|| >= kappa c0 / 4, above every K / L: `grown-map near identity` stays stated. With unchanged
    gates (identity) the same step gives <= ||W2|| / L."""
    d = derive_for(_branch(), SGD)
    assert d.grown_operators == {"W_a": (), "W_b": ()} and not d.issues
    assert GROWN_MAP_NEAR_IDENTITY in d.stated
    n, kappa = depth, Mono.of(depth="-1/2").value({"depth": depth})
    gen = torch.Generator().manual_seed(depth)
    w1, w2 = (torch.randn(n, n, generator=gen, **DOUBLE) / math.sqrt(n) for _ in range(2))
    x = torch.ones(n, **DOUBLE)
    s = torch_ops.norm(x, (-1,))[0].item()                 # rms(x) at x: s x, Jacobian s (I - v v^T)
    v = x / math.sqrt(n)
    pre = torch_ops.linear(s * x, w1, 1, 1)
    i = int(torch.nonzero((pre >= 0) & (pre <= 0.25))[0])
    step = _executed_step(SGD, d, "W_a", w1, s * x, -torch.eye(n, **DOUBLE)[i], lr=1 / (n * s * s))  # (dW rms(x))_i = 1
    entry = s * torch.linalg.matrix_norm(step).item() / n     # the RMS entry, s = 1 - O(1e-12) aside
    assert math.isclose(entry, d.params["W_a"].mu.value({"width": n, "depth": depth}), rel_tol=8 * EPS)
    g1, g2 = _op(w1), _op(w2)
    assert max(g1, g2) <= 3
    w_i, z_i = w1[i] - (w1[i] @ v) * v, w2[:, i]          # row i off v (the update's input), column i
    c0 = math.cosh(0.25) ** -2 - math.cosh(1.0) ** -2
    assert torch.linalg.vector_norm(w_i) >= 0.5 and torch.linalg.vector_norm(z_i) >= 0.5
    # |fl(J) - J| <= gamma kappa |W2| |W1| |N| entrywise (three products of length-n sums and the norm's few ops,
    # gamma = (3n + 8) eps; |D| <= 1, N = s (I - v v^T), ||N||_F <= sqrt(n) + 1); Frobenius bounds the operator norm
    # and is submultiplicative over |.|; two Jacobians, then the subtraction's eps (||J0||_F + ||J1||_F)
    fro = lambda t: torch.linalg.matrix_norm(t).item()      # noqa: E731
    products = 2 * (3 * n + 8) * EPS * kappa * fro(w2) * (fro(w1) + fro(step)) * (math.sqrt(n) + 1)
    for act in ("tanh", "identity"):
        jacobian = [torch.autograd.functional.jacobian(lambda y, w=w: _block(y, w, w2, act, kappa), x)
                    for w in (w1, w1 + step)]
        change = jacobian[1] - jacobian[0]
        rounding = products + EPS * (fro(jacobian[0]) + fro(jacobian[1]))
        tested = kappa * torch.linalg.vector_norm(_block(x, w1 + step, w2, act, 1) - _block(x, w1, w2, act, 1))
        assert tested / math.sqrt(n) <= kappa * g2 / math.sqrt(n) <= 3 / depth     # the engine's tested L^-1 check
        if act == "tanh":
            gate = abs(math.cosh(pre[i] + 1) ** -2 - math.cosh(pre[i]) ** -2)
            floor = kappa * s * gate * torch.linalg.vector_norm(z_i) * torch.linalg.vector_norm(w_i)  # on u ∝ w_i
            assert gate >= c0 and _op(change) >= floor - rounding - _svd_slack(change)
            assert depth * floor >= math.sqrt(depth) * s * c0 / 4
        else:
            assert _op(change) <= g2 / depth + rounding + _svd_slack(change)


def test_rank_one_sign_update_exceeds_its_tested_gain_and_stays_stated():
    """The reconciliation's sign counterexample through Adam's executed first step: the gradient sum_p delta_p x_p^T
    over P = n positions with Sigma = v v^T, v uniform, has sign pattern sign(xi_i) sign(v^T h_j), rank one: ||S||_R = n
    against the engine's tested gain n / sqrt(P_eff) = sqrt(n), while every position has P_eff(e_p) = P and P_* = 1. The
    fans do not decide it: Adam's grown maps state the sign reading."""
    d = derive_for(_branch(), ADAM)
    assert d.grown_operators == {"W_a": (SIGN_UPDATE_OPERATOR,), "W_b": (SIGN_UPDATE_OPERATOR,)}
    assert SIGN_UPDATE_OPERATOR in d.stated and GROWN_MAP_NEAR_IDENTITY in d.stated
    n = 128
    gen = torch.Generator().manual_seed(0)
    v = torch.ones(n, **DOUBLE) / math.sqrt(n)
    root = torch.outer(v, v)                              # Sigma^1/2 = Sigma for the projection v v^T
    g, h = torch.randn(n, n, generator=gen, **DOUBLE), torch.randn(n, n, generator=gen, **DOUBLE)
    rows = g @ root
    rows = rows / torch.linalg.vector_norm(rows, dim=1, keepdim=True)
    q = rows.T @ rows / n                                 # E[u u^T] over the rows: the regression coherence matrix
    assert torch.allclose(1 / torch.diagonal(q), torch.full((n,), float(n), **DOUBLE), rtol=n * EPS, atol=0)
    assert math.isclose(1 / torch.linalg.eigvalsh(q).max().item(), 1.0, rel_tol=n * EPS)
    update = _executed_step(ADAM, d, "W_a", torch.zeros(n, n, **DOUBLE), h.T, (g @ root).T, lr=1.0)
    sign = torch.sign(update)
    assert torch.linalg.matrix_rank(sign) == 1
    # ||U||_R moves by at most ||U - sign(U)||_F from ||sign(U)||_R = n (m = n)
    assert abs(_rms_operator(update) - n) <= torch.linalg.matrix_norm(update - sign).item() + _svd_slack(update)
    gain = mono_max(rules.update_gains(N, N, Structure.SIGN, positions=N))
    assert math.isclose(gain.value({"width": n}), math.sqrt(n))


def test_aligned_and_flat_updates_are_their_operator_scale():
    """Every normalised update has max(sqrt(n), n / sqrt(m)) <= ||U||_R <= n, n attained by rank one (SGD's executed
    step at one position); an executed exact-polar step on a rank-r gradient has ||U||_R = n / sqrt(r), the engine's
    flat gain at rank cap r. SGD's and Muon's grown maps state no operator reading."""
    gen = torch.Generator().manual_seed(1)
    m, n = 24, 96
    for u in (torch.randn(m, n, generator=gen, **DOUBLE), torch.randint(0, 2, (m, n), generator=gen).double() * 2 - 1):
        u = u * math.sqrt(m * n) / torch.linalg.matrix_norm(u)
        assert max(math.sqrt(n), n / math.sqrt(m)) - _svd_slack(u) <= _rms_operator(u) <= n + _svd_slack(u)
    sgd = derive_for(_branch(wide="1/2"), SGD)
    assert sgd.grown_operators == {"W_a": (), "W_b": ()}
    x, delta = torch.randn(1, n, generator=gen, **DOUBLE), torch.randn(1, m, generator=gen, **DOUBLE)
    step = _executed_step(SGD, sgd, "W_a", torch.zeros(m, n, **DOUBLE), x, delta, lr=1.0)
    step = step * math.sqrt(m * n) / torch.linalg.matrix_norm(step)
    assert abs(_rms_operator(step) - n) <= _svd_slack(step)
    r = 6
    capped = EXACT_MUON.with_settings(rank=CAP)
    muon = derive_for(_branch(wide="1/2"), capped)
    assert muon.grown_operators == {"W_a": (), "W_b": ()}
    assert not set(muon.stated) & OPERATOR_READINGS and GROWN_MAP_NEAR_IDENTITY in muon.stated
    width = r * r                                          # fans N, rank cap sqrt(N) = r
    x, delta = torch.randn(r, width, generator=gen, **DOUBLE), torch.randn(r, width, generator=gen, **DOUBLE)
    flat = _executed_step(capped, muon, "W_a", torch.zeros(width, width, **DOUBLE), x, delta, lr=1.0)
    flat = flat * width / torch.linalg.matrix_norm(flat)
    gain = mono_max(rules.update_gains(N, N, Structure.FLAT, rank=CAP)).value({"width": width})
    assert abs(_rms_operator(flat) - gain) <= _svd_slack(flat) + width * EPS * gain     # gain: a float power


def _contraction_branch(tied: bool = False) -> Graph:
    """A residual branch d -> f -> d with f growing faster than d: its second use has fan_in > fan_out. ``tied``: the
    second use is the first's weight transposed."""
    graph = Graph()
    d_in, width, wide, d_out = graph.dim("in"), graph.dim("d", width=1), graph.dim("f", width=2), graph.dim("out")
    stream = graph.stream(graph.linear(graph.input("x", d_in, encoding=DENSE), width, "W_e"), "stream",
                          depth=Mono.of(depth=1))
    hidden = graph.act(graph.linear(graph.norm(stream, "ln"), wide, "W_a"), "relu", name="act")
    branch = graph.linear(hidden, width, "W_b", shared="W_a" if tied else None)
    out = graph.residual(stream, branch, "res", scale=Mono.of(depth="-1/2"))
    graph.loss(graph.linear(graph.norm(out, "ln_f"), d_out, "W_out"))
    return graph


def test_independent_update_on_a_contraction_is_refuted_as_its_operator_scale():
    """An independent update's tested gain sqrt(n) is below the floor n / sqrt(m) every normalised update has when
    fan_in outgrows fan_out (a Rademacher one too): refuted at that use only, stated where fan_in = O(fan_out),
    certified for aligned updates."""
    gen = torch.Generator().manual_seed(2)
    m, n = 8, 512
    u = torch.randint(0, 2, (m, n), generator=gen).double() * 2 - 1
    assert _rms_operator(u) >= n / math.sqrt(m) - _svd_slack(u) and n / math.sqrt(m) > 4 * math.sqrt(n)
    d = derive(_contraction_branch(), Assumptions(update_alignment=Structure.INDEPENDENT))
    assert d.grown_operators == {"W_a": (INDEPENDENT_UPDATE_OPERATOR,), "W_b": None}
    refuted = [i for i in d.issues if "outgrows its tested gain" in i]
    assert len(refuted) == 1 and refuted[0].startswith("W_b:") and INDEPENDENT_UPDATE_OPERATOR in d.stated
    aligned = derive(_contraction_branch(), Assumptions(update_alignment=Structure.ALIGNED))
    assert aligned.grown_operators == {"W_a": (), "W_b": ()}
    assert not [i for i in aligned.issues if "outgrows its tested gain" in i]


def test_a_transposed_shared_use_is_decided_at_its_own_fans():
    """One weight read d -> f and, transposed, f -> d: the independent reading is stated at the first use and refuted at
    the transposed one, whose fan_in f outgrows its fan_out d."""
    d = derive(_contraction_branch(tied=True), Assumptions(update_alignment=Structure.INDEPENDENT))
    assert d.grown_operators == {"W_a": (INDEPENDENT_UPDATE_OPERATOR,), "W_b": None}
    assert [i.split(":")[0] for i in d.issues if "outgrows its tested gain" in i] == ["W_b"]


def _widening(param, geometry) -> bool:
    return is_matrix(param, geometry) and geometry.fan_in.le(geometry.fan_out)


def test_mixed_assignments_decide_each_use_from_its_descriptor():
    """An assignment by geometry: Adam on the widening matrices, rank-capped Muon on the others, and the reverse. Each
    grown map's decision follows its own descriptor's structure: sign stated, flat certified at its rank cap."""
    capped = MUON.with_settings(rank=CAP)
    for widening_sign in (True, False):
        first, second = (ADAM, capped) if widening_sign else (capped, ADAM)
        mixed = Assignment([(_widening, first, None), (lambda _param, _geometry: True, second, None)], "mixed")
        d = derive_for(_contraction_branch(), mixed)
        sign, flat = ("W_a", "W_b") if widening_sign else ("W_b", "W_a")
        assert d.grown_operators == {sign: (SIGN_UPDATE_OPERATOR,), flat: ()}
        assert dict(d.assumptions.update_ranks)[flat] == CAP


def test_gate_change_is_first_order():
    """claims.GROWN_BLOCK_JACOBIAN's scalar witness through the executed sin: its gate phi' (autograd's) changes the
    branch w2 sin(w1 x) by w2 (phi'(w1 + e) - phi'(w1)) w1, of slope -w2 w1 sin w1 at e = 0, not o(e). The forward
    difference's error is at most the Taylor remainder |w1 w2| max|phi'''| e / 2 plus the rounding of two phi' values
    (each within eps of |phi'| <= 1) over e: |w1 w2| 2 eps / e."""
    w1, w2, e = 0.7, 1.3, 1e-7      # w1 + e rounds by <= eps/2 |w1 + e|: with cos's half ulp, each phi' within eps

    def gate(z: float) -> float:
        z = torch.tensor(z, requires_grad=True, **DOUBLE)
        return torch.autograd.grad(torch_ops.act(z, "sin"), z)[0].item()

    slope = w2 * (gate(w1 + e) - gate(w1)) * w1 / e
    assert abs(slope + w2 * w1 * math.sin(w1)) <= abs(w1 * w2) * (e / 2 + 2 * EPS / e)


def _declared_branch(n_base: int = 64) -> Graph:
    """`_branch` with its counts declared: one use per step (base_uses 1) and base sizes, so the rank is read."""
    graph = Graph(uses=Mono())
    d_in, d, f, d_out = (graph.dim("in", base_size=8), graph.dim("d", width=1, base_size=n_base),
                         graph.dim("f", width=1, base_size=n_base), graph.dim("out", base_size=8))
    stream = graph.stream(graph.linear(graph.input("x", d_in, encoding=DENSE), d, "W_e", base_uses=1), "stream",
                          depth=Mono.of(depth=1))
    hidden = graph.act(graph.linear(graph.norm(stream, "ln", gain=False), f, "W_a", base_uses=1), "tanh", name="act")
    out = graph.residual(stream, graph.linear(hidden, d, "W_b", base_uses=1), "res", scale=Mono.of(depth="-1/2"))
    graph.loss(graph.linear(graph.norm(out, "ln_f", gain=False), d_out, "W_out", base_uses=1))
    return graph


def _tested_gain(d, use: str, n: int) -> float:
    """The use's tested gain as the derivation reads it (its structure and rank), at width n."""
    op = next(op for op in d.graph.ops if op.output.name == use)
    how, rank = rules.param_structure(op, d.assumptions), rules.update_rank(op, d.assumptions)
    return mono_max(rules.update_gains(*read_fans(op), how, rank=rank)).value({"width": n})


def _batch_one_step(optimizer, d, n: int, seed: int, lr: float = 1.0) -> torch.Tensor:
    """W_a's executed step on one position (a rank-one gradient) from a Gaussian init."""
    gen = torch.Generator().manual_seed(seed)
    w = torch.randn(n, n, generator=gen, **DOUBLE) / math.sqrt(n)
    x, delta = torch.randn(1, n, generator=gen, **DOUBLE), torch.randn(1, n, generator=gen, **DOUBLE)
    return _executed_step(optimizer, d, "W_a", w, x, delta, lr)


@pytest.mark.parametrize("name", PINNED)
def test_a_pinned_flat_step_reads_the_declared_rank(name):
    """A flat step whose entries its own norm fixes (with or without a rank cap): on a graph declaring one use per step
    the rank is read (one), and the executed rank-one step's normalised RMS operator is within its tested gain."""
    optimizer, _ = PINNED[name]
    d = derive_for(_declared_branch(), optimizer)
    assert d.grown_operators["W_a"] == ()
    for n in (64, 256):
        step = _batch_one_step(optimizer, d, n, seed=n)
        unit = step / step.pow(2).mean().sqrt()
        assert _rms_operator(unit) <= _tested_gain(d, "W_a", n) + _svd_slack(unit)


@pytest.mark.parametrize("name", PINNED)
def test_a_pinned_flat_step_on_undeclared_counts_states_its_rank(name):
    """Negative control: without declared counts the step reads its counted rank and states that premise
    (`full_rank_gradient`, or `capped_rank_gradient` under a cap)."""
    optimizer, premise = PINNED[name]
    d = derive_for(_branch(), optimizer)
    assert d.grown_operators["W_a"] == () and premise in d.stated


@pytest.mark.parametrize("name", EXECUTED_PINNED)
def test_a_rank_one_pinned_step_breaks_its_stated_premise(name):
    """What that premise excludes, executed: a rank-one step's normalised RMS operator is n, above its tested gain."""
    optimizer, _ = EXECUTED_PINNED[name]
    d = derive_for(_branch(), optimizer)
    n = 64
    step = _batch_one_step(optimizer, d, n, seed=n)
    unit = step / step.pow(2).mean().sqrt()
    assert _tested_gain(d, "W_a", n) <= n / 2
    assert abs(_rms_operator(unit) - n) <= _svd_slack(unit) + n * math.sqrt(n) * EPS * 8     # 8 roundings an entry


@pytest.mark.parametrize("transform", (EXACT_POLAR, UnitRMS(EXACT_POLAR, 0.2, by="shape")))
def test_a_flat_step_whose_entries_carry_the_rank_needs_no_rank_premise(transform):
    """Polar's entries carry sqrt(r) (as does a shape-fixed RMS of them): at the engine's lr its executed rank-one step
    stays within mu N^gain at r = min(fans), with no rank premise."""
    assert not transform.pins_flat_rank and with_rank_premise(transform, (), ()) == ()
    optimizer = Chain(transform, "flat")
    d = derive_for(_branch(), optimizer)
    assert d.grown_operators["W_a"] == () and FULL_RANK_GRADIENT not in d.stated
    n = 64
    at = {"width": n, "depth": 1}
    step = _batch_one_step(optimizer, d, n, seed=n, lr=parameterize(d, optimizer)["W_a"].lr.value(at))
    certified = d.params["W_a"].mu.value(at) * _tested_gain(d, "W_a", n)
    assert _rms_operator(step) <= certified + _svd_slack(step) + n * EPS * certified


def test_a_bare_flat_declaration_states_its_rank():
    """A bare `derive` declaring flat updates solves their entries free of the rank, so the gain's counted rank is a
    premise: `full_rank_gradient` with no rank, `capped_rank_gradient` under a declared cap or `ExactRank`."""
    d = derive(_branch(), Assumptions(update_alignment=Structure.FLAT))
    assert d.grown_operators == {"W_a": (FULL_RANK_GRADIENT,), "W_b": (FULL_RANK_GRADIENT,)}
    assert FULL_RANK_GRADIENT in d.stated
    for rank in (CAP, ExactRank(CAP), ExactRank(N)):
        ranked = Assumptions(update_alignment=Structure.FLAT, update_ranks=(("W_a", rank), ("W_b", rank)))
        d = derive(_contraction_branch(), ranked)
        assert d.grown_operators == {"W_a": (CAPPED_RANK_GRADIENT,), "W_b": (CAPPED_RANK_GRADIENT,)}
