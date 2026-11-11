"""Grown-map operator norms (P44), executed: each update is the step its optimizer descriptor runs
(`torch_optim.update_config`, `EngineOptimizer`) on an executed use (`torch_ops.linear`), each block Jacobian is
autograd's through `torch_ops`, and each example is checked against the derivation's per-use decision
(`Derivation.grown_operators`: () certified at the tested gain, the stated readings, None refuted) and against
`grown-map near identity` staying stated."""
import math
import sys
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest
import torch

from tensor_engine import ADAM, MUON, SGD, Assumptions, Graph, Mono, derive, derive_for, rules, torch_ops
from tensor_engine.assumptions import (DECAYED_UPDATE_OPERATOR, FRACTIONAL_UPDATE_OPERATOR, GROWN_MAP_NEAR_IDENTITY,
                                       INDEPENDENT_UPDATE_OPERATOR, RETRACTED_UPDATE_OPERATOR, SIGN_UPDATE_OPERATOR,
                                       ExactRank, Structure)
from tensor_engine.calculus import (CAPPED_RANK_GRADIENT, FLAT_GRADIENT_SPECTRUM, FULL_RANK_GRADIENT, RANK_READING,
                                   Assignment, Chain, Elementwise, Grafted, Kronecker, Orthogonal, Rotated, Sphere,
                                   SpectralBall, Stiefel, read_rank, with_rank_premise)
from tensor_engine.dual import Dual
from tensor_engine.claims import GROWN_STEP_CERTIFICATE
from tensor_engine.exponents import mono_max
from tensor_engine.graph import DENSE
from tensor_engine.param_geometry import is_matrix, param_geometry
from tensor_engine.parameterization import parameterize
from tensor_engine.primitives.linear import read_fans
from tensor_engine.relative import Relative
from tensor_engine.update_norms import ADAMUON, NORMUON, Clipped, PostSecondMoment, UnitRMS
from tensor_engine.torch_optim import DEFAULT_BETAS, DEFAULT_EPS, EngineOptimizer, _onto, update_config

EPS = sys.float_info.epsilon
DOUBLE = dict(dtype=torch.float64)
N = Mono.of(width=1)
OPERATOR_READINGS = {SIGN_UPDATE_OPERATOR, INDEPENDENT_UPDATE_OPERATOR, FRACTIONAL_UPDATE_OPERATOR}
CAP = Mono.of(width="1/2")       # a flat update's rank cap
EXACT_POLAR = Orthogonal(orthogonaliser="exact_polar")
EXACT_MUON = Chain(EXACT_POLAR, "muon_exact_polar")    # a flat spectrum exactly
EXACT_GRAFT = Chain(Grafted(Elementwise(), EXACT_POLAR), "adam#muon")
# Flat steps whose own norm fixes their entries: rank-one executions exceed the counted-rank gain.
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
    "unit_rms(muon[cap])": (Chain(UnitRMS(CAPPED_POLAR, 0.2, by="actual"), "unit_rms(muon[cap])"),
                            CAPPED_RANK_GRADIENT),
    "relative(muon[cap])": (Chain(Relative(CAPPED_POLAR), "relative(muon[cap])"), CAPPED_RANK_GRADIENT)}
# a sphere's retraction adds a multiple of W to its step: executed on declared counts, stated on undeclared ones
PINNED = {**EXECUTED_PINNED, "sphere(adam#muon, raw)": (Sphere(EXACT_GRAFT, step="raw"), FULL_RANK_GRADIENT)}


# ||U||_R = sqrt(fan_in / fan_out) ||U||_op for U of shape (fan_out, fan_in), certified without an SVD: above by the
# Frobenius norm, below by a witness vector; each with its rounding (a length-k sum: within k eps of its |terms|)
def _fro(u: torch.Tensor) -> float:
    return torch.linalg.matrix_norm(u).item()


def _rms_above(u: torch.Tensor) -> float:
    """>= ||U||_R: sqrt(n/m) ||U||_F, its sum of m n squares rounded up."""
    m, n = u.shape
    return math.sqrt(n / m) * _fro(u) * (1 + m * n * EPS)


def _rms_below(u: torch.Tensor, v: torch.Tensor) -> float:
    """<= ||U||_R: sqrt(n/m) ||U v|| / ||v||, less the product's rounding n eps ||U||_F ||v||."""
    m, n = u.shape
    norm = torch.linalg.vector_norm(v).item()
    return math.sqrt(n / m) * (torch.linalg.vector_norm(u @ v).item() - (n + m) * EPS * _fro(u) * norm) / norm


def _row_witness(u: torch.Tensor) -> torch.Tensor:
    """U's largest row: for a rank-one U, its top right singular direction."""
    return u[int(torch.linalg.vector_norm(u, dim=1).argmax())]


def _branch(act: str = "tanh", wide: str = "1", positions: Mono = Mono(),
            axis: str = "width", power: str = "1", uses: Mono = Mono()) -> Graph:
    """A pre-norm residual block x -> x + L^-1/2 W_b act(W_a rms(x)), W_a: d -> f (d = axis^power, f = d^wide),
    W_b: f -> d; its weight gradients sum over ``positions`` (P_eff)."""
    graph = Graph(positions=positions, uses=uses)
    d_in = graph.dim("in")
    d = graph.dim("d", **{axis: power})
    f = graph.dim("f", **{axis: Fraction(power) * Fraction(wide)})
    d_out = graph.dim("out")
    stream = graph.stream(graph.linear(graph.input("x", d_in, encoding=DENSE), d, "W_e"), "stream",
                          depth=Mono.of(depth=1))
    hidden = graph.act(graph.linear(graph.norm(stream, "ln", gain=False), f, "W_a"), act, name="act")
    out = graph.residual(stream, graph.linear(hidden, d, "W_b"), "res", scale=Mono.of(depth="-1/2"))
    graph.loss(graph.linear(graph.norm(out, "ln_f", gain=False), d_out, "W_out"))
    return graph


def _executed_step(optimizer, d, name: str, w: torch.Tensor, x: torch.Tensor, delta: torch.Tensor,
                   lr: float, **group) -> torch.Tensor:
    """One step of the update ``optimizer`` runs on parameter ``name`` of derivation ``d`` (`update_config`), at weight
    ``w``, on the executed use y = W x (rows of ``x``: positions) with output gradient ``delta``: W_after - W_before."""
    p = torch.nn.Parameter(w.clone())
    (torch_ops.linear(x, p, 1, 1) * delta).sum().backward()
    config = update_config(optimizer, d.graph.params[name], d.params[name].geometry)
    EngineOptimizer([{**config, "params": [p], "lr": lr, "betas": DEFAULT_BETAS, "eps": DEFAULT_EPS, **group}]).step()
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
    gates (identity) the step changes nothing: its row is the direction rms(x) removes."""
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
    w_i, z_i = w1[i] - (w1[i] @ v) * v, w2[:, i]          # row i off v (the update's input), column i
    c0 = math.cosh(0.25) ** -2 - math.cosh(1.0) ** -2
    assert torch.linalg.vector_norm(w_i) >= 0.5 and 0.5 <= torch.linalg.vector_norm(z_i) <= 3
    # |fl(J) - J| <= gamma kappa |W2| |W1| |N| entrywise (three products of length-n sums and the norm's few ops,
    # gamma = (3n + 8) eps; |D| <= 1, N = s (I - v v^T), ||N||_F <= sqrt(n) + 1); Frobenius bounds the operator norm
    # and is submultiplicative over |.|; two Jacobians, then the subtraction's eps (||J0||_F + ||J1||_F)
    products = 2 * (3 * n + 8) * EPS * kappa * _fro(w2) * (_fro(w1) + _fro(step)) * (math.sqrt(n) + 1)
    for act in ("tanh", "identity"):
        jacobian = [torch.autograd.functional.jacobian(lambda y, w=w: _block(y, w, w2, act, kappa), x)
                    for w in (w1, w1 + step)]
        change = jacobian[1] - jacobian[0]
        rounding = products + EPS * (_fro(jacobian[0]) + _fro(jacobian[1]))
        tested = kappa * torch.linalg.vector_norm(_block(x, w1 + step, w2, act, 1) - _block(x, w1, w2, act, 1))
        # the branch change is z_i (act(pre_i + 1) - act(pre_i)), |.| < 1 for tanh, = 1 for the identity
        assert tested <= kappa * torch.linalg.vector_norm(z_i) * (1 + 4 * n * EPS)   # RMS <= 3 kappa / sqrt(n) = 3/L
        if act == "tanh":
            gate = abs(math.cosh(pre[i] + 1) ** -2 - math.cosh(pre[i]) ** -2)
            floor = kappa * s * gate * torch.linalg.vector_norm(z_i) * torch.linalg.vector_norm(w_i)  # on u ∝ w_i
            witness = torch.linalg.vector_norm(change @ (w_i / torch.linalg.vector_norm(w_i))).item()
            assert gate >= c0 and witness >= floor - rounding - n * EPS * _fro(change)    # <= ||Delta A||
            assert depth * floor >= math.sqrt(depth) * s * c0 / 4
        else:
            assert _fro(change) <= rounding                           # >= ||Delta A||


def test_rank_one_sign_update_exceeds_its_tested_gain_and_stays_stated():
    """The reconciliation's sign counterexample through Adam's executed first step: the gradient sum_p delta_p x_p^T
    over P = n positions with Sigma = v v^T, v uniform, has sign pattern sign(xi_i) sign(v^T h_j), rank one: ||S||_R = n
    against the use's tested gain n / sqrt(P_eff) = sqrt(n) on a graph declaring P = N positions, while every position
    has P_eff(e_p) = P and P_* = 1. The fans do not decide it: Adam's grown maps state the sign reading."""
    d = derive_for(_branch(positions=N), ADAM)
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
    assert torch.equal(sign, sign[0, 0] * torch.outer(sign[:, 0], sign[0]))       # exactly rank one: ||S||_R = n
    off = _fro(update - sign)                                  # ||U||_R is within ||U - S||_F of ||S||_R (m = n)
    assert n - off <= _rms_below(update, sign[0]) and _rms_above(update) <= (n + off) * (1 + n * n * EPS)
    assert math.isclose(_tested_gain(d, "W_a", n), math.sqrt(n)) and n - off >= 2 * math.sqrt(n)


def test_aligned_and_flat_updates_are_their_operator_scale():
    """Every normalised update has max(sqrt(n), n / sqrt(m)) <= ||U||_R <= n, n attained by rank one (SGD's executed
    step at one position); an executed exact-polar step on a rank-r gradient has ||U||_R = n / sqrt(r), the engine's
    flat gain at rank cap r. The flat reading retains its counted-rank premise."""
    gen = torch.Generator().manual_seed(1)
    m, n = 24, 96
    tol = (m * n + 2 * n + 8) * EPS          # the normalisation's sum of squares and a witness's sum, relative
    for u in (torch.randn(m, n, generator=gen, **DOUBLE), torch.randint(0, 2, (m, n), generator=gen).double() * 2 - 1):
        u = u * math.sqrt(m * n) / torch.linalg.matrix_norm(u)
        column = torch.eye(n, **DOUBLE)[int(torch.linalg.vector_norm(u, dim=0).argmax())]
        assert _rms_below(u, column) >= math.sqrt(n) * (1 - tol)            # a column carries the average
        assert _rms_below(u, _row_witness(u)) >= n / math.sqrt(m) * (1 - tol)     # a row carries the average
        assert _rms_above(u) <= n * (1 + tol)
    sgd, n = derive_for(_branch(wide="1/2"), SGD), 144
    m = math.isqrt(n)                                        # W_a's declared shape: fans (N, sqrt(N))
    assert sgd.grown_operators == {"W_a": (), "W_b": ()}
    tol = (m * n + 2 * n + 8) * EPS
    x, delta = torch.randn(1, n, generator=gen, **DOUBLE), torch.randn(1, m, generator=gen, **DOUBLE)
    step = _executed_step(SGD, sgd, "W_a", torch.zeros(m, n, **DOUBLE), x, delta, lr=1.0)
    step = step * math.sqrt(m * n) / torch.linalg.matrix_norm(step)
    gain = _tested_gain(sgd, "W_a", n)
    assert gain * (1 - tol) <= _rms_below(step, x[0]) and _rms_above(step) <= gain * (1 + tol)
    r = 6
    capped = EXACT_MUON.with_settings(rank=CAP)
    muon = derive_for(_branch(wide="1/2"), capped)
    assert muon.grown_operators == {"W_a": (CAPPED_RANK_GRADIENT,), "W_b": (CAPPED_RANK_GRADIENT,)}
    assert not set(muon.stated) & OPERATOR_READINGS and GROWN_MAP_NEAR_IDENTITY in muon.stated
    n = r ** 2                                             # fans (n, sqrt(n) = r), rank cap sqrt(n) = r
    x, delta = torch.randn(r, n, generator=gen, **DOUBLE), torch.randn(r, r, generator=gen, **DOUBLE)
    flat = _executed_step(capped, muon, "W_a", torch.zeros(r, n, **DOUBLE), x, delta, lr=1.0)
    flat = flat * math.sqrt(r * n) / torch.linalg.matrix_norm(flat)
    gain = _tested_gain(muon, "W_a", n) / math.sqrt(n / r)     # as an operator norm: ||U||_R = sqrt(n / m) ||U||_op
    # rank <= r: the r eigenvalues of G = U^T U have mean t1 / r and spread s = t2 - t1^2 / r (t1 = tr G, t2 = tr G^2),
    # so t1 / r <= ||U||_op^2 <= t1 / r + sqrt(s (r - 1) / r); flat iff s = 0, here within t's rounding delta t2
    gram = flat.T @ flat
    t1, t2 = torch.trace(gram).item(), gram.pow(2).sum().item()
    delta = (2 * n + n * n + 4) * EPS
    spread = t2 - t1 * t1 / r
    assert spread <= delta * (t2 + t1 * t1 / r)
    above = math.sqrt(t1 / r + math.sqrt((spread + delta * (t2 + t1 * t1 / r)) * (r - 1) / r))
    assert math.sqrt(t1 / r) * (1 - delta) <= gain * (1 + 8 * EPS) and gain <= above * (1 + 8 * EPS)  # gain: a power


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
    assert _rms_below(u, _row_witness(u)) >= n / math.sqrt(m) * (1 - 2 * n * EPS)
    assert n / math.sqrt(m) > 4 * math.sqrt(n)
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


def _spectrum(optimizer, d, name: str = "W_a") -> tuple:
    """The premises on the gradient's rank or spectrum the parameter's transform rests on (`Stated.gradient_rank`)."""
    transform = optimizer.transform_for(d.graph.params[name], d.params[name].geometry)
    return tuple(s for s in transform.assumes if s.gradient_rank)


def test_an_ordinary_muon_operator_reading_keeps_its_spectrum_conditions():
    """Ordinary Muon retains the counted-rank premise and both of its spectrum premises."""
    d = derive_for(_branch(), MUON)
    expected = {FULL_RANK_GRADIENT.name, "orthogonal_flat_spectrum", "orthogonal saturated Newton-Schulz branch"}
    for name in ("W_a", "W_b"):
        reading = d.grown_operators[name]
        assert reading and {s.name for s in reading} == expected
        assert FULL_RANK_GRADIENT in reading
        assert set(reading) <= set(d.stated) & set(d.param_stated[name])
    assert not [i for i in d.issues if "outgrows its tested gain" in i]


def test_operator_accounting_keeps_joint_spectrum_readings_separate_from_failures():
    """Muon is conditional on rank and both spectrum premises; an independent contraction has a failed reading.
    Retraction and decay are additional obligations, never a partition of the transform classifications."""
    from tools.grown_operator_accounting import account, markdown, pr_body

    independent = Assumptions(update_alignment=Structure.INDEPENDENT)
    sphere = Sphere(SGD, step="raw")
    report = account((("aligned", derive_for(_branch(), SGD), SGD),
                      ("muon", derive_for(_branch(), MUON), MUON),
                      ("sphere", derive_for(_branch(), sphere), sphere),
                      ("independent", derive(_contraction_branch(), independent), SGD)))
    spectrum = sorted((FULL_RANK_GRADIENT.name, "orthogonal_flat_spectrum", "orthogonal saturated Newton-Schulz branch"))
    assert report["joint_readings"] == sorted([
        dict(premises=[INDEPENDENT_UPDATE_OPERATOR.name], uses=1), dict(premises=spectrum, uses=2)],
        key=lambda row: row["premises"])
    assert report["counts"] == dict(cases=4, uses=8, derived=4, conditional=3, failed=1, bounded_retractions=0)
    assert report["premise_uses"] == {INDEPENDENT_UPDATE_OPERATOR.name: 1, **dict.fromkeys(spectrum, 2)}
    assert report["cases"]["independent"]["W_b"]["premises"] is None
    assert report["cases"]["independent"]["W_b"]["status"] == "failed"
    for name in ("W_a", "W_b"):
        assert report["cases"]["muon"][name]["premises"] == spectrum
        assert report["cases"]["sphere"][name]["outside_transform"] == [RETRACTED_UPDATE_OPERATOR.name]
    assert report["outside_transform"] == {DECAYED_UPDATE_OPERATOR.name: 4, RETRACTED_UPDATE_OPERATOR.name: 2}
    published = markdown(report)
    assert "4 cases, 8 grown-map uses" in published
    assert "| derived | 4 |\n| conditional | 3 |\n| failed | 1 |" in published
    assert "| `" + "` + `".join(spectrum) + "` | 2 |" in published
    assert f"| `{INDEPENDENT_UPDATE_OPERATOR.name}` | 1 |" in published
    assert f"| `{DECAYED_UPDATE_OPERATOR.name}` | 4 |" in published
    assert f"| `{RETRACTED_UPDATE_OPERATOR.name}` | 2 |" in published
    assert "Bounded retractions: 0 uses (also overlapping)" in published
    assert "raw spheres lack a certified invariant radius" in published
    assert "Only supported raw spectral-ball projections under the Frobenius ceiling discharge retraction" in published
    assert "raw Stiefel iterates can lose equal singular values under post-step coordinate scaling" in published
    assert "Measured validation failures are separate" in published
    body = pr_body(report)
    assert body.count(published) == 1
    assert "Entry-based counted-rank discharge is removed" in body
    assert "`full_rank_gradient` / `capped_rank_gradient`" in body
    assert "`orthogonal_flat_spectrum` and\n`orthogonal saturated Newton-Schulz branch`" in body
    assert "Final-head validation is pending" in body and "Earlier fd259eb runs do not validate" in body
    assert "a separate Windows reference verification" in body
    assert "separate from the derivation classifications above" in body
    assert "NOTES_CX.md" not in body
    assert len(body.split()) <= 850
    for stale in ("130 certified", "190 stated", "128 sign", "62 `full_rank_gradient`",
                  "except after a raw step under the Frobenius ceiling", "Nothing else changes",
                  "no change is expected", "found no survivor"):
        assert stale not in body


def test_published_operator_accounting_rejects_stale_body():
    """Saved-body comparison rejects changes to rank, spectrum, retraction, totals and validation."""
    from tools.grown_operator_accounting import account, check_pr_body, pr_body

    report = account((("muon", derive_for(_branch(), MUON), MUON),))
    validation = "Final revision: recorded-source-and-generated-output-SHA.\nRaw cloud summaries and exit codes."
    published = pr_body(report, validation)
    check_pr_body(report, published, validation)
    for stale in ("130 certified\n" + published,
                  published.replace("`full_rank_gradient` / `capped_rank_gradient`", "no rank premise"),
                  published.replace("`orthogonal_flat_spectrum` and", ""),
                  published.replace("Only supported raw spectral-ball", "All raw sphere and spectral-ball"),
                  published.replace("| conditional | 2 |", "| conditional | 0 |"),
                  published.replace(validation, "Validated fd259eb.")):
        assert stale != published
        with pytest.raises(ValueError, match="published PR body differs"):
            check_pr_body(report, stale, validation)


def test_default_grid_publication_is_brief_and_includes_all_joint_readings():
    from tests.derivation_grid import derivation_cases
    from tools.grown_operator_accounting import account, markdown, pr_body

    report = account((label, derive_for(make(), optimizer, assumptions), optimizer)
                     for label, make, optimizer, assumptions in derivation_cases() if label.endswith(" / default"))
    body = pr_body(report)
    assert body.count(markdown(report)) == 1
    assert len(body.split()) <= 1000
    assert body.count("## Assumption accounting") == body.count("## Validation") == 1


def test_live_publication_check_fetches_github_and_rejects_stale_accounting(monkeypatch, tmp_path, capsys):
    """The publication CLI reads GitHub, never substitutes its own generated draft or hides a fetch failure."""
    import subprocess
    from tools import grown_operator_accounting as accounting

    report = accounting.account((("muon", derive_for(_branch(), MUON), MUON),))
    validation = "Final revision: source-and-regenerated-artifacts-SHA. Raw summaries and exit codes."
    recorded = tmp_path / "validation.md"
    recorded.write_text(validation, encoding="utf-8")
    monkeypatch.setattr(accounting, "derivation_cases", lambda: ())
    monkeypatch.setattr(accounting, "account", lambda _cases: report)
    monkeypatch.setattr(sys, "argv", ["accounting", "--check-live-pr", "SwayStar123/Tensor-Engine#190",
                                     "--validation", str(recorded)])
    calls = []
    live = "130 certified / 190 stated; raw spheres exempt; entry-based rank discharge."

    def fetch(command, **kwargs):
        calls.append(command)
        assert kwargs == dict(check=True, capture_output=True, text=True, encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, live)

    monkeypatch.setattr(accounting.subprocess, "run", fetch)
    with pytest.raises(ValueError, match="published PR body differs"):
        accounting.main()
    assert calls == [["gh", "pr", "view", "190", "--repo", "SwayStar123/Tensor-Engine",
                      "--json", "body", "--jq", ".body"]]
    live = accounting.pr_body(report, validation)
    accounting.main()
    assert "Live PR body matches" in capsys.readouterr().out

    def failed_fetch(command, **kwargs):
        raise subprocess.CalledProcessError(1, command, stderr="network unavailable")

    monkeypatch.setattr(accounting.subprocess, "run", failed_fetch)
    with pytest.raises(subprocess.CalledProcessError):
        accounting.main()


@pytest.mark.parametrize("wide", ("1/2", "1", "2"))
@pytest.mark.parametrize("wrap", (lambda q: q, lambda q: UnitRMS(q, 0.2, by="shape"),
                                  lambda q: Grafted(q, q), lambda q: Grafted(Elementwise(), q)))
def test_a_resolved_dual_keeps_its_rank_premise_through_wrappers(wide, wrap):
    """Resolution and wrappers cannot discharge rank from entry exponents."""
    optimizer = Chain(wrap(Dual(orthogonaliser="exact_polar")))
    d = derive_for(_branch(wide=wide), optimizer)
    expected = (FULL_RANK_GRADIENT,)
    assert d.grown_operators == {"W_a": expected, "W_b": expected}
    for name in ("W_a", "W_b"):
        transform = optimizer.transform_for(d.graph.params[name], d.params[name].geometry)
        assert transform.pins_flat_rank
        assert FULL_RANK_GRADIENT in d.param_stated[name]
    assert not [i for i in d.issues if "outgrows its tested gain" in i]


@pytest.mark.parametrize("axis", ("fan_in", "fan_out"))
@pytest.mark.parametrize("power", ("1/10", "1/6"))
@pytest.mark.parametrize("actual_rms", (False, True))
def test_rank_retention_is_independent_of_axis_names_and_entry_normalization(axis, power, actual_rms):
    """Small resolved fans and entry normalization keep the same rank premise as ordinary width."""
    direction = Dual(orthogonaliser="exact_polar")
    optimizer = Chain(UnitRMS(direction, by="actual") if actual_rms else direction)
    ordinary = derive_for(_branch(), optimizer)
    aliased = derive_for(_branch(axis=axis, power=power), optimizer)
    expected = (FULL_RANK_GRADIENT,)
    assert aliased.grown_operators == ordinary.grown_operators == {"W_a": expected, "W_b": expected}
    assert next(op.attrs["depth"] for op in aliased.graph.ops if op.kind == "stream") == Mono.of(depth=1)
    for name in ("W_a", "W_b"):
        transform = optimizer.transform_for(aliased.graph.params[name], aliased.params[name].geometry)
        assert transform.pins_flat_rank
        assert FULL_RANK_GRADIENT in aliased.param_stated[name]
        assert aliased.params[name].mu.get(axis) == Fraction(power) * ordinary.params[name].mu.get("width")
        assert aliased.params[name].mu.get("depth") == ordinary.params[name].mu.get("depth")
    assert FULL_RANK_GRADIENT in aliased.stated
    assert not [i for i in aliased.issues if "outgrows its tested gain" in i]


def test_rank_retention_does_not_probe_entry_rules(monkeypatch):
    """A fresh entry rule establishes no history-wide operator certificate."""
    def no_probe(self, *args):
        raise AssertionError("rank retention must not probe entries")

    monkeypatch.setattr(UnitRMS, "entry", no_probe)
    fan = Mono.of(fan_in="1/10")
    transform = UnitRMS(Dual(kind="spectral", fan_in=fan, fan_out=fan,
                             orthogonaliser="exact_polar"), by="actual")
    assert transform.pins_flat_rank
    assert with_rank_premise(transform, (), ()) == (FULL_RANK_GRADIENT,)


@pytest.mark.parametrize("transform", (Kronecker(block=(N, N)), Rotated(block=(N, N))))
def test_a_blocked_flat_step_keeps_its_rank_despite_sqrt_rank_entries(transform):
    """Block entry exponents do not discharge rank; the primitive's existing rank premise is kept once."""
    g, fi, fo = Mono.of(gradient=1), Mono.of(fan_in=1), Mono.of(fan_out=1)
    assert replace(transform, rank="one").entry(g, fi, fo) + N * Fraction(1, 2) == transform.entry(g, fi, fo)
    assert transform.pins_flat_rank
    assert with_rank_premise(transform, transform.assumes, transform.assumes) == transform.assumes


def _widening(param, geometry) -> bool:
    return is_matrix(param, geometry) and geometry.fan_in.le(geometry.fan_out)


def test_mixed_assignments_decide_each_use_from_its_descriptor():
    """An assignment by geometry: Adam on the widening matrices, rank-capped Muon on the others, and the reverse. Each
    grown map's decision follows its descriptor's structure: sign stated, flat conditional on rank and spectrum."""
    capped = MUON.with_settings(rank=CAP)
    for widening_sign in (True, False):
        first, second = (ADAM, capped) if widening_sign else (capped, ADAM)
        mixed = Assignment([(_widening, first, None), (lambda _param, _geometry: True, second, None)], "mixed")
        d = derive_for(_contraction_branch(), mixed)
        sign, flat = ("W_a", "W_b") if widening_sign else ("W_b", "W_a")
        assert d.grown_operators == {sign: (SIGN_UPDATE_OPERATOR,),
                                     flat: (CAPPED_RANK_GRADIENT, *_spectrum(mixed, d, flat))}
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


def _declared_branch(n_base: int = 64, uses: Mono = Mono(), base_uses: int = 1) -> Graph:
    """`_branch` with its counts declared: ``uses`` per step (one by default) and base sizes, so the rank is read."""
    graph = Graph(uses=uses)
    d_in, d, f, d_out = (graph.dim("in", base_size=8), graph.dim("d", width=1, base_size=n_base),
                         graph.dim("f", width=1, base_size=n_base), graph.dim("out", base_size=8))
    stream = graph.stream(graph.linear(graph.input("x", d_in, encoding=DENSE), d, "W_e", base_uses=base_uses), "stream",
                          depth=Mono.of(depth=1))
    hidden = graph.act(graph.linear(graph.norm(stream, "ln", gain=False), f, "W_a", base_uses=base_uses), "tanh", name="act")
    out = graph.residual(stream, graph.linear(hidden, d, "W_b", base_uses=base_uses), "res", scale=Mono.of(depth="-1/2"))
    graph.loss(graph.linear(graph.norm(out, "ln_f", gain=False), d_out, "W_out", base_uses=base_uses))
    return graph


def _tested_gain(d, use: str, n: int) -> float:
    """The use's tested gain as the derivation reads it (its structure and rank), at width n."""
    op = next(op for op in d.graph.ops if op.output.name == use)
    how, rank = rules.param_structure(op, d.assumptions), rules.update_rank(op, d.assumptions)
    gains = rules.update_gains(*read_fans(op), how, positions=op.attrs["positions"], rank=rank)
    return mono_max(gains).value({"width": n})


def _batch_one_step(optimizer, d, n: int, seed: int, lr: float = 1.0) -> torch.Tensor:
    """W_a's executed step on one position (a rank-one gradient) from a Gaussian init."""
    gen = torch.Generator().manual_seed(seed)
    w = torch.randn(n, n, generator=gen, **DOUBLE) / math.sqrt(n)
    x, delta = torch.randn(1, n, generator=gen, **DOUBLE), torch.randn(1, n, generator=gen, **DOUBLE)
    return _executed_step(optimizer, d, "W_a", w, x, delta, lr)


@pytest.mark.parametrize("name", PINNED)
def test_a_pinned_flat_step_reads_the_declared_rank(name):
    """A flat step whose entries its own norm fixes (with or without a rank cap): on a graph declaring one use per step
    the rank is read (one): its tested gain is the ceiling n, which the executed step's normalised RMS operator is
    within (its Frobenius norm is n)."""
    optimizer, _ = PINNED[name]
    d = derive_for(_declared_branch(), optimizer)
    assert d.grown_operators["W_a"] == ()
    for n in (64, 256):
        step = _batch_one_step(optimizer, d, n, seed=n)
        unit = step / step.pow(2).mean().sqrt()
        assert _rms_above(unit) <= _tested_gain(d, "W_a", n) * (1 + 3 * n * n * EPS)


@pytest.mark.parametrize("name", PINNED)
def test_a_pinned_flat_step_on_undeclared_counts_states_its_rank(name):
    """Negative control: without declared counts the step reads its counted rank and rests on that premise
    (`full_rank_gradient`, or `capped_rank_gradient` under a cap), besides its transform's spectrum premises."""
    optimizer, premise = PINNED[name]
    d = derive_for(_branch(), optimizer)
    assert d.grown_operators["W_a"] == tuple(dict.fromkeys((premise, *_spectrum(optimizer, d))))
    assert premise in d.stated


@pytest.mark.parametrize("name", EXECUTED_PINNED)
def test_a_rank_one_pinned_step_breaks_its_stated_premise(name):
    """What that premise excludes, executed: a rank-one step's normalised RMS operator is n (its largest row a
    witness), at least twice its tested gain."""
    optimizer, _ = EXECUTED_PINNED[name]
    d = derive_for(_branch(), optimizer)
    n = 64
    step = _batch_one_step(optimizer, d, n, seed=n)
    unit = step / step.pow(2).mean().sqrt()
    assert _rms_below(unit, _row_witness(unit)) >= 2 * _tested_gain(d, "W_a", n)


@pytest.mark.parametrize("transform", (EXACT_POLAR, Grafted(EXACT_POLAR, EXACT_POLAR),
                                       Clipped(EXACT_POLAR, d=0.01),
                                       Clipped(Grafted(EXACT_POLAR, EXACT_POLAR), d=0.01)))
def test_exact_square_polar_operator_bound_needs_no_rank_premise(transform):
    """The declared history-wide bound certifies the operator even when the counted full rank is false."""
    assert transform.pins_flat_rank and with_rank_premise(transform, (), ()) == (FULL_RANK_GRADIENT,)
    optimizer = Chain(transform, "flat")
    d = derive_for(_branch(), optimizer)
    assert d.grown_operators == {"W_a": (), "W_b": ()}
    assert GROWN_MAP_NEAR_IDENTITY in d.stated
    # Operator upper bounds do not discharge coefficient/attainment conditions.
    assert FULL_RANK_GRADIENT in d.stated
    n = 64
    at = {"width": n, "depth": 1}
    step = _batch_one_step(optimizer, d, n, seed=n, lr=parameterize(d, optimizer)["W_a"].lr.value(at))
    certified = d.params["W_a"].mu.value(at) * _tested_gain(d, "W_a", n)
    # a rank-one step: its Frobenius norm is its operator; equality up to the two sides' rounding
    assert _rms_above(step) <= certified * (1 + 8 * EPS) * (1 + 2 * n * n * EPS)
    state = {}
    for t, gradient in enumerate((torch.zeros(n, n, **DOUBLE), torch.eye(n, **DOUBLE), torch.ones(n, n, **DOUBLE),
                                  torch.zeros(n, n, **DOUBLE), torch.diag(torch.arange(n, **DOUBLE))), 1):
        direction = transform.execute(gradient, state, t, DEFAULT_BETAS, DEFAULT_EPS)
        # An SVD/matrix product has O(n^2) rounding; no spectrum flattening or rank lower bound is assumed.
        assert torch.linalg.matrix_norm(direction, ord=2).item() <= 1 + 2 * n * n * EPS


@pytest.mark.parametrize("transform", (Orthogonal(), CAPPED_POLAR, UnitRMS(EXACT_POLAR, by="actual"),
                                       UnitRMS(EXACT_POLAR, by="shape"), Relative(EXACT_POLAR),
                                       PostSecondMoment(EXACT_POLAR), Kronecker(e_left=0.25, e_right=0.25),
                                       Grafted(Elementwise(), EXACT_POLAR)))
def test_operator_certificates_refuse_undeclared_transform_compositions(transform):
    """Neither entry formulas, an inner certificate nor spectral structure is an operator declaration."""
    assert transform.operator_bound(N, N) is None
    d = derive_for(_branch(), Chain(transform))
    assert d.grown_operators["W_a"]
    assert any(s in d.grown_operators["W_a"] for s in (FULL_RANK_GRADIENT, CAPPED_RANK_GRADIENT))


@pytest.mark.parametrize("wide", ("1/2", "2"))
def test_square_polar_operator_certificate_refuses_other_use_fans(wide):
    d = derive_for(_branch(wide=wide), EXACT_MUON)
    assert d.grown_operators == {"W_a": (FULL_RANK_GRADIENT,), "W_b": (FULL_RANK_GRADIENT,)}


@pytest.mark.parametrize("step", ("normalized", "tangent"))
def test_polar_operator_certificate_does_not_cover_a_manifold_step(step):
    d = derive_for(_branch(), Sphere(EXACT_MUON, step=step))
    assert d.grown_operators["W_a"] == (FULL_RANK_GRADIENT,)
    assert RETRACTED_UPDATE_OPERATOR in d.param_stated["W_a"]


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
    # a per-parameter declaration is no descriptor evidence either; executed, a rank-one step there is n against sqrt(n)
    d = derive(_branch(), Assumptions(structures=(("W_a", Structure.FLAT), ("W_b", Structure.FLAT))))
    assert d.grown_operators == {"W_a": (FULL_RANK_GRADIENT,), "W_b": (FULL_RANK_GRADIENT,)}
    n = 64
    step = _batch_one_step(SGD, d, n, seed=n)
    assert _rms_below(step / step.pow(2).mean().sqrt(), step[0]) >= 2 * _tested_gain(d, "W_a", n) == 2 * math.sqrt(n)


def test_a_supplied_rank_reading_is_evidence_only_as_this_graphs_own():
    """An `ExactRank` marked read in supplied assumptions is re-read off the graph: on undeclared counts it is a
    declared rank (`capped_rank_gradient`; executed, a rank-one step is n against its gain sqrt(n)); on counts that
    read it, the reading's own premises; on counts reading another rank, declared again."""
    forged = Assumptions(update_alignment=Structure.FLAT, update_ranks=(("W_a", ExactRank.reading(N)),
                                                                        ("W_b", ExactRank.reading(N))))
    d = derive(_branch(), forged)
    assert d.grown_operators == {"W_a": (CAPPED_RANK_GRADIENT,), "W_b": (CAPPED_RANK_GRADIENT,)}
    n = 64
    step = _batch_one_step(SGD, d, n, seed=n)
    assert _rms_below(step / step.pow(2).mean().sqrt(), step[0]) >= 2 * _tested_gain(d, "W_a", n) == 2 * math.sqrt(n)
    graph = _declared_branch(uses=CAP, base_uses=8)
    reading = read_rank(param_geometry(graph)["W_a"], None)
    assert reading.rank == ExactRank(CAP) and RANK_READING in reading.stated
    for rank, expected in ((CAP, reading.stated), (N, (CAPPED_RANK_GRADIENT,))):
        ranked = Assumptions(update_alignment=Structure.FLAT, update_ranks=(("W_a", ExactRank.reading(rank)),
                                                                            ("W_b", ExactRank.reading(rank))))
        assert derive(graph, ranked).grown_operators == {"W_a": expected, "W_b": expected}


@pytest.mark.parametrize("power", (Fraction(1, 8), Fraction(1, 4)))
def test_a_fresh_kronecker_step_cannot_discharge_its_counted_rank(power):
    """Rank-capped Kronecker (r_c = sqrt(N)) with exponents e: its entries carry r^(2e). At a rank-one gradient s u v^T,
    executed at the engine's lr, ||dW||_R / (mu N^gain) reaches r_c^(1/2 - 2e): unbounded for e = 1/8 (the cap's
    premise stays), 1 for e = 1/4. Both retain the counted-rank premise for later executed steps."""
    transform = Kronecker(e_left=float(power), e_right=float(power), rank=CAP)
    optimizer = Chain(transform, "kronecker")
    d = derive_for(_branch(), optimizer)
    assert d.grown_operators["W_a"] == (CAPPED_RANK_GRADIENT, *_spectrum(optimizer, d))
    assert CAPPED_RANK_GRADIENT in d.stated
    g = Mono.of(gradient=1)
    carried = (transform.entry(g, N, N) - replace(transform, rank="one").entry(g, N, N)).get("width")
    excess = CAP.get("width") / 2 - carried
    assert excess == CAP.get("width") * (Fraction(1, 2) - 2 * power)
    for n in (64, 256, 1024):
        at, rule, r = {"width": n, "depth": 1}, parameterize(d, optimizer)["W_a"], d.params["W_a"]
        x = r.activation.value(at) * torch.ones(1, n, **DOUBLE)
        delta = r.grad_out.value(at) * torch.ones(1, n, **DOUBLE)
        w = torch.randn(n, n, generator=torch.Generator().manual_seed(n), **DOUBLE) / math.sqrt(n)
        step = _executed_step(optimizer, d, "W_a", w, x, delta, rule.lr.value(at))
        bound = r.mu.value(at) * _tested_gain(d, "W_a", n)
        assert _rms_below(step, x[0]) >= n ** float(excess) * bound * (1 - n * n * EPS)
        if excess == 0:
            assert _rms_above(step) <= 2 * bound       # first-step control, within a constant's room


def test_a_carried_rank_rests_on_the_transforms_own_spectrum_premises():
    """Kronecker (1/2, 1/2) carries its rank in its entries only under its own `full_rank_gradient` and
    `flat_gradient_spectrum`: the use reads them, not (). Executed at the engine's lr, eps and betas on two
    one-position gradients G_k = delta_k^T x_k with orthogonal directions (constant and alternating signs), the second
    step reuses step one's roots (`Kronecker.every`): P = (s^2 + eps)^-1/2 on G_1's directions, eps^-1/2 off them, so
    U_2 = (b1 (1 - b1) G_1 / (s_1^2 + eps) + (1 - b1) G_2 / eps) / (1 - b1^2), s_1 = ||G_1||_op. Its G_2 part is
    rank one at entries lr |G_2| / eps (the engine's mu): ||dW||_R = n RMS(dW) is sqrt(n) times the tested gain."""
    optimizer = Chain(Kronecker(e_left=0.5, e_right=0.5), "kronecker")
    d = derive_for(_branch(), optimizer)
    assert d.grown_operators["W_a"] == (FULL_RANK_GRADIENT, FLAT_GRADIENT_SPECTRUM)
    assert d.grown_operators["W_a"] == _spectrum(optimizer, d)
    rule, r = parameterize(d, optimizer)["W_a"], d.params["W_a"]
    for n in (64, 256, 1024):
        at = {"width": n, "depth": 1}
        lr, eps = rule.lr.value(at), rule.eps.value(at)
        b1, b2 = 1 - rule.one_minus_beta1.value(at), 1 - rule.one_minus_beta2.value(at)
        p = torch.nn.Parameter(torch.zeros(n, n, **DOUBLE))
        config = update_config(optimizer, d.graph.params["W_a"], r.geometry)
        engine = EngineOptimizer([{**config, "params": [p], "lr": lr, "betas": (b1, b2), "eps": eps}])
        signs = (torch.ones(1, n, **DOUBLE), torch.ones(1, n, **DOUBLE).index_fill(1, torch.arange(1, n, 2), -1.0))
        grads = []
        for sign in signs:
            x, delta = r.activation.value(at) * sign, r.grad_out.value(at) * sign
            grads.append(delta.T @ x)
            engine.zero_grad()
            (torch_ops.linear(x, p, 1, 1) * delta).sum().backward()
            before = p.detach().clone()
            engine.step()
        step, (g1, g2) = p.detach() - before, grads
        s1 = torch.linalg.matrix_norm(g1).item()                 # rank one: ||G_1||_op = ||G_1||_F
        expected = -lr * (b1 * (1 - b1) * g1 / (s1 * s1 + eps) + (1 - b1) * g2 / eps) / (1 - b1 * b1)
        # eigh's backward error n eps ||L_1 + eps I|| on the eigenvalue eps, over the n^2 products
        tol = n * n * EPS * (1 + s1 * s1 / eps)
        assert _fro(step - expected) <= tol * _fro(expected)
        # b1 = 0 here: dW = -lr G_2 / eps, rank one, so ||dW||_R = n RMS(dW) (witness x_2 meets the Frobenius bound)
        assert b1 == 0 and _rms_below(step, signs[1][0]) >= _rms_above(step) * (1 - 2 * tol)
        assert _rms_below(step, signs[1][0]) >= lr * _fro(g2) / eps * (1 - 2 * tol)
        gain = r.mu.value(at) * _tested_gain(d, "W_a", n)          # ||G_2||_F: n^2 squares summed
        assert math.isclose(lr * _fro(g2) / eps, math.sqrt(n) * gain, rel_tol=n * n * EPS)


def test_cached_quarter_power_roots_keep_the_capped_rank_premise():
    """G1 = s sum_{j<=r} e_j e_j^T, G2 = g n e_1 e_1^T, r = sqrt(n), s = g n / sqrt(r).
    Both have flat nonzero spectra and Frobenius norm g n. With eps = s^2, reused quarter roots give
    Q2 = sqrt(r/2) e_1 e_1^T: attained entry RMS sqrt(r/2)/n, but operator excess sqrt(r/2).
    The graph declares growing uses, without base counts establishing an attained rank."""
    transform = Kronecker(e_left=0.25, e_right=0.25, rank=CAP, every=10)
    optimizer = Chain(transform)
    d = derive_for(_branch(uses=CAP), optimizer)
    rule, result = parameterize(d, optimizer)["W_a"], d.params["W_a"]
    for n in (64, 256):
        at, rank = {"width": n, "depth": 1}, math.isqrt(n)
        g, mu = result.grad.value(at), result.mu.value(at)
        lr, eps = rule.lr.value(at), rule.eps.value(at)
        b1, b2 = 1 - rule.one_minus_beta1.value(at), 1 - rule.one_minus_beta2.value(at)
        s = g * n / math.sqrt(rank)
        # Two n-wide products per root application, two rank-wide outer-product sums, plus scalar roots/divisions.
        tol = (4 * n + 2 * rank + 32) * EPS
        assert b1 == 0 and math.isclose(eps, s * s, rel_tol=8 * EPS)
        assert math.isclose(lr, mu * n / math.sqrt(rank), rel_tol=8 * EPS)
        p = torch.nn.Parameter(torch.zeros(n, n, **DOUBLE))
        config = update_config(optimizer, d.graph.params["W_a"], result.geometry)
        engine = EngineOptimizer([{**config, "params": [p], "lr": lr, "betas": (b1, b2), "eps": eps}])
        basis = torch.eye(n, **DOUBLE)[:rank]
        first = math.sqrt(s) * basis
        second = math.sqrt(g * n / rank) * basis[:1].expand(rank, -1)
        for t, inputs in enumerate((first, second), 1):
            engine.zero_grad()
            (torch_ops.linear(inputs, p, 1, 1) * inputs).sum().backward()
            gradient = p.grad.detach()
            diagonal = gradient.diagonal()
            nonzero = diagonal[diagonal != 0]
            assert torch.equal(gradient, torch.diag(diagonal))
            assert nonzero.numel() == (rank if t == 1 else 1)
            assert torch.equal(nonzero, nonzero[0].expand_as(nonzero))     # flat nonzero spectrum at both steps
            assert math.isclose(_fro(gradient), g * n, rel_tol=tol)
            before = p.detach().clone()
            engine.step()
            state = engine.state[p]
            if t == 1:
                roots = state["PL"].clone(), state["PR"].clone()
            else:
                assert torch.equal(state["PL"], roots[0]) and torch.equal(state["PR"], roots[1])
        step = p.detach() - before
        expected = -lr * math.sqrt(rank / 2) * torch.outer(basis[0], basis[0])
        assert _fro(step - expected) <= tol * _fro(expected)
        predicted_entry = transform.entry(result.grad, N, N).value(at)
        assert math.isclose(_fro(step) / (lr * n), predicted_entry / math.sqrt(2), rel_tol=tol)
        budget = mu * _tested_gain(d, "W_a", n)
        assert math.isclose(budget, mu * n / math.sqrt(rank), rel_tol=tol)
        excess = _rms_below(step, basis[0]) / budget
        assert math.isclose(excess, math.sqrt(rank / 2), rel_tol=2 * tol)
        assert excess > 1
    # Before the fix this was (FLAT_GRADIENT_SPECTRUM,) despite the growing, attained two-step excess above.
    assert transform.pins_flat_rank
    assert with_rank_premise(transform, transform.assumes, transform.assumes) == (
        FLAT_GRADIENT_SPECTRUM, CAPPED_RANK_GRADIENT)
    assert d.grown_operators == dict.fromkeys(("W_a", "W_b"), (CAPPED_RANK_GRADIENT, FLAT_GRADIENT_SPECTRUM))
    assert CAPPED_RANK_GRADIENT in d.stated
    assert CAPPED_RANK_GRADIENT in d.param_stated["W_a"] and CAPPED_RANK_GRADIENT in rule.assumes


def test_a_flat_step_refusing_every_lower_rank_keeps_its_premise():
    """An entrywise post-moment of a linear-branch orthogonaliser refuses a growing cap and the linear branch refuses a
    fixed rank: rank retention requires no admissible entry probe."""
    transform = PostSecondMoment(Orthogonal(branch="linear"), block="entry")
    assert transform.pins_flat_rank
    optimizer = Chain(transform, "post_moment(linear)")
    d = derive_for(_branch(), optimizer)
    expected = tuple(dict.fromkeys((FULL_RANK_GRADIENT, *_spectrum(optimizer, d))))
    assert d.grown_operators == {"W_a": expected, "W_b": expected}


@pytest.mark.parametrize("wrap", (lambda q: q, lambda q: UnitRMS(q, 0.2, by="actual"),
                                  lambda q: UnitRMS(q, 0.2, by="shape"), Clipped))
def test_a_graft_onto_itself_composes_as_that_transform(wrap):
    """Grafted(Q, Q) executes Q: under any wrapper it decides the rank premise as the wrapper of Q does."""
    graft, polar = wrap(Grafted(EXACT_POLAR, EXACT_POLAR)), wrap(EXACT_POLAR)
    assert graft.pins_flat_rank == polar.pins_flat_rank
    assert with_rank_premise(graft, (), ()) == with_rank_premise(polar, (), ())
    assert derive_for(_branch(), Chain(graft, "graft")).grown_operators == \
        derive_for(_branch(), Chain(polar, "polar")).grown_operators


def test_a_manifold_steps_retraction_is_stated_outside_its_transform():
    """Sphere(Muon, raw) at W = (I + sqrt(n) v v^T) / sqrt(2 + 2 / sqrt(n)) (||W||_F = sqrt(n)) and G = I: the polar
    direction is I (RMS operator lr, its flat gain), but the retraction's first-order -lr (I - <W, I> / n W) moves v by
    lr (sqrt(n) - 1) / 2. Stated, not certified."""
    optimizer = Sphere(EXACT_MUON, step="raw")
    d = derive_for(_branch(), optimizer)
    assert d.grown_operators["W_a"] == () and FULL_RANK_GRADIENT in d.stated
    assert RETRACTED_UPDATE_OPERATOR in d.param_stated["W_a"] and RETRACTED_UPDATE_OPERATOR in d.stated
    assert DECAYED_UPDATE_OPERATOR not in d.stated                                    # the radius replaces decay
    n, lr = 256, 1e-6
    v = torch.ones(n, **DOUBLE) / math.sqrt(n)
    w = (torch.eye(n, **DOUBLE) + math.sqrt(n) * torch.outer(v, v)) / math.sqrt(2 + 2 / math.sqrt(n))
    eye = torch.eye(n, **DOUBLE)
    step = _executed_step(optimizer, d, "W_a", w, eye, eye, lr)          # gradient delta^T x = I
    assert _rms_below(step, v) >= lr * ((math.sqrt(n) - 1) / 2 - 1) > 4 * lr  # first order, lr^2 n terms aside


def test_decoupled_decay_is_stated_outside_its_transform():
    """Muon with decoupled decay at a spectrally coherent W = sqrt(n) v v^T (||W||_op = ||W||_F = sqrt(n)): the polar
    part of the step has RMS operator lr, the decay part lr wd sqrt(n) along v. Stated, not certified."""
    d = derive_for(_branch(), EXACT_MUON)
    assert d.grown_operators["W_a"] == () and DECAYED_UPDATE_OPERATOR in d.param_stated["W_a"]
    n, lr, wd = 64, 1e-3, 1.0
    gen = torch.Generator().manual_seed(n)
    v = torch.ones(n, **DOUBLE) / math.sqrt(n)
    eye = torch.eye(n, **DOUBLE)
    step = _executed_step(EXACT_MUON, d, "W_a", math.sqrt(n) * torch.outer(v, v), eye,
                          torch.randn(n, n, generator=gen, **DOUBLE), lr, weight_decay=wd)
    assert _rms_below(step, v) >= lr * (wd * math.sqrt(n) - 1) > 4 * lr        # decay along v, less the polar part


def test_decay_at_the_engines_coefficients_outgrows_an_aligned_step():
    """SGD's aligned use is certified by the Frobenius ceiling, but the engine's decay is sized by the init (lr wd =
    Theta(1) on an init_std entry), not the update: at depth L its RMS operator is ~ c sqrt(L) times the step's. Stated
    whatever the structure; without decay the executed step stays within its tested gain."""
    d = derive_for(_branch(), SGD)
    assert d.grown_operators["W_a"] == () and DECAYED_UPDATE_OPERATOR in d.param_stated["W_a"]
    n, depth, c = 128, 256, 0.5
    at = {"width": n, "depth": depth}
    rule, r = parameterize(d, SGD)["W_a"], d.params["W_a"]
    gen = torch.Generator().manual_seed(n)
    w = rule.init_std.value(at) * torch.randn(n, n, generator=gen, **DOUBLE)
    x = r.activation.value(at) * torch.randn(1, n, generator=gen, **DOUBLE)
    delta = r.grad_out.value(at) * torch.randn(1, n, generator=gen, **DOUBLE)
    lr, bound = rule.lr.value(at), r.mu.value(at) * _tested_gain(d, "W_a", n)
    plain = _executed_step(SGD, d, "W_a", w, x, delta, lr)
    decayed = _executed_step(SGD, d, "W_a", w, x, delta, lr, weight_decay=c / lr)
    assert _rms_above(plain) <= 2 * bound                         # rank one: ||U||_R = n rms(U), the ceiling
    top = torch.linalg.svd(decayed)[2][0]
    assert _rms_below(decayed, top) >= 4 * bound


RANK_ONE_MUON = MUON.with_settings(rank=Mono())


def _coherent(n: int, gen: torch.Generator) -> torch.Tensor:
    """A spectrally coherent weight (Z + 1 1^T) / sqrt(2 n): ||W||_op ~ ||W||_F."""
    return (torch.randn(n, n, generator=gen, **DOUBLE) + 1) / math.sqrt(2 * n)


# a raw step's transform output's Frobenius norm per unit lr, at gradient G (SGD: G; rank-one polar: 1)
@pytest.mark.parametrize("optimizer, unit", ((Sphere(SGD, step="raw"), _fro),
                                             (Sphere(RANK_ONE_MUON, per="row", step="raw"), lambda g: 1.0)))
def test_an_aligned_raw_steps_retraction_is_within_twice_its_frobenius_ceiling(optimizer, unit):
    """At nonzero ordinary radii the raw retraction obeys the ceiling, but this single step does not establish that
    every iterate stays on the sphere: the retraction remains stated. The fixed radius replaces decay."""
    d = derive_for(_branch(), optimizer)
    assert d.grown_operators["W_a"] == ()
    assert RETRACTED_UPDATE_OPERATOR in d.param_stated["W_a"] and RETRACTED_UPDATE_OPERATOR in d.stated
    assert DECAYED_UPDATE_OPERATOR not in d.stated
    n, lr = 128, 0.3
    gen = torch.Generator().manual_seed(n)
    w = _coherent(n, gen)
    x, delta = torch.randn(1, n, generator=gen, **DOUBLE), torch.randn(1, n, generator=gen, **DOUBLE)
    step = _executed_step(optimizer, d, "W_a", w, x, delta, lr)
    assert _fro(step) <= 2 * lr * unit(torch.outer(delta[0], x[0])) * (1 + n * n * EPS)


@pytest.mark.parametrize("per", ("matrix", "row"))
def test_a_small_radius_retraction_is_the_nearest_point(per):
    """The executed nonzero retraction at a radius far below the old clamp: W = r u v^T, r = 1e-14, and a
    gradient through the executed use making the raw step -e W; the retraction maps (1 - e) W back to W exactly
    (rescaling, within its rounding), never further than 2 ||e W||_F."""
    optimizer = Sphere(SGD, per=per, step="raw")
    d = derive_for(_branch(), optimizer)
    assert d.grown_operators["W_a"] == ()
    assert RETRACTED_UPDATE_OPERATOR in d.param_stated["W_a"] and RETRACTED_UPDATE_OPERATOR in d.stated
    n, radius, e = 64, 1e-14, 1e-6
    u = torch.ones(n, **DOUBLE) / math.sqrt(n)
    w = radius * torch.outer(u, u)
    step = _executed_step(optimizer, d, "W_a", w, u[None], e * radius * u[None], lr=1.0)    # gradient e W
    assert _fro(step) <= 2 * e * _fro(w) and _fro(step) <= n * n * EPS * _fro(w)     # the norm: n^2 squares


@pytest.mark.parametrize("per, side, shape", (("matrix", "in", (1, 1)),
                                           ("row", "in", (2, 1)), ("row", "out", (1, 2))))
@pytest.mark.parametrize("radius", (0.0, 128.0))
def test_a_float16_normalized_sphere_step_does_not_overflow(per, side, shape, radius):
    """128 / 2^-10 overflows half precision, though the normalized direction 128 is representable.
    Every nonzero operation here is exact in float16; zero-radius and zero-vector controls stay zero."""
    optimizer = Sphere(SGD, per=per, step="normalized")
    d = derive_for(_branch(), optimizer)
    w = torch.zeros(shape, dtype=torch.float16)
    w[0, 0] = radius
    x = torch.eye(shape[1], dtype=w.dtype)
    delta = torch.zeros(shape[1], shape[0], dtype=w.dtype)
    delta[0, 0] = 2**-10
    step = _executed_step(optimizer, d, "W_a", w, x, delta, lr=1 / 8, side=side, betas=(0.0, 0.99))
    assert torch.isfinite(step).all()
    assert torch.equal(step, torch.zeros_like(w))     # 128 -> 112 -> 128; all other entries stay zero


@pytest.mark.parametrize("per, side, shape", (("matrix", "in", (1, 1)),
                                           ("row", "in", (2, 1)), ("row", "out", (1, 2))))
def test_a_float16_sphere_retraction_does_not_overflow(per, side, shape):
    """Cancel W, then take a raw step to -2^-10: retraction must reach -128 without forming 128 / 2^-10."""
    optimizer = Sphere(SGD, per=per, step="raw")
    d = derive_for(_branch(), optimizer)
    p = torch.nn.Parameter(torch.zeros(shape, dtype=torch.float16))
    with torch.no_grad():
        p[0, 0] = 128
    expected = -p.detach().clone()
    config = update_config(optimizer, d.graph.params["W_a"], d.params["W_a"].geometry, side=side)
    engine = EngineOptimizer([{**config, "params": [p], "lr": 1.0, "betas": (0.0, 0.99)}])
    x = torch.eye(shape[1], dtype=p.dtype)
    for cotangent in (128.0, 2**-10):
        engine.zero_grad()
        delta = torch.zeros(shape[1], shape[0], dtype=p.dtype)
        delta[0, 0] = cotangent
        (torch_ops.linear(x, p, 1, 1) * delta).sum().backward()
        assert torch.equal(p.grad, delta.T)
        engine.step()
        assert torch.isfinite(p).all()
        assert torch.equal(p, torch.zeros_like(p) if cotangent == 128.0 else expected)


@pytest.mark.parametrize("per, side, transpose", (("matrix", "in", False),
                                               ("row", "in", False), ("row", "out", True)))
@pytest.mark.parametrize("step", ("raw", "normalized"))
def test_a_zero_sphere_update_preserves_representable_float16_coordinates(per, side, transpose, step):
    """W=[128, 2^-20] and a zero gradient must preserve the 2^-5 output on x=[0, 2^15].
    Dividing in float16 first erases 2^-27 before the radius is restored. All assertions are exact."""
    optimizer = Sphere(SGD, per=per, step=step)
    d = derive_for(_branch(), optimizer)
    w = torch.tensor([[128.0, 2**-20], [0.0, 0.0]], dtype=torch.float16)
    if transpose:
        w = w.T.contiguous()
    p = torch.nn.Parameter(w.clone())
    config = update_config(optimizer, d.graph.params["W_a"], d.params["W_a"].geometry, side=side)
    engine = EngineOptimizer([{**config, "params": [p], "lr": 1.0, "betas": (0.0, 0.99)}])
    x = torch.tensor([[0.0, 2**15]], dtype=w.dtype)

    def output():
        return torch_ops.linear(x, p.T if transpose else p, 1, 1)

    before = output().detach().clone()
    assert torch.equal(before, torch.tensor([[2**-5, 0.0]], dtype=w.dtype))
    (output() * 0).sum().backward()
    assert torch.equal(p.grad, torch.zeros_like(p))
    engine.step()
    assert torch.equal(p, w)
    assert torch.equal(output(), before)


@pytest.mark.parametrize("dtype, large, small", ((torch.float16, 7, -20), (torch.bfloat16, 127, -132),
                                               (torch.float32, 127, -148), (torch.float64, 1023, -1073)))
def test_sphere_scaling_preserves_coordinates_across_the_storage_range(dtype, large, small):
    """Identity rescaling and a huge radius/norm ratio, each with two nonzero coordinates and exact power-of-two results.
    The double case requires binary scaling even when the intermediate dtype is already double."""
    vector = torch.tensor([2.0**large, 2.0**small], dtype=dtype)
    radius = torch.tensor(2.0**large, dtype=dtype)
    assert torch.equal(_onto(vector, radius, radius), vector)
    vector = torch.tensor([2.0**small, 2.0**(small - 1), 0.0], dtype=dtype)
    norm = torch.tensor(2.0**(small + 1), dtype=dtype)
    expected = torch.tensor([2.0**(large - 1), 2.0**(large - 2), 0.0], dtype=dtype)
    assert torch.equal(_onto(vector, radius, norm), expected)


@pytest.mark.parametrize("per", ("matrix", "row"))
def test_a_raw_sphere_keeps_its_premise_after_an_iterate_reaches_zero(per):
    """Two executed rank-one uses: Delta_1 = -W leaves zero off the sphere; Delta_2 = -e W then retracts to -W.
    Its change is 1/e times the raw step, so the nonzero-only projection cannot justify an unconditional exemption."""
    optimizer = Sphere(SGD, per=per, step="raw")
    d = derive_for(_branch(), optimizer)
    assert d.grown_operators["W_a"] == ()
    assert RETRACTED_UPDATE_OPERATOR in d.param_stated["W_a"] and RETRACTED_UPDATE_OPERATOR in d.stated
    n, radius, e = 4, 1e-14, 1e-6
    u = torch.ones(n, **DOUBLE) / math.sqrt(n)
    w = radius * torch.outer(u, u)
    p = torch.nn.Parameter(w.clone())
    config = update_config(optimizer, d.graph.params["W_a"], d.params["W_a"].geometry)
    engine = EngineOptimizer([{**config, "params": [p], "lr": 1.0, "betas": (0.0, 0.99), "eps": DEFAULT_EPS}])
    for scale in (1.0, e):
        engine.zero_grad()
        (torch_ops.linear(u[None], p, 1, 1) * (scale * radius * u[None])).sum().backward()
        before, raw = p.detach().clone(), p.grad.detach().clone()
        engine.step()
        if scale == 1.0:
            assert torch.count_nonzero(p) == 0     # powers of two in u make cancellation exact
    change = p.detach() - before
    assert _fro(change) >= _fro(w) * (1 - n * n * EPS)
    assert _fro(change) > 2 * _fro(raw)


@pytest.mark.parametrize("epsilon", (2.0**-16, 2.0**-24))
def test_raw_stiefel_keeps_its_premise_after_per_head_score_clipping(epsilon):
    """Two shipped steps: clipping I to diag(1/2, 1/2, 1, 1) resets its radius; the next arbitrarily small radial
    SGD step retracts to sqrt(5/8) I. Its change exceeds 1/2 as the raw step vanishes, so the premise must stay."""
    from tensor_engine.score_clip import ScoreClip
    from tensor_engine.torch_model import GraphModel, Shape

    graph = Graph()
    source, d, target = graph.dim("source"), graph.dim("d", width=1), graph.dim("target")
    heads, feature = graph.dim("heads"), graph.dim("feature", width=1)
    stream = graph.stream(graph.linear(graph.input("x", source, encoding=DENSE), d, "embed"), "stream",
                          depth=Mono.of(depth=1))
    normalized = graph.norm(stream, "ln", gain=False)
    q, k, v = (graph.reshape(graph.linear(normalized, d, f"W_{side}"), (heads, feature), side)
               for side in "qkv")
    scores = graph.contract(q, k, over=feature, name="scores", scale=None, free_axes=("width",))
    attended = graph.attend(graph.softmax(scores, "probs"), v, "attended")
    branch = graph.linear(graph.reshape(attended, (d,), "merge"), d, "W_o")
    out = graph.residual(stream, branch, "res", scale=Mono.of(depth="-1/2"))
    graph.loss(graph.linear(graph.norm(out, "ln_f", gain=False), target, "head"))
    optimizer = Assignment([(is_matrix, SGD, Stiefel(step="raw"))], "raw_stiefel")
    derivation = derive_for(graph, optimizer)
    model = GraphModel(graph, derivation, parameterize(derivation, optimizer),
                       Shape(dict(source=4, d=4, target=4, heads=2, feature=2), {}, dict(stream=1))).double()
    eye = torch.eye(4, **DOUBLE)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(eye)
    p = model.params[model.key("W_q", 0)]
    config = update_config(optimizer, graph.params["W_q"], derivation.params["W_q"].geometry)
    inputs = torch.tensor([[[2.0, 0.0, 1.0, 0.0]]], **DOUBLE)
    maxima = model(None, inputs={"x": inputs}, record=True)[1]["scores"][0].abs().amax(dim=(0, 1, 2))
    clip = ScoreClip(model, tau=float(maxima.min()))
    engine = EngineOptimizer([{**config, "params": [p], "lr": 1.0, "betas": (0.0, 0.99)}], score_clip=clip)

    model(None, inputs={"x": inputs})
    p.grad = torch.zeros_like(p)
    engine.step()
    before = p.detach().clone()
    assert clip.history == [{"scores": 1}]
    assert torch.equal(before, torch.diag(torch.tensor([0.5, 0.5, 1.0, 1.0], **DOUBLE)))
    assert engine.state[p]["radius"].item() == math.sqrt(5 / 2)

    engine.zero_grad()
    model(None, inputs={"x": inputs})
    (torch_ops.linear(eye, p, 1, 1) * (epsilon * before.T)).sum().backward()
    raw = p.grad.detach().clone()
    engine.step()
    assert clip.history == [{"scores": 1}, {}]
    # Diagonal SVDs only permute coordinates; 16 eps covers scalar norm/sqrt/division rounding.
    assert torch.allclose(p, math.sqrt(5 / 8) * eye, rtol=0, atol=16 * EPS)
    assert _fro(p.detach() - before) > 1 / 2 > 2 * _fro(raw)
    assert derivation.grown_operators["W_q"] == ()
    assert RETRACTED_UPDATE_OPERATOR in derivation.param_stated["W_q"]
    assert RETRACTED_UPDATE_OPERATOR in derivation.stated


def test_only_the_raw_spectral_ball_discharges_retraction_at_the_ceiling():
    """The descriptor lacks an invariant for spheres and Stiefel; a raw spectral-ball projection remains bounded."""
    from tensor_engine.calculus import Manifold
    from tools.grown_operator_accounting import account

    for manifold in (Manifold(step="raw"), Stiefel(step="raw"), SpectralBall()):
        optimizer = Assignment([(is_matrix, SGD, manifold)], "constrained")
        derivation = derive_for(_branch(), optimizer)
        bounded = isinstance(manifold, SpectralBall)
        report = account((("constrained", derivation, optimizer),))
        for use in ("W_a", "W_b"):
            assert derivation.grown_operators[use] == ()
            assert (RETRACTED_UPDATE_OPERATOR not in derivation.param_stated[use]) == bounded
            assert report["cases"]["constrained"][use]["bounded_retraction"] == bounded
        assert report["counts"]["bounded_retractions"] == (2 if bounded else 0)


def test_a_tangent_step_is_not_its_transforms_and_states_its_retraction():
    """A tangent step (an LMO on the tangent space, not the transform's output) of rank-one Muon on row spheres at a
    coherent W is nearly full rank: at the engine's coefficients its RMS operator exceeds twice the aligned ceiling, so
    the retraction stays stated though the transform's reading is ()."""
    optimizer = Sphere(RANK_ONE_MUON, per="row", step="tangent")
    d = derive_for(_branch(), optimizer)
    assert d.grown_operators["W_a"] == () and RETRACTED_UPDATE_OPERATOR in d.param_stated["W_a"]
    n = 1024
    at, rule, r = {"width": n, "depth": 1}, parameterize(d, optimizer)["W_a"], d.params["W_a"]
    gen = torch.Generator().manual_seed(0)       # the LMO's rank, and so this ratio, varies with the draw
    w = _coherent(n, gen)
    x = r.activation.value(at) * torch.randn(1, n, generator=gen, **DOUBLE)
    delta = r.grad_out.value(at) * torch.randn(1, n, generator=gen, **DOUBLE)
    step = _executed_step(optimizer, d, "W_a", w, x, delta, rule.lr.value(at))
    assert _rms_below(step, torch.linalg.svd(step)[2][0]) >= 2 * r.mu.value(at) * _tested_gain(d, "W_a", n)


def test_the_findings_keep_the_budgets_sufficient_not_necessary():
    """The findings record claims.GROWN_STEP_CERTIFICATE's budgets as sufficient, not necessary."""
    docs = Path(__file__).resolve().parents[1] / "docs"
    summary = next(part for part in (docs / "findings.md").read_text(encoding="utf-8").split("\n\n")
                   if "grown map near identity" in part)
    log = (docs / "findings_log.md").read_text(encoding="utf-8")
    entry = log.split("The grown-map near-identity is not given by tested update gains")[1].split("\n## ")[0]
    assert "1/(L√h) is sufficient, not necessary" in summary
    assert "Not necessary" in entry and "sufficient certificates" in entry


def test_the_operator_readings_keep_their_quantifiers():
    """The sign and independent operator results keep their probability event, constants and limit; the grown-map
    step budgets are sufficient, not necessary."""
    sign, independent = SIGN_UPDATE_OPERATOR.statement, INDEPENDENT_UPDATE_OPERATOR.statement
    for part in ("probability >= 1 - 6 exp(-min(m, n) / (128 pi^2))", "F / (64 pi^1.5) <= ||S||_op <= 512 F",
                 "not the common one over depths"):
        assert part in sign
    for part in ("(1 + o_P(1)) as sqrt(m) + sqrt(n) -> infinity", "not a samplewise bound"):
        assert part in independent
    assert "sufficient, not necessary" in GROWN_STEP_CERTIFICATE.statement
    assert "sufficient budgets" in GROWN_MAP_NEAR_IDENTITY.statement
