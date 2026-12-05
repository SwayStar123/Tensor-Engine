"""The trained reader's first step in the limit when the loss derivative vanishes at the LLN logits (balanced targets:
one token twice with opposite targets), so the step is driven by the logits' r^-1/2 fluctuation."""
from tensor_engine.objectives import CROSS_ENTROPY
import dataclasses
import math
from fractions import Fraction

import numpy as np
import pytest
import torch
from scipy import stats

from tensor_engine import ADAM, MUON, SGD, Graph, derive_for, parameterize
from tensor_engine.exponents import AxisRatios
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.tp.program import LimitModel
from tensor_engine.validate import mean_loss
from tests import bands
from tests.slope_null import LEVEL

BASE = {"vocab": 4, "d": 1, "classes": 2}
TOKENS, TARGETS = torch.tensor([[0], [0]]), torch.tensor([[0], [1]])
DIRECTION = torch.tensor([-1.0, 1.0], dtype=torch.float64) / 2 ** 0.5     # the logit the loss depends on
FLUCTUATION = Fraction(-1, 2)
VIRTUAL = 256           # the limit's particles per unit of base size
SGD_LR, SGD_SEEDS = 2.0, 40


def _graph(grown: bool = False) -> Graph:
    """phi = id two-layer network, TRAINED_READER_TRANSCRIPT's (the input one-hot); ``grown``: a d x d matrix (both
    sides growing, `program.GrownMatrix`) between the two."""
    g = Graph()
    vocab, d, classes = g.dim("vocab"), g.dim("d", width=1), g.dim("classes")
    h = g.linear(g.input("tok", vocab), d, "E")
    g.loss(g.linear(g.linear(h, d, "W") if grown else h, classes, "head"), CROSS_ENTROPY)
    return g


def _logit(x: torch.Tensor) -> float:
    return float(x.reshape(2, -1)[0].double() @ DIRECTION)


def _limit_logits(optimizer, base_lr: float, base_eps, seeds: int, grown: bool = False) -> list[tuple[dict, dict]]:
    """(step-0, step-1) logit series per seed, as {order: coefficient}."""
    g = _graph(grown)
    derivation = derive_for(g, optimizer)
    rules = parameterize(derivation, optimizer)
    out = []
    for seed in range(seeds):
        model = LimitModel(g, derivation, rules, optimizer, BASE, base_lr=base_lr, base_eps=base_eps, virtual=VIRTUAL,
                           sample=256, seed=seed)
        trace = model.train(TOKENS, TARGETS, 1)
        out.append(tuple({e: _logit(t.coef) for e, t in trace.values[step][("head", 0)].terms.items()}
                         for step in (0, 1)))
    return out


def _executed_step(model: GraphModel, opt: EngineOptimizer, g: Graph) -> tuple[float, float]:
    logits, rec = model(TOKENS, record=True)
    before = _logit(rec["head"][0].detach())
    opt.zero_grad()
    mean_loss(g, logits, TARGETS, 2).backward()
    opt.step()
    with torch.no_grad():
        _, rec = model(TOKENS, record=True)
    return before, _logit(rec["head"][0])


def _transcript_terms(g: Graph, derivation, base_lr: float, width: float) -> tuple[dict, dict]:
    """Per parameter of the executed SGD network at ``width``: its transcript term, effective lr times the LLN squared
    norm its update meets (the other factor's n sigma^2; |xi|^2 = 1 for the one-hot), and (that factor's actual squared
    norm at init, the LLN value, n)."""
    torch.manual_seed(0)
    model = GraphModel(g, derivation, parameterize(derivation, SGD), Shape(BASE, AxisRatios({"width": width}), {}))
    lrs = {group["name"]: group["lr"] for group in param_groups(model, base_lr, optimizer=SGD, base_betas=(0.9, 0.99))}
    n = model.shape.size(g, "d")
    ops = {op.param.name: op for op in g.ops if op.param is not None}
    lln = {name: n * model.weight_std(ops[other]) ** 2 for name, other in (("E", "head"), ("head", "E"))}
    terms = {name: lrs[f"{name}__0"] * model.multiplier(name) ** 2 * lln[name] for name in ops}
    effective = {name: model.params[f"{name}__0"].detach().double() * model.multiplier(name) for name in ops}
    actual = {"E": float((DIRECTION @ effective["head"]).pow(2).sum()),
              "head": float(effective["E"][:, 0].pow(2).sum())}
    return terms, {name: (actual[name], lln[name], n) for name in ops}


def _curvature(g: Graph) -> float:
    """c2: the mean loss's curvature along the logit at the LLN logits."""
    return float(torch.func.hessian(lambda f: mean_loss(g, [(f * DIRECTION).expand(2, 1, 2)], TARGETS, 2))(
        torch.zeros((), dtype=torch.float64)))


def test_sgd_balanced_step_has_the_transcript_coefficient_on_the_init_fluctuation():
    """`claims.TRAINED_READER_TRANSCRIPT` at c = l'(0) = 0: sqrt(n) f_1 = (1 - (eta_u + eta_v) g c2) sqrt(n) f_0 + o(1).
    In the executed network's effective units the claim's eta_u g Q(v) + eta_v Q(h) (Q(v) -> 1, Q(h) -> g) is
    lr_E |head row|^2 |xi|^2 + lr_head |h|^2, read from the rules; c2 is the mean loss's curvature along the logit."""
    g = _graph()
    derivation = derive_for(g, SGD)
    terms, _ = _transcript_terms(g, derivation, SGD_LR, 1.0)
    wide, norms = _transcript_terms(g, derivation, SGD_LR, 2.0 ** 16)
    for name in terms:      # the mapping is width-free, and the executed init's squared norms are its LLN values
        assert wide[name] == pytest.approx(terms[name], rel=1e-12)
        actual, lln, n = norms[name]
        assert abs(actual / lln - 1) < bands.second_moment_rel(n, 3, tests=len(terms) + 1)      # a chi-square mean
    expected = 1 - sum(terms.values()) * _curvature(g)

    # Each seed's ratio f_1 / f_0 is 1 - c2 (lr_E m_head + lr_head m_E), m the particles' mean squares (`_null_ratios`):
    # iid over seeds with mean `expected`, read by a t band (an OLS slope through the pairs would weight seeds by f_0^2,
    # which correlates with m, and its residuals are heteroskedastic).
    ratios = torch.tensor([after.get(FLUCTUATION, 0.0) / before[FLUCTUATION]
                           for before, after in _limit_logits(SGD, SGD_LR, 1e-2, SGD_SEEDS)])
    band = bands.mean(ratios.numpy(), tests=len(terms) + 1)
    assert abs(ratios.mean().item() - expected) < band, (ratios.mean().item(), expected, band)


def _null_ratios(reps: int, seed: int = 0) -> tuple[np.ndarray, float]:
    """(reps x SGD_SEEDS ratios, their mean) drawn from the limit's per-seed law: 1 - c2 (lr_E (m_a + m_b) / 2 +
    lr_head m_E), m the mean squares of VIRTUAL particles (chi^2_V / V): the E step meets the mean of the head's two
    rows (a regression of the limit's ratios on the particles' m_a, m_b, m_E fits these weights to rounding)."""
    g = _graph()
    terms, _ = _transcript_terms(g, derive_for(g, SGD), SGD_LR, 1.0)
    c2 = _curvature(g)
    rng = np.random.default_rng(seed)

    def m():
        return rng.chisquare(VIRTUAL, (reps, SGD_SEEDS)) / VIRTUAL
    return 1 - c2 * (terms["E"] * (m() + m()) / 2 + terms["head"] * m()), 1 - c2 * sum(terms.values())


def test_sgd_balanced_step_band_holds_its_level_on_the_limit_particle_law():
    """The band above at its operating point (SGD_SEEDS seeds, V particles, its share of the test's three bands):
    on 10^6 replicates of the ratios' law it rejects at the allotted rate, inside the exact binomial interval."""
    reps, tests = 10 ** 6, 3
    ratios, mean = _null_ratios(reps)
    half = bands.t(SGD_SEEDS - 1, tests) * ratios.std(1, ddof=1) / math.sqrt(SGD_SEEDS)
    rejected = int((np.abs(ratios.mean(1) - mean) >= half).sum())
    interval = stats.binomtest(rejected, reps).proportion_ci(1 - 1e-4, "exact")
    assert interval.low <= (1 - LEVEL) / tests <= interval.high, (rejected / reps, interval)


@pytest.mark.parametrize("optimizer, grown, width, seeds", [
    (ADAM, False, 16384, 40), pytest.param(ADAM, True, 4096, 30, marks=pytest.mark.slow),
    pytest.param(MUON, True, 2048, 30, marks=pytest.mark.slow)])
def test_a_scale_invariant_balanced_step_moves_the_logits_at_order_one_as_executed(optimizer, grown, width, seeds):
    """Damping-free Adam or Muon normalises the fluctuation-driven gradient: the step moves the logits by an r^0
    two-point law (the sign of the init fluctuation), as the executed network does at large width. Through a grown
    matrix the gradient's factors are per row, and its leading order cancels over the balanced rows only in their sum:
    the update reads the next order (`updates.leading_common`), not the cancellation's rounding (normalised by Adam,
    0 / 0 for Muon)."""
    g = _graph(grown)
    derivation = derive_for(g, optimizer)
    rules = parameterize(derivation, optimizer)
    base_lr = 0.05
    pairs = _limit_logits(optimizer, base_lr, None, seeds, grown)
    assert all(Fraction(0) in after for _, after in pairs)
    limit = torch.tensor([abs(sum(c * width ** float(e) for e, c in after.items())) for _, after in pairs])

    def executed_seed(seed):
        torch.manual_seed(seed)
        model = GraphModel(g, derivation, rules, Shape(BASE, AxisRatios({"width": float(width)}), {})).double()
        # eps far below the gradient at this width (the limit's eps -> 0 regime)
        opt = EngineOptimizer(param_groups(model, base_lr, 1e-12, optimizer=optimizer, base_betas=(0.9, 0.99)))
        return abs(_executed_step(model, opt, g)[1])

    executed = torch.tensor([executed_seed(seed) for seed in range(seeds)])
    standard_error = float((limit.var() / len(limit) + executed.var() / len(executed)).sqrt())
    # Welch's degrees of freedom are at least the smaller sample's seeds - 1
    assert abs(float(limit.mean() - executed.mean())) < bands.t(seeds - 1) * standard_error, (limit.mean(), executed.mean())


def test_a_grown_matrix_balanced_muon_step_is_finite_and_moves_the_logits_at_order_one():
    """The fast check of the slow comparison above: through the grown W the Muon step reads the gradient's first order
    that does not cancel, so every stepped logit coefficient is finite and the step moves them at r^0."""
    for before, after in _limit_logits(MUON, 0.05, None, 2, grown=True):
        assert Fraction(0) in after and all(torch.isfinite(torch.tensor(c)) for c in after.values()), after


def _cubic_fit(x: torch.Tensor, y: torch.Tensor):
    """Odd cubic projection with HC3 covariance; no homoskedastic residual assumption."""
    design = torch.stack([x, x ** 3], 1).double()
    y = y.double()
    inverse = torch.linalg.inv(design.T @ design)
    beta = torch.linalg.lstsq(design, y[:, None]).solution[:, 0]
    leverage = (design @ inverse * design).sum(1)
    residual = (y - design @ beta) / (1 - leverage)
    meat = design.T @ (residual.square()[:, None] * design)
    return beta, inverse @ meat @ inverse


def _cubic_distance(left, right):
    a, va = _cubic_fit(*left.T)
    b, vb = _cubic_fit(*right.T)
    variance = (va + vb).diagonal()
    if not bool(torch.isfinite(variance).all() and (variance > 0).all()):
        raise ValueError("cubic_comparison_variance_unproved: nonpositive or nonfinite HC3 variance")
    return ((a - b).square() / variance).max()


def _cubic_permutation_p(left, right, *, permutations=999, seed=0):
    """Conditional randomization test of exchangeable (G, f1) pairs, including nonlinear/particle residuals.

    HC3 studentizes the statistic; its rejection threshold comes from label permutations, not a Gaussian SE law.
    Exchangeability of the two paths is the explicit comparison null, stronger than equality of cubic projections.
    """
    pooled = torch.cat([left, right])
    observed = _cubic_distance(left, right)
    gen = torch.Generator().manual_seed(seed)
    distances = [observed]
    for _ in range(permutations):
        index = torch.randperm(len(pooled), generator=gen)
        distances.append(_cubic_distance(pooled[index[:len(left)]], pooled[index[len(left):]]))
    return float(_upper_tail_p(torch.stack(distances), observed))


def _upper_tail_p(reference, observed):
    return (reference >= observed).double().mean()


def test_cubic_hc3_covariance_matches_leave_one_out_influences():
    x = torch.tensor([-2.1, -1.4, -0.9, -0.3, 0.2, 0.7, 1.3, 1.8], dtype=torch.float64)
    y = torch.tanh(x) + 0.2 * x ** 5
    beta, covariance = _cubic_fit(x, y)
    changes = []
    for i in range(len(x)):
        keep = torch.arange(len(x)) != i
        design = torch.stack([x[keep], x[keep] ** 3], 1)
        omitted = torch.linalg.lstsq(design, y[keep, None]).solution[:, 0]
        changes.append(omitted - beta)
    changes = torch.stack(changes)
    torch.testing.assert_close(covariance, changes.T @ changes, rtol=1e-12, atol=1e-14)


def test_cubic_comparison_is_calibrated_on_its_conditional_nonlinear_null():
    """Enumerate the actual random-label null on a nonlinear, heteroskedastic pool: level <= .05 exactly."""
    from itertools import combinations
    x = torch.tensor([-2.1, -1.4, -0.9, -0.3, 0.2, 0.7, 1.3, 1.8], dtype=torch.float64)
    y = torch.tanh(x) + torch.tensor([0.3, -0.2, 0.1, -0.1, 0.2, -0.3, 0.1, -0.2]) * (0.1 + x.square())
    pool = torch.stack([x, y], 1)
    distances = []
    for chosen in combinations(range(len(x)), len(x) // 2):
        mask = torch.zeros(len(x), dtype=torch.bool)
        mask[list(chosen)] = True
        distances.append(_cubic_distance(pool[mask], pool[~mask]))
    distances = torch.stack(distances)
    p = torch.stack([_upper_tail_p(distances, observed) for observed in distances])
    assert torch.isfinite(distances).all()
    assert int((p <= 0.05).sum()) <= int(0.05 * len(p))
    assert float(p.min()) <= 0.05
    # A change in the cubic response must be detected with this same statistic and randomization rule.
    gen = torch.Generator().manual_seed(7)
    x = torch.randn(150, generator=gen, dtype=torch.float64)
    left = torch.stack([x, torch.tanh(x) + 0.01 * x.square() * torch.randn(150, generator=gen)], 1)
    right = left.clone()
    right[:, 1] += x ** 3
    assert _cubic_permutation_p(left, right) <= 0.001


def test_adam_with_eps_at_the_gradient_order_carries_the_nonlinear_response_as_executed():
    """p33 Thm 5.2: eps at the balanced gradient's own order (the rules' eps, which tracks an O(1) loss derivative,
    times the fluctuation's r^-1/2) makes the step a nonlinear odd function of the init fluctuation G, so the stepped
    logit is not Gaussian. The limit carries G through Adam's normalisation: the cubic part of its response to G is
    compared with execution at r = 2^18. The conditional null assumes exchangeable (G, f1) pairs across paths;
    this does not certify the general trained-reader limit or a bound on finite-width/particle remainders."""
    g = _graph()
    derivation = derive_for(g, ADAM)
    rules = parameterize(derivation, ADAM)
    base_lr, width, seeds = 0.05, 2 ** 18, 150
    x, y = [], []
    for seed in range(seeds):
        model = LimitModel(g, derivation, rules, ADAM, BASE, base_lr=base_lr, base_eps=1.0, virtual=256, sample=256,
                           seed=seed)
        for name, h in model.hyper.items():
            model.hyper[name] = dataclasses.replace(h, eps=dataclasses.replace(h.eps, exp=h.eps.exp + FLUCTUATION))
        trace = model.train(TOKENS, TARGETS, 1)
        x.append(_logit(trace.values[0][("head", 0)].terms[FLUCTUATION].coef))
        y.append(sum(_logit(t.coef) * width ** float(e) for e, t in trace.values[1][("head", 0)].terms.items()))
    limit = torch.tensor(list(zip(x, y)), dtype=torch.float64)

    x, y = [], []
    for seed in range(seeds):
        torch.manual_seed(seeds + seed)
        model = GraphModel(g, derivation, rules, Shape(BASE, AxisRatios({"width": float(width)}), {})).double()
        groups = param_groups(model, base_lr, 1.0, optimizer=ADAM, base_betas=(0.9, 0.99))
        for group in groups:
            group["eps"] *= width ** float(FLUCTUATION)
        before, after = _executed_step(model, EngineOptimizer(groups), g)
        x.append(before * width ** 0.5)
        y.append(after)
    executed = torch.tensor(list(zip(x, y)), dtype=torch.float64)
    assert _cubic_permutation_p(limit, executed) > 0.001


def test_a_damped_step_beyond_the_float_range_is_an_out_of_reach_refusal(monkeypatch):
    """Balanced targets put the gradient r^-1/2 below the rules' eps order; at eps = 1e-300 the damped Adam step's
    coefficients (m / eps) (sqrt(v) / eps)^j leave the float range: `limit_reference` reports a run refusal (out of
    reach), not a traceback."""
    from tensor_engine.tp import reference
    monkeypatch.setattr(reference, "limit_data", lambda graph, base: (TOKENS, TARGETS, {}))
    monkeypatch.setattr(reference, "BASE_EPS", 1e-300)
    result = reference.limit_reference(derive_for(_graph(), ADAM), BASE, lr=0.05, steps=1, robust=0, virtual=64,
                                       sample=64)
    assert [(r.kind, r.triage) for r in result.out_of_reach] == [("LimitRefusal", "unsupported")]
    assert "beyond the float range" in result.out_of_reach[0].reason and not result.rows
