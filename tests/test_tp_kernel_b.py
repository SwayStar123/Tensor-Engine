"""`tp.kernel`'s exact second-order coefficient b (`first_order_gains(curvature=True)`): against `tp.kappa`'s particle b
(paired per replica), its Gauss-Newton identity (the particle b's non-Gauss-Newton part tends to 0 with the virtual
particles), the readout's closed forms at finite width, the executed first step's 1/n-extrapolated b, P79's toy
(the dropped curvature and E b_n - b both O(1/n)), and its refusals. Each check has a negative control."""
import math
from dataclasses import replace
from functools import lru_cache

import numpy as np
import pytest
import torch
from scipy import stats

from tensor_engine import ADAM, SGD, Graph, Mono, derive_for, parameterize
from tensor_engine.assumptions import (ATOM_READING_BOUND, BP_LIKE_READOUT, EXACT_B_NO_RATE, EXACT_TIES,
                                      SIGN_ANTI_CONCENTRATION,
                                      TANGENT_UNIFORM_INTEGRABILITY, DataLaw)
from tensor_engine.sde import Undetermined
from tensor_engine.torch_optim import DEFAULT_EPS
from tensor_engine.tp import kappa
from tensor_engine.tp.kernel import ExactGain, _replica, _tangents, first_order_gains
from tensor_engine.tp.program import LimitModel

from .test_tp_kappa import MLP_BASE, PROBE, Z, _model, mlp
from .test_tp_kernel import REPLICAS, VIRTUAL, linear_mlp, normed
from .test_tp_kernel_attention import BASE as HEAD_BASE, head

CASES = {"tanh-sgd": (mlp, SGD, MLP_BASE), "linear-adam": (linear_mlp, ADAM, MLP_BASE),
         "normed-sgd": (normed, SGD, MLP_BASE), "attention-sgd": (head, SGD, HEAD_BASE)}


@lru_cache(maxsize=None)
def _exact(name: str, replicas: int = REPLICAS) -> dict:
    build, optimizer, base = CASES[name]
    return first_order_gains(_model(build(), optimizer, base), optimizer, **PROBE, replicas=replicas, curvature=True)


@lru_cache(maxsize=None)
def _particles(name: str, group: str, virtual: int) -> torch.Tensor:
    """Per replica (the kernel's seeds and batches), `kappa`'s particle b and its Gauss-Newton part
    sum_h w fdot^T H fdot at ``virtual``, both Richardson-extrapolated in the step (b from `kappa._replica`'s losses,
    fdot from central differences of the held-out logits on the same line), the step piloted on the first replica."""
    build, optimizer, base = CASES[name]
    model = _model(build(), optimizer, base)
    rules = {h: rule if h == group else replace(rule, lr=None) for h, rule in model.rules.items()}
    out, step = [], None
    for r in range(REPLICAS):
        gen = torch.Generator().manual_seed(r)
        batches = [kappa.probe(model.graph, model.shape.base, PROBE["batch"], PROBE["seq_len"], PROBE["data"], gen)
                   for _ in range(2)]
        line, f0, loss = kappa._stepped(model, group, rules, optimizer, PROBE["betas"], virtual, r, PROBE["data"],
                                        *batches, {})
        step = kappa._pilot(line, f0) if step is None else step
        run = kappa._replica(line, f0, loss, step)
        cs = (step, step / 2)
        b = [(run.losses[i][0] - 2 * run.loss + run.losses[i][1]) / c ** 2 for i, c in enumerate(cs)]
        fd = [(line.forward(c)[0] - line.forward(-c)[0]) / (2 * c) for c in cs]
        fdot = (4 * fd[1] - fd[0]) / 3
        p = torch.softmax(f0.reshape(fdot.shape), -1)
        gn = ((fdot ** 2 * p).sum(-1) - (fdot * p).sum(-1) ** 2).mean().item()
        out.append(((4 * b[1] - b[0]) / 3, gn))
    return torch.tensor(out, dtype=torch.float64)


def _paired_miss(values, error: float, at_v: torch.Tensor, at_2v: torch.Tensor) -> float:
    """How far the mean paired difference (particle b at 2V minus exact, per replica) lies beyond Z standard errors plus
    the particle bias |b_V - b_2V| and the exact value's error bound (> 0: outside)."""
    d = at_2v - torch.tensor(values, dtype=torch.float64)
    return abs(d.mean().item()) - (Z * d.std().item() / math.sqrt(len(d)) + abs((at_v - at_2v).mean().item()) + error)


def _determined(name: str) -> dict:
    exact = _exact(name)
    found = {h: v for h, v in exact.items() if isinstance(v, ExactGain)}
    premises = {EXACT_B_NO_RATE, BP_LIKE_READOUT, TANGENT_UNIFORM_INTEGRABILITY}
    assert all(isinstance(v.b, float) and premises <= set(v.stated) for v in found.values()), found
    return found


@pytest.mark.slow
@pytest.mark.parametrize("name", list(CASES))
def test_the_exact_b_matches_the_particle_b(name):
    """Every group with an exact a has an exact b within the paired band of kappa's particle b (V and 2V); for the MLP
    cases a 20% error in b falls outside it."""
    for h, found in _determined(name).items():
        at_v, at_2v = _particles(name, h, VIRTUAL)[:, 0], _particles(name, h, 2 * VIRTUAL)[:, 0]
        assert _paired_miss(found.b_per_replica, found.b_error, at_v, at_2v) <= 0, (h, found.b, at_2v.mean().item())
        if name in ("tanh-sgd", "linear-adam"):
            wrong = tuple(1.2 * b for b in found.b_per_replica)
            assert _paired_miss(wrong, 1.2 * found.b_error, at_v, at_2v) > 0, h


@pytest.mark.slow
def test_the_particle_bs_non_gauss_newton_part_vanishes_with_the_particles():
    """W_h of the tanh MLP (its network curvature W_out h'' is a sum over particles): the particle b minus its
    Gauss-Newton part shrinks from V to 4V faster than a CLT's 1/sqrt V (its replica RMS by less than 1/2; O(1/V):
    1/4) and its mean at 4V is within Z standard errors of 0, while b itself (the control) keeps its size and stays
    in the exact band."""
    found = _exact("tanh-sgd")["W_h"]
    small, large = _particles("tanh-sgd", "W_h", VIRTUAL), _particles("tanh-sgd", "W_h", 4 * VIRTUAL)
    nc_small, nc_large = small[:, 0] - small[:, 1], large[:, 0] - large[:, 1]
    rms = [x.pow(2).mean().sqrt().item() for x in (nc_small, nc_large, small[:, 0], large[:, 0])]
    assert rms[1] < rms[0] / 2, rms
    assert abs(nc_large.mean().item()) <= Z * nc_large.std().item() / math.sqrt(REPLICAS), nc_large
    assert rms[3] > 0.8 * rms[2] and rms[3] > 10 * rms[1], rms
    assert _paired_miss(found.b_per_replica, found.b_error, small[:, 0], large[:, 0]) <= 0


@pytest.mark.parametrize("name", ["tanh-sgd", "linear-adam"])
def test_a_is_minus_the_residual_weighted_tangent(name):
    """Per replica, a = -sum_h w (p - y)^T fdot (fdot from the class one-hot seeds, a from the residual seed: two
    backwards) within their error bounds; a permutation of the classes (the wrong residual) breaks it."""
    build, optimizer, base = CASES[name]
    model = _model(build(), optimizer, base)
    limit = LimitModel(model.graph, model.derivation, model.rules, optimizer, dict(model.shape.base), {},
                       dict(model.shape.ratios), base_lr=1.0, base_eps=DEFAULT_EPS, betas=PROBE["betas"], virtual=1)
    exact = first_order_gains(model, optimizer, **PROBE, replicas=1)
    gen = torch.Generator().manual_seed(0)
    batches = [kappa.probe(model.graph, model.shape.base, PROBE["batch"], PROBE["seq_len"], PROBE["data"], gen)
               for _ in range(2)]
    probe = _replica(limit, batches, np.full(PROBE["batch"], 1 / PROBE["batch"]), PROBE["data"])
    residual = probe.residual[probe.step:]
    for h, fdot in _tangents(probe, {h: limit.hyper[h] for h, v in exact.items() if isinstance(v, ExactGain)}).items():
        a, error = exact[h].a, exact[h].error + float((np.abs(residual) * fdot.e).sum())
        assert abs(a + (residual * fdot.v).sum()) <= error + 1e-12 * abs(a), (h, a)
        assert abs(a + (residual[..., ::-1] * fdot.v).sum()) > error + 0.01 * abs(a), h


def _readout() -> Graph:
    """One-hot tokens through a random layer into a zero-init readout: features i.i.d. over the width, logits 0."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    g.loss(g.linear(g.linear(g.input("x", d_in), n, "W_in"), d_out, "W_out", zero_init=True))
    return g


SEEDS, BLOCK = 256, 4
Z_BLOCKS = float(stats.t.ppf(1 - kappa.TAIL, SEEDS // BLOCK - 1))


def _blocks(values) -> np.ndarray:
    return np.asarray(values).reshape(-1, BLOCK).mean(axis=1)


def _within(d: np.ndarray, allowance: float = 0.0) -> float:
    """|mean| beyond z standard errors (Student-t at `kappa.TAIL` for len(d) blocks) plus ``allowance`` (> 0:
    outside)."""
    z = float(stats.t.ppf(1 - kappa.TAIL, len(d) - 1))
    return abs(d.mean()) - z * d.std(ddof=1) / math.sqrt(len(d)) - allowance


@pytest.mark.slow
def test_the_readout_closed_forms_at_finite_width():
    """Only the zero-init readout steps (SGD) on features h(s) = W_in x(s), i.i.d. over the width m with covariance
    K(s, s') per coordinate: at init the logits are 0, so p and the residual e = (p - y) w are deterministic and
    fdot_k(h) = -c sum_s e_k(s) K_m(s, h), K_m = (1/m) sum_j h_j(s) h_j(h), c = lr mult^2 m. So
      a_m = c sum_{h, s, k} e_k(h) e_k(s) K_m(s, h),  E a_m = A (K_m unbiased for K): exact at every width;
      b_m = sum_h w fdot(h)^T H fdot(h) (the readout's f is linear in its weight: no curvature), and with
      E[K_m(s, h) K_m(s', h)] = K(s, h) K(s', h) + (K(s, s') K(h, h) + K(s, h) K(s', h)) / m (Isserlis),
      E b_m = B + D / m, D = c^2 sum_h w [K(h, h) tr(H E K E^T) + u_h^T H u_h] >= 0 (u_h = E K(., h), H, K psd).
    Against the executed first step (paired over seed blocks): E a_m - A within Z se at m = 16 and 64; d_m = E b_m - B
    is visible at 16, at least -Z se at both, and d_16 = 4 d_64 within Z se (a 1/sqrt m term would leave
    d_16 = 2 d_64). Negative control: B times 1.2 breaks the 1/m rate (it shifts d_16 - 4 d_64 by 0.6 B)."""
    model = _model(_readout(), SGD, MLP_BASE)
    exact = first_order_gains(model, SGD, **PROBE, replicas=SEEDS, groups={"W_out"}, curvature=True)["W_out"]
    a, b = _blocks(exact.per_replica), _blocks(exact.b_per_replica)
    d = {}
    for m in (16, 64):
        wide = _model(_readout(), SGD, MLP_BASE, m / MLP_BASE["hidden"])
        runs = [kappa.executed(wide, SGD, "W_out", **PROBE, seeds=range(i, i + BLOCK)) for i in range(0, SEEDS, BLOCK)]
        assert _within(np.array([r.a for r in runs]) - a, exact.error) <= 0, m
        d[m] = np.array([r.b for r in runs]) - b
        assert d[m].mean() >= -Z_BLOCKS * d[m].std(ddof=1) / math.sqrt(len(d[m])) - exact.b_error, (m, d[m].mean())
    assert d[16].mean() > Z_BLOCKS * d[16].std(ddof=1) / math.sqrt(len(d[16])), d[16].mean()
    assert _within(d[16] - 4 * d[64], 3 * exact.b_error) <= 0, (d[16].mean(), d[64].mean())
    assert _within(d[16] - 4 * d[64] + 0.6 * b, 3.6 * exact.b_error) > 0


@pytest.mark.slow
def test_the_exact_b_is_the_width_limit_of_the_executed_b():
    """The tanh MLP's W_h (its b carries the network curvature at finite width): the executed b at widths 256 and 1024,
    paired over seed blocks with the exact b and 1/n-extrapolated, is within Z standard errors plus the exact error of
    it; b times 1.2 is not."""
    width, seeds = 256, 64
    exact = _exact("tanh-sgd", seeds)["W_h"]
    b = _blocks(exact.b_per_replica)
    d = []
    for m in (width, 4 * width):
        wide = _model(mlp(), SGD, MLP_BASE, m / MLP_BASE["hidden"])
        d.append(np.array([kappa.executed(wide, SGD, "W_h", **PROBE, seeds=range(i, i + BLOCK)).b
                           for i in range(0, seeds, BLOCK)]) - b)
    extrapolated = (4 * d[1] - d[0]) / 3
    z = float(stats.t.ppf(1 - kappa.TAIL, len(extrapolated) - 1))
    band = z * extrapolated.std(ddof=1) / math.sqrt(len(extrapolated)) + exact.b_error
    assert abs(extrapolated.mean()) <= band, (exact.b, extrapolated.mean())
    assert abs((extrapolated - 0.2 * b).mean()) > band


def _p79_toy() -> Graph:
    """P79's toy (pro answer p79, referee `tools/referee_p79/mlp.py`): x -> tanh(W x) -> RMSNorm (eps 1e-2, no gain)
    -> R, K = 3, R ~ N(0, 1/n^2) untied (`BP_LIKE_READOUT`)."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), n, "W"), "tanh", name="h")
    g.loss(g.linear(g.norm(h, "rms", gain=False, eps=1e-2), d_out, "R"))
    return g


P79_BASE = {"in": 1, "hidden": 16, "out": 3}
P79_PROBE = {**PROBE, "batch": 1, "seq_len": 1, "data": DataLaw(targets=(1.0, 0.0, 0.0))}   # one row, as P79's
P79_SEEDS, P79_WIDTH = 4096, 64


@pytest.mark.slow
def test_the_p79_toys_dropped_curvature_and_b_deviation_decay_as_one_over_n():
    """P79's prediction for its toy (one token, one target: the exact b is one number), on the executed first step
    (`kappa.executed`, blocks of seeds paired across widths N and 4N):
      the network-curvature part b_n - gn_n that `BP_LIKE_READOUT` drops is visible at N, and O(1/n):
      nc(N) - 4 nc(4N) within z standard errors of 0, while the 1/sqrt n alternative nc(N) - 2 nc(4N) is not;
      E b_n - b = d_n is O(1/n): d(N) - 4 d(4N) and the extrapolation (4 d(4N) - d(N)) / 3 within the band (z se plus
      the exact b's error). Negative control: a b keeping the dropped part at width N (b + E nc(N)) falls outside."""
    exact = first_order_gains(_model(_p79_toy(), SGD, P79_BASE), SGD, **P79_PROBE, replicas=1, groups={"W"},
                              curvature=True)["W"]

    def runs(width: int) -> tuple[np.ndarray, np.ndarray]:
        model = _model(_p79_toy(), SGD, P79_BASE, width / P79_BASE["hidden"])
        found = [kappa.executed(model, SGD, "W", **P79_PROBE, seeds=range(i, i + BLOCK))
                 for i in range(0, P79_SEEDS, BLOCK)]
        return np.array([r.b for r in found]), np.array([r.gn for r in found])
    (b_small, gn_small), (b_large, gn_large) = runs(P79_WIDTH), runs(4 * P79_WIDTH)
    nc_small, nc_large = b_small - gn_small, b_large - gn_large
    assert nc_small.mean() < 0 and _within(nc_small) > 0, nc_small.mean()
    assert _within(nc_small - 4 * nc_large) <= 0, (nc_small.mean(), nc_large.mean())
    assert _within(nc_small - 2 * nc_large) > 0, (nc_small.mean(), nc_large.mean())
    d_small, d_large = b_small - exact.b, b_large - exact.b
    assert _within(d_small - 4 * d_large, 3 * exact.b_error) <= 0, (d_small.mean(), d_large.mean())
    extrapolated = (4 * d_large - d_small) / 3
    assert _within(extrapolated, exact.b_error) <= 0, (exact.b, extrapolated.mean())
    assert _within(extrapolated - nc_small.mean(), exact.b_error) > 0, nc_small.mean()


@pytest.mark.parametrize("batch", [1, 2])
def test_a_sign_steps_b_takes_its_atoms_not_its_structural_zeros(batch):
    """The linear MLP under Adam with eps one width order below each gradient's (the sign regime), 4 positions, 8
    classes. One sequence: tokens absent from it leave W_in's leading entries exactly zero (no live row: exact at every
    width, harmless) and no batch balances 8 classes over 4 rows, so every b is exact, resting on the atom statements.
    Two sequences: one token at all 8 rows labelled with each class cancels every entry exactly (`tp.atoms`); the
    readout's b takes the correction, W_h's whole tie is read at its leading value with P sup |delta b| in its error
    (`ATOM_READING_BOUND`, P bounded over i.i.d. rows by `Atlas.probability`), W_in's partial tie (one-hot columns)
    refuses b (its mixed acceleration, sign_atoms_r2 W-5)."""
    rules = parameterize(derive_for(linear_mlp(), ADAM), ADAM)
    low = {h: replace(rule, eps=rule.eps + Mono.of(width=-1)) for h, rule in rules.items()}
    probe = {**PROBE, "batch": batch}
    found = first_order_gains(_model(linear_mlp(), ADAM, MLP_BASE, rules=low), ADAM, **probe, replicas=2,
                              curvature=True)
    assert isinstance(found["W_out"].b, float) and EXACT_TIES in found["W_out"].stated, found["W_out"]
    assert ATOM_READING_BOUND not in found["W_out"].stated, found["W_out"]
    if batch == 1:
        assert all(isinstance(found[h].b, float) and EXACT_TIES in found[h].stated for h in ("W_in", "W_h")), found
        assert all(ATOM_READING_BOUND not in v.stated for v in found.values()), found
    else:   # W_h: a whole tie, bounded; W_in's one-hot columns: a partial tie, whose mixed acceleration refuses b
        assert isinstance(found["W_h"].b, float) and ATOM_READING_BOUND in found["W_h"].stated, found["W_h"]
        assert found["W_h"].b_error > 0, found["W_h"]
        assert isinstance(found["W_in"].b, Undetermined) and "W-5" in found["W_in"].b.reason, found["W_in"]


def _softcapped() -> Graph:
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "tanh", name="h")
    g.loss(g.act(g.linear(h, d_out, "W_out"), "tanh", name="cap"))
    return g


def test_a_curved_map_after_the_readout_refuses_b_not_a():
    """A tanh on the logits (its curvature along the step is not the Gauss-Newton part): b refused with the readout
    premise's reason, a exact; the uncapped MLP keeps b (`BP_LIKE_READOUT` stated)."""
    found = first_order_gains(_model(_softcapped(), SGD, MLP_BASE), SGD, **PROBE, replicas=1, curvature=True)
    for h, v in found.items():
        assert isinstance(v, ExactGain) and isinstance(v.b, Undetermined), (h, v)
        assert "the loss input cap is not a readout's output" in v.b.reason and BP_LIKE_READOUT not in v.stated
    plain = first_order_gains(_model(mlp(), SGD, MLP_BASE), SGD, **PROBE, replicas=1, curvature=True)
    assert all(isinstance(v.b, float) and BP_LIKE_READOUT in v.stated for v in plain.values()), plain
