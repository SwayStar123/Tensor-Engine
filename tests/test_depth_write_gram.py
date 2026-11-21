"""The rho = 0 end of the depth law (`depth_law.depth_factors`, `Coherence.INDEPENDENT`) on the shipped path: a traced
pre-norm ReLU-MLP stack run as a `GraphModel` with its engine Adam groups under `EngineOptimizer`, batch 1, probe =
the training input, embedding and readout frozen. With `DEPTH_FREE_MAKEUP` the end predicts a depth-free makeup
||h_L - h_0|| / ||h_0|| (rho = 0: the writes' Gram sum Q = D, depth-free at a branch factor L^-1/2). One sign step
already gives the writes a rho_1 > 0 (the refereed Theorem A, width limit), so Q = D (1 + (L - 1) rho) and the makeup
grows. Q and D come from the executed residual writes U_l = h_(l+1) - h_l at the training input after T steps.

Statistic: z = the seed mean of log(makeup(L) / makeup(L0)) over its seed standard error; the derivation's prediction is
z = 0. Its null at the operating point: the same coefficients, seeds, depths and steps with each gradient entry's sign
drawn at random (a step with no coherent signal); the detector is silent there, on the trained run at T = 0 and at the
coherent end, and fires at T = 1, 5 and 20. Theorem A covers T = 1 only; T = 5, 20 are measurements."""
import functools
import math
from fractions import Fraction

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import ADAM, Assumptions, Coherence, RunCoherence, depth_factors, derive_for, parameterize, roles
from tensor_engine.frontend import trace
from tensor_engine.torch_model import param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tests.relu_sign_recursion import rho_1

pytestmark = pytest.mark.slow

S1, S2, D0 = 1.2, 1.3, 4            # base constants: W_a, W_b init gains, input dimension
BASE_WIDTH, ETA, EPS, BETAS = 32, 0.5 / 32, 1e-12, (0.9, 0.99)
L0, DEPTHS, TIMES = 4, (4, 16, 64), (1, 5, 20)
WIDTH, SEEDS = 512, 5               # the makeup sweep
ORACLE_WIDTH, ORACLE_SEEDS = 1024, 10
Z = 4.0                             # detector threshold, in seed standard errors
W_A, W_B = "blocks.0.a.weight", "blocks.0.b.weight"


class Block(nn.Module):
    def __init__(self, width, act, zero):
        super().__init__()
        self.width, self.act = width, act
        self.a = nn.Linear(width, width, bias=False)
        self.b = nn.Linear(width, width, bias=False)
        nn.init.normal_(self.a.weight, std=S1 / width ** 0.5)
        nn.init.normal_(self.b.weight, std=0.0 if zero else S2 / width ** 0.5)

    def forward(self, h):
        return h + self.b(self.act(self.a(F.rms_norm(h, (self.width,)))))


class Stack(nn.Module):
    def __init__(self, width, depth, act, zero):
        super().__init__()
        self.width = width
        self.inp = nn.Linear(D0, width, bias=False).requires_grad_(False)
        nn.init.normal_(self.inp.weight, std=D0 ** -0.5)
        self.blocks = nn.ModuleList(Block(width, act, zero) for _ in range(depth))
        self.out = nn.Linear(width, 1, bias=False).requires_grad_(False)

    def forward(self, x):
        h = self.inp(x)
        for block in self.blocks:
            h = block(h)
        return self.out(F.rms_norm(h, (self.width,)))


def identity(z):
    return z


@functools.cache
def traced(act=torch.relu, zero=False):
    torch.manual_seed(0)
    return trace(lambda width, depth: Stack(width, depth, act, zero), lambda m: (torch.randn(1, D0),), None,
                 {"x": "BF"}, axes={"width": (BASE_WIDTH, 2 * BASE_WIDTH), "depth": (1, 2)})


@functools.cache
def end(how, act=torch.relu, zero=False):
    """The traced stack's Adam rules derived with the blocks' changes summed ``how``."""
    d = derive_for(traced(act, zero).graph, ADAM, Assumptions(depth_coherence=how))
    assert not d.unresolved
    return d, parameterize(d, ADAM)


def expected(how, width, depth, act=torch.relu):
    """The rules' init RMS and lr of W_a and W_b at (width, depth)."""
    t, (_, rules) = traced(act), end(how, act)
    ratios = t.ratios({"width": width, "depth": depth})
    return ({k: t.base_init[k][1] * rules[k].init_std.value(ratios) for k in (W_A, W_B)},
            {k: ETA * rules[k].lr.value(ratios) for k in (W_A, W_B)})


def writes(model, x):
    """The executed residual writes U_l (rows) and the stream start h_0."""
    (block,) = roles.blocks(model.graph).values()
    with torch.no_grad():
        _, rec = model(None, record=True, inputs={"x": x})
    h = rec[block.stream.name] + rec[block.output.name]
    return torch.stack([(h[l + 1] - h[l]).reshape(-1) for l in range(len(h) - 1)]), h[0].reshape(-1)


def gram(U, h0):
    """(rho, makeup, q0): the writes' Gram ratio (nan if D = 0), ||sum U|| / ||h_0|| and h_0's mean square."""
    G = U @ U.T
    D, Q = float(G.trace()), float(G.sum())
    rho = (Q / D - 1) / (U.shape[0] - 1) if D else math.nan
    return rho, math.sqrt(Q) / float(h0.norm()), float((h0 ** 2).mean())


def run(how, width, depth, seed, steps, act=torch.relu, zero=False, random_signs=False):
    """Per T in 0..steps the (rho, makeup, q0) of the trained stack, the step-1 fraction of moved entries whose Adam
    step is off the sign step by more than 1e-3, and the last writes."""
    t, (d, rules) = traced(act, zero), end(how, act, zero)
    torch.manual_seed(seed)
    model = t.engine_model({"width": width, "depth": depth}, rules, d)
    opt = EngineOptimizer(param_groups(model, ETA, EPS, optimizer=ADAM, base_betas=BETAS))
    lr = {g["name"]: g["lr"] for g in opt.param_groups}
    x = torch.randn(1, 1, D0, dtype=torch.float64)
    x = x / x.norm() * D0 ** 0.5
    U, h0 = writes(model, x)
    out, off_sign = [gram(U, h0)], None
    for step in range(steps):
        opt.zero_grad()
        (y,), _ = model(None, inputs={"x": x})
        F.softplus(-y).sum().backward()
        if random_signs:
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.mul_(2 * torch.randint(0, 2, p.shape, dtype=p.dtype) - 1)
        if step == 0:
            sign_step = {k: p.detach() - lr[k] * p.grad.sign() for k, p in model.params.items() if k in lr}
        opt.step()
        if step == 0:
            off = [((model.params[k].detach() - w) / lr[k]).abs() > 1e-3 for k, w in sign_step.items()]
            off_sign = float(sum(o.sum() for o in off)) / sum(o.numel() for o in off)
            del sign_step
        U, h0 = writes(model, x)
        out.append(gram(U, h0))
    return out, off_sign, U


@functools.cache
def sweep(how, random_signs=False):
    """seed -> depth -> per T in 0..max(TIMES) (rho, makeup, q0), at the sweep width."""
    return [{L: run(how, WIDTH, L, s, max(TIMES), random_signs=random_signs)[0] for L in DEPTHS} for s in range(SEEDS)]


def init_band_z(results, T, depth):
    """rho_T's seed mean against the init's (rho_0), in the init's seed standard errors."""
    rho = np.array([[r[depth][t][0] for t in (0, T)] for r in results])
    return (rho[:, 1].mean() - rho[:, 0].mean()) / (rho[:, 0].std(ddof=1) / len(rho) ** 0.5)


def growth_z(results, T, depth):
    """The detector: mean log makeup ratio depth / L0 at T over its seed standard error."""
    logs = np.array([[math.log(r[L][T][1]) for L in (L0, depth)] for r in results])
    diff = logs[:, 1].mean() - logs[:, 0].mean()
    se = math.sqrt(logs[:, 0].var(ddof=1) / len(logs) + logs[:, 1].var(ddof=1) / len(logs))
    return diff / se


def test_the_run_takes_the_laws_rho_zero_end():
    """The coefficients run are `depth_factors`' rho = 0 ratios of the default derivation, on every coefficient of the
    trained matrices; the branch output's init exponent is L^-1/2 there and L^-1 at the coherent end."""
    d = end(Coherence.ALIGNED)[0]
    _, rules = end(Coherence.INDEPENDENT)
    for L in DEPTHS[1:]:
        law = depth_factors(d, ADAM, L0, L, RunCoherence(Fraction(0), Fraction(0)))
        base, target = (traced().ratios({"width": WIDTH, "depth": depth}) for depth in (L0, L))
        checked = {(name, f) for name, f in law.factors if name in (W_A, W_B)}
        assert {"init_std", "lr", "eps"} <= {f for _, f in checked}
        for name, f in checked:
            rule = getattr(rules[name], f)
            assert rule.value(target) / rule.value(base) == pytest.approx(law.factors[name, f].ratio, rel=1e-12)
        factor = law.factors[W_B, "init_std"]
        assert (factor.independent, factor.coherent) == (Fraction(-1, 2), -1)


@functools.cache
def oracle_band(act):
    """depth -> (per seed rho_1 minus the recursion's rho_1 at that seed's q0 and the rules' coefficients, the largest
    off-sign-step fraction)."""
    out = {}
    for L in DEPTHS:
        std, lr = expected(Coherence.INDEPENDENT, ORACLE_WIDTH, L, act)
        s1, c = std[W_A] * ORACLE_WIDTH ** 0.5, std[W_B] * ORACLE_WIDTH ** 0.5      # W_b = c x (unit-gain W2)
        e1, e2 = lr[W_A] * ORACLE_WIDTH, lr[W_B] * ORACLE_WIDTH / c
        diffs, off = [], 0.0
        for seed in range(ORACLE_SEEDS):
            (_, (rho, _, q0)), off_sign, _ = run(Coherence.INDEPENDENT, ORACLE_WIDTH, L, seed, 1, act)
            diffs.append(rho - rho_1(L, c, s1, 1.0, e1, e2, q0))
            off = max(off, off_sign)
        out[L] = np.array(diffs), off
    return out


@pytest.mark.parametrize("depth", DEPTHS)
def test_adams_first_step_is_the_sign_step(depth):
    """eps / |g| is negligible: in every oracle run all but 1e-4 of the trained entries take the sign step to 1e-3 of
    lr, the step the recursion takes."""
    assert oracle_band(torch.relu)[depth][1] < 1e-4


@pytest.mark.parametrize("depth", DEPTHS)
def test_rho_one_is_the_limit_recursions(depth):
    """At T = 1 the executed rho_1 is the width-limit recursion's (Theorem A's object) within Z seed standard errors,
    so not below it: rho_1 > 0 at the rho = 0 end."""
    diff, _ = oracle_band(torch.relu)[depth]
    assert abs(diff.mean()) < Z * diff.std(ddof=1) / len(diff) ** 0.5


@pytest.mark.parametrize("depth", DEPTHS)
def test_a_linear_unit_leaves_the_relu_recursions_band(depth):
    """Negative control for the oracle: the ReLU recursion rejects a linear unit's rho_1 (no floor claimed for it)."""
    diff, _ = oracle_band(identity)[depth]
    assert abs(diff.mean()) > Z * diff.std(ddof=1) / len(diff) ** 0.5


@pytest.mark.parametrize("T", TIMES)
def test_the_rho_zero_end_grows_the_makeup(T):
    """The derivation predicts a depth-free makeup: it grows from L0 to every depth, and rho_T leaves its init band,
    at every horizon; both detectors are silent at T = 0 (the init is depth-free)."""
    results = sweep(Coherence.INDEPENDENT)
    assert abs(growth_z(results, 0, DEPTHS[-1])) < Z
    for L in DEPTHS[1:]:
        assert growth_z(results, T, L) > Z, L
    for L in DEPTHS:
        assert init_band_z(results, T, L) > Z, L


@pytest.mark.parametrize("T", TIMES)
def test_random_signs_keep_rho_at_init_and_the_makeup_depth_free(T):
    """The null at the operating point: with no coherent signal both detectors are silent."""
    results = sweep(Coherence.INDEPENDENT, random_signs=True)
    for L in DEPTHS[1:]:
        assert abs(growth_z(results, T, L)) < Z, L
    for L in DEPTHS:
        assert abs(init_band_z(results, T, L)) < Z, L


@pytest.mark.parametrize("T", TIMES)
def test_the_coherent_end_does_not_grow_the_makeup(T):
    results = sweep(Coherence.ALIGNED)
    for L in DEPTHS[1:]:
        assert growth_z(results, T, L) < Z, L


@pytest.mark.parametrize("depth", DEPTHS)
def test_a_zero_init_last_map_writes_in_parallel(depth):
    """T = 1, batch 1, W_b = 0: no block feeds the stream gradient d back, so every block's write is -lr sign(d) times
    a positive number and all writes are parallel."""
    for seed in range(3):
        *_, U = run(Coherence.INDEPENDENT, WIDTH, depth, seed, 1, zero=True)
        unit = U / U.norm(dim=1, keepdim=True)
        assert torch.allclose(unit @ unit.T, torch.ones(depth, depth, dtype=U.dtype), atol=1e-9), seed
