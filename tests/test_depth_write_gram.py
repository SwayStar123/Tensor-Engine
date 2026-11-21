"""The rho = 0 end of the depth law (`depth_law.depth_factors`, `Coherence.INDEPENDENT`) on the shipped path: a traced
pre-norm ReLU-MLP stack run as a `GraphModel` with its engine Adam groups under `EngineOptimizer`, batch 1, probe =
the training input, embedding and readout frozen. With `DEPTH_FREE_MAKEUP` the end predicts a depth-free makeup
||h_L - h_0|| / ||h_0|| (rho = 0: the writes' Gram sum Q = D, depth-free at a branch factor L^-1/2). Q and D come from
the executed residual writes U_l = h_(l+1) - h_l at the training input after T steps.

Statistics are per-seed contrasts (a seed's depths share their embedding, input and first blocks; its times share the
trajectory): log makeup(L) - log makeup(L0), and rho_T - rho_0. A detector compares a sample of contrasts with a null
reference sample on independent seeds (random-sign steps: the same coefficients, depths and steps with each gradient
entry's sign redrawn) by a Welch z at Z; it is calibrated on a second, independent null replicate, and fires on the
trained run at T = 1, 5, 20. T = 5, 20 are measurements of the executed Adam at the base eps EPS."""
import functools
import math
from fractions import Fraction

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import ADAM, Assumptions, Coherence, RunCoherence, depth_factors, derive_for, parameterize, roles
from tensor_engine.depth_law import OP_FACTOR
from tensor_engine.frontend import trace
from tensor_engine.torch_model import param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tests.relu_sign_recursion import rho_1

pytestmark = pytest.mark.slow

S1, S2, D0 = 1.2, 1.3, 4            # base constants: W_a, W_b init gains, input dimension
BASE_WIDTH, ETA, EPS, BETAS = 32, 0.5 / 32, 1e-12, (0.9, 0.99)
L0, DEPTHS, TIMES = 4, (4, 16, 64), (1, 5, 20)
WIDTH, SEEDS = 512, 10              # the makeup sweep
NULL_REFERENCE, NULL_REPLICATE = 100, 200       # the null samples' first seeds
ORACLE_WIDTHS, ORACLE_SEEDS = (256, 1024), 40
Z = 5.0                             # detector threshold in standard errors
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
    h = rec[block.stream.name] + rec[block.output.name]        # [h_0] then the L residual outputs
    return torch.stack([(h[l + 1] - h[l]).reshape(-1) for l in range(len(h) - 1)]), h[0].reshape(-1)


def gram(U, h0):
    """(rho, makeup, D / ||h_0||^2): the writes' Gram ratio (nan if D = 0), ||sum U|| / ||h_0|| and their diagonal."""
    G = U @ U.T
    D, Q = float(G.trace()), float(G.sum())
    rho = (Q / D - 1) / (U.shape[0] - 1) if D else math.nan
    return rho, math.sqrt(Q) / float(h0.norm()), D / float(h0 @ h0)


def build(how, width, depth, seed, act=torch.relu, zero=False):
    """The engine-init model at (width, depth), its `EngineOptimizer` and the unit-RMS training input."""
    t, (d, rules) = traced(act, zero), end(how, act, zero)
    torch.manual_seed(seed)
    model = t.engine_model({"width": width, "depth": depth}, rules, d)
    opt = EngineOptimizer(param_groups(model, ETA, EPS, optimizer=ADAM, base_betas=BETAS))
    x = torch.randn(1, 1, D0, dtype=torch.float64)
    return model, opt, x / x.norm() * D0 ** 0.5


def backward(model, opt, x):
    opt.zero_grad()
    (y,), _ = model(None, inputs={"x": x})
    F.softplus(-y).sum().backward()


def step(model, opt, x, random_signs=False):
    """One step on softplus(-y); ``random_signs``: each gradient entry's sign redrawn."""
    backward(model, opt, x)
    if random_signs:
        for p in model.parameters():
            if p.grad is not None:
                p.grad.mul_(2 * torch.randint(0, 2, p.shape, dtype=p.dtype) - 1)
    opt.step()


def first_step_off_sign(model, opt, x):
    """Step once; the fraction of trained entries whose Adam step is off the sign step by more than 1e-3 lr."""
    lr = {g["name"]: g["lr"] for g in opt.param_groups}
    assert set(lr) == {k for k, p in model.params.items() if p.requires_grad}
    backward(model, opt, x)
    sign_step = {k: model.params[k].detach() - lr[k] * model.params[k].grad.sign() for k in lr}
    opt.step()
    off = [((model.params[k].detach() - w) / lr[k]).abs() > 1e-3 for k, w in sign_step.items()]
    return float(sum(o.sum() for o in off)) / sum(o.numel() for o in off)


@functools.cache
def sweep(how, first_seed=0, random_signs=False):
    """seed -> depth -> T in (0,) + TIMES -> `gram`, at the sweep width."""
    out = []
    for seed in range(first_seed, first_seed + SEEDS):
        out.append({})
        for L in DEPTHS:
            model, opt, x = build(how, WIDTH, L, seed)
            out[-1][L] = {0: gram(*writes(model, x))}
            for t in range(1, max(TIMES) + 1):
                step(model, opt, x, random_signs)
                if t in TIMES:
                    out[-1][L][t] = gram(*writes(model, x))
    return out


def growth(results, T, depth):
    """Per seed log makeup at depth minus at L0, at T."""
    return np.array([math.log(r[depth][T][1] / r[L0][T][1]) for r in results])


def rho_shift(results, T, depth):
    """Per seed rho_T - rho_0 at depth."""
    return np.array([r[depth][T][0] - r[depth][0][0] for r in results])


def z_against(sample, reference):
    """The detector: the samples' mean difference over its Welch standard error (independent seeds)."""
    return (sample.mean() - reference.mean()) / math.sqrt(sample.var(ddof=1) / len(sample)
                                                          + reference.var(ddof=1) / len(reference))


def upper(sample):
    return sample.mean() + Z * sample.std(ddof=1) / len(sample) ** 0.5


def lower(sample):
    return sample.mean() - Z * sample.std(ddof=1) / len(sample) ** 0.5


def null(first_seed):
    return sweep(Coherence.INDEPENDENT, first_seed, random_signs=True)


def executed(how, depth):
    """Per (parameter, coefficient) and (op, `OP_FACTOR`) the value the run consumes at (WIDTH, depth): the drawn
    init's RMS over every copy and its sample count, the forward multiplier, and the optimizer group's lr, eps and
    weight decay (groups rendered with a base weight decay for the latter)."""
    model, _, _ = build(how, WIDTH, depth, 0)
    out = {}
    for op in model.graph.ops:
        if op.param is not None:
            name = op.param.name
            drawn = torch.cat([v.detach().reshape(-1) for k, v in model.params.items() if k.rsplit("__", 1)[0] == name])
            out[name, "init_std"] = float(drawn.pow(2).mean().sqrt()), drawn.numel()
            out[name, "multiplier"] = model.use_multiplier(op), None
    for group in param_groups(model, ETA, EPS, optimizer=ADAM, base_betas=BETAS, base_weight_decay=0.1):
        for f in ("lr", "eps", "weight_decay"):
            value = group[f], None
            assert out.setdefault((group["name"].rsplit("__", 1)[0], f), value) == value
    out |= {(name, OP_FACTOR): (value, None) for name, value in model.factors.items()}
    return out


@pytest.mark.parametrize("depth", DEPTHS[1:])
def test_the_run_executes_the_laws_rho_zero_ratios(depth):
    """Every coefficient the run consumes moves from L0 to depth by `depth_factors`' rho = 0 ratio of the default
    derivation: each trained matrix's init, multiplier, lr, eps and decay, each frozen one's init and multiplier (an
    init's ratio within Z sampling errors of its RMS); the branch output's init exponent is -1/2 there, -1 coherent."""
    law = depth_factors(end(Coherence.ALIGNED)[0], ADAM, L0, depth, RunCoherence(Fraction(0), Fraction(0)))
    base, target = executed(Coherence.INDEPENDENT, L0), executed(Coherence.INDEPENDENT, depth)
    trained = {"init_std", "multiplier", "lr", "eps", "weight_decay"}
    assert {n: {f for m, f in law.factors if m == n} for n, _ in law.factors} == {
        W_A: trained, W_B: trained, "inp.weight": {"init_std", "multiplier"}, "out.weight": {"init_std", "multiplier"}}
    assert base.keys() == target.keys() == law.factors.keys()
    for key, factor in law.factors.items():
        (b, nb), (t, nt) = base[key], target[key]
        tol = 1e-12 if nb is None else Z * math.sqrt(1 / (2 * nb) + 1 / (2 * nt))
        assert t / b == pytest.approx(factor.ratio, rel=tol), key
    factor = law.factors[W_B, "init_std"]
    assert (factor.independent, factor.coherent) == (Fraction(-1, 2), -1)


@functools.cache
def oracle_gaps(act, width):
    """depth -> per seed rho_1 minus the recursion's rho_1 at that seed's q0 and the rules' coefficients."""
    out = {}
    for L in DEPTHS:
        std, lr = expected(Coherence.INDEPENDENT, width, L, act)
        s1, c = std[W_A] * width ** 0.5, std[W_B] * width ** 0.5      # W_b = c x (unit-gain W2)
        e1, e2 = lr[W_A] * width, lr[W_B] * width / c
        gaps = []
        for seed in range(ORACLE_SEEDS):
            model, opt, x = build(Coherence.INDEPENDENT, width, L, seed, act)
            step(model, opt, x)
            U, h0 = writes(model, x)
            gaps.append(gram(U, h0)[0] - rho_1(L, c, s1, 1.0, e1, e2, float((h0 ** 2).mean())))
        out[L] = np.array(gaps)
    return out


@pytest.mark.parametrize("depth", DEPTHS)
def test_adams_first_step_is_the_sign_step(depth):
    """At the base eps EPS (a base constant, as the lr) eps / |g| is negligible: all but 1e-4 of the trained entries
    take the sign step, the recursion's, to 1e-3 of lr at the oracle's largest width. An eps-dominated base is not
    covered."""
    assert first_step_off_sign(*build(Coherence.INDEPENDENT, ORACLE_WIDTHS[-1], depth, 0)) < 1e-4


@pytest.mark.parametrize("depth", DEPTHS)
def test_rho_one_converges_to_the_limit_recursion(depth):
    """A finite-width comparison with the width-limit recursion (Theorem A's object; the exchange of the sign step
    with the limit is open): the root-mean-square gap falls from the smaller width to the 4x larger one (n^-1/2
    fluctuations halve it; an rms over ORACLE_SEEDS carries about 11 % sampling error, so only the fall is asserted),
    and no mean gap is detected at the larger width."""
    small, large = (oracle_gaps(torch.relu, w)[depth] for w in ORACLE_WIDTHS)
    assert math.sqrt((large ** 2).mean()) < math.sqrt((small ** 2).mean())
    assert lower(large) < 0 < upper(large)


@pytest.mark.parametrize("depth", DEPTHS)
def test_a_linear_unit_is_rejected_by_the_relu_recursion(depth):
    """The comparison discriminates: a linear unit's rho_1 is off the ReLU recursion (no floor is claimed for it)."""
    gaps = oracle_gaps(identity, ORACLE_WIDTHS[0])[depth]
    assert not lower(gaps) < 0 < upper(gaps)


@pytest.mark.parametrize("T", (0,) + TIMES)
def test_the_null_replicate_is_silent(T):
    """Calibration: the detector does not fire between two independent null samples, at any depth or horizon."""
    for L in DEPTHS[1:]:
        assert abs(z_against(growth(null(NULL_REPLICATE), T, L), growth(null(NULL_REFERENCE), T, L))) < Z, L
    for L in DEPTHS if T else ():
        assert abs(z_against(rho_shift(null(NULL_REPLICATE), T, L), rho_shift(null(NULL_REFERENCE), T, L))) < Z, L


def test_init_rho_and_makeup_are_their_null():
    """At init the writes' rho is 0 (the stream-branch orthogonality at init) within Z standard errors over every
    sampled seed, and the trained run's init makeup contrast is the null reference's at both target depths."""
    inits = [sweep(Coherence.INDEPENDENT)] + [null(s) for s in (NULL_REFERENCE, NULL_REPLICATE)]
    for L in DEPTHS:
        rho = np.array([r[L][0][0] for results in inits for r in results])
        assert lower(rho) < 0 < upper(rho), L
    for L in DEPTHS[1:]:
        assert abs(z_against(growth(inits[0], 0, L), growth(null(NULL_REFERENCE), 0, L))) < Z, L


@pytest.mark.parametrize("T", TIMES)
def test_the_rho_zero_end_grows_the_makeup(T):
    """The rho = 0 end's depth-free prediction fails: against the null, the makeup grows from L0 to every depth and
    rho_T moves off rho_0, to a positive rho_T, at every horizon."""
    results, reference = sweep(Coherence.INDEPENDENT), null(NULL_REFERENCE)
    for L in DEPTHS[1:]:
        assert z_against(growth(results, T, L), growth(reference, T, L)) > Z, L
    for L in DEPTHS:
        assert z_against(rho_shift(results, T, L), rho_shift(reference, T, L)) > Z, L
        assert lower(np.array([r[L][T][0] for r in results])) > 0, L


@pytest.mark.parametrize("T", TIMES)
def test_the_coherent_end_makeup_falls_toward_a_limit(T):
    """The coherent end (branch L^-1): the makeup falls from L0 (upper bound below 0), by less from L = 16 to 64 than
    from L0 to 16, and grows less than the rho = 0 end's (its upper bound below that end's lower)."""
    results, independent = sweep(Coherence.ALIGNED), sweep(Coherence.INDEPENDENT)
    for L in DEPTHS[1:]:
        assert upper(growth(results, T, L)) < min(0, lower(growth(independent, T, L))), L
    assert lower(growth(results, T, DEPTHS[2]) - 2 * growth(results, T, DEPTHS[1])) > 0


@pytest.mark.parametrize("depth", DEPTHS)
def test_a_zero_init_last_map_writes_the_damped_sign_step(depth):
    """T = 1, batch 1, W_b = 0: no block feeds the stream gradient d back, so W_a does not move and every W_b gradient
    has the sign pattern sign(d) 1{a0 > 0}^T with one sign(d) for all blocks. The exact sign step would write -lr
    sign(d) (1{a0 > 0} . a1), parallel in every block; Adam's eps damps a moved entry ij by eps / (|g_ij| + eps), so
    each write is within that damping's bound of it (roundoff: 1e-12 of the bound's scale), a bound below 1e-6 of the
    write."""
    t, (d, rules) = traced(zero=True), end(Coherence.INDEPENDENT, zero=True)
    (op,) = [op for op in d.graph.ops if op.param is not None and op.param.name == W_B]
    for seed in range(3):
        model, opt, x = build(Coherence.INDEPENDENT, WIDTH, depth, seed, zero=True)
        groups = {g["name"]: g for g in opt.param_groups}
        with torch.no_grad():
            _, rec = model(None, record=True, inputs={"x": x})
        a0 = rec[op.inputs[0].name]
        w_a = {k: v.detach().clone() for k, v in model.params.items() if k.startswith(W_A)}
        backward(model, opt, x)
        grads = [model.params[model.key(W_B, l)].grad.clone() for l in range(depth)]
        opt.step()
        assert all(torch.equal(model.params[k], v) for k, v in w_a.items())
        with torch.no_grad():
            _, rec = model(None, record=True, inputs={"x": x})
        U, _ = writes(model, x)
        sign_d = grads[0].sign()[:, a0[0].reshape(-1) > 0][:, 0]
        for l, g in enumerate(grads):
            active, a1 = a0[l].reshape(-1) > 0, rec[op.inputs[0].name][l].reshape(-1)
            assert torch.equal(g.sign(), torch.outer(sign_d, active.to(g.dtype))), (seed, l)
            group = groups[model.key(W_B, l)]
            exact = -group["lr"] * sign_d * float(a1[active].sum())
            damping = torch.where(g != 0, group["eps"] / (g.abs() + group["eps"]), 0.0)     # g = 0: neither moves
            bound = group["lr"] * damping @ a1.abs()
            assert ((U[l] - exact).abs() <= bound + 1e-12 * group["lr"] * float(a1.abs().sum())).all(), (seed, l)
            assert float(bound.norm()) < 1e-6 * float(exact.norm()), (seed, l)
