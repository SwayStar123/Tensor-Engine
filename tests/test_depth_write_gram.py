"""The rho = 0 end of the depth law (`depth_law.depth_factors`, `Coherence.INDEPENDENT`) on the shipped path: a traced
pre-norm ReLU-MLP stack run as a `GraphModel` with its engine Adam groups under `EngineOptimizer`, batch 1, probe = the
training input, embedding and readout frozen. With `CONSTANT_MAKEUP_RATIO` the end predicts a depth-free makeup ||h_L -
h_0|| / ||h_0|| (rho = 0: the writes' Gram sum Q = D, depth-free at a branch factor L^-1/2). Q and D come from the
executed residual writes U_l = h_(l+1) - h_l at the training input after T steps.

Statistics are per-seed contrasts (a seed's depths share their embedding, input and first blocks; its times share the
trajectory): log makeup(L) - log makeup(L0), and rho_T - rho_0. A detector compares a sample of contrasts with a null
reference sample on independent seeds (random-sign steps: the same coefficients, depths and steps with each gradient
entry's sign redrawn; Adam's steps then shrink as its first moment averages the signs) by a Welch z at Z; it is
calibrated on a second, independent null replicate, and fires on the trained run at T = 1, 5, 20. T = 5, 20 are
measurements of the executed Adam at the base eps EPS."""
import functools
import math
import zlib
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
from tests.relu_sign_recursion import cancelling_slope, horizon_drift, horizon_rho, rho_1

pytestmark = pytest.mark.slow

S1, S2, D0 = 1.2, 1.3, 4            # base constants: W_a, W_b init gains, input dimension
BASE_WIDTH, ETA, EPS, BETAS = 32, 0.5 / 32, 1e-12, (0.9, 0.99)
L0, DEPTHS, TIMES = 4, (4, 16, 64), (1, 5, 20)
WIDTH, SEEDS = 512, 10              # the makeup sweep
NULL_REFERENCE, NULL_REPLICATE = 100, 200       # the null samples' first seeds
ORACLE_WIDTHS, ORACLE_SEEDS = (256, 1024), 40
SIGN_EPS = 1e-300                   # the oracle runs' base eps: their Adam step is the sign step to float64 roundoff
SIGN_ROUNDOFF = 1e-10               # the oracle runs' checked deviation from the sign step, in units of lr
ADAM_TOLERANCE = 1e-3               # the shipped-Adam check's, at the base eps EPS
Z = 5.0                             # detector threshold in standard errors
MATERIAL = 1.05                     # a makeup growth ratio past which growth is material (prespecified)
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


def stream_seed(seed, *labels) -> int:
    """A seed fixed by ``seed`` and ``labels`` alone, so a draw does not shift with the depth."""
    return zlib.crc32("/".join(map(str, (seed,) + labels)).encode())


def build(how, width, depth, seed, act=torch.relu, zero=False, eps=EPS):
    """The engine-init model at (width, depth), its `EngineOptimizer` (base eps ``eps``) and the unit-RMS training
    input. Every parameter copy is the engine's init (`GraphModel._init`) drawn from its own stream (seed, parameter,
    layer), the input from (seed, input): a seed's depths share the input and every copy the shallower one has."""
    t, (d, rules) = traced(act, zero), end(how, act, zero)
    model = t.engine_model({"width": width, "depth": depth}, rules, d)
    with torch.no_grad():
        for op in model.graph.ops:
            for layer in range(model.copies(op)) if op.param is not None else ():
                torch.manual_seed(stream_seed(seed, op.param.name, layer))
                model.params[model.key(op.param.name, layer)].copy_(model._init(op))
    opt = EngineOptimizer(param_groups(model, ETA, eps, optimizer=ADAM, base_betas=BETAS))
    x = torch.randn(1, 1, D0, dtype=torch.float64, generator=torch.Generator().manual_seed(stream_seed(seed, "input")))
    return model, opt, x / x.norm() * D0 ** 0.5


def backward(model, opt, x):
    opt.zero_grad()
    (y,), _ = model(None, inputs={"x": x})
    F.softplus(-y).sum().backward()


def step(model, opt, x, random_signs=False):
    """One step on softplus(-y); ``random_signs``: each gradient entry's sign redrawn."""
    backward(model, opt, x)
    if random_signs:                    # global RNG: the null's signs are independent across depths, as a null's may be
        for p in model.parameters():
            if p.grad is not None:
                p.grad.mul_(2 * torch.randint(0, 2, p.shape, dtype=p.dtype) - 1)
    opt.step()


def first_step_off_sign(model, opt, x, tolerance):
    """Step once; the fraction of trained entries whose Adam step is off the sign step by more than tolerance x lr."""
    lr = {g["name"]: g["lr"] for g in opt.param_groups}
    assert set(lr) == {k for k, p in model.params.items() if p.requires_grad}
    backward(model, opt, x)
    sign_step = {k: model.params[k].detach() - lr[k] * model.params[k].grad.sign() for k in lr}
    opt.step()
    off = [((model.params[k].detach() - w) / lr[k]).abs() > tolerance for k, w in sign_step.items()]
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
    """Per (parameter, coefficient) and (op, `OP_FACTOR`) the values at (WIDTH, depth): each physical copy's drawn init
    RMS with its sample count, the forward multiplier, and the optimizer group's lr and eps the run consumes; and the
    weight decay of groups rebuilt with base weight decay 0.1 (a separate group-rendering check: the sweep runs without
    decay)."""
    model, _, _ = build(how, WIDTH, depth, 0)
    out = {}
    for op in model.graph.ops:
        if op.param is not None:
            name = op.param.name
            out[name, "init_std"] = [(float(v.detach().pow(2).mean().sqrt()), v.numel())
                                     for k, v in model.params.items() if k.rsplit("__", 1)[0] == name]
            out[name, "multiplier"] = [(model.use_multiplier(op), None)]
    for group in param_groups(model, ETA, EPS, optimizer=ADAM, base_betas=BETAS, base_weight_decay=0.1):
        for f in ("lr", "eps", "weight_decay"):
            out.setdefault((group["name"].rsplit("__", 1)[0], f), []).append((group[f], None))
    out |= {(name, OP_FACTOR): [(value, None)] for name, value in model.factors.items()}
    return out


@pytest.mark.parametrize("depth", DEPTHS[1:])
def test_the_run_executes_the_laws_rho_zero_ratios(depth):
    """Every coefficient the run consumes moves from L0 to depth by `depth_factors`' rho = 0 ratio of the default
    derivation, on every physical copy (target-only layers included) against the base copies' pooled value: each
    trained matrix's init, multiplier, lr and eps, each frozen one's init and multiplier (an init's ratio within Z
    sampling errors of the RMS), and the decay of groups rendered with a base weight decay (the run uses none); the
    branch output's init exponent is -1/2 there, -1 coherent."""
    law = depth_factors(end(Coherence.ALIGNED)[0], ADAM, L0, depth, RunCoherence(Fraction(0), Fraction(0)))
    base, target = executed(Coherence.INDEPENDENT, L0), executed(Coherence.INDEPENDENT, depth)
    trained = {"init_std", "multiplier", "lr", "eps", "weight_decay"}
    assert {n: {f for m, f in law.factors if m == n} for n, _ in law.factors} == {
        W_A: trained, W_B: trained, "inp.weight": {"init_std", "multiplier"}, "out.weight": {"init_std", "multiplier"}}
    assert base.keys() == target.keys() == law.factors.keys()
    for (name, f), factor in law.factors.items():
        per_layer = name in (W_A, W_B) and f != "multiplier"
        assert [len(base[name, f]), len(target[name, f])] == ([L0, depth] if per_layer else [1, 1]), (name, f)
        counts = [n for _, n in base[name, f]]
        pooled = math.sqrt(sum(v * v * n for v, n in base[name, f]) / sum(counts)) if counts[0] else base[name, f][0][0]
        for copies, ratio in ((base[name, f], 1.0), (target[name, f], factor.ratio)):
            for layer, (value, n) in enumerate(copies):
                tol = 1e-12 if n is None else Z * math.sqrt(1 / (2 * n) + 1 / (2 * sum(counts)))
                assert value / pooled == pytest.approx(ratio, rel=tol, abs=0), (name, f, layer)
    factor = law.factors[W_B, "init_std"]
    assert (factor.independent, factor.coherent) == (Fraction(-1, 2), -1)


@functools.cache
def oracle_gaps(act, width):
    """depth -> (per seed rho_1 minus the recursion's rho_1 at that seed's q0 and the rules' coefficients, the largest
    fraction of entries off the sign step), after `EngineOptimizer`'s Adam step at base eps SIGN_EPS."""
    out = {}
    for L in DEPTHS:
        std, lr = expected(Coherence.INDEPENDENT, width, L, act)
        s1, c = std[W_A] * width ** 0.5, std[W_B] * width ** 0.5      # W_b = c x (unit-gain W2)
        e1, e2 = lr[W_A] * width, lr[W_B] * width / c
        gaps, off = [], 0.0
        for seed in range(ORACLE_SEEDS):
            model, opt, x = build(Coherence.INDEPENDENT, width, L, seed, act, eps=SIGN_EPS)
            off = max(off, first_step_off_sign(model, opt, x, SIGN_ROUNDOFF))
            U, h0 = writes(model, x)
            gaps.append(gram(U, h0)[0] - rho_1(L, c, s1, 1.0, e1, e2, float((h0 ** 2).mean())))
        out[L] = np.array(gaps), off
    return out


@pytest.mark.parametrize("depth", DEPTHS)
def test_adams_first_step_is_the_sign_step(depth):
    """The shipped Adam at the sweep's base eps EPS (a base constant, as the lr) takes the sign step the oracle runs
    execute: all but 1e-4 of the trained entries move by lr sign(g) to 1e-3 of lr, at the oracle's larger width (seed
    0). An eps-dominated base is not covered."""
    assert first_step_off_sign(*build(Coherence.INDEPENDENT, ORACLE_WIDTHS[-1], depth, 0), ADAM_TOLERANCE) < 1e-4


@pytest.mark.parametrize("depth", DEPTHS)
def test_rho_one_gap_to_the_limit_recursion_falls_with_no_detected_bias(depth):
    """A finite-width comparison with the refereed limit recursion (Theorem A's object; the exchange of the sign step
    with the limit is open), claiming only: the root-mean-square gap is smaller at the 4x larger width, and no mean gap
    is detected there at Z (neither convergence nor a bound on a residual bias)."""
    (small, off_small), (large, off_large) = (oracle_gaps(torch.relu, w)[depth] for w in ORACLE_WIDTHS)
    assert off_small == off_large == 0          # every oracle entry moved by lr sign(g) within SIGN_ROUNDOFF lr
    assert math.sqrt((large ** 2).mean()) < math.sqrt((small ** 2).mean())
    assert lower(large) < 0 < upper(large)


@pytest.mark.parametrize("depth", DEPTHS)
def test_a_linear_unit_is_rejected_by_the_relu_recursion(depth):
    """The comparison discriminates at the same operating point (the larger width, ORACLE_SEEDS): a linear unit's rho_1
    is off the ReLU recursion (no floor is claimed for it)."""
    gaps, off = oracle_gaps(identity, ORACLE_WIDTHS[-1])[depth]
    assert off == 0
    assert not lower(gaps) < 0 < upper(gaps)


@pytest.mark.parametrize("T", (0,) + TIMES)
def test_the_null_replicate_is_silent(T):
    """Calibration on one independent replicate: the detector does not fire between two null samples, at any depth
    or horizon (a false-positive rate it does not estimate)."""
    for L in DEPTHS[1:]:
        assert abs(z_against(growth(null(NULL_REPLICATE), T, L), growth(null(NULL_REFERENCE), T, L))) < Z, L
    for L in DEPTHS if T else ():
        assert abs(z_against(rho_shift(null(NULL_REPLICATE), T, L), rho_shift(null(NULL_REFERENCE), T, L))) < Z, L


def test_init_rho_is_zero():
    """At init the writes' rho is 0 (the stream-branch orthogonality at init) within Z standard errors over every
    sampled seed."""
    inits = [sweep(Coherence.INDEPENDENT)] + [null(s) for s in (NULL_REFERENCE, NULL_REPLICATE)]
    for L in DEPTHS:
        rho = np.array([r[L][0][0] for results in inits for r in results])
        assert lower(rho) < 0 < upper(rho), L


@pytest.mark.parametrize("T", TIMES)
def test_the_rho_zero_end_grows_the_makeup(T):
    """The rho = 0 end's depth-free prediction fails: the makeup grows from L0 to every depth (lower bound above 0)
    and more than the null's, and rho_T moves off rho_0, to a positive rho_T, at every horizon."""
    results, reference = sweep(Coherence.INDEPENDENT), null(NULL_REFERENCE)
    for L in DEPTHS[1:]:
        assert lower(growth(results, T, L)) > 0, L
        assert z_against(growth(results, T, L), growth(reference, T, L)) > Z, L
    for L in DEPTHS:
        assert z_against(rho_shift(results, T, L), rho_shift(reference, T, L)) > Z, L
        assert lower(np.array([r[L][T][0] for r in results])) > 0, L


@pytest.mark.parametrize("T", TIMES)
def test_the_coherent_end_makeup_does_not_grow(T):
    """The coherent end (branch L^-1), on each depth interval: the makeup falls from L0 to 16 (upper bound below 0),
    grows by less than MATERIAL from 16 to 64 (upper bound), and grows less than the rho = 0 end's on that interval (its
    upper bound below that end's lower)."""
    results, independent = sweep(Coherence.ALIGNED), sweep(Coherence.INDEPENDENT)
    mid, deep = DEPTHS[1:]

    def interval(r, L):
        return growth(r, T, L) - (growth(r, T, mid) if L == deep else 0)
    assert upper(interval(results, mid)) < 0
    assert upper(interval(results, deep)) < math.log(MATERIAL)
    for L in (mid, deep):
        assert upper(interval(results, L)) < lower(interval(independent, L)), L


@pytest.mark.parametrize("depth", DEPTHS)
def test_a_zero_init_last_map_writes_the_damped_sign_step(depth):
    """T = 1, batch 1, W_b = 0: no block feeds the stream gradient d back, so W_a does not move and every W_b gradient
    has the sign pattern sign(d) 1{a0 > 0}^T with one sign(d) for all blocks. The exact sign step would write -lr
    sign(d) (1{a0 > 0} . a1), parallel in every block; Adam's eps damps a moved entry ij by eps / (|g_ij| + eps), so
    each write is within that damping's bound of it (roundoff: 1e-12 of the bound's scale), a bound below 1e-6 of the
    write."""
    d, _ = end(Coherence.INDEPENDENT, zero=True)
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


# The P401 horizon oracle: the theorem's weak-branch setting on the engine-built model and `EngineOptimizer` (W_b
# rescaled to c / sqrt(n), c = a / L; W_b's groups at lr c STEP / n and eps eps_hat / n, W_a's at lr train_first / n),
# a linear loss of slope chi_t, the read normalized to RMS 1, against `horizon_rho` from the run's own constants.
WEAK, STEP, HORIZON, HORIZON_DEPTH = 1e-3, 0.5, 6, 4
HORIZON_WIDTHS, CONTROL_WIDTH, DAMPINGS = (512, 2048), 1024, (0.5, 1e-8)


def horizon(width, seed, chis, a=WEAK, eps_hat=0.5, etas=None, train_first=0.0, boost=None, random_signs=False):
    """(executed rho_t, reference rho_t) for t = 0..len(chis); ``etas``: per-step lr multipliers; ``boost``: (step,
    factor) on the last block's W_b lr at that step (an unequal schedule, which the reference does not model);
    ``random_signs``: each gradient entry's sign redrawn (the null; the reference does not model it)."""
    depth, etas = HORIZON_DEPTH, [1.0] * len(chis) if etas is None else etas
    model, opt, x = build(Coherence.ALIGNED, width, depth, seed)
    c = a / depth
    with torch.no_grad():
        for k, p in model.params.items():
            if k.startswith(W_B):
                p.mul_(c / width ** 0.5 / float(p.pow(2).mean().sqrt()))
        (out,) = [p for k, p in model.params.items() if k.startswith("out.")]
        out.div_(float(out.pow(2).mean().sqrt()) * width)
        s1 = float(torch.cat([p.reshape(-1) for k, p in model.params.items() if k.startswith(W_A)]).pow(2).mean().sqrt()
                   * width ** 0.5)
    for g in opt.param_groups:
        g["lr"], g["eps"] = (c * STEP / width, eps_hat / width) if g["name"].startswith(W_B) else (
            train_first / width, g["eps"])
    base = {g["name"]: g["lr"] for g in opt.param_groups}
    r = out.detach().reshape(-1).numpy() * width
    U, h0 = writes(model, x)
    s = float(h0.pow(2).mean().sqrt())
    got, want = [gram(U, h0)[0]], [0.0]
    for t, chi in enumerate(chis):
        for g in opt.param_groups:
            boosted = boost is not None and t == boost[0] and g["name"] == model.key(W_B, depth - 1)
            g["lr"] = base[g["name"]] * etas[t] * (boost[1] if boosted else 1)
        opt.zero_grad()
        (y,), _ = model(None, inputs={"x": x})
        (chi * y).sum().backward()
        if random_signs:
            draw = torch.Generator().manual_seed(stream_seed(seed, "signs", t))
            for q in model.parameters():
                if q.grad is not None:
                    q.grad.mul_(2 * torch.randint(0, 2, q.shape, generator=draw, dtype=q.dtype) - 1)
        opt.step()
        got.append(gram(*writes(model, x))[0])
        drift = horizon_drift(r, np.array(chis[:t + 1], float), [STEP * e for e in etas[:t + 1]], BETAS, s1, s,
                              eps_hat)
        want.append(float(horizon_rho((drift ** 2).mean(), s1, 1.0)))
    return np.array(got), np.array(want)


@functools.cache
def horizon_runs(width, eps_hat=0.5, chis=(1.0,) * HORIZON, etas=None, train_first=0.0, a=WEAK, boost=None,
                 seeds=SEEDS, random_signs=False):
    """seed -> (executed, reference) at the horizon depth; the random-sign null on its own seeds from NULL_REFERENCE."""
    first = NULL_REFERENCE if random_signs else 0
    return [horizon(width, seed, list(chis), a, eps_hat, list(etas) if etas else None, train_first, boost, random_signs)
            for seed in range(first, first + seeds)]


@pytest.mark.parametrize("eps_hat", DAMPINGS)
def test_rho_t_follows_the_horizon_reference(eps_hat):
    """P401: with W_a frozen, a small branch and one-signed slopes, the executed rho_t (multi-step, bias-corrected
    Adam) is the reference V_t / (H0 + V_t) within Z seed standard errors at every t <= HORIZON at the larger width,
    damped and sign-like; the rms gap falls from the smaller width to the larger."""
    gaps = {w: np.array([got - want for got, want in horizon_runs(w, eps_hat)])[:, 1:] for w in HORIZON_WIDTHS}
    for t in range(HORIZON):
        assert lower(gaps[HORIZON_WIDTHS[-1]][:, t]) < 0 < upper(gaps[HORIZON_WIDTHS[-1]][:, t]), t
    rms = [math.sqrt((g ** 2).mean()) for g in gaps.values()]
    assert rms[1] < rms[0]


def contrasts(runs, t, s=0):
    """Per seed executed rho_t - rho_s, required finite."""
    out = np.array([got[t] - got[s] for got, _ in runs])
    assert np.isfinite(out).all()
    return out


def returned(t, **schedule) -> tuple[float, np.ndarray]:
    """At CONTROL_WIDTH under ``schedule``: the margin, Z per-seed standard deviations of rho_t - rho_0 in the
    random-sign null (a spread, its mean shift unused; its steps are smaller, Adam averaging the redrawn signs),
    required below the mean first-step rise (the control has power); and the executed rho_t - rho_0 per seed. The
    executed band is Z standard errors, so the margin is sqrt(SEEDS) times its half-width at equal spread."""
    margin = Z * contrasts(horizon_runs(CONTROL_WIDTH, random_signs=True, **schedule), t).std(ddof=1)
    runs = horizon_runs(CONTROL_WIDTH, **schedule)
    assert margin < contrasts(runs, 1).mean()
    return margin, contrasts(runs, t)


def back_at_init(t, **schedule) -> tuple[bool, bool]:
    """(the band of rho_t - rho_0 lies within +-margin of `returned`, it lies above the margin)."""
    margin, moved = returned(t, **schedule)
    return -margin < lower(moved) and upper(moved) < margin, lower(moved) > margin


def test_an_adam_cancelling_pair_returns_rho_to_init():
    """Negative control for the floor rho_t >= rho_1: slopes +1, -1 with lr_2 = lr_1 (1 + beta1) / (1 - beta1) cancel
    Adam's two steps, so rho_2 falls below rho_1 (paired, the band strictly below 0) and is back at rho_0 (equivalence
    within the null's margin); the shared lr leaves rho_2 above its margin."""
    cancel = {"chis": (1.0, -1.0), "etas": (1.0, (1 + BETAS[0]) / (1 - BETAS[0]))}
    assert upper(contrasts(horizon_runs(CONTROL_WIDTH, **cancel), 2, 1)) < 0
    assert back_at_init(2, **cancel) == (True, False)
    assert back_at_init(2, chis=(1.0, -1.0)) == (False, True)


def test_a_planted_non_return_is_not_called_back_at_init():
    """The equivalence can fail: the pair with lr_2 at half its cancelling value leaves part of the first step's drift;
    the mean rho_2 - rho_0 is past the null's margin, so the band is not within it."""
    half = {"chis": (1.0, -1.0), "etas": (1.0, (1 + BETAS[0]) / (1 - BETAS[0]) / 2)}
    margin, moved = returned(2, **half)
    assert moved.mean() > margin
    assert not back_at_init(2, **half)[0]


def test_the_all_horizon_cancellation_returns_rho_to_init_only_at_its_horizon():
    """Negative control: slopes +1 then -k* (k* the sign-limit root at H = 4, constant lr, sign-like damping): rho_4
    falls below rho_1 (paired, strictly) and is back at rho_0 (within the null's margin); at H = 2, 3 it is above."""
    schedule = {"eps_hat": DAMPINGS[1], "chis": (1.0,) + (-cancelling_slope(BETAS, 4),) * 3}
    assert upper(contrasts(horizon_runs(CONTROL_WIDTH, **schedule), 4, 1)) < 0
    assert [back_at_init(t, **schedule) for t in (2, 3, 4)] == [(False, True), (False, True), (True, False)]


def test_an_unequal_schedule_breaks_monotone_rho():
    """Negative control: one-signed slopes, but step two's last W_b lr x 200: rho_2 < rho_1; on the shared schedule
    rho_2 > rho_1. The fall (about 0.01) is small against the seed spread, so this control runs at the larger width
    with twice the seeds (z about 5 at 10 seeds there, 2 at the control width)."""
    boosted = horizon_runs(HORIZON_WIDTHS[-1], chis=(1.0, 1.0), boost=(1, 200.0), seeds=2 * SEEDS)
    assert upper(np.array([got[2] - got[1] for got, _ in boosted])) < 0
    assert lower(np.array([got[2] - got[1] for got, _ in horizon_runs(HORIZON_WIDTHS[-1])])) > 0


def test_a_strong_branch_with_a_trained_first_map_leaves_the_reference():
    """Negative control for the weak-branch premise: a = 2 with W_a trained at STEP puts some t <= HORIZON's gap band
    strictly on one side of 0, where the weak branch at the same width (CONTROL_WIDTH) keeps every band around 0."""
    def bands(**changes):
        gaps = np.array([got - want for got, want in horizon_runs(CONTROL_WIDTH, **changes)])[:, 1:]
        assert np.isfinite(gaps).all()
        return [(lower(gaps[:, t]), upper(gaps[:, t])) for t in range(HORIZON)]
    assert all(low < 0 < high for low, high in bands())
    assert any(low > 0 or high < 0 for low, high in bands(a=2.0, train_first=STEP))
