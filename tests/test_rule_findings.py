"""Round-2 decisions on three round-1 formalization findings, each recorded with a small numeric check.

1. softmax_derivative (rules.delta / rules.backward softmax, exponent v - keys in every regime): not a rule
   error. For any scores, sum_k dS_k^2 <= (max_k p_k)^2 sum_k v_k^2 and >= (min_k p_k)^2 sum_k (v_k - vbar)^2,
   so a bounded score range (|s_k - s_j| <= 2M) gives the -keys exponent with constants e^{+-4M}. The rule
   assumes spread attention; sharp attention needs a score range growing like log K, which exponents do not
   see (scores stay "O(1)" in exponent), and then the derivative is O(v), not O(v / K).
2. contract backward at init (value_independence beta < 1): a stated assumption. The beta model is right
   for repeated content (keys equal for repeated tokens, so dS repeats with them); a common part constant
   over the keys is annihilated exactly by the softmax's zero row sums (the rule over-estimates by
   T^((1 - beta)/2)); keys and values computed from the same input add a T-independent term of relative
   size n^-1/2 (n = their fan-in), which the init reading misses (already measured in
   test_conformance.test_attention_sequence_gradients).
3. rms_norm_backward (the rule reads the bound mean(u^2)/(ms + eps)): exact in exponent. The deficit is the
   radial fraction cos^2(u, x): ~1/n for a gradient independent of x's direction (init), and a constant
   below 1 in training (docs: measured), never dominant in exponent, because the tangential part is the
   gradient that trains everything before the norm.
- positions sum and batch noise: mean-loss step noise is one use's sigma / sqrt(P_eff); `sde.py`'s B^-1/2 is this
  when the noise count per token is fixed (stated).
- positions vs batch: positions grown with B count the SDE's B^1/2 twice (stated per token); SGD's +1/2 is sum-loss noise.
- batch/token eps vs Complete(d)P: sqrt(v) ~ B^-1/2 with no D factor; their sqrt(D / B) is an underived table entry.
CPU, float64, fixed seeds.
"""
from tensor_engine.primitives.softmax import causal_softmax
from tensor_engine.primitives.attend import attend

import math

import numpy as np
import torch

from tensor_engine import ADAM, SGD, EngineOptimizer, Graph, Mono, TrainingScale, derive_for, parameterize, torch_ops
from tensor_engine.calculus import Elementwise
from tensor_engine.model_zoo.models import attention_block, mlp
from tensor_engine.sde import schedule
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tests import references as ref

DT = torch.float64


def _slope(xs, ys) -> float:
    return float(np.polyfit(np.log(xs), np.log(ys), 1)[0])


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


# ----- 1. softmax derivative ------------------------------------------------------------------------------------

def _softmax_vjp(s: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Backward map of causal_softmax for one batch of rows (torch autograd), (T, T) -> (T, T)."""
    s = s.clone().view(1, *s.shape).requires_grad_(True)
    (ds,) = torch.autograd.grad(causal_softmax(s), s, v.view(1, *v.shape))
    return ds[0]


def test_softmax_derivative_bounded_by_largest_weight_for_any_scores():
    """sum dS^2 <= (max p)^2 sum v^2 and >= (min p)^2 sum (v - mean v)^2 over each row's unmasked keys, for
    scores of any size (including sharp rows): the stronger, provable form of softmax_derivative."""
    T = 48
    mask = torch.ones(T, T, dtype=torch.bool).tril()
    for seed, scale in enumerate([0.0, 1.0, 3.0, 10.0]):
        g = _gen(seed)
        s = torch.randn(T, T, generator=g, dtype=DT) * scale
        v = torch.randn(T, T, generator=g, dtype=DT) * mask
        ds = _softmax_vjp(s, v)
        p = causal_softmax(s.view(1, T, T))[0]
        count = mask.sum(1)
        total = ds.pow(2).sum(1)
        p_max = p.max(1).values
        p_min = p.masked_fill(~mask, math.inf).min(1).values
        centred = (v - v.sum(1, keepdim=True) / count[:, None]) * mask
        assert bool((total <= p_max ** 2 * v.pow(2).sum(1) * (1 + 1e-12)).all())
        assert bool((total >= p_min ** 2 * centred.pow(2).sum(1) * (1 - 1e-12)).all())
        assert float(ds[~mask].abs().sum()) == 0.0   # masked keys get no gradient


def test_softmax_derivative_scale_is_inverse_keys_for_bounded_scores():
    """Scores bounded in [-M, M] (any v): RMS(J v) / RMS(v) ~ K^-1 (rule: v - keys), within e^{2M}."""
    Ks, M = [64, 256, 1024, 4096], 1.0
    for v_kind in ("random", "top"):
        ys = []
        for K in Ks:
            g = _gen(K)
            s = (torch.rand(K, generator=g, dtype=DT) * 2 - 1) * M
            p = torch.softmax(s, 0)
            v = torch.randn(K, generator=g, dtype=DT) if v_kind == "random" else (p == p.max()).to(DT)
            jv = p * (v - (p * v).sum())
            ys.append(float(jv.pow(2).mean().sqrt() / v.pow(2).mean().sqrt()))
        assert abs(_slope(Ks, ys) + 1) < 0.05, (v_kind, _slope(Ks, ys))
        assert all(math.exp(-4 * M) / 2 <= y * K <= math.exp(2 * M) for y, K in zip(ys, Ks)), ys


def test_sharp_attention_breaks_inverse_keys():
    """A score range growing like log K (one key boosted by log K: p_top = Theta(1)) is what makes the derivative
    O(v) for v on the top key: slope ~ 0 instead of -1. Exponents of the scores cannot see this (log K = K^0)."""
    Ks = [64, 256, 1024, 4096]
    ys = []
    for K in Ks:
        s = torch.zeros(K, dtype=DT)
        s[0] = math.log(K)
        p = torch.softmax(s, 0)
        v = torch.zeros(K, dtype=DT)
        v[0] = 1.0
        jv = p * (v - (p * v).sum())
        ys.append(float(jv.pow(2).mean().sqrt() / v.pow(2).mean().sqrt()))
    assert abs(_slope(Ks, ys)) < 0.05


# ----- 2. contract backward at init -----------------------------------------------------------------------------

def _uniform_ds(g: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Score gradient at constant scores (uniform causal attention) for output gradient g, values v."""
    T, D = v.shape
    s = torch.zeros(1, T, T, dtype=DT, requires_grad=True)
    out = attend(causal_softmax(s), v.view(1, T, D))
    (ds,) = torch.autograd.grad(out, s, g.view(1, T, D))
    return ds[0]


def test_common_part_constant_over_keys_is_annihilated():
    """softmax rows sum to 0, so a key part m shared by all keys contributes exactly 0 to da_q = sum_k dS_qk b_k:
    keys b_k = m + xi_k give the same da as xi_k alone (the rule's beta < 1 init term over-estimates this case)."""
    T, D = 64, 16
    g = _gen(0)
    grad, v, xi = (torch.randn(T, D, generator=g, dtype=DT) for _ in range(3))
    m = 5 * torch.randn(D, generator=g, dtype=DT)
    ds = _uniform_ds(grad, v)
    assert torch.allclose(ds @ (m + xi), ds @ xi, rtol=0, atol=1e-11)


def _da_ratio(T: int, beta: float, shared: bool, seed: int, D: int = 32) -> float:
    """RMS(da) / (RMS(dP) RMS(b)) over mid rows, tokens uniform over T^beta types (repeated content)."""
    g = _gen(seed)
    V = round(T ** beta)
    tok = torch.randint(0, V, (T,), generator=g)
    x = torch.randn(V, D, generator=g, dtype=DT)[tok]
    xv = x if shared else torch.randn(V, D, generator=g, dtype=DT)[tok]
    wk, wv = (torch.randn(D, D, generator=g, dtype=DT) / D ** 0.5 for _ in range(2))
    b, v = x @ wk, xv @ wv
    grad = torch.randn(T, D, generator=g, dtype=DT)
    da = _uniform_ds(grad, v) @ b
    mask = torch.ones(T, T, dtype=torch.bool).tril()
    mid = slice(T // 4, 3 * T // 4)
    rms = lambda t: float(t.pow(2).mean().sqrt())   # noqa: E731
    return rms(da[mid]) / rms((grad @ v.T)[mask]) / rms(b)


def test_repeated_content_matches_beta_model():
    """Repeated tokens (K_eff = T^beta) with keys and values from separate tables: da ~ T^-beta/2 relative
    (rule's init reading, beta = 1/2: slope -1/4; independent positions would give -1/2)."""
    Ts = [64, 256, 1024]
    slopes = [_slope(Ts, [_da_ratio(T, 0.5, False, seed) for T in Ts]) for seed in range(2)]
    assert abs(np.mean(slopes) + 0.25) < 0.08, slopes


def test_shared_input_adds_a_term_the_init_reading_misses():
    """Keys and values from the same input (real attention), independent positions (beta = 1): the key-value
    correlation through the input gives da a T-independent part of relative size n^-1/2, so at T >> n the slope
    is well above the rule's -1/2 (it tends to 0)."""
    Ts = [256, 1024]
    slope = np.mean([_slope(Ts, [_da_ratio(T, 1.0, True, seed) for T in Ts]) for seed in range(2)])
    assert slope > -0.3, slope


# ----- 3. norm backward: radial fraction ------------------------------------------------------------------------

def _exact_over_bound(u: torch.Tensor, x: torch.Tensor, eps: float = 1e-12) -> float:
    """rms_norm_backward's exact mean(dx^2) over the rule's bound mean(u^2) / (ms + eps), summed over rows."""
    n = x.shape[-1]
    ms = x.pow(2).mean(-1) + eps
    bound = u.pow(2).mean(-1) / ms
    exact = bound - (u * x).sum(-1) ** 2 * (2 - (ms - eps) / ms) / (n ** 2 * ms ** 2)
    return float(exact.sum() / bound.sum())


def test_norm_backward_exact_formula_is_autograd():
    g = _gen(0)
    x = torch.randn(8, 40, generator=g, dtype=DT).requires_grad_(True)
    u = torch.randn(8, 40, generator=g, dtype=DT)
    u = u + 3 * x.detach()                              # a large radial part, so the deficit is visible
    (dx,) = torch.autograd.grad(torch_ops.norm(x, (-1,)), x, u)
    ms = x.detach().pow(2).mean(-1) + 1e-12
    assert abs(float(dx.pow(2).mean(-1).sum() / (u.pow(2).mean(-1) / ms).sum()) - _exact_over_bound(u, x.detach())) < 1e-12


def test_random_gradient_radial_fraction_is_inverse_width():
    """A gradient independent of x's direction (init): 1 - exact/bound = cos^2(u, x) ~ 1/n, so the bound the rule
    reads is exact in exponent."""
    ns = [32, 128, 512, 2048]
    fr = []
    for n in ns:
        g = _gen(n)
        x, u = torch.randn(256, n, generator=g, dtype=DT), torch.randn(256, n, generator=g, dtype=DT)
        fr.append(1 - _exact_over_bound(u, x))
    assert abs(_slope(ns, fr) + 1) < 0.1, fr


def test_radial_part_lowers_by_a_constant_only():
    """u = t + lambda x with a tangential part t of comparable size: the ratio is the tangential share
    |t|^2 / |u|^2, a width-independent constant; it is only small when the tangential part (the gradient that
    reaches everything before the norm) is lower order."""
    for n in (64, 1024):
        g = _gen(n)
        x = torch.randn(64, n, generator=g, dtype=DT)
        t = torch.randn(64, n, generator=g, dtype=DT)
        t = t - (t * x).sum(-1, keepdim=True) / x.pow(2).sum(-1, keepdim=True) * x   # exactly tangential
        u = t + 1.0 * x
        assert abs(_exact_over_bound(u, x) - 0.5) < 0.05


# ----- positions sum and batch noise --------------------------------------------------------------------------------

_MLP = mlp(biases=False)
_MLP_D = derive_for(_MLP, ADAM)
_MLP_RULES = parameterize(_MLP_D, ADAM, training=TrainingScale.weak_force())
_MLP_BASE = {"in": 8, "hidden": 32, "out": 16}


def _mlp_model(batch: float = 1, tokens: float = 1) -> GraphModel:
    torch.manual_seed(0)
    shape = Shape(_MLP_BASE, {"width": 1, "batch": batch, "tokens": tokens}, {})
    return GraphModel(_MLP, _MLP_D, _MLP_RULES, shape).to(DT)


def _noise_targets(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    return torch.randn(*x.shape[:-1], _MLP_BASE["out"], generator=gen, dtype=DT)


def _mean_loss(model: GraphModel, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    (y,), _ = model(None, inputs={"x": x})
    return ((y - t) ** 2).sum(-1).mean()


def _per_draw_grads(model: GraphModel, x: torch.Tensor, t: torch.Tensor) -> dict[str, torch.Tensor]:
    params = {name: p.detach() for name, p in model.named_parameters()}

    def loss(p, xs, ts):
        (y,), _ = torch.func.functional_call(model, p, (None,), {"inputs": {"x": xs}})
        return ((y - ts) ** 2).sum(-1).mean()

    return torch.func.vmap(torch.func.grad(loss), in_dims=(None, 0, 0))(params, x, t)


def _gradient_noise(B: int, P: int, r: int, draws: int, seed: int) -> dict[str, float]:
    """RMS over entries of the across-draw std of the mean-loss gradient; each draw is B sequences of P positions
    holding P / r distinct inputs repeated r times (targets too), so the noise count is B P / r."""
    gen = _gen(seed)
    x = torch.randn(draws, B, P // r, _MLP_BASE["in"], generator=gen, dtype=DT)
    t = _noise_targets(x, gen)
    grads = _per_draw_grads(_mlp_model(), x.repeat_interleave(r, 2), t.repeat_interleave(r, 2))
    return {name: float(g.var(0).mean().sqrt()) for name, g in grads.items()}


def test_mean_loss_gradient_noise_is_one_use_over_sqrt_p_eff():
    """w = P_eff gamma^2 / S_qq (claim `positions_sign_action`) under a mean-reduced loss, for iid and exactly
    repeated positions only: the step's gradient noise is one use's sigma / sqrt(P_eff), however P_eff splits into
    sequences and positions; averaging over all K = B P uses instead is off by sqrt(r)."""
    single = _gradient_noise(1, 1, 1, draws=8000, seed=0)
    for B, P, r in ((1, 8, 1), (4, 8, 1), (1, 8, 4), (4, 8, 4), (2, 16, 2)):
        noise = _gradient_noise(B, P, r, draws=2000, seed=1)
        for name, std in noise.items():
            assert abs(std * math.sqrt(B * P / r) / single[name] - 1) < 0.05, (B, P, r, name)
            if r == 4:
                assert abs(std * math.sqrt(B * P) / single[name] - 1) > 0.5, (B, P, r, name)


def test_engine_eps_is_one_use_gradient_times_batch_noise():
    """eps = one position's gradient (rules.param_activation) x B^-1/2: the positions axis adds no sum factor (the
    readout's eps has none; W_in's sqrt(positions) is the readout's sign-diluted trained size), and the condition
    under which B^-1/2 is sigma / sqrt(P_eff) is stated."""
    graph = Graph(positions=Mono.of(positions=1))
    h = graph.input("x", graph.dim("in"))
    h = graph.act(graph.linear(h, graph.dim("hidden", width=1), "W_in"), "relu", name="h0")
    graph.loss(graph.linear(h, graph.dim("out"), "W_out"))
    derivation = derive_for(graph, ADAM)
    rules = parameterize(derivation, ADAM, training=TrainingScale.weak_force())
    readout = derivation.params["W_out"]
    assert readout.grad == Mono()
    assert rules["W_out"].eps == Mono.of(batch="-1/2")
    assert readout.mu.value({"width": 64, "positions": 4}) == 2 * readout.mu.value({"width": 64, "positions": 1})
    assert derivation.params["W_in"].grad == readout.mu
    assert rules["W_in"].eps == readout.mu + Mono.of(batch="-1/2")
    assert any("noise count per token" in a.statement for a in rules["W_out"].assumes)


def _positions_graph(positions: Mono = Mono.of(positions=1)) -> Graph:
    graph = Graph(positions=positions)
    n = graph.dim("hidden", width=1)
    h = graph.input("x", graph.dim("in"))
    h = graph.act(graph.linear(h, n, "W_in"), "relu", name="h0")
    h = graph.act(graph.linear(h, n, "W_h1"), "relu", name="h1")
    graph.loss(graph.linear(h, graph.dim("out"), "W_out"))
    return graph


_POS = _positions_graph()
_POS_D = derive_for(_POS, ADAM)
_POS_RULES = parameterize(_POS_D, ADAM, training=TrainingScale.weak_force())


def test_parameterize_composes_sign_coherence_and_sde_factors():
    """Documents the unguarded composition the sde assumption forbids: parameterize's lr is the sign-coherence lr
    (positions) times the SDE factor, so on a ray with positions grown with B both carry B^1/2. Held positions
    (ratio 1) leave every coefficient of every group equal to the graph without the axis: the SDE's sqrt(B) / n alone."""
    width = parameterize(_POS_D, ADAM)
    sde_lr = schedule(Elementwise(), TrainingScale.weak_force()).lr
    assert sde_lr == Mono.of(batch="1/2", tokens="-1/2")
    for name, rule in _POS_RULES.items():
        assert rule.lr == width[name].lr + sde_lr, name
    held_ray = {"batch": 1, "width": 2}
    assert _POS_RULES["W_out"].lr.at(held_ray) == (sde_lr + Mono.of(width=-1)).at(held_ray)
    assert any("must be per token" in a.statement for a in _POS_RULES["W_out"].assumes)
    plain = parameterize(derive_for(_positions_graph(Mono()), ADAM), ADAM, training=TrainingScale.weak_force())
    coefficients = ("multiplier", "init_std", "lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2")
    for p in (1 / 16, 4):
        for name, rule in _POS_RULES.items():
            for c in coefficients:
                held = getattr(rule, c).value({"width": 1, "positions": 1, "batch": p, "tokens": 1})
                assert held == getattr(plain[name], c).value({"width": 1, "batch": p, "tokens": 1}), (name, c)


_POS_BASE = {"in": 8, "hidden": 32, "out": 4}
_POS_B0 = 256


def _sde_displacement(T: int, positions_grow: bool, seed: int, base_steps: int = 8) -> float:
    """Mean-square output change on fixed probes after D = base_steps * 256 tokens of EngineOptimizer Adam on
    pure-noise targets (noise-dominated), one sequence of T positions per step, the engine's lr / betas at
    batch = T / 256 and positions = batch (grown) or 1 (held, the per-token reading); T = 256 is both base points."""
    p = T / _POS_B0
    torch.manual_seed(0)
    shape = Shape(_POS_BASE, {"width": 1, "positions": p if positions_grow else 1, "batch": p, "tokens": 1}, {})
    model = GraphModel(_POS, _POS_D, _POS_RULES, shape).to(DT)
    opt = EngineOptimizer(param_groups(model, 2e-3, 1e-12, optimizer=ADAM, base_betas=(0.9, 0.98)), momentum=None)
    gen = _gen(seed)
    probe = torch.randn(1, 256, _POS_BASE["in"], generator=_gen(99), dtype=DT)
    with torch.no_grad():
        (before,), _ = model(None, inputs={"x": probe})
    for _ in range(base_steps * _POS_B0 // T):
        x = torch.randn(1, T, _POS_BASE["in"], generator=gen, dtype=DT)
        t = 100 * torch.randn(1, T, _POS_BASE["out"], generator=gen, dtype=DT)
        opt.zero_grad()
        (y,), _ = model(None, inputs={"x": x})
        ((y - t) ** 2).sum(-1).mean().backward()
        opt.step()
    with torch.no_grad():
        (after,), _ = model(None, inputs={"x": probe})
    return float((after - before).pow(2).mean())


def test_sde_batch_factor_alone_keeps_the_trajectory():
    """T = 16 vs 256 tokens per step at fixed D, lr / betas from the shipped rules, log2 RMS change over 8 seeds:
    positions held (lr ~ sqrt(B)) predicts shift 0, positions grown with B (lr ~ B on W_h1, W_out: 1/4 at T = 16)
    predicts ~ -2 bits. Bands from the null, an independent 8-seed base set against the first: held within it,
    grown below -1 (midpoint of the predictions)."""
    def bits(T, grow, seeds):
        return 0.5 * math.log2(np.mean([_sde_displacement(T, grow, s) for s in seeds]))

    seeds = range(1, 9)
    base = bits(256, False, seeds)
    null = bits(256, False, range(101, 109)) - base
    held, grown = bits(16, False, seeds) - base, bits(16, True, seeds) - base
    assert abs(null) < 0.5 and abs(held) < 0.5, (null, held)
    assert grown < -1, grown


_ATT = attention_block()
_ATT_D = derive_for(_ATT, SGD)
_ATT_RULES = parameterize(_ATT_D, SGD)


def _sgd_attention_step(T: int, seed: int, reduction: str) -> float:
    """RMS attention-output change (queries >= T/2) after one EngineOptimizer SGD step of W_q alone at its derived
    lr on the executed `attention_block`, random targets (the step's gradient is all noise)."""
    torch.manual_seed(seed)
    base = {"vocab": 64, "d_model": 16, "heads": 2, "head_dim": 8}
    model = GraphModel(_ATT, _ATT_D, _ATT_RULES, Shape(base, {"seq": T / 16, "width": 1}, {})).double()
    opt = EngineOptimizer([g for g in param_groups(model, 1e-2, optimizer=SGD) if g["name"].startswith("W_q")])
    tokens, targets = torch.randint(0, 64, (1, T)), torch.randint(0, 64, (1, T))
    (y,), before = model(tokens, record=True)
    torch.nn.functional.cross_entropy(y.reshape(-1, 64), targets.reshape(-1), reduction=reduction).backward()
    opt.step()
    with torch.no_grad():
        _, after = model(tokens, record=True)
    return float((after["attn"][0] - before["attn"][0])[:, T // 2:].pow(2).mean().sqrt())


def test_sgd_first_step_position_sum_is_the_step_noise():
    """Item 3's SGD +1/2 (output change vs T at the derived seq^0 lr) is its sum-reduced loss: under the engine's
    mean-reduced convention the same step falls like T^-1/2, the step's noise sigma sqrt(fan_in / P) over P = T
    incoherent positions (T > fan_in), which `sde.py` carries as B^-1/2; no SGD lr factor along positions is missing."""
    Ts = [64, 256, 1024]
    mean = [np.mean([_sgd_attention_step(T, T + s, "mean") for s in range(3)]) for T in Ts]
    total = [np.mean([_sgd_attention_step(T, T + s, "sum") for s in range(3)]) for T in Ts]
    assert abs(_slope(Ts, mean) + 0.5) < 0.1, _slope(Ts, mean)
    assert abs(_slope(Ts, total) - 0.5) < 0.1, _slope(Ts, total)


# ----- batch/token eps vs Complete(d)P -------------------------------------------------------------------------------

def test_engine_eps_is_root_v_in_both_regimes():
    """eps follows the root second moment b: sigma B^-1/2 noise-dominated, |A| (no B or D) signal-dominated;
    Complete(d)P's sqrt(D / B) differs by exactly D^1/2."""
    ranges = (("batch", 16, 64), ("tokens", 4096, 16384))
    noisy = schedule(Elementwise(), TrainingScale.weak_force())
    signal = schedule(Elementwise(), TrainingScale(axis_ranges=ranges, mean_noise_ratio=100))
    assert noisy.eps == Mono.of(batch="-1/2")
    assert signal.eps == Mono()
    assert ref.COMPLETE_D_P_SCHEDULE["eps"] - noisy.eps == Mono.of(tokens="1/2")


def _root_v_over_one_use(batch: int, tokens: int, seed: int, base_batch: int = 8,
                         base_steps: int = 64) -> dict[str, float]:
    """log2(sqrt(v_hat) / sigma_1) per parameter after EngineOptimizer Adam with the engine's rules at these
    batch / tokens ratios, on pure-noise targets; sigma_1 is the one-sample gradient RMS at the final state."""
    model = _mlp_model(batch, tokens)
    gen = _gen(seed)
    opt = EngineOptimizer(param_groups(model, 3e-3, 1e-12, optimizer=ADAM), momentum=None)
    for _ in range(base_steps * tokens // batch):
        x = torch.randn(base_batch * batch, 1, _MLP_BASE["in"], generator=gen, dtype=DT)
        opt.zero_grad()
        _mean_loss(model, x, _noise_targets(x, gen)).backward()
        opt.step()
    x = torch.randn(512, 1, 1, _MLP_BASE["in"], generator=gen, dtype=DT)
    one = _per_draw_grads(model, x, _noise_targets(x, gen))
    out = {}
    for name, p in model.named_parameters():
        state = opt.state[p]
        v_hat = state["v"] / (1 - state["v_beta_product"])
        out[name] = 0.5 * math.log2(float(v_hat.mean() / one[name].pow(2).mean()))
    return out


def test_adam_root_v_scales_with_batch_not_tokens():
    """sqrt(v) per batch doubling: -1/2 (engine); per token doubling: 0 (engine) vs +1/2 (Complete(d)P's eps read
    with its own 'eps matches the gradient scale'). Mean shifts over 3 seeds (the null pairs the same seeds) are read
    by the nearer prediction, threshold 1/4. Caveats: noise dominance holds by construction (pure-noise targets), not
    by measurement, and the residual signal pulls the batch shift toward 0; sigma_1 removes the trained state's drift
    (raw sqrt(v) falls with D, opposite to Complete(d)P)."""
    seeds = (1, 2, 3)
    cells = {cell: [_root_v_over_one_use(*cell, seed) for seed in seeds] for cell in ((1, 1), (2, 1), (1, 2), (2, 2))}
    null = [_root_v_over_one_use(1, 1, seed + 10) for seed in seeds]

    def shift(a, b, name):
        return float(np.mean([y[name] - x[name] for x, y in zip(a, b)]))

    for name in cells[1, 1][0]:
        assert abs(shift(cells[1, 1], null, name)) < 0.25, name
        assert abs(shift(cells[1, 1], cells[2, 1], name) + 0.5) < 0.25, name
        assert abs(shift(cells[1, 2], cells[2, 2], name) + 0.5) < 0.25, name
        assert abs(shift(cells[1, 1], cells[1, 2], name)) < 0.25, name
        assert abs(shift(cells[2, 1], cells[2, 2], name)) < 0.25, name
