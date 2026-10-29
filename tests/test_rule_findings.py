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
6. parameter gradients summing over positions: under the mean-reduced loss the step's gradient noise is one use's
   sigma / sqrt(P_eff) (exact), which `sde.py`'s B^-1/2 reads correctly when P_eff / B is fixed (now stated).
7. Complete(d)P's eps ~ sqrt(D / B): a paper error; sqrt(v) ~ B^-1/2 has no D factor (measured on the shipped path).
CPU, float64, fixed seeds.
"""
from tensor_engine.primitives.softmax import causal_softmax
from tensor_engine.primitives.attend import attend

import math

import numpy as np
import torch

from tensor_engine import ADAM, EngineOptimizer, Graph, Mono, TrainingScale, derive_for, parameterize, torch_ops
from tensor_engine.calculus import Elementwise
from tensor_engine.model_zoo.models import mlp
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


# ----- 6. parameter gradients summing over positions vs the batch axis ---------------------------------------------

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


def _gradient_noise(B: int, P: int, r: int, seed: int, draws: int = 400) -> dict[str, float]:
    """RMS over entries of the across-draw std of the mean-loss gradient, for B sequences of P positions holding
    P / r distinct inputs each repeated r times (targets too), so P_eff = B P / r."""
    model = _mlp_model()
    gen = _gen(seed)
    grads = []
    for _ in range(draws):
        x = torch.randn(B, P // r, _MLP_BASE["in"], generator=gen, dtype=DT).repeat_interleave(r, 1)
        t = _noise_targets(x[:, ::r], gen).repeat_interleave(r, 1)
        model.zero_grad()
        _mean_loss(model, x, t).backward()
        grads.append({name: p.grad.clone() for name, p in model.named_parameters()})
    return {name: float(torch.stack([g[name] for g in grads]).var(0).mean().sqrt()) for name in grads[0]}


def test_mean_loss_gradient_noise_is_one_use_over_sqrt_p_eff():
    """Claim `positions_sign_action`'s w = P_eff gamma^2 / S_qq through the shipped mean-reduced loss: the step's
    gradient noise is one use's sigma / sqrt(P_eff), however P_eff splits into sequences and positions. r-fold
    repeats (P_eff = B P / r) tell it from averaging over all K = B P uses, which is off by sqrt(r)."""
    single = _gradient_noise(1, 1, 1, seed=0)
    for B, P, r in ((1, 8, 1), (4, 8, 1), (1, 8, 4), (4, 8, 4), (2, 16, 2)):
        noise = _gradient_noise(B, P, r, seed=1)
        for name, std in noise.items():
            assert abs(std * math.sqrt(B * P / r) / single[name] - 1) < 0.1, (B, P, r, name)
            if r == 4:
                assert abs(std * math.sqrt(B * P) / single[name] - 1) > 0.5, (B, P, r, name)


def test_engine_eps_reads_the_step_noise_as_batch_with_p_eff_proportional():
    """The engine's eps is one position's gradient (rules.param_activation) times the SDE's B^-1/2; the positions
    axis adds no sum factor (the readout's eps has none; an earlier layer's sqrt(positions) is the readout's
    sign-diluted trained size). With the identity above this is sigma / sqrt(P_eff) exactly when P_eff / B is fixed,
    which the two-moment dominance assumption states."""
    graph = Graph(positions=Mono.of(positions=1))
    h = graph.input("x", graph.dim("in"))
    h = graph.act(graph.linear(h, graph.dim("hidden", width=1), "W_in"), "relu", name="h0")
    graph.loss(graph.linear(h, graph.dim("out"), "W_out"))
    derivation = derive_for(graph, ADAM)
    rules = parameterize(derivation, ADAM, training=TrainingScale.weak_force())
    assert rules["W_out"].eps == Mono.of(batch="-1/2")
    readout = derivation.params["W_out"]
    assert readout.grad == Mono()
    assert readout.mu.value({"width": 64, "positions": 4}) == 2 * readout.mu.value({"width": 64, "positions": 1})
    assert derivation.params["W_in"].grad == readout.mu
    assert rules["W_in"].eps == readout.mu + Mono.of(batch="-1/2")
    assert "P_eff / B is fixed" in rules["W_out"].assumes[1].statement


# ----- 7. batch/token eps against Complete(d)P ---------------------------------------------------------------------

def test_complete_d_p_eps_holds_eps_times_lr_where_the_engine_tracks_sqrt_v():
    """Complete(d)P's eps factor is its lr factor inverted (Malladi's eps * eta, held across the token change too);
    the engine's eps is the root second moment b: B^-1/2 noise-dominated, |A| (B-independent) signal-dominated."""
    noisy = schedule(Elementwise(), TrainingScale.weak_force())
    signal = schedule(Elementwise(), TrainingScale(axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)),
                                                   mean_noise_ratio=1))
    assert ref.COMPLETE_D_P_SCHEDULE["eps"] + ref.COMPLETE_D_P_SCHEDULE["lr"] == Mono()
    assert noisy.eps == Mono.of(batch="-1/2")
    assert signal.eps == Mono()
    assert ref.COMPLETE_D_P_SCHEDULE["eps"] - noisy.eps == Mono.of(tokens="1/2")


def _root_v_over_one_use(batch: int, tokens: int, seed: int, base_batch: int = 8,
                         base_steps: int = 64) -> dict[str, float]:
    """log2(sqrt(v_hat) / sigma_1) per parameter after training on the shipped path (EngineOptimizer Adam with the
    engine's rules at these batch / tokens ratios) on pure-noise targets (noise-dominated); sigma_1 is the
    one-sample gradient RMS at the final state, so the state reached does not enter."""
    model = _mlp_model(batch, tokens)
    gen = _gen(seed)
    opt = EngineOptimizer(param_groups(model, 3e-3, 1e-12, optimizer=ADAM), momentum=None)
    for _ in range(base_steps * tokens // batch):
        x = torch.randn(base_batch * batch, 1, _MLP_BASE["in"], generator=gen, dtype=DT)
        opt.zero_grad()
        _mean_loss(model, x, _noise_targets(x, gen)).backward()
        opt.step()
    params = {name: p.detach() for name, p in model.named_parameters()}

    def one_sample_loss(p, x, t):
        (y,), _ = torch.func.functional_call(model, p, (None,), {"inputs": {"x": x}})
        return ((y - t) ** 2).sum()

    x = torch.randn(512, 1, 1, _MLP_BASE["in"], generator=gen, dtype=DT)
    one = torch.func.vmap(torch.func.grad(one_sample_loss), in_dims=(None, 0, 0))(params, x, _noise_targets(x, gen))
    out = {}
    for name, p in model.named_parameters():
        state = opt.state[p]
        v_hat = state["v"] / (1 - state["v_beta_product"])
        out[name] = 0.5 * math.log2(float(v_hat.mean() / one[name].pow(2).mean()))
    return out


def test_adam_root_v_scales_with_batch_not_tokens():
    """Engine: sqrt(v) ~ B^-1/2 with no D factor (-1/2 per batch doubling, 0 per token doubling); Complete(d)P's eps
    under its own 'eps matches the gradient scale' needs +1/2 per token doubling. Each 2-seed mean shift is read by
    the nearer prediction (threshold at the midpoint 1/4); the seed null stays below it and a batch doubling fires."""
    seeds = (1, 2)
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
