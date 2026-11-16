"""Area KappaKernel: the claims in tensor_engine/claims/kappa_kernel.py against the shipped code paths they cite.

`kernel_batch_contractions`: the claim's general right-hand side (matrix kernel k I, H = H0, the 1/B and (B - 1)/B
split), transcribed from its Lean statement, is the expectation of `tp.kernel.first_order_gains`' exact a and b of an
SGD readout over a declared finite law (enumerated with `test_tp_kernel_contractions`' helpers). `gram_gjg_moment`: its
1 + K/V factor against a Monte Carlo of `LimitModel._draw`'s readout particles. `balanced_signature_gradient_zero`: the
limit's first readout step (`LimitModel.step`) is exactly zero on signature-balanced residuals, and only on them.
`softmax_hessian_lipschitz`: `tp.kernel._curvature` computes the claim's b form, inside its Hessian bounds.
`parity_t_even_w_odd`: the executed network's first and second logit jets along a frozen-residual step, under the
readout's sign flip. `transfer_explicit`: its quotient step (6.3) on `ExactGain`'s a, b and error bounds, attained, and
`ExactGain.kappa`'s refusal where its hypothesis delta_A < a fails; its width transfer (6.1)-(6.2) has no executed
counterpart (`FirstStep.error` carries no width term). `psd_null_iff` has none either (`_sign_check` never forms C).
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest
import torch
from torch.func import functional_call, jacfwd

from tensor_engine import SGD, Graph, derive_for, parameterize
from tensor_engine.sde import Undetermined
from tensor_engine.tp.kernel import ExactGain, _curvature, _Probe
from tensor_engine.tp.law import Num
from tensor_engine.tp.program import LimitModel

from .test_tp_kappa import _model, mlp
from .test_tp_kernel_contractions import BATCH, CHAIN_BASE, DATA, _chain_kernels, _close, _expected, chain_gains  # noqa: F401


def _claim_general(k, tokens, targets, batch: int, split=(1.0, 0.0)) -> tuple[float, float]:
    """The right-hand sides of `kernel_batch_contractions`' first conjunct at T = 1, one held-out example, the matrix
    kernel k(x, x') I and H = H0: E a = sum_w mu r^T tau, E b = sum_w mu [(1/B) E_w' U^T H0 U + ((B - 1)/B) tau^T H0 tau],
    U(w; w') = k(x, x') r(w'), r(x, y) = u - e_y. ``split`` shifts weight between the two terms (a control)."""
    K = len(targets)
    u = np.full(K, 1 / K)
    H0 = np.diag(u) - np.outer(u, u)
    rows = [(px * py, x, u - np.eye(K)[y]) for (x, px), (y, py) in itertools.product(enumerate(tokens),
                                                                                   enumerate(targets))]
    a = b = 0.0
    for mu, x, r in rows:
        U = [(nu, k(x, x2) * r2) for nu, x2, r2 in rows]
        tau = sum(nu * v for nu, v in U)
        diag = sum(nu * v @ H0 @ v for nu, v in U)
        a += mu * r @ tau
        b += mu * ((1 / batch + split[1]) * diag + ((batch - 1) / batch - split[1]) * tau @ H0 @ tau)
    return a, b


def test_the_exact_a_and_b_are_the_claims_batch_contractions(chain_gains):
    """E over the enumerated finite law of the SGD readout's exact a and b (B = 2) is the claim's contraction, within
    the kernel's error bound; moving a quarter of the weight from the 1/B term to the (B - 1)/B one misses."""
    model, found, weights = chain_gains
    a, b, a_error, b_error = _expected(found["W_out"], weights)
    k = _chain_kernels(model)["W_out"]
    claim_a, claim_b = _claim_general(k, DATA.tokens, DATA.targets, BATCH)
    assert _close(a, claim_a, a_error), (a, claim_a)
    assert _close(b, claim_b, b_error), (b, claim_b)
    _, moved = _claim_general(k, DATA.tokens, DATA.targets, BATCH, split=(1.0, -0.25))
    assert not _close(b, moved, b_error), (b, moved)


def _readout_limit(virtual: int, classes: int) -> tuple[LimitModel, object]:
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    g.loss(g.linear(g.act(g.linear(g.input("x", d_in), n, "W_in"), "tanh"), d_out, "W_out"))
    d = derive_for(g, SGD)
    limit = LimitModel(g, d, parameterize(d, SGD), SGD, {"in": 2, "hidden": 1, "out": classes}, virtual=virtual,
                       seed=0)
    return limit, next(op for op in limit.graph.ops if op.param is not None and op.param.name == "W_out")


def test_the_readout_particle_grams_fourth_moment_is_one_plus_k_over_v():
    """V = 4 readout particles of K = 3 classes, drawn as the limit draws them (`LimitModel._draw`): the scale-free
    ratio E[r0^T G H0 G r0] / E[r0^T G r0]^2 is (1 + K/V) / (K - 1) (the claim's (40) over its (39)^2), within 5
    standard errors; the 1 + 1/V reading is rejected."""
    K, V, draws = 3, 4, 20000
    limit, op = _readout_limit(V, K)
    u = np.full(K, 1 / K)
    r0 = u - np.eye(K)[0]
    H0 = np.diag(u) - np.outer(u, u)
    quad, lin = np.empty(draws), np.empty(draws)
    for s in range(draws):
        w = limit._draw(op, (K, V), 1.0, s).numpy()
        G = w @ w.T / V
        quad[s], lin[s] = r0 @ G @ H0 @ G @ r0, r0 @ G @ r0
    ratio = quad.mean() / lin.mean() ** 2
    # delta-method standard error of the ratio
    grad = np.array([1 / lin.mean() ** 2, -2 * quad.mean() / lin.mean() ** 3])
    se = np.sqrt(grad @ np.cov(np.stack([quad, lin])) @ grad / draws)
    assert abs(ratio - (1 + K / V) / (K - 1)) < 5 * se, (ratio, se)
    assert abs(ratio - (1 + 1 / V) / (K - 1)) > 10 * se, (ratio, se)


def _bias_readout() -> LimitModel:
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "tanh")
    g.loss(g.bias(g.linear(h, d_out, "W_out"), "b_out"))
    d = derive_for(g, SGD)
    return LimitModel(g, d, parameterize(d, SGD), SGD, {"in": 2, "hidden": 4, "out": 2}, virtual=8, seed=0)


@pytest.mark.parametrize("targets, zero", [
    ([[0, 1, 0, 1], [1, 0, 1, 0]], {"W_out", "b_out"}),     # every token's (signature's) targets balanced
    ([[0, 0, 1, 1], [1, 0, 0, 1]], {"b_out"}),              # balanced overall (the bias's one signature) only
    ([[0, 0, 0, 0], [0, 0, 0, 1]], set()),                  # unbalanced
])
def test_the_limits_readout_step_is_zero_exactly_on_signature_balanced_residuals(targets, zero):
    """Two tokens (signatures of the readout's input), two classes at uniform limit logits: the first SGD step of the
    readout W_out (features: the token's) and of its bias (feature 1: one signature) is exactly zero iff every
    signature's residuals 1/K - [y = k] sum to zero."""
    tokens = torch.tensor([[0, 0, 1, 1], [1, 1, 0, 0]])
    steps = _bias_readout().train(tokens, torch.tensor(targets), 1).updates[0]
    assert {name for name in ("W_out", "b_out") if steps[f"{name}__0"] is None} == zero, steps


@pytest.mark.parametrize("seed", range(3))
def test_curvature_is_the_claims_held_out_mean_of_the_hessian_form(seed):
    rng = np.random.default_rng(seed)
    step, held, positions, classes = 3, 2, 4, 5
    logits = rng.normal(size=(step + held, positions, classes)) * 2
    p = np.exp(logits) / np.exp(logits).sum(-1, keepdims=True)
    fdot = rng.normal(size=(held, positions, classes))
    probe = _Probe(recursion=None, key=None, axes=None, p=p, residual=None, step=step)
    b = float(_curvature(probe, Num.of(fdot)).v)
    forms = [f @ (np.diag(q) - np.outer(q, q)) @ f
             for f, q in zip(fdot.reshape(-1, classes), p[step:].reshape(-1, classes))]
    assert b == pytest.approx(np.mean(forms), rel=1e-12)
    assert 0 <= min(forms) and max(f - 0.5 * v @ v for f, v in zip(forms, fdot.reshape(-1, classes))) <= 0


def _jets(model, params, psi, tokens, targets):
    """T and W of the executed logits along theta_h - c d, d = psi(g), g the hidden group W_h's gradient of the frozen
    residual's contraction r0^T f (r0 = u - e_y), by forward-mode differentiation in c."""
    K = model.shape.base["out"]
    r0 = torch.full((K,), 1 / K, dtype=torch.float64) - torch.nn.functional.one_hot(targets, K).double()

    def logits(p):
        return functional_call(model, p, (tokens,))[0][0]
    w = params["params.W_h__0"].clone().requires_grad_()
    g, = torch.autograd.grad((r0 * logits({**params, "params.W_h__0": w})).sum(), w)
    d = psi(g)

    def along(c):
        return logits({**params, "params.W_h__0": params["params.W_h__0"] - c * d})
    c = torch.zeros((), dtype=torch.float64)
    return jacfwd(along)(c), jacfwd(jacfwd(along))(c), r0


@pytest.mark.parametrize("psi", [lambda g: g, torch.sign], ids=["sgd", "sign"])
def test_the_executed_jets_are_even_and_odd_in_the_readout(psi):
    """The tanh MLP's executed forward: flipping the readout W_out leaves T unchanged and negates W, exactly, for SGD's
    and sign's (odd) steps; so over the antithetic pair {R, -R} (a sign-symmetric readout law) E[r0^T W] = 0, while
    E[r0^T T] does not vanish."""
    model = _model(mlp(), SGD, {"in": 4, "hidden": 16, "out": 3}).double()
    base = {k: v.detach().clone() for k, v in model.named_parameters()}
    tokens, targets = torch.tensor([[0, 1, 2], [3, 1, 0]]), torch.tensor([[0, 1, 2], [2, 2, 1]])
    T, W, r0 = _jets(model, base, psi, tokens, targets)
    T2, W2, _ = _jets(model, {**base, "params.W_out__0": -base["params.W_out__0"]}, psi, tokens, targets)
    assert torch.equal(T, T2) and torch.equal(W, -W2)
    assert W.abs().max() > 0 and (r0 * (W + W2)).sum() == 0
    assert abs(float((r0 * (T + T2)).sum())) > 1e-3


def test_the_quotient_bound_holds_and_is_attained_on_the_exact_gains_errors(chain_gains):
    """(6.3) with the readout's E[a], E[b] and their error bounds (`ExactGain.error`, `b_error`) against the claim's
    closed form, a_* = A_inf: the bound holds; it is attained at A_n = A_inf - delta_A, B_n = B_inf + delta_B."""
    model, found, weights = chain_gains
    a, b, da, db = _expected(found["W_out"], weights)
    A, B = _claim_general(_chain_kernels(model)["W_out"], DATA.tokens, DATA.targets, BATCH)
    bound = (db + abs(B / A) * da) / (A - da)
    assert da < A and abs(b / a - B / A) <= bound + 1e-12 * abs(B / A)     # float rounding (the readout is exact)
    da, db = 0.1 * A, 0.1 * B
    assert (B + db) / (A - da) - B / A == pytest.approx((db + B / A * da) / (A - da), rel=1e-12)


def test_the_exact_kappa_refuses_where_the_quotients_hypothesis_fails():
    """`ExactGain.kappa` is b / a only where delta_A < a (the quotient's hypothesis at a_* = a); else undetermined."""
    assert ExactGain(1.0, (), 0.5, (), b=2.0).kappa == 2.0
    assert isinstance(ExactGain(1.0, (), 1.0, (), b=2.0).kappa, Undetermined)
