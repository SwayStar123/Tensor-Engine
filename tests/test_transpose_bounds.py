"""P39 (`claims.transpose_bounds`) on the executed ops at init (`torch_ops.linear`, `torch_ops.norm`, autograd): the
ordered sandwich's upper end, a transposed use cancelled below its CLT size once its matrix's uses are out of order,
and the radial share of a norm's output gradient at the product bound or, for a backward not built from the output,
vanishing. The ordered sandwich and the vanishing share use their exact finite-width laws (chi-square, a bounded share);
the other limits are checked within five standard errors over independent draws. Where a replaced statement predicted
otherwise, that prediction lies outside the band."""
import math

import pytest
import torch

from tensor_engine import torch_ops
from tensor_engine.claims import (RADIAL_SHARE_BOUND, RMS_NORM_BACKWARD_LOWER_INIT, TRANSPOSE_SANDWICH,
                                  TRANSPOSE_UNORDERED)

TRIALS, WIDTH, EPS = 32, 512, 1e-12
TAIL = 20.0         # each exact band below fails with probability at most 2 e^-TAIL ~ 4e-9 on a correct op


def _chi2_band(dof: int) -> tuple[float, float]:
    """Laurent-Massart: chi2_k lies in [k - 2 sqrt(k t), k + 2 sqrt(k t) + 2 t] but with probability 2 e^-t."""
    return dof - 2 * math.sqrt(dof * TAIL), dof + 2 * math.sqrt(dof * TAIL) + 2 * TAIL


def _within(samples: list[float], limit: float, refuted: float | None = None) -> None:
    """The mean of ``samples`` lies within five standard errors of ``limit`` and, if given, more than five beyond
    ``refuted`` on the limit's side (the replaced statement's bound)."""
    values = torch.tensor(samples, dtype=torch.float64)
    mean, error = values.mean().item(), 5 * values.std().item() / math.sqrt(len(samples))
    assert abs(mean - limit) < error, (mean, limit, error)
    if refuted is not None:
        assert (mean - refuted) * (limit - refuted) > 0 and abs(mean - refuted) > error, (mean, refuted, error)


def _weight(generator, n_out: int, n_in: int) -> torch.Tensor:
    return torch.randn(n_out, n_in, generator=generator, dtype=torch.float64)


def _linear(x, w, transpose=False):
    return torch_ops.linear(x, w, 1, 1, w.shape[1] ** -0.5, transpose=transpose)


def _ms(v: torch.Tensor) -> float:
    return v.pow(2).mean().item()


@pytest.mark.parametrize("readout", ["own output", "fresh"])
def test_an_ordered_transposed_use_lies_in_the_sandwich_and_its_z_dot_term_can_exceed_the_clt_term(readout):
    """x -> W x (fan_out = 2 fan_in) -> loss: the input gradient W^T g over its CLT size (`linear_backward_random`:
    rho ms(g)) tends to 1 + rho for g = W x (loss |W x|^2 / 2, X in the forward Gaussians' span: the sandwich's upper
    end, `transpose_sandwich`) and to 1 for a fresh readout. At rho = 2 the Z-dot term's mean square is twice the CLT
    term's, against the replaced statement that it never exceeds it (ratio at most 2).

    Exact law (rotation invariance, x independent of W; w = W x / |x|): own output, ratio = (|w|^2 + chi2_(n-1)) / n,
    chi2_(m+n-1) / n with |w|^2 ~ chi2_m (m = rho n), mean 1 + rho - 1/n; fresh, chi2_n / n. The mean over the draws is
    chi2_(TRIALS dof) / (TRIALS n), so it lies in `_chi2_band`."""
    rho, generator, ratios = 2.0, torch.Generator().manual_seed(0), []
    for _ in range(TRIALS):
        w = _weight(generator, int(rho * WIDTH), WIDTH)
        x = torch.randn(WIDTH, generator=generator, dtype=torch.float64, requires_grad=True)
        g = _linear(x, w)
        seed = g.detach() if readout == "own output" else torch.randn(g.shape, generator=generator, dtype=g.dtype)
        loss = (g.pow(2) / 2).sum() if readout == "own output" else (seed * g).sum()
        (grad,) = torch.autograd.grad(loss, x)
        ratios.append(_ms(grad) / (rho * _ms(seed)))
    own = readout == "own output"
    limit = TRANSPOSE_SANDWICH.evaluate(rho=rho, projected=1.0 if own else 0.0) / rho
    dof = int(rho * WIDTH) + WIDTH - 1 if own else WIDTH
    assert dof / WIDTH == limit - own / WIDTH       # the finite-width mean: the limit less 1/n where X = g
    lo, hi = (bound / (TRIALS * WIDTH) for bound in _chi2_band(TRIALS * dof))
    assert lo <= sum(ratios) / TRIALS <= hi, (sum(ratios) / TRIALS, lo, hi)
    assert not own or 2.0 < lo                       # replaced: Z-dot <= CLT, ratio at most 2


@pytest.mark.parametrize("target", [2.0, 0.0])
def test_a_transposed_use_after_its_matrix_was_used_transposed_and_forward_leaves_the_ordered_sandwich(target):
    """A square W used transposed in the forward pass (x0 = W^T 1, a tied use), then forward (h = W x0), loss
    |h - c|^2 / 2: the gradient W^T (h - c) over its CLT size tends to ((2 - c)^2 + 1) / ((1 - c)^2 + 1) (P39's
    limit row map). c = 2 cancels it to 1/2, below the ordered lower end 1; c = 0 gives 5/2, above the ordered upper end
    1 + rho = 2 (`transpose_unordered`)."""
    generator, ratios = torch.Generator().manual_seed(1), []
    for _ in range(TRIALS):
        w = _weight(generator, WIDTH, WIDTH)
        x0 = _linear(torch.ones(WIDTH, dtype=torch.float64), w, transpose=True).requires_grad_()
        delta = _linear(x0, w) - target
        (grad,) = torch.autograd.grad((delta.pow(2) / 2).sum(), x0)
        ratios.append(_ms(grad) / _ms(delta.detach()))
    rho = 1.0
    limit = ((2 - target) ** 2 + 1) / ((1 - target) ** 2 + 1)       # proved by `TransposeBounds.unordered_witness`
    lower, upper = TRANSPOSE_UNORDERED.evaluate(q=rho, h=rho)
    assert lower <= rho * limit <= upper
    ordered = [TRANSPOSE_SANDWICH.evaluate(rho=rho, projected=p) / rho for p in (0.0, 1.0)]
    _within(ratios, limit, refuted=ordered[0] if target == 2.0 else ordered[1])


@pytest.mark.parametrize("consumers", [1, 2])
def test_a_norm_output_gradient_at_init_reaches_the_radial_product_bound(consumers):
    """y = RMSNorm(x) feeding square matrices, each used forward before transposed. One consumer, loss |A y|^2 / 2:
    cos^2(u, y) -> 1/2. Two (P39's witness: |A y|^2 / 2 + |B y|^2 / 4 - <B y, B U> / 2, U = A^T A y - y held fixed):
    -> 3/4. Both are 1 - prod_w (1 + rho_w)^-1 (`radial_share_bound`), Theta(1), not ~1/n; the two-consumer share is
    above the sum bound R / (1 + R) = 2/3. The executed norm backward keeps 1 - cos^2 r (2 - r) of its bound
    (`rms_norm_backward`), here prod_w (1 + rho_w)^-1."""
    bound = RADIAL_SHARE_BOUND.evaluate(ratios=(1.0,) * consumers)
    generator, shares, kept = torch.Generator().manual_seed(2), [], []
    for _ in range(TRIALS):
        a, b = _weight(generator, WIDTH, WIDTH), _weight(generator, WIDTH, WIDTH)
        x = torch.randn(WIDTH, generator=generator, dtype=torch.float64, requires_grad=True)
        y = torch_ops.norm(x, (-1,), eps=EPS)
        loss = (_linear(y, a).pow(2) / 2).sum()
        if consumers == 2:
            with torch.no_grad():
                pilot = _linear(_linear(y, a), a, transpose=True) - y
            by = _linear(y, b)
            loss = loss + (by.pow(2) / 4).sum() - (by * _linear(pilot, b)).sum() / 2
        u, dx = torch.autograd.grad(loss, (y, x))
        shares.append(torch.dot(u, y).item() ** 2 / (u.pow(2).sum().item() * y.pow(2).sum().item()))
        kept.append(_ms(dx) * (_ms(x) + EPS) / _ms(u))
    uncorrelated = RMS_NORM_BACKWARD_LOWER_INIT.evaluate(n=WIDTH, r=1.0)      # the replaced "~1/n" reading
    summed = RADIAL_SHARE_BOUND.evaluate(R=float(consumers))
    _within(shares, bound, refuted=summed if consumers == 2 else 1 - uncorrelated)
    _within(kept, 1 - bound, refuted=uncorrelated)


def test_a_backward_not_built_from_the_norm_output_has_a_vanishing_radial_share():
    """y = RMSNorm(x) -> h = A y, loss sum h^3 / 3: the backward input h^2 depends on A's forward output, yet every
    covariance E[xi X] = E[xi^3] = 0, so the Z-dot term and the radial share vanish (`radial_share_bound` is an upper
    bound, not attained: a backward built from the output can, not must, make the share Theta(1)). Exact bound (e = y /
    |y|, h = A e, C = |P_e^perp A^T h^2|^2 / |h^2|^2 ~ chi2_(n-1) independent of h): share = S^2 / (S^2 + Q C) with
    S = sum h^3, Q = sum h^4 >= |h|^4 / n, so E share <= n E[S^2 / |h|^4] / (n - 3) = 15 n^2 / ((n + 2)(n + 4)(n - 3)).
    The share is in [0, 1], so its variance is at most its mean: Bernstein bounds the mean over the draws."""
    trials, n, generator, shares = 4 * TRIALS, WIDTH, torch.Generator().manual_seed(3), []
    for _ in range(trials):
        a = _weight(generator, n, n)
        x = torch.randn(n, generator=generator, dtype=torch.float64, requires_grad=True)
        y = torch_ops.norm(x, (-1,), eps=EPS)
        (u,) = torch.autograd.grad((_linear(y, a).pow(3) / 3).sum(), y)
        shares.append(torch.dot(u, y).item() ** 2 / (u.pow(2).sum().item() * y.pow(2).sum().item()))
    mean = 15 * n ** 2 / ((n + 2) * (n + 4) * (n - 3))
    # P(average - mean >= t) <= exp(-trials t^2 / (2 mean + 2 t / 3)) = e^-TAIL
    linear = 2 * TAIL / 3
    t = (linear + math.sqrt(linear ** 2 + 8 * trials * TAIL * mean)) / (2 * trials)
    assert sum(shares) / trials <= mean + t < RADIAL_SHARE_BOUND.evaluate(ratios=(1.0,)), (sum(shares) / trials, t)
