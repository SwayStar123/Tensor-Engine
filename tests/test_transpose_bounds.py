"""P39 (`claims.transpose_bounds`) on the executed ops at init (`torch_ops.linear`, `torch_ops.norm`, autograd): the
ordered sandwich's upper end, a transposed use cancelled below its CLT size once its matrix's uses are out of order,
and the radial share of a norm's output gradient at the product bound or, for a backward built from the output whose
relevant covariances vanish, vanishing. Every band is derived at the test's width: the ordered sandwich from its chi-square law, the vanishing share
by Bernstein from an exact bound on its mean, the others by Chebyshev from exact finite-width moments (Wick's formula).
Where a replaced statement predicted otherwise, that prediction lies outside the band."""
import functools
import itertools
import math
from decimal import Decimal
from fractions import Fraction

import pytest
import torch

from tensor_engine import torch_ops
from tensor_engine.claims import (PER_TOKEN_STEP0_BACKWARD, RADIAL_SHARE_BOUND, RMS_NORM_BACKWARD_LOWER_INIT,
                                  TRANSPOSE_SANDWICH, TRANSPOSE_UNORDERED)

TRIALS, WIDTH, EPS = 32, 512, 1e-12
DRAWS = 4 * TRIALS  # the bounded and Chebyshev bands' draws
TAIL = 20.0         # the chi-square and Bernstein bands fail with probability at most 2 e^-TAIL ~ 4e-9 on a correct op
CHEBYSHEV = 1e-3    # each Chebyshev band's false-failure probability (no higher moment is computed)


def _chi2_band(dof: int) -> tuple[float, float]:
    """Laurent-Massart: chi2_k lies in [k - 2 sqrt(k t), k + 2 sqrt(k t) + 2 t] except with probability 2 e^-t."""
    return dof - 2 * math.sqrt(dof * TAIL), dof + 2 * math.sqrt(dof * TAIL) + 2 * TAIL


# ----- exact moments over independent standard Gaussian n x n matrices (Wick's formula) -----------------------------
# A scalar is a list of terms (coefficient, power of n, chains); a chain ((name, transposed), ...) is the (1, 1) entry
# of the product of those matrices, e_1 standing for any unit vector independent of them (their laws are rotation
# invariant). A vector is a list of (coefficient, power of n, word), meaning (the word's product) e_1.

def _matchings(items: tuple) -> list[tuple]:
    if not items:
        return [()]
    first, rest = items[0], items[1:]
    return [((first, rest[i]),) + m for i in range(len(rest)) for m in _matchings(rest[:i] + rest[i + 1:])]


@functools.cache
def _wick(chains: tuple) -> dict[int, int]:
    """E of a product of chains as {power of n: pairings}: paired entries share both indices, each free index class
    sums over n values (the class of the fixed index 1 over one)."""
    entries, nodes = {}, 1
    for chain in chains:
        previous = 0
        for position, (name, transposed) in enumerate(chain):
            following, nodes = (0, nodes) if position == len(chain) - 1 else (nodes, nodes + 1)
            entries.setdefault(name, []).append((following, previous) if transposed else (previous, following))
            previous = following
    if any(len(group) % 2 for group in entries.values()):
        return {}
    counts = {}
    for choice in itertools.product(*(_matchings(tuple(group)) for group in entries.values())):
        parent = list(range(nodes))

        def find(i):
            while parent[i] != i:
                i = parent[i]
            return i
        for (r1, c1), (r2, c2) in itertools.chain.from_iterable(choice):
            parent[find(r1)], parent[find(c1)] = find(r2), find(c2)
        classes = len({find(i) for i in range(nodes)}) - 1
        counts[classes] = counts.get(classes, 0) + 1
    return counts


def _transposed(word: tuple) -> tuple:
    return tuple((name, not t) for name, t in reversed(word))


def _apply(word: tuple, power: int, vector: list) -> list:
    return [(c, p + power, word + w) for c, p, w in vector]


def _inner(u: list, v: list) -> list:
    return [(a * b, p + q, (_transposed(w1) + w2,)) for a, p, w1 in u for b, q, w2 in v]


def _times(x: list, y: list) -> list:
    return [(a * b, p + q, tuple(sorted(c1 + c2))) for a, p, c1 in x for b, q, c2 in y]


def _combo(*parts) -> list:
    return [(Fraction(k) * c, p, w) for k, terms in parts for c, p, w in terms]


def _expect(x: list) -> dict[int, Fraction]:
    """E x as a Laurent polynomial in n: {power: coefficient}."""
    out = {}
    for c, p, chains in x:
        for k, count in _wick(chains).items():
            out[p + k] = out.get(p + k, 0) + c * count
    return out


def _at(poly: dict[int, Fraction]) -> Fraction:
    return sum((c * Fraction(WIDTH) ** p for p, c in poly.items()), Fraction(0))


def _limit(poly: dict[int, Fraction]) -> Fraction:
    assert max(poly) <= 0, poly
    return poly.get(0, Fraction(0))


def _contrast(x: list, y: list, observed: list[tuple[float, float]], limit: Fraction, refuted: Fraction) -> None:
    """Z = X - s Y over the draws ``observed`` (X, Y): at s = ``limit`` its exact mean vanishes in the width limit (the
    limit of E X / E Y, the concentrated ratio's), at s = ``refuted`` it has the limit's sign beyond the band. Each mean
    over the draws lies within its Chebyshev band (exact variance at WIDTH) of its exact mean."""
    for s in (limit, refuted):
        z = _combo((1, x), (-s, y))
        mean = _at(_expect(z))
        half = math.sqrt((_at(_expect(_times(z, z))) - mean ** 2) / (len(observed) * CHEBYSHEV))
        average = sum(a - float(s) * b for a, b in observed) / len(observed)
        assert abs(average - float(mean)) <= half, (s, average, float(mean), half)
        if s == limit:
            assert _limit(_expect(z)) == 0, s
        else:
            assert mean * (limit - refuted) > 0 and abs(mean) > half, (s, float(mean), half)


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


@pytest.mark.parametrize("readout", ["own output", "shared theta", "fresh"])
def test_every_token_of_a_batch_as_large_as_the_width_lies_in_the_per_token_band(readout):
    """`per_token_step0_backward` on the executed op: Q = n_in tokens x_q -> z_q = W x_q / sqrt(n_in) (rho = 2), a
    per-token loss seeing W only through z_q: own output |z_q|^2 / 2, theta . tanh(z_q) with one theta shared by all
    tokens, or theta_q . z_q with a fresh theta_q per token. R_q = |W^T g_q|^2 / (n_in |g_q|^2) = |dL/dx_q|^2 / |g_q|^2
    lies in [1 - eps, 1 + eps + (1 + eps) rho] for every token, eps the claim's at failure probability DELTA; the own
    output sits near 1 + rho, above 1 + eps, so rho's term is needed. Fresh readout: given theta_q (independent of W),
    n_in R_q ~ chi2_(n_in) exactly, so by Laurent-Massart and a union over the tokens every R_q lies in
    [1 - 2 sqrt(t / n_in), 1 + 2 sqrt(t / n_in) + 2 t / n_in] except with probability 2 Q e^-t = DELTA: about
    [0.67, 1.39], so an op scaled by sqrt(2) or 1 / sqrt(2) fails."""
    n_in, rho, tokens, delta = 1024, 2, 1024, 1e-9
    generator = torch.Generator().manual_seed(0)
    w = _weight(generator, rho * n_in, n_in)
    x = torch.randn(tokens, n_in, generator=generator, dtype=torch.float64, requires_grad=True)
    z = _linear(x, w)
    if readout == "own output":
        loss = (z.pow(2) / 2).sum()
    elif readout == "shared theta":
        loss = (torch.randn(rho * n_in, generator=generator, dtype=z.dtype) * torch.tanh(z)).sum()
    else:
        loss = (torch.randn(z.shape, generator=generator, dtype=z.dtype) * z).sum()
    grad_x, grad_z = torch.autograd.grad(loss, (x, z))
    ratios = grad_x.pow(2).sum(-1) / grad_z.pow(2).sum(-1)
    eps = PER_TOKEN_STEP0_BACKWARD.evaluate(n_in=n_in, n_out=rho * n_in, tokens=tokens, delta=delta)
    assert 1 - eps <= ratios.min().item() and ratios.max().item() <= 1 + eps + (1 + eps) * rho, (ratios, eps)
    assert readout != "own output" or 1 + eps < ratios.min().item()
    if readout == "fresh":
        t = math.log(2 * tokens / delta)
        lo, hi = 1 - 2 * math.sqrt(t / n_in), 1 + 2 * math.sqrt(t / n_in) + 2 * t / n_in
        assert lo <= ratios.min().item() and ratios.max().item() <= hi, (ratios, lo, hi)
        assert hi < 2 and 0.5 < lo                   # a sqrt(2) op-scale error leaves the band


@pytest.mark.parametrize("n_out", [4096, 10923])
def test_the_per_token_release_epsilon_covers_the_smallest_certified_one(n_out):
    """The evaluator's eps meets the Lean statement's three hypotheses at outward-rounded u and eps; the
    release reading's eps (n_in = 4096, Q = 2^18, delta = 10^-6, `TransposeBounds.per_token_release`) is at least it,
    within 10^-3."""
    from tensor_engine.backward_scale import _family_eps
    from tensor_engine.claims.transpose_bounds import per_token_u
    constants = dict(PER_TOKEN_STEP0_BACKWARD.constants)
    n_in, tokens, delta = 4096, 2 ** 18, float(constants["delta"])
    eps = PER_TOKEN_STEP0_BACKWARD.evaluate(n_in=n_in, n_out=n_out, tokens=tokens, delta=delta)
    u = per_token_u(tokens, delta)
    assert 3 * tokens * Decimal(-u).exp() <= Decimal(delta)
    # A float tolerance hid a negative slack: check the unsquared signs and squared inequalities exactly.
    t = Fraction(u)

    def covers(bound, m):
        r = Fraction(bound)
        gaps = ((r * n_in - 1, 4 * m * t), ((1 + r) * n_in - m - 2 * t, 4 * m * t),
                (r * n_out - 2 * t, 4 * n_out * t))
        return all(gap >= 0 and gap ** 2 >= square for gap, square in gaps)

    for bound, m in ((eps, n_in - 1), (_family_eps(u, n_in, n_out), n_in)):
        assert covers(bound, m) and not covers(math.nextafter(bound, -math.inf), m)
    assert eps <= constants["eps"] < eps + 1e-3, (eps, constants["eps"])


TARGETS = (2.0, 0.0)


@pytest.fixture(scope="module")
def unordered_draws():
    generator = torch.Generator().manual_seed(1)
    observed = {target: [] for target in TARGETS}
    for _ in range(DRAWS):
        w = _weight(generator, WIDTH, WIDTH)
        x0 = _linear(torch.ones(WIDTH, dtype=torch.float64), w, transpose=True).requires_grad_()
        h = _linear(x0, w)
        for target in TARGETS:
            delta = h - target
            (grad,) = torch.autograd.grad((delta.pow(2) / 2).sum(), x0, retain_graph=target != TARGETS[-1])
            observed[target].append((grad.pow(2).sum().item() / WIDTH, delta.detach().pow(2).sum().item() / WIDTH))
    return observed


@pytest.mark.parametrize("target", TARGETS)
def test_a_transposed_use_after_its_matrix_was_used_transposed_and_forward_leaves_the_ordered_sandwich(
        target, unordered_draws):
    """A square W used transposed in the forward pass (x0 = W^T 1, a tied use), then forward (h = W x0), loss
    |h - c|^2 / 2: the gradient W^T (h - c) over its CLT size tends to ((2 - c)^2 + 1) / ((1 - c)^2 + 1) (P39's
    limit row map). c = 2 cancels it to 1/2, below the ordered lower end 1; c = 0 gives 5/2, above the ordered upper end
    1 + rho = 2 (`transpose_sandwich`)."""
    # e = 1 / sqrt(n), A = W W^T / n: delta = sqrt(n) d, d = A e - c e, the gradient W^T d; the ratio is N / D with
    # N = d^T A d = |grad|^2 / n, D = |d|^2 = |delta|^2 / n
    gram, c, e = ((("W", False), ("W", True)), -1), Fraction(target), [(Fraction(1), 0, ())]
    d = _combo((1, _apply(*gram, e)), (-c, e))
    rho = 1.0
    limit = Fraction((2 - c) ** 2 + 1, (1 - c) ** 2 + 1)       # P39's limit (`unordered_witness`'s configuration)
    lower, upper = TRANSPOSE_UNORDERED.evaluate(q=rho, h=rho)
    assert lower <= rho * limit <= upper
    ordered = [TRANSPOSE_SANDWICH.evaluate(rho=rho, projected=p) / rho for p in (0.0, 1.0)]
    _contrast(_inner(d, _apply(*gram, d)), _inner(d, d), unordered_draws[target], limit,
              Fraction(ordered[0] if target == 2.0 else ordered[1]))


@pytest.fixture(scope="module")
def radial_draws():
    generator = torch.Generator().manual_seed(2)
    observed = {1: [], 2: []}
    for _ in range(DRAWS):
        a, b = _weight(generator, WIDTH, WIDTH), _weight(generator, WIDTH, WIDTH)
        x = torch.randn(WIDTH, generator=generator, dtype=torch.float64, requires_grad=True)
        y = torch_ops.norm(x, (-1,), eps=EPS)
        loss = (_linear(y, a).pow(2) / 2).sum()
        size, ms = y.pow(2).sum().item(), _ms(x)
        r = ms / (ms + EPS)
        for consumers in (1, 2):
            if consumers == 2:
                with torch.no_grad():
                    pilot = _linear(_linear(y, a), a, transpose=True) - y
                by = _linear(y, b)
                loss = loss + (by.pow(2) / 4).sum() - (by * _linear(pilot, b)).sum() / 2
            u, dx = torch.autograd.grad(loss, (y, x), retain_graph=consumers == 1)
            radial, energy = torch.dot(u, y).item() ** 2, u.pow(2).sum().item()
            kept = _ms(dx) * (ms + EPS) / _ms(u)
            predicted = 1 - radial / (energy * size) * r * (2 - r)
            observed[consumers].append((kept, predicted, radial / size ** 2, energy / size))
    return observed


@pytest.mark.parametrize("consumers", [1, 2])
def test_a_norm_output_gradient_at_init_reaches_the_radial_product_bound(consumers, radial_draws):
    """y = RMSNorm(x) feeding square matrices, each used forward before transposed. One consumer, loss |A y|^2 / 2:
    cos^2(u, y) -> 1/2. Two (P39's witness: |A y|^2 / 2 + |B y|^2 / 4 - <B y, B U> / 2, U = A^T A y - y held fixed):
    -> 3/4. Both are 1 - prod_w (1 + rho_w)^-1 (`radial_share_bound`), Theta(1), not ~1/n; the two-consumer share is
    above the sum bound R / (1 + R) = 2/3. The executed norm backward keeps 1 - cos^2 r (2 - r) of its bound
    (`rms_norm_backward`), here prod_w (1 + rho_w)^-1."""
    bound = RADIAL_SHARE_BOUND.evaluate(ratios=(1.0,) * consumers)
    observed = []
    for kept, predicted, radial, energy in radial_draws[consumers]:
        assert math.isclose(kept, predicted, rel_tol=1e-9)
        observed.append((radial, energy))
    # u is linear in y: at e = y / |y|, u / |y| = P e (one consumer) or P e + Q e - Q P e / 2, P = A^T A / n,
    # Q = B^T B / n; X = <u, e>^2 / |y|^2, Y = |u|^2 / |y|^2, share = X / Y
    p, q = (("A", True), ("A", False)), (("B", True), ("B", False))
    u = [(Fraction(1), -1, p)] + ([(Fraction(1), -1, q), (Fraction(-1, 2), -2, q + p)] if consumers == 2 else [])
    uncorrelated = RMS_NORM_BACKWARD_LOWER_INIT.evaluate(n=WIDTH, r=1.0)      # the replaced "~1/n" reading
    summed = RADIAL_SHARE_BOUND.evaluate(R=float(consumers))
    coordinate = [(c, k, (w,)) for c, k, w in u]
    refuted = summed if consumers == 2 else 1 - uncorrelated
    _contrast(_times(coordinate, coordinate), _inner(u, u), observed, Fraction(bound),
              Fraction(refuted).limit_denominator())


def test_a_backward_whose_covariances_with_the_output_vanish_has_a_vanishing_radial_share():
    """y = RMSNorm(x) -> h = A y, loss sum h^3 / 3: the backward input h^2 depends on A's forward output, yet every
    covariance E[xi X] = E[xi^3] = 0, so the Z-dot term and the radial share vanish (`radial_share_bound` is an upper
    bound, not attained: a backward built from the output can, not must, make the share Theta(1)). Exact bound (e = y /
    |y|, h = A e, C = |P_e^perp A^T h^2|^2 / |h^2|^2 ~ chi2_(n-1) independent of h): share = S^2 / (S^2 + Q C) with
    S = sum h^3, Q = sum h^4 >= |h|^4 / n, so E share <= n E[S^2 / |h|^4] / (n - 3) = 15 n^2 / ((n + 2)(n + 4)(n - 3)).
    The share is in [0, 1], so its variance is at most its mean: Bernstein bounds the mean over the draws."""
    trials, n, generator, shares = DRAWS, WIDTH, torch.Generator().manual_seed(3), []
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


def test_the_wick_moments_reproduce_the_wishart_moments():
    """The exact-moment helper against the known Wishart moments of A = W W^T / n (square W): E (A^2)_11 = 2 + 1/n,
    E (A^3)_11 = 5 + 6/n + 4/n^2."""
    gram = (("W", False), ("W", True))
    assert _expect([(Fraction(1), -2, (gram * 2,))]) == {0: 2, -1: 1}
    assert _expect([(Fraction(1), -3, (gram * 3,))]) == {0: 5, -1: 6, -2: 4}
