"""Precision scaling (`roundoff`): emulated rounding, and roundoff told from a real difference on a recurrence."""
import math

import torch

from tensor_engine.roundoff import LOST_BITS, SEEDS, Emulated, emulated_gradients, explained

STEP = 2.0 ** (LOST_BITS - 52)       # the emulated last place of a float64 in [1, 2)


def test_rounding_is_stochastic_on_the_coarser_grid_and_keeps_grid_values():
    """A product in [1, 2) lands on one of its two grid neighbours, unbiased; a value on the grid moved by indexing
    stays exact."""
    x = torch.full((4000,), 1 / 3, dtype=torch.float64)
    with Emulated(0):
        y = x * 4
        moved = torch.cat([y[:2], y.flip(0)[:2]])
    low = math.floor(4 / 3 / STEP) * STEP
    assert set(y.tolist()) == {low, low + STEP}
    assert abs(float(y.mean()) - 4 / 3) < 4 * STEP / 2 / len(y) ** 0.5
    assert torch.equal(moved, torch.cat([y[:2], y.flip(0)[:2]]))


def test_in_place_writes_are_rounded_and_the_global_rng_is_untouched():
    torch.manual_seed(0)
    expected = torch.randn(3, dtype=torch.float64)
    torch.manual_seed(0)
    state = torch.ones(3, dtype=torch.float64)
    with Emulated(0):
        drawn = torch.randn(3, dtype=torch.float64)
        state.mul_(1 / 3)
    assert torch.equal(drawn, expected)
    places = state / (STEP / 4)         # 1/3 is in [1/4, 1/2), a quarter of [1, 2)'s last place
    assert torch.equal(places, places.round()) and not torch.equal(state, torch.full_like(state, 1 / 3))


A, STEPS = 1.5, 30


def inputs():
    """Per entry, inputs whose weighted sum Σ A^(T-1-t) x_t cancels to 1e-12 of its terms: an ill-conditioned
    gradient for the recurrence's weight."""
    x = torch.randn(STEPS, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    powers = A ** torch.arange(STEPS - 1, -1, -1, dtype=torch.float64)
    x[-1] -= (powers[:, None] * x).sum(0) - 1e-12 * (powers[:, None] * x).abs().sum(0)
    return x, powers


def recurrence(w, x):
    """The module: h <- A h + w x_t, step by step."""
    h = torch.zeros_like(w)
    for step in x:
        h = A * h + w * step
    return [h]


def closed_form(w, x, powers, planted=None):
    """The graph: the same h_T as one weighted sum (another evaluation order), ``planted`` adding planted * w."""
    h = w * (powers[:, None] * x).sum(0)
    return [h if planted is None else h + planted * w]


def gradients(run, w, projection, seed=None):
    if seed is not None:
        return emulated_gradients(lambda: run(w), projection, [w], seed)[0]
    return torch.autograd.grad((run(w)[0] * projection).sum(), [w])[0]


def verdict(planted=None):
    """The full-precision module-graph difference, its relative size, and `explained`'s verdict."""
    x, powers = inputs()
    w = torch.ones(4, dtype=torch.float64, requires_grad=True)
    projection = torch.ones(4, dtype=torch.float64)
    graph = lambda w: closed_form(w, x, powers, planted)        # noqa: E731
    module = gradients(lambda w: recurrence(w, x), w, projection)
    difference = (module - gradients(graph, w, projection)).abs()
    emulated = [gradients(lambda w: recurrence(w, x), w, projection, seed) - gradients(graph, w, projection, seed)
                for seed in range(SEEDS)]
    return difference, difference / module.abs(), explained(difference, emulated), emulated


def test_a_recurrences_roundoff_past_the_base_budget_is_explained():
    difference, relative, accepted, _ = verdict()
    assert bool((relative > 1e-8).all()) and bool(accepted.all())


def test_a_real_mismatch_a_few_times_the_allowance_is_refused():
    """The allowance of an entry is its emulated difference over 2^(LOST_BITS/2); four times it, planted, is refused."""
    _, _, _, emulated = verdict()
    allowance = torch.stack(emulated).square().mean(0).sqrt() / 2 ** (LOST_BITS / 2)
    _, relative, accepted, _ = verdict(planted=4 * allowance)
    assert bool((relative > 1e-8).all()) and not bool(accepted.any())
