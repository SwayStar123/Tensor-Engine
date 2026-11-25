"""Precision scaling (`roundoff`): emulated rounding, and roundoff told from a real difference on a recurrence."""
import math

import pytest
import torch

from tensor_engine.roundoff import COARSE, FINE, SEEDS, WINDOW, Emulated, emulated_gradients, explained

LOST = 16
STEP = 2.0 ** (LOST - 52)       # the emulated last place of a float64 in [1, 2) with LOST bits lost


def on_grid(value, step):
    places = value / step
    return torch.equal(places, places.round())


def test_rounding_is_stochastic_on_the_coarser_grid_and_keeps_grid_values():
    """A product in [1, 2) lands on one of its two grid neighbours, unbiased; a value on the grid moved by indexing
    stays exact."""
    x = torch.full((4000,), 1 / 3, dtype=torch.float64)
    with Emulated(0, LOST):
        y = x * 4
        moved = torch.cat([y[:2], y.flip(0)[:2]])
    low = math.floor(4 / 3 / STEP) * STEP
    assert set(y.tolist()) == {low, low + STEP}
    assert abs(float(y.mean()) - 4 / 3) < 4 * STEP / 2 / len(y) ** 0.5
    assert torch.equal(moved, torch.cat([y[:2], y.flip(0)[:2]]))


def test_in_place_and_out_writes_are_rounded_and_the_global_rng_is_untouched():
    """mul_, addcmul_ and add(out=) in sequence: each written tensor on the grid (values in [1, 2)) within its last
    places of the exact arithmetic; the global generator's draws are a run's without the mode."""
    torch.manual_seed(0)
    expected = torch.randn(3, dtype=torch.float64)
    torch.manual_seed(0)
    state, out = torch.full((3,), 1.5, dtype=torch.float64), torch.empty(3, dtype=torch.float64)
    third = torch.full((3,), 1 / 3, dtype=torch.float64)
    with Emulated(0, LOST):
        drawn = torch.randn(3, dtype=torch.float64)
        state.mul_(1.1)
        state.addcmul_(third, third)
        torch.add(state, third, out=out)
        out.mul_(0.75)
    assert torch.equal(drawn, expected)
    exact_state = 1.5 * 1.1 + 1 / 9
    assert on_grid(state, STEP) and float((state - exact_state).abs().max()) <= 2 * STEP
    assert on_grid(out, STEP) and float((out - (exact_state + 1 / 3) * 0.75).abs().max()) <= 3 * STEP


def test_a_float32_result_is_left_as_computed():
    """The emulated precisions are float64's less `FINE` / `COARSE` bits; a float32 result (a leaf computing in
    float32 on purpose) keeps its own rounding."""
    third = torch.full((3,), 1 / 3)
    with Emulated(0, LOST):
        product = third * 3
    assert torch.equal(product, torch.full((3,), 1 / 3) * 3)


A, STEPS = 1.5, 30


def inputs():
    """Per entry, inputs whose weighted sum Σ A^(T-1-t) x_t cancels to 1e-12 of its terms: an ill-conditioned
    gradient for the recurrence's weight."""
    x = torch.randn(STEPS, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    powers = A ** torch.arange(STEPS - 1, -1, -1, dtype=torch.float64)
    x[-1] -= (powers[:, None] * x).sum(0) - 1e-12 * (powers[:, None] * x).abs().sum(0)
    return x, powers


def recurrence(w, x, tie):
    """The module: h <- A h + w x_t, step by step; ``tie`` adds w^2 where w / 3 >= w (1/3) (an exact tie at w = 1,
    both sides off the emulated grids)."""
    h = torch.zeros_like(w)
    for step in x:
        h = A * h + w * step
    return [h + torch.where(w / 3 >= w * (1 / 3), w * w, -w * w) if tie else h]


def closed_form(w, x, powers, planted, tie):
    """The graph: the same h_T as one weighted sum (another evaluation order), plus planted * w."""
    h = w * (powers[:, None] * x).sum(0) + planted * w
    return [h + torch.where(w * (1 / 3) >= w / 3, w * w, -w * w) if tie else h]


def verdict(planted=0.0, tie=False):
    """The float64 module-graph difference, its relative size, the emulated differences and `explained`'s verdict."""
    x, powers = inputs()
    w = torch.ones(4, dtype=torch.float64, requires_grad=True)
    projection = torch.ones(4, dtype=torch.float64)
    module = lambda: recurrence(w, x, tie)                          # noqa: E731
    graph = lambda: closed_form(w, x, powers, planted, tie)         # noqa: E731

    def gradient(run, *emulation):
        if emulation:
            return emulated_gradients(run, projection, [w], *emulation)[0]
        return torch.autograd.grad((run()[0] * projection).sum(), [w])[0]

    reference = gradient(module)
    difference = (reference - gradient(graph)).abs()
    runs = {lost: [gradient(module, seed, lost) - gradient(graph, seed, lost) for seed in range(SEEDS)]
            for lost in (FINE, COARSE)}
    return difference, difference / reference.abs(), runs, explained(difference, runs[FINE], runs[COARSE])


def roundoff(runs):
    """The pooled estimate of the float64 roundoff difference (`explained`'s sigma)."""
    scaled = [sample / 2 ** FINE for sample in runs[FINE]] + [sample / 2 ** COARSE for sample in runs[COARSE]]
    return torch.stack(scaled).square().mean(0).sqrt()


def test_a_recurrences_roundoff_past_the_base_budget_is_explained():
    _, relative, _, accepted = verdict()
    assert bool((relative > 1e-8).all()) and bool(accepted.all())


@pytest.mark.parametrize("multiple, accepted", [(0.5, True), (2.0, False)])
def test_a_planted_mismatch_inside_the_window_passes_and_outside_it_is_refused(multiple, accepted):
    """A mismatch of half the window (`WINDOW` times the estimated roundoff) passes: the stated limit; twice it is
    refused."""
    *_, runs, _ = verdict()
    _, relative, _, verdicts = verdict(planted=multiple * WINDOW * roundoff(runs))
    assert bool((relative > 1e-8).all()) and verdicts.tolist() == [accepted] * 4


def test_a_mismatch_beside_an_exact_tie_is_refused():
    """Emulation breaks the module's and the graph's exact tie independently: an O(1) difference at both precisions,
    which grows past the planted mismatch's acceptance by size alone but not along the roundoff line."""
    *_, runs, _ = verdict()
    difference, _, tied, verdicts = verdict(planted=2 * WINDOW * roundoff(runs), tie=True)
    assert bool((difference <= WINDOW * roundoff(tied)).all())         # within the window by size alone
    assert not bool(verdicts.any())
