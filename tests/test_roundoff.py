"""Precision scaling (`roundoff`): emulated rounding, and roundoff told from a real difference on a recurrence."""
import math

import pytest
import torch

from tensor_engine import roundoff
from tensor_engine.roundoff import COARSE, FINE, PRECISIONS, SEEDS, Emulated, emulated_gradients, explained
from tests import bands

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
GAPS = 65536        # a near tie's comparisons, gaps spread over (0, 1e-9], made outside the emulation (off its grid)
LEVELS = 1 + torch.rand(GAPS, 1, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
LOWER = LEVELS - 1e-9 * torch.arange(1, GAPS + 1, dtype=torch.float64)[:, None] / GAPS


def inputs(entries):
    """Per entry, inputs whose weighted sum Σ A^(T-1-t) x_t cancels to 1e-12 of its terms: an ill-conditioned
    gradient for the recurrence's weight."""
    x = torch.randn(STEPS, entries, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    powers = A ** torch.arange(STEPS - 1, -1, -1, dtype=torch.float64)
    x[-1] -= (powers[:, None] * x).sum(0) - 1e-12 * (powers[:, None] * x).abs().sum(0)
    return x, powers


def decision(w, tie):
    """``tie`` "exact": w^2 or -w^2 by w / 3 >= w (1/3), equal at w = 1 and off the emulated grids. "near": w counted
    once per comparison w a >= w (a - g) won, the gaps g spread so that the flips grow like the noise (half the
    roundoff line's growth in RMS)."""
    if tie == "exact":
        return torch.where(w / 3 >= w * (1 / 3), w * w, -w * w)
    return torch.where(w * LEVELS >= w * LOWER, w, torch.zeros_like(w)).sum(0)


def recurrence(w, x, tie):
    """The module: h <- A h + w x_t, step by step."""
    h = torch.zeros_like(w)
    for step in x:
        h = A * h + w * step
    return [h if tie is None else h + decision(w, tie)]


def closed_form(w, x, powers, planted, tie):
    """The graph: the same h_T as one weighted sum (another evaluation order), plus planted * w."""
    h = w * (powers[:, None] * x).sum(0) + planted * w
    return [h if tie is None else h + decision(w, tie)]


def verdict(planted=0.0, tie=None, entries=4):
    """The float64 module-graph difference, its relative size, the emulated differences per precision and
    `explained`'s verdict (every entry examined)."""
    x, powers = inputs(entries)
    w = torch.ones(entries, dtype=torch.float64, requires_grad=True)
    projection = torch.ones(entries, dtype=torch.float64)
    module = lambda: recurrence(w, x, tie)                          # noqa: E731
    graph = lambda: closed_form(w, x, powers, planted, tie)         # noqa: E731

    def gradient(run, *emulation):
        if emulation:
            return emulated_gradients(run, projection, [w], *emulation)[0]
        return torch.autograd.grad((run()[0] * projection).sum(), [w])[0]

    reference = gradient(module)
    difference = (reference - gradient(graph)).abs()
    runs = {lost: [gradient(module, seed, lost) - gradient(graph, seed, lost) for seed in roundoff.seeds(lost)]
            for lost in PRECISIONS}
    return difference, difference / reference.abs(), runs, explained(difference, *runs.values(), entries)


def test_a_recurrences_roundoff_past_the_base_budget_is_explained():
    _, relative, _, accepted = verdict()
    assert bool((relative > 1e-8).all()) and bool(accepted.all())


@pytest.mark.parametrize("multiple, accepted", [(0.5, True), (2.0, False)])
def test_a_planted_mismatch_inside_the_window_passes_and_outside_it_is_refused(multiple, accepted):
    """A mismatch of half the window (`roundoff.window` times the estimated sigma) passes: the stated limit; twice it
    is refused."""
    *_, runs, _ = verdict()
    allowance = roundoff.window(roundoff.FALSE_REFUSAL / 4 / 2) * roundoff.sigma(*runs.values())
    _, relative, _, verdicts = verdict(planted=multiple * allowance)
    assert bool((relative > 1e-8).all()) and verdicts.tolist() == [accepted] * 4


def test_a_mismatch_beside_an_exact_tie_is_refused():
    """Emulation breaks the module's and the graph's exact tie independently: an O(1) difference at both precisions,
    which hides the planted mismatch in the window by size but does not grow along the roundoff line."""
    *_, runs, _ = verdict()
    allowance = roundoff.window(roundoff.FALSE_REFUSAL / 4 / 2) * roundoff.sigma(*runs.values())
    difference, _, tie_runs, verdicts = verdict(planted=2 * allowance, tie="exact")
    window = roundoff.window(roundoff.FALSE_REFUSAL / 4 / 2) * roundoff.sigma(*tie_runs.values())
    assert bool((difference <= window).all()) and not bool(verdicts.any())


def test_a_near_tie_growing_half_the_roundoff_line_is_refused():
    """Flips as many as the noise: the RMS grows by 2^6, not 2^12, over the two precisions."""
    _, _, tie_runs, verdicts = verdict(tie="near")
    assert bool((roundoff.growth(*tie_runs.values()) + 6).abs().max() < 1.5) and not bool(verdicts.any())


def exact_rms(scale, entries=4):
    """SEEDS draws per entry whose RMS is exactly ``scale``."""
    draws = torch.randn(SEEDS, entries, dtype=torch.float64, generator=torch.Generator().manual_seed(2))
    return list(draws / draws.square().mean(0).sqrt() * scale)


@pytest.mark.parametrize("offset, accepted", [(-0.1, True), (0.1, False)])
def test_growth_just_inside_the_band_passes_and_just_outside_is_refused(offset, accepted):
    """Fine and coarse runs whose growth is the band's edge ± 0.1 bits, below and above the line, the float64
    difference zero."""
    edge = roundoff.band(roundoff.FALSE_REFUSAL / 4 / 2) + offset
    for sign in (1, -1):
        fine, coarse = exact_rms(1.0), exact_rms(2.0 ** (COARSE - FINE + sign * edge))
        assert explained(torch.zeros(4, dtype=torch.float64), fine, coarse, 4).tolist() == [accepted] * 4


def test_null_calibration_over_thousands_of_roundoff_entries():
    """4000 roundoff-only entries: at a per-entry level of 0.1 the growth test refuses its nominal 0.05 (the F law,
    within the binomial band: 0.057 measured, the fine runs' differences being a few grid steps) and the window at most
    its 0.05; at `FALSE_REFUSAL` over all of them, none is refused."""
    entries, level = 4000, 0.1
    difference, _, runs, verdicts = verdict(entries=entries)
    growth_refused = float((roundoff.growth(*runs.values()).abs() > roundoff.band(level / 2)).double().mean())
    window_refused = float((difference > roundoff.window(level / 2) * roundoff.sigma(*runs.values())).double().mean())
    band = bands.proportion(entries, level / 2, tests=2)
    assert abs(growth_refused - level / 2) <= band and window_refused <= level / 2 + band
    assert bool(verdicts.all())


def test_the_two_precisions_draw_disjoint_seeds():
    assert [len(roundoff.seeds(lost)) for lost in PRECISIONS] == [SEEDS] * 2
    assert not set(roundoff.seeds(FINE)) & set(roundoff.seeds(COARSE))
