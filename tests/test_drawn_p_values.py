"""`validate._p_values`, the drawn p-value (1 + K) / (1 + N) the exact nulls fall back to: its rule as shipped, and its
level averaged over a uniformly random seed (a fixed seed gives a deterministic p-value, no conditional level)."""
import numpy as np

from tensor_engine.validate import _p_values
from tests.test_uniform_ids import _enumerated

DRAWS = 9
SEEDS = 40


def _draw_of(values):
    return lambda rng, n: np.asarray(values[:n], dtype=float)


def test_the_shipped_rule_counts_ties_in_both_tails_and_adds_one():
    """K draws at or above the observed 0 (ties count), the rest below: p_upper = (1 + K) / (1 + N), and the lower
    tail counts the draws at or below it; the uncorrected K / N would read 0 at K = 0."""
    for k in range(DRAWS + 1):
        upper, lower = _p_values(0.0, _draw_of([0.0] * k + [-1.0] * (DRAWS - k)), 1, DRAWS)
        assert (upper, lower) == ((1 + k) / (1 + DRAWS), (1 + DRAWS) / (1 + DRAWS))
        upper, lower = _p_values(0.0, _draw_of([1.0] * k + [0.0] * (DRAWS - k)), 1, DRAWS)
        assert (upper, lower) == ((1 + DRAWS) / (1 + DRAWS), (1 + DRAWS - k) / (1 + DRAWS))
    assert _p_values(1.0, _draw_of([1.0 - 1e-13] * DRAWS), 1, DRAWS, slack=1e-12)[0] == 1.0


def test_the_seed_changes_the_draws_and_is_named():
    def draw(rng, n):
        return rng.standard_normal(n)
    one, other = _p_values(0.0, draw, 1, 99, seed=0), _p_values(0.0, draw, 1, 99, seed=1)
    assert one[0].method == "seed-0 draw of 99" and other[0].method == "seed-1 draw of 99" and one != other


def _collisions_of_six_over_three(rng, n):
    ids = rng.integers(0, 3, (n, 6))
    return sum(ids[:, i] == ids[:, j] for i in range(6) for j in range(i + 1, 6))


def test_the_shipped_p_value_has_exact_level_averaged_over_a_random_seed():
    """Collision counts of 6 ids over 3, every id vector, N = 9, a fresh seed per (vector, seed): P(p <= k / (1 + N))
    - k / (1 + N) stays within four sds of 0, while the uncorrected K / N rule read off the same draws exceeds it at
    k / N by more (the exact excess is 0.019 at the worst alpha)."""
    counts = _enumerated(6, 3)[1]
    p = np.array([_p_values(c, _collisions_of_six_over_three, 6, DRAWS, seed=i * SEEDS + s)[0]
                  for i, c in enumerate(counts) for s in range(SEEDS)])
    k_over_n = (p * (1 + DRAWS) - 1) / DRAWS
    sd = np.sqrt(0.25 / p.size)
    corrected = max(np.mean(p <= a + 1e-12) - a for a in np.arange(1, DRAWS + 2) / (1 + DRAWS))
    uncorrected = max(np.mean(k_over_n <= a + 1e-12) - a for a in np.arange(1, DRAWS + 1) / DRAWS)
    assert corrected <= 4 * sd < uncorrected
