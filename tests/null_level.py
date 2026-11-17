"""The exact level of the drawn p-value (1 + K) / (1 + N), K ~ Binomial(N, q) given an observed statistic of exact tail q."""
from fractions import Fraction
from math import comb


def _binomial_cdf(draws: int, q: Fraction, k: int) -> Fraction:
    return sum(comb(draws, j) * q ** j * (1 - q) ** (draws - j) for j in range(k + 1))


def level_excess(outcomes, draws: int, corrected: bool = True) -> Fraction:
    """The largest P(p <= alpha) - alpha over alpha = k / (1 + draws) (corrected) or k / draws (K / draws), the
    observed statistics given as (exact tail q, probability) pairs; <= 0 exactly when the level holds."""
    if corrected:
        return max(sum(m * _binomial_cdf(draws, q, k - 1) for q, m in outcomes) - Fraction(k, 1 + draws)
                   for k in range(1, draws + 2))
    return max(sum(m * _binomial_cdf(draws, q, k) for q, m in outcomes) - Fraction(k, draws)
               for k in range(1, draws + 1))
