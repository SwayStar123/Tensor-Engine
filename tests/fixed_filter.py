"""Where a fixed filter's first moment changes side (`sde._filtered_side`), for tests placing a scale on one side."""
from dataclasses import replace
from fractions import Fraction

from tensor_engine import TrainingScale, calculus
from tensor_engine.calculus import transform_rule_data
from tensor_engine.sde import _filter_sums

WEAK = TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))


def threshold(transform, betas=None) -> float | None:
    """sqrt(S2) / S1: the per-step A/sigma above which ``transform``'s fixed filter is mean-dominated (`sde`'s exact
    sums at ``betas``); None where they are not available."""
    sums = _filter_sums(transform_rule_data(transform) if isinstance(transform, calculus.Transform) else transform,
                        betas)
    return None if isinstance(sums, str) else float(sums[1]) ** 0.5 / float(sums[0])


def swept(scale: TrainingScale, axis: str = "tokens") -> TrainingScale:
    """``scale`` with ``axis``'s range doubled upward, a checked sweep: on the weak force A/sigma falls along tokens
    and rises along batch."""
    return replace(scale, axis_ranges=tuple((name, low, 2 * high if name == axis else high)
                                            for name, low, high in scale.axis_ranges))


def filtered_noise(transform, betas=None, scale=WEAK) -> TrainingScale:
    """``scale`` at half ``transform``'s threshold over a tokens sweep: its fixed filter's first moment
    noise-dominated as well, checked."""
    below = threshold(transform, betas)
    return scale if below is None else swept(replace(scale, mean_noise_ratio=below / 2, noise_asserted=False))
