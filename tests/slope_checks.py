"""`Check`s for slopes `validate.conformance` does not form itself (a ratio of two tensors, the larger of two), built from
`validate.measure`'s per-seed data with the gate's own fit, so `validate.off` / `validate.fired` gate them."""
from __future__ import annotations

import numpy as np

from tensor_engine import validate
from tensor_engine.validate import Check


def slope_check(quantity: str, name: str, engine: float, ratios, per_ratio_seeds, power: int = 1, **kwargs) -> Check:
    """The check of ``engine`` against the log-log slope over ``ratios`` of a quantity with one value per seed at each
    ratio (``per_ratio_seeds``, seeds paired across ratios; ``power``: as `validate._POWER`); ``bound`` / ``expected`` /
    ``floor`` as `Check`."""
    f = validate.fit(np.log(np.array(ratios, dtype=float)), per_ratio_seeds, power)
    return Check(quantity, name, engine, f.slope, f.se, len(per_ratio_seeds[0]), **kwargs)


def ratio_seeds(graph, derivation, optimizer, axis: str, ratios, base: dict, quantity: str, num: str, den: str,
                **measure_kwargs) -> tuple[float, list]:
    """The derivation's slope of ``num`` over ``den`` (one RMS each of ``quantity``) along ``axis`` and the measured
    ratio per seed at each ratio (paired per seed)."""
    _, _, data, _ = validate.measure(graph, optimizer, axis, ratios, base, {}, derivation=derivation, **measure_kwargs)
    values = getattr(derivation, quantity)
    engine = validate.engine_slope(values[num] - values[den], axis, ratios)
    return engine, [[a / b for a, b in zip(data[r][(quantity, num)], data[r][(quantity, den)])] for r in ratios]


def ratio_check(graph, derivation, optimizer, axis: str, ratios, base: dict, quantity: str, num: str, den: str,
                **measure_kwargs) -> Check:
    """The measured slope of ``num`` over ``den`` along ``axis`` against the derivation's (`ratio_seeds`)."""
    engine, per_seed = ratio_seeds(graph, derivation, optimizer, axis, ratios, base, quantity, num, den,
                                   **measure_kwargs)
    return slope_check(quantity, f"{num} / {den}", engine, ratios, per_seed)


def paired_check(name: str, ratios, a: tuple[float, list], b: tuple[float, list]) -> Check:
    """The derived slope difference of two `ratio_seeds` reads ``a`` - ``b`` against the mean of the seeds' slope
    differences (seed i of each), its standard error their spread: a finite-size bias cancels where both reads carry it equally, so it
    is gated at no allowance (`Check.failure` at 0: the Student-t margin alone)."""
    x = np.log(np.array(ratios, dtype=float))
    diff = validate.seed_slopes(x, a[1], 1) - validate.seed_slopes(x, b[1], 1)
    return Check("forward", name, a[0] - b[0], float(diff.mean()), float(diff.std(ddof=1) / np.sqrt(len(diff))),
                 len(diff))
