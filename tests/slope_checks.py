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
    slope, se, cut = validate._fit(np.log(np.array(ratios, dtype=float)), per_ratio_seeds, power)
    return Check(quantity, name, engine, slope, se, len(per_ratio_seeds[0]), cut=cut, **kwargs)
