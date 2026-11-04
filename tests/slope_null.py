"""Measured slopes on the user's module (`validate.module_conformance`) with tolerances from a calibrated null: the
spread of each slope over independent seed sets at the same widths."""
import numpy as np

from tensor_engine.validate import module_conformance

SETS = 4        # independent seed sets per null
SPREADS = 3     # band half-width in seed-set standard deviations


def slopes(build, example, traced, derivation, rules, optimizer, *, sets=SETS, seeds=2, ratios=(1, 2, 4), **kwargs):
    """{(quantity, name): (engine exponent, measured slopes, one per seed set)} along the trace's one axis."""
    (axis,) = traced.build_axes
    runs = [module_conformance(build, example, traced, derivation, rules, optimizer, ratios, seeds=seeds,
                               first_seed=seeds * k, **kwargs)[axis] for k in range(sets)]
    keys = {(c.quantity, c.name): c.engine for c in runs[0]}
    measured = {key: [next(c.measured for c in run if (c.quantity, c.name) == key) for run in runs] for key in keys}
    return {key: (keys[key], np.array(values)) for key, values in measured.items()}


def band(measured) -> float:
    """The null band of one slope: SPREADS standard deviations of its seed-set mean (the estimator's noise)."""
    return SPREADS * float(np.std(measured, ddof=1)) / np.sqrt(len(measured))
