"""Measured slopes on the user's module (`validate.module_conformance`) with tolerances from a calibrated null: the
spread of each slope over independent seed sets at the same widths."""
import numpy as np

from tensor_engine.validate import module_conformance

SETS = 4        # independent seed sets per null
SPREADS = 3     # band half-width in seed-set standard deviations


def slopes(build, example, traced, derivation, rules, optimizer, *, sets=SETS, seeds=2, ratios=(1, 2, 4), **kwargs):
    """{(quantity, name): (engine exponent, measured slopes, one per seed set)} along the trace's one axis, and the
    (quantity, name) pairs listed unobservable (``allow_unobservable``), the same in every seed set."""
    (axis,) = traced.build_axes
    results = [module_conformance(build, example, traced, derivation, rules, optimizer, ratios, seeds=seeds,
                                  first_seed=seeds * k, **kwargs) for k in range(sets)]
    hidden = [{(u.quantity, u.name) for u in result.unobservable} for result in results]
    assert all(h == hidden[0] for h in hidden), hidden
    runs = [result[axis] for result in results]
    keys = {(c.quantity, c.name): c.engine for c in runs[0]}
    measured = {key: [next(c.measured for c in run if (c.quantity, c.name) == key) for run in runs] for key in keys}
    return {key: (keys[key], np.array(values)) for key, values in measured.items()}, hidden[0]


def band(measured) -> float:
    """The null band of one slope: SPREADS standard deviations of its seed-set mean (the estimator's noise)."""
    return SPREADS * float(np.std(measured, ddof=1)) / np.sqrt(len(measured))


def lowered(*modules: str, quantities=("forward", "grad", "delta")) -> set[tuple[str, str]]:
    """The (quantity, name) pairs `module_conformance` lists unobservable for modules lowered to several ops (a biased
    Linear's or an affine norm's weight use; attention's scores and probabilities): what ``slopes`` must return."""
    return {(q, name) for q in quantities for name in modules}
