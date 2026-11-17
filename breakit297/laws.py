"""Minimal law builders identical to tests/test_equivalents.py's _law/_lookup, importable on master too."""
import math
from tensor_engine.step_constants import Column, GradientLaw, Stat, dense_columns
from tensor_engine.use_kernels import Uses, coherence, equicorrelated

def law(rows, cols, uses, batch=None, rho=0.0, across=0.0, signals=0.0, row_profile=None, col_profile=None):
    x, delta = Stat(1.0, spectrum=col_profile), Stat(0.1, spectrum=row_profile)
    coh = None
    if batch:
        t = uses // batch
        coh = coherence(Uses(equicorrelated(t, rho), across), Uses(equicorrelated(t, signals), 0.0), batch)
    return GradientLaw(rows, dense_columns(cols, uses, x), 1.0, delta, float(uses), True, x, coherence=coh)

def lookup(rows, energies):
    columns = tuple(Column(1, e, math.sqrt(e), 1.0 if e > 0 else 0.0) for e in energies)
    return GradientLaw(rows, columns, 1.0, Stat(0.1), float(sum(energies)), True, None)
