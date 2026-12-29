"""Source specifications of the four derived RuleCheck inputs.

These fields are results of lower-level certificates, not general exemptions for the functions that
read them. Trace the certificate operands independently and charge any other lookup to the calling rule.
"""
from functools import partial
from types import SimpleNamespace

from tensor_engine import Mono, primitives
from tensor_engine.activations import ACTIVATIONS
from tensor_engine.primitives import act, base, keymask


class CoverageError(AssertionError):
    """An observation failure is never an expected rule refusal."""


def _range(regime, env):
    op = env.op
    x, = op.inputs
    return (ACTIVATIONS[op.attrs["fn"]].on_range is not None
            and act.input_regime(op.attrs["fn"], x) == regime)


def _floor(env):
    op = env.op
    bounds = [base.declared_base(t) for t in op.inputs]
    moment = primitives.of(op).eps_moment(op, [Mono()] * len(bounds), bounds)
    if moment is None:
        return False
    _, ratio, side, *_ = moment
    return ratio >= 1 and side in (base.EXACT, base.AT_MOST)


def diagonal(op, assumptions):
    # Reconstruct the one-mask projection from the graph-level certificate, independent of
    # the vocabulary lookup. The verified Gram exponent is the first component of a decision.
    grams = (assumptions.hidden_diagonals or ()) if assumptions is not None else ()
    decisions = {name: (gram,) for name, gram in grams}
    selected = keymask.derived_diagonals(SimpleNamespace(ops=(op,)), decisions)
    return next((gram for _, gram in selected), None)


FLAGS = {"subgaussian_input": partial(_range, act.SUBGAUSSIAN_LAW),
         "nonpositive_input": partial(_range, act.NONPOSITIVE_RANGE),
         "floor_bound": _floor}
