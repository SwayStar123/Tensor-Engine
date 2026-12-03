"""Distributional constants shared by activation and loss primitives.

The exponent engine says how scales grow; exact unit scaling also needs constants such as the RMS of ``silu(z)`` for a
Gaussian ``z``. An activation's are read from its declared form (`Activation.gaussian_form`): closed forms, or arb
enclosures (`gaussian_forms`), each read to within one float spacing (`scalar_integrals.determined`), else refused.
"""
from __future__ import annotations

import functools
import math

import numpy as np

from . import claims
from .activations import ACTIVATIONS as REGISTRY
from .activations import function, numpy_functions
from .assumptions import Stated
from .errors import DerivationError
from .gaussian_forms import ABSOLUTE, FOURTH, MEAN, PRECISION, SQUARE, correlation, moment
from .scalar_integrals import determined

ACTIVATIONS = numpy_functions()      # name -> numpy function (`activations.ACTIVATIONS`)

DECLARED_FORMS = Stated(
    "declared activation forms",
    "an activation's Gaussian constants (moments, correlation maps: `constants`) are closed forms or arb enclosures of "
    "its declared form (`Activation.gaussian_form`); that the form and its derivative are the executed function and "
    "its autograd is checked on a grid (tests/test_o17_constants.py), not proved")


def _gaussian(fn: str):
    """The registry activation ``fn`` (a family member's key: `activations.key`) whose constants are read at a Gaussian
    input; a floored one (sqrt) has none: its input is floored, not Gaussian."""
    if REGISTRY[fn].floored:
        raise DerivationError(f"{fn}: no Gaussian-input constant: its input is floored at a positive constant "
                              "(`Activation.floored`), not Gaussian")
    return REGISTRY[fn]


def _numpy(fn: str):
    """The numpy function of ``fn`` (`activations.function`)."""
    return function(ACTIVATIONS, fn, lambda activation: activation.numpy)


def _form(fn: str, derivative: bool):
    """(form, growth bound (a, b, cap): |f| <= min(a + b |x|, cap)) of ``fn`` or its derivative, as declared."""
    a = _gaussian(fn)
    if derivative:
        return a.gaussian_form.derivative(), None if a.lipschitz is None else (a.lipschitz, 0.0, a.lipschitz)
    return a.gaussian_form, a.magnitude


def _named(fn: str, derivative: bool) -> str:
    return f"{fn}'" if derivative else fn


def _value(ball, what: str, scale: float | None = None) -> float:
    """The float nearest the ball's midpoint, within one spacing of the truth (`scalar_integrals.determined`; the
    spacing at ``scale``, absolute, else at the value: a correlation read at 1 keeps no relative guarantee near 0);
    refused where it is not finite or, read at its own value, is not a normal float (an under- or overflow, not 0)."""
    from flint import arb
    if not ball.is_finite():
        raise DerivationError(f"{what}: its enclosure is not finite")
    if scale is None and ball != 0 and not (2.2250738585072014e-308 <= abs(float(ball.mid())) < math.inf):
        raise DerivationError(f"{what}: {ball.str(6, radius=True)} is not a normal float")
    return determined(arb(ball), what, scale)


def _ball(fn: str, r: float, h, derivative: bool = False, root: bool = False):
    """The enclosure of E h(fn(x)) (or of fn'), x ~ N(0, r^2), r > 0, or (``root``) of its square root."""
    from flint import ctx
    with ctx.workprec(PRECISION):
        value = moment(*_form(fn, derivative), r, h)
        return value.sqrt() if root else value


def _moment(fn: str, r: float, h, derivative: bool = False) -> float:
    what = f"{_named(fn, derivative)} moment at input RMS {r}"
    if h is MEAN:      # read to the spacing at the RMS: a mean may be 0
        return _value(_ball(fn, r, h, derivative), what, _value(_ball(fn, r, SQUARE, derivative, root=True), what))
    return _value(_ball(fn, r, h, derivative), what)


def act_moment(fn: str, p: int, input_rms: float = 1.0) -> float:
    """E fn(x)^p for x ~ N(0, input_rms^2), p = 1, 2 or 4 (`_moment`)."""
    r = abs(input_rms)
    if r == 0:
        return float(_numpy(fn)(np.array(0.0))) ** p
    return _moment(fn, r, {1: MEAN, 2: SQUARE, 4: FOURTH}[p])


def act_rms(fn: str, input_rms: float = 1.0) -> float:
    """RMS of fn(x) for x ~ N(0, input_rms^2): an activation's declared second moment (`Activation.second_moment_claim`,
    e.g. relu: claims.ACT_RELU_FORWARD, E[relu(z)^2] = 1 / 2), else `act_moment`."""
    claim, r = _gaussian(fn).second_moment_claim, abs(input_rms)
    if claim is not None:
        return r * math.sqrt(float(getattr(claims, claim).value("second_moment")))
    if r == 0:
        return abs(float(_numpy(fn)(np.array(0.0))))
    return _value(_ball(fn, r, SQUARE, root=True), f"{fn} RMS at input RMS {r}")


def act_corr(fn: str, input_rms: float, rho: float) -> float:
    """Uncentred correlation E[f(x) f(y)] / E[f(x)^2] of fn at two positions whose Gaussian inputs
    (RMS input_rms) have correlation rho (`_correlation`)."""
    return _correlation(fn, input_rms, rho, False)


def _correlation(fn: str, input_rms: float, rho: float, derivative: bool) -> float:
    """C(rho) of fn or (``derivative``) its derivative: the arc-cosine / arc-sine kernel of a x + b |x| (floats), the
    constant map at zero input RMS, else the declared form's (`gaussian_forms.correlation`)."""
    if not -1 <= rho <= 1:
        raise ValueError(f"rho must be in [-1, 1], got {rho}")
    declared, r = _gaussian(fn), abs(input_rms)
    if r == 0:
        at_zero = declared.derivative_at_zero if derivative else float(_numpy(fn)(np.array(0.0)))
        if at_zero == 0:
            raise DerivationError(f"{fn}: the correlation is undefined at zero input RMS")
        return 1.0
    if rho == 1:
        return 1.0
    if declared.linear_halves is not None:
        return _halves_corr(declared.linear_halves, rho, derivative)
    what, square = f"{_named(fn, derivative)} correlation at input RMS {r}, rho {rho}", _ball(fn, r, SQUARE, derivative)
    if square == 0:
        raise DerivationError(f"{fn}: the correlation is undefined: its second moment is zero")
    if not square > 0:      # not finite (its integral did not converge), or holding 0
        raise DerivationError(f"{what}: the second moment is not enclosed away from 0")
    value = correlation(*_form(fn, derivative), r, rho)
    if not value.is_finite():
        raise DerivationError(f"{what}: not enclosed within the integrals' work budget (gaussian_forms.WORK)")
    return _value(value, what, 1.0)


def _halves_corr(slopes, rho: float, derivative: bool) -> float:
    """Arccosine kernel of a x + b |x|, or the arcsine kernel of a + b sign(x)."""
    negative, positive = slopes
    a, b = (positive + negative) / 2, (positive - negative) / 2
    if derivative:
        cross = a * a + b * b * 2 * math.asin(rho) / math.pi
    else:
        cross = a * a * rho + b * b * 2 * (math.sqrt((1 - rho) * (1 + rho)) + rho * math.asin(rho)) / math.pi
    return cross / (a * a + b * b)


class CorrelationMap:
    """rho -> `_correlation` of an activation (or its derivative), elementwise on arrays."""

    def __init__(self, fn: str, input_rms: float, derivative: bool):
        self.fn, self.input_rms, self.derivative = fn, input_rms, derivative

    def __call__(self, rho):
        values = np.asarray(rho, dtype=float)
        if values.ndim == 0:
            return _correlation(self.fn, self.input_rms, float(values), self.derivative)
        return np.array([_correlation(self.fn, self.input_rms, float(value), self.derivative)
                         for value in values.flat]).reshape(values.shape)


def act_corr_map(fn: str, input_rms: float, derivative: bool = False) -> CorrelationMap:
    """Forward or backward correlations (`CorrelationMap`)."""
    return CorrelationMap(fn, input_rms, derivative)


# ----- first-step coefficients (`step_constants`): the Gaussian expectations a backward pass and a step read ----------

def act_abs(fn: str, input_rms: float = 1.0) -> float:
    """E|fn(x)|, x ~ N(0, input_rms^2): the symmetric-law identity an activation declares (`Activation.abs_mean_claim`),
    else its form's (`_moment`)."""
    r = abs(input_rms)
    claim = _gaussian(fn).abs_mean_claim
    if claim is not None:
        return r * math.sqrt(2 / math.pi) / float(getattr(claims, claim).value("absolute_mean_divisor"))
    if r == 0:
        return abs(float(_numpy(fn)(np.array(0.0))))
    return _moment(fn, r, ABSOLUTE)


def _derivative_moment(fn: str, input_rms: float, power: int, h) -> float:
    """E h(fn'(x)) at x ~ N(0, input_rms^2): torch's derivative at 0 for a zero RMS, the two slopes of a x + b |x|,
    else the declared derivative's (`_moment`)."""
    declared, r = _gaussian(fn), abs(input_rms)
    if r == 0:
        return abs(declared.derivative_at_zero) ** power
    if declared.linear_halves is not None:
        return sum(abs(slope) ** power for slope in declared.linear_halves) / 2
    return _moment(fn, r, h, derivative=True)


def act_derivative_rms(fn: str, input_rms: float = 1.0) -> float:
    """sqrt E fn'(x)^2, x ~ N(0, input_rms^2) (`_derivative_moment`)."""
    return math.sqrt(_derivative_moment(fn, input_rms, 2, SQUARE))


def act_derivative_abs(fn: str, input_rms: float = 1.0) -> float:
    """E|fn'(x)| (`_derivative_moment`): the mean |.| of a gradient passed through it is its mean |.| times this
    (independent factors)."""
    return _derivative_moment(fn, input_rms, 1, ABSOLUTE)


def _kurtosis(fn: str, r: float, derivative: bool) -> float:
    """E f^4 / (E f^2)^2 of fn or fn' at input RMS r > 0, the ratio of the enclosures; refused where f is 0 a.s."""
    from flint import ctx
    if _ball(fn, r, SQUARE, derivative) == 0:
        raise DerivationError(f"{_named(fn, derivative)}: no kurtosis at input RMS {r}: it is 0 almost surely")
    with ctx.workprec(PRECISION):
        ratio = _ball(fn, r, FOURTH, derivative) / _ball(fn, r, SQUARE, derivative) ** 2
    return _value(ratio, f"{_named(fn, derivative)} kurtosis at input RMS {r}")


def act_kurtosis(fn: str, input_rms: float = 1.0) -> float:
    """E fn(x)^4 / (E fn(x)^2)^2 for x ~ N(0, input_rms^2): the kurtosis of an activation's output (3 for the
    identity); at zero input RMS a constant's, 1, and a Gaussian's, 3, for the constant 0 (the convention of an
    all-zero statistic)."""
    r = abs(input_rms)
    if r == 0:
        return 1.0 if float(_numpy(fn)(np.array(0.0))) else 3.0
    return _kurtosis(fn, r, False)


def act_derivative_kurtosis(fn: str, input_rms: float = 1.0) -> float:
    """E fn'(x)^4 / (E fn'(x)^2)^2 for x ~ N(0, input_rms^2): the kurtosis factor a gradient picks up passing back
    through an activation (independent factors multiply kurtoses; relu's 0/1 mask has 2); at zero input RMS a
    constant's, 1."""
    declared, r = _gaussian(fn), abs(input_rms)
    if r == 0:
        return 1.0
    if declared.linear_halves is not None:
        return _derivative_moment(fn, r, 4, FOURTH) / _derivative_moment(fn, r, 2, SQUARE) ** 2
    return _kurtosis(fn, r, True)


# A draw above this is not kept (a large vocabulary's would hold gigabytes): above ~400 classes at the default samples.
NORMALS_CACHE_BYTES = 64 << 20


def _draw(classes: int, samples: int) -> np.ndarray:
    return np.random.default_rng(0).standard_normal((samples, classes))


@functools.lru_cache(maxsize=2)
def _kept(classes: int, samples: int) -> np.ndarray:
    z = _draw(classes, samples)
    z.flags.writeable = False
    return z


def _normals(classes: int, samples: int) -> np.ndarray:
    """The fixed-seed standard normals `cross_entropy_gradient_ms` scales: read-only and shared across logit_rms up to
    ``NORMALS_CACHE_BYTES``, else drawn afresh."""
    return (_kept if 8 * samples * classes <= NORMALS_CACHE_BYTES else _draw)(classes, samples)


@functools.lru_cache(maxsize=64)
def cross_entropy_gradient_ms(classes: int, logit_rms: float = 0.0, samples: int = 20000) -> float:
    """Mean square per logit of the cross-entropy gradient p - onehot(y) at logits that are i.i.d. N(0, logit_rms^2) with a
    target independent of them: (E |p|^2 - 2 / V + 1) / V. At vanishing logits (a muP readout at init: the logit scale tends
    to 0) p is uniform and it is exactly (V - 1) / V^2 (claim `cross_entropy_uniform_gradient`); otherwise E |p|^2 by a
    fixed-seed Monte Carlo."""
    if classes == 1:
        return 0.0
    if logit_rms < 1e-6:
        return (classes - 1) / classes ** 2
    s = _normals(classes, samples) * logit_rms
    p = np.exp(s - s.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    return (float((p ** 2).sum(axis=1).mean()) - 2.0 / classes + 1.0) / classes


