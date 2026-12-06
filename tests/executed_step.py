"""A transform's step exponents read off its execution, independent of its rule (`Transform.entry`, ``eps``): on
float64 gradients of a matrix with n^fan_out rows and n^fan_in columns at two widths, the entry RMS of the first
step and the size of what it adds eps to (`damped.recording`), each with its degree in the gradient, measured by scaling
the gradient by an exact power of two. Exponents are snapped to the quarter grid every rule's exponents lie on, the
measurement asserted within an eighth of it."""
import math
from fractions import Fraction
from functools import cache

import torch

from tensor_engine.damped import recording
from tensor_engine.exponents import Mono

WIDTHS = (32, 128)
FIXED = 4           # the size of a fan that does not grow
SCALE = 2.0 ** 8    # the gradient scaling the degrees are read at
BETAS = (0.9, 0.99)


def _snapped(value: float) -> Fraction:
    snapped = Fraction(round(4 * value), 4)
    assert abs(value - snapped) < Fraction(1, 8), value
    return snapped


def _gradient(n: int, fan_in: Fraction, fan_out: Fraction) -> torch.Tensor:
    """A gradient of unit entry RMS with a flat spectrum over its full rank (the rules' `FLAT_SPECTRUM` reading)."""
    rows, cols = (round(n ** float(k)) if k else FIXED for k in (fan_out, fan_in))
    tall = torch.randn(max(rows, cols), min(rows, cols), generator=torch.Generator().manual_seed(0),
                       dtype=torch.float64)
    flat = torch.linalg.qr(tall).Q * math.sqrt(max(rows, cols))
    return flat if rows >= cols else flat.T


def _damped(transform, g) -> list[float]:
    """The sizes of what the step adds eps to, one per use (empty: no eps use)."""
    with recording() as found:
        transform.execute(g, {}, 1, BETAS, 1e-300)
    return [sizes.size() for _, sizes in found.events]


def _rms(transform, g) -> float:
    """The step's entry RMS at eps 1e-8 times what it is added to (at eps = 0 a rotated step divides by zero)."""
    eps = 1e-8 * min(_damped(transform, g), default=0.0)
    return transform.execute(g, {}, 1, BETAS, eps).pow(2).mean().sqrt().item()


def _exponent(values) -> Fraction:
    """The width exponent of values at `WIDTHS`."""
    return _snapped(math.log(values[1] / values[0]) / math.log(WIDTHS[1] / WIDTHS[0]))


def _degree(scaled: float, plain: float) -> Fraction:
    return _snapped(math.log(scaled / plain, SCALE))


def _one(exponents: set) -> Fraction:
    """The common exponent of every eps use (one eps tracks one scale: `Homogeneity.damped`)."""
    assert len(exponents) == 1, exponents
    return exponents.pop()


@cache
def _step(transform, fan_in: Fraction, fan_out: Fraction) -> tuple[Fraction, Fraction]:
    """(entry width exponent at unit gradient, gradient degree)."""
    grads = [_gradient(n, fan_in, fan_out) for n in WIDTHS]
    return _exponent([_rms(transform, g) for g in grads]), _degree(_rms(transform, SCALE * grads[0]),
                                                                    _rms(transform, grads[0]))


@cache
def _eps(transform, fan_in: Fraction, fan_out: Fraction) -> tuple[Fraction, Fraction] | None:
    """(width exponent at unit gradient, gradient degree) of what the step adds eps to; None: no eps use."""
    grads = [_gradient(n, fan_in, fan_out) for n in WIDTHS]
    sizes, scaled = [_damped(transform, g) for g in grads], _damped(transform, SCALE * grads[0])
    if not sizes[0]:
        return None
    return (_one({_exponent(pair) for pair in zip(*sizes, strict=True)}),
            _one({_degree(*pair) for pair in zip(scaled, sizes[0], strict=True)}))


def _width(fan: Mono) -> Fraction:
    assert fan.axes <= {"width"}, fan
    return fan.get("width")


def gradient_degree(transform, fan_in: Mono, fan_out: Mono) -> Fraction:
    """The executed step's degree in its gradient."""
    return _step(transform, _width(fan_in), _width(fan_out))[1]


def executed_lr_eps(optimizer, r, multiplier: Mono) -> tuple[Mono, Mono | None]:
    """The lr and eps the executed step asks for at ``r``'s derived scales (`ParamResult`), its stored gradient
    carrying ``multiplier``: lr moves the stored weight by mu over the step's entry at the gradient it is sized by (a
    step growing with the gradient: the run's peak), eps the size of what the step adds it to at the smallest
    gradient eps meets (`ParamResult.eps_gradient`). Fans: the gradient's stored columns (a lookup reads one)."""
    transform = optimizer.transform_for(r.param, r.geometry)
    fans = _width(r.geometry.read_fan_in), _width(r.param.fan_out)
    (entry, degree), damped = _step(transform, *fans), _eps(transform, *fans)
    sized = multiplier + (r.grad_peak if r.grad_peak is not None and degree > 0 else r.grad)
    lr = r.mu - multiplier - (Mono.of(width=entry) + sized * degree)
    if damped is None:
        return lr, None
    return lr, Mono.of(width=damped[0]) + (multiplier + (r.eps_gradient or r.grad)) * damped[1]
