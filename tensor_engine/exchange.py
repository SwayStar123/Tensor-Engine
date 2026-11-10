"""Exchange certificates: an exchange midpoint (`solve._order_choices`) trains exactly as every order's maximal point,
for the optimizer certified (per-parameter steps, no gradient processing across parameters: a global gradient-norm clip
would break it, and the engine models none).

The orders' maximal points differ from the midpoint by exact rescalings of the loss (`rescaling.Rescalings.exact`):
each traded parameter's init and update move by one scale c^m. A rescaling maps a training trajectory onto a
trajectory when each moved parameter's step moves with its weight: its gradient moves by c^-m, so a step exactly
homogeneous in the gradient and the weight (`grades`: one grade over every regime, its damped quantities one grade
too) moves by a fixed power of c, which its lr, eps and decoupled weight decay make up (`rescaling.moved_rule`).

`certify` re-derives at each order's maximal point (`order_point`) and checks, exactly, that the forward rescaling rests
on no stated rule and moves no stream, that each moved parameter's step is so covariant (no manifold, no step clip, no
gradient-coupled L2, its grades the ones its lr and eps rules read), and that every rule there is the midpoint's moved
by that law, the other rules and the multipliers unchanged. The midpoint is then a gauge choice, not an assumption: the
statement is dropped and the `Certificate` kept on the derivation. The rules are compared as `parameterize` renders
them (multiplier-free gauge, no schedule): the batch and duration factors read no scale once gradient-coupled L2 is
excluded (`sde.parameter_schedules`).
"""
from __future__ import annotations

from dataclasses import dataclass

from .assumptions import Stated
from .calculus import Optimizer
from .errors import DerivationError
from .exponents import ONE, Mono
from .grades import Expression
from .parameterization import parameterize
from .rescaling import moved_rule
from .solve import Derivation, Exchange, _derive_for, _exchange_orders, _rescalings

COEFFICIENTS = ("multiplier", "init_std", "lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2")


@dataclass(frozen=True)
class Certificate:
    """The exchange of ``params`` under ``optimizer`` alone (`parameterize` states ``stated`` for any other): each
    order's maximal point (the walk's first) as each moved parameter's scale over the midpoint's, every one checked to
    train as the midpoint does."""
    params: tuple[str, ...]
    optimizer: Optimizer
    stated: Stated
    shifts: tuple[dict[str, Mono], ...]


def order_point(d: Derivation, optimizer, assumptions, init_independent_of, init, exchange: Exchange,
                order: int) -> Derivation:
    """``d``'s derivation (`derive_for` with its arguments) with ``exchange`` fixed at the ``order``-th order's
    maximal point instead of the mean."""
    token = _exchange_orders.set({exchange.params: order})
    try:
        return _derive_for(d.source, optimizer, assumptions, init_independent_of, init)
    finally:
        _exchange_orders.reset(token)


def certify(d: Derivation, optimizer, assumptions, init_independent_of, init) -> None:
    """Drop each of ``d.exchanges``' statements a `Certificate` shows is a gauge choice, recording the certificate."""
    pending = [e for e in d.exchanges if e.stated in d.stated]
    if not pending:
        return
    try:
        rules = parameterize(d, optimizer)
    except (DerivationError, ValueError, NotImplementedError):     # nothing rendered certifies nothing
        return
    rescalings = _rescalings(d.graph)
    for exchange in pending:
        try:
            shifts = tuple(_shift(d, rules, rescalings, order_point(d, optimizer, assumptions, init_independent_of,
                                                                    init, exchange, order), optimizer, exchange)
                           for order in range(exchange.orders))
        except (DerivationError, ValueError, NotImplementedError):     # a point not derived certifies nothing
            continue
        if all(shift is not None for shift in shifts):
            d.stated = tuple(s for s in d.stated if s != exchange.stated)
            d.exchange_certificates += (Certificate(exchange.params, optimizer, exchange.stated, shifts),)


def _shift(d: Derivation, rules: dict, rescalings, other: Derivation, optimizer, exchange: Exchange) -> dict[str, Mono] | None:
    """Each moved parameter's scale at ``other`` over ``d``'s if ``other`` trains as ``d`` does, else None."""
    shift = _moved_scales(d, other)
    if shift is None or not set(shift) <= set(exchange.params) or not rescalings.exact(shift) \
            or rescalings.moves_stream(shift) or rescalings.rests_on(shift):
        return None
    moved = parameterize(other, optimizer)
    if moved.keys() != rules.keys():
        return None
    for name, rule in rules.items():
        if name not in shift:
            expected = {f: getattr(rule, f) for f in COEFFICIENTS}
        elif _covariant(optimizer, d.params[name]) and all(isinstance(getattr(rule, f), Mono | None)
                                                           for f in COEFFICIENTS):
            expected = moved_rule(rule, shift[name], optimizer, d.params[name])
        else:
            return None
        if any(getattr(moved[name], f) != expected[f] for f in COEFFICIENTS):
            return None
    return shift


def _moved_scales(d: Derivation, other: Derivation) -> dict[str, Mono] | None:
    """Each parameter's one scale move from ``d`` to ``other`` (its init, update and grown part together), the moved
    ones only; None where the multipliers, the numeric attributes or a parameter's parts do not move as one."""
    if other.factors != d.factors or other.numeric_scales != d.numeric_scales or other.scales.keys() != d.scales.keys():
        return None
    shift = {}
    for name, s in d.scales.items():
        pairs = [(a, getattr(other.scales[name], part)) for part, a in
                 (("sigma", s.sigma), ("mu", s.mu), ("grown", s.grown))]
        if any((a is None) != (b is None) for a, b in pairs):
            return None
        moves = {b - a for a, b in pairs if a is not None}
        if len(moves) > 1 or not all(isinstance(m, Mono) for m in moves):
            return None
        if moves - {ONE}:
            shift[name] = moves.pop()
    return shift


def _covariant(optimizer, r) -> bool:
    """Whether the parameter's step moves exactly with a rescaling of its weight as `rescaling.moved_rule` reads it:
    no manifold, clip or gradient-coupled L2; its step and damped quantities each of one grade (`grades`), whose
    gradient exponents are its `Optimizer.noise_powers` and weight exponents its weight-relative flag (step) and 0."""
    param, geometry = r.param, r.geometry
    transform = optimizer.transform_for(param, geometry)
    if optimizer.manifold_for(param, geometry) is not None or transform.clip_premise is not None \
            or optimizer.gradient_coupled_l2_for(param, geometry):
        return False
    output, damping = optimizer.records_for(param, geometry)
    degree, damped = optimizer.noise_powers(param, geometry)
    if not _graded(output, degree, 1 if transform.weight_relative else 0):
        return False
    if damping is None or damped is None:
        return damping is None and damped is None
    return all(_graded(quantity, damped, 0) for quantity in damping)


def _graded(expression: Expression, gradient, weight) -> bool:
    return expression.homogeneous and expression.grade.gradient == gradient and expression.grade.weight == weight

