"""Exchange certificates: an exchange midpoint (`solve._order_choices`) trains exactly as every order's maximal point.

Each order's point must differ from the midpoint by an exact loss rescaling resting on nothing and moving no stream,
with covariant steps and every rule the midpoint's moved by that law (`rescaling.moved_rule`): then it is a gauge.
"""
from __future__ import annotations

from dataclasses import dataclass

from .assumptions import Stated
from .calculus import update_descriptors
from .errors import DerivationError
from .exponents import ONE, Mono
from .grades import Expression
from .parameterization import parameterize, refusal
from .rescaling import moved_rule
from .solve import Derivation, Exchange, derive_uncertified, exchange_orders, rescalings

COEFFICIENTS = ("multiplier", "init_std", "lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2")


@dataclass(frozen=True)
class Certificate:
    """The exchange of ``params`` certified for the updates ``descriptors`` (`update_descriptors`): rules rendered under
    other updates state ``stated`` again (`parameterize`)."""
    params: tuple[str, ...]
    descriptors: dict
    stated: Stated


def order_point(d: Derivation, optimizer, assumptions, init_independent_of, init, exchange: Exchange,
                order: int) -> Derivation:
    """``d``'s derivation (`derive_for` with its arguments) with ``exchange`` fixed at the ``order``-th order's
    maximal point instead of the mean."""
    token = exchange_orders.set({exchange.params: order})
    try:
        return derive_uncertified(d.source, optimizer, assumptions, init_independent_of, init)
    finally:
        exchange_orders.reset(token)


def certify(d: Derivation, optimizer, assumptions, init_independent_of, init) -> None:
    """Drop each of ``d.exchanges``' statements a `Certificate` shows is a gauge choice, recording the certificate, and
    why each other is not certified (`Derivation.uncertified_exchanges`)."""
    pending = [e for e in d.exchanges if e.stated in d.stated]
    if not pending:
        return
    if (error := refusal(d, optimizer)) is not None:
        d.uncertified_exchanges = {e.params: f"the midpoint renders no rules: {error}" for e in pending}
        return
    rules = parameterize(d, optimizer)
    laws = rescalings(d.graph)
    for exchange in pending:
        why = None
        for order in range(exchange.orders):
            try:
                other = order_point(d, optimizer, assumptions, init_independent_of, init, exchange, order)
            except DerivationError as error:
                why = f"order {order}'s point is not derived: {error}"
            else:
                why = _departure(d, rules, laws, other, optimizer, exchange)
            if why is not None:
                break
        if why is None:
            d.stated = tuple(s for s in d.stated if s != exchange.stated)
            d.exchange_certificates += (Certificate(exchange.params, update_descriptors(optimizer, d.params),
                                                    exchange.stated),)
        else:
            d.uncertified_exchanges[exchange.params] = why


def _departure(d: Derivation, rules: dict, laws, other: Derivation, optimizer, exchange: Exchange) -> str | None:
    """Why ``other`` may not train as ``d`` does (None: it does)."""
    shift = _moved_scales(d, other)
    if shift is None or not set(shift) <= set(exchange.params):
        return "its scales do not move as one rescaling of the exchanged parameters"
    if not laws.exact(shift) or laws.moves_stream(shift) or laws.rests_on(shift):
        return f"its move {shift} is no exact, stream-preserving, unconditional loss rescaling"
    if (error := refusal(other, optimizer)) is not None:
        return f"it renders no rules: {error}"
    moved = parameterize(other, optimizer)
    if moved.keys() != rules.keys():
        return "it rules other parameters"
    for name, rule in rules.items():
        if name not in shift:
            expected = {f: getattr(rule, f) for f in COEFFICIENTS}
        elif _covariant(optimizer, d.params[name]) and all(isinstance(getattr(rule, f), Mono | None)
                                                           for f in COEFFICIENTS):
            expected = moved_rule(rule, shift[name], optimizer, d.params[name])
        else:
            return f"{name}'s step is not covariant with its weight"
        if any(getattr(moved[name], f) != expected[f] for f in COEFFICIENTS):
            return f"{name}'s rule is not the midpoint's moved by its rescaling"
    return None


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
