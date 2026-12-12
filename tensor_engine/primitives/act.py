"""act: an elementwise nonlinearity phi(x), named by ``fn`` in the activation registry (`activations.py`)."""
from __future__ import annotations

import functools
import math
from dataclasses import replace
from fractions import Fraction

import numpy as np

from .. import claims, provenance, rulelang, rules
from ..along import INDEPENDENT, Along
from ..activations import ACTIVATIONS, key, member
from ..assumptions import (ACT_ZEROS_IN_RANGE, Stated, bounded_data, bounded_input_range, nonpositive_input,
                           positive_input_floor, subgaussian_input)
from ..capture import Law
from ..constants import exact_second_moment
from ..errors import DerivationError
from ..exponents import ONE, mono_max
from ..graph import Graph, Tensor
from ..lipschitz import OpBound, const, least, no_rule
from ..netsor import Nonlin, Outside
from ..overlap import Carry, Role
from ..rulelang import Case, Input, Str, Var, claim, present
from ..uniform_value import ZERO_VALUE
from ..vanish import NONE, UNDECIDED, act_zero_set
from ..index_maps import position_wise
from .base import (first_order, ALL, BOUNDED, CARRIES, NARROWED, NONNEGATIVE, POSITIVE, ZERO, BaseValue,
                   ConditionalMean, Dependence, centred_write,
                   Primitive, Sums, Tail, bounded, data_premises, entry_floor, entry_tail, own_first, passes, rescaled,
                   same_axes, sign_symmetric_draw, subgaussian, NONPOSITIVE, entry_ceiling)

FN = Str("fn")
NON_GAUSSIAN_ACT = Stated(
    "first-step non-Gaussian activation input",
    "A non-Gaussian input passes moments, not a Gaussian activation law. Integrate a carried activation up to "
    "scale; otherwise read homogeneous maps with sign independent of magnitude "
    "and other maps with a Gaussian matching mean and energy outside a known zero atom (unknown mean read zero). "
    "Marginal quadrature is checked excluding roundoff; use correlations and backward factors retain the Gaussian closure.")


SUBGAUSSIAN_INPUT = rulelang.Flag("subgaussian_input")     # `subgaussian_read`
NONPOSITIVE_INPUT = rulelang.Flag("nonpositive_input")     # `nonpositive_read`
BOUNDED_RANGE, NONPOSITIVE_RANGE, SUBGAUSSIAN_LAW = "bounded", "nonpositive", "subgaussian"    # `input_regime`
FLOORED = "floored"         # a floored activation's input (`Activation.floored`)


def executed(op) -> str:
    """The registry key of the function ``op`` executes (a family member at its parameter, `activations.key`)."""
    fn = op.attrs["fn"]
    parameter = ACTIVATIONS[fn].parameter
    return key(fn, {} if parameter is None or parameter.option not in op.attrs
               else {parameter.option: op.attrs[parameter.option]})


def range_claims(fn: str) -> tuple[str, ...]:
    """The names of ``fn``'s forward, Lipschitz and backward claims, which an on-range or floored activation's input
    premises name (`assumptions.bounded_input_range`, `positive_input_floor`; `subgaussian_input` names
    `subgaussian_claims` beside them)."""
    a = ACTIVATIONS[fn]
    return tuple(getattr(claims, c).name for c in (a.forward_claim, a.lipschitz_claim or "ACT_LIPSCHITZ",
                                                   a.backward_claim or "ACT_BACKWARD"))


def subgaussian_claims(fn: str) -> tuple[str, ...]:
    """The names of an on-range ``fn``'s forward, change and backward claims on a sub-Gaussian input
    (`Activation.subgaussian_claims`), which its rules cite there (`_by_fn`)."""
    return tuple(getattr(claims, c).name for c in ACTIVATIONS[fn].subgaussian_claims)


def nonpositive_claims(fn: str) -> tuple[str, ...]:
    """The names of an on-range ``fn``'s forward, change and backward claims on a nonpositive input
    (`Activation.nonpositive`), which its rules cite there (`_by_fn`)."""
    return tuple(getattr(claims, c).name for c in ACTIVATIONS[fn].nonpositive[2])


def input_regime(fn: str, x: Tensor) -> str | None:
    """The input law an on-range ``fn``'s rules read ``x`` under, lightest first: a bounded range at init
    (`entry_tail`), entries nonpositive at every step (`entry_ceiling`, where ``fn`` has claims there), a sub-Gaussian
    law at init (where it has claims for one); None for any other input, which no rule reads."""
    a, tail = ACTIVATIONS[fn], entry_tail(x)
    if bounded(tail):
        return BOUNDED_RANGE
    if a.nonpositive is not None and entry_ceiling(x) == NONPOSITIVE:
        return NONPOSITIVE_RANGE
    return SUBGAUSSIAN_LAW if subgaussian(tail) and a.subgaussian_claims is not None else None


def regimes(fn: str) -> tuple[str, ...]:
    """The input regimes ``fn``'s rules have a premise for (`regime_premise`): a floored one's floor, an on-range one's
    bounded range and, where it has claims there, a nonpositive input and a sub-Gaussian law."""
    a = ACTIVATIONS[fn]
    if a.floored:
        return (FLOORED,)
    if a.on_range is None:
        return ()
    return (BOUNDED_RANGE, *[NONPOSITIVE_RANGE] * (a.nonpositive is not None),
            *[SUBGAUSSIAN_LAW] * (a.subgaussian_claims is not None))


def regime_premise(regime: str, name: str, fn: str) -> Stated:
    """The premise ``fn``'s rules at op ``name`` read its input under in ``regime``."""
    if regime == FLOORED:
        return positive_input_floor(name, fn, range_claims(fn))
    if regime == NONPOSITIVE_RANGE:
        return nonpositive_input(name, fn, nonpositive_claims(fn))
    return (bounded_input_range if regime == BOUNDED_RANGE else subgaussian_input)(name, fn, range_claims(fn))


def per_op_premises(name: str) -> tuple[Stated, ...]:
    """Every premise an activation's rules can state at op ``name`` (`claims.rests.by_family`)."""
    return tuple(regime_premise(regime, name, fn) for fn in ACTIVATIONS for regime in regimes(fn))


def _range_premises(name: str, fn: str, x: Tensor) -> tuple[Stated, ...] | None:
    """The premises an on-range activation's rules read its input under (`Activation.on_range`, `input_regime`): a
    bounded range or a sub-Gaussian law at init, with the data assumptions that rests on (`data_premises`), or entries
    nonpositive at every step; a floored one's (`Activation.floored`): a positive floor (`entry_floor`). None for any
    other input, which no rule reads (`_unranged`)."""
    if ACTIVATIONS[fn].floored:
        return (regime_premise(FLOORED, name, fn),) if entry_floor(x) == POSITIVE else None
    regime = input_regime(fn, x)
    if regime is None:
        return None
    if regime == NONPOSITIVE_RANGE:
        return (regime_premise(regime, name, fn),)
    return (regime_premise(regime, name, fn), *map(bounded_data, data_premises(x)))


def _read(op, regime: str) -> bool:
    return ACTIVATIONS[op.attrs["fn"]].on_range is not None and input_regime(op.attrs["fn"], op.inputs[0]) == regime


def subgaussian_read(op) -> bool:
    """Whether an act op reads its input under `assumptions.subgaussian_input` (`_range_premises`): its rules then cite
    its sub-Gaussian claims in place of its range claims, whose statements hypothesise a bounded range (`_by_fn`)."""
    return _read(op, SUBGAUSSIAN_LAW)


def nonpositive_read(op) -> bool:
    """Whether an act op reads its input under `assumptions.nonpositive_input`: its rules then cite its claims on a
    nonpositive input (`Activation.nonpositive`, `_by_fn`)."""
    return _read(op, NONPOSITIVE_RANGE)


def capped(x: Tensor) -> bool:
    """Whether an activation with a cap (`Activation.magnitude`), or an on-range one of an input kept nonpositive
    (`nonpositive_read`), produces ``x``: its entries are bounded at every size and step, whatever its input's training
    does (a bounded range at init, `entry_tail`, may drift)."""
    op = x.producer
    return op is not None and op.kind == Act.kind and (_cap(op.attrs["fn"]) is not None or nonpositive_read(op))


def _cap(fn: str) -> float | None:
    magnitude = ACTIVATIONS[fn].magnitude
    return None if magnitude is None else magnitude[2]


def _unranged(name: str, fn: str, x: Tensor) -> str:
    if ACTIVATIONS[fn].floored:
        return (f"{name}: {fn} is Lipschitz only on inputs at least a positive constant (its derivative blows up at "
                f"0), and the graph derives no positive floor for its input {x.name}: floor it, e.g. var + eps (a "
                "nonnegative value plus a positive constant) or a strictly positive activation of a capped "
                "activation's output, e.g. sigmoid(tanh(x)) (`primitives.base.entry_floor`)")
    return (f"{name}: {fn} is Lipschitz and bounded only on a bounded input range, and the graph derives neither a "
            f"bounded range nor a sub-Gaussian law at init for its input {x.name} (e.g. exp of an exp, of a random "
            "linear map or gain of an unbounded input (stacked linear maps W2 W1 x: their exponential moments are "
            "infinite at small sizes, at every size for three), of a tied linear map, of a product of two unbounded "
            "factors, of a loaded buffer or a fixed projection by one, or of a growing sum of entries not independent "
            "along it: bounded data, a random parameter broadcast over the summed dims, or a sum or product of "
            "operands that share a random source), nor entries kept nonpositive at every step "
            "(`primitives.base.entry_ceiling`), so no rule reads it; bound the input first (e.g. through a tanh or a "
            "sigmoid) or keep it nonpositive (e.g. exp(-softplus(x)))")


def _ranged(fn: str) -> bool:
    """Whether ``fn``'s rules hold only on a derived input range (`Activation.on_range`, `Activation.floored`)."""
    return ACTIVATIONS[fn].on_range is not None or ACTIVATIONS[fn].floored


def _by_fn(table: tuple, read, body, which: int) -> Case:
    """One case per claim the activations name (``read(activation)``), each listing the activations that name it; an
    on-range one's reads its sub-Gaussian claim ``which`` (`Activation.subgaussian_claims`) on a sub-Gaussian input and
    its nonpositive one (`Activation.nonpositive`) on a nonpositive input instead, where its range claims do not hold
    (`subgaussian_read`, `nonpositive_read`)."""
    groups: dict = {}
    for fn, activation in table:
        sg, np_ = activation.subgaussian_claims, activation.nonpositive
        groups.setdefault((read(activation), None if sg is None else sg[which],
                           None if np_ is None else np_[2][which]), []).append(fn)

    def cases(name, sg, np_):
        out = body(name) if sg is None else rulelang.If(SUBGAUSSIAN_INPUT, body(sg), body(name))
        return out if np_ is None else rulelang.If(NONPOSITIVE_INPUT, body(np_), out)
    return Case(FN, tuple((tuple(fns), cases(*key)) for key, fns in groups.items()))


def _lipschitz_claim(fn: str):
    """The claim the delta rule reads for ``fn``."""
    return getattr(claims, ACTIVATIONS[fn].lipschitz_claim or "ACT_LIPSCHITZ")


@functools.cache
def _rule_set(table: tuple) -> rulelang.RuleSet:
    """The rules for the activations in ``table`` ((fn, `Activation`) pairs): an activation's own claims
    (`Activation.forward_claim`, ``lipschitz_claim``, ``backward_claim``) or the shared ones."""
    is_bounded = rulelang.StrIn(FN, tuple(fn for fn, a in table if a.scale == "bounded_input"))
    regime = rulelang.If(is_bounded, rulelang.Regime(0, "input"), rulelang.NOTHING)
    bounded = rulelang.If(is_bounded, rulelang.If(rulelang.Absent(rulelang.DX), rulelang.NOTHING,
                                                  rulelang.Require(rulelang.DX, rulelang.BOUNDED_CHANGE)),
                          rulelang.NOTHING)
    return rulelang.RuleSet(
        "act",
        # no forward claim: output ~ input (identity; sin at an O(1) input)
        forward=rulelang.Do(regime, _by_fn(table, lambda a: a.forward_claim,
                                          lambda c: Input(0) if c is None else claim(c, x=Input(0)), 0)),
        delta=rulelang.Do(bounded, _by_fn(table, lambda a: a.lipschitz_claim or "ACT_LIPSCHITZ",
                                        lambda c: present(c, dx=rulelang.DX), 1)),
        backward=(_by_fn(table, lambda a: a.backward_claim or "ACT_BACKWARD", lambda c: claim(c, g=Var("grad")),
                         2),))


class _Registry:
    """The activation registry as last read and its rules (rebuilt only when the registry changed)."""
    snapshot: dict = {}
    rules: rulelang.RuleSet | None = None


def _registered() -> rulelang.RuleSet:
    """The rules for the registry as it is now (activations can be registered at run time; `claims` and the generated
    Lean rule cover the registry at import and generation time)."""
    if _Registry.rules is None or _Registry.snapshot != ACTIVATIONS:
        _Registry.snapshot, _Registry.rules = dict(ACTIVATIONS), _rule_set(tuple(sorted(ACTIVATIONS.items())))
    return _Registry.rules


class Act(BaseValue, ConditionalMean, Primitive):
    kind = "act"
    assumes = ()
    sums_operands = False
    gradient_order = first_order
    first_step_profile = CARRIES  # `Stat.profile`: elementwise
    elementwise = True
    equivariant = True
    unit_constant = True

    def keeps_entries(self, op):
        return False
    def base_value(self, op, bases, graph):
        """Its decided second moment (`constants.exact_second_moment`: E phi(y)^2 = c E y^2, ReLU's c = 1/2, leaky
        ReLU's (1 + s^2) / 2) at an input a fresh sign-symmetric draw makes symmetric; else not derived. The core
        decides c for a Gaussian y; for any symmetric y it is the pairing phi(y)^2 + phi(-y)^2 = 2 c y^2, stated only."""
        x = op.inputs[0].producer
        c = exact_second_moment(executed(op))
        if c is None or bases[0] is None or x is None or x.param is None or x.kind != "linear":
            return None
        if not sign_symmetric_draw(x):
            return None
        return bases[0].scaled(math.sqrt(c))._replace(centred=frozenset(), mean_over=frozenset())

    def conditional_mean(self, op, given):
        """f(y) + f(-y) = r (`Activation.reflection`, sigmoid's 1) at an input symmetric given ``given``
        (`centred_write`): E[f(y) | given] = r / 2."""
        r = ACTIVATIONS[executed(op)].reflection
        return None if r is None or centred_write(op.inputs[0], *given) is None else r / 2

    def vanishing_order(self, op, orders, n):
        """Entrywise, from the verified core's zero set of the activation's program on inputs in [-8, 8]
        (`vanish.act_zero_set`; the program assumed to be the executed function, `tests/test_gauss_quad.py`): infinite
        where it has no zero there, the input's order where its only zero is a simple one at 0 (|f(x)| >= c|x|); both
        rest on `ACT_ZEROS_IN_RANGE` (no zero or decay toward 0 beyond 8). Else (undecided, no program, no core)
        not derived."""
        verdict = act_zero_set(executed(op))
        if verdict == UNDECIDED:
            return None
        if ACT_ZEROS_IN_RANGE not in orders.stated:
            orders.stated.append(ACT_ZEROS_IN_RANGE)
        return math.inf if verdict == NONE else orders.of(op.inputs[0], n)

    def axis_links(self, op):
        return same_axes(op, [0])

    def index_map(self, op):
        return position_wise(op)

    @property
    def rule_set(self):
        return _registered()

    claims = _registered().claims()

    builders = ("act",)

    sums = Sums.NONE  # elementwise

    def copy_backward(self, op, xs, g, p, factor, a, numeric_scales, sym):
        grads = rules.backward(op, xs, g, p, factor, a)
        centered = [{}]
        for axis in sym.axes[0]:
            terms = []
            part = sym.centered.get(axis)
            if part is not None:
                terms.extend(rules.backward(op, xs, part, p, factor, a))
            dev = sym.devs[0].get(axis)
            activation = ACTIVATIONS[op.attrs["fn"]]
            if dev is not None and not activation.preserves_values:
                # Smooth phi' varies linearly in dx/x.  At a kink, a fraction dx/x of entries cross it, so the
                # RMS derivative difference is its square root (the input law has bounded density there).
                power = Fraction(1, 2) if activation.breakpoints else Fraction(1)
                terms.append(g + (dev - xs[0]) * power)
            centered[0][axis] = mono_max(terms) if terms else None
        return grads, centered

    @staticmethod
    def act(graph: Graph, x: Tensor, fn: str, name: str | None = None, **params) -> Tensor:
        """An elementwise nonlinearity from the activation registry (`activations.ACTIVATIONS`); ``params``: a family's
        parameter (leaky_relu's ``negative_slope``), in its range (`activations.member`)."""
        if fn not in ACTIVATIONS:
            raise ValueError(f"unsupported activation {fn!r}")
        fn, params = member(fn, params)     # an endpoint is the activation it equals, outside the range is refused
        name = name or f"{fn}({x.name})"
        if _ranged(fn) and _range_premises(name, fn, x) is None:
            raise DerivationError(_unranged(name, fn, x))
        return graph._op(Act.kind, (x,), x.dims, name, fn=fn, **params)

    def output_layout(self, op):
        return op.inputs[0].physical_layout

    def centred_mean(self, op):
        """A homogeneous phi has mean (phi(1) + phi(-1)) E|z| / 2 on any centred law, a share of its energy bounded
        below by the input's kurtosis (claims.ACT_HOMOGENEOUS_MEAN; ReLU on a Gaussian: 1 / pi)."""
        a = ACTIVATIONS[executed(op)]
        homogeneous = a.scale == "homogeneous" and a.numpy(1.0) + a.numpy(-1.0) != 0
        return "claims.ACT_HOMOGENEOUS_MEAN" if homogeneous else None

    def capture_law(self, op, laws, scales):
        """A frame or a mean passes; on a diffuse (centred, symmetric) law an odd phi keeps it centred, a homogeneous
        one with a mean (`centred_mean`) gives every coordinate that mean at any input scale, and any other phi with a
        nonzero Gaussian mean share (E phi)^2 / E phi^2 at its Theta(1) input does at that input."""
        if laws[0] is not Law.DIFFUSE:
            return laws[0]
        a = ACTIVATIONS[op.attrs["fn"]]
        if a.odd:
            return Law.DIFFUSE
        if a.scale == "homogeneous":
            return Law.MEAN if self.centred_mean(op) else Law.DIFFUSE
        if scales[op.inputs[0].name] != ONE:
            return Law.UNKNOWN
        return Law.MEAN if a.gaussian_mean_nonzero else Law.UNKNOWN

    def variant(self, op):
        # its rules differ (`_by_fn`)
        return op.attrs["fn"] + (" (subgaussian)" if subgaussian_read(op) else " (nonpositive)" if nonpositive_read(op)
                                 else "")

    def own_stated(self, op, assumptions=None):
        fn = op.attrs["fn"]
        regime = _lipschitz_claim(fn).regime        # what its delta claim's reading rests on
        own = super().own_stated(op, assumptions) + (() if regime is None else (regime,))
        if not _ranged(fn):
            return own
        premises = _range_premises(op.output.name, fn, op.inputs[0])
        if premises is None:     # a graph rewritten after its build (a freed multiplier)
            raise DerivationError(_unranged(op.output.name, fn, op.inputs[0]))
        return own + premises

    def entry_floor(self, op, floors):
        # at least a positive constant as its `Activation.positive_floor` says (sigmoid(-M), e^-M on an input a capped
        # activation bounds by M at every step, `capped`), else nonnegative as declared; sqrt keeps its input's floor
        a = ACTIVATIONS[op.attrs["fn"]]
        if a.floored:
            return floors[0]
        if a.positive_floor == "always" or a.positive_floor == "bounded_input" and capped(op.inputs[0]):
            return POSITIVE
        return NONNEGATIVE if a.nonnegative else None

    def entry_tail(self, op, tails):
        # |phi(x)| <= cap is bounded, independent as the input is (one scalar function per entry), as is an on-range phi
        # of a nonpositive input (exp x <= 1); |phi(x)| <= a + b |x| keeps the input's tail; an on-range phi keeps only
        # a bounded range otherwise (exp of a sub-Gaussian entry is lognormal-like)
        a = ACTIVATIONS[op.attrs["fn"]]
        if _cap(op.attrs["fn"]) is not None or nonpositive_read(op):
            return Tail(BOUNDED, frozenset() if tails[0] is None else tails[0].along)
        if a.on_range is not None:
            return tails[0] if bounded(tails[0]) else None
        return tails[0]

    def scalar_function(self, op):
        return ACTIVATIONS[op.attrs["fn"]].breakpoints

    def dead_entries(self, op):
        return bool(ACTIVATIONS[op.attrs["fn"]].flat)      # phi constant on a piece: phi' = 0 there

    def jet(self, op, xs):
        return xs[0].composed(ACTIVATIONS[op.attrs["fn"]].taylor)

    def contraction_certificate(self, op):
        return ACTIVATIONS[op.attrs["fn"]].float32_contraction

    def value_bounds(self, op):
        # a nonnegative activation capped in magnitude (its table's (a, b, cap), grid-checked in tests/test_lipschitz.py)
        fn = ACTIVATIONS[op.attrs["fn"]]
        cap = None if fn.magnitude is None else fn.magnitude[2]
        return (0.0, cap) if fn.nonnegative and cap is not None else None

    def value_preserving_inputs(self, op):
        return (0,) if ACTIVATIONS[op.attrs["fn"]].preserves_values else ()

    def held_coordinates(self, op, held):
        return held                         # each entry where it was

    def channel_law(self, op, inner):
        law = inner()
        return law if law is None or ACTIVATIONS[op.attrs["fn"]].preserves_values else law.mapped(op)

    def overlap_carry(self, op, i):
        return Carry(Role.SAME) if ACTIVATIONS[op.attrs["fn"]].preserves_values else None

    def order_preserving(self, op, dim):
        return ACTIVATIONS[op.attrs["fn"]].strictly_monotone

    def noncancelling(self, op):
        # positive entries: a strictly positive phi, or a floored one on its positive floor (sqrt(0) = 0)
        return ACTIVATIONS[op.attrs["fn"]].strictly_positive or entry_floor(op.output) == POSITIVE

    def invariance(self, op, out, copies):
        # an activation returning its input unchanged passes every change as it is
        return [passes(out, ALL if ACTIVATIONS[op.attrs["fn"]].preserves_values else ())]

    def rescaling(self, op):
        # a positively homogeneous activation (`activations.SCALE_CLASSES`): phi(c x) = c phi(x); the others pinned
        return rescaled(op, {0: 1} if ACTIVATIONS[op.attrs["fn"]].scale == "homogeneous" else {})

    def coherence_sign(self, op, own):
        """A monotone phi keeps each term's sign. A trained matrix reading its output has an own-update term that
        reads E[phi(h) phi(h')], >= 0 at every constant for a one-signed phi and for an odd one by pairing (proved at
        every depth for a strictly increasing C^1 phi, `claims.SOUNDNESS_STAGE1`; `assumptions.readout_coherence`)."""
        fn = op.attrs["fn"]
        a = ACTIVATIONS[fn]
        if not a.monotone:
            return f"{fn} is not monotone"
        if own and not (a.odd or a.one_signed):
            return f"{fn} feeds a trained matrix and is neither odd nor of one sign"
        return None

    def carried(self, op):
        return op.inputs

    def hidden_after(self, op, hidden):
        # phi(0) = 0, and phi may zero a visible weight too (relu); phi(-inf) is not -inf
        return NARROWED if hidden == ZERO and ACTIVATIONS[op.attrs["fn"]].zero_at_zero else None

    def dependence(self, op):
        # a function of its one input at each coordinate (the input's law: the activation rules' Gaussian reading)
        return Dependence()

    def own_gains(self, op):
        return own_first("taken at its slope at 0, an approximation (the slope's mean is not derived)")

    # ----- structural zeros: phi(x), with phi(0) and phi'(0) of the executed function (declared, `activations`) -----
    def forward_zero(self, op, z, pz):
        return z[0] and ACTIVATIONS[op.attrs["fn"]].zero_at_zero

    def forward_value(self, op, values, pz):
        # phi(c) on a flat piece (or at 0 with phi(0) == 0); elsewhere its exact value is not computed
        c, act = values[0], ACTIVATIONS[executed(op)]
        if self.forward_zero(op, [c is not None and c.zero], pz):
            return ZERO_VALUE
        if c is None or any(act.flat_value(x) is None for x, _ in c.points()):
            return None
        return c.through(lambda x: self.run(op, [x], None, None), Fraction(act.flat_value(c.exact)))

    def backward_zero(self, op, z, pz):
        return [False], None                # phi'(c) at a known value c, zero included: `flat_at`

    def flat_at(self, op, values, graph):
        # phi'(c) == 0 exactly and as executed in every dtype
        c, act = values[0], ACTIVATIONS[executed(op)]
        return [c is not None and all(act.derivative_vanishes(x, dtype) for x, dtype in c.points())], False

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)

    def init_parity(self, op, xs, sweep):
        return xs[0] if ACTIVATIONS[op.attrs["fn"]].odd else provenance.par_generic(xs[0])

    def odd_slots(self, op):
        return (0,) if ACTIVATIONS[op.attrs["fn"]].odd else ()

    # ----- Lipschitz certificate: entrywise |phi(x) - phi(x')| <= L |x - x'|, |phi(x)| <= min(a + b |x|, cap) ------
    def lipschitz_layouts(self, op):
        return True                    # entrywise

    def lipschitz(self, op, xs, weight, ctx):
        act, (x,) = ACTIVATIONS[op.attrs["fn"]], xs
        if act.floored:
            return no_rule(op, f"{op.attrs['fn']}'s constant 1 / (2 sqrt m) needs its input floor m, which the "
                               "certificate does not track")
        norm = "max" if x.norm == "max" else "rms"        # an entrywise bound holds in either; l1 is read as rms
        if nonpositive_read(op):
            # on x <= 0: |phi| and |phi'| at most their sups there (`Activation.nonpositive`)
            magnitude, slope, _ = act.nonpositive
            return OpBound((norm,), (const(slope),), const(magnitude), norm, also={"max": const(magnitude)})
        if act.on_range is not None:
            # the value-range certificate: on the ball |x| <= M of the input's max-norm bound, |phi| and |phi'| <= c(M)
            m = x.size_in("max")
            known = m.evaluate(dict.fromkeys(m.symbols(), math.inf))      # M whatever the weights and data
            overflow = act.overflow(ctx.dtype)
            if math.isfinite(known) and known >= overflow:
                return no_rule(op, f"{op.attrs['fn']}'s input range M = {known:g} reaches its {ctx.dtype} overflow "
                                   f"{overflow:.4g}: the executed output is inf")
            c = act.on_range(m)
            return OpBound((norm,), (c,), c, norm, also={} if norm == "max" else {"max": c})
        a, b, cap = act.magnitude

        def size(n):
            bound = a + b * x.size_in(n)
            return bound if cap is None else least(bound, cap)
        return OpBound((norm,), (const(act.lipschitz),), size(norm), norm, also={"max": size("max")})

    def netsor(self, op, ctx):
        """φ with the Lipschitz constant its Lipschitz claim states for the executed function (none: outside)."""
        fn = op.attrs["fn"]
        claim = _lipschitz_claim(fn)
        lipschitz = dict(claim.constants).get(f"lipschitz_{fn}")
        if lipschitz is None:
            return Outside(f"act {op.output.name!r}: claim {claim.name} states no Lipschitz constant for {fn!r}")
        phi0 = abs(float(ACTIVATIONS[executed(op)].numpy(0.0)))
        return Nonlin(executed(op), lipschitz, phi0, ACTIVATIONS[fn].homogeneity_claim)

    # ----- execution -----------------------------------------------------------------------------------------------
    def constants(self, op, step):
        c = step.constants[0]
        return self.run(op, [c.nan_to_num(0.0)], None, step.ctx).where(c.isfinite(), float("nan"))

    def run(self, op, xs, w, ctx):
        from .. import torch_ops
        return torch_ops.act(xs[0], executed(op))

    def predict(self, op, xs, ctx):
        from ..constants import act_corr, act_rms
        x, rho = xs[0]
        return act_rms(executed(op), x), act_corr(executed(op), x, rho)

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        from ..constants import act_corr_map, act_derivative_abs, act_derivative_kurtosis, act_derivative_rms
        from ..step_constants import PointMass, StepRule, mapped_signal, mapped_uses
        fn, r = executed(op), xs[0].rms
        if ACTIVATIONS[fn].preserves_values:
            return xs[0].pass_entries()
        z, hd = sc.uses_of(xs[0]), act_corr_map(fn, r, derivative=True)
        # Mehler takes correlations, not a position covariance with a non-unit diagonal.
        diag = np.diag(z.within)
        if not np.allclose(diag, 1, atol=1e-12, rtol=0):
            scales = np.sqrt(np.outer(diag, diag))
            def correlation_matrix(m):
                return np.clip(np.divide(m, scales, out=np.zeros_like(scales), where=scales > 0), -1, 1)
            z = replace(z, within=correlation_matrix(z.within), across=correlation_matrix(z.across_matrix))

        def backward(g):
            # the backward map multiplies by fn'(x), independent of the gradient: ms x E fn'(z)^2, mean |.| x E |fn'(z)|,
            # kurtosis x the kurtosis of fn'(z), z ~ N(0, r^2); the correlation of two uses' gradients is multiplied by that of
            # their fn' factors (Mehler's map of the derivative), so a shared (mean) gradient keeps (E fn')^2 / E fn'^2 = hd(0)
            return (replace(mapped_signal(sc, g, z, hd, act_derivative_rms(fn, r), g.abs * act_derivative_abs(fn, r),
                                          g.kurt * act_derivative_kurtosis(fn, r)),
                            along=_derivative_along(hd, correlation, g.along), **radial(g)),)
        # the output's correlation across uses is the activation's Mehler map of its input's, and so is that of its
        # entries along fixed axes, about the activation's mean
        activation = ACTIVATIONS[op.attrs["fn"]]

        def radial(g):
            # (g o f'(x)) . x = g . f(x) for a positively homogeneous f, whose f'^2 and x^2 are independent (f' reads
            # the sign): the share is kept exactly, its lost direction now f(x)'s (oblique) unless f is the identity;
            # another activation's share is not derived
            if not g.projected:
                return {}
            if activation.scale != "homogeneous":
                return {"radial": None}
            return {"radial": g.radial, "oblique": g.oblique or not activation.preserves_values}
        h, correlation = act_corr_map(fn, r), _input_correlation(xs[0].along)
        x = xs[0]
        if not x.gaussian_entry:
            sc.state(NON_GAUSSIAN_ACT)
        mean, moments = _mapped_moments(fn, x)
        uses = mapped_uses(z, h)
        if x.position_parts and moments["rms"]:
            sizes = np.concatenate([np.full(p.positions, p.rms) for p in moments["position_parts"]])
            weights = np.outer(sizes, sizes) / np.mean(sizes ** 2)
            uses = replace(uses, within=uses.within * weights, across=uses.across_matrix * weights,
                           spread_within=None if uses.spread_within is None else uses.spread_within * weights ** 2,
                           spread_across=uses.spread_across_matrix * weights ** 2)
        # each input atom moves to f(its value): an RMS floor f(0)^2 from an atom at 0, else 0; a zero piece
        # adds its Gaussian mass under the input law to the entries' (`Stat.atom`); a gated statistic keeps its
        # per-use factors
        at_zero = float(activation.numpy(np.zeros(()))) ** 2
        atom, row_atom = (None if a is None else replace(a, floor=at_zero if a.zero else 0.0,
                                                         zero=a.zero and at_zero == 0.0)
                          for a in (xs[0].atom, xs[0].row_atom))
        if activation.zero_pieces and r > 0:
            share = sum(0.5 * (math.erf(hi / (r * math.sqrt(2))) - math.erf(lo / (r * math.sqrt(2))))
                        for lo, hi in activation.zero_pieces)
            held = 0.0 if atom is None else atom.mass
            atom = PointMass(held + (1.0 - held) * share, zero=atom is None or atom.zero)
        return StepRule(backward, **moments, uses=uses, structured=True,
                        along=_forward_along(x.along, correlation, h, mean), atom=atom, row_atom=row_atom)

    def limit(self, op, model, xs, layer, name):
        """The map expanded in r."""
        return model.smooth(model.fn(op), op, xs[0], model.act_axes(op.output), name)


def _mapped_moments(fn, x):
    """Apply the activation separately to distinct position laws before pooling their raw moments."""
    from ..constants import ActivationLaw, act_abs, act_moment, act_rms, mapped_moments
    from ..closed_forms import Exp
    from ..step_constants import Stat, position_moments

    f = ACTIVATIONS[fn]
    if x.position_parts:
        parts, total = [], 0.0
        for part in x.position_parts:
            mean, moments = _mapped_moments(fn, part)
            parts.append(Stat(**moments, positions=part.positions, along=Along(mean)))
            total += part.positions * moments["rms"] * mean
        mixture = position_moments(parts)
        return (total / (x.positions * mixture["rms"]) if mixture["rms"] else 0.0), mixture
    if not x.rms:
        y = float(f.numpy(np.zeros(())))
        return float(np.sign(y)), dict(rms=abs(y), abs_mean=abs(y), kurt=1.0 if y else 3.0)
    if x.gaussian_entry:
        rms = act_rms(fn, x.rms)
        mean = 0.0 if f.odd or not rms else act_moment(fn, 1, x.rms) / rms
        return mean, dict(rms=rms, **ActivationLaw(fn, x.rms).moments())

    mu = x.rms * (x.along.mean or 0.0) if x.along else 0.0
    if x.activation:
        inner, r = x.activation.fn, x.activation.unit_input
        scale = x.activation.sign * x.rms / act_rms(inner, r)
        m1, absolute, ms, fourth = mapped_moments(fn, 0.0, scale, inner, r)
    elif f.scale == "homogeneous":
        # f(X) = |X| f(sign X). The sign bias is E X / E|X| under independence.
        p = (1 + np.clip(mu / x.abs, -1.0, 1.0)) / 2 if x.abs else 0.5
        a, b = f.numpy(np.array([1.0, -1.0]))
        power = p * a * a + (1 - p) * b * b
        kurt = x.kurt * (p * a ** 4 + (1 - p) * b ** 4) / power ** 2 if power else 3.0
        rms = x.rms * math.sqrt(power)
        return (x.abs * (p * a + (1 - p) * b) / rms if rms else 0.0,
                dict(rms=rms, abs_mean=x.abs * (p * abs(a) + (1 - p) * abs(b)), kurt=kurt))
    else:
        q = 1 - x.atom.mass if x.atom and x.atom.zero else 1.0
        center = mu / q if q else 0.0
        sd = math.sqrt(max(0.0, x.rms ** 2 / q - center ** 2)) if q else 0.0
        if center or f.gaussian is Exp:
            live = mapped_moments(fn, center, sd, "identity", 1.0)
        else:
            live = (act_moment(fn, 1, sd), act_abs(fn, sd), act_moment(fn, 2, sd), act_moment(fn, 4, sd))
        y = float(f.numpy(np.zeros(())))
        m1, absolute, ms, fourth = (q * a + (1 - q) * b for a, b in zip(live, (y, abs(y), y ** 2, y ** 4)))
    rms = math.sqrt(ms)
    return (m1 / rms if rms else 0.0,
            dict(rms=rms, abs_mean=absolute, kurt=fourth / ms ** 2 if ms else 3.0))


_UNDERIVED = object()


def _input_correlation(along):
    """The correlation of an activation's zero-mean input entries along its fixed axes, for its Mehler maps (None:
    independent); `_UNDERIVED` where it is not derived, the entries have a derived nonzero mean (the maps read zero-mean
    inputs; a mean not derived is read zero, as the rule reads its input) or unequal variances."""
    if along is None or along.mean:
        return _UNDERIVED
    if along.cov is None:
        return None
    if not np.allclose(np.diag(along.cov), 1.0, rtol=0.0, atol=1e-12):
        return _UNDERIVED
    return along.cov


def _forward_along(along, correlation, h, mean):
    """The output's along: independent entries stay independent (their mean the activation's of a zero-mean input, not
    derived for a nonzero one); correlated ones take the Mehler map of their correlation, less its value at 0 (the
    squared mean, read from the same map: uncorrelated entries keep covariance exactly 0)."""
    if along is None:
        return None
    if along.cov is None:
        return Along() if along.mean else Along(mean)
    if correlation is _UNDERIVED:
        return None
    second, squared = h(correlation), h(0.0)
    np.fill_diagonal(second, 1.0)
    return Along(math.copysign(math.sqrt(squared), mean), second - squared)


def _derivative_along(hd, correlation, g):
    """The along of fn'(x) g: independent where g's entries are (the factors are independent of g), else g's
    covariance times the factors' Mehler map of the input's correlation (independent inputs: their mean, hd(0))."""
    if g is None:
        return None
    if g.cov is None:
        return INDEPENDENT
    if correlation is _UNDERIVED:
        return None
    size = len(g.cov)
    factor = hd(np.eye(size) if correlation is None else correlation)
    np.fill_diagonal(factor, 1.0)
    return Along(0.0, factor * g.cov)
