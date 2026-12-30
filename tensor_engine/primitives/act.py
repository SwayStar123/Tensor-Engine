"""act: an elementwise nonlinearity phi(x), named by ``fn`` in the activation registry (`activations.py`)."""
from __future__ import annotations

from .. import claims, provenance
from ..activations import ACTIVATIONS, key, member
from ..assumptions import (Stated, bounded_data, bounded_input_range, nonpositive_input,
                           positive_input_floor, subgaussian_input)
from ..capture import Law
from ..errors import DerivationError
from ..exponents import ONE
from ..graph import Graph, Tensor
from ..defn import rules as exponents
from ..defn import term
from .base import (ALL, BOUNDED, POSITIVE,
                   Dependence, Primitive, Sums, Tail, bounded, data_premises, entry_floor, entry_tail, passes, rescaled,
                   subgaussian, NONPOSITIVE, entry_ceiling)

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
    (`Activation.subgaussian_claims`), which its rules cite there (`defn.rules._by_fn`)."""
    return tuple(getattr(claims, c).name for c in ACTIVATIONS[fn].subgaussian_claims)


def nonpositive_claims(fn: str) -> tuple[str, ...]:
    """The names of an on-range ``fn``'s forward, change and backward claims on a nonpositive input
    (`Activation.nonpositive`), which its rules cite there (`defn.rules._by_fn`)."""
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


# by regime: (the premise's factory, the claims it cites, the claims the rules read under it): the one table
# `regime_premise` and `regime_claims` read, so the premise an op states and the claims `rests.by_family` lists for it
# cannot differ
_UNDER = {FLOORED: (positive_input_floor, range_claims, range_claims),
          BOUNDED_RANGE: (bounded_input_range, range_claims, range_claims),
          NONPOSITIVE_RANGE: (nonpositive_input, nonpositive_claims, nonpositive_claims),
          SUBGAUSSIAN_LAW: (subgaussian_input, range_claims, subgaussian_claims)}


def regime_claims(regime: str, fn: str) -> tuple[str, ...]:
    """The claims ``fn``'s rules read under ``regime``'s premise."""
    return _UNDER[regime][2](fn)


def regime_premise(regime: str, name: str, fn: str) -> Stated:
    """The premise ``fn``'s rules at op ``name`` read its input under in ``regime``."""
    factory, cited, _ = _UNDER[regime]
    return factory(name, fn, cited(fn))


def per_op_claims() -> tuple[tuple[str, str], ...]:
    """(claim, family): each claim an activation's rules read under a per-op premise, sorted (`claims.rests.by_family`)."""
    return tuple(sorted({(claim, regime_premise(regime, "op", fn).family) for fn in ACTIVATIONS
                         for regime in regimes(fn) for claim in regime_claims(regime, fn)}))


def range_premises(name: str, fn: str, x: Tensor) -> tuple[Stated, ...] | None:
    """The premises an on-range activation's rules read its input under (`Activation.on_range`, `input_regime`): a
    bounded range or a sub-Gaussian law at init, with the data assumptions that rests on (`data_premises`), or entries
    nonpositive at every step; a floored one's: a structural floor or a stated floor on a nonnegative reduction.
    None for any other input, which no rule reads (`unranged`)."""
    if ACTIVATIONS[fn].floored:
        from ..defn.correspondence import reduction_input, single_support
        from ..defn.regions import floored_leaf
        if not floored_leaf(fn):
            return None
        if entry_floor(x) == POSITIVE:
            return (regime_premise(FLOORED, name, fn),)
        source = reduction_input(x)
        if (source is not None and entry_floor(source) is not None and entry_ceiling(source) is None
                and single_support(source)):
            return (positive_input_floor(name, fn, range_claims(fn), reduction=True),)
        return None
    regime = input_regime(fn, x)
    if regime is None:
        return None
    if regime == NONPOSITIVE_RANGE:
        return (regime_premise(regime, name, fn),)
    return (regime_premise(regime, name, fn), *map(bounded_data, data_premises(x)))


def _read(op, regime: str) -> bool:
    return ACTIVATIONS[op.attrs["fn"]].on_range is not None and input_regime(op.attrs["fn"], op.inputs[0]) == regime


def subgaussian_read(op) -> bool:
    """Whether an act op reads its input under `assumptions.subgaussian_input` (`range_premises`): its rules then cite
    its sub-Gaussian claims in place of its range claims, which require a bounded range (`defn.rules._by_fn`)."""
    return _read(op, SUBGAUSSIAN_LAW)


def nonpositive_read(op) -> bool:
    """Whether an act op reads its input under `assumptions.nonpositive_input`: its rules then cite its claims on a
    nonpositive input (`Activation.nonpositive`, `defn.rules._by_fn`)."""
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


def unranged(name: str, fn: str, x: Tensor) -> str:
    if ACTIVATIONS[fn].floored:
        from ..defn.correspondence import reduction_input, single_support
        from ..defn.regions import floored_leaf
        if not floored_leaf(fn):
            return f"{name}: need the verified core and the original {fn} implementation for its floor contract"
        if (source := reduction_input(x)) is not None and not single_support(source):
            return f"{name}: need a reduction floor on each surviving slice of {x.name}"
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


def ranged(fn: str) -> bool:
    """Whether ``fn``'s rules hold only on a derived input range (`Activation.on_range`, `Activation.floored`)."""
    return ACTIVATIONS[fn].on_range is not None or ACTIVATIONS[fn].floored


def lipschitz_claim(fn: str):
    """The claim the delta rule reads for ``fn``."""
    return getattr(claims, ACTIVATIONS[fn].lipschitz_claim or "ACT_LIPSCHITZ")


class _Registry:
    """The activation registry as last read and its rules (rebuilt only when the registry changed)."""
    snapshot: dict = {}
    rules: tuple | None = None


def _registered() -> tuple:
    """The rules for the registry as it is now (activations can be registered at run time; `claims` and the generated
    Lean rule cover the registry at import and generation time)."""
    if _Registry.rules is None or _Registry.snapshot != ACTIVATIONS:
        _Registry.snapshot, _Registry.rules = dict(ACTIVATIONS), exponents.declare("act", exponents.activation())
    return _Registry.rules


def _run(op, x):
    from .. import torch_ops        # the torch side: only on execution, so a derivation runs without torch
    return torch_ops.act(x, executed(op))


class Act(Primitive):
    kind = "act"
    _, assumes, own_stated = _registered()
    sums_operands = False
    equivariant = True
    unit_constant = True

    def defn(self, op):
        x = op.inputs[0]
        out = term.co(executed(op), term.Input(term.laid_out(x, term.features(x.dims)), 0))
        return term.Defn(out, lambda xs, w, ctx: _run(op, xs[0]), origins=(0,))

    @property
    def rule_set(self):
        return _registered()[0]

    claims = _registered()[0].claims()

    builders = ("act",)

    sums = Sums.NONE  # elementwise

    @staticmethod
    def act(graph: Graph, x: Tensor, fn: str, name: str | None = None, **params) -> Tensor:
        """An elementwise nonlinearity from the activation registry (`activations.ACTIVATIONS`); ``params``: a family's
        parameter (leaky_relu's ``negative_slope``), in its range (`activations.member`)."""
        if fn not in ACTIVATIONS:
            raise ValueError(f"unsupported activation {fn!r}")
        fn, params = member(fn, params)     # an endpoint is the activation it equals, outside the range is refused
        name = name or f"{fn}({x.name})"
        if ranged(fn) and range_premises(name, fn, x) is None:
            raise DerivationError(unranged(name, fn, x))
        return graph._op(Act.kind, (x,), x.dims, name, fn=fn, **params)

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

    def forward_value(self, op, values, pz):
        x, = values
        if x is not None and x.zero and ACTIVATIONS[executed(op)].floored:
            raise DerivationError(f"{op.output.name}: a zero input at onset contradicts the positive input floor")
        return super().forward_value(op, values, pz)

    def post_solve_premises(self, op, d, readers):
        from .. import core
        from ..defn.correspondence import reduction_input, single_support
        from ..defn.program import require
        stated = super().post_solve_premises(op, d, readers)
        x, = op.inputs
        if ACTIVATIONS[executed(op)].floored and entry_floor(x) != POSITIVE:
            source = reduction_input(x)
            out = self.defn(op).out
            require(source is not None and single_support(source, d), out,
                    "a reduction floor through changes of support at onset")
            require(core.le(ONE, d.forward[x.name]) is True, out,
                    "a nonshrinking initial statistic for the positive floor")
        return stated

    def invariance(self, op, out, copies):
        # an activation returning its input unchanged passes every change as it is
        return [passes(out, ALL if ACTIVATIONS[op.attrs["fn"]].preserves_values else ())]

    def rescaling(self, op):
        # a positively homogeneous activation (`activations.SCALE_CLASSES`): phi(c x) = c phi(x); the others pinned
        return rescaled(op, {0: 1} if ACTIVATIONS[op.attrs["fn"]].scale == "homogeneous" else {})

    def carried(self, op):
        return op.inputs

    def dependence(self, op):
        # a function of its one input at each coordinate (the input's law: the activation rules' Gaussian reading)
        return Dependence()

    def init_parity(self, op, xs, sweep):
        return xs[0] if ACTIVATIONS[op.attrs["fn"]].odd else provenance.par_generic(xs[0])


    def limit(self, op, model, xs, layer, name):
        """The map expanded in r."""
        return model.smooth(model.fn(op), op, xs[0], model.act_axes(op.output), name)

