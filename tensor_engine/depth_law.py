"""d6, the data-dependent decorrelation-driven depth discount: a closed-form depth factor on top of the exponent
solution (as `sde` sits on top for batch and duration).

At the horizon write coherence rho (`RUN_DEPTH_COHERENCE`: the Gram ratio of the blocks' accumulated writes) the
writes' Gram sum is Q(L) = L (1 + (L - 1) rho) over the L depth units of the stream (a unit's write is its block's
summed writes, each unit's write norm depth-free), and the maximal-update condition puts the per-block change at
Q(L)^-1/2, exactly iff the optimum's makeup ratio m* = s* / d* = c* H^1/2 is depth-free (`CONSTANT_MAKEUP_RATIO`)
in the gauge (`_structure`): L^-1/2 at rho = 0,
L^-1 / rho^1/2 past L* = (1 - rho) / rho. The exponent solution has the two ends: the blocks' changes summed
independently (`Coherence.INDEPENDENT`, a sum L^1/2) and coherently (the default, a sum L). Each coefficient's depth
exponent is affine in the sum's exponent (checked at the betas `INTERIOR`), so its factor at depth L is
L^e_ind (Q(L) / L)^(e_coh - e_ind) = L^e_ind (1 + (L - 1) rho)^(e_coh - e_ind): the split between multiplier, init,
lr, eps and decay is the derivation's. The ratio replaces the depth part L^e of a coefficient's transfer, never
multiplies it.
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass, replace
from fractions import Fraction

from .assumptions import ASSERTED_DEPTH_COHERENCE, Beta, Coherence, NotDerived, Stated
from .certified import Arithmetic, Interval, exact_power, product, product_is_one, rounded, sign_of_log
from .errors import DerivationError
from .exponents import Envelope, Mono
from .param_geometry import param_geometry
from .parameterization import PRODUCT_COEFFICIENTS, Gauge, MultiplierFree, UnitInit, parameterize

OP_FACTOR = "op multiplier"             # the field of a derived op multiplier (`Derivation.factors`), keyed by its op
INTERIOR = (Beta("1/4"), Beta("1/2"), Beta("3/4"))      # the betas the affinity is checked at

RUN_DEPTH_COHERENCE = Stated(
    "run depth coherence",
    "On the target run, at its tuning horizon T, the blocks' accumulated writes U_l (each depth unit's whole write, "
    "init writes included, in the stream metric before the final norm) have the Gram ratio rho_T: Q_T = "
    "sum_l ||U_l||^2 (1 + (L - 1) rho_T), with sum_l ||U_l||^2 proportional to L: each unit's write norm per unit "
    "factor, over the trained embedding norm, depth-free, read at the transferred untuned factor (k = 0): read at the "
    "tuned factor, rho_T and the write norm return that factor itself, c* = s* ||E_T|| / (d~ Q_T^1/2) (d~ the raw "
    "per-unit-factor write RMS), so they cannot predict it. rho_T is that ratio, not a mean pair cosine and not a per-step "
    "coherence; it depends on T and is never reused along the duration axis. Along depth rho_T(L) = rho_0 (L / L0)^-g, "
    "with (rho_0, g) asserted and assumed equal on the base run (L0 its depth); for rho_0 > 0 and g >= 0 the sum's "
    "asymptotic exponent is max(1/2, 1 - g/2) (1/2 at rho_0 = 0), and a g < 0 (rho rising with depth) holds only "
    "while rho_T <= 1. g is asserted, never derived (a regular alpha = 1 limit has rho_T tend to a constant, g = 0), "
    "and the one-step coherence rho_1 is not rho_T (the floor rho_t >= rho_1 fails under finite-strength Adam). It "
    "replaces `trained depth coherence` (the L >> L* limit) in the law's report. A property of the run and of the "
    "base constants (retuning them re-asserts rho_0), not of the graph: supplied, never derived.")

CONSTANT_MAKEUP_RATIO = Stated(
    "constant optimum makeup ratio",
    "G1 (P150): at the tuned branch factor and the tuning horizon, m* = s* / d* is the same at every compared depth, s "
    "the trained stream's branch-to-embedding norm ratio before the final norm and d the per-unit-factor write RMS "
    "over the trained embedding norm. m = c H^1/2 identically (H = L (1 + (L - 1) rho_T) per unit write), so given "
    "rho_T at the tuned factor this premise is the law itself, not an independent one: m* depth-free iff c* is "
    "H^-1/2; the law reads rho_T at k = 0 instead, which agrees only where rho_T does not move with the factor. "
    "Sufficient: an optimizer-compatible reduction of the depths' runs onto one another (P150), which the graph "
    "cannot certify: a final-only loss with exchangeable blocks is not sufficient, and at one Gram the task can set "
    "the factor to L^-1/2 or L^0 (P142). A regular joint width-depth limit gives it to a relative O(1/L) in "
    "c_L H_L^1/2 (O(1/L0) in a transfer from a shallow base). Proved (P152) only for an untied pre-norm MLP stack at "
    "alpha = 1 (CompleteP's factors, Adam eps / (n L) outside the root), i.i.d. Gaussian W1, zero-init W2, one plain "
    "Adam step on one example, with a nondegenerate limiting risk minimum (assumed): O(1/L) uniformly in width. Open "
    "beyond it (two nonzero Gaussian matrices, T >= 2, attention). A property of the trained run: supplied, never "
    "derived. "
    "A user can check it by m-collapse (each depth's loss profile over m, m monotone in c, collapsing), a loss scan "
    "the engine does not ship. Executed on a pre-norm Adam GPT, rho_T read at k = 0 (findings 2026-11-29, -30): "
    "not separated from the rho = 0 end at L = 64, 9000 steps; rejected at 27000, the tuned factor at or past it.")

DENOMINATOR_FLOOR = Stated(
    "d6 denominator floor",
    "(H) (P153): every RMS-norm input on the training and held-out streams has RMS at least r0 > 0, uniformly in "
    "depth; without it d6's error can be O(L^-1/2), not O(L^-1), at ordinary Gaussian init. Supplied, never derived.")

SHALLOW_BASE_BIAS = Stated(
    "d6 shallow-base bias",
    "The transfer from the base depth L0 carries a relative error m*(L) / m*(L0) - 1, generically O(1/L0) even in a "
    "regular joint width-depth limit (P151); it cannot be identified from one base depth: undetermined, stated.")

REDUCTION_SCOPE = Stated(
    "d6 reduction scope",
    "The engine certifies only the optimizer half of G1's sufficient reduction (P151): depth-free init, the "
    "reduction's lr and eps per group (`DepthFactor.certified`). Its other conditions are the run's: zero initial "
    "moments and no global-norm clipping (which breaks it). Its proven scope is blocks acting through sum_l a theta_l, "
    "not serial untied stacks: there G1 stays a premise.")

UNNORMED_STREAM_READ = "d6 gauge: unnormed stream read"
SCALE_DEPENDENT_STEP = "d6 gauge: scale-dependent step"
INTERMEDIATE_READ = "d6 intermediate stream read"


@dataclass(frozen=True)
class RunCoherence:
    """The asserted (rho_0, g) of `RUN_DEPTH_COHERENCE`, exact rationals: rho_0 in [0, 1] at the base depth, the drift
    g of either sign (g = 0 an assertion, not a default)."""
    rho: Fraction
    drift: Fraction

    def __post_init__(self):
        for name in ("rho", "drift"):
            value = getattr(self, name)
            if isinstance(value, (bool, float)) or not isinstance(value, (int, Fraction)):
                raise ValueError(f"{name} must be an exact rational, not {value!r}")
            object.__setattr__(self, name, Fraction(value))
        if not 0 <= self.rho <= 1:
            raise ValueError(f"rho = {self.rho} is outside [0, 1]")

    def _operands(self, depth: float, base_depth: int) -> tuple[Fraction, Fraction, Fraction] | None:
        """rho_T = x y^g as (x, y, g); None where it is rho_0 itself."""
        if not all(d > 0 and not (isinstance(d, float) and math.isinf(d)) for d in (depth, base_depth)):
            raise ValueError("depths must be positive and finite")
        ratio = Fraction(depth) / base_depth
        return None if self.rho == 0 or self.drift == 0 or ratio == 1 else (self.rho, ratio, -self.drift)

    def admit(self, depth: float, base_depth: int) -> None:
        """ValueError where rho_T > 1 at ``depth`` (a positive drift below the base depth, a negative one above it),
        decided without rounding rho_T (`certified.sign_of_log`)."""
        if (operands := self._operands(depth, base_depth)) and sign_of_log(_terms(*operands)) > 0:
            raise ValueError("rho_T > 1 at the target depth under the asserted rho_0 and drift g")

    def at(self, depth: float, base_depth: int) -> float:
        """rho_T at ``depth``, admitted (`admit`) and rounded rigorously (`certified`); ValueError where undecided."""
        self.admit(depth, base_depth)
        operands = self._operands(depth, base_depth)
        return float(self.rho) if operands is None else product(_terms(*operands))



def _terms(x: Fraction, y: Fraction, g: Fraction) -> list[tuple[Fraction, Fraction]]:
    """x y^g as `certified` factors."""
    return [(x, Fraction(1)), (y, g)]


@dataclass(frozen=True)
class DepthFactor:
    """One coefficient's depth factor, target over base: L^e_ind (1 + (L - 1) rho)^(e_coh - e_ind). ``ratio``: its
    value at the asserted rho; None when rho is not asserted. ``bounds``: the smaller and the larger of the rho = 0
    and rho = 1 ratios (L / L0)^e_ind and (L / L0)^e_coh (sorted, not by end), the range of a depth-constant rho on
    both runs. ``rests_on``: the d6 premises it rests on beyond the derivation's own, none where e_ind = e_coh (no
    rho dependence); without them the factor is undetermined. ``certified``: None where the derivation certifies the
    optimizer half of G1's sufficient reduction for its parameter (`_optimizer_half`), else why not. A drift g > 1 or g < 0 can leave the bounds (the two
    runs' coherences then differ by more than the ends span)."""
    independent: Fraction       # e_ind, the depth exponent at rho = 0
    coherent: Fraction          # e_coh, the exponent rho > 0 recovers as L -> infinity
    ratio: float | None
    bounds: tuple[float, float]
    rests_on: tuple[Stated, ...]
    certified: str | None

    def at(self, depth: float, rho: float) -> float:
        """The factor at ``depth`` and coherence ``rho`` there (up to the base constant)."""
        return depth ** float(self.independent) * (1 + (depth - 1) * rho) ** float(self.coherent - self.independent)


@dataclass(frozen=True)
class DepthLaw:
    """Per (parameter, coefficient) and per (op, `OP_FACTOR`) of a derived multiplier, the depth factor; the
    coefficients some end leaves undetermined (no law), a refused rule's (`Rule.refused`) among them; what the law
    rests on: `CONSTANT_MAKEUP_RATIO` (without it every rho-dependent factor, bounds included, is undetermined), the run
    premise (when rho is asserted), the structure premises (`_structure`) and the premises the re-derived ends state
    beyond the user's derivation; and the derivation's refusals (`NotDerived`) and the ends' issues beyond its own,
    each labelled by its end. The user's `TRAINED_DEPTH_COHERENCE` is replaced (it is the L >> L* limit) and the ends'
    `ASSERTED_DEPTH_COHERENCE` left out (the law, not the user, sets their coherence)."""
    factors: dict[tuple[str, str], DepthFactor]
    undetermined: tuple[tuple[str, str], ...]
    rests_on: tuple[Stated, ...]
    issues: tuple[str, ...]


ABSENT = object()           # a coefficient that does not exist (a zero init, a frozen lr, no eps or decay)


def _exponents(d, optimizer, gauge: Gauge) -> dict:
    """``d``'s depth exponent per existing coefficient under ``gauge`` (None: undetermined)."""
    def depth(value, refused=()):
        return (ABSENT if value is None else None if refused else
                Fraction(value.get("depth")) if isinstance(value, (Mono, Envelope)) else None)
    exponents = {(name, f): depth(getattr(rule, f), rule.refused)        # a refused rule's: undetermined
                 for name, rule in parameterize(d, optimizer, gauge).items() for f in PRODUCT_COEFFICIENTS}
    exponents |= {(name, OP_FACTOR): depth(factor) for name, factor in d.factors.items()}
    return {k: e for k, e in exponents.items() if e is not ABSENT}


def _solution(derivation, optimizer, gauge: Gauge, how):
    """The derivation re-derived with the blocks' changes summed ``how``, and its depth exponent per existing
    coefficient (None: undetermined)."""
    from .solve import derive
    independent, init = derivation.derived_with
    d = derivation if how == derivation.assumptions.depth_coherence else derive(
        derivation.source, replace(derivation.assumptions, depth_coherence=how), independent, init, optimizer)
    return d, _exponents(d, optimizer, gauge)


def _depth_blocks(graph) -> list:
    """The representative blocks of the streams that grow along depth (`roles.blocks`)."""
    from .primitives import of
    from .roles import blocks
    return [b for b in blocks(graph).values() if of(b.stream.producer).stream_depth(b.stream.producer).get("depth")]


def _optimizer_half(ends: dict, optimizer) -> dict[tuple[str, str], str | None]:
    """Per factor key's (name, field) owner, (name, "param") or (name, `OP_FACTOR`): why the optimizer half of G1's
    sufficient reduction (P151) fails, or None where the derivation certifies it. In the unit-init gauge, where the
    depth factor sits on multipliers, at both ends: one branch-factor exponent e_a (the depth blocks' nonzero multiplier
    and op-multiplier exponents); every init depth-free; a depth block's parameter, whose gradient carries the factor,
    steps at lr L^(-k e_a) and eps L^(c e_a), k and c its step's gradient degree and eps grade
    (`Optimizer.homogeneity_for`: Adam's same lr and eps / L at e_a = -1, SGD's lr x L); any other parameter's lr and
    eps depth-free; and a decoupled decay's per-step product lr x decay depth-free."""
    out: dict[tuple[str, str], str | None] = {}
    for d in ends.values():
        graph, unit = d.graph, _exponents(d, optimizer, UnitInit())
        geometry = param_geometry(graph)
        inside = {op.param.name for b in _depth_blocks(graph) for op in b.ops if op.param is not None}
        factor = {e for (name, f), e in unit.items() if e and (f == OP_FACTOR or f == "multiplier" and name in inside)}
        owners = {(name, OP_FACTOR if f == OP_FACTOR else "param") for name, f in unit}
        if len(factor) != 1:
            return dict.fromkeys(owners, f"branch-factor exponents {sorted(map(str, factor))} are not one")
        (e_a,) = factor
        for (name, field), e in unit.items():
            owner = (name, OP_FACTOR if field == OP_FACTOR else "param")
            out.setdefault(owner, None)
            if field in (OP_FACTOR, "multiplier") and name in inside or field == OP_FACTOR:
                continue                        # the factor itself
            h = optimizer.homogeneity_for(graph.params[name], geometry[name])
            owned = name in inside
            if h is None:
                why = "its step has no one homogeneity"
            elif e is None or field == "weight_decay" and unit.get((name, "lr")) is None:
                why = f"{field} undetermined"
            else:
                need = (-h.gradient * e_a if owned and field == "lr" else
                        h.damped * e_a if owned and field == "eps" and h.damped is not None else
                        -unit[name, "lr"] if field == "weight_decay" else Fraction(0))
                why = None if e == need else f"{field} exponent {e}, the reduction's {need}"
            out[owner] = out[owner] or why
    return out


def _structure(graph, optimizer) -> tuple[Stated, ...]:
    """The premises the graph's structure leaves to d6, each naming what breaks the structure; none where the graph
    derives it. The gauge (P134c): every read of a stream state other than its updates ignores the state's scale
    (degree 0, or homogeneous into an output whose scale the loss ignores, `onset.loss_scale_invariant`) and every
    trained step is scale-invariant (gradient degree 0, `Optimizer.homogeneity_for`); with it the factor is exactly
    c* = s* ||E_T|| / (d~ Q_T^1/2), so `CONSTANT_MAKEUP_RATIO` is the one premise left. The terminal read: only the
    stream's end reaches the loss beside the stream (P142: a loss that selects what survives an intermediate
    normalised read sets the factor at a fixed Gram; that the loss does so through the end is a property of the run,
    never excluded by structure)."""
    from .onset import loss_scale_invariant, loss_upstream
    from .primitives import of
    invariant, upstream, geometry = loss_scale_invariant(graph), loss_upstream(graph), param_geometry(graph)
    unnormed, intermediate = {}, {}
    for block in _depth_blocks(graph):
        states = {id(t) for t in (block.stream, *(u.output for u in block.updates))}
        updates = {id(u) for u in block.updates}
        feeding = {id(t) for u in block.updates for t in u.inputs}
        for op in reversed(block.ops):
            if id(op.output) in feeding:
                feeding.update(id(t) for t in op.inputs)
        for op in graph.ops:
            for slot, t in enumerate(op.inputs):
                if id(t) not in states or id(op) in updates or of(op).stream_role == "start":
                    continue                    # a stream continued into the next one is not read
                rule = of(op).rescaling(op)
                if any(tie.get(slot) for tie in rule.ties) or (rule.degrees.get(slot, 0)
                                                               and op.output.name not in invariant):
                    unnormed[op.output.name] = None
                if t is not block.output and id(op.output) not in feeding and op.output.name in upstream:
                    intermediate[op.output.name] = None
    homogeneity = {name: optimizer.homogeneity_for(p, geometry[name]) for name, p in graph.params.items()
                   if p.trainable}
    steps = [name for name, h in homogeneity.items() if h is None or h.gradient != 0]
    out = []
    if unnormed:
        out.append(Stated(UNNORMED_STREAM_READ, f"{', '.join(unnormed)} read a stream state where their rules do not show "
                          "the read ignores its scale (degree 0, or homogeneous into an output whose scale the loss "
                          "ignores), so the branch factor is not shown to be the makeup's gauge and Q_T^-1/2 is not "
                          "exact on a constant makeup ratio: supplied, never derived."))
    if steps:
        out.append(Stated(SCALE_DEPENDENT_STEP, f"{', '.join(steps)} step at a gradient degree other than 0 (or "
                          "none), so the branch factor is not the makeup's gauge and Q_T^-1/2 is not exact on a "
                          "constant makeup ratio: supplied, never derived."))
    if intermediate:
        out.append(Stated(INTERMEDIATE_READ, f"{', '.join(intermediate)} read an intermediate stream state and reach "
                          "the loss beside the stream's end (an auxiliary or multi-token head on a mid-stack state, an "
                          "early exit): d6's known failure mechanism, the loss selecting what survives an "
                          "intermediate normalised read (P142), so a constant end makeup ratio does not give "
                          "Q_T^-1/2: supplied, never derived."))
    return tuple(out)


def _effective_writes(graph) -> Stated:
    """What rho_T is the Gram ratio of on this graph (P150, P151): each depth unit's writes (its block's, summed)
    carried by the realized linear stream maps to the input of the normaliser the loss reads the stream through, the
    embedding likewise; the factor stays H^-1/2, H = L (1 + (L - 1) rho_T), in those effective units, an identity along
    the realized trajectory. Chord: a normaliser on the stream itself (an update that renormalises, or a stream map
    through one, `roles.maps_stream`) makes the effective writes the realized chords h_(l+1) - h_l, not the raw writes.
    Transported: an update with operands beyond its stream and write (a hyper-connection's mixing), or ops between the
    stream's end and that normaliser (depth reads, collapses, skip merges), carry each write by their realized maps
    (a depth read of weights w: the weighted Gram (1 - rho) sum w^2 + rho (sum w)^2 over the embedding's w_0^2)."""
    from .onset import loss_upstream
    from .primitives import of
    from .roles import NORMALISER, maps_stream
    upstream, units, chords, carried = loss_upstream(graph), [], {}, {}
    for block in _depth_blocks(graph):
        own = {id(op) for op in block.ops}
        units.append(f"{block.stream.name}: {block.residuals} write(s) per unit")
        for u in block.updates:
            if of(u).renormalises_output(u) or len(u.inputs) == 2 and maps_stream(graph, u.inputs[1],
                                                                                  u.inputs[0]) == NORMALISER:
                chords[u.output.name] = None
            if len(u.inputs) > 2:
                carried[u.output.name] = None
        frontier = {id(block.output)}
        for op in graph.ops:
            for slot, t in enumerate(op.inputs):
                if id(t) not in frontier or id(op) in own or op.output.name not in upstream:
                    continue
                rule = of(op).rescaling(op)
                if not any(tie.get(slot) for tie in rule.ties) and not rule.degrees.get(slot, 0):
                    continue                        # the scale-invariant read: the walk ends here
                if of(op).stream_role is None:      # a later stream's start and updates carry it as they are
                    carried[op.output.name] = None
                frontier.add(id(op.output))
    form = "chord" if chords else "transported" if carried else "summed"
    how = {"chord": f"the realized chords h_(l+1) - h_l of the stream normalised at {', '.join(chords)} (raw-write "
                    "coherence does not give them)" + (f", carried by the realized maps of {', '.join(carried)}"
                                                       if carried else ""),
           "transported": f"each unit's writes carried by the realized maps of {', '.join(carried)} to the "
                          "normaliser's input, the embedding likewise",
           "summed": "each unit's summed writes as the normaliser reads them"}[form]
    return Stated("d6 effective writes", f"{form}: rho_T and the depth-free write norm of `run depth coherence` are "
                  f"read on {how} ({'; '.join(units)}); H is exact along the realized trajectory, not derived from "
                  "init.")


def _depth_units(graph) -> None:
    """Refuse a graph with no stream along depth, or whose growing streams are not counted in units of the depth axis
    (L^1)."""
    from .primitives import of
    if not any(of(op).stream_role == "start" and of(op).stream_depth(op).get("depth") for op in graph.ops):
        raise DerivationError("no stream grows along depth: d6 has no blocks to transfer (a stack must be traced "
                              "with its repeat unit as one block)")
    for op in graph.ops:
        if of(op).stream_role == "start" and of(op).stream_depth(op) not in (Mono(), Mono.of(depth=1)):
            raise DerivationError(f"stream {op.output.name} has depth {of(op).stream_depth(op)}: the law counts "
                                  "depth units L^1")


def _transfer(coherence: RunCoherence, base_depth: int, target_depth: int, e_ind: Fraction, e_coh: Fraction) -> float:
    """L^e_ind (1 + (L - 1) rho_T)^(e_coh - e_ind) over the same at L0 as one certified expression: its log
    e_ind ln r + (e_coh - e_ind) (ln S_L - ln S_0), r = L / L0, ln S = softplus(ln((L - 1) rho_0) - g ln r) (g = 0 at
    L0), rounded once (`certified.rounded`). A tie is decided exactly where S_L is rational (rho_T rational, or L = 1);
    at L > 1 an irrational rho_T has none (a power of S_L = 1 + c w, c > 0 and w an irrational power of
    (L / L0)^(1 / q), g = p / q, has a positive coefficient on a non-constant power of that radical, so the transfer is
    irrational)."""
    r = Fraction(target_depth, base_depth)
    if coherence.rho == 0 or e_coh == e_ind:
        return product([(r, e_ind)])
    shift = Fraction(1) if target_depth == 1 else exact_power(r, -coherence.drift)     # L = 1: S_L = 1
    s = None if shift is None else ((1 + (target_depth - 1) * coherence.rho * shift)
                                    / (1 + (base_depth - 1) * coherence.rho))

    def tie(m: Fraction) -> bool | None:
        return None if s is None else product_is_one([(r, e_ind), (s, e_coh - e_ind), (m, Fraction(-1))])

    def log_sum(a: Arithmetic, depth: int, drift: Fraction) -> Interval:
        if depth == 1:
            return a.value(Fraction(0))
        return a.softplus(a.sub(a.ln((depth - 1) * coherence.rho), a.mul(a.value(drift), a.ln(r))))

    def log(a: Arithmetic) -> Interval:
        sums = a.sub(log_sum(a, target_depth, coherence.drift), log_sum(a, base_depth, Fraction(0)))
        return a.add(a.mul(a.value(e_ind), a.ln(r)), a.mul(a.value(e_coh - e_ind), sums))
    return rounded(log, tie)


def depth_factors(derivation, optimizer, base_depth: int, target_depth: int, coherence: RunCoherence | None = None,
                  gauge: Gauge = MultiplierFree()) -> DepthLaw:
    """The depth factors of ``derivation``'s coefficients (under ``gauge``) from ``base_depth`` to ``target_depth``
    depth units."""
    if derivation.assumptions.depth_coherence != Coherence.ALIGNED:
        raise ValueError("the law reads both ends itself: derive with the default depth coherence")
    if min(base_depth, target_depth) < 1:
        raise ValueError(f"depths must be at least 1, not {base_depth}, {target_depth}")
    _depth_units(derivation.graph)
    ratio = Fraction(target_depth, base_depth)
    if coherence is not None:
        coherence.admit(target_depth, base_depth)
    ends = {how: _solution(derivation, optimizer, gauge, how)
            for how in (Coherence.ALIGNED, Coherence.INDEPENDENT) + INTERIOR}
    exponents = {how: found for how, (_, found) in ends.items()}
    keys = set().union(*exponents.values())
    if partial := sorted(k for k in keys if any(k not in found for found in exponents.values())):
        raise DerivationError(f"coefficients present at some ends of the blocks' change sum only: {partial}")
    undetermined = tuple(sorted(k for k in keys if any(found[k] is None for found in exponents.values())))
    coherent, independent = exponents[Coherence.ALIGNED], exponents[Coherence.INDEPENDENT]

    def affine(key, beta: Beta) -> bool:        # beta's exponent: the ends mixed with weight beta on the independent
        return exponents[beta][key] == (1 - beta.fraction) * coherent[key] + beta.fraction * independent[key]
    if not_affine := sorted(k for k in keys if k not in undetermined and not all(affine(k, b) for b in INTERIOR)):
        raise DerivationError(f"depth exponents not affine in the blocks' change sum, so no finite-depth law: "
                              f"{not_affine}")
    @functools.cache
    def bound(e: Fraction) -> float:
        return product([(ratio, e)])
    d6 = (CONSTANT_MAKEUP_RATIO, DENOMINATOR_FLOOR, SHALLOW_BASE_BIAS, REDUCTION_SCOPE) + (
        () if coherence is None else (RUN_DEPTH_COHERENCE,)) + (_effective_writes(derivation.graph),) + _structure(
        derivation.graph, optimizer)
    half = _optimizer_half({how: ends[how][0] for how in (Coherence.ALIGNED, Coherence.INDEPENDENT)}, optimizer)
    out = {}
    for key in sorted(keys - set(undetermined)):
        e_ind, e_coh = independent[key], coherent[key]
        limits = tuple(bound(e) for e in (e_ind, e_coh))
        factor = DepthFactor(e_ind, e_coh, None, (min(limits), max(limits)), d6 if e_ind != e_coh else (),
                             half.get((key[0], OP_FACTOR if key[1] == OP_FACTOR else "param"),
                                      "absent from the unit-init split"))
        if coherence is not None:
            factor = replace(factor, ratio=_transfer(coherence, base_depth, target_depth, e_ind, e_coh))
        out[key] = factor
    own = set(map(str, derivation.issues))
    extra = tuple(dict.fromkeys(s for d, _ in ends.values() for s in d.stated
                                if s not in derivation.stated and s != ASSERTED_DEPTH_COHERENCE))
    refused = tuple(str(issue) for issue in derivation.issues if isinstance(issue, NotDerived))
    issues = refused + tuple(dict.fromkeys(f"at depth coherence {how}: {issue}" for how, (d, _) in ends.items()
                                           for issue in d.issues if str(issue) not in own))
    moving = any(f.rests_on for f in out.values())
    return DepthLaw(out, undetermined, (d6 if moving else ()) + extra, issues)
