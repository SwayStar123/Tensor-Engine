"""Per-parameter Muon input-capture certificates derived from graph structure; see adam_clock_rule.md for the four obligations."""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .assumptions import Check, Choice, ExactRank, Stated, Unverifiable
from .claims.capture import CAPTURE_DESCENT, CAPTURE_FRAME, LEDGER_BOUND, LINEAR_MEAN_DECOMPOSITION, TIED_COHERENCE
from .errors import DerivationError
from .exponents import ONE, Mono, is_mono

if TYPE_CHECKING:
    from .graph import Graph
    from .param_geometry import ParamGeometry

BETAS = (0.9, 0.99)     # the group betas the ledger's filter is read at (`MOMENTUM_LEDGER`)


class Law(Choice):
    FRAME = "frame"           # supported on a fixed finite dictionary (position-wise of fixed-vocabulary lookups)
    MEAN = "mean"             # depends on the context, with a shared mean carrying a Theta(1) share of its energy
    DIFFUSE = "diffuse"       # depends on the context, its mean an O(1/n) share: no frame beyond the bulk
    UNKNOWN = "unknown"


def join(*laws: Law) -> Law:
    """Combine co-leading laws without assuming that their shared means do not cancel."""
    if Law.UNKNOWN in laws:
        return Law.UNKNOWN
    if all(law is Law.FRAME for law in laws):
        return Law.FRAME
    if sum(law in (Law.FRAME, Law.MEAN) for law in laws) > 1:
        return Law.UNKNOWN
    if Law.MEAN in laws or Law.FRAME in laws:
        return Law.MEAN
    return Law.DIFFUSE


def _leading(values, exponents):
    """Retain values whose exponents are not strictly dominated."""
    def dominated(e):
        return any(e.le(f) and not f.le(e) for f in exponents)
    return [value for value, exponent in zip(values, exponents) if not dominated(exponent)]


def leading_indices(exponents) -> tuple[int, ...]:
    """Indices of summands that are not strictly dominated."""
    return tuple(_leading(range(len(exponents)), exponents))


def join_scaled(laws, exponents) -> Law:
    """Ignore dominated summands; an unorderable exponent is co-leading."""
    return join(*_leading(laws, exponents))


def factor_scale(scales, op) -> Mono:
    """The fixed or derived multiplier of ``op`` in a capture-law sweep."""
    if "factor" not in op.attrs:
        return ONE
    if op.attrs["factor"] is not None:
        return op.attrs["factor"]
    factors = getattr(scales, "factors", None)
    if factors is None or op.output.name not in factors:
        raise ValueError(f"{op.output.name}: capture-law propagation needs its derived factor")
    return factors[op.output.name]


def averaged(law: Law) -> Law:
    return Law.MEAN if law is Law.FRAME else law


def shifted(law: Law) -> Law:
    return Law.UNKNOWN if law is Law.DIFFUSE else law


def renormalized(law: Law) -> Law:
    """Law after sample-wise RMS rescaling under each law's stated premises."""
    return Law.UNKNOWN if law is Law.MEAN else law


class Outcome(Choice):
    DERIVED = "derived"               # from the graph and the transform's own stated assumptions
    CONDITIONAL = "conditional"       # under the listed stated premises
    UNDETERMINED = "undetermined"


@dataclass(frozen=True)
class Obligation:
    outcome: Outcome
    reason: str
    stated: tuple[Stated, ...] = ()
    correction: Mono | None = None    # the lr exponent correction z/2 where obstructed

    def __str__(self) -> str:
        fix = "" if self.correction is None else f", lr exponent +{self.correction}"
        return f"{self.outcome}{fix}: {self.reason}"


@dataclass(frozen=True)
class Capture:
    law: Law
    position_null: bool
    first_update: int
    own: Obligation
    population: Obligation
    persistence: Obligation
    depth: Obligation | None          # None: not in a block repeated along a growing depth
    law_stated: tuple[Stated, ...] = ()

    @property
    def obligations(self) -> tuple[tuple[str, Obligation], ...]:
        parts = (("own", self.own), ("population", self.population), ("persistence", self.persistence),
                 ("depth", self.depth))
        return tuple((name, obligation) for name, obligation in parts if obligation is not None)

    @property
    def stated(self) -> tuple[Stated, ...]:
        return tuple(dict.fromkeys(
            (*self.law_stated, *(s for _, part in self.obligations
              if part.outcome in (Outcome.DERIVED, Outcome.CONDITIONAL) for s in part.stated))))


OWN_FRAME_GAP = Stated(
    "own-frame gap",
    "The update's own inputs satisfy C >= c (tr C / r) P_S on a bounded-rank range S, with c bounded below. Any "
    "positive c at one build is consistent with it: only its trend along widths can fail.",
    consequence=("capture_frame",), unverifiable=Unverifiable.LIMIT)
NORMALISATION_FLOOR = Stated(
    "damped normalisation floor",
    "The gradient Y Newton-Schulz normalises, through any linear filter (taps and tails: MARS's correction), keeps "
    "||Y||_F / (||Y||_F + eps) >= v0 with v0 bounded below: the Newton-Schulz damping part of `attained step "
    "magnitude`, which every capture bound carries (claim `capture_frame`). With eps = e c_n, e > 0, on the scale "
    "c_n of Y's relative Frobenius scale s = lim ||Y||_F / c_n (if that limit exists), it holds exactly when s > 0 "
    "(eventually v0 = s / (s + 2 e); at s = 0 the ratio tends to 0; claim `damping_floor_limit`; zero damping has no "
    "such converse); it says nothing of the frame, filter or overlap premises. Any positive ratio at one build and "
    "step is consistent with it: only its trend along widths and steps can fail, which no finite run reads.",
    consequence=("capture_frame",), special_cases=("damping_floor_limit",), unverifiable=Unverifiable.LIMIT)
DICTIONARY_GAP = Stated(
    "dictionary frame gap",
    "Every positive-probability item in the fixed dictionary has a width-uniform Gram gap at the parameter input. "
    "Any positive gap at one build is consistent with it: only its trend along widths can fail.",
    consequence=("capture_frame",), unverifiable=Unverifiable.LIMIT)
COTANGENT_MEAN_SHARE = Stated(
    "cotangent mean share",
    "For N positions with cotangents y_j, define b = N^-1 sum_j y_j. There is a width-uniform c > 0 such "
    "that ||b|| >= c (N^-1 sum_j ||y_j||^2)^1/2. Any positive share at one build is consistent with it: only its "
    "trend along widths can fail.", unverifiable=Unverifiable.LIMIT)
CENTERED_REMAINDER_BEYOND_SAMPLE = Stated(
    "centred-gradient remainder dominance beyond the sample",
    "For inputs x_j and cotangents y_j, define mu = N^-1 sum_j x_j, b = N^-1 sum_j y_j, and "
    "R = k sum_j y_j (x_j - mu)^T. There is a width-uniform e < 1 such that "
    "||R||_F <= e |N k| ||b|| ||mu||.", unverifiable=Unverifiable.LIMIT)
CENTERED_REMAINDER = Stated(
    "centred-gradient remainder dominance",
    "at init on the base build, on each sampled batch of N positions with inputs x_j and cotangents y_j, mu = "
    "N^-1 sum_j x_j and b = N^-1 sum_j y_j: R = k sum_j y_j (x_j - mu)^T has ||R||_F < |N k| ||b|| ||mu||.",
    check=Check("centred_remainder"), remainder=CENTERED_REMAINDER_BEYOND_SAMPLE)
KEY_CONTRAST = Stated(
    "key-contrast witness",
    "The shared mean's projection varies across positions by a Theta(1) relative amount. Any positive variation at "
    "one build is consistent with it: only its trend along widths can fail.",
    unverifiable=Unverifiable.LIMIT)
DIFFUSE_LAW = Stated(
    "diffuse input law",
    "The input law is jointly sign-symmetric (x and -x are equally likely), its mean is an O(1/n) energy share, "
    "||C_c||_op <= c+ tr C / n, and sample energies obey ||x||^2 >= a E||x||^2 almost surely for a > 0 "
    "independent of width.", unverifiable=Unverifiable.IDEALISED)
def _row_space_share(op, size, uses: int, degrees) -> float:
    """`ROW_SPACE_SHARE`'s factor at most: (r / s)^1/2, r = min(R, fan_in, fan_out), s = min(R, fan_in), the rank cap R
    at most the uses per step."""
    from .primitives.linear import fan_dims
    fan_in, fan_out = (math.prod(size(d) for d in dims) for dims in fan_dims(op))
    return math.sqrt(min(uses, fan_in, fan_out) / min(uses, fan_in))


ROW_SPACE_SHARE = Stated(
    "row-space share",
    "The update row space contains a width-uniform positive share of the input energy. A flat update has rank "
    "r = min(R, fan_in, fan_out), R the rank cap (the outer-product terms of the step's gradient: the distinct inputs "
    "per step), and holds about r / s (or more) of a training input, s the directions the inputs span (at most "
    "min(R, fan_in)): all of it once r >= s, the asymptote the rules read (claims.FLAT_UPDATE_ACTION's maximum). Since "
    "s <= min(R, fan_in), r < s means fan_out < s; along an axis growing fan_out from such a base the change rises "
    "toward the rule by up to sqrt(s / r), which a base tuned there does not see (findings 2026-10-31). At one build "
    "the share is that rise's factor, reported, not premised; its positivity is a width trend.",
    rise=_row_space_share, unverifiable=Unverifiable.LIMIT)
MOMENTUM_LEDGER = Stated(
    "momentum frame ledger",
    "With P_T the projection off step T's input frame, q_s the backward RMS and d_k the per-position input drift "
    "between steps k-1 and k of the same positions (paired; resampled batches are not paired), ||P_T G_s||_F <= q_s "
    "sum_{s<k<=T} d_k (so P_T G_T = 0); Y_T the executed filtered gradient at unit DC gain; F = min_T ||Y_T||_F; "
    "C max q max d / F <= l < 1. C is claim `momentum_ledger`'s closed form for the step's filter (`momentum_filter`; "
    "EMA: beta / (1 - beta)) plus that of its first-step term (`Transform.zero_state_term`: MARS's uncorrected first "
    "step subtracts g f_T G_0, g the correction coefficient gamma beta1 / (1 - beta1), f the inner filter, also "
    "scaled by 1 / DC gain). C is read at the fixed `BETAS` (0.9, 0.99), not the group's betas: exact for a filter "
    "with its own momentum (Muon's, MARS's over it), not for one built from the group's beta1 (an Adam-family EMA).",
    unverifiable=Unverifiable.TRAINING)
DEPTH_RESIDUAL_SHARE = Stated(
    "depth residual-support share",
    "The residual direction has a depth-uniform positive share rho* in every block gradient. Any positive share at "
    "one depth is consistent with it: only its trend along depth can fail.",
    unverifiable=Unverifiable.LIMIT)
DEPTH_CONE_GEOMETRY = Stated(
    "depth cone geometry",
    "The positive block maps have condition number <= Q*, comparable size, order-one stripped transport to the "
    "output, and momentum preserves their common cone. Its constants bound every depth; any finite values at one "
    "depth are consistent with them.",
    consequence=("depth_cone",), unverifiable=Unverifiable.LIMIT)


def input_laws(graph: Graph, scales: dict[str, Mono], factors: dict[str, Mono] | None = None,
               param_scales: dict[str, Mono] | None = None, assumptions=None,
               stated: dict[str, tuple[Stated, ...]] | None = None) -> dict[str, Law]:
    """Propagate input laws through the graph and join a typical stream layer's writes."""
    from .graph import DENSE
    from .onset import forward_sweep
    from .param_geometry import is_lookup_input
    from .primitives import of

    def start(name):
        t = graph.tensors[name]
        return Law.DIFFUSE if t.encoding == DENSE else Law.FRAME if is_lookup_input(t) and not t.size.axes \
            else Law.UNKNOWN
    class CaptureScales(dict):
        pass

    @dataclass(frozen=True)
    class Result:
        law: Law
        stated: tuple[Stated, ...] = ()

    def derive_result(op, laws, *, write=False):
        primitive = of(op)
        input_laws = [laws[t.name].law for t in op.inputs]
        law = (primitive.capture_write_law if write else primitive.capture_law)(op, input_laws, capture_scales)
        if law is Law.UNKNOWN:
            return Result(law)
        inputs = (primitive.capture_write_inputs if write else primitive.capture_inputs)(
            op, input_laws, capture_scales)
        premises = tuple(dict.fromkeys((*(s for i in inputs for s in laws[op.inputs[i].name].stated),
                                         *primitive.capture_stated(op, input_laws, capture_scales))))
        return Result(law, premises)

    capture_scales = CaptureScales(scales)
    capture_scales.factors = factors
    capture_scales.params = param_scales
    if assumptions is None:
        from .assumptions import Assumptions
        assumptions = Assumptions()
    capture_scales.assumptions = assumptions

    def combine(result, previous, start_op, ops):
        exponents = [capture_scales[start_op.output.name],
                     *(of(op).capture_write_scale(op, capture_scales) for op in ops)]
        writes = [derive_result(op, previous, write=True) for op in ops]
        leading = _leading([result, *writes], exponents)
        premises = tuple(dict.fromkeys(s for term in leading for s in term.stated))
        return Result(join(*(term.law for term in leading)), premises)

    results = forward_sweep(
        graph,
        lambda op, laws: derive_result(op, laws),
        lambda name: Result(start(name)),
        combine,
    )
    if stated is not None:
        stated.update({name: result.stated for name, result in results.items()})
    return {name: result.law for name, result in results.items()}


def _trained_param_scales(d) -> dict[str, Mono]:
    """Scales of parameter values at the trained state: random initialization plus accumulated updates."""
    trained = {name: d.scales[name].trained for name in d.params}
    return {name: scale for name, scale in trained.items() if scale is not None}


def _rank(cap: Mono | ExactRank | None, g: ParamGeometry) -> tuple[Mono, Mono] | None:
    """(rank, own-input frame) by exponents; None where they are not ordered along every ray, or a declared exact
    rank exceeds a fan along a ray (its frame is not derived; a reading is at most both fans)."""
    fi, fo = g.read_fan_in, g.fan_out
    if isinstance(cap, ExactRank):          # below both fans: an outer-product term, its own frame
        return (cap.r, cap.r) if cap.r.le(fi) and cap.r.le(fo) else None
    own = fi if cap is None or fi.le(cap) else cap if cap.le(fi) else None
    if own is None or not (own.le(fo) or fo.le(own)):
        return None
    return own.min(fo), own


def _uses_executed_linear(uses) -> bool:
    """Whether one use executes the plain ``torch_ops.linear`` weight VJP covered by rule B."""
    from .primitives.linear import executes_plain_linear
    return len(uses) == 1 and executes_plain_linear(uses[0])


_ROWS_LEAVE = Obligation(Outcome.UNDETERMINED, "the executed rows leave the Newton-Schulz output's row space, which "
                                                "rules A and B need (`Transform.keeps_row_space`)")


def _capture(frame: Mono, r: Mono, law: Law, null: bool, flat: bool, kept: bool, frame_stated: Stated,
             single_plain_linear_use: bool) -> Obligation:
    if frame.le(r):
        if flat:
            return Obligation(Outcome.CONDITIONAL, "a flat saturated update spans a fixed share of the frame's "
                                                   "directions (all of them when fan-out >= fan-in)",
                              (ROW_SPACE_SHARE, NORMALISATION_FLOOR))
        if not kept:
            return _ROWS_LEAVE
        lower, upper = CAPTURE_FRAME.value("lower"), CAPTURE_FRAME.value("upper")
        return Obligation(Outcome.CONDITIONAL, f"the update's rows lie in the frame (rule A: kappa_in >= {lower ** 2} "
                                               f"c v0^2 / r, <= {upper ** 2})", (frame_stated, NORMALISATION_FLOOR))
    correction = (frame - r) / 2
    if law in (Law.FRAME, Law.MEAN) and not kept:
        return _ROWS_LEAVE
    if law is Law.FRAME:
        return Obligation(Outcome.CONDITIONAL, "a fixed dictionary frame (rule A)", (DICTIONARY_GAP, NORMALISATION_FLOOR))
    if law is Law.DIFFUSE:
        return Obligation(Outcome.UNDETERMINED, "if the diffuse-law premise holds, fewer directions than the frame "
                                                "and rule C suggests the listed lr correction",
                          (DIFFUSE_LAW,), correction)
    if law is Law.MEAN and not single_plain_linear_use:
        return Obligation(
            Outcome.UNDETERMINED,
            "rule B's proved mean decomposition covers one plain linear use, not convolutional, embedding, or "
            "multiple use-site VJPs")
    if law is Law.MEAN and not null:
        return Obligation(
            Outcome.CONDITIONAL,
            f"rule B: the mean law derives the input mean-energy bound and {LINEAR_MEAN_DECOMPOSITION.name} gives "
            "G = (N k) b mu^T + R for one linear use; "
            "the cotangent mean share and centred remainder dominance remain stated",
            (COTANGENT_MEAN_SHARE, CENTERED_REMAINDER, NORMALISATION_FLOOR))
    if law is Law.MEAN:
        return Obligation(Outcome.UNDETERMINED, f"blind to position-constant inputs: rule B needs a key contrast, "
                                                f"else rule C (lr exponent +{correction})", (KEY_CONTRAST, DIFFUSE_LAW),
                          correction)
    return Obligation(Outcome.UNDETERMINED, f"an input law the graph does not determine (lr exponent +{correction} "
                                            "if diffuse)", (), correction)


def _persistence(law: Law, drift: str, spans: bool, filt, start) -> Obligation:
    if not filt.tails and len(filt.taps) == 1 and start is None:
        return Obligation(Outcome.DERIVED, "no momentum: every update is a first update")
    if spans:
        return Obligation(Outcome.DERIVED, "its own inputs span the input space: no old momentum leaves the frame")
    if law is Law.FRAME and drift == "none":
        return Obligation(Outcome.DERIVED, "the input is a fixed dictionary frame training does not move")
    gain = filt.dc_gain
    if abs(gain) <= 64 * sys.float_info.epsilon * filt.power_sum(1):
        return Obligation(Outcome.UNDETERMINED, f"momentum ledger: {filt} has zero DC gain, so its output has no "
                                                "unit-gain normalisation to bound the leak against")
    start = None if start is None else start.scaled(1 / gain)
    constant = LEDGER_BOUND.evaluate(filt=filt.scaled(1 / gain), start=start)
    if drift == "vanishing":
        return Obligation(Outcome.CONDITIONAL, f"the ledger {constant:.4g} q d / F -> 0 under vanishing relative input "
                                               "drift per step if q / F stays bounded", (MOMENTUM_LEDGER,))
    return Obligation(Outcome.CONDITIONAL, f"momentum ledger {constant:.4g} q d / F < 1 ({drift} relative input "
                                           "drift per step)", (MOMENTUM_LEDGER,))


def _drift(d, x: str, axes: set[str]) -> str:
    change = d.delta.get(x)
    if change is None:
        return "none"
    gap = change - d.trained(x)
    return "vanishing" if is_mono(gap) and all(gap.get(a) < 0 for a in axes) else "order-one"


def _depth_axes(graph: Graph) -> dict[str, Mono]:
    from .roles import blocks
    out = {}
    for stream, block in blocks(graph).items():
        depth = graph.tensors[stream].producer.attrs.get("depth", ONE)
        if depth.axes:
            out.update({op.param.name: depth for op in block.ops if op.param is not None})
    return out


def param_input_laws(d, updates: dict[str, int | None]) -> dict[str, tuple[Law, tuple[Stated, ...]]]:
    """Each updated matrix's input law over its leading uses, with the premises that law rests on."""
    graph = d.graph
    trained = {t: d.trained(t) for t in graph.tensors}
    law_stated = {}
    laws = input_laws(graph, trained, d.evaluated_factors, _trained_param_scales(d), d.assumptions, law_stated)
    out = {}
    for name, p in graph.params.items():
        if not (p.trainable and p.is_matrix and updates.get(name) is not None):
            continue
        inputs = [op.inputs[0].name for op in graph.ops if op.param is p]
        leading = _leading([(laws[x], law_stated[x]) for x in inputs], [trained[x] for x in inputs])
        out[name] = (join(*(law for law, _ in leading)),
                     tuple(dict.fromkeys(s for _, stated in leading for s in stated)))
    return out


def require_input_laws(d, optimizer, laws: dict[str, tuple[Law, tuple[Stated, ...]]]) -> None:
    """Refuse a parameter whose transform needs an input law (`Transform.input_law`) the graph does not derive."""
    from .param_geometry import param_geometry
    geometry = param_geometry(d.graph)
    for name, (law, premises) in laws.items():
        transform = optimizer.transform_for(d.graph.params[name], geometry[name])
        if transform.input_law not in (None, law):
            why = "; ".join(s.name for s in premises) or "none stated"
            raise DerivationError(f"parameter {name!r}: transform {transform} needs a derived {transform.input_law} "
                                  f"input law, the graph gives {law} (the law's premises: {why})")


def certificates(d, optimizer, contract: Stated, updates: dict[str, int | None],
                 laws: dict[str, tuple[Law, tuple[Stated, ...]]]) -> dict[str, Capture]:
    """The capture certificate of each updated matrix whose transform states ``contract`` (``laws``:
    `param_input_laws`)."""
    from .assumptions import Structure
    from .onset import invariances
    from .param_geometry import param_geometry
    from .primitives import of
    from .primitives.base import ANY, POSITION
    graph = d.graph
    geometry = param_geometry(graph)
    kinds = invariances(graph).kinds
    depth = _depth_axes(graph)
    axes = set().union(*(t.size.axes for t in graph.tensors.values()), *(m.axes for m in depth.values()))
    out = {}
    for name, (law, premises) in laws.items():
        p = graph.params[name]
        transform = optimizer.transform_for(p, geometry[name])
        if contract not in optimizer.assumptions_for(p, geometry[name]):
            continue
        uses = [op for op in graph.ops if op.param is p]
        null = all(kinds[op.output.name] & {ANY, POSITION} for op in uses)
        drifts = {_drift(d, op.inputs[0].name, axes) for op in uses}
        drift = next(k for k in ("order-one", "vanishing", "none") if k in drifts)
        g = geometry[name]
        ranks = _rank(transform.cap, g)
        if not all(of(op).applies_matrix and not of(op).param_transposed(op) for op in uses):
            own = population = persistence = Obligation(
                Outcome.UNDETERMINED, "a transposed or non-matrix use reads the stored matrix from its other side")
        elif ranks is None:
            own = population = persistence = Obligation(
                Outcome.UNDETERMINED, "rank, fan-in and fan-out are not ordered along every scaling ray (project the "
                                      "graph onto one, Graph.along), or a read rank exceeds a fan's exponent along "
                                      "an axis")
        else:
            r, frame = ranks
            flat, kept = transform.structure == Structure.FLAT, transform.keeps_row_space
            single_plain_linear_use = _uses_executed_linear(uses)
            own = _capture(frame, r, law, null, flat, kept, OWN_FRAME_GAP, single_plain_linear_use)
            population = _capture(g.read_fan_in, r, law, null, flat, kept, DICTIONARY_GAP, single_plain_linear_use)
            # the own inputs span literally only at R >= fan_in: "full" by definition, else a strict exponent order
            # (an exact rank here is at most fan_in by exponents: equal sizes do not decide that it spans)
            spans = transform.cap is None or (not isinstance(transform.cap, ExactRank)
                                              and g.read_fan_in.strictly_below(transform.cap))
            persistence = _persistence(law, drift, spans, transform.momentum_filter(BETAS),
                                       transform.zero_state_term(BETAS))
        if name not in depth:
            depth_obligation = None
        elif not transform.keeps_row_space:
            depth_obligation = Obligation(
                Outcome.UNDETERMINED, f"depth {depth[name]}: the first update is not the Newton-Schulz output up to a "
                                      f"left map, whose descent {CAPTURE_DESCENT.name} bounds")
        elif name in graph.depth_tied:
            depth_obligation = Obligation(
                Outcome.UNDETERMINED,
                f"depth {depth[name]}: syntactic sharing gives one update from the sum of use-site gradients, but "
                f"does not control depth-varying values or Jacobian transport; the executed-update obstruction "
                f"({TIED_COHERENCE.name}) shows summed descent need not give per-use descent")
        else:
            depth_obligation = Obligation(
                Outcome.CONDITIONAL, f"depth {depth[name]}: first-update tangents J_l U_l with <r, J_l U_l> >= 0 "
                                     f"(<G, U> >= {CAPTURE_DESCENT.value('lower')} |G|_F^2 / (|G|_F + eps)); "
                                     "connecting this descent to the residual tangent, its uniform share, cone "
                                     "geometry and order-one transport remain stated",
                                     (DEPTH_RESIDUAL_SHARE, DEPTH_CONE_GEOMETRY, NORMALISATION_FLOOR))
        out[name] = Capture(
            law, null, updates[name], own, population, persistence,
            depth_obligation, premises)
    return out
