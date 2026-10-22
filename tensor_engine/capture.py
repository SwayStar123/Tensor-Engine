"""Per-parameter Muon input-capture certificates derived from graph structure; see adam_clock_rule.md for the four obligations."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .assumptions import Choice, Stated
from .claims.capture import CAPTURE_DESCENT, CAPTURE_FRAME, TIED_COHERENCE, ledger
from .exponents import ONE, Mono, mono_max

if TYPE_CHECKING:
    from .graph import Graph
    from .param_geometry import ParamGeometry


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


def join_scaled(laws, exponents) -> Law:
    """Ignore dominated summands; an unorderable exponent is co-leading."""
    def dominated(e):
        return any(isinstance(e, Mono) and isinstance(f, Mono) and e.le(f) and e != f for f in exponents)
    top = [law for law, e in zip(laws, exponents) if not dominated(e)]
    return join(*top)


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

    @property
    def obligations(self) -> tuple[tuple[str, Obligation], ...]:
        parts = (("own", self.own), ("population", self.population), ("persistence", self.persistence),
                 ("depth", self.depth))
        return tuple((name, obligation) for name, obligation in parts if obligation is not None)

    @property
    def stated(self) -> tuple[Stated, ...]:
        return tuple(dict.fromkeys(
            s for _, part in self.obligations
            if part.outcome in (Outcome.DERIVED, Outcome.CONDITIONAL) for s in part.stated))


OWN_FRAME_GAP = Stated(
    "own-frame gap",
    "The update's own inputs satisfy C >= c (tr C / r) P_S on a bounded-rank range S, and "
    "||Y||_F / (||Y||_F + eps) >= v0, with c and v0 bounded below.")
DICTIONARY_GAP = Stated(
    "dictionary frame gap",
    "Every positive-probability item in the fixed dictionary has a width-uniform Gram gap at the parameter input.")
COTANGENT_MEAN_SHARE = Stated(
    "cotangent mean share",
    "The backward cotangent's position mean b has a width-uniform Theta(1) RMS share.")
CENTERED_REMAINDER = Stated(
    "centred-gradient remainder dominance",
    "For G = b mu^T + R, the centred term satisfies ||R||_F <= e ||b|| ||mu|| for a width-uniform e < 1.")
KEY_CONTRAST = Stated(
    "key-contrast witness",
    "The shared mean's projection varies across positions by a Theta(1) relative amount.")
DIFFUSE_LAW = Stated(
    "diffuse input law",
    "The input law is jointly sign-symmetric (x and -x are equally likely), its mean is an O(1/n) energy share, "
    "||C_c||_op <= c+ tr C / n, and sample energies obey ||x||^2 >= a E||x||^2 almost surely for a > 0 "
    "independent of width.")
ROW_SPACE_SHARE = Stated(
    "row-space share",
    "The update row space contains a width-uniform positive share of the input energy.")
MOMENTUM_LEDGER = Stated(
    "momentum frame ledger",
    "With backward RMS q, paired input drift d, F = ||Y||_F, and momentum decay mu, "
    "(mu^2 / (1 - mu)) max q max d / min F <= l < 1.")
DEPTH_RESIDUAL_SHARE = Stated(
    "depth residual-support share",
    "The residual direction has a depth-uniform positive share rho* in every block gradient.")
DEPTH_CONE_GEOMETRY = Stated(
    "depth cone geometry",
    "The positive block maps have condition number <= Q*, comparable size, order-one stripped transport to the "
    "output, and momentum preserves their common cone.")


def input_laws(graph: Graph, scales: dict[str, Mono], factors: dict[str, Mono] | None = None,
               param_scales: dict[str, Mono] | None = None) -> dict[str, Law]:
    """Propagate input laws through the graph and join a typical stream layer's writes."""
    from .onset import forward_sweep
    from .param_geometry import is_lookup_input
    from .primitives import of

    def start(name):
        t = graph.tensors[name]
        return Law.DIFFUSE if t.encoding == "dense" else Law.FRAME if is_lookup_input(t) and not t.size.axes \
            else Law.UNKNOWN
    class CaptureScales(dict):
        pass

    capture_scales = CaptureScales(scales)
    capture_scales.factors = factors
    capture_scales.params = param_scales

    def combine(law, previous, start_op, ops):
        exponents = [capture_scales[start_op.output.name],
                     *(of(op).capture_write_scale(op, capture_scales) for op in ops)]
        write_laws = [of(op).capture_write_law(op, [previous[t.name] for t in op.inputs], capture_scales)
                      for op in ops]
        return join_scaled([law, *write_laws], exponents)

    return forward_sweep(
        graph,
        lambda op, laws: of(op).capture_law(op, [laws[t.name] for t in op.inputs], capture_scales),
        start,
        combine,
    )


def _trained_param_scales(d) -> dict[str, Mono]:
    """Scales of parameter values at the trained state: random initialization plus accumulated updates."""
    out = {}
    for name, p in d.params.items():
        present = [s for s in (p.sigma, d.scales[name].grown) if s is not None]
        if present:
            out[name] = mono_max(present)
    return out


def _rank(cap: Mono | None, g: ParamGeometry) -> tuple[Mono, Mono] | None:
    fi, fo = g.read_fan_in, g.fan_out
    own = fi if cap is None or fi.le(cap) else cap if cap.le(fi) else None
    if own is None or not (own.le(fo) or fo.le(own)):
        return None
    return own.min(fo), own


def _capture(frame: Mono, r: Mono, law: Law, null: bool, flat: bool, frame_stated: Stated,
             feedback_control: bool = False) -> Obligation:
    if frame.le(r):
        if flat:
            return Obligation(Outcome.CONDITIONAL, "a flat saturated update spans a fixed share of the frame's "
                                                   "directions (all of them when fan-out >= fan-in)",
                              (ROW_SPACE_SHARE,))
        lower, upper = CAPTURE_FRAME.value("lower"), CAPTURE_FRAME.value("upper")
        return Obligation(Outcome.CONDITIONAL, f"the update's rows lie in the frame (rule A: kappa_in >= {lower ** 2} "
                                               f"c v0^2 / r, <= {upper ** 2})", (frame_stated,))
    correction = (frame - r) / 2
    if law is Law.FRAME:
        return Obligation(Outcome.CONDITIONAL, "a fixed dictionary frame (rule A)", (DICTIONARY_GAP,))
    if law is Law.DIFFUSE:
        return Obligation(Outcome.UNDETERMINED, "if the diffuse-law premise holds, fewer directions than the frame "
                                                "and rule C suggests the listed lr correction",
                          (DIFFUSE_LAW,), correction)
    if law is Law.MEAN and not null:
        if feedback_control:
            return Obligation(
                Outcome.UNDETERMINED,
                "an endogenous stream-write control has no primitive law for the cotangent mean share or centred "
                "remainder dominance")
        return Obligation(
            Outcome.CONDITIONAL,
            "rule B: the mean law derives the input mean-energy bound and G = b mu^T + R is an algebraic identity; "
            "the cotangent mean share and centred remainder dominance remain stated",
            (COTANGENT_MEAN_SHARE, CENTERED_REMAINDER))
    if law is Law.MEAN:
        return Obligation(Outcome.UNDETERMINED, f"blind to position-constant inputs: rule B needs a key contrast, "
                                                f"else rule C (lr exponent +{correction})", (KEY_CONTRAST, DIFFUSE_LAW),
                          correction)
    return Obligation(Outcome.UNDETERMINED, f"an input law the graph does not determine (lr exponent +{correction} "
                                            "if diffuse)", (), correction)


def _persistence(law: Law, drift: str, spans: bool, decay: float | None) -> Obligation:
    if decay is None:
        return Obligation(Outcome.UNDETERMINED, "the transform states no momentum filter to bound")
    if decay == 0:
        return Obligation(Outcome.DERIVED, "no momentum: every update is a first update")
    if spans:
        return Obligation(Outcome.DERIVED, "its own inputs span the input space: no old momentum leaves the frame")
    if law is Law.FRAME and drift == "none":
        return Obligation(Outcome.DERIVED, "the input is a fixed dictionary frame training does not move")
    constant = ledger(decay)
    if drift == "vanishing":
        return Obligation(Outcome.DERIVED, f"the input's relative drift per step vanishes: the ledger "
                                           f"{constant:.4g} q d / F -> 0")
    return Obligation(Outcome.CONDITIONAL, f"momentum ledger {constant:.4g} q d / F < 1 ({drift} relative input "
                                           "drift per step)", (MOMENTUM_LEDGER,))


def _drift(d, x: str, axes: set[str]) -> str:
    change = d.delta.get(x)
    if change is None:
        return "none"
    gap = change - d.trained(x)
    return "vanishing" if isinstance(gap, Mono) and all(gap.get(a) < 0 for a in axes) else "order-one"


def _depth_axes(graph: Graph) -> dict[str, Mono]:
    from .roles import blocks
    out = {}
    for stream, block in blocks(graph).items():
        depth = graph.tensors[stream].producer.attrs.get("depth", ONE)
        if depth.axes:
            out.update({op.param.name: depth for op in block.ops if op.param is not None})
    return out


def _endogenous_stream_write_controls(graph: Graph) -> set[str]:
    """Parameters whose outputs control a write back into the stream they read."""
    from functools import cache

    consumers = {name: [] for name in graph.tensors}
    for op in graph.ops:
        for tensor in op.inputs:
            consumers[tensor.name].append(op)

    @cache
    def reaches(source: str, target: str) -> bool:
        pending = [source]
        seen = set()
        while pending:
            name = pending.pop()
            if name == target:
                return True
            if name in seen:
                continue
            seen.add(name)
            pending.extend(op.output.name for op in consumers[name])
        return False

    residuals = [op for op in graph.ops if op.kind == "hyper_residual"]
    out = set()
    for op in graph.ops:
        if op.param is None:
            continue
        for residual in residuals:
            reads_stream = reaches(residual.inputs[0].name, op.inputs[0].name)
            controls_write = any(reaches(op.output.name, operand.name) for operand in residual.inputs[1:3])
            if reads_stream and controls_write:
                out.add(op.param.name)
                break
    return out


def certificates(d, optimizer, contract: Stated, updates: dict[str, int | None]) -> dict[str, Capture]:
    from .calculus import FLAT_SPECTRUM, Transform
    from .onset import invariances
    from .param_geometry import param_geometry
    from .primitives import of
    from .primitives.base import ANY, POSITION
    from .walk import momentum_filter
    graph = d.graph
    geometry = param_geometry(graph)
    trained = {t: d.trained(t) for t in graph.tensors}
    laws = input_laws(graph, trained, d.evaluated_factors, _trained_param_scales(d))
    kinds, _ = invariances(graph)
    depth = _depth_axes(graph)
    feedback_controls = _endogenous_stream_write_controls(graph)
    axes = set().union(*(t.size.axes for t in graph.tensors.values()), *(m.axes for m in depth.values()))
    out = {}
    for name, p in graph.params.items():
        if not (p.trainable and p.is_matrix and updates.get(name) is not None):
            continue
        transform = optimizer.transform_for(p, geometry[name])
        stated = transform.assumptions_for(updates[name])
        if contract not in stated:
            continue
        uses = [op for op in graph.ops if op.param is p]
        law = join_scaled([laws[op.inputs[0].name] for op in uses],
                          [trained[op.inputs[0].name] for op in uses])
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
                Outcome.UNDETERMINED, "rank, fan-in and fan-out are not ordered along every scaling ray: project the "
                                      "graph onto one (Graph.along)")
        else:
            r, frame = ranks
            flat = FLAT_SPECTRUM in stated
            own = _capture(frame, r, law, null, flat, OWN_FRAME_GAP, name in feedback_controls)
            population = _capture(g.read_fan_in, r, law, null, flat, DICTIONARY_GAP, name in feedback_controls)
            stated_filter = type(transform).momentum_filter is not Transform.momentum_filter
            decay = momentum_filter(transform)[2] if stated_filter else None
            persistence = _persistence(law, drift, g.read_fan_in.le(frame), decay)
        if name not in depth:
            depth_obligation = None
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
                                     (DEPTH_RESIDUAL_SHARE, DEPTH_CONE_GEOMETRY))
        out[name] = Capture(
            law, null, updates[name], own, population, persistence,
            depth_obligation)
    return out
