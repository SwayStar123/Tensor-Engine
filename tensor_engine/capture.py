"""Input capture of an output-action update (Muon), per parameter, read off the graph.

A step dW = -eta s U moves a use's output by eta^2 s^2 H_U / m in mean square, H_U = tr(U C U^T) for the evaluated
input second moment C, so the aligned-polar lr (`calculus.Orthogonal`) is right iff kappa_in = H_U / tr C = Theta(1);
kappa_in ~ n^-z corrects its exponent by +z/2 (`calculus.ORTHOGONAL_INPUT_CAPTURE`). Each parameter whose transform
states that contract gets a `Capture` of four obligations, each derived, conditional on stated premises, obstructed
(with the lr correction) or undetermined (docs/research/adam_clock_rule.md, sixth and seventh follow-ups, checked in
tests/test_capture.py):

* ``own``: the update's own inputs at its first nonzero step. Then Y is the current gradient G = D X^T / N, whose rows
  lie in span X, and the executed Muon direction has U^T U >= lower^2 Y^T Y / (||Y||_F + eps)^2 (claim `capture_frame`,
  lower = 17/25, proved for `Ops.orthogonalise`), so kappa_in >= lower^2 c v0^2 / r for a frame of rank r with gap c
  (rule A), and kappa_in <= upper^2 always.
* ``population``: fresh inputs from the data law. A full-rank update (R >= fan-in) is a near-isometry on its row
  space under the transform's flat / saturated assumptions, all of the input space when fan-out >= fan-in (exponents
  cannot tell a fixed factor below, so that is stated). A rank-capped one captures a constant
  fraction only through a frame the data law gives: a finite dictionary (rule A on the population), a shared mean
  its gradient picks up (rule B, which needs the joint input / backward law, so stated), or nothing (rule C:
  kappa ~ min(R, fan_out) / fan_in on a diffuse law, z = fan_in - min(R, fan_out)). The input law comes from one
  rule per primitive (`Primitive.capture_law`); a use whose output the loss sees only up to a shift the same at every
  position (`onset.invariances`: softmax keys without a rotation) has a gradient summing to zero over positions, so it
  is blind to any input direction constant across them and rule B needs a key contrast.
* ``persistence``: later steps add old momentum outside the current frame; ||Y_t (I - P_t)||_F <= mu R_t with
  R_t = sum_s (1 - mu) mu^(t - s) q_s sum_{s < k <= t} d_k <= mu q d / (1 - mu) (claim `momentum_ledger`), so capture
  holds while mu^2 / (1 - mu) q d / F < 1 (18.05 at mu = 0.95). Derived when the frame cannot move.
* ``depth``: for a parameter in a block repeated along a growing depth, the depth factor needs transported coherence
  Theta(L) with order-one stripped transport. At the first update <G, U> >= lower |G|_F^2 / (|G|_F + eps) (claim
  `capture_descent`), so each block's output tangent J_l U_l has <r, J_l U_l> >= 0; a common cone (the Kantorovich
  bound of claim `depth_cone` for a PSD kernel model of it) and Theta(L) need depth-uniform residual support and
  conditioning, and later momentum can cancel it (stated).

torch-free; nothing here changes a coefficient.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .assumptions import Choice, Stated
from .claims.capture import CAPTURE_DESCENT, CAPTURE_FRAME, ledger
from .exponents import ONE, Mono

if TYPE_CHECKING:
    from .graph import Graph
    from .param_geometry import ParamGeometry


class Law(Choice):
    """What a tensor's population law offers a low-rank update (`Primitive.capture_law`)."""
    FRAME = "frame"           # supported on a fixed finite dictionary (position-wise of fixed-vocabulary lookups)
    MEAN = "mean"             # depends on the context, with a shared mean carrying a Theta(1) share of its energy
    DIFFUSE = "diffuse"       # depends on the context, its mean an O(1/n) share: no frame beyond the bulk
    UNKNOWN = "unknown"


def join(*laws: Law) -> Law:
    """The law of a sum (or a mixture) of tensors with these laws: a shared mean in one summand survives the others
    generically (an exact cancellation is not generic, as in `onset`), so the others need not be determined."""
    if all(law is Law.FRAME for law in laws):
        return Law.FRAME
    if Law.MEAN in laws or Law.FRAME in laws:
        return Law.MEAN
    return Law.DIFFUSE if all(law is Law.DIFFUSE for law in laws) else Law.UNKNOWN


def join_scaled(laws, exponents) -> Law:
    """`join` for summands of known energy exponents (their scales, for summands of one size): a diffuse sum is diluted
    by a smaller mean-carrying summand only to an undetermined share, so it is UNKNOWN rather than MEAN (exponents that
    do not compare count as dominant)."""
    def dominated(e):
        return any(isinstance(e, Mono) and isinstance(f, Mono) and e.le(f) and e != f for f in exponents)
    top = [law for law, e in zip(laws, exponents) if not dominated(e)]
    if join(*top) is Law.DIFFUSE and join(*laws) is not Law.DIFFUSE:
        return Law.UNKNOWN
    return join(*laws)


def averaged(law: Law) -> Law:
    """The law of an average over positions of a tensor with this law: a dictionary's mean survives the context."""
    return Law.MEAN if law is Law.FRAME else law


def shifted(law: Law) -> Law:
    """The law of x + c for a constant c: a diffuse law gains a mean of unknown share."""
    return Law.UNKNOWN if law is Law.DIFFUSE else law


class Outcome(Choice):
    DERIVED = "derived"               # from the graph and the transform's own stated assumptions
    CONDITIONAL = "conditional"       # under the listed stated premises
    OBSTRUCTED = "obstructed"         # kappa_in -> 0 under the listed premises; ``correction`` is +z/2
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
    """``law``: the input law of its uses; ``position_null``: its gradient sums to zero over positions;
    ``first_update``: the step of its first nonzero update (`onset`), where ``own`` holds."""
    law: Law
    position_null: bool
    first_update: int
    own: Obligation
    population: Obligation
    persistence: Obligation
    depth: Obligation | None          # None: not in a block repeated along a growing depth

    @property
    def stated(self) -> tuple[Stated, ...]:
        parts = (self.own, self.population, self.persistence) + ((self.depth,) if self.depth else ())
        return tuple(dict.fromkeys(s for part in parts for s in part.stated))


OWN_FRAME_GAP = Stated(
    "own-frame gap",
    "The update's own inputs have a width-uniform frame gap: their second moment C >= c (tr C / r) P_S on its "
    f"range S of rank r with c and r bounded, and ||Y||_F / (||Y||_F + eps) >= v0, so kappa_in >= "
    f"{CAPTURE_FRAME.value('lower') ** 2} c v0^2 / r (rule A, claim `capture_frame`).")
DICTIONARY_GAP = Stated(
    "dictionary frame gap",
    "The data's fixed dictionary (every token of positive probability) has a width-uniform Gram gap at the "
    "parameter's input, so the population law is a frame of fixed rank (rule A on the population).")
MEAN_GRADIENT_WITNESS = Stated(
    "joint mean-gradient witness",
    "The filtered gradient is dominated by its shared-mean part: Y = b mu^T + R with ||R||_F <= e ||b|| ||mu||, e < 1, "
    "and ||mu||^2 >= q0 tr C (rule B). The input law's mean does not imply it: the backward signal must not cancel "
    "along it (two tasks on one graph and input law can differ by n^-1 in kappa_in).")
KEY_CONTRAST = Stated(
    "key-contrast witness",
    "The gradient sums to zero over positions, so it is blind to input directions constant across them; rule B "
    "needs the shared mean's projection to vary across positions by a Theta(1) relative amount (per-position "
    "normalisation factors that differ, not only by O(n^-1/2)); otherwise the obstruction applies.")
DIFFUSE_LAW = Stated(
    "diffuse input law",
    "The input is centred and spread: its mean is an O(1/n) share of its energy, its coordinates sign-symmetric (dense "
    "inputs: the executor's zero-mean law; gated products: the random-sign covariance of independently initialised "
    "projections, an init-time fact) and its centred second moment has ||C_c||_op <= c+ tr C / n (contexts outnumber "
    "the width), so a rank-r update captures O(r / n) of it (rule C).")
ROW_SPACE_SHARE = Stated(
    "row-space share",
    "An update whose rank matches the frame's dimension in exponent may still have a fixed fraction of it (fan-out a "
    "constant factor below fan-in): the input energy outside its row space stays bounded away from all of it. "
    "Automatic when fan-out >= fan-in.")
MOMENTUM_LEDGER = Stated(
    "momentum frame ledger",
    "Old momentum outside the current input frame stays below the current gradient: with q the backward RMS, d the "
    "paired input drift per step and F = ||Y||_F, (mu^2 / (1 - mu)) max q max d / min F <= l < 1, mu the momentum "
    "filter's decay (a constant-level condition; fresh unpaired batches leave it inconclusive).")
DEPTH_CONE = Stated(
    "depth cone",
    "Each repeated block's first-update output tangent, modelled as K_l r (K_l >= 0), keeps a depth-uniform share rho* "
    "of the output residual r in its support with condition number <= Q* and comparable sizes, so coherence is >= "
    "(rho* 2 sqrt(Q*) / (1 + Q*))^2 L (claim `depth_cone`); after the first update momentum keeps a common cone "
    "(Nesterov can cancel it); a block's unit change reaches the output with an order-one stripped transport k_L.")


def input_laws(graph: Graph, scales: dict[str, Mono]) -> dict[str, Law]:
    """Every tensor's `Law`: fixed-size lookup inputs are frames, dense ones diffuse (the executor's dense law; the
    premise is `DIFFUSE_LAW`, stated where it is used), then one rule per op (`Primitive.capture_law`); a stream at a
    typical layer joins its blocks' writes (`onset.forward_sweep`). ``scales``: trained scales by tensor name."""
    from .onset import forward_sweep
    from .param_geometry import is_lookup_input
    from .primitives import of

    def start(name):
        t = graph.tensors[name]
        return Law.DIFFUSE if t.encoding == "dense" else Law.FRAME if is_lookup_input(t) and not t.size.axes \
            else Law.UNKNOWN
    return forward_sweep(graph, lambda op, laws: of(op).capture_law(op, [laws[t.name] for t in op.inputs], scales),
                         start, lambda law, writes: join(law, *writes))


def _rank(cap: Mono | None, g: ParamGeometry) -> tuple[Mono, Mono] | None:
    """(r, own): the update's rank min(R, fan_in, fan_out) and the dimension min(R, fan_in) its own inputs span (the
    read fan-in: one column for a lookup); None where the exponent algebra cannot order them (not one power law)."""
    fi, fo = g.read_fan_in, g.fan_out
    own = fi if cap is None or fi.le(cap) else cap if cap.le(fi) else None
    if own is None or not (own.le(fo) or fo.le(own)):
        return None
    return own.min(fo), own


def _capture(frame: Mono, r: Mono, law: Law, null: bool, flat: bool, frame_stated: Stated) -> Obligation:
    """Capture on a frame of dimension ``frame`` by a rank-``r`` update (r <= frame)."""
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
        return Obligation(Outcome.OBSTRUCTED, "fewer directions than the frame on a diffuse law (rule C)",
                          (DIFFUSE_LAW,), correction)
    if law is Law.MEAN and not null:
        return Obligation(Outcome.CONDITIONAL, "a shared input mean the gradient picks up (rule B)",
                          (MEAN_GRADIENT_WITNESS,))
    if law is Law.MEAN:
        return Obligation(Outcome.UNDETERMINED, f"blind to position-constant inputs: rule B needs a key contrast, "
                                                f"else rule C (lr exponent +{correction})", (KEY_CONTRAST, DIFFUSE_LAW),
                          correction)
    return Obligation(Outcome.UNDETERMINED, f"an input law the graph does not determine (lr exponent +{correction} "
                                            "if diffuse)", (), correction)


def _persistence(law: Law, drift: str, spans: bool, decay: float | None) -> Obligation:
    """``spans``: the update's own inputs span the whole input space (R >= fan-in), so nothing leaves the frame."""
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
    """'none', 'vanishing' or 'order-one': the relative change per step of tensor ``x`` along every scaling axis."""
    change = d.delta.get(x)
    if change is None:
        return "none"
    gap = change - d.trained(x)
    return "vanishing" if isinstance(gap, Mono) and all(gap.get(a) < 0 for a in axes) else "order-one"


def _depth_axes(graph: Graph) -> dict[str, Mono]:
    """For each parameter used in a stream's repeated block, the stream's depth (only those that grow)."""
    from .roles import blocks
    out = {}
    for stream, block in blocks(graph).items():
        depth = graph.tensors[stream].producer.attrs.get("depth", ONE)
        if depth.axes:
            out.update({op.param.name: depth for op in block.ops if op.param is not None})
    return out


def certificates(d, optimizer, contract: Stated, updates: dict[str, int | None]) -> dict[str, Capture]:
    """A `Capture` for every trained matrix parameter whose transform states ``contract`` (the input-capture lr
    contract) and that is ever updated (``updates``: `onset.Onset.update`)."""
    from .calculus import FLAT_SPECTRUM, Transform
    from .onset import invariances
    from .param_geometry import param_geometry
    from .primitives import of
    from .primitives.base import ANY, POSITION
    from .walk import momentum_filter
    graph = d.graph
    geometry = param_geometry(graph)
    laws = input_laws(graph, {t: d.trained(t) for t in graph.tensors})
    kinds, _ = invariances(graph)
    depth = _depth_axes(graph)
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
        law = join(*(laws[op.inputs[0].name] for op in uses))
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
            own = _capture(frame, r, law, null, flat, OWN_FRAME_GAP)
            population = _capture(g.read_fan_in, r, law, null, flat, DICTIONARY_GAP)
            stated_filter = type(transform).momentum_filter is not Transform.momentum_filter
            decay = momentum_filter(transform)[2] if stated_filter else None
            persistence = _persistence(law, drift, g.read_fan_in.le(frame), decay)
        out[name] = Capture(
            law, null, updates[name], own, population, persistence,
            None if name not in depth else Obligation(
                Outcome.CONDITIONAL, f"depth {depth[name]}: first-update tangents J_l U_l with <r, J_l U_l> >= 0 "
                                     f"(<G, U> >= {CAPTURE_DESCENT.value('lower')} |G|_F^2 / (|G|_F + eps)); "
                                     "coherence Theta(L) and order-one transport stated", (DEPTH_CONE,)))
    return out
