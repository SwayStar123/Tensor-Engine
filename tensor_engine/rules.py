"""Per-op scale rules: the shared helpers, and the dispatch to each op's primitive (`tensor_engine.primitives`).

Each op gets three rules, all in terms of log-scale exponents of typical (RMS)
entry sizes:

* forward: size of the output at initialisation;
* delta:   size of the output's change after an update step (training dynamics);
* backward: size of the loss gradient w.r.t. each input, given the output's.

Parameters enter through two gauge-invariant exponents (see `ParamScales`):
``sigma`` for entries of the *effective* weight (multiplier x stored weight) at
init, and ``mu`` for entries of the effective weight's change per step. The
optimizer and the gauge only matter later, when (sigma, mu) are turned into
multipliers, init stds and learning rates. Free multipliers (``graph.scale(x)``
without a factor) enter through ``ctx.factor(op)``.

Forward and delta rules return a list of terms whose max is the output scale.
They are generic over `Affine` (while building the linear program) and `Mono`
(when evaluating a solution). Constraints and assumptions go through `ctx`.

The rule bodies live in the primitives; this module keeps what they share (`ParamScales`, the channels, the
sum and update gains, the term helpers). Rules read claims and these helpers through module globals at call
time, so tests can patch a claim in every module that holds it (`tests/patching.py`): every claim the rules
read is readable from here by name (`primitives.CLAIMS_USED`; a primitive's from the registry, so adding one needs
no edit here).
"""
from __future__ import annotations

import functools
from dataclasses import dataclass, replace
from typing import Any, Protocol

from .assumptions import (COPY_TIE_PAIRING, FRACTIONAL_UPDATE_OPERATOR, INDEPENDENT_UPDATE_OPERATOR,
                          ROUTED_SIGN_COHERENCE, SIGN_UPDATE_OPERATOR, SPLIT_DRAW_LAW, TESTED_USE_NONCANCELLATION,
                          UNBUILT_CHANGE_INDEPENDENCE, UPDATE_INPUT_ALIGNMENT, VALUE_CHANGE_COHERENCE, Assumptions,
                          Beta, Choice, Coherence, ExactRank, GradientScale, Propagation, Stated, Structure, coherence,
                          declared_positions)
from . import claims
from .claims import (ALIGNED_UPDATE_ACTION, EQUICORRELATED_SUM, FLAT_UPDATE_ACTION, INDEPENDENT_UPDATE_ACTION,
                     LINEAR_INIT_FORWARD, SIGN_UPDATE_COHERENCE, SUM_OF_MEAN_PLUS_NOISE,
                     PROPAGATION_SPLIT)
from .claims.core import read_under
from .exponents import ONE, Affine, Envelope, Mono, Scale, frac, mono_max
from .errors import DerivationError
from .graph import AVERAGED, COUNT, Op, Tensor, total_size
from .param_geometry import is_lookup_input


class Channel(Choice):
    """Where a change per step comes from, which sets how it adds up over residual blocks (see `delta`). A use carrying
    a route's selection splits "shared" / "local" by coherence across the members instead
    (`defn.matrix.SPLIT_DELTA`): only a route reads that split, depth reads both channels aligned."""
    SHARED = "shared"   # set directly by a parameter update: blocks share its direction
    LOCAL = "local"     # update-driven, then rotated by a random init matrix: read coherently (`depth_coherence`)
    PROP = "prop"       # inherited stream change acted on by an independent init map
    PROP_GROWN = "prop_grown"  # inherited stream change acted on by a grown map
    # Noise channels: not a change made by training but a random perturbation drawn fresh every step (a dropout
    # mask) at fixed parameters. Their rules are the change rules read under `noise_assumptions`; they never mix with
    # the change channels (`solve` sweeps them only for graphs with a noise source, `Primitive.noise_source`).
    NOISE = "noise"                     # a mask per coordinate: independent through every sum
    EXAMPLE_NOISE = "example_noise"     # a mask per example, shared over its positions and features (drop-path)
    # Not a change either: a tensor's deviation from its copies' symmetric point (`copies`), the change rules read on
    # the inputs' and the per-copy parameters' deviations.
    DEVIATION = "deviation"
    # Emitted in `Channel.DEVIATION` only: the part of a copy deviation along the copies' mean (a per-copy rescaling),
    # which a reader blind to its output's scale does not see (`copies.projected`).
    RESCALING = "rescaling"


CHANGE_CHANNELS = (Channel.SHARED, Channel.LOCAL, Channel.PROP, Channel.PROP_GROWN)
NOISE_CHANNELS = (Channel.NOISE, Channel.EXAMPLE_NOISE)


def sum_grows(size: Mono) -> bool:
    """Whether a repeated sum's number of terms grows along any scaling axis."""
    return any(power > 0 for _, power in size.powers)


def noise_assumptions(a: Assumptions, channel: Channel) -> Assumptions:
    """The assumptions a noise channel's rules run under: a perturbation of an input moves the output as a change
    does, so the noise channels use the change rules, read with the noise's own coherence; no primitive needs a rule
    of its own for it.

    A mask is drawn fresh every step and independently per block, so the noise is independent of every init weight (CLT,
    nothing built through any W^T, `Propagation(default=None)`: claims.LINEAR_INIT_FORWARD's hypothesis) and the noises
    of different blocks are independent (depth sums are random sums, `depth_coherence`). A per-coordinate mask
    (``NOISE``) is also independent of every grown part and every other activation, so every update structure and
    activation contraction is read as independent: even a sum aligned with the signal adds the noise incoherently
    (claims.DROPOUT_NOISE_SUM). A per-example mask (``EXAMPLE_NOISE``) multiplies the signal by one random scalar, so
    within a block it sums exactly as the signal does (the assumptions' own update structures and activation
    alignment)."""
    independent = dict(propagation=Propagation(default=None))
    if channel == Channel.NOISE:
        independent.update(update_alignment=Structure.INDEPENDENT, activation_alignment=Coherence.INDEPENDENT,
                           structures=tuple((name, Structure.INDEPENDENT) for name, _ in a.structures),
                           activation_alignments=tuple((name, Coherence.INDEPENDENT)
                                                       for name, _ in a.activation_alignments))
    return replace(a, **independent)


class Context(Protocol):
    assumptions: Assumptions
    channel: Channel   # see `delta`
    deviation_axis: str | None    # in `Channel.DEVIATION`: the copy axis the deviation is along (`copies`)
    tied: bool                    # a tied parameter's update read as its own copy deviation (`copies.trained_terms`)

    def emit(self, channel: Channel, term: Any) -> None: ...

    def require_le(self, expr: Any, bound: Mono, why: str) -> None: ...

    def regime(self, input_index: int | None, what: str, saturates: bool, gain: Mono) -> None: ...   # see `_regime`

    def issue(self, message: str) -> None: ...

    def saturate(self, op: Any, x: Any, cap: Any) -> Any: ...   # min(x, cap): a saturating rule

    def minimum(self, op: Op, left: Any, right: Any) -> Any: ...

    def factor(self, op: Op) -> Any: ...

    def deviation(self, t, axis: str) -> list | None: ...   # t's trained deviation along a copy axis (`copies`)


@dataclass(frozen=True)
class ParamScales:
    """A weight is a random init part plus a grown part (the sum of its updates).

    sigma: entry scale of the random init part (None: zero init, no random part);
    mu:    entry scale of one update step (None: parameters frozen, i.e. the "prop" and "local"
           channels, which follow changes of the inputs only);
    grown: entry scale of the accumulated updates, present whether or not updates are live.
    The random part acts like a random matrix (CLT / spectral gains, rotating changes into the
    "local" channel); the grown part acts like an update (aligned, keeping its channel). A use whose output a route
    sums over its members splits them by coherence instead (`defn.matrix.SPLIT_DELTA`).
    """
    sigma: Any
    mu: Any
    grown: Any = None

    @property
    def trained(self):
        """Entry scale of the trained weight: the larger of its init and grown parts (None: neither)."""
        return mono_max(part for part in (self.sigma, self.grown) if part is not None)


# ----- gains of a sum over `size` terms (all exponents) -------------------------------------

def init_gain(size: Mono) -> Mono:
    """Sum of `size` independent random terms (CLT): the noise term of `claims.SUM_OF_MEAN_PLUS_NOISE`."""
    return size * SUM_OF_MEAN_PLUS_NOISE.coef(1, "size")


def coherent_dims(op: Op, assumptions: Assumptions) -> tuple[str, ...]:
    """The names of the dims ``Assumptions.init_coherent`` reads this op coherent along at init: summed dims, a
    summed count, and its averaged count (`graph.AVERAGED`, an independent verdict: `average_coherence`), as
    `solve.resolve_assumptions` canonicalised them."""
    return next((dims for output, dims in assumptions.init_coherent or () if output.source is op.output.source), ())


def coherence_aliases(op: Op) -> dict[str, str]:
    """Feature spellings of a declared count over exactly the same coordinate, not additional sums."""
    return {slot_dim(op, total.axes[0]).name: total.count_alias for total in primitives.of(op).forward_sums(op)
            if total.count_alias is not None}


def canonical_coherence_dims(op: Op, dims: tuple[str, ...]) -> tuple[str, ...]:
    """Read each spelled coordinate as its count where the primitive declares an alias."""
    if not any(not name.startswith(COUNT) for name in dims):
        return dims
    aliases = coherence_aliases(op)
    return tuple(aliases.get(name, name) for name in dims)


@functools.cache
def _rule_set_reads_init_coherence(kind: str) -> bool:
    from .rulelang import COHERENT_SIZE, INIT_COHERENT, Flag, Var, walk
    rule_set = primitives.PRIMITIVES[kind].rule_set
    return rule_set is not None and any(isinstance(n, Flag) and n.name == INIT_COHERENT.name
                                        or isinstance(n, Var) and n.name == COHERENT_SIZE.name for n in walk(rule_set))


def reads_init_coherence(op: Op) -> bool:
    """Whether ``op``'s rules read its `Assumptions.init_coherent` entry (`rulelang.INIT_COHERENT`, `COHERENT_SIZE`)."""
    return _rule_set_reads_init_coherence(op.kind)


def init_coherent(op: Op, assumptions: Assumptions) -> bool:
    """Whether this contraction is read coherent at init along some summed dim (its averaged count aside)."""
    return any(name != AVERAGED for name in coherent_dims(op, assumptions))


def coherent_average_names(assumptions: Assumptions) -> tuple[str, ...]:
    """The output names of the averages ``Assumptions.init_coherent`` reads coherent along their averaged count."""
    return tuple(output.name for output, dims in assumptions.init_coherent or () if AVERAGED in dims)


def summed_links(op: Op) -> tuple[tuple, ...]:
    """The input and parameter slots of each coordinate a primitive declares summed in `ForwardSum.axes`."""
    prim = primitives.of(op)
    axes = tuple(axis for total in prim.forward_sums(op) for axis in total.axes or () if isinstance(axis, tuple))
    if not axes:
        return ()
    linked = primitives.base.linked_slots(op, prim.reduction_links(op))
    components = dict.fromkeys(tuple(linked.get(axis, (axis,))) for axis in axes)
    return tuple(ends for component in components
                 if (ends := tuple(end for end in component if end[0] in ("in", "param"))))


def slot_dim(op: Op, end: tuple):
    """The dim of an input or parameter axis (`summed_links`)."""
    return op.inputs[end[1]].dims[end[2]] if end[0] == "in" else getattr(op.param, end[1])[end[2]]


def unanchored_summed_dims(op: Op) -> tuple:
    """Dims reduced at known physical axes without evidence of their logical slots."""
    physical = dict.fromkeys(axis for total in primitives.of(op).forward_sums(op) for axis in total.axes or ()
                             if isinstance(axis, primitives.base.PhysicalSumAxis))
    return tuple(axis.dim for axis in physical)


def _summed_feature_dims(op: Op) -> tuple:
    return tuple(slot_dim(op, ends[0]) for ends in summed_links(op)) + unanchored_summed_dims(op)


def summed_dims(op: Op) -> tuple:
    """The dims ``op`` sums over, one per summed coordinate (`summed_links`), and the counts it sums over
    (`Primitive.count_dims`, its averaged count aside)."""
    counts = tuple(d for d in primitives.of(op).count_dims(op) if d.name != AVERAGED)
    return _summed_feature_dims(op) + counts


def coherence_dims(op: Op) -> tuple:
    """The dims an ``Assumptions.init_coherent`` entry of ``op`` may name: its summed dims and its averaged count (and
    a sum over copies' dims, `solve._check_coherent_tensors`)."""
    return _summed_feature_dims(op) + primitives.of(op).coherence_count_dims(op)


def coherent_entry(op: Op, assumptions: Assumptions) -> tuple:
    """The dims ``Assumptions.init_coherent`` reads ``op`` coherent along at init (`coherent_dims`, which
    `solve._check_coherent_tensors` checks against `coherence_dims` and a sum over copies' output dims), as the Lean
    rule model holds them. Reads only the names and the dims of the op's operands, parameter and output, and its counts
    where the entry names one (`graph.COUNT`: `count_dims` builds the op's dependence), no layout attribute."""
    sides = op.param.out_dims + op.param.in_dims if op.param else ()
    names = coherent_dims(op, assumptions)
    counts = primitives.of(op).coherence_count_dims(op) if any(name.startswith(COUNT) for name in names) else ()
    dims = {d.name: d for d in (*(d for t in op.inputs for d in t.dims), *sides, *op.output.dims, *counts)}
    unknown = sorted(set(names) - dims.keys())
    if unknown:
        raise DerivationError(f"init_coherent {op.output.name}: {unknown} name no dim of its operands or output")
    return tuple(dims[name] for name in names)


def coherent_size(op: Op, assumptions: Assumptions) -> Mono:
    """The size of the summed dims this sum is read coherent along at init (`coherent_entry` but its averaged count):
    its terms add as an LLN sum over them and a CLT sum over the rest."""
    return total_size(tuple(d for d in coherent_entry(op, assumptions) if d.name != AVERAGED))


def average_coherence(op: Op, assumptions: Assumptions, otherwise: Coherence | str) -> Coherence | str:
    """How ``op``'s average over its count adds at init: aligned where ``Assumptions.init_coherent`` reads it coherent
    along its averaged count (`graph.AVERAGED`; `provenance.COHERENT_AVERAGE`: claims.ATTEND_COHERENT_BOUND,
    WEIGHTED_SUM_COHERENT, DELTA_RULE_READOUT_MOMENT (1)), else ``otherwise``."""
    return Coherence.ALIGNED if AVERAGED in coherent_dims(op, assumptions) else otherwise


def gain_helper(fn, gain: bool = True):
    """A helper gain (built from claim terms): run through an open `claims.core.attributing` recorder, which tags it
    with the claim terms it came from (`claims.attainment.Symbolic`); ``gain`` False: a claim constant's scaling, not
    a gain of its own (`constant_read`)."""
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        return claims.core.helper_call(fn, args, kwargs, gain)
    return wrapped


def constant_read(fn):
    """A value built from a claim's constants or coefficients (`Claim.value` / `Claim.coef`) outside a helper gain:
    attributed to that claim's terms (`gain_helper`)."""
    return gain_helper(fn, gain=False)


@gain_helper
def sum_gains(size: Mono, how: Coherence | str) -> list[Mono]:
    """A sum of K = `size` terms of size 1, as a list of terms whose max is its size.

    Every sum in the engine is modelled the same way: each term is a common (coherent) direction
    of relative size K_eff^-1/2 plus an independent fluctuation, so the sum is
    K / sqrt(K_eff) + sqrt(K), i.e. max(K - K_eff/2, K/2) in exponents. ``how`` sets K_eff:
    "aligned" 1 (training has correlated the terms: LLN), "independent" K (CLT), or a fraction beta: K^beta.
    """
    # claims.EQUICORRELATED_SUM: K unit terms of average pairwise correlation c = 1/K_eff have
    # E[(sum)^2] = K + K(K-1)c, within a factor 2 of K + K^2/K_eff (1 <= K_eff): max(K - K_eff/2, K/2) in
    # exponents. Only aligned (exact) and independent (factor 2) are covered; the c of a beta is assumed.
    return effective_sum_gains(size, _effective_count(size, how))


def effective_sum_gains(size: Mono, effective: Scale) -> list[Scale]:
    """`sum_gains` at an effective count K_eff given as an exponent (1 <= K_eff <= K, e.g. a weight gradient's P_eff)."""
    return _prune(EQUICORRELATED_SUM.exponent(size=size, effective=effective))


@constant_read
def _effective_count(size: Mono, how: Coherence | str) -> Mono:
    """K_eff of a sum of K = `size` terms (see `sum_gains`); ``how`` a `Coherence` or a fraction beta."""
    how = coherence(how)
    if how == Coherence.ALIGNED:        # c = 1 = K^-aligned_fraction (claims.EQUICORRELATED_SUM)
        return size * EQUICORRELATED_SUM.value("aligned_fraction")
    if how == Coherence.INDEPENDENT:    # c = 0, read as K_eff = K^independent_fraction
        return size * EQUICORRELATED_SUM.value("independent_fraction")
    effective = size * frac(how)
    # claims.EQUICORRELATED_SUM's reading needs K_eff >= 1 (a correlation c = 1/K_eff <= 1)
    if isinstance(effective, (Mono, Envelope)) and not ONE.le(effective):
        raise DerivationError(f"effective count K_eff = {effective} < 1 ({how})")
    return effective


def depth_coherence(channel: Channel, op: Op, a: Assumptions) -> Coherence | Beta:
    """How a channel's per-block changes add over the L blocks of ``op``'s stream (`assumptions.DEPTH_COHERENCE`). The
    changes the blocks' own updates build add with the stated `Assumptions.depth_coherence`: their own changes
    ("shared"), rotated ones ("local", the Cauchy--Schwarz bound of claims.RESIDUAL_DEPTH_SUMS part (2)), a stream change
    acted on by their grown maps ("prop_grown") and the copies' deviations they cause ("deviation"). A stream change
    acted on by each block's independent mean-zero init map ("prop") adds independently; every change of blocks sharing
    their weights (`stream_depth_tied`) coherently; a noise drawn per block independently."""
    tied = stream_depth_tied(op, a)
    if channel in (Channel.SHARED, Channel.LOCAL, Channel.PROP_GROWN, Channel.DEVIATION):
        return Coherence.ALIGNED if tied else a.depth_coherence
    return Coherence.ALIGNED if tied and channel == Channel.PROP else Coherence.INDEPENDENT


def copy_common(op: Op, assumptions: Assumptions) -> bool:
    """Whether training built a part of the gradients of ``op``'s copies they share (`Assumptions.copy_common`;
    underived assumptions read every sum over copies as having one)."""
    return assumptions.copy_common is None or op.output.name in assumptions.copy_common


def stream_depth_tied(op, assumptions) -> bool:
    """Whether the repeated stream update ``op``'s L writes are read as the same vector (`Assumptions.depth_tied`)."""
    return assumptions.depth_tied is not None and op.output.name in assumptions.depth_tied


def _prune(terms: list) -> list:
    """Drop terms another term dominates on every ray (of two equal ones, the first is kept).

    Terms are compared through their difference, so this also works on `Affine` terms that differ by a
    constant (the same unknowns in each)."""
    def le(a, b) -> bool:
        diff = b - a
        if isinstance(diff, Affine):
            if diff.coeffs:
                return False
            diff = diff.const
        return ONE.le(diff)

    kept = []
    for i, t in enumerate(terms):
        if any(le(t, u) and (j < i or not le(u, t)) for j, u in enumerate(terms) if j != i):
            continue
        kept.append(t)
    return kept


def gradient_common(count: Mono, a: Assumptions, init: Coherence | str = Coherence.INDEPENDENT) -> Mono:
    """-K_eff/2, the relative size of the common part of the terms a gradient sums over ``count`` coordinates
    (`sum_gains`): aligned once training correlates them, ``init`` at init (the reading's gradient-independence
    regime)."""
    count = _effective_count(count, Coherence.ALIGNED if a.gradient_scale == GradientScale.TRAINING else init)
    return _common_size(count)


@constant_read
def _common_size(effective: Mono) -> Mono:
    """K_eff^-1/2: claims.EQUICORRELATED_SUM's first term's `effective` coefficient."""
    return effective * EQUICORRELATED_SUM.coef(0, "effective")


def aligned_gain(size: Mono, how: Coherence | str) -> Mono:
    """The max of `sum_gains`: one term unless ``size`` grows on one ray and shrinks on another."""
    return mono_max(sum_gains(size, how))


def value_change_gains(size: Mono, a: Assumptions) -> list[Mono]:
    """`sum_gains` of an averaged values' change over ``size`` positions: the more coherent of activation_alignment
    and value_independence (one position-shared weight change keeps its inputs' common part)."""
    return _prune(sum_gains(size, a.activation_alignment) + sum_gains(size, a.value_independence))


def value_change_stated(size: Mono, a: Assumptions) -> tuple[Stated, ...]:
    """`VALUE_CHANGE_COHERENCE` where the values' own reading changes `value_change_gains` (beats the alignment's)."""
    beats = value_change_gains(size, a) != _prune(sum_gains(size, a.activation_alignment))
    return (VALUE_CHANGE_COHERENCE,) if beats else ()


@gain_helper
def update_gains(fi: Mono, fo: Mono, how: Structure | str, positions: Mono = ONE,
                 rank: Mono | ExactRank | None = None, part: str = "whole") -> list[Mono]:
    """RMS-to-RMS gain of an update dW with entries of size 1 on the layer's input (terms of a max).

    ``part``: "whole", or the change channels' parts (`Channel`): "coherent" (a sign update's Stein term) and "own" (its
    fluctuation, mean zero given the input: claims.SIGN_UPDATE_COHERENCE terms 0 and 1); any other structure is read
    whole as coherent, with no own part.

    "flat" (flat spectrum over r = min(rank, fi, fo) directions; Muon, whose rank is that of the gradient it
        orthogonalises, ``rank`` = R, e.g. ~ the positions per step; None: R >= every fan): ||dW||_op =
        sqrt(fi fo / r), gain = fi - r/2 = max(fi - min(fi, fo)/2, fi - R/2). An `ExactRank` gives r's exponent
        directly. At any fixed r the gain exponent is fi, the same exponent as for an aligned update.
    Otherwise dW @ x is a sum over fan-in (`sum_gains`):
    "aligned" (rank one, built from past inputs): gain fi (LLN), the muP assumption.
    "sign" (Adam, sign descent: dW = sign(sum_p g_p x_p^T) over P positions): by Stein's lemma each
        input coordinate contributes a coherent sqrt(2/pi) c with c^2 ~ 1/P_eff plus an O(1)
        fluctuation: diluted by P_eff, gain max(fi - P_eff/2, fi/2). Gaussian model; `positions` is the
        declared or derived covariance P_eff. The actual response mu is not read (claims.SIGN_RESPONSE_SUM).
        Derivation and checks: docs/findings.md.
    "independent": fi/2 (CLT).
    """
    if part not in ("whole", "coherent", "own"):
        raise ValueError(f"unknown update gain part {part!r}")
    if part != "whole" and how == Structure.SIGN:
        coherent, own = SIGN_UPDATE_COHERENCE.exponent(fan_in=fi, positions=positions)
        return [coherent if part == "coherent" else own]
    if part == "own":
        return []
    if how == Structure.FLAT and isinstance(rank, ExactRank):      # claims.FLAT_UPDATE_ACTION at rank r
        return _present_terms(FLAT_UPDATE_ACTION, (0,), update=ONE, fan_in=fi, rank=rank.r, x=ONE)
    if how == Structure.FLAT:            # claims.FLAT_UPDATE_ACTION: rank min(rank cap, fi, fo), one term per cap
        return _prune(_present(FLAT_UPDATE_ACTION, update=ONE, fan_in=fi, rank=fi.min(fo), cap=rank, x=ONE))
    if how == Structure.ALIGNED:         # claims.ALIGNED_UPDATE_ACTION
        return [fi * ALIGNED_UPDATE_ACTION.coef(0, "fan_in")]
    if how == Structure.SIGN:            # claims.SIGN_UPDATE_COHERENCE (Stein's lemma)
        return _prune(SIGN_UPDATE_COHERENCE.exponent(fan_in=fi, positions=positions))
    if how == Structure.INDEPENDENT:     # claims.INDEPENDENT_UPDATE_ACTION
        return [fi * INDEPENDENT_UPDATE_ACTION.coef(0, "fan_in")]
    return sum_gains(fi, how)   # fractional coherences ("1/2", ...); validates ``how``


def tested_use_stated(how: Structure | str, positions: Mono, fan_in: Mono, routed: bool = False,
                      tied: bool = False) -> tuple[Stated, ...]:
    """What `update_gains`' reading of an update of structure ``how`` (over ``positions``) on its tested input rests
    on: an aligned update's coherence with that input, also at a width-free ``fan_in`` (its pairing's nonzero limit, which the certificate
    cannot decide: it carries no sample configuration); a sign-like update's non-cancellation and its declared P_eff,
    and its coherence over a routed member's M (``routed``), where ``fan_in`` (`claims.core.growing`) grows.
    Forward and backward alike. The declared P_eff is a declaration, stated even
    at P_eff = 1. ``tied``: the update is a tied parameter's, read whole as its own copy deviation
    (`copies.trained_terms`): its aligned pairing is replaced by `COPY_TIE_PAIRING`, logged for the bound
    `solve._tied_updates` decides, never stated."""
    if how == Structure.ALIGNED:
        return (COPY_TIE_PAIRING if tied else UPDATE_INPUT_ALIGNMENT,)
    if how != Structure.SIGN or not claims.core.growing(fan_in):
        return ()
    coherent = routed and claims.core.growing(positions)
    return TESTED_USE_NONCANCELLATION, declared_positions(positions), *((ROUTED_SIGN_COHERENCE,) if coherent else ())


def grown_operator(fi: Mono, fo: Mono, how: Structure | str) -> tuple[Stated, ...] | None:
    """What reading a grown map's update operator at its tested gain (`update_gains`) rests on, the per-matrix part of
    `GROWN_MAP_NEAR_IDENTITY`. None where even its largest gain (P_eff = 1) is below the floor every normalised update's
    RMS operator norm has (claims.NORMALIZED_UPDATE_OPERATOR): refuted. Nothing where its smallest gain (P_eff = fan_in)
    reaches that claim's ceiling fan_in or the update is flat, whose gain is its operator norm
    (claims.FLAT_UPDATE_ACTION). Otherwise the structure's reading (a str structure: a fractional coherence).
    The floor is capped at the ceiling on every ray: it passes it only where a fan falls below 1, which no size does."""
    floor = mono_max(claims.NORMALIZED_UPDATE_OPERATOR.exponent(fan_in=fi, fan_out=fo)).min(fi)
    if not floor.le(mono_max(update_gains(fi, fo, how))):
        return None
    if fi.le(mono_max(update_gains(fi, fo, how, positions=fi))) or how == Structure.FLAT:
        return ()
    if not isinstance(how, Structure):
        return (FRACTIONAL_UPDATE_OPERATOR,)
    return ({Structure.SIGN: SIGN_UPDATE_OPERATOR, Structure.INDEPENDENT: INDEPENDENT_UPDATE_OPERATOR}[how],)


@gain_helper
def propagation_gain(fi: Mono, fo: Mono, share: Mono | None, part: str = "whole") -> Mono:
    """RMS-to-RMS gain of a Gaussian W (entry scale 1) acting on a change of its input, relative to the change's size.

    The change splits into a part independent of W and a part built through W^T (`Propagation`): W acts on the first with
    the CLT gain fan_in/2 and on the second with the coherent gain fan_in - fan_out/2 (a change dx = W^T dy:
    W W^T dy is a coherent sum over fan_in). The built part has the relative size ``share`` (<= 0; 0: the whole change
    is built, the operator-norm bound, ||W||_op ~ sqrt(fi) + sqrt(fo), RMS gain ||W||_op sqrt(fi / fo); None: nothing is
    built). The gain exponent is the max of the two terms, so exponent(W dx) = max(CLT gain + |dx|, coherent gain +
    |built part|) (claims.PROPAGATION_SPLIT: proved sound for any dependence of the built part on W, by the operator norm,
    and independence of the rest). ``part``: "whole", or one of the two terms: "built" (needs a share) or "clt"."""
    # claims.PROPAGATION_SPLIT: term 0 for the built part (attained by dx = W^T dy, claims.TRANSPOSE_REUSE_ACTION; for
    # any other built part an operator-norm upper bound), term 1 the CLT term of the rest
    if part not in ("whole", "built", "clt"):
        raise ValueError(f"unknown propagation gain part {part!r}")
    if share is None:
        if part == "built":
            raise ValueError("no part of the change is built through W^T (share None)")
        read_under(UNBUILT_CHANGE_INDEPENDENCE, over=fi)
        return fi * LINEAR_INIT_FORWARD.coef(0, "fan_in")
    read_under(SPLIT_DRAW_LAW)        # the core reads the split's premises at any fan-in
    if part != "built":
        read_under(UNBUILT_CHANGE_INDEPENDENCE, over=fi)
    terms = PROPAGATION_SPLIT.exponent(sigma=ONE, fan_in=fi, fan_out=fo, dx=ONE, factor=ONE, share=share)
    return mono_max(terms) if part == "whole" else terms[0 if part == "built" else 1]


def activation_alignment(op: Op, a: Assumptions) -> Coherence:
    """How op's activation changes contract with what they meet: its own entry of `Assumptions.activation_alignments`,
    else the global one."""
    return dict(a.activation_alignments).get(op.output.name, a.activation_alignment)


def param_structure(op: Op, a: Assumptions) -> Structure | str:
    """The update structure of op's parameter: optimizers can differ per parameter (e.g. HyperP: Muon for hidden
    matrices, Adam for the head)."""
    return dict(a.structures).get(op.param.name, a.update_alignment)


def update_rank(op: Op, a: Assumptions) -> Mono | ExactRank | None:
    """Cap R on the rank of op's parameter's "flat" updates, or the rank itself (`ExactRank`); None: R >= every fan,
    and for a lookup use, which reads one column of the update whatever its rank (claims.LINEAR_LOOKUP)."""
    return None if is_lookup_input(op.inputs[0]) else dict(a.update_ranks).get(op.param.name)


def built_share(a: Assumptions, op: Op) -> Mono | None:
    """The exponent of the part of op's input change that was built through its weight's transpose, relative to the
    change (`Assumptions.propagation`; underived assumptions read it as the whole change, `Propagation`'s default)."""
    return (a.propagation or Propagation()).share(op.output.name)


def _bounded(ctx: Context, op: Op, x, what: str) -> None:
    ctx.require_le(x, ONE, f"{what} of {op.kind} {op.output.name} must be O(1)")


def _regime(ctx: Context, op: Op, x, input_index: int | None, what: str, saturates: bool = True,
            gain: Mono = ONE) -> None:
    """Declare an O(1)-referenced operand read and impose its upper bound when saturating."""
    ctx.regime(input_index, what, saturates, gain)
    if saturates:
        _bounded(ctx, op, x + gain, what)


def acting_routes(channel: Channel, decorrelates: bool) -> tuple[Channel | None, Channel | None]:
    """Where a map (a parameter, or an input an op reads as one) acting on an input change sends its init and grown
    parts (None: kept in ``channel``).
    Grown terms are read aligned (PROP_GROWN). An init map that ``decorrelates`` its input (drawn independently per
    block with mean zero, dense or diagonal) is read independently (PROP); a constant init map keeps the incoming
    channel."""
    if channel == Channel.PROP:
        return None, Channel.PROP_GROWN
    if channel == Channel.PROP_GROWN and decorrelates:
        return Channel.PROP, None
    return None, None


def route(ctx: Context, terms: list, to: Channel | None) -> list:
    """``terms`` kept in ``ctx.channel`` (``to`` None), else emitted to ``to`` (none kept)."""
    if to is None:
        return terms
    for term in terms:
        ctx.emit(to, term)
    return []


def _present(claim, **inputs) -> list:
    """The claim's exponent terms whose inputs are all present (None: no change in this channel)."""
    return _present_terms(claim, range(len(claim.terms)), **inputs)


def _present_terms(claim, indices, **inputs) -> list:
    """Selected claim terms whose inputs are all present."""
    present = {name: value for name, value in inputs.items() if value is not None}
    kept = tuple(index for index in indices if all(name in present for name, _ in claim.terms[index]))
    return claim.restricted(kept).exponent(**present)


def broadcast_mean(a: "Assumptions", op: Op):
    """The exponent of the mean a broadcast parameter sum reads at the op's use (None: exactly zero)."""
    means = dict(a.broadcast_means or ())
    if op.output.name not in means:
        raise DerivationError(f"{op.kind} op {op.output.name!r}, parameter {op.param.name!r}: "
                              "broadcast gradient mean was not resolved")
    mean = means[op.output.name]
    if mean.exponent is None or (mean.training_only and a.gradient_scale == GradientScale.INIT):
        return None
    return mean.exponent


# ----- rules: dispatched to the op's primitive ------------------------------------------------------------------

class _PureForwardContext:
    """Reject context access by a forward rule whose Lean certificate is effect-free."""

    def __init__(self, op: Op, theorem: str):
        object.__setattr__(self, "message", (
            f"{op.kind} {op.output.name}: forward rule accesses context, inconsistent with {theorem}"))

    def __getattribute__(self, name):
        if name == "message":
            return object.__getattribute__(self, name)
        raise RuntimeError(object.__getattribute__(self, "message"))

    def __setattr__(self, name, value):
        raise RuntimeError(object.__getattribute__(self, "message"))


def forward(op: Op, xs: list, p: ParamScales | None, ctx: Context) -> list:
    """Terms of the output's scale at init (their max), from the inputs' scales ``xs`` (`Primitive.forward`).

    A pretrained frozen weight (`Param.pretrained`: random init sigma, no update, a grown part: trained, then frozen)
    is already random + grown at the start of fine-tuning. The primitive's forward reads its random part (and a
    zero-init weight's grown part, `LINEAR_ZERO_INIT_GROWN`); the grown part of a random one acts on the input as an
    update of that size would, which is the primitive's change rule for a live update (mu = grown) with the input
    unchanged (sigma stays: some rules read it, e.g. a norm's gain).
    (A trainable weight's ``grown`` is what its updates will add, not part of its init: ``mu`` is set.)

    That change is a parameter update's, so it is read in the shared channel, whichever channel the context was left in
    by the previous op's delta calls (`solve._delta_terms` ends in "prop_grown": a normalized residual's step sums
    over depth with the channel's coherence, so the term depended on the order the ops were evaluated in). Every term
    of it counts toward the forward scale, including those the rule emits to another channel (an update's own
    fluctuation, sent to "local", is part of the grown part's size: `_Emitted`)."""
    primitive = primitives.of(op)
    theorem = primitives.forward_homogeneity_theorem(op)
    forward_ctx = _PureForwardContext(op, theorem) if theorem is not None else ctx
    terms = primitive.forward(op, xs, p, forward_ctx)
    if p is not None and p.sigma is not None and p.mu is None and p.grown is not None:
        grown, channel, ctx.channel = _Emitted(ctx), ctx.channel, Channel.SHARED
        try:
            terms = terms + primitive.delta(op, xs, [None] * len(xs), ParamScales(p.sigma, p.grown, None), grown)
        finally:
            ctx.channel = channel
        terms = terms + grown.terms
    primitives.check_forward_homogeneity(op, xs, terms)
    return terms


class _Emitted:
    """``ctx`` (set to the shared channel), collecting the terms a rule emits to other channels instead of sending
    them."""

    def __init__(self, ctx):
        self._ctx, self.terms = ctx, []

    def emit(self, channel: Channel, term) -> None:
        self.terms.append(term)

    def __getattr__(self, name):
        return getattr(self._ctx, name)


def ranking_maps(t: Tensor) -> list[Op]:
    """The maps keeping the per-position order of ``t``'s entries along its last dim (`Primitive.order_preserving`),
    from ``t``'s producer back."""
    maps = []
    while t.producer is not None and primitives.of(t.producer).order_preserving(t.producer, t.dims[-1]):
        maps.append(t.producer)
        t = t.producer.inputs[0]
    return maps


def ranking_tensor(t: Tensor) -> Tensor:
    """Where the per-position order of ``t``'s entries along its last dim is formed: the first tensor back not
    produced by one of its `ranking_maps`."""
    maps = ranking_maps(t)
    return maps[-1].inputs[0] if maps else t


def ranked(op: Op) -> Tensor | None:
    """The input op ranks (`rulelang.RuleSet.ranks`), if any."""
    rs = primitives.of(op).rule_set
    return None if rs is None or rs.ranks is None else op.inputs[rs.ranks]


def require_logits(op: Op) -> None:
    """A stated Gram cannot supply the normalised row's missing score operand."""
    if primitives.of(op).dependence(op).logits is None:
        raise DerivationError(f"{op.output.name}: overlap needs the verified source of the weights' logits")


def operands(op: Op) -> tuple:
    """The tensors op's rules read (``xs``, ``dxs``): its inputs, then the `ranking_tensor` of a ranked input (a margin is
    a difference of the ranked entries, read where their order is formed; a selection bias's own differences are
    `route.SELECTION_BIAS`'s), then the verified logits of a `RuleSet.reads_logits` rule if available."""
    x, rs = ranked(op), primitives.of(op).rule_set
    ranking = () if x is None else (ranking_tensor(x),)
    logits = primitives.of(op).dependence(op).logits if rs is not None and rs.reads_logits else None
    return (*op.inputs, *ranking) if logits is None else (*op.inputs, *ranking, logits)


def reselects(op: Op) -> bool:
    """Whether op's selection can change with its ranking: it ranks an input (`ranked`) and does not select every
    member at every size (``selects_all``, `rulelang.RuleSet.ranks`)."""
    return ranked(op) is not None and not op.attrs["selects_all"]


def delta(op: Op, xs: list, dxs: list, p: ParamScales | None, ctx: Context) -> list:
    """Terms for the change of op's output, for one change channel (``ctx.channel``) (`Primitive.delta`).

    Channels differ in how they add up over the L blocks of a residual stack (`depth_coherence`): ``shared`` is the
    direct parameter update, ``local`` has crossed a random init map, and inherited stream changes are split into
    init-map ``prop`` and grown-map ``prop_grown`` channels. Below a route the members' changes split by coherence
    across them (`defn.matrix.SPLIT_DELTA`, read by `Route.delta`).
    Parameters are live only in the "shared" call (``p.mu is None`` otherwise).
    ``xs`` and ``dxs`` are the `operands`' scales and changes; ``dxs[i] is None``: operand i has no change in this
    channel. A rule sends a term to
    another channel with ``ctx.emit``.
    """
    return primitives.of(op).delta(op, xs, dxs, p, ctx)


def backward(op: Op, xs: list[Mono], g: Mono, p: ParamScales | None, factor: Mono | None,
             a: Assumptions) -> list[Mono]:
    """Gradient scale w.r.t. each input, given gradient scale ``g`` of the output (`Primitive.backward`)."""
    return primitives.of(op).backward(op, xs, g, p, factor, a)


def copy_backward(op: Op, xs: list[Mono], g: Mono, p: ParamScales | None, factor: Mono | None, a: Assumptions, numeric_scales,
                  sym) -> tuple[list, list]:
    """The gradients of the inputs and their centered parts along the copy axes, given the copies' state ``sym``
    (`copies.OpSymmetry`; `Primitive.copy_backward`)."""
    return primitives.of(op).copy_backward(op, xs, g, p, factor, a, numeric_scales, sym)


def param_activation(op: Op, xs: list[Mono], a: Assumptions, factor: Mono = ONE) -> Mono:
    """Gradient entries of the effective parameter are (output grad) + this (`Primitive.param_activation`).

    A shared (broadcast) vector parameter's gradient sums over its copies. A multiplier fused
    into a linear use scales that use's gradient contribution.

    Convention: this is one use's gradient, i.e. the step's gradient is the mean over the parameter's uses: the mean
    loss's (`torch_model.loss_fn`, `validate`, `step_constants`) for a parameter used once per loss position, else
    times its positions over the loss's (`solve.mean_shares`); tensor gradients are the position-summed loss's (O(1)
    per output entry). The mean's coherent part is one use's (the aligned reading, `USE_SUM_NONCANCELLATION_BEYOND_SAMPLE`
    where the uses grow), its noise one use's / sqrt(P_noise), which `sde` reads as B^-1/2.
    """
    return primitives.of(op).param_activation(op, xs, a, factor)


# The claims the shared helpers above read (imported above); each primitive declares its own (`Primitive.claims`).
HELPER_CLAIMS = ("SUM_OF_MEAN_PLUS_NOISE", "EQUICORRELATED_SUM", "FLAT_UPDATE_ACTION", "ALIGNED_UPDATE_ACTION",
                 "SIGN_UPDATE_COHERENCE", "INDEPENDENT_UPDATE_ACTION", "LINEAR_INIT_FORWARD", "PROPAGATION_SPLIT")


def bind_claims(names) -> None:
    """Make every claim the rules read an attribute of this module, the claims package's object: the registry
    calls this once it knows the primitives' claims (`primitives.CLAIMS_USED`). Tests patch a claim by identity in
    every module holding it (`tests/patching.py`), so these must be plain attributes, not computed on access."""
    globals().update({name: getattr(claims, name) for name in names})


from . import primitives  # noqa: E402  (last: the primitives import this module's helpers)
