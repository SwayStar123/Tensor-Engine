"""Per-op scale rules.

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
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Protocol

from .claims import (ACT_BACKWARD, ACT_BOUNDED_FORWARD, ACT_LIPSCHITZ, ACT_RELU_FORWARD, ACT_SIGMOID_FORWARD,
                     ADD_BACKWARD, ADD_BOUND, ADD_FORWARD, ALIGNED_UPDATE_ACTION, ATTEND_BACKWARD_PROBS,
                     ATTEND_BACKWARD_VALUES, ATTEND_MEAN_PLUS_NOISE, BROADCAST_BACKWARD_SUM, CONCAT_FORWARD,
                     CONTRACT_BACKWARD_KEYS, CONTRACT_BACKWARD_QUERIES, CONTRACT_INIT_FORWARD, CONTRACT_SELF_DIAGONAL,
                     EQUICORRELATED_SUM, EXPAND_FORWARD, FLAT_UPDATE_ACTION, GAIN_BACKWARD, GAIN_DELTA, GAIN_FORWARD,
                     GAIN_PARAM_GRADIENT, INDEPENDENT_UPDATE_ACTION, L2_NORM_BACKWARD, L2_NORM_OUTPUT, LERP_BACKWARD,
                     LERP_DELTA, LERP_FORWARD, LINEAR_BACKWARD_ALIGNED, LINEAR_BACKWARD_RANDOM, LINEAR_INIT_COHERENT, LINEAR_INIT_FORWARD,
                     LINEAR_ZERO_INIT_GROWN, MUL_BACKWARD, MUL_DELTA, MUL_FORWARD, NORMALIZED_RESIDUAL_BACKWARD,
                     NORMALIZED_RESIDUAL_FORWARD, RESHAPE_FORWARD, RESIDUAL_BACKWARD, RESIDUAL_DEPTH_BOUND,
                     RESIDUAL_FORWARD, RMS_NORM_BACKWARD, RMS_NORM_OUTPUT, ROPE_ROTATION, SIGN_UPDATE_COHERENCE,
                     SOFTMAX_DERIVATIVE, SOFTMAX_UNIFORM_INIT, SUM_OF_MEAN_PLUS_NOISE, TRANSPOSE_REUSE_ACTION)
from .exponents import ONE, Affine, Mono, frac, mono_max
from .graph import BOUNDED_INPUT, Graph, Op, total_size


@dataclass(frozen=True)
class Assumptions:
    """Modelling choices that the derivation depends on. They are config, not truths.

    update_alignment: the spectral structure of a matrix update dW, which sets how it acts
        on the layer's input. It belongs to the optimizer (see `derive_for`).
        "aligned": dW is (close to) rank one and built from past inputs, which are
        correlated with current inputs, so dW @ x sums coherently over fan_in (law of
        large numbers). The muP assumption; fits SGD and Adam.
        "flat": dW has a flat spectrum over min(fan_in, fan_out) directions (orthogonalised
        updates: Muon, MuonH), so the same Frobenius size acts sqrt(min) more weakly.
        "independent": dW acts like a random matrix (CLT).
    delta_propagation: how a fixed initial W acts on a *change* of its input.
        "spectral": worst case, bounded by W's operator norm. This covers the
        correlation created by backprop through W^T (e.g. readout weights and
        feature updates), and is what the spectral condition for feature learning
        uses. "independent": CLT, as at initialisation.
    activation_alignment: how the *change* of one activation contracts with another
        (e.g. dq . k in attention). "aligned": training correlates them (LLN), which is
        why muP uses 1/d attention. "independent": CLT.
    gradient_scale: which gradient scales to report (they set SGD learning rates and
        Adam epsilon). "init": sums of independent terms cancel (CLT), as at init.
        "training": training correlates the terms of sums such as sum_j g_j v_j or a
        shared parameter's gradient across heads, so they add coherently (LLN), and the
        update dW contributes to backprop through W^T. Training scales are the larger,
        so they are the ones stability needs.
    depth_alignment: how the parameter-driven changes of L repeated residual blocks add
        up (a coherence, see `sum_gains`). "diluted" (default): the direction the blocks share
        (from correlated backward signals) has relative size K^-1/2 with K = the graph's
        ``depth_dilution``, so the sum is max(L / sqrt(K), sqrt(L)). With K fixed (the default)
        this is CompleteP's "aligned" (factor L) asymptotically. Measured K ~ 20-50 for a small
        transformer, roughly independent of width and positions (docs/findings.md). Applies to
        the "shared" channel (changes set directly by an update).
    local_depth_alignment: the same for the "local" channel (update-driven change that
        passed through a block's own random init matrix).
    value_independence: beta in [0, 1]; the values attention averages over T key positions
        behave like T^beta independent ones (the coherence "beta" in `sum_gains`). 1 =
        independent positions; smaller = correlated (repeated tokens, shared context). At init
        (uniform attention) the output is then ~ T^(-beta/2) of the value scale. See
        docs/findings.md for measured values.
    init_coherent: output names of the growing contractions (a linear use summing over a growing side, or a
        ``contract``) that are coherent at init: E[w x] (E[a b]) can be nonzero because an operand carries the
        other's random source (weight reuse: a tied head reading its own embedding, shared query / key
        projections). They sum like a law of large numbers instead of the CLT. None (default): derived from
        the graph's structure by `derive` (`provenance.init_coherence`); a tuple overrides it.
    """

    update_alignment: str = "aligned"
    structures: tuple[tuple[str, str], ...] = ()     # per-parameter update_alignment overrides
    delta_propagation: str = "spectral"
    activation_alignment: str = "aligned"
    gradient_scale: str = "training"
    depth_alignment: str = "diluted"
    local_depth_alignment: str = "diluted"
    value_independence: str = "1"
    update_ranks: tuple[tuple[str, Mono], ...] = ()  # per-parameter cap R on a "flat" update's rank (see update_gains)
    init_coherent: tuple[str, ...] | None = None


class Context(Protocol):
    assumptions: Assumptions
    channel: str   # "shared", "local" or "prop", see `delta`

    def emit(self, channel: str, term: Any) -> None: ...

    def require_le(self, expr: Any, bound: Mono, why: str) -> None: ...

    def exact(self, op: Op, x: Any) -> Any: ...   # exact scale of a norm's input

    def factor(self, op: Op) -> Any: ...


@dataclass(frozen=True)
class ParamScales:
    """A weight is a random init part plus a grown part (the sum of its updates).

    sigma: entry scale of the random init part (None: zero init, no random part);
    mu:    entry scale of one update step (None: parameters frozen, i.e. the "prop" and "local"
           channels, which follow changes of the inputs only);
    grown: entry scale of the accumulated updates, present whether or not updates are live.
    The random part acts like a random matrix (CLT / spectral gains, rotating changes into the
    "local" channel); the grown part acts like an update (aligned, keeping its channel).
    """
    sigma: Any
    mu: Any
    grown: Any = None


# ----- gains of a sum over `size` terms (all exponents) -------------------------------------

def init_gain(size: Mono) -> Mono:
    """Sum of `size` independent random terms (CLT): the noise term of `claims.SUM_OF_MEAN_PLUS_NOISE`."""
    return size * SUM_OF_MEAN_PLUS_NOISE.coef(1, "size")


def sum_gains(size: Mono, how: str, diluted_by: Mono = ONE) -> list[Mono]:
    """A sum of K = `size` terms of size 1, as a list of terms whose max is its size.

    Every sum in the engine is modelled the same way: each term is a common (coherent) direction
    of relative size K_eff^-1/2 plus an independent fluctuation, so the sum is
    K / sqrt(K_eff) + sqrt(K), i.e. max(K - K_eff/2, K/2) in exponents. ``how`` sets K_eff:
    "aligned" 1 (training has correlated the terms: LLN), "independent" K (CLT), "diluted"
    ``diluted_by`` (a shared direction diluted by that many independent contributions, e.g. the
    graph's P_eff positions), or a fraction beta: K^beta.
    When the axes of K and K_eff differ, neither term dominates everywhere; the solver then finds
    the min-of-power-laws rule (`solve._couplings`).
    """
    # claims.EQUICORRELATED_SUM: K unit terms of average pairwise correlation c = 1/K_eff have
    # E[(sum)^2] = K + K(K-1)c, within a factor 2 of K + K^2/K_eff (1 <= K_eff): max(K - K_eff/2, K/2) in
    # exponents. Only aligned (exact) and independent (factor 2) are covered; the c of "diluted" / beta is assumed.
    return _prune(EQUICORRELATED_SUM.exponent(size=size, effective=_effective_count(size, how, diluted_by)))


def _effective_count(size: Mono, how: str, diluted_by: Mono = ONE) -> Mono:
    """K_eff of a sum of K = `size` terms (see `sum_gains`)."""
    if how == "aligned":        # c = 1 = K^-aligned_fraction (claims.EQUICORRELATED_SUM)
        return size * EQUICORRELATED_SUM.value("aligned_fraction")
    if how == "independent":    # c = 0, read as K_eff = K^independent_fraction
        return size * EQUICORRELATED_SUM.value("independent_fraction")
    effective = diluted_by if how == "diluted" else size * frac(how)
    # claims.EQUICORRELATED_SUM's reading needs K_eff >= 1 (a correlation c = 1/K_eff <= 1)
    if isinstance(effective, Mono) and not ONE.le(effective):
        raise ValueError(f"effective count K_eff = {effective} < 1 ({how})")
    return effective


def _prune(terms: list) -> list:
    """Drop terms another term dominates on every axis (of two equal ones, the first is kept).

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


def aligned_gain(size: Mono, how: str) -> Mono:
    """Single-term `sum_gains` ("aligned" or "independent")."""
    (gain,) = sum_gains(size, how)
    return gain


def update_gains(fi: Mono, fo: Mono, how: str, positions: Mono = ONE, rank: Mono | None = None) -> list[Mono]:
    """RMS-to-RMS gain of an update dW with entries of size 1 on the layer's input (terms of a max).

    "flat" (flat spectrum over r = min(rank, fi, fo) directions; Muon, whose rank is that of the gradient it
        orthogonalises, ``rank`` = R, e.g. ~ the positions per step; None: R >= every fan): ||dW||_op =
        sqrt(fi fo / r), gain = fi - r/2 = max(fi - min(fi, fo)/2, fi - R/2). R = 1 is the aligned gain fi.
    Otherwise dW @ x is a sum over fan-in (`sum_gains`):
    "aligned" (rank one, built from past inputs): gain fi (LLN), the muP assumption.
    "sign" (Adam, sign descent: dW = sign(sum_p g_p x_p^T) over P positions): by Stein's lemma each
        input coordinate contributes a coherent sqrt(2/pi) c with c^2 ~ 1/P_eff plus an O(1)
        fluctuation: diluted by P_eff, gain max(fi - P_eff/2, fi/2). Derivation and
        checks: docs/findings.md.
    "independent": fi/2 (CLT).
    """
    if how == "flat":                    # claims.FLAT_UPDATE_ACTION: rank min(rank cap, fi, fo), one term per cap
        return _prune(_present(FLAT_UPDATE_ACTION, update=ONE, fan_in=fi, rank=fi.min(fo), cap=rank, x=ONE))
    if how == "aligned":                 # claims.ALIGNED_UPDATE_ACTION
        return [fi * ALIGNED_UPDATE_ACTION.coef(0, "fan_in")]
    if how == "sign":                    # claims.SIGN_UPDATE_COHERENCE (Stein's lemma)
        return _prune(SIGN_UPDATE_COHERENCE.exponent(fan_in=fi, positions=positions))
    if how == "independent":             # claims.INDEPENDENT_UPDATE_ACTION
        return [fi * INDEPENDENT_UPDATE_ACTION.coef(0, "fan_in")]
    return sum_gains(fi, how, positions)   # fractional coherences ("1/2", ...)


def _structure(op: Op, a: Assumptions) -> str:
    """Update structure of op's parameter: optimizers can differ per parameter (e.g. HyperP: Muon for
    hidden matrices, Adam for the head)."""
    return dict(a.structures).get(op.param.name, a.update_alignment)


def _positions(op: Op) -> Mono:
    return op.attrs.get("positions", ONE)


def _rank(op: Op, a: Assumptions) -> Mono | None:
    """Cap R on the rank of op's parameter's "flat" updates (None: R >= every fan)."""
    return dict(a.update_ranks).get(op.param.name)


def propagation_gain(fi: Mono, fo: Mono, a: Assumptions) -> Mono:
    """RMS-to-RMS gain of a Gaussian W (entry scale 1) acting on a change of its input.

    Spectral: ||W||_op ~ sqrt(fi) + sqrt(fo), and RMS gain = ||W||_op * sqrt(fi / fo).
    """
    if a.delta_propagation == "independent":             # claims.LINEAR_INIT_FORWARD (input independent of W)
        return fi * LINEAR_INIT_FORWARD.coef(0, "fan_in")
    # claims.TRANSPOSE_REUSE_ACTION: attained by a change built by backprop through W itself, dx = W^T dy; applied to
    # every input change of W (for other dx an operator-norm upper bound, not proved)
    return mono_max(TRANSPOSE_REUSE_ACTION.exponent(sigma=ONE, fan_in=fi, fan_out=fo, dx=ONE, factor=ONE))


def _l2_shift(op: Op) -> Mono:
    """A unit-L2 norm over D entries makes each entry D^-1/2 (unit-RMS: 1)."""
    if op.kind == "norm" and op.attrs.get("norm_kind") == "l2":       # claims.L2_NORM_OUTPUT
        (shift,) = L2_NORM_OUTPUT.exponent(gain=ONE, size=total_size(op.attrs["over"]))
        return shift
    return ONE


def _norm_output(op: Op, p: ParamScales | None):
    """Output scale of a norm: its gain's (claims.RMS_NORM_OUTPUT, for any input), then the unit-L2
    conversion for an "l2" norm."""
    (out,) = RMS_NORM_OUTPUT.exponent(gain=p.sigma if p else ONE)
    return out + _l2_shift(op)


def _broadcast(op: Op) -> Mono:
    """Size of the dims a vector parameter is shared (broadcast) across."""
    return op.output.size - op.param.fan_out


def _concat(op: Op, parts: list) -> list:
    """Scale of a concatenation (or of its change): the size-weighted mean square, ms = sum_i size_i ms_i / total
    (claims.CONCAT_FORWARD), so each part contributes scale_i + (size_i - total) / 2. A part without a change
    (None) contributes nothing."""
    return [term for part, x in zip(parts, op.inputs) if part is not None
            for term in _present(CONCAT_FORWARD, a=part, size_a=x.size, total=concat_total(op))]


def concat_total(op: Op) -> Mono:
    """Leading order of a concatenation's size, sum_i N^size_i: the largest part's size. Every axis grows, so that
    is the componentwise max; it must be one of the parts' sizes (parts growing along different axes have no
    single leading part, and their sum is not a power law)."""
    sizes = [x.size for x in op.inputs]
    total = mono_max(sizes)
    if total not in sizes:
        raise NotImplementedError(f"concat {op.output.name}: no part dominates the size ({sizes})")
    return total


def _bounded(ctx: Context, op: Op, x, what: str) -> None:
    ctx.require_le(x, ONE, f"{what} of {op.kind} {op.output.name} must be O(1)")


def _sum(*parts):
    """Sum of exponents, or None if any part is absent (a change that does not occur)."""
    if any(x is None for x in parts):
        return None
    total = parts[0]
    for x in parts[1:]:
        total = total + x
    return total


def _keep(*terms) -> list:
    return [t for t in terms if t is not None]


def _present(claim, **inputs) -> list:
    """The claim's exponent terms whose inputs are all present (None: no change in this channel)."""
    present = {name: value for name, value in inputs.items() if value is not None}
    kept = tuple(term for term in claim.terms if all(name in present for name, _ in term))
    return replace(claim, terms=kept).exponent(**present)


def _pick(terms: list, a: "Assumptions"):
    """Of a sum's coherent (training) and independent (CLT) terms, the one the assumptions select."""
    return terms[0] if a.gradient_scale == "training" else terms[1]


def _product_delta(a, da, b, db, gain: Mono) -> list:
    """Change of a bilinear product a*b (summed over `gain`): da*b + a*db + da*db (claims.MUL_DELTA)."""
    return [term + gain for term in _present(MUL_DELTA, a=a, da=da, b=b, db=db)]


# ----- rules --------------------------------------------------------------------------------

def forward(op: Op, xs: list, p: ParamScales | None, ctx: Context) -> list:
    x = xs[0]
    kind = op.kind
    if kind == "linear":
        fi, fo = Graph.fans(op)
        k, a = ctx.factor(op), ctx.assumptions
        if p.sigma is None:
            # zero init: exactly zero at init; downstream ops see the size it grows to
            return [term for gain in update_gains(fi, fo, _structure(op, a), _positions(op), _rank(op, a))  # claims.LINEAR_ZERO_INIT_GROWN
                    for term in LINEAR_ZERO_INIT_GROWN.exponent(grown=p.grown, gain=gain, x=x, factor=k)]
        if op.output.name in (a.init_coherent or ()):
            # the input carries this weight's own row (weight reuse): a coherent sum (claims.LINEAR_INIT_COHERENT)
            return LINEAR_INIT_COHERENT.exponent(sigma=p.sigma, fan_in=fi, x=x, factor=k)
        return LINEAR_INIT_FORWARD.exponent(sigma=p.sigma, fan_in=fi, x=x, factor=k)
    if kind == "bias":     # claims.ADD_FORWARD; zero init: downstream sees its grown size
        return ADD_FORWARD.exponent(a=x, b=p.grown if p.sigma is None else p.sigma)
    if kind == "act":
        fn = op.attrs["fn"]
        if fn in BOUNDED_INPUT:
            _bounded(ctx, op, x, "input")
        if fn == "relu":                    # claims.ACT_RELU_FORWARD
            return ACT_RELU_FORWARD.exponent(x=x)
        if fn in ("tanh", "silu", "gelu"):  # claims.ACT_BOUNDED_FORWARD
            return ACT_BOUNDED_FORWARD.exponent(x=x)
        if fn == "sigmoid":                 # claims.ACT_SIGMOID_FORWARD: sigmoid(0) = 1/2, so its output is O(1)
            return ACT_SIGMOID_FORWARD.exponent()   # whatever the input's scale (the rule said the input's scale)
        return [x]
    if kind == "norm":
        return [_norm_output(op, p)]
    if kind == "add":
        return ADD_FORWARD.exponent(a=xs[0], b=xs[1])
    if kind == "gain":
        return GAIN_FORWARD.exponent(sigma=p.sigma, x=x)
    if kind == "lerp":
        return LERP_FORWARD.exponent(a=xs[0], b=xs[1], sigma=p.sigma)
    if kind == "offset":
        return ADD_FORWARD.exponent(a=x, b=ONE)
    if kind == "mul":
        return MUL_FORWARD.exponent(a=xs[0], b=xs[1])
    if kind == "scale":
        return GAIN_FORWARD.exponent(sigma=ctx.factor(op), x=x)
    if kind == "rope":
        return ROPE_ROTATION.exponent(x=x)
    if kind == "stream":
        return [x]
    if kind == "reshape":
        return RESHAPE_FORWARD.exponent(x=x)
    if kind == "expand":
        return EXPAND_FORWARD.exponent(x=x)
    if kind == "concat":
        return _concat(op, xs)
    if kind == "contract":
        a, b = op.inputs
        # Independent activations at init (CLT: claims.CONTRACT_INIT_FORWARD); a tensor with itself, or operands
        # coherent at init (e.g. shared query / key projections): the diagonal score is a coherent sum
        # (claims.CONTRACT_SELF_DIAGONAL), the largest entry of a row.
        coherent = a is b or op.output.name in (ctx.assumptions.init_coherent or ())
        claim = CONTRACT_SELF_DIAGONAL if coherent else CONTRACT_INIT_FORWARD
        return claim.exponent(a=xs[0], b=xs[1], size=total_size(op.attrs["over"]), factor=ctx.factor(op))
    if kind == "softmax":
        _bounded(ctx, op, x, "input")
        return SOFTMAX_UNIFORM_INIT.exponent(keys=op.attrs["keys"])    # T weights summing to 1: uniform at init, within e^{+-2M}/T for a score range <= 2M (spread attention: assumed)
    if kind == "attend":
        # At init the weights (scale xs[0]) are spread over the T keys; how much the average shrinks
        # depends on how independent the values (scale xs[1]) are: T^beta effectively independent ones,
        # i.e. a common part of relative size T^-beta/2 (claims.ATTEND_MEAN_PLUS_NOISE).
        keys = op.attrs["keys"]
        common = -_effective_count(keys, ctx.assumptions.value_independence) / 2
        return _prune(ATTEND_MEAN_PLUS_NOISE.exponent(size=keys, weight=xs[0], mean=xs[1] + common, noise=xs[1]))
    if kind == "residual":
        if op.attrs.get("normalized"):
            return NORMALIZED_RESIDUAL_FORWARD.exponent()     # renormalised to unit RMS after every block
        # At init the L branches are independent, so they add like a random sum (CLT: claims.RESIDUAL_FORWARD).
        # The stream at a typical layer must not be dominated by them.
        stream, branch = xs
        kept, _ = RESIDUAL_FORWARD.exponent(stream=stream, factor=ctx.factor(op), depth=op.attrs["depth"],
                                            branch=branch)
        # claims.RESIDUAL_DEPTH_BOUND: the stream stays bounded over depth iff factor + depth/2 + branch - stream <= 0
        (gap,) = RESIDUAL_DEPTH_BOUND.exponent(stream=stream, factor=ctx.factor(op), depth=op.attrs["depth"],
                                              branch=branch)
        ctx.require_le(gap, ONE,
                       f"branches of {op.output.name} summed over depth stay within the stream's scale at init")
        return [kept]
    raise NotImplementedError(kind)


def _residual_factor(op: Op, p: ParamScales | None, factor):
    """Multiplier of a residual branch: the fixed/free factor, times the learned step of a normalised
    (nGPT) residual."""
    return factor + p.sigma if op.attrs.get("normalized") else factor


def delta(op: Op, xs: list, dxs: list, p: ParamScales | None, ctx: Context) -> list:
    """Terms for the change of op's output, for one change channel (``ctx.channel``).

    Channels differ in how they add up over the L blocks of a residual stack:
    * "shared": set directly by a parameter update (dW @ x, a bias or gain update). Its
      direction comes from the backward signal, which all blocks share, so blocks add
      coherently.
    * "local": update-driven change that has since passed through a random init matrix
      (W @ dx). Each block's W is independent, so this adds like a random sum.
    * "prop": change inherited from the residual stream itself; also a random sum.
    Parameters are live only in the "shared" call (``p.mu is None`` otherwise).
    ``dxs[i] is None`` means input i has no change in this channel. A rule sends a term to
    another channel with ``ctx.emit``.
    """
    a = ctx.assumptions
    x, dx = xs[0], dxs[0]
    mu = p.mu if p else None
    kind = op.kind
    if kind == "linear":
        fi, fo = Graph.fans(op)
        k = ctx.factor(op)                                                # fused multiplier of this use
        updates = [gain + k for gain in update_gains(fi, fo, _structure(op, a), _positions(op), _rank(op, a))]
        random = _sum(p.sigma, propagation_gain(fi, fo, a), dx, k)       # random part of W @ dx
        if ctx.channel == "shared" and random is not None:
            ctx.emit("local", random)       # a random W rotates a shared change into a local one
            random = None
        return _keep(*(_sum(mu, u, x) for u in updates),                  # dW @ x
                     random,
                     *(_sum(p.grown, u, dx) for u in updates))            # grown part of W @ dx: aligned
    if kind == "bias":
        return _present(ADD_BOUND, a=dx, b=mu)
    if kind == "act":
        if dx is not None and op.attrs["fn"] in BOUNDED_INPUT:
            _bounded(ctx, op, dx, "input change")
        return _present(ACT_LIPSCHITZ, dx=dx)
    if kind == "norm":
        # A norm divides by its input's scale, so it passes on the *relative* change.
        # Using that needs the input scale exactly, not just an upper bound.
        # Its output lies on a sphere, so the change saturates at a full rotation.
        x_exact = ctx.exact(op, x)
        gain = _norm_output(op, p)       # also bounds any change of the output (claims.RMS_NORM_OUTPUT)
        if dx is None:
            change = None
        elif isinstance(dx, Mono):
            relative = gain + dx - x_exact
            # the min of two power laws is a power law only when they are ordered on every axis; otherwise read
            # the saturated bound (a componentwise min would under-estimate on rays where both axes grow)
            change = relative if relative.le(gain) else gain
        elif x_exact == ONE:
            change = gain + dx
        else:
            change = gain   # LP with an input not at unit scale: use the saturated bound
        return _keep(change, mu)
    if kind == "add":
        return _present(ADD_BOUND, a=dxs[0], b=dxs[1])
    if kind == "gain":
        return _present(GAIN_DELTA, sigma=p.sigma, dx=dx, mu=mu, x=x, grown=p.grown)
    if kind == "lerp":
        (a_, b_), (da, db) = xs, dxs
        return _present(LERP_DELTA, da=da, db=db, sigma=p.sigma, mu=mu, a=a_, b=b_, grown=p.grown)
    if kind == "offset":
        return _present(ADD_BOUND, a=dx)
    if kind == "mul":
        return _product_delta(xs[0], dxs[0], xs[1], dxs[1], ONE)
    if kind == "scale":
        return _present(GAIN_FORWARD, sigma=ctx.factor(op), x=dx)     # a linear map: the change is scaled alike
    if kind == "rope":                    # a fixed rotation per position: linear, norm-preserving
        return [] if dx is None else ROPE_ROTATION.exponent(x=dx)
    if kind == "stream":
        return _keep(dx)
    if kind == "reshape":
        return _present(RESHAPE_FORWARD, x=dx)
    if kind == "expand":
        return _present(EXPAND_FORWARD, x=dx)
    if kind == "concat":
        return _concat(op, dxs)
    if kind == "contract":
        gain = aligned_gain(total_size(op.attrs["over"]), a.activation_alignment) + ctx.factor(op)
        return _product_delta(xs[0], dxs[0], xs[1], dxs[1], gain)
    if kind == "softmax":
        if dx is not None:
            _bounded(ctx, op, dx, "input change")
        # d p_k = p_k (d s_k - <p, d s>): the backward map applied to ds (claims.SOFTMAX_DERIVATIVE)
        # within e^{+-4M} of v/K for a score range <= 2M (spread attention, assumed); sharp attention (range ~ ln K) gives O(v)
        return [] if dx is None else SOFTMAX_DERIVATIVE.exponent(v=dx, keys=op.attrs["keys"])
    if kind == "attend":
        # Learned changes of the weights (or of the values) are aligned with what is
        # attended to, so they add coherently over keys.
        return _product_delta(xs[0], dxs[0], xs[1], dxs[1], aligned_gain(op.attrs["keys"], a.activation_alignment))
    if kind == "residual":
        # Summed over the L blocks: updates of different blocks share a direction (backward
        # signals are correlated across layers), diluted (graph.depth_dilution); stream
        # changes pushed through each block's independent random Jacobian add like a
        # random sum (CLT).
        # A normalised residual (nGPT) divides by the stream's unit scale, so the same terms are its
        # relative change; its learned step a adds its own update times (branch - stream).
        stream_change, branch_change = dxs
        how = {"shared": a.depth_alignment, "local": a.local_depth_alignment, "prop": "independent"}[ctx.channel]
        over_depth = sum_gains(op.attrs["depth"], how, op.attrs.get("dilution", ONE))
        k = _residual_factor(op, p, ctx.factor(op))
        own = [] if mu is None else [_sum(mu, gain, x_) for gain in over_depth for x_ in xs]
        return _keep(stream_change, *(_sum(k, gain, branch_change) for gain in over_depth), *own)
    raise NotImplementedError(kind)


def backward(op: Op, xs: list[Mono], g: Mono, p: ParamScales | None, factor: Mono | None,
             a: Assumptions) -> list[Mono]:
    """Gradient scale w.r.t. each input, given gradient scale ``g`` of the output."""
    kind = op.kind
    if kind == "linear":
        fi, fo = Graph.fans(op)
        structure = _structure(op, a)
        terms = []
        if p.sigma is not None:                     # random part: CLT over fan_out (claims.LINEAR_BACKWARD_RANDOM)
            terms += LINEAR_BACKWARD_RANDOM.exponent(sigma=p.sigma, fan_out=fo, g=g, factor=factor)
        if p.grown is not None and (a.gradient_scale == "training" or p.sigma is None):
            # grown part: acts on g like an update acts on x, with the fans swapped
            if structure == "aligned":              # claims.LINEAR_BACKWARD_ALIGNED
                terms += LINEAR_BACKWARD_ALIGNED.exponent(grown=p.grown, fan_out=fo, g=g, factor=factor)
            else:
                terms += [g + factor + p.grown + gain
                          for gain in update_gains(fo, fi, structure, _positions(op), _rank(op, a))]
        return [mono_max(terms)]
    if kind == "bias":
        return ADD_BACKWARD.exponent(g=g)
    if kind == "act":
        return ACT_BACKWARD.exponent(g=g)
    if kind == "reshape":
        return RESHAPE_FORWARD.exponent(x=g)
    if kind in ("stream", "rope"):
        return [g]
    if kind == "concat":
        # each input gets its slice of g (a gather, claims.RESHAPE_FORWARD): g's scale if g's entries are alike over
        # the parts (at init: g = W^T delta with W random). The size-weighted identity ms(g) = sum size_i ms(g_i) / total
        # fixes only the slices' weighted mean. In training a downstream grown weight adds a part of g proportional to
        # the forward activation cat(xs), whose slice i has relative scale x_i - x_cat (claims.CONCAT_FORWARD).
        slices = [mono_max(RESHAPE_FORWARD.exponent(x=g)) for _ in op.inputs]
        if a.gradient_scale != "training":
            return slices
        cat = mono_max(_concat(op, xs))
        return [s.max(s + x - cat) for s, x in zip(slices, xs)]
    if kind == "expand":
        # the gradient of a repeated feature sums over its copies (claims.BROADCAST_BACKWARD_SUM)
        return [_pick(BROADCAST_BACKWARD_SUM.exponent(copies=op.output.size - op.inputs[0].size, mean=g, noise=g), a)]
    if kind == "softmax":
        # within e^{+-4M} of v/K for a score range <= 2M (spread attention, assumed); sharp attention (range ~ ln K) gives O(v)
        return SOFTMAX_DERIVATIVE.exponent(v=g, keys=op.attrs["keys"])
    if kind == "residual":
        claim = NORMALIZED_RESIDUAL_BACKWARD if op.attrs.get("normalized") else RESIDUAL_BACKWARD
        return [*ADD_BACKWARD.exponent(g=g), *claim.exponent(g=g, factor=_residual_factor(op, p, factor))]
    if kind == "norm":
        # the gradient times the gain over the input RMS (claims.RMS_NORM_BACKWARD / L2_NORM_BACKWARD); exact in exponent while the
        # radial share cos^2(u, x) stays below a constant < 1 (assumed)
        gain = p.sigma if p else ONE
        if op.attrs.get("norm_kind") == "l2":
            return L2_NORM_BACKWARD.exponent(g=g, gain=gain, size=total_size(op.attrs["over"]), x=xs[0])
        return RMS_NORM_BACKWARD.exponent(g=g, gain=gain, x=xs[0])
    if kind == "gain":
        return GAIN_BACKWARD.exponent(g=g, sigma=p.sigma)
    if kind == "lerp":
        # to the end: claims.LERP_BACKWARD (g + sigma); to the start: dy (1 - w), at most max(g, g + sigma)
        (to_end,) = LERP_BACKWARD.exponent(g=g, sigma=p.sigma)
        return [g.max(to_end), to_end]
    if kind == "offset":
        return ADD_BACKWARD.exponent(g=g)
    if kind == "add":
        return [*ADD_BACKWARD.exponent(g=g), *ADD_BACKWARD.exponent(g=g)]
    if kind == "mul":
        return [*MUL_BACKWARD.exponent(g=g, other=xs[1]), *MUL_BACKWARD.exponent(g=g, other=xs[0])]
    if kind == "scale":
        return GAIN_BACKWARD.exponent(g=g, sigma=factor)
    if kind == "contract":
        # dS is treated as independent of the operands' noise (gradient independence); the init beta reading is exact
        # for repeated content only (claims.CONTRACT_BACKWARD_KEYS)
        # scores S_ij = a_i . b_j over the implicit key positions: da_i = sum_j dS_ij b_j sums over the
        # keys, db_j = sum_i dS_ij a_i over the queries (coherent once training correlates dS with b)
        # (claims.CONTRACT_BACKWARD_KEYS / _QUERIES). The other operand's part aligned with dS: all of it once
        # training correlates dS with it, else a common part of relative size T^-beta/2 (value_independence).
        keys = op.attrs.get("keys", ONE)
        common = -_effective_count(keys, "aligned" if a.gradient_scale == "training" else a.value_independence) / 2
        return [mono_max(claim.exponent(grad=g, factor=factor, count=keys, mean=other + common, noise=other))
                for claim, other in ((CONTRACT_BACKWARD_KEYS, xs[1]), (CONTRACT_BACKWARD_QUERIES, xs[0]))]
    if kind == "attend":
        probs, v = op.inputs
        training = a.gradient_scale == "training"
        # d(probs) sums g * v over v's trailing dims (claims.ATTEND_BACKWARD_PROBS): aligned in training, else
        # independent terms
        summed = v.size - probs.size
        v_common = -_effective_count(summed, "aligned" if training else "independent") / 2
        d_probs = ATTEND_BACKWARD_PROBS.exponent(grad=g, count=summed, mean=xs[1] + v_common, noise=xs[1])
        # d(v) sums weight * g over the queries attending to it (claims.ATTEND_BACKWARD_VALUES): aligned in
        # training, else a common part of relative size T^-beta/2 (value_independence)
        keys = op.attrs["keys"]
        g_common = -_effective_count(keys, "aligned" if training else a.value_independence) / 2
        d_values = ATTEND_BACKWARD_VALUES.exponent(weight=xs[0], count=keys, mean=g + g_common, noise=g)
        return [mono_max(d_probs), mono_max(d_values)]
    raise NotImplementedError(kind)


def param_activation(op: Op, xs: list[Mono], a: Assumptions, factor: Mono = ONE) -> Mono:
    """Gradient entries of the effective parameter are (output grad) + this.

    A shared (broadcast) vector parameter's gradient sums over its copies. A multiplier fused
    into a linear use scales that use's gradient contribution.

    Convention (audit item 11): this is the gradient of one position's loss. A weight's gradient over a
    batch also sums over positions (G = sum_p delta_p x_p^T), which adds sqrt(P) (independent positions)
    up to P (coherent) relative to this; the engine does not model that sum here, and the batch axis in
    `sde.py` (eps ~ B^-1/2 for the per-step noise of the mean-reduced loss) is not reconciled with the
    positions axis. Measured on the seq axis: parameter gradients carry +1/2 in log T (conformance).
    """
    if op.kind == "linear":
        return xs[0] + factor
    copies = _broadcast(op)
    if op.kind == "bias":                    # claims.BROADCAST_BACKWARD_SUM
        return _pick(BROADCAST_BACKWARD_SUM.exponent(copies=copies, mean=ONE, noise=ONE), a)
    if op.kind == "norm":                    # claims.GAIN_PARAM_GRADIENT, x = the normalised input's entry scale
        return _pick(GAIN_PARAM_GRADIENT.exponent(copies=copies, x=_l2_shift(op), mean=ONE, noise=ONE), a)
    if op.kind == "gain":
        return _pick(GAIN_PARAM_GRADIENT.exponent(copies=copies, x=xs[0], mean=ONE, noise=ONE), a)
    if op.kind in ("lerp", "residual"):      # residual: the learned step of a normalised residual
        return _pick(GAIN_PARAM_GRADIENT.exponent(copies=copies, x=xs[0].max(xs[1]), mean=ONE, noise=ONE), a)
    raise NotImplementedError(op.kind)
