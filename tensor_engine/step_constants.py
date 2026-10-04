"""First-step limit coefficients composed through a graph: each parameter's first-order function-space step per unit lr.

Exponents say how a rule scales; this module computes the O(1) constants in front of them for the first optimizer step
from the init, by composing per-primitive and per-transform rules (never a fitted number).

* Forward: each op's init statistics (RMS, cross-position correlation: `Primitive.predict`; mean absolute value and the
  rest of its first-step rule: `Primitive.first_step`) from its inputs'.
* Backward: the mean square of every gradient from the loss (cross-entropy at the logits: `constants.cross_entropy_gradient_ms`)
  back through each op's `StepRule.backward`; gradients of a tensor read by several ops add in mean square (their
  paths are uncorrelated at init).
* Parameter: each parameter use reports the law of its summed gradient (`GradientLaw`: G_ij = k Sum_u delta_ui x_uj over K
  uses, Gaussian given the forward values), and its transform (`Transform.first_step`) the first-order gain
  <G, T(G)> and the step size ||T(G)||_F per unit lr. A parameter on a normalised sphere takes steps of length lr
  ||W||_F, so its gain is rescaled by ||W||_F / ||T(G)||_F.

The gain IS the function-space step along the loss: by `first_step_descent` (area Pairing) the loss changes by -lr
<G, T(G)> to first order, so each group's loss-aligned function-space learning rate is its total gain over the
loss gradient's norm, and "equal function-space step per group" means gains set equal (`group_constants`). The constants
read from the claims (area StepConstants, proved in Lean): the sign step's sqrt(2/pi) (`step_gaussian_atoms`), the expected
gains of Gaussian backward signals (`step_gain_gaussian`), Muon's p^5(1) (`step_first_order_gain`), the softmax backward
second moment (`softmax_backward_second_moment`).

Assumptions (each says where a mismatch with a measurement could come from): (1) coordinates of forward tensors and of
backward signals are Gaussian with the predicted second moments (the width limit at init; `gp_limit`); (2) the backward
signal at a use is independent of its forward input (gradient independence); (3) the K uses of a weight are independent
and of equal strength: no cross-position correlation of inputs or backward signals (the engine's P_eff = K; correlated
uses give a smaller effective K, `AdamPositions`); (4) attention scores are i.i.d. Gaussian across keys with the RMS the
forward pass predicts; (5) Muon on K uses with K below min(rows, cols) has K equal singular values, above it the
Marchenko-Pastur spectrum of an i.i.d. matrix (random matrix theory, not proved here); (6) the damping eps is negligible
against the gradient (Adam is its sign at step 1).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Callable, Mapping, Sequence

import numpy as np

from . import constants
from .claims import STEP_GAUSSIAN_ATOMS, STEP_NORM_MEAN


def sign_mean() -> float:
    """E|Z| for a standard Gaussian, sqrt(2/pi): the sign step's constant (claim `step_gaussian_atoms`)."""
    return STEP_GAUSSIAN_ATOMS.value("sign_mean")


def chi_mean(k: float) -> float:
    """E||x|| / sigma for k i.i.d. N(0, sigma^2) coordinates: sqrt(2) Gamma((k + 1) / 2) / Gamma(k / 2). Claim
    `step_norm_mean` proves it is at most sqrt(k) and equals sqrt(2/pi) at k = 1; the Gamma form is classical."""
    if k == 1:
        return STEP_NORM_MEAN.value("sign_mean")
    return math.sqrt(2.0) * math.exp(math.lgamma((k + 1) / 2) - math.lgamma(k / 2))


@dataclass(frozen=True)
class Stat:
    """A tensor's statistics at init, over its entries and positions: RMS, cross-position correlation (as
    `Primitive.predict`) and mean absolute value."""
    rms: float
    rho: float = 0.0
    abs_mean: float | None = None

    @property
    def abs(self) -> float:
        """E|x|: given, else that of a Gaussian of this RMS."""
        return sign_mean() * self.rms if self.abs_mean is None else self.abs_mean


def gaussian(ms: float) -> Stat:
    """The statistics of a Gaussian tensor of mean square ``ms`` (a sum over many independent terms)."""
    return Stat(math.sqrt(max(ms, 0.0)))


def scaled(stat: Stat, factor: float) -> Stat:
    """``stat`` times a constant factor: RMS and mean absolute value both scale."""
    return Stat(abs(factor) * stat.rms, stat.rho, abs(factor) * stat.abs)


@dataclass(frozen=True)
class Column:
    """``count`` input columns of a weight with the same law of their energy X = Sum_u x_uj^2 over the K uses:
    its mean ``energy`` E X, the mean of its square root ``root`` E sqrt(X), and the fraction ``active`` of them that are
    not identically zero (a one-hot input's column that no position selects has X = 0)."""
    count: float
    energy: float
    root: float
    active: float = 1.0


def dense_columns(n: int, uses: float, x: Stat) -> tuple[Column, ...]:
    """The columns of a dense input (n entries of RMS x.rms, each used at ``uses`` positions): E X = K ms, and
    E sqrt(X) = E|x| for one use, rms times the chi mean for K (claim `step_norm_mean`)."""
    root = x.abs if uses == 1 else x.rms * chi_mean(uses)
    return (Column(n, uses * x.rms ** 2, root),)


def lookup_columns(counts: Sequence[float]) -> tuple[Column, ...]:
    """The columns of a one-hot input: column j has energy equal to the number of positions that select it."""
    counts = np.asarray(counts, dtype=float)
    return tuple(Column(1, float(c), math.sqrt(c), 1.0 if c > 0 else 0.0) for c in counts)


def uniform_token_columns(n: int, uses: float) -> tuple[Column, ...]:
    """The columns of one-hot inputs drawn uniformly over n values at ``uses`` positions: the count of a column is
    Binomial(K, 1/n), E X = K / n and E sqrt(X) = E sqrt(count) (exact, summed over the binomial)."""
    k = int(round(uses))
    pmf = np.exp(_log_binom_pmf(k, 1.0 / n))
    return (Column(n, k / n, float(np.sum(pmf * np.sqrt(np.arange(k + 1)))), 1.0 - float(pmf[0])),)


def token_columns(probs: Sequence[float], uses: float) -> tuple[Column, ...]:
    """The columns of one-hot inputs drawn with unigram probabilities ``probs`` at ``uses`` positions: column j's count is
    Binomial(K, p_j)."""
    k = int(round(uses))
    out = []
    for p in probs:
        pmf = np.exp(_log_binom_pmf(k, float(p)))
        out.append(Column(1, k * float(p), float(np.sum(pmf * np.sqrt(np.arange(k + 1)))), 1.0 - float(pmf[0])))
    return tuple(out)


def _log_binom_pmf(k: int, p: float) -> np.ndarray:
    c = np.arange(k + 1)
    if p <= 0:
        out = np.full(k + 1, -np.inf)
        out[0] = 0.0
        return out
    if p >= 1:
        out = np.full(k + 1, -np.inf)
        out[k] = 0.0
        return out
    lgam = np.array([math.lgamma(i + 1) for i in range(k + 1)])
    return lgam[k] - lgam[c] - lgam[k - c] + c * math.log(p) + (k - c) * math.log1p(-p)


@dataclass(frozen=True)
class GradientLaw:
    """The summed gradient of a stored parameter at step 1: G_ij = k Sum_u delta_ui x_uj over the K uses u (positions),
    Gaussian given the forward values with variance k^2 sigma^2 X_j per entry (`step_gain_gaussian`).

    ``rows``: m outputs of the matrix (or the coordinates of a vector parameter); ``columns``: the inputs' energies
    (`Column`; a vector parameter has one column holding its own coordinate's energy); ``multiplier``: k, the fused
    factor times the forward multiplier; ``delta_ms``, ``delta_abs``: the backward signal's mean square and mean absolute
    value per use at the outputs (``delta_abs`` is the sign gain's factor for ONE use, where G_ij = k delta_i x_j is a product
    of independent entries; for K >= 2 the sum over uses is Gaussian given the inputs and only ``delta_ms`` enters);
    ``uses``: K; ``matrix``: whether the transform sees a rows x cols matrix (False: an elementwise vector parameter);
    ``x_ms``: the input's mean square (dense inputs, for the rank of the gradient); ``stored_std``: the stored weight's init
    entry std (a normalised sphere's radius is ||W||_F = stored_std sqrt(numel))."""
    rows: int
    columns: tuple[Column, ...]
    multiplier: float
    delta_ms: float
    delta_abs: float
    uses: float
    matrix: bool = True
    x_ms: float = 1.0
    stored_std: float = 0.0
    dense: bool = True

    @property
    def cols(self) -> float:
        return sum(c.count for c in self.columns)

    @property
    def numel(self) -> float:
        return self.rows * self.cols

    @property
    def radius(self) -> float:
        """||W||_F of the stored parameter at init."""
        return self.stored_std * math.sqrt(self.numel)

    def grad_l1(self) -> float:
        """E ||G||_1 = m |k| sigma sqrt(2/pi) Sum_j E sqrt(X_j) for K >= 2 uses (claim `step_gain_gaussian`: Gaussian
        backward signals); for one use G_ij = k delta_i x_j and E|G_ij| = |k| E|delta| E|x_j| (independent factors, claim
        `step_first_order_gain`: <G, sign G> = |k| ||delta||_1 ||x||_1)."""
        per_row = self.delta_abs if self.uses == 1 else sign_mean() * math.sqrt(self.delta_ms)
        return self.rows * abs(self.multiplier) * per_row * sum(c.count * c.root for c in self.columns)

    def grad_f2(self) -> float:
        """E ||G||_F^2 = m k^2 sigma^2 Sum_j E X_j (claim `step_gain_gaussian`)."""
        return self.rows * self.multiplier ** 2 * self.delta_ms * sum(c.count * c.energy for c in self.columns)

    def active_cols(self) -> float:
        """The number of input columns that are not identically zero."""
        return sum(c.count * c.active for c in self.columns)

    def nonzero(self) -> float:
        """The number of entries of G that are not identically zero (columns with no use have none)."""
        return self.rows * self.active_cols()


@dataclass(frozen=True)
class StepResponse:
    """A transform's first step on a gradient law, per unit lr: ``gain`` = E <G, T(G)> (the first-order loss decrease)
    and ``fro`` = ||T(G)||_F."""
    gain: float
    fro: float


@dataclass(frozen=True)
class StepRule:
    """What one op contributes to the first step's coefficients, from its inputs' statistics (`Primitive.first_step`).

    ``abs_mean``: E|y| of its output when it is not that of a Gaussian of the predicted RMS. ``backward``: the mean
    square of its output's gradient -> that of each input's gradient. ``gradient``: the same -> the law of its parameter's
    summed gradient (None for an op without a parameter)."""
    backward: Callable[[float], Sequence[float]]
    abs_mean: float | None = None
    gradient: Callable[[float], GradientLaw] | None = None


@dataclass
class StepContext:
    """What a first-step rule needs besides statistics: the model's context (sizes, factors, multipliers, init scales at
    the shape, `seq_len`, `notes`), the batch and the positions each op is used at, and the data's token counts."""
    ctx: object                                         # torch_ops.Context
    batch: int
    seq_len: int
    token_probs: Sequence[float] | None = None          # unigram probabilities of a one-hot token input (None: uniform)

    def uses(self, op) -> float:
        """K: the independent uses of an op's parameter per step, batch x positions (every activation has a position axis)."""
        return float(self.batch * self.seq_len)

    def lookup_columns(self, tensor, uses: float) -> tuple[Column, ...]:
        """The columns of a one-hot input tensor read by a lookup (`GradientLaw`): its encoding gives which index each position
        selects (tokens: i.i.d. over the unigram law, uniform by default; the position index: each of the first
        ``seq_len`` indices once per sequence)."""
        n = self.ctx.numel(tensor.dims)
        if tensor.encoding == "position_index":
            used = min(self.seq_len, n)
            return (Column(used, float(self.batch), math.sqrt(self.batch)), Column(n - used, 0.0, 0.0, 0.0))
        if self.token_probs is not None:
            if len(self.token_probs) != n:
                raise ValueError(f"token_probs has {len(self.token_probs)} entries for an input of size {n}")
            return token_columns(self.token_probs, uses)
        return uniform_token_columns(n, uses)


# ----- the transforms' first steps ------------------------------------------------------------------------------------

def ns_iterate(steps: int, t: float) -> float:
    """p^steps(t): Muon's executed quintic (claim `step_first_order_gain` states its coefficients) applied ``steps`` times."""
    from .claims.step_constants import NS_COEFFICIENTS
    a, b, c = (float(x) for x in NS_COEFFICIENTS)
    for _ in range(steps):
        t = a * t + b * t ** 3 + c * t ** 5
    return t


def marchenko_pastur_singular_values(rows: int, cols: int, count: int = 4096) -> np.ndarray:
    """Quantiles of the singular values of a rows x cols matrix with i.i.d. unit-variance entries / sqrt(rows cols) ...
    scaled so that the mean square singular value is 1 over min(rows, cols) values: s^2 follows the Marchenko-Pastur law with
    ratio c = min / max (support [(1 - sqrt c)^2, (1 + sqrt c)^2], mean 1), evaluated at ``count`` equally spaced
    quantiles."""
    c = min(rows, cols) / max(rows, cols)
    lo, hi = (1 - math.sqrt(c)) ** 2, (1 + math.sqrt(c)) ** 2
    x = np.linspace(lo, hi, 20001)[1:-1]
    density = np.sqrt(np.maximum((hi - x) * (x - lo), 0.0)) / (2 * math.pi * c * x)
    cdf = np.cumsum(density) * (x[1] - x[0])
    cdf /= cdf[-1]
    q = (np.arange(count) + 0.5) / count
    return np.sqrt(np.interp(q, cdf, x))


def muon_spectrum_response(law: GradientLaw, steps: int = 5) -> StepResponse:
    """Muon's first step on a gradient of K uses (assumption 5 of the module): the gradient's singular values s_j and the
    executed quintic's p^steps(s_j / ||G||_F) give <G, NS(G)> = Sum_j s_j p(t_j) and ||NS(G)||_F^2 = Sum_j p(t_j)^2.
    One singular value (a rank-one gradient: one use, or one selected column): s = ||G||_F, t = 1 (claim
    `step_first_order_gain`: p^5(1) = 0.6964). K < min(rows, cols) uses of a dense input: K equal singular values
    (orthogonal rank-one terms). Otherwise the singular values of an i.i.d. Gaussian rows x (active columns) matrix
    (Marchenko-Pastur), with the columns' mean energy."""
    m, n, k = law.rows, law.active_cols(), law.uses
    frob = math.sqrt(law.grad_f2())
    r = int(min(m, round(n)))
    if r <= 1 or (law.dense and k < r):             # equal singular values: rank one, or K orthogonal rank-one terms
        kk = 1.0 if r <= 1 else k
        p = ns_iterate(steps, 1.0 / math.sqrt(kk))
        return StepResponse(frob * math.sqrt(kk) * p, math.sqrt(kk) * abs(p))
    s = marchenko_pastur_singular_values(m, int(round(n))) * frob / math.sqrt(r)       # mean-square s_j = frob^2 / r
    p = np.array([ns_iterate(steps, float(x)) for x in s / frob])
    return StepResponse(float(r * np.mean(s * p)), math.sqrt(float(r * np.mean(p ** 2))))


def default_first_step(transform, law: GradientLaw) -> StepResponse:
    """Dispatch of `Transform.first_step`'s default: a transform that has no first-step rule says so."""
    raise NotImplementedError(f"first-step coefficients of transform {transform}")


# ----- the composition -------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class ParamStep:
    """One parameter's first step per unit BASE lr: ``lr`` the engine's per-parameter lr factor, ``response`` its transform's
    step on its gradient law, ``sphere`` whether it is kept on a normalised sphere (the step then has length lr ||W||_F)."""
    name: str
    layer: int
    law: GradientLaw
    response: StepResponse
    lr: float
    sphere: bool
    transform: str

    @property
    def gain(self) -> float:
        """E <G, step> per unit base lr: the first-order loss decrease. On a normalised sphere the step is lr ||W||_F
        T(G) / ||T(G)||_F (its retraction only acts at second order)."""
        scale = self.law.radius / self.response.fro if self.sphere else 1.0
        return self.lr * self.response.gain * scale

    @property
    def step_fro(self) -> float:
        """||step||_F per unit base lr."""
        return self.lr * (self.law.radius if self.sphere else self.response.fro)


@dataclass
class StepConstants:
    """The result: every parameter use's first step, the forward / backward statistics and the loss gradient's norm."""
    params: dict[tuple[str, int], ParamStep]
    forward: dict[str, list[Stat]] = field(default_factory=dict)
    backward: dict[str, list[float]] = field(default_factory=dict)
    loss_gradient_ms: float = 0.0
    batch: int = 1
    seq_len: int = 1

    def gain(self, names=None) -> float:
        """Total first-order loss decrease per unit base lr of the parameters ``names`` (default all)."""
        return sum(p.gain for key, p in self.params.items() if names is None or key[0] in names)

    def group_constants(self, groups: Mapping[str, Sequence[str]], reference: str) -> dict[str, float]:
        """The lr multiplier of each group (relative to ``reference``) that equalises the groups' first-order function-space
        steps: m_g = gain_ref / gain_g (a group with twice the gain needs half the lr). Groups are lists of parameter names."""
        gains = {g: self.gain(set(names)) for g, names in groups.items()}
        return {g: gains[reference] / gains[g] for g in gains}


def step_constants(model, optimizer, *, batch: int = 1, seq_len: int = 1, token_probs: Sequence[float] | None = None,
                   base_lr: float = 1.0) -> StepConstants:
    """The first step of a `GraphModel`'s parameters under an engine optimizer descriptor, composed from the
    primitives' and transforms' rules (module docstring). ``batch``, ``seq_len``: the sequences and positions of the
    batch the gradient is summed over (loss summed over positions, averaged over the batch, as `validate.measure`);
    ``token_probs``: the unigram law of the token inputs (default uniform)."""
    from dataclasses import replace as _replace

    from .primitives import of
    from .torch_model import param_groups
    from . import torch_ops as ops

    graph = model.graph
    ctx = _replace(model.ctx, seq_len=seq_len, notes={})
    sc = StepContext(ctx, batch, seq_len, token_probs)
    state: dict = {}                        # tensor -> instance id of its current producer (None: a graph input)
    instances: list[tuple] = []             # (op, layer, input instance ids)
    for t in graph.tensors.values():
        if t.producer is None:
            state[t] = None

    def record(op, layer):
        instances.append((op, layer, [state.get(t) for t in op.inputs]))
        state[op.output] = len(instances) - 1
    model._walk(record, state)
    stats: list[Stat] = []
    rules_: list[StepRule] = []
    inputs = {t: _input_stat(t, ctx) for t in graph.tensors.values() if t.producer is None}
    forward: dict[str, list[Stat]] = {}
    for op, layer, ins in instances:
        xs = [inputs[t] if i is None else stats[i] for t, i in zip(op.inputs, ins)]
        y = of(op).predict(op, [(x.rms, x.rho) for x in xs], ctx)
        rule = of(op).first_step(op, xs, y, sc)
        stat = Stat(y[0], y[1], rule.abs_mean)
        stats.append(stat)
        rules_.append(rule)
        forward.setdefault(op.output.name, []).append(stat)
    grads: list[list[Stat]] = [[] for _ in instances]
    loss_ms = 0.0
    for t in graph.loss_inputs:
        classes = ctx.numel(t.dims)
        ms = constants.cross_entropy_gradient_ms(classes, stats[state[t]].rms) / batch ** 2
        # claim `cross_entropy_uniform_gradient`: mean |p - onehot(y)| per class is 2 (V - 1) / V^2 whatever p (uniform y)
        grads[state[t]].append(Stat(math.sqrt(ms), 0.0, 2 * (classes - 1) / classes ** 2 / batch))
        loss_ms += ms * classes
    out: dict[tuple[str, int], ParamStep] = {}
    backward: dict[str, list[float]] = {}
    groups = {g["name"]: g for g in param_groups(model, base_lr, None, optimizer=optimizer)}
    for iid in range(len(instances) - 1, -1, -1):
        op, layer, ins = instances[iid]
        g = _total(grads[iid])
        backward.setdefault(op.output.name, []).append(g.rms ** 2)
        if g.rms == 0.0:
            continue
        rule = rules_[iid]
        for i, gi in zip(ins, rule.backward(g)):
            if i is not None:
                grads[i].append(gi)
        if op.param is not None and rule.gradient is not None:
            key = (op.param.name, layer)
            if key in out:
                raise NotImplementedError(f"{op.param.name}: a parameter used by several ops (tied weights)")
            group = groups.get(model.key(op.param.name, layer))
            if group is None:                    # frozen
                continue
            law = rule.gradient(g)
            transform = group["transform"]
            out[key] = ParamStep(op.param.name, layer, law, transform.first_step(law), group["lr"] / base_lr,
                                 bool(group["sphere"]) and group["step"] == "normalized", transform.name)
    return StepConstants(out, forward, backward, loss_ms, batch, seq_len)


def _total(parts: list[Stat]) -> Stat:
    """The gradient of a tensor read by several ops: uncorrelated paths add in mean square (a single path keeps its mean absolute
    value, several are read as Gaussian)."""
    if not parts:
        return Stat(0.0)
    if len(parts) == 1:
        return parts[0]
    return gaussian(sum(p.rms ** 2 for p in parts))


def _input_stat(t, ctx) -> Stat:
    """A graph input's statistics: its encoding's moments (`torch_ops.ENCODINGS`); a one-hot input has one entry of size 1
    per position (mean absolute value 1 over that entry)."""
    from . import torch_ops as ops
    rms, rho = ops.ENCODINGS[t.encoding].moments(ctx.numel(t.dims), None)
    return Stat(rms, rho, rms)
