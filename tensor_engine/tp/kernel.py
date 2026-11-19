"""The exact first-order gain a_h of each stepped group's first step at init in the Tensor Programs width limit, no
sampling (`docs/research/cross_arch_conversion.md` §2, *Exact a_h*): the estimand of `kappa.first_steps`' a, read off
the first forward and backward of the law recursion (`law.Recursion`) on the joint step + held-out probe batch; and its
second-order coefficient b_h (*Exact b_h*).

At r^0 the logits are deterministic, so the loss gradient is; each group's gradient factors (`Gradient`) give a_h by its
transform's `LimitRule.kernel_gain`, at r^0 (below: the step does not move the logits; above: they grow). The same
contraction with a class's one-hot as the held-out rows' seed gives the logits' first-order change fdot along the step,
and b = sum_h w_h fdot(h)^T H(h) fdot(h), H the cross-entropy Hessian at the r^0 logits: derived under stated
assumptions, with no width rate (`EXACT_B_NO_RATE`). `row_kernels` exposes the class-free row kernel k behind a and b
for an estimator that integrates the labels.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from fractions import Fraction
import itertools
import math

import numpy as np
import torch
from scipy import stats

from .. import torch_ops
from ..assumptions import (ATOMIC_INDEPENDENCE, ATOM_READING_BOUND, BP_LIKE_READOUT, EXACT_B_NO_RATE, EXACT_TIES,
                           FINITE_DATA_LAW, IN_BATCH_SCORES, KAPPA_AT_INIT, KERNEL_FIRST_ORDER_ERROR, MAXIMAL_UPDATE_STEP,
                           REPLICA_NORMAL_APPROXIMATION, SIGN_ANTI_CONCENTRATION, TANGENT_UNIFORM_INTEGRABILITY,
                           DataLaw, Stated)
from ..errors import KernelRefused, LimitRefusal
from ..parameterization import Status
from ..primitives import of
from ..primitives.base import coupled_examples
from ..primitives.linear import executes_plain_linear
from ..sde import Undetermined
from ..torch_optim import DEFAULT_EPS
from .atoms import Atlas, Role, Undecided, batch_cancels, fluctuating
from .kappa import (REPLICAS, TAIL, _NO_GRADIENT, _class_constant, _laws, _uniform_targets, alphabets, probe,
                    unrun)
from .law import Law, Num, Recursion
from .limits import _bilinear
from .program import LimitModel

LAW_CAP = 1024      # the most draws `_law_batches` enumerates (each a step multiset with every held-out cell)


@dataclass(frozen=True)
class Kappa:
    """b / a and ``error``, a bound on its distance from the true ratio: (dB + |b / a| dA) / (a - dA) with
    dA = a's error + t se, dB = b's error + t b_se (the quotient of `claims.kappa_kernel.TRANSFER_EXPLICIT`)."""
    value: float
    error: float


@dataclass(frozen=True)
class ExactGain:
    """A group's exact a: the ``weights``-weighted sum of ``per_replica`` over the probe-batch draws (`_law_batches`:
    the declared law's batches enumerated with their probabilities, else sampled replicas at 1/R each), each exact for
    its batches; ``error`` a bound on ``a``'s numerical error (first order: `KERNEL_FIRST_ORDER_ERROR`; for Adam's sign
    gain on two Gaussian factors an estimate that also carries its eps term's bound, `limits._sign`); ``se`` the
    replica standard error of the data expectation where it is sampled (sampling over the data law, not over
    particles: 0 where enumerated, inf from one draw; its t se rests on `REPLICA_NORMAL_APPROXIMATION`, stated where
    se > 0); ``stated`` what it rests on. ``b`` likewise with ``b_per_replica``, ``b_error`` and ``b_se``, or why it
    is undetermined (None: not asked)."""
    a: float
    per_replica: tuple[float, ...]
    weights: tuple[float, ...]
    error: float
    se: float
    stated: tuple[Stated, ...]
    b: float | Undetermined | None = None
    b_per_replica: tuple[float, ...] = ()
    b_error: float = 0.0
    b_se: float = 0.0

    @property
    def kappa(self) -> Kappa | Undetermined | None:
        """E[b] / E[a] with its `Kappa` error where both are determined and E[a] is positive beyond dA, its error bound
        plus t se (t the Student-t quantile at `kappa.TAIL` over the draws; None: b not asked)."""
        if not isinstance(self.b, float):
            return self.b
        draws = len(self.per_replica)
        band = self.error + _t(draws, self.se)
        if self.a <= band:
            return Undetermined(f"E[a] {self.a:.6g} is not positive beyond its error bound {self.error:.3g} plus t "
                                f"times its data-sampling se {self.se:.3g}: no quadratic optimum along the step")
        value = self.b / self.a
        return Kappa(value, (self.b_error + _t(draws, self.b_se) + abs(value) * band) / (self.a - band))


def _t(draws: int, se: float) -> float:
    """t se, t the Student-t quantile at `kappa.TAIL` for ``draws`` sampled draws (0 for an enumerated se of 0)."""
    if se == 0 or not math.isfinite(se):
        return se
    return float(stats.t.ppf(1 - TAIL, draws - 1)) * se


def _mean(values, weights: np.ndarray, enumerated: bool) -> tuple[float, float]:
    """The weighted mean of per-draw ``values`` and its se over the data law (0 enumerated; inf from one draw)."""
    v = np.asarray(values, dtype=float)
    if enumerated:
        return float(weights @ v), 0.0
    return float(weights @ v), float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else math.inf


@dataclass
class _Probe:
    """One replica's forward on the step and held-out batches (``step`` step batch elements first), the loss input's
    ``key`` and ``axes``, its r^0 softmax ``p`` and residual seed (p - y) w per (batch element, position, class), w each
    row's weight: the step batch's mean, ``held`` (each held-out element's weight) over positions; y a step row's
    one-hot target, on a held-out row the target law's mean (its targets integrated exactly, as `kappa`'s held-out
    loss: the data law draws them independently of the inputs); the step batch's ``tokens`` and ``targets``, and the
    logits' order ``fluctuation``: their law's, or that of the readout's fluctuation the law dropped below r^0 (None:
    exactly zero)."""
    recursion: Recursion
    key: tuple
    axes: tuple
    p: np.ndarray
    residual: np.ndarray
    step: int
    held: np.ndarray
    tokens: np.ndarray
    targets: np.ndarray
    fluctuation: Fraction | None

    def backward(self, held: np.ndarray, step: np.ndarray | None = None) -> dict[str, list]:
        """The parameters' gradient factors (`Recursion.backward`) from the step rows' seed (``step``, default the
        residual's), which defines the step, and the held-out rows' seed ``held``."""
        seed = np.concatenate((self.residual[:self.step] if step is None else step, held))
        return self.recursion.backward({self.key: Law.constant(seed, self.axes)})


def _replica(limit: LimitModel, batches, held: np.ndarray, data: DataLaw) -> _Probe:
    """The recursion's forward on the step and held-out batches run as one (`kappa.probe`'s, step rows first; ``held``
    the held-out elements' weights) and the loss seeds at the r^0 logits, the held-out rows' target integrated over its
    law (drawn independently of the inputs: `validate.expected_loss`); refused for logits that are random, growing
    or not read per position, or class-constant under uniform targets (`kappa._NO_GRADIENT`)."""
    (tokens, targets, inputs), step = [torch.cat(pair) for pair in zip(batches[0][:2], batches[1][:2])] + [
        {name: torch.cat((x, batches[1][2][name])) for name, x in batches[0][2].items()}], batches[0][0].shape[0]
    recursion = Recursion(limit, *tokens.shape)
    laws = {}
    for t in limit.graph.tensors.values():
        if t.producer is None:
            x = inputs[t.name] if t.name in inputs else torch_ops.ENCODINGS[t.encoding].build(
                tokens, limit.layout.base[t.dims[0].name])
            laws[t.name] = Law.constant(x.double().numpy(), limit.act_axes(t))
    recursion.forward(laws)
    if len(limit.graph.loss_inputs) != 1:
        raise KernelRefused(f"{len(limit.graph.loss_inputs)} loss inputs")
    (t,) = limit.graph.loss_inputs
    key = (t.name, limit._final_layer(t))
    law = recursion.values[key]
    if isinstance(law, KernelRefused):
        raise law
    if law.axes != ("B", "P", *t.dims) or len(t.dims) != 1:
        raise KernelRefused(f"loss input {t.name} has the layout {law.axes}: its loss is not read in the limit")
    if law.exp is not None and law.exp > 0:
        raise KernelRefused(f"the logits {t.name} grow like r^{law.exp}")
    if law.exp == 0 and law.underived is not None:
        raise KernelRefused(law.underived)
    if law.exp == 0 and not law.constant_terms:
        raise KernelRefused(f"the logits {t.name} are random at r^0 (an integral over the vocabulary's law)")
    f0 = np.zeros(law.sizes) if law.exp is None or law.exp < 0 else law.values().v
    if _uniform_targets(data) and _class_constant([torch.from_numpy(f0[step:])]):
        raise KernelRefused(_NO_GRADIENT)
    p = torch.softmax(torch.from_numpy(f0), -1).numpy()
    weight = np.concatenate((np.full(step, 1 / step), held))[:, None, None] / tokens.shape[1]
    y = np.eye(p.shape[-1])[targets.numpy()]
    y[step:] = _laws(limit.graph, limit.layout.base, data)[1].numpy()   # the held-out target integrated (`kappa`'s)
    residual = (p - y) * weight
    return _Probe(recursion, key, law.axes, p, residual, step, held, tokens[:step].numpy(), targets[:step].numpy(),
                  _fluctuation(limit, recursion, key, law))


def _fluctuation(limit: LimitModel, recursion: Recursion, key: tuple, law) -> Fraction | None:
    """The logits' order: their law's, or the readout fluctuation's the law dropped below r^0 (`Recursion.dropped`, a
    plain readout's); None where they are exactly zero (a zero-init readout); r^0 where neither says (not known: as
    large as it may be)."""
    if law.exp is not None:
        return law.exp
    return recursion.dropped.get(key, Fraction(0) if fluctuating(limit) else None)


def _gradient(recursion: Recursion, records: dict, name: str, step: int) -> Gradient:
    """Group ``name``'s `Gradient` in ``records`` (one backward's); refused where a use's is."""
    uses = records.get(name, [])
    why = next((u for u in uses if isinstance(u, KernelRefused)), None)
    if why is not None:
        raise KernelRefused(f"its gradient flows back through what the kernel refuses: {why}")
    return Gradient.of(recursion, uses, step)


def _gain(gradient: Gradient, h) -> Num:
    """A group's a at r^0 (its transform's `LimitRule.kernel_gain`, ``h`` its `Hyper`); refused where the rule is
    undetermined, where the step does not move the logits at leading order, or where it moves them above r^0 (with a
    zero coefficient there, its lower order is not derived)."""
    value, exp = (None, None) if not gradient.factors else _rule_gain(gradient, h)
    if exp is None or exp < 0:
        raise KernelRefused("its first step does not move the logits at leading order (a -> 0 in the limit): b -> 0 "
                            "too, so kappa is undefined at leading order (A0 = B0 = 0)")
    if exp > 0 and np.all(np.abs(value.v) <= value.e):
        raise KernelRefused(f"its first step's coefficient at r^{exp} is zero within its error bound "
                            f"{float(value.e):.3g}: leading coefficient zero; its lower order not derived")
    if exp > 0:
        raise KernelRefused(f"its first step moves the logits like r^{exp}: the logits grow")
    return value


def _rule_gain(gradient: Gradient, h) -> tuple:
    """The transform's (coefficient, exponent) of a (`LimitRule.kernel_gain`). With a placeholder factor
    (`law.Recursion.underived`) only its exponent, read off generic laws of the factors' orders: a bound, a's order
    being monotone in theirs; the placeholder's reason where the bound reaches r^0 or the rule does not read them."""
    rule = h.transform.limit_rule()
    why = next((f.underived for f, _ in gradient.factors if f.underived), None)
    if why is None:
        return rule.kernel_gain(gradient, h)
    generic = replace(gradient, factors=[(f.generic() if f.underived else f, o) for f, o in gradient.factors],
                      memo={})
    try:
        _, exp = rule.kernel_gain(generic, h)
    except KernelRefused:
        raise KernelRefused(why) from None
    if exp is not None and exp >= 0:
        raise KernelRefused(why)
    return None, exp


@dataclass
class Gradient:
    """A group's gradient at init per parameter entry (``recursion``'s records): summed over rows (every use's,
    stacked), the product of its independent ``factors`` (a `Law` and the parameter axes it carries); ``batch`` each
    row's batch element, ``held`` / ``step`` mark the held-out and step batches' rows; ``memo`` the factors' grams and
    covariances (shared by `at`'s restrictions)."""
    recursion: Recursion
    batch: np.ndarray
    held: np.ndarray
    step: np.ndarray
    factors: list
    memo: dict = field(default_factory=dict, repr=False)

    @staticmethod
    def of(recursion: Recursion, uses: list, step: int) -> Gradient:
        """Every use's factors stacked; the uses below the leading order of the product dropped (refused where two
        leading uses split their order differently between factors)."""
        orders = [sum(f.exp for f, _ in u) if all(f.exp is not None for f, _ in u) else None for u in uses]
        top = max((o for o in orders if o is not None), default=None)
        live = [u for u, o in zip(uses, orders) if o is not None and o == top]
        if not live:
            return Gradient(recursion, np.zeros(0, int), np.zeros(0, bool), np.zeros(0, bool), [])
        if len({tuple(f.exp for f, _ in u) for u in live}) > 1:
            raise KernelRefused("its uses split the gradient's leading order differently between its factors")
        factors = [(Law.stack([u[k][0] for u in live]), live[0][k][1]) for k in range(len(live[0]))]
        law, over = factors[0]
        rows = [a for a in law.row_axes if a not in over]
        if any([a for a in f.row_axes if a not in o] != rows for f, o in factors):
            raise ValueError(f"gradient factors on different rows {[f.row_axes for f, _ in factors]}")
        sizes = [s for a, s in zip(law.row_axes, law.sizes) if a not in over]
        batch = np.indices(sizes)[rows.index("B")].reshape(-1)
        return Gradient(recursion, batch, batch >= step, batch < step, factors)

    def at(self, element: int, step: int | None = None) -> Gradient:
        """The held-out rows restricted to batch element ``element``'s (a, linear in them, is the sum over these), the
        step rows to element ``step``'s where given (likewise)."""
        return replace(self, held=self.held & (self.batch == element),
                       step=self.step if step is None else self.step & (self.batch == step))

    def gram(self, k: int) -> tuple[Num, Fraction]:
        """Factor k's (coefficient, exponent) of sum over its entries of f(r) f(r') over row pairs."""
        if ("gram", k) not in self.memo:
            law, over = self.factors[k]
            self.memo["gram", k] = self.recursion.gram(law, law, over)
        return self.memo["gram", k]

    def pairs(self, m: Num) -> Num:
        """The sum of ``m`` over held-out x step row pairs."""
        return m.map(lambda x: x[np.ix_(self.held, self.step)].sum())

    def entries(self, k: int) -> tuple[Num, float, int]:
        """A deterministic factor's values (rows x fixed entries), and its growing entry axis's (base, power)."""
        law, over = self.factors[k]
        values = law.values()
        rows = [a for a in law.row_axes if a not in over]
        fixed = [a for a in law.row_axes if a in over]
        order = [law.row_axes.index(a) for a in rows + fixed]
        r = math.prod(law.sizes[law.row_axes.index(a)] for a in rows)
        flat = values.map(lambda v: v.transpose(order).reshape(r, -1))
        base = self.recursion.limit.layout.base[law.grow.name] if law.grow is not None else 1.0
        return flat, base, int(law.grow is not None)

    def cov(self, k: int) -> tuple[Num, float]:
        """A Gaussian factor's covariance over rows and its particle's base size; refused unless it carries exactly its
        particle."""
        law, over = self.factors[k]
        if tuple(over) != (law.grow,):
            raise KernelRefused(f"a Gaussian gradient factor carrying the parameter axes {over}, not its particle "
                                "alone")
        if ("cov", k) not in self.memo:
            g = law.gaussian
            self.memo["cov", k] = g.cov(g), self.recursion.limit.layout.base[law.grow.name]
        return self.memo["cov", k]

    def kind(self, k: int) -> str | None:
        """"constant", "gaussian" or None (neither)."""
        law, _ = self.factors[k]
        return "constant" if law.constant_terms else "gaussian" if law.gaussian is not None else None

    def exp(self, k: int) -> Fraction:
        return self.factors[k][0].exp

    @property
    def dimension(self) -> int:
        """The rows the gradient sums over: the dimension of its per-entry law."""
        return len(self.batch)


# ----- the second-order coefficient ----------------------------------------------------------------------------------

def _readout(limit: LimitModel) -> str | None:
    """Why the loss input is not a readout's output (`BP_LIKE_READOUT`'s structural part: a plain linear map from
    the growing width to fixed logits, nothing curved after it), else None. Its weight read upstream of its input, or
    not a centred Gaussian draw, is refused by its `kernel` for a already."""
    (t,) = limit.graph.loss_inputs
    op = t.producer
    if op is not None and op.param is not None and executes_plain_linear(op) \
            and not any(map(limit.layout.grows, op.param.out_dims)) and any(map(limit.layout.grows, op.param.in_dims)):
        return None
    return (f"the loss input {t.name} is not a readout's output (a plain linear map from the growing width to fixed "
            "logits): the curvature of what lies between them along the step is not derived")


def _tangents(probe: _Probe, hyper: dict, step: np.ndarray | None = None, classes=None,
              bound: bool = False) -> dict[str, Num | KernelRefused]:
    """Each group's (``hyper``: name -> `Hyper`) fdot: the first-order change of each held-out row's logits along its
    step at r^0 (the step from the step rows' seed ``step``, default the residual), (held-out batch element, position,
    class; ``classes``: those read, default all, the rest 0). One backward per (position, class) seeds that class's
    one-hot at that position of every held-out element; batch elements never mix, so a's contraction restricted to one
    element's held-out rows (`Gradient.at`) is minus its fdot (a = lr <G_H, psi(G_S)>, fdot = -lr <J, psi(G_S)>).
    Below r^0: 0; above: refused (the logits grow). ``bound``: instead a bound on |fdot| over every sign pattern of the
    step (`LimitRule.kernel_bound`)."""
    held = probe.p[probe.step:]
    elements, positions, _ = held.shape
    values = {h: np.zeros(held.shape) for h in hyper}
    errors = {h: np.zeros(held.shape) for h in hyper}
    out: dict[str, Num | KernelRefused] = {}
    for j in range(positions):
        for k in range(held.shape[2]) if classes is None else classes:
            seed = np.zeros(held.shape)
            seed[:, j, k] = 1.0
            records = probe.backward(seed, step)
            for h in (h for h in hyper if h not in out):
                try:
                    gradient = _gradient(probe.recursion, records, h, probe.step)
                    for e in range(elements):
                        at = gradient.at(probe.step + e)
                        value, exp = (None, None) if not gradient.factors else (
                            hyper[h].transform.limit_rule().kernel_bound(at, hyper[h]) if bound else
                            _rule_gain(at, hyper[h]))
                        if exp is not None and exp > 0:
                            raise KernelRefused(f"its first step moves held-out logit {k} like r^{exp}")
                        if exp == 0:
                            values[h][e, j, k] = float(value.v) if bound else -float(value.v)
                            errors[h][e, j, k] = float(value.e)
                except KernelRefused as why:
                    out[h] = KernelRefused(f"its logits' first-order change: {why}")
    return {h: out.get(h, Num(values[h], errors[h])) for h in hyper}


def _curvature(probe: _Probe, fdot: Num) -> Num:
    """b = sum over held-out rows of w fdot^T H fdot, H = diag(p) - p p^T (w the row's weight, `_Probe`)."""
    p = probe.p[probe.step:]
    weight = probe.held[:, None] / p.shape[1]
    mean = (fdot * p).map(lambda x: x.sum(-1))
    return ((fdot * fdot * p).map(lambda x: x.sum(-1)) + -(mean * mean)).map(lambda x: np.sum(x * weight))


# ----- sign atoms (`tp.atoms`) -----------------------------------------------------------------------------------------

@dataclass
class _Verdict:
    """A group's sign-atom verdict over the data law: why a or b is refused (None: not); ``correct``: b takes the
    readout correction on each atom draw (`_correction`); ``bound``: atoms the correction does not settle exactly
    enter at their leading (or corrected) value with P sup|delta| added to the errors (`_Atoms.bound_a`,
    `_Atoms.check`), ``moves_a``: a among them; ``probability``: P's bound where the law is sampled; ``pooled``: zeros
    cannot move the group at leading order; ``sign``: in a sign regime (else nothing to check); what it rests on."""
    a: str | None = None
    b: str | None = None
    correct: bool = False
    bound: bool = False
    moves_a: bool = False
    probability: float = 0.0
    pooled: bool = False
    sign: bool = False
    stated: tuple = ()


class _Atoms:
    """The run's sign-atom verdicts (`tp.atoms`): its `Atlas` built once, on the first group in a sign regime; per
    group the error its bounded atoms add to a and b (``errors``). ``enumerated``: the draws are the law's batches
    with their exact weights (else sampled at 1/R)."""

    def __init__(self, limit: LimitModel, data: DataLaw, batch: int, seq_len: int, enumerated: bool):
        self.limit, self.data, self.batch, self.seq_len, self.enumerated = limit, data, batch, seq_len, enumerated
        self.atlas: Atlas | Undecided | None = None
        self.uniform: frozenset = frozenset()
        self.verdicts: dict[str, _Verdict] = {}
        self.errors: dict[str, tuple] = {}

    def _atlas(self, probe: _Probe) -> Atlas:
        if self.atlas is None:
            self.uniform = frozenset((op.output.name, layer) for op, layer, block in probe.recursion.ran
                                     if op.kind == "softmax" and _vanishes(probe.recursion.values[
                                         self.limit._key(op.inputs[0], layer, block)]))
            try:
                self.atlas = Atlas(self.limit, self.data, self.batch, self.seq_len, probe.p.shape[-1], self.uniform)
            except Undecided as e:
                self.atlas = e
        if isinstance(self.atlas, Undecided):
            raise self.atlas
        return self.atlas

    def verdict(self, h: str, gradient: Gradient, probe: _Probe) -> _Verdict:
        """Group ``h``'s verdict, from its first draw's gradient (`LimitRule.kernel_atoms`)."""
        if h in self.verdicts:
            return self.verdicts[h]
        hyper = self.limit.hyper[h]
        regime = gradient.factors and hyper.transform.limit_rule().kernel_atoms(gradient, hyper, probe.fluctuation)
        self.verdicts[h] = _Verdict() if not regime else replace(self._judge(h, regime, probe), sign=True)
        self.errors[h] = ([], [])
        return self.verdicts[h]

    def _judge(self, h: str, regime: str, probe: _Probe) -> _Verdict:
        """Exact correction for a readout's single-class exact ties under a sign step; every other possible atom (more
        classes, hidden ties, limit-only ties, eps between the atom remainder's order and the gradient's) bounded;
        refused where the atoms or (a sampled law) their probability are not decided."""
        stated = (EXACT_TIES, ATOMIC_INDEPENDENCE, FINITE_DATA_LAW)
        if not np.all(probe.p == 1 / probe.p.shape[-1]):
            why = "a sign step at a non-uniform r^0 prediction: its atoms are not decided"
            return _Verdict(why, why)
        try:
            role = Role.of(self.limit, h)
            if not role.readout and role.pooled:
                return _Verdict(pooled=True, stated=(*stated, MAXIMAL_UPDATE_STEP))
            atlas = self._atlas(probe)
            kinds = atlas.kinds(role)
        except Undecided as e:
            why = f"a sign step whose exact-zero atoms are not decided: {e}"
            return _Verdict(why, why)
        if not (kinds.readout or kinds.whole or kinds.partial or kinds.limit_only):
            return _Verdict(stated=stated)
        correct = role.readout and kinds.readout and not kinds.spread and not kinds.limit_only
        if correct and regime == "sign":
            return _Verdict(correct=True, stated=stated)
        moves_a = bool(kinds.limit_only) or not role.readout and kinds.partial
        probability = 0.0 if self.enumerated else atlas.probability(role)
        if probability is None:
            why = ("a sign step's atoms on a sampled law whose atom probability is not bounded (rows not i.i.d., "
                   "kink strata or a limit-only tie): their effect is not bounded")
            return _Verdict(why if moves_a else None, why)
        mixed = None if not moves_a else (
            "a partial or limit-only tie's atom adds the mixed acceleration 2 E[r0^T Q(L, A)] to b, O(1) at "
            "maximal-update rates and odd in R (sign_atoms_r2 W-5, P96 Thm 5), which sup |b| does not cover; no W-5 "
            "certificate (Q = 0, a separable group, local-readout atom scores) is derived")
        return _Verdict(b=mixed, correct=correct, bound=True, moves_a=moves_a, probability=probability,
                        stated=(*stated, ATOM_READING_BOUND))

    def _atom(self, h: str, probe: _Probe, verdict: _Verdict) -> bool:
        """Whether this draw's step batch is an atom of group ``h`` (`tp.atoms.batch_cancels`)."""
        role = Role.of(self.limit, h)
        return batch_cancels(self.limit, probe.tokens, probe.residual[:probe.step], self.uniform, role) is not None

    def _share(self, h: str, probe: _Probe, verdict: _Verdict, weight: float) -> float:
        """The weight this draw's bound enters with: an enumerated atom draw's own, a sampled draw's times the atom
        probability's bound (P E[sup | atom] read as P E[sup], the draws' mean)."""
        if not verdict.bound:
            return 0.0
        if self.enumerated:
            return weight if self._atom(h, probe, verdict) else 0.0
        return weight * verdict.probability

    def bound_a(self, h: str, gradient: Gradient, probe: _Probe, verdict: _Verdict, weight: float) -> None:
        """Add this draw's bound on |delta a| (2 sup |a|: a sign step's |psi| <= 1, `LimitRule.kernel_bound`) where its
        atoms may move a."""
        if not verdict.moves_a:
            return
        share = self._share(h, probe, verdict, weight)
        if share:
            hyper = self.limit.hyper[h]
            value, exp = hyper.transform.limit_rule().kernel_bound(gradient, hyper)
            if exp is not None and exp > 0:
                raise KernelRefused(f"its step's bound over sign patterns grows like r^{exp}")
            self.errors[h][0].append(share * 2 * (float(value.v) + float(value.e)) if exp == 0 else 0.0)

    def check(self, h: str, gradient: Gradient, probe: _Probe, verdict: _Verdict, weight: float) -> Num | None:
        """A draw's readout correction to b (None: none) and its bound's share; refused where the law's exact zeros
        and the value numbering's atoms on its step batch disagree."""
        if verdict.pooled or not verdict.sign:
            return None
        hyper = self.limit.hyper[h]
        zeros = hyper.transform.limit_rule().kernel_zeros(gradient, hyper)
        if zeros is None:
            raise KernelRefused("a sign step whose gradient's law does not show its exact zeros")
        role = Role.of(self.limit, h)
        found = set(np.flatnonzero(zeros).tolist())
        if verdict.correct:
            atoms, classes = self._atlas(probe).batch_atoms(probe.tokens, probe.targets, role)
            if found != atoms or atoms and classes != 1:
                raise KernelRefused(f"the leading gradient is zero on entries {sorted(found)}, the value numbering's "
                                    f"atoms on the step batch are {sorted(atoms)} over {classes} classes: a "
                                    "cancellation it does not explain")
        elif found and not (verdict.bound and self._atom(h, probe, verdict)):
            raise KernelRefused(f"the leading gradient is zero on entries {sorted(found)} of a step batch the value "
                                "numbering finds no atom on: a cancellation it does not explain")
        share = self._share(h, probe, verdict, weight)
        if share:
            self.errors[h][1].append(share * float(_sup_b(probe, h, hyper).v))
        return _correction(probe, h, hyper, found) if verdict.correct and found else None

    def error(self, h: str, i: int, draws: int) -> tuple[float, float]:
        """(the bound added to a's (``i`` 0) or b's (1) error, its se over ``draws`` sampled draws: P E[sup] estimated
        by the draws' mean, exact for an enumerated law; E[sup | atom] = E[sup], sup reading the held-out batch only,
        drawn apart from the step's)."""
        terms = self.errors.get(h, ([], []))[i]
        if self.enumerated or len(terms) < 2:
            return float(sum(terms)), 0.0
        scaled = np.array(terms) * draws
        return float(sum(terms)), float(scaled.std(ddof=1) * math.sqrt(len(terms)) / draws)


def _sup_b(probe: _Probe, h: str, hyper) -> Num:
    """A bound on |b| over every sign pattern of the step: sum over held-out rows of w lambda_max(H) sum_k F_k^2, F
    the held-out logits' largest first-order change (`_tangents`' bound: `LimitRule.kernel_bound`); b and its atom
    reading both lie in [0, it]."""
    bound = _tangents(probe, {h: hyper}, bound=True)[h]
    if isinstance(bound, KernelRefused):
        raise bound
    p = probe.p[probe.step:]
    top = np.linalg.eigvalsh(np.einsum("...k,kl->...kl", p, np.eye(p.shape[-1])) - p[..., :, None] * p[..., None, :])
    weight = probe.held[:, None] / p.shape[1]
    return ((bound * bound).map(lambda x: x.sum(-1)) * Num.of(top[..., -1] * weight)).map(np.sum)


def _vanishes(law) -> bool:
    return not isinstance(law, KernelRefused) and (law.exp is None or law.exp < 0)


def _correction(probe: _Probe, h: str, hyper, atoms: set) -> Num:
    """The readout's E_F[W^T H W] on a step batch whose leading class-k entries (``atoms``) its one signature class
    cancels (P80 T6.1, (7.2)): there the step reads sign(c_k), c = H0 F the class's common logit fluctuation (F ~ N(0,
    I_K) up to scale, an iid centred readout), times tau_k, the tangent of a step seeded by class k's one-hot on every
    step row; E[sign c_k sign c_l] = (2 / pi) arcsin(-1 / (K - 1)) for k != l (corr(c_k, c_l) of H0^2); the cross
    terms with the other classes' leading tangent vanish (E sign c_k = 0). The limit value only: no finite-width rate
    (it needs P90's small-ball condition) and no first-order term a_1 (on partial ties a boundary term joins it, P90
    W-3)."""
    p = probe.p[probe.step:]
    classes = p.shape[-1]
    tau = {}
    for k in atoms:
        seed = np.zeros(probe.residual[:probe.step].shape)
        seed[..., k] = 1.0
        fdot = _tangents(probe, {h: hyper}, seed, [k])[h]
        if isinstance(fdot, KernelRefused):
            raise fdot
        tau[k] = fdot.map(lambda x: x[..., k])
    total = None
    cross = 2 / math.pi * math.asin(-1 / (classes - 1))
    weight = probe.held[:, None] / p.shape[1]
    for k, l in itertools.product(atoms, atoms):
        h_kl = (p[..., k] * (k == l) - p[..., k] * p[..., l]) * weight
        term = (tau[k] * tau[l] * Num.of(h_kl)).map(np.sum) * (1.0 if k == l else cross)
        total = term if total is None else total + term
    return total


# ----- the row kernel --------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class RowStatistic:
    """A normaliser's statistic and scale per row (see `row_kernels`), each the coefficient of r^its exponent."""
    statistic: Num
    statistic_exp: Fraction
    scale: Num
    scale_exp: Fraction


@dataclass(frozen=True)
class RowReplica:
    """One draw's row kernel of a group, ``weight`` its probability (see `row_kernels`)."""
    weight: float
    k: np.ndarray
    k_error: np.ndarray
    lam: float
    q: np.ndarray
    v: np.ndarray
    train_rows: np.ndarray
    held_rows: np.ndarray
    normalisers: dict


@dataclass(frozen=True)
class RowKernels:
    """A group's row kernel per replica draw and what it rests on (see `row_kernels`)."""
    replicas: tuple[RowReplica, ...]
    stated: tuple[Stated, ...]


_NONLINEAR = ("its first step is not linear in the gradient (`LimitRule.kernel_scale`): its hidden law then depends on "
              "the training targets' equality pattern, not on the class Gram r^T r' alone, so the targets are sampled, "
              "not integrated")


def _kernels(probe: _Probe, scales: dict) -> dict[str, Num | KernelRefused]:
    """Each group's (``scales``: name -> its `LimitRule.kernel_scale`) k over (held-out element, position, step element,
    position) at unit scale. a is linear in the seeds' class Gram (the untied Gaussian readout's backward is an image of
    it), so one backward per position pair (j, t) seeds class 0 with 1 at position j of every held-out element and t
    of every step element; batch elements never mix, so a's contraction over held-out element e's and step element
    s's rows (`Gradient.at`) is k between (e, j) and (s, t)."""
    elements, positions, _ = probe.p[probe.step:].shape
    shape = (elements, positions, probe.step, positions)
    values = {h: np.zeros(shape) for h in scales}
    errors = {h: np.zeros(shape) for h in scales}
    out: dict[str, KernelRefused] = {}
    for j, t in itertools.product(range(positions), repeat=2):
        seed = np.zeros(probe.p.shape)
        seed[:probe.step, t, 0] = 1.0
        seed[probe.step:, j, 0] = 1.0
        records = probe.recursion.backward({probe.key: Law.constant(seed, probe.axes)})
        for h in (h for h in scales if h not in out):
            try:
                gradient = _gradient(probe.recursion, records, h, probe.step)
                for e, s in itertools.product(range(elements), range(probe.step)):
                    value, exp = _bilinear(gradient.at(probe.step + e, s), 1.0, scales[h][1])
                    if exp is not None and exp > 0:
                        raise KernelRefused(f"its coefficient grows like r^{exp}")
                    if exp == 0:     # below r^0 k stays 0: the step does not move these logits at r^0
                        values[h][e, j, s, t], errors[h][e, j, s, t] = float(value.v), float(value.e)
            except KernelRefused as why:
                out[h] = KernelRefused(f"its row kernel: {why}")
    flat = (elements * positions, probe.step * positions)
    return {h: out.get(h, Num(values[h].reshape(flat), errors[h].reshape(flat))) for h in scales}


def _normalisers(recursion: Recursion) -> dict[str, RowStatistic | Undetermined]:
    """Each op's forward statistic per row (`Primitive.kernel_statistics`) by "output@layer", or why undetermined."""
    out = {}
    for op, layer, block in recursion.ran:
        name = f"{op.output.name}@{layer}"
        xs = [recursion.values[recursion.limit._key(x, layer, block)] for x in op.inputs]
        try:
            found = of(op).kernel_statistics(op, recursion, xs, layer, name)
        except KernelRefused as why:
            found = Undetermined(str(why))
        if found is not None:
            out[name] = found
    return out


def _rows(elements: int, positions: int) -> np.ndarray:
    """Each row's (sequence, position), sequence-major."""
    return np.indices((elements, positions)).reshape(2, -1).T


def row_kernels(model, optimizer, *, betas: tuple[float, float], batch: int, seq_len: int, data: DataLaw,
                replicas: int = REPLICAS, seed: int = 0, groups=None,
                law_cap: int = LAW_CAP) -> dict[str, RowKernels | Undetermined]:
    """Every stepped group's (of ``groups``, default all) row kernel at init: the class-free part of its exact a and b
    (`first_order_gains`, the same draws and weights), or why it is undetermined. At the r^0 logits (0 under the readout
    checks below) class c's residual is r_c = 1/K - e_c. Per replica (`RowReplica`):

    - ``weight`` the draw's probability (`ExactGain.weights`: exact over an enumerated law, else 1/R);
    - ``k`` (held-out rows x step rows, float64) and ``k_error``, an entrywise bound (`KERNEL_FIRST_ORDER_ERROR`): the
      group's tangent at held-out row a with step targets y is fdot_a = -lam sum_i q_i k_ai r_{y_i}, so
      a = lam sum_a v_a sum_i q_i k_ai r_{y_a}^T r_{y_i} and b = sum_a v_a fdot_a^T H0 fdot_a, H0 = I/K - 1 1^T/K^2
      (r_c^T r_d = [c = d] - 1/K, r_c^T H0 r_d = ([c = d] - 1/K) / K; for the readout's own step k_ai is its features'
      <h_a, h_i> / n coefficient);
    - ``lam`` the step's scalar factor (`LimitRule.kernel_scale`); ``q``, ``v`` the step and held-out rows' weights
      (the step loss mean's; each held-out sequence's weight, its probability where enumerated, else 1/B, over
      positions);
    - ``train_rows``, ``held_rows``: each row's (sequence, position) in its probe batch, the order of k's columns and
      rows (the targets are i.i.d. per row, `DataLaw`);
    - ``normalisers``: each normaliser's (`Primitive.kernel_statistics`, "output@layer") `RowStatistic`: its statistic
      (mean square, centred for LayerNorm; sum of squares for L2) and the scale its input is divided by
      (sqrt(statistic + eps); eps alone below the statistic's order) over its input's rows (the step batch's, then the
      held-out batch's, then fixed axes), each with its error; or why undetermined.

    Refused where `first_order_gains`' a is, where the loss input is not an untied readout's output (`_readout`; its
    `kernel` refuses a tied, forward-read or non-Gaussian readout) and where the step is not linear in the gradient
    (`_NONLINEAR`)."""
    groups, limit = _setup(model, optimizer, betas, batch, seq_len, data, replicas, seed, groups)
    premise = limit if isinstance(limit, str) else _readout(limit)
    if premise:
        return {h: Undetermined(premise) for h in groups}
    found: dict[str, list] = {h: [] for h in groups}
    refused: dict[str, str] = {}
    draws, _ = _batches(model, batch, seq_len, data, seed, replicas, law_cap, targets=False)
    for p, replica, gains in _draws(limit, groups, batch, data, draws, refused):
        scales = {h: limit.hyper[h].transform.limit_rule().kernel_scale(gradient, limit.hyper[h])
                  for h, (gradient, _) in gains.items()}
        refused.update({h: _NONLINEAR for h, scale in scales.items() if scale is None})
        normalisers = _normalisers(replica.recursion)
        positions = replica.p.shape[1]
        q = np.full(batch * positions, 1 / (batch * positions))
        v = np.repeat(replica.held, positions) / positions
        for h, k in _kernels(replica, {h: s for h, s in scales.items() if s is not None}).items():
            if isinstance(k, KernelRefused):
                refused[h] = str(k)
                continue
            found[h].append(RowReplica(p, k.v, k.e, float(scales[h][0]), q, v, _rows(batch, positions),
                                       _rows(len(replica.held), positions), normalisers))
    return {h: Undetermined(refused[h]) if h in refused else
            RowKernels(tuple(found[h]), (KAPPA_AT_INIT, KERNEL_FIRST_ORDER_ERROR, BP_LIKE_READOUT))
            for h in groups}


# ----- the entry point -------------------------------------------------------------------------------------------------

def _setup(model, optimizer, betas, batch, seq_len, data, replicas, seed, groups) -> tuple[list, LimitModel | str]:
    """The stepped groups of ``groups`` (default all) and the model's `LimitModel`, or why the limit does not run it."""
    if replicas < 1:
        raise ValueError("at least one replica")
    probe(model.graph, model.shape.base, batch, seq_len, data, torch.Generator())   # its laws fit
    groups = [name for name, rule in model.rules.items()
              if rule.status is Status.STEPPED and (groups is None or name in groups)]
    coupled = [op.output.name for op in model.graph.ops if coupled_examples(op)]
    if IN_BATCH_SCORES in model.graph.stated:       # the frontend's in-batch scores fold the batch into positions
        coupled.append("in-batch scores (`IN_BATCH_SCORES`)")
    if coupled:
        return groups, (f"{', '.join(coupled)} couple the batch's examples (`Reduction.couples_examples`): the kernel "
                        "reads each batch element's rows alone")
    why = unrun(model)
    if why:
        return groups, f"the limit does not run this model: {why}"
    try:
        return groups, LimitModel(model.graph, model.derivation, model.rules, optimizer, dict(model.shape.base),
                                  dict(model.shape.base_depth), dict(model.shape.ratios), base_lr=1.0,
                                  base_eps=DEFAULT_EPS, betas=betas, virtual=1, sample=1, seed=seed)
    except LimitRefusal as e:
        return groups, f"the limit has no rule for this model: {e}"


def _law_batches(graph, base, batch: int, seq_len: int, data: DataLaw, cap: int, targets: bool) -> list | None:
    """Every (probability, step batch, held-out batch, held-out weights) of the declared law (`kappa.probe`'s), or None
    where it is not enumerable (a dense input's continuous law) or has more than ``cap`` (step batch, held-out cell)
    pairs. A cell is one sequence's tokens and, with ``targets``, its targets (else every target is the most probable
    class: for what does not read them); the step batch is a multiset of B cells with its multinomial probability (the
    step's mean gradient is symmetric in its batch elements); the held-out batch every cell once, weighted by its
    probability (a and b sum over the held-out elements, which never mix)."""
    if any(t.producer is None and torch_ops.ENCODINGS[t.encoding].build is None for t in graph.tensors.values()):
        return None
    size, classes = alphabets(graph, base)
    tokens, labels = (law or (1 / n,) * n for law, n in ((data.tokens, size), (data.targets, classes)))
    support = (sum(q > 0 for q in tokens) * (sum(q > 0 for q in labels) if targets else 1)) ** seq_len
    if math.comb(support + batch - 1, batch) * support > cap:       # counted before any cell is built
        return None
    ys = list(itertools.product(range(classes), repeat=seq_len)) if targets else [(int(np.argmax(labels)),) * seq_len]
    cells = [(math.prod(tokens[i] for i in x) * (math.prod(labels[j] for j in y) if targets else 1.0), x, y)
             for x in itertools.product(range(size), repeat=seq_len) for y in ys]
    cells = [c for c in cells if c[0] > 0]
    held = (torch.tensor([x for _, x, _ in cells]), torch.tensor([y for _, _, y in cells]), {})
    weights = np.array([q for q, _, _ in cells])
    out = []
    for step in itertools.combinations_with_replacement(range(len(cells)), batch):
        counts = np.bincount(step, minlength=len(cells))
        p = math.factorial(batch) / math.prod(map(math.factorial, counts)) * math.prod(cells[i][0] for i in step)
        out.append((p, (torch.tensor([cells[i][1] for i in step]), torch.tensor([cells[i][2] for i in step]), {}),
                    held, weights))
    return out


def _batches(model, batch, seq_len, data, seed, replicas, cap, targets: bool = True) -> tuple[list, bool]:
    """The (probability, step batch, held-out batch, held-out weights) draws and whether they enumerate the declared
    law: its batches (`_law_batches`, up to ``cap``), else ``replicas`` sampled ones (seeds ``seed`` onwards,
    `kappa.first_steps`' probe batches) at 1/R each, their held-out elements at 1/B."""
    law = _law_batches(model.graph, model.shape.base, batch, seq_len, data, cap, targets)
    if law is not None:
        return law, True
    sampled = []
    for r in range(seed, seed + replicas):
        gen = torch.Generator().manual_seed(r)
        step, held = (probe(model.graph, model.shape.base, batch, seq_len, data, gen) for _ in range(2))
        sampled.append((1 / replicas, step, held, np.full(batch, 1 / batch)))
    return sampled, False


def _draws(limit, groups, batch, data, draws: list, refused: dict):
    """Each draw's (`_batches`') probability, `_Probe` and every live group's (`Gradient`, a); a group's first refusal
    lands in ``refused`` (every group's where the draw's is, ending them)."""
    for weight, step, held, held_weights in draws:
        try:
            replica = _replica(limit, (step, held), held_weights, data)
        except KernelRefused as e:
            refused.update({h: str(e) for h in groups if h not in refused})
            return
        records = replica.backward(replica.residual[replica.step:])
        gains = {}
        for h in (h for h in groups if h not in refused):
            try:
                gradient = _gradient(replica.recursion, records, h, batch)
                gains[h] = gradient, _gain(gradient, limit.hyper[h])
            except KernelRefused as e:
                refused[h] = str(e)
        yield weight, replica, gains


def first_order_gains(model, optimizer, *, betas: tuple[float, float], batch: int, seq_len: int, data: DataLaw,
                      replicas: int = REPLICAS, seed: int = 0, groups=None, curvature: bool = False,
                      law_cap: int = LAW_CAP) -> dict[str, ExactGain | Undetermined]:
    """Every stepped group's (of ``groups``, default all) exact a of a `torch_model.GraphModel` rendered for
    ``optimizer``, its expectation over the declared `DataLaw` exact where its probe batches enumerate within
    ``law_cap`` (`_law_batches`), else over ``replicas`` sampled draws of `kappa.first_steps` (seeds ``seed`` onwards,
    its probe batches) with their se (`ExactGain.se`), or why it is undetermined; with ``curvature`` also its exact b
    (`ExactGain.b`), stated without a width rate (`EXACT_B_NO_RATE` and its premises, a sign group's
    anti-concentration among them): refused where fdot is or where the loss input is not a readout's output. A sign
    step's exact-zero atoms over the data law (`_Atoms`): a readout's single-class exact ties take their correction per
    atom draw; the others are read at their leading value with their bound added to the errors (`ATOM_READING_BOUND`);
    undecided ones refuse."""
    groups, limit = _setup(model, optimizer, betas, batch, seq_len, data, replicas, seed, groups)
    if isinstance(limit, str):
        return {h: Undetermined(limit) for h in groups}
    gains: dict[str, list] = {h: [] for h in groups}
    curvatures: dict[str, list] = {h: [] for h in groups}
    refused: dict[str, str] = {}
    premise = _readout(limit) if curvature else None
    flat = {h: premise for h in groups} if premise else {}       # why b is not determined (a may be)
    sign: set[str] = set()          # sign groups (`SIGN_ANTI_CONCENTRATION`)
    draws, law = _batches(model, batch, seq_len, data, seed, replicas, law_cap)
    signs = _Atoms(limit, data, batch, seq_len, law)
    corrections: dict[str, Num | None] = {}
    for weight, replica, live in _draws(limit, groups, batch, data, draws, refused):
        for h, (gradient, gain) in list(live.items()):
            verdict = signs.verdict(h, gradient, replica)
            if verdict.a:
                refused[h] = verdict.a
                del live[h]
                continue
            try:
                signs.bound_a(h, gradient, replica, verdict, weight)
            except KernelRefused as e:
                refused[h] = str(e)
                del live[h]
                continue
            gains[h].append(gain)
            if limit.hyper[h].transform.limit_rule().undamped_sign(limit.hyper[h],
                                                                   sum(f.exp for f, _ in gradient.factors)):
                sign.add(h)
            if curvature and h not in flat:
                try:
                    if verdict.b:
                        raise KernelRefused(verdict.b)
                    corrections[h] = signs.check(h, gradient, replica, verdict, weight)
                except KernelRefused as e:
                    flat[h] = str(e)
        if not curvature:
            continue
        for h, fdot in _tangents(replica, {h: limit.hyper[h] for h in live if h not in flat}).items():
            if isinstance(fdot, KernelRefused):
                flat[h] = str(fdot)
            else:
                b = _curvature(replica, fdot)
                curvatures[h].append(b if corrections.get(h) is None else b + corrections[h])
    found = {}
    for h in groups:
        if h in refused:
            found[h] = Undetermined(refused[h])
            continue
        w = np.array([p for p, *_ in draws])
        values = [float(v.v) for v in gains[h]]
        mean, se = _mean(values, w, law)
        bound, bound_se = signs.error(h, 0, len(draws))
        gain = ExactGain(mean, tuple(values), tuple(w), float(w @ [float(v.e) for v in gains[h]]) + bound,
                         math.hypot(se, bound_se), (KAPPA_AT_INIT, KERNEL_FIRST_ORDER_ERROR, *((REPLICA_NORMAL_APPROXIMATION,) if se else ()),
                              *signs.verdicts.get(h, _Verdict()).stated))
        if curvature and h in flat:
            gain = replace(gain, b=Undetermined(flat[h]))
        elif curvature:
            b = [float(v.v) for v in curvatures[h]]
            mean, se = _mean(b, w, law)
            normal = (REPLICA_NORMAL_APPROXIMATION,) if se and REPLICA_NORMAL_APPROXIMATION not in gain.stated else ()
            bound, bound_se = signs.error(h, 1, len(draws))
            gain = replace(gain, b=mean, b_per_replica=tuple(b), b_se=math.hypot(se, bound_se),
                           b_error=float(w @ [float(v.e) for v in curvatures[h]]) + bound,
                           stated=(*gain.stated, *normal, EXACT_B_NO_RATE, BP_LIKE_READOUT,
                                   TANGENT_UNIFORM_INTEGRABILITY, *((SIGN_ANTI_CONCENTRATION,) if h in sign else ())))
        found[h] = gain
    return found
