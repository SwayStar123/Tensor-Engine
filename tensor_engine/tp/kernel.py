"""The exact first-order gain a_h of each stepped group's first step at init in the Tensor Programs width limit, no
sampling (`docs/research/cross_arch_conversion.md` §2, *Exact a_h*): the estimand of `kappa.first_steps`' a, read off
the first forward and backward of the law recursion (`law.Recursion`) on the joint step + held-out probe batch; and its
second-order coefficient b_h (*Exact b_h*).

At r^0 the logits are deterministic, so the loss gradient is; each group's gradient factors (`Gradient`) give a_h by its
transform's `LimitRule.kernel_gain`, at r^0 (below: the step does not move the logits; above: they grow). The same
contraction with a class's one-hot as the held-out rows' seed gives the logits' first-order change fdot along the step,
and b = sum_h w_h fdot(h)^T H(h) fdot(h), H the cross-entropy Hessian at the r^0 logits (`READOUT_CURVATURE_FREE`).
`row_kernels` exposes the class-free row kernel k behind a and b for an estimator that integrates the labels.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from fractions import Fraction
import itertools
import math

import numpy as np
import torch

from .. import torch_ops
from ..assumptions import (ATOMIC_INDEPENDENCE, EPS_BELOW_REMAINDER, EXACT_TIES, FINITE_DATA_LAW, KAPPA_AT_INIT,
                           KERNEL_FIRST_ORDER_ERROR, NEGLIGIBLE_ATOMS,
                           MAXIMAL_UPDATE_STEP, READOUT_CURVATURE_FREE, DataLaw, Stated)
from ..errors import KernelRefused, LimitUnsupported
from ..parameterization import Status
from ..primitives import of
from ..primitives.linear import executes_plain_linear
from ..sde import Undetermined
from ..torch_optim import DEFAULT_EPS
from .kappa import REPLICAS, _NO_GRADIENT, _class_constant, _uniform_targets, probe, unrun
from .atoms import Atlas, Role, Undecided, fluctuating, negligible
from .law import Law, Num, Recursion
from .limits import _bilinear
from .program import LimitModel


@dataclass(frozen=True)
class ExactGain:
    """A group's exact a: the mean over replica draws of ``per_replica`` (each exact for its batches), ``error`` a bound
    on ``a``'s numerical error (first order: `KERNEL_FIRST_ORDER_ERROR`; for Adam's sign gain on two Gaussian factors
    an estimate that also carries its eps term's bound, `limits._sign`), ``stated`` what it rests on. ``b`` likewise
    with ``b_per_replica`` and ``b_error``, or why it is undetermined (None: not asked)."""
    a: float
    per_replica: tuple[float, ...]
    error: float
    stated: tuple[Stated, ...]
    b: float | Undetermined | None = None
    b_per_replica: tuple[float, ...] = ()
    b_error: float = 0.0

    @property
    def kappa(self) -> float | Undetermined | None:
        """E[b] / E[a] where both are determined and E[a] is positive beyond its bound (None: b not asked)."""
        if not isinstance(self.b, float):
            return self.b
        if self.a <= self.error:
            return Undetermined(f"E[a] {self.a:.6g} is not positive beyond its error bound {self.error:.3g}: no "
                                "quadratic optimum along the step")
        return self.b / self.a


@dataclass
class _Probe:
    """One replica's forward on the step and held-out batches (``step`` step batch elements first), the loss input's
    ``key`` and ``axes``, its r^0 softmax ``p`` and residual seed (p - y) w (w the batch mean's weight) per (batch
    element, position, class); the step batch's ``tokens`` and ``targets``, and the logits' order ``fluctuation``: their
    law's, or that of the readout's fluctuation the law dropped below r^0 (None: exactly zero)."""
    recursion: Recursion
    key: tuple
    axes: tuple
    p: np.ndarray
    residual: np.ndarray
    step: int
    tokens: np.ndarray
    targets: np.ndarray
    fluctuation: Fraction | None

    def backward(self, held: np.ndarray, step: np.ndarray | None = None) -> dict[str, list]:
        """The parameters' gradient factors (`Recursion.backward`) from the step rows' seed (``step``, default the
        residual's), which defines the step, and the held-out rows' seed ``held``."""
        seed = np.concatenate((self.residual[:self.step] if step is None else step, held))
        return self.recursion.backward({self.key: Law.constant(seed, self.axes)})


def _replica(limit: LimitModel, batches, data: DataLaw) -> _Probe:
    """The recursion's forward on the step and held-out batches run as one (`kappa.probe`'s, step rows first) and the
    loss seeds at the r^0 logits; refused for logits that are random, growing or not read per position, or
    class-constant under uniform targets (`kappa._NO_GRADIENT`)."""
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
    residual = (p - np.eye(p.shape[-1])[targets.numpy()]) / (step * tokens.shape[1])
    return _Probe(recursion, key, law.axes, p, residual, step, tokens[:step].numpy(), targets[:step].numpy(),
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
    """Why the loss input is not a readout's output (`READOUT_CURVATURE_FREE`'s structural part: a plain linear map from
    the growing width to fixed logits, nothing curved after it), else None. Its weight read upstream of its input, or
    not a centred Gaussian draw, is refused by its `kernel` for a already."""
    (t,) = limit.graph.loss_inputs
    op = t.producer
    if op is not None and op.param is not None and executes_plain_linear(op) \
            and not any(map(limit.layout.grows, op.param.out_dims)) and any(map(limit.layout.grows, op.param.in_dims)):
        return None
    return (f"the loss input {t.name} is not a readout's output (a plain linear map from the growing width to fixed "
            "logits): the curvature of what lies between them along the step is not derived")


def _tangents(probe: _Probe, hyper: dict, step: np.ndarray | None = None,
              classes=None) -> dict[str, Num | KernelRefused]:
    """Each group's (``hyper``: name -> `Hyper`) fdot: the first-order change of each held-out row's logits along its
    step at r^0 (the step from the step rows' seed ``step``, default the residual), (held-out batch element, position,
    class; ``classes``: those read, default all, the rest 0). One backward per (position, class) seeds that class's
    one-hot at that position of every held-out element; batch elements never mix, so a's contraction restricted to one
    element's held-out rows (`Gradient.at`) is minus its fdot (a = lr <G_H, psi(G_S)>, fdot = -lr <J, psi(G_S)>).
    Below r^0: 0; above: refused (the logits grow)."""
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
                        value, exp = (None, None) if not gradient.factors else _rule_gain(gradient.at(probe.step + e),
                                                                                            hyper[h])
                        if exp is not None and exp > 0:
                            raise KernelRefused(f"its first step moves held-out logit {k} like r^{exp}")
                        if exp == 0:
                            values[h][e, j, k], errors[h][e, j, k] = -float(value.v), float(value.e)
                except KernelRefused as why:
                    out[h] = KernelRefused(f"its logits' first-order change: {why}")
    return {h: out.get(h, Num(values[h], errors[h])) for h in hyper}


def _curvature(probe: _Probe, fdot: Num) -> Num:
    """b = sum over held-out rows of w fdot^T H fdot, H = diag(p) - p p^T (w the held-out mean's weight)."""
    p = probe.p[probe.step:]
    weight = 1 / (p.shape[0] * p.shape[1])
    mean = (fdot * p).map(lambda x: x.sum(-1))
    return ((fdot * fdot * p).map(lambda x: x.sum(-1)) + -(mean * mean)).map(np.sum) * weight


# ----- sign atoms (`tp.atoms`) -----------------------------------------------------------------------------------------

@dataclass
class _Verdict:
    """A group's sign-atom verdict over the data law: why a or b is refused (None: not), ``correct``: b takes the
    readout correction per atom replica (`_correction`), ``pooled``: zeros cannot move it at leading order, ``sign``: in
    the sign regime (else nothing to check), and what the verdict rests on."""
    a: str | None = None
    b: str | None = None
    correct: bool = False
    pooled: bool = False
    sign: bool = False
    stated: tuple = ()


class _Atoms:
    """The run's sign-atom verdicts (`tp.atoms`): its `Atlas` built once, on the first group in the sign regime."""

    def __init__(self, limit: LimitModel, data: DataLaw, batch: int, seq_len: int):
        self.limit, self.data, self.batch, self.seq_len = limit, data, batch, seq_len
        self.atlas: Atlas | Undecided | None = None
        self.verdicts: dict[str, _Verdict] = {}

    def _atlas(self, probe: _Probe) -> Atlas:
        if self.atlas is None:
            uniform = frozenset((op.output.name, layer) for op, layer, block in probe.recursion.ran
                                if op.kind == "softmax" and _vanishes(probe.recursion.values[
                                    self.limit._key(op.inputs[0], layer, block)]))
            try:
                self.atlas = Atlas(self.limit, self.data, self.batch, self.seq_len, probe.p.shape[-1], uniform)
            except Undecided as e:
                self.atlas = e
        if isinstance(self.atlas, Undecided):
            raise self.atlas
        return self.atlas

    def verdict(self, h: str, gradient: Gradient, probe: _Probe) -> _Verdict:
        """Group ``h``'s verdict, from its first replica's gradient order (`LimitRule.kernel_atoms`)."""
        if h in self.verdicts:
            return self.verdicts[h]
        hyper = self.limit.hyper[h]
        regime = gradient.factors and hyper.transform.limit_rule().kernel_atoms(gradient, hyper, probe.fluctuation)
        self.verdicts[h] = _Verdict() if not regime else replace(self._judge(h, regime, probe), sign=True)
        return self.verdicts[h]

    def _judge(self, h: str, regime: str, probe: _Probe) -> _Verdict:
        stated = (EXACT_TIES, ATOMIC_INDEPENDENCE, FINITE_DATA_LAW, *((EPS_BELOW_REMAINDER,) if regime == "far" else ()))
        if not np.all(probe.p == 1 / probe.p.shape[-1]):
            why = "a sign step at a non-uniform r^0 prediction: its atoms are not decided"
            return _Verdict(why, why)
        try:
            role = Role.of(self.limit, h)
            if not role.readout and role.pooled:
                return _Verdict(pooled=True, stated=(*stated, MAXIMAL_UPDATE_STEP))
            kinds = self._atlas(probe).kinds(role)
        except Undecided as e:
            why = f"a sign step whose exact-zero atoms are not decided: {e}"
            return _Verdict(why, why)
        if kinds.limit_only:
            return _Verdict(kinds.limit_only, kinds.limit_only)
        if (kinds.readout or kinds.whole or kinds.partial) and negligible(self._atlas(probe).probability(role)):
            return _Verdict(stated=(*stated, NEGLIGIBLE_ATOMS))
        if regime == "boundary" and (kinds.readout or kinds.whole or kinds.partial):
            return _Verdict(b="eps of the atom remainder's size on a batch whose leading gradient cancels exactly (by "
                              "its order, P80 T11.1's third law; or by its coefficient at the base shape, between the "
                              "remainder's sign and the limit's 0, T10.4's error growing as 1 / eps*^2): not derived")
        if not role.readout:
            if kinds.partial:
                why = ("a hidden group's leading gradient cancels exactly on some coordinates of a positive-probability "
                       "batch (one-hot columns or kink strata): its mixed acceleration moves b, and a at even order "
                       "(round 2, P96), not derived")
                return _Verdict(why, why)
            if kinds.whole:
                return _Verdict(b="a hidden group's leading gradient cancels exactly on a positive-probability batch "
                                  "(a whole-group tie): its O(1) curvature term E[W^T H0 W] (P87) is not derived")
            return _Verdict(stated=stated)
        if kinds.spread:
            return _Verdict(b="the readout's leading gradient cancels exactly over two or more signature classes of a "
                              "positive-probability batch (or kink strata): E[W^T H0 W] over that environment is not "
                              "evaluated")
        return _Verdict(correct=kinds.readout, stated=stated)

    def check(self, h: str, gradient: Gradient, probe: _Probe, verdict: _Verdict) -> Num | None:
        """A replica's readout correction to b (None: none), refused where the law's exact zeros and the value
        numbering's atoms on its step batch disagree."""
        if verdict.pooled or not verdict.sign:
            return None
        hyper = self.limit.hyper[h]
        zeros = hyper.transform.limit_rule().kernel_zeros(gradient, hyper)
        if zeros is None:
            raise KernelRefused("a sign step whose gradient's law does not show its exact zeros")
        found = set(np.flatnonzero(zeros).tolist())
        atoms, classes = self._atlas(probe).batch_atoms(probe.tokens, probe.targets, Role.of(self.limit, h)) \
            if verdict.correct else (set(), 0)
        if found != atoms or atoms and classes != 1:
            raise KernelRefused(f"the leading gradient is zero on entries {sorted(found)}, the value numbering's atoms "
                                f"on the step batch are {sorted(atoms)} over {classes} classes: a cancellation it does "
                                "not explain")
        return _correction(probe, h, hyper, atoms) if atoms else None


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
    for k, l in itertools.product(atoms, atoms):
        h_kl = p[..., k] * (k == l) - p[..., k] * p[..., l]
        term = (tau[k] * tau[l] * Num.of(h_kl)).map(np.sum) * (1.0 if k == l else cross)
        total = term if total is None else total + term
    return total * (1 / (p.shape[0] * p.shape[1]))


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
    """One replica draw's row kernel of a group (see `row_kernels`)."""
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
                    if exp == 0:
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
                replicas: int = REPLICAS, seed: int = 0, groups=None) -> dict[str, RowKernels | Undetermined]:
    """Every stepped group's (of ``groups``, default all) row kernel at init: the class-free part of its exact a and b
    (`first_order_gains`, the same replica draws), or why it is undetermined. At the r^0 logits (0 under the readout
    checks below) class c's residual is r_c = 1/K - e_c. Per replica (`RowReplica`):

    - ``k`` (held-out rows x step rows, float64) and ``k_error``, an entrywise bound (`KERNEL_FIRST_ORDER_ERROR`): the
      group's tangent at held-out row a with step targets y is fdot_a = -lam sum_i q_i k_ai r_{y_i}, so
      a = lam sum_a v_a sum_i q_i k_ai r_{y_a}^T r_{y_i} and b = sum_a v_a fdot_a^T H0 fdot_a, H0 = I/K - 1 1^T/K^2
      (r_c^T r_d = [c = d] - 1/K, r_c^T H0 r_d = ([c = d] - 1/K) / K; for the readout's own step k_ai is its features'
      <h_a, h_i> / n coefficient);
    - ``lam`` the step's scalar factor (`LimitRule.kernel_scale`); ``q``, ``v`` the step and held-out rows' weights
      (the loss mean's);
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
    for replica, gains in _draws(model, limit, groups, batch, seq_len, data, seed, replicas, refused):
        scales = {h: limit.hyper[h].transform.limit_rule().kernel_scale(gradient, limit.hyper[h])
                  for h, (gradient, _) in gains.items()}
        refused.update({h: _NONLINEAR for h, scale in scales.items() if scale is None})
        normalisers = _normalisers(replica.recursion)
        positions = replica.p.shape[1]
        weight = np.full(batch * positions, 1 / (batch * positions))
        for h, k in _kernels(replica, {h: s for h, s in scales.items() if s is not None}).items():
            if isinstance(k, KernelRefused):
                refused[h] = str(k)
                continue
            found[h].append(RowReplica(k.v, k.e, float(scales[h][0]), weight, weight, _rows(batch, positions),
                                       _rows(batch, positions), normalisers))
    return {h: Undetermined(refused[h]) if h in refused else
            RowKernels(tuple(found[h]), (KAPPA_AT_INIT, KERNEL_FIRST_ORDER_ERROR, READOUT_CURVATURE_FREE))
            for h in groups}


# ----- the entry point -------------------------------------------------------------------------------------------------

def _setup(model, optimizer, betas, batch, seq_len, data, replicas, seed, groups) -> tuple[list, LimitModel | str]:
    """The stepped groups of ``groups`` (default all) and the model's `LimitModel`, or why the limit does not run it."""
    if replicas < 1:
        raise ValueError("at least one replica")
    probe(model.graph, model.shape.base, batch, seq_len, data, torch.Generator())   # its laws fit
    groups = [name for name, rule in model.rules.items()
              if rule.status is Status.STEPPED and (groups is None or name in groups)]
    why = unrun(model)
    if why:
        return groups, f"the limit does not run this model: {why}"
    try:
        return groups, LimitModel(model.graph, model.derivation, model.rules, optimizer, dict(model.shape.base),
                                  dict(model.shape.base_depth), dict(model.shape.ratios), base_lr=1.0,
                                  base_eps=DEFAULT_EPS, betas=betas, virtual=1, sample=1, seed=seed)
    except LimitUnsupported as e:
        return groups, f"the limit has no rule for this model: {e}"


def _draws(model, limit, groups, batch, seq_len, data, seed, replicas, refused: dict):
    """Each replica draw's (seeds ``seed`` onwards, `kappa.first_steps`' probe batches) `_Probe` and every live group's
    (`Gradient`, a); a group's first refusal lands in ``refused`` (every group's where the draw's is, ending them)."""
    for r in range(seed, seed + replicas):
        gen = torch.Generator().manual_seed(r)
        batches = [probe(model.graph, model.shape.base, batch, seq_len, data, gen) for _ in range(2)]
        try:
            replica = _replica(limit, batches, data)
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
        yield replica, gains


def first_order_gains(model, optimizer, *, betas: tuple[float, float], batch: int, seq_len: int, data: DataLaw,
                      replicas: int = REPLICAS, seed: int = 0, groups=None,
                      curvature: bool = False) -> dict[str, ExactGain | Undetermined]:
    """Every stepped group's (of ``groups``, default all) exact a of a `torch_model.GraphModel` rendered for
    ``optimizer``, over the replica draws of `kappa.first_steps` (seeds ``seed`` onwards, its probe batches), or why it
    is undetermined; with ``curvature`` also its exact b (`ExactGain.b`): refused where fdot is or where the loss input
    is not a readout's output. A sign step's exact-zero atoms over the data law (`_Atoms`): limit-only ties refuse a and
    b; a readout's single-class exact ties add their correction to b per atom replica; other atoms refuse b."""
    groups, limit = _setup(model, optimizer, betas, batch, seq_len, data, replicas, seed, groups)
    if isinstance(limit, str):
        return {h: Undetermined(limit) for h in groups}
    gains: dict[str, list] = {h: [] for h in groups}
    curvatures: dict[str, list] = {h: [] for h in groups}
    refused: dict[str, str] = {}
    premise = _readout(limit) if curvature else None
    flat = {h: premise for h in groups} if premise else {}       # why b is not determined (a may be)
    signs = _Atoms(limit, data, batch, seq_len)
    corrections: dict[str, Num | None] = {}
    for replica, live in _draws(model, limit, groups, batch, seq_len, data, seed, replicas, refused):
        for h, (gradient, gain) in list(live.items()):
            verdict = signs.verdict(h, gradient, replica)
            if verdict.a:
                refused[h] = verdict.a
                del live[h]
                continue
            gains[h].append(gain)
            if curvature and h not in flat:
                try:
                    if verdict.b:
                        raise KernelRefused(verdict.b)
                    corrections[h] = signs.check(h, gradient, replica, verdict)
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
        values = [float(v.v) for v in gains[h]]
        gain = ExactGain(float(np.mean(values)), tuple(values), float(np.mean([float(v.e) for v in gains[h]])),
                         (KAPPA_AT_INIT, KERNEL_FIRST_ORDER_ERROR, *signs.verdicts.get(h, _Verdict()).stated))
        if curvature and h in flat:
            gain = replace(gain, b=Undetermined(flat[h]))
        elif curvature:
            b = [float(v.v) for v in curvatures[h]]
            gain = replace(gain, b=float(np.mean(b)), b_per_replica=tuple(b),
                           b_error=float(np.mean([float(v.e) for v in curvatures[h]])),
                           stated=(*gain.stated, READOUT_CURVATURE_FREE))
        found[h] = gain
    return found
