"""The exact first-order gain a_h of each stepped group's first step at init in the Tensor Programs width limit, no
sampling (`docs/research/cross_arch_conversion.md` §2, *Exact a_h*): the estimand of `kappa.first_steps`' a, read off
the first forward and backward of the law recursion (`law.Recursion`) on the joint step + held-out probe batch; and its
second-order coefficient b_h (*Exact b_h*).

At r^0 the logits are deterministic, so the loss gradient is; each group's gradient factors (`Gradient`) give a_h by its
transform's `LimitRule.kernel_gain`, at r^0 (below: the step does not move the logits; above: they grow). The same
contraction with a class's one-hot as the held-out rows' seed gives the logits' first-order change fdot along the step,
and b = sum_h w_h fdot(h)^T H(h) fdot(h), H the cross-entropy Hessian at the r^0 logits: derived under stated
assumptions, with no width rate (`EXACT_B_NO_RATE`).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from fractions import Fraction
import math

import numpy as np
import torch

from .. import torch_ops
from ..assumptions import (BP_LIKE_READOUT, EXACT_B_NO_RATE, KAPPA_AT_INIT, KERNEL_FIRST_ORDER_ERROR,
                           SIGN_ANTI_CONCENTRATION, TANGENT_UNIFORM_INTEGRABILITY, DataLaw, Stated)
from ..errors import KernelRefused, LimitUnsupported
from ..parameterization import Status
from ..primitives.linear import executes_plain_linear
from ..sde import Undetermined
from ..torch_optim import DEFAULT_EPS
from .kappa import REPLICAS, _NO_GRADIENT, _class_constant, _uniform_targets, probe, unrun
from .law import Law, Num, Recursion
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
    element, position, class)."""
    recursion: Recursion
    key: tuple
    axes: tuple
    p: np.ndarray
    residual: np.ndarray
    step: int

    def backward(self, held: np.ndarray) -> dict[str, list]:
        """The parameters' gradient factors (`Recursion.backward`) from the step rows' residual seed, which defines the
        step, and the held-out rows' seed ``held``."""
        seed = np.concatenate((self.residual[:self.step], held))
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
    return _Probe(recursion, key, law.axes, p, residual, step)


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
        raise KernelRefused("its first step does not move the logits at leading order (a -> 0 in the limit)")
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

    def at(self, element: int) -> Gradient:
        """The held-out rows restricted to batch element ``element``'s (a, linear in them, is the sum over these)."""
        return replace(self, held=self.held & (self.batch == element))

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


def _tangents(probe: _Probe, hyper: dict) -> dict[str, Num | KernelRefused]:
    """Each group's (``hyper``: name -> `Hyper`) fdot: the first-order change of each held-out row's logits along its
    step at r^0, (held-out batch element, position, class). One backward per (position, class) seeds that class's
    one-hot at that position of every held-out element; batch elements never mix, so a's contraction restricted to one
    element's held-out rows (`Gradient.at`) is minus its fdot (a = lr <G_H, psi(G_S)>, fdot = -lr <J, psi(G_S)>).
    Below r^0: 0; above: refused (the logits grow)."""
    held = probe.p[probe.step:]
    elements, positions, classes = held.shape
    values = {h: np.zeros(held.shape) for h in hyper}
    errors = {h: np.zeros(held.shape) for h in hyper}
    out: dict[str, Num | KernelRefused] = {}
    for j in range(positions):
        for k in range(classes):
            seed = np.zeros(held.shape)
            seed[:, j, k] = 1.0
            records = probe.backward(seed)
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


# ----- the entry point -------------------------------------------------------------------------------------------------

def first_order_gains(model, optimizer, *, betas: tuple[float, float], batch: int, seq_len: int, data: DataLaw,
                      replicas: int = REPLICAS, seed: int = 0, groups=None,
                      curvature: bool = False) -> dict[str, ExactGain | Undetermined]:
    """Every stepped group's (of ``groups``, default all) exact a of a `torch_model.GraphModel` rendered for
    ``optimizer``, over the replica draws of `kappa.first_steps` (seeds ``seed`` onwards, its probe batches), or why it
    is undetermined; with ``curvature`` also its exact b (`ExactGain.b`), stated without a width rate
    (`EXACT_B_NO_RATE` and its premises, a sign group's anti-concentration among them): refused where fdot is, where
    the update jumps on the gradient's zero set (`LimitRule.kernel_jump`) or where the loss input is not a readout's
    output."""
    if replicas < 1:
        raise ValueError("at least one replica")
    probe(model.graph, model.shape.base, batch, seq_len, data, torch.Generator())   # its laws fit
    groups = [name for name, rule in model.rules.items()
              if rule.status is Status.STEPPED and (groups is None or name in groups)]
    why = unrun(model)
    if why:
        return {h: Undetermined(f"the limit does not run this model: {why}") for h in groups}
    try:
        limit = LimitModel(model.graph, model.derivation, model.rules, optimizer, dict(model.shape.base),
                           dict(model.shape.base_depth), dict(model.shape.ratios), base_lr=1.0, base_eps=DEFAULT_EPS,
                           betas=betas, virtual=1, sample=1, seed=seed)
    except LimitUnsupported as e:
        return {h: Undetermined(f"the limit has no rule for this model: {e}") for h in groups}
    gains: dict[str, list] = {h: [] for h in groups}
    curvatures: dict[str, list] = {h: [] for h in groups}
    refused: dict[str, str] = {}
    flat: dict[str, str] = {}       # why b is not determined (a may be)
    sign: set[str] = set()          # sign groups (`SIGN_ANTI_CONCENTRATION`)
    for r in range(seed, seed + replicas):
        gen = torch.Generator().manual_seed(r)
        batches = [probe(model.graph, model.shape.base, batch, seq_len, data, gen) for _ in range(2)]
        try:
            replica = _replica(limit, batches, data)
        except KernelRefused as e:      # every group's
            refused.update({h: str(e) for h in groups if h not in refused})
            break
        if curvature and r == seed:
            premise = _readout(limit)
            flat.update({h: premise for h in groups if premise})
        records = replica.backward(replica.residual[replica.step:])
        for h in groups:
            if h in refused:
                continue
            try:
                gradient = _gradient(replica.recursion, records, h, batch)
                gains[h].append(_gain(gradient, limit.hyper[h]))
            except KernelRefused as e:
                refused[h] = str(e)
                continue
            rule = limit.hyper[h].transform.limit_rule()
            jump = curvature and h not in flat and rule.kernel_jump(gradient, limit.hyper[h])
            if jump:
                flat[h] = jump
            if rule.undamped_sign(limit.hyper[h], sum(f.exp for f, _ in gradient.factors)):
                sign.add(h)
        if not curvature:
            continue
        for h, fdot in _tangents(replica, {h: limit.hyper[h] for h in groups
                                           if h not in refused and h not in flat}).items():
            if isinstance(fdot, KernelRefused):
                flat[h] = str(fdot)
            else:
                curvatures[h].append(_curvature(replica, fdot))
    found = {}
    for h in groups:
        if h in refused:
            found[h] = Undetermined(refused[h])
            continue
        values = [float(v.v) for v in gains[h]]
        gain = ExactGain(float(np.mean(values)), tuple(values), float(np.mean([float(v.e) for v in gains[h]])),
                         (KAPPA_AT_INIT, KERNEL_FIRST_ORDER_ERROR))
        if curvature and h in flat:
            gain = replace(gain, b=Undetermined(flat[h]))
        elif curvature:
            b = [float(v.v) for v in curvatures[h]]
            gain = replace(gain, b=float(np.mean(b)), b_per_replica=tuple(b),
                           b_error=float(np.mean([float(v.e) for v in curvatures[h]])),
                           stated=(*gain.stated, EXACT_B_NO_RATE, BP_LIKE_READOUT, TANGENT_UNIFORM_INTEGRABILITY,
                                   *((SIGN_ANTI_CONCENTRATION,) if h in sign else ())))
        found[h] = gain
    return found
