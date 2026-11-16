"""The exact first-order gain a_h of each stepped group's first step at init in the Tensor Programs width limit, no
sampling (`docs/research/cross_arch_conversion.md` §2, *Exact a_h*): the estimand of `kappa.first_steps`' a, read off
the first forward and backward of the law recursion (`law.Recursion`) on the joint step + held-out probe batch.

At r^0 the logits are deterministic, so the loss gradient is; each group's gradient factors (`Gradient`) give a_h by its
transform's `LimitRule.kernel_gain`, at r^0 (below: the step does not move the logits; above: they grow).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
import math

import numpy as np
import torch

from .. import torch_ops
from ..assumptions import KAPPA_AT_INIT, KERNEL_FIRST_ORDER_ERROR, DataLaw, Stated
from ..errors import KernelRefused, LimitUnsupported
from ..parameterization import Status
from ..sde import Undetermined
from ..torch_optim import DEFAULT_EPS
from .kappa import REPLICAS, _NO_GRADIENT, _class_constant, _uniform_targets, probe, unrun
from .law import Law, Num, Recursion
from .program import LimitModel


@dataclass(frozen=True)
class ExactGain:
    """A group's exact a: the mean over replica draws of ``per_replica`` (each exact for its batches), ``error`` a bound
    on ``a``'s numerical error (first order: `KERNEL_FIRST_ORDER_ERROR`; for Adam's sign gain on two Gaussian factors
    an estimate that also carries its eps term's bound, `limits._sign`), ``stated`` what it rests on."""
    a: float
    per_replica: tuple[float, ...]
    error: float
    stated: tuple[Stated, ...]


def _replica(limit: LimitModel, batches, data: DataLaw) -> Recursion:
    """The recursion's forward on the step and held-out batches run as one (`kappa.probe`'s, step rows first), then its
    backward from each batch's mean cross-entropy at the r^0 logits; refused for logits that are random, growing or
    not read per position, or class-constant under uniform targets (`kappa._NO_GRADIENT`)."""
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
    seed = (p - np.eye(p.shape[-1])[targets.numpy()]) / (step * tokens.shape[1])
    recursion.backward({key: Law.constant(seed, law.axes)})
    return recursion


def _gain(recursion: Recursion, name: str, step: int) -> Num:
    """Group ``name``'s a at r^0 (its transform's `LimitRule.kernel_gain`); refused where its gradient or the rule is
    undetermined, where the step does not move the logits at leading order, or where it moves them above r^0 (with a
    zero coefficient there, its lower order is not derived)."""
    uses = recursion.records.get(name, [])
    why = next((u for u in uses if isinstance(u, KernelRefused)), None)
    if why is not None:
        raise KernelRefused(f"its gradient flows back through what the kernel refuses: {why}")
    h = recursion.limit.hyper[name]
    value, exp = (None, None) if not uses else _rule_gain(Gradient.of(recursion, uses, step), h)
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
    generic = replace(gradient, factors=[(f.generic() if f.underived else f, o) for f, o in gradient.factors])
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
    stacked), the product of its independent ``factors`` (a `Law` and the parameter axes it carries); ``held`` /
    ``step`` mark the held-out and step batches' rows."""
    recursion: Recursion
    held: np.ndarray
    step: np.ndarray
    factors: list

    @staticmethod
    def of(recursion: Recursion, uses: list, step: int) -> Gradient:
        """Every use's factors stacked; the uses below the leading order of the product dropped (refused where two
        leading uses split their order differently between factors)."""
        orders = [sum(f.exp for f, _ in u) if all(f.exp is not None for f, _ in u) else None for u in uses]
        top = max((o for o in orders if o is not None), default=None)
        live = [u for u, o in zip(uses, orders) if o is not None and o == top]
        if not live:
            return Gradient(recursion, np.zeros(0, bool), np.zeros(0, bool), [])
        if len({tuple(f.exp for f, _ in u) for u in live}) > 1:
            raise KernelRefused("its uses split the gradient's leading order differently between its factors")
        factors = [(Law.stack([u[k][0] for u in live]), live[0][k][1]) for k in range(len(live[0]))]
        law, over = factors[0]
        rows = [a for a in law.row_axes if a not in over]
        if any([a for a in f.row_axes if a not in o] != rows for f, o in factors):
            raise ValueError(f"gradient factors on different rows {[f.row_axes for f, _ in factors]}")
        sizes = [s for a, s in zip(law.row_axes, law.sizes) if a not in over]
        batch = np.indices(sizes)[rows.index("B")].reshape(-1)
        return Gradient(recursion, batch >= step, batch < step, factors)

    def gram(self, k: int) -> tuple[Num, Fraction]:
        """Factor k's (coefficient, exponent) of sum over its entries of f(r) f(r') over row pairs."""
        law, over = self.factors[k]
        return self.recursion.gram(law, law, over)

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
        g = law.gaussian
        return g.cov(g), self.recursion.limit.layout.base[law.grow.name]

    def kind(self, k: int) -> str | None:
        """"constant", "gaussian" or None (neither)."""
        law, _ = self.factors[k]
        return "constant" if law.constant_terms else "gaussian" if law.gaussian is not None else None

    def exp(self, k: int) -> Fraction:
        return self.factors[k][0].exp

    @property
    def dimension(self) -> int:
        """The rows the gradient sums over: the dimension of its per-entry law."""
        return int(self.held.sum() + self.step.sum())


# ----- the entry point -------------------------------------------------------------------------------------------------

def first_order_gains(model, optimizer, *, betas: tuple[float, float], batch: int, seq_len: int, data: DataLaw,
                      replicas: int = REPLICAS, seed: int = 0, groups=None) -> dict[str, ExactGain | Undetermined]:
    """Every stepped group's (of ``groups``, default all) exact a of a `torch_model.GraphModel` rendered for
    ``optimizer``, over the replica draws of `kappa.first_steps` (seeds ``seed`` onwards, its probe batches), or why it
    is undetermined."""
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
    refused: dict[str, str] = {}
    for r in range(seed, seed + replicas):
        gen = torch.Generator().manual_seed(r)
        batches = [probe(model.graph, model.shape.base, batch, seq_len, data, gen) for _ in range(2)]
        try:
            recursion = _replica(limit, batches, data)
        except KernelRefused as e:      # every group's
            refused.update({h: str(e) for h in groups if h not in refused})
            break
        for h in groups:
            if h in refused:
                continue
            try:
                gains[h].append(_gain(recursion, h, batch))
            except KernelRefused as e:
                refused[h] = str(e)
    found = {}
    for h in groups:
        if h in refused:
            found[h] = Undetermined(refused[h])
            continue
        values = [float(v.v) for v in gains[h]]
        found[h] = ExactGain(float(np.mean(values)), tuple(values), float(np.mean([float(v.e) for v in gains[h]])),
                             (KAPPA_AT_INIT, KERNEL_FIRST_ORDER_ERROR))
    return found
