"""The first step conditioned on its per-use latent (`step_constants`).

A normalisation whose statistic carries per-use factors (`Stat.gated`: gates weighing a fixed number of streams, copies
of a fixed-size value) does not concentrate, and its backward shares the factors' per-use draw (it carries 1 / G where
the factors' own backward carries A_j), so neither the at-mean reading nor the factors' law alone gives the step. The
factors are functions of the sources: fixed-size outputs of a parameter read from one growing input, Gaussian given
that input (`Stat.row`), so independent of everything upstream. Conditioned on their draw (the latent) the statistics
concentrate again: each composition sets the sources to one draw (`Stat.value`), executes the ops on values (their
`run`, Jacobians by autograd) and composes the rest by the rules; the gradient laws are mixed over the draws
(`mixed_law`), the K uses of a step reading independent draws.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Callable, Sequence

import numpy as np

from .along import INDEPENDENT, Along, of_second
from .assumptions import Stated
from .errors import FirstStepRefused
from .gaussian_quadrature import normal_stream
from .step_constants import GAUSSIAN_ROWS, SCALED_ROWS, Column, GradientLaw, Stat, StepContext, StepRule, gamma_root_var

LATENT_QUADRATURE = Stated(
    "latent first-step quadrature",
    "a normalisation's statistic carrying per-use factors is read conditioned on the fixed-size sources they are "
    "functions of (`latent`), each Gaussian given its input with the predicted moments (`GAUSSIAN_ROWS`; `SCALED_ROWS`: "
    "times its input row's chi^2 scale, a coordinate read by that source only, other reads of the input keeping their "
    "per-use law), independent of the other sources; factors kept positive by their ops (`Primitive.positive_values`) "
    "are read as keeping the conditioned statistic's inverse moments finite (not proved); the expectation over the "
    "latent is randomized quasi-Monte Carlo (`REPLICAS` scramblings of `POINTS` to `MAX_POINTS` scrambled-Sobol "
    "points), its error the standard error across the scramblings (`StepConstants.quadrature_error`, refused above "
    "`TOLERANCE`), not a deterministic bound; the K uses of a step read independent draws, their gradient laws mixed "
    "(`mixed_law`: the per-use energy's first two moments Gamma-matched as `expected_l1`; one-hot input columns at the "
    "draws' mean); use correlations are the conditional ones, and the covariance along fixed axes is not carried into "
    "the mixture (entrywise steps only)")
REPLICAS, POINTS, MAX_POINTS = 8, 32, 256     # scramblings, and the Sobol points of each, doubled up to the most
TOLERANCE = 0.03            # the largest relative standard error of a gain over the latent
NEGLIGIBLE = 1e-6           # a gain below this share of the total is judged against the total


@dataclass(frozen=True)
class Latent:
    """One draw of the latent: each source instance's offset into ``normals`` (standard normals, ``size`` coordinates)
    and that of its input's row scale (``scales``)."""
    sources: dict[int, int]
    scales: dict[int, int]
    size: int
    normals: np.ndarray

    @staticmethod
    def executes(op, xs: Sequence[Stat]) -> bool:
        """Whether ``op`` acts on values only: every input conditioned, no growing dims in or out."""
        return bool(xs) and all(x.value is not None for x in xs) and not any(
            d.size.powers for t in (*op.inputs, op.output) for d in t.dims)

    @staticmethod
    def admit(op, xs: Sequence[Stat]) -> None:
        """Refuse a value read by an op the rules compose (a per-use factor) unless its op makes it positive: a factor
        that can vanish or change sign lets a normalisation's conditioned statistic reach 0 on the latent, where its
        inverse moments may diverge (a read of copies by gates summing to 0)."""
        from .primitives import of
        from .primitives.base import UnsupportedFirstStepError
        for t, x in zip(op.inputs, xs):
            if x.value is not None and not of(t.producer).positive_values(t.producer):
                raise UnsupportedFirstStepError(op.kind, op, f"{t.name}: a per-use factor its op does not keep "
                                                "positive (`Primitive.positive_values`): a normalisation's statistic "
                                                "conditioned on the latent may reach 0, its inverse moments not bounded")

    def condition(self, iid: int, op, xs: Sequence[Stat], stat: Stat, sc: StepContext) -> Stat:
        """The source's statistics ``stat`` set to this draw: mean plus a root of its covariance times the normals, times
        its input row's scale for `SCALED_ROWS`."""
        from .primitives.base import UnsupportedFirstStepError
        if stat.along is None or stat.along.mean is None or stat.row not in (GAUSSIAN_ROWS, SCALED_ROWS):
            raise UnsupportedFirstStepError(op.kind, op, "a fixed-size source of per-use factors whose law given its "
                                            "input is not a derived Gaussian (`Stat.row`)")
        scale = 1.0
        if stat.row == SCALED_ROWS:     # its input row's mean square m ~ ms chi^2_k / k scales it
            from scipy import stats
            (t,) = [t for t in op.inputs if any(d.size.powers for d in t.dims)]
            k = sc.ctx.numel(t.dims)
            scale = math.sqrt(stats.chi2.ppf(stats.norm.cdf(self.normals[self.scales[iid]]), k) / k)
        size = sc.ctx.numel(op.output.dims)
        values, vectors = np.linalg.eigh(stat.along.fluctuation_cov(size))
        root = vectors * np.sqrt(np.clip(values, 0.0, None))
        offset = self.sources[iid]
        value = scale * stat.rms * (stat.along.mean + root @ self.normals[offset:offset + size])
        return valued(value, stat.positions, sc, op.output.dims)

    def executed(self, op, xs: Sequence[Stat], factor: float, sc: StepContext) -> tuple[StepRule, Stat]:
        """The op run on its inputs' values (``factor``: its executed output scale), its output a value and its
        backward the cotangent's covariance through the Jacobian, J^T S J, Gaussian given the latent."""
        import torch

        from .primitives import of
        from .primitives.base import UnsupportedFirstStepError
        ctx = sc.ctx
        w = None
        if op.param is not None:
            if not op.param.zero_init:
                raise UnsupportedFirstStepError(op.kind, op, "a parameter of nonzero init acting on the latent's "
                                                "values: a draw is shared by every use, not part of the per-use latent, "
                                                "and a constant init is not executed here")
            w = torch.zeros(tuple(ctx.size(d) for d in op.param.shape), dtype=torch.float64)
        shapes = [tuple(ctx.size(d) for d in t.dims) for t in op.inputs]
        values = [torch.tensor(x.value, dtype=torch.float64).reshape(1, 1, *s) for x, s in zip(xs, shapes)]

        def run(inputs):
            return factor * of(op).run(op, inputs, w, ctx).reshape(len(inputs[0]), -1)
        value = run(values)[0].numpy()
        jacobians = []
        for k in range(len(xs)):            # one batch row per output entry, a unit cotangent on each
            batched = [v.expand(len(value), *v.shape[1:]).clone().requires_grad_(i == k) for i, v in enumerate(values)]
            (grad,) = torch.autograd.grad(run(batched), batched[k], torch.eye(len(value), dtype=torch.float64))
            jacobians.append(grad.reshape(len(value), -1).numpy())
        rule = of(op).first_step(op, xs, None, sc) if op.param is not None else None     # its parameter's law

        def backward(g: Stat) -> tuple[Stat, ...]:
            if g.along is None:
                raise UnsupportedFirstStepError(op.kind, op, "a cotangent on the latent's values whose covariance over "
                                                "their entries is not derived")
            cotangent = Along(0.0, g.along.cov).second(len(value))
            if g.profile is not None:
                scale = np.sqrt(g.profile)
                cotangent = scale[:, None] * cotangent * scale[None, :]
            return tuple(_through(g, cotangent, j) for j in jacobians)
        return (StepRule(backward, gradient=None if rule is None else rule.gradient, structured=True),
                valued(value, xs[0].positions, sc, op.output.dims))


def _through(g: Stat, cotangent: np.ndarray, jacobian: np.ndarray) -> Stat:
    """``g`` (second moments ``cotangent`` over its entries, unit mean square) through a fixed Jacobian: J^T S J. Each
    entry's variance v_b is a scale on it, which E|.| and the kurtosis carry in place of the cotangent's own entries'
    spread u_a (as `Stat.abs` and `Stat.kurt` read a covariance's diagonal): E|.| by E sqrt(v) / E sqrt(u), the kurtosis
    by (E v^2 / (E v)^2) / E u^2."""
    cov = jacobian.T @ cotangent @ jacobian
    u, v = np.clip(np.diag(cotangent), 0.0, None), np.clip(np.diag(cov), 0.0, None)
    ms = float(v.mean())
    common = dict(profile=None, score_rows=None, key_uses=None)
    if ms <= 0.0:
        return replace(g, rms=0.0, abs_mean=0.0, along=INDEPENDENT, radial=1.0, **common)
    return replace(g, rms=g.rms * math.sqrt(ms), abs_mean=g.abs * float(np.sqrt(v).mean() / np.sqrt(u).mean()),
                   kurt=g.kurt * float((v * v).mean()) / ms ** 2 / float((u * u).mean()),
                   along=Along(0.0, cov / ms) if len(v) > 1 else INDEPENDENT,
                   radial=1.0 if g.radial == 1.0 else None, **common)


def valued(value: np.ndarray, positions: int | None, sc: StepContext, dims) -> Stat:
    """The statistics of a value (`Stat.value`): its entries' moments, the same at every use."""
    value = np.asarray(value, dtype=float).reshape(-1)
    ms = float(np.mean(value ** 2))
    _, along = of_second(np.outer(value, value), float(value.mean()))
    return Stat(math.sqrt(ms), 1.0, float(np.abs(value).mean()), float(np.mean(value ** 4)) / ms ** 2 if ms else 3.0,
                1.0, sc.constant_uses(positions), positions=positions, along=along, row=frozenset(dims), value=value)


def sources(instances, ctx) -> Latent:
    """The latent's sources and coordinates (`Latent`, its normals unset): fixed-size outputs of a parameter read from
    one input with growing dims, consumed by another op (the logits are not), each parameter use once; one row-scale
    coordinate per input they read."""
    consumed = {i for _, _, ins in instances for i in ins if i is not None}
    found, scales, inputs, keys, offset = {}, {}, {}, set(), 0
    for iid, (op, layer, ins) in enumerate(instances):
        growing = [(t, i) for t, i in zip(op.inputs, ins) if any(d.size.powers for d in t.dims)]
        if op.param is None or iid not in consumed or any(d.size.powers for d in op.output.dims) or not growing:
            continue
        if len(growing) > 1 or (op.param.name, layer) in keys:
            raise FirstStepRefused(f"{op.param.name}: a source of the per-use latent reading several growing inputs, "
                                   "or a parameter that is two sources")
        keys.add((op.param.name, layer))
        found[iid] = offset
        offset += ctx.numel(op.output.dims)
        source = growing[0][1] if growing[0][1] is not None else growing[0][0].name
        if source not in inputs:
            inputs[source] = offset
            offset += 1
        scales[iid] = inputs[source]
    return Latent(found, scales, offset, np.zeros(offset))


def conditioned(model, instances, compose: Callable, refused: Exception):
    """The composition conditioned on the latent, its laws mixed over every draw and each gain's relative standard
    error over the scramblings: (composition, laws, errors). ``compose(latent)``: one composition (`step_constants`)."""
    from .primitives.base import GatedStatistic, UnsupportedFirstStepError
    latent = sources(instances, model.ctx)
    if not latent.sources:
        raise refused
    streams = [normal_stream(latent.size, seed) for seed in range(REPLICAS)]
    replicas = [[] for _ in streams]
    points = POINTS
    while True:
        try:
            for replica, draw in zip(replicas, streams):
                replica += [compose(replace(latent, normals=z)) for z in draw(points - len(replica)).numpy()]
        except GatedStatistic as error:
            raise UnsupportedFirstStepError("norm", None, "per-use factors that are not functions of the latent's "
                                            f"fixed-size Gaussian sources ({error})") from error
        draws = [c for replica in replicas for c in replica]
        laws, errors = _quadrature(draws, replicas)
        if max(errors.values(), default=0.0) <= TOLERANCE or points >= MAX_POINTS:
            break
        points *= 2
    worst = max(errors, key=errors.get, default=None)
    if worst is not None and errors[worst] > TOLERANCE:
        raise FirstStepRefused(f"{worst[0]}: the latent quadrature's relative standard error {errors[worst]:.3g} at "
                               f"{REPLICAS} x {points} points exceeds {TOLERANCE}")
    first = draws[0]
    for c in draws:
        for assumption in c.sc.stated:
            first.sc.state(assumption)
    first.sc.state(LATENT_QUADRATURE)

    def mean(f) -> float:
        return float(np.mean([f(c) for c in draws]))

    def entry_mean(key, field):     # a draw without a gradient for the use: no Jacobian, the others' readings
        held = [getattr(c.entries[key], field) for c in draws if key in c.entries]
        return float(np.sum(held)) / len(draws) if field == "jacobian" else float(np.mean(held))
    entries = {key: replace(entry, law=laws[key], **{f: entry_mean(key, f) for f in ("jacobian", "share",
                                                                                     "logit_moment")})
               for key, entry in _entries(draws).items()}
    forward = {name: [mixed_stat([c.forward[name][i] for c in draws]) for i in range(len(stats))]
               for name, stats in first.forward.items()}
    backward = {name: [mean(lambda c, n=name, i=i: c.backward[n][i]) for i in range(len(values))]
                for name, values in first.backward.items()}
    composed = replace(first, forward=forward, backward=backward, entries=entries, loss_ms=mean(lambda c: c.loss_ms))
    return composed, laws, errors


def _entries(draws) -> dict:
    """Each parameter use's entry at the first draw with a gradient for it."""
    entries = {}
    for c in draws:
        for key, entry in c.entries.items():
            entries.setdefault(key, entry)
    return entries


def _law(c, key, entries) -> GradientLaw:
    """The use's law at draw ``c``; where its gradient vanishes there, its law with a zero signal."""
    held = c.entries.get(key)
    template = entries[key].law
    return held.law if held is not None else replace(template, delta=replace(template.delta, rms=0.0, abs_mean=0.0))


def _quadrature(draws, replicas) -> tuple[dict, dict]:
    """Each parameter use's law mixed over every draw, and its gain's relative standard error over the scramblings
    (against the total gain for a gain below `NEGLIGIBLE` of it)."""
    entries = _entries(draws)
    laws = {key: mixed_law([_law(c, key, entries) for c in draws]) for key in entries}

    def gain(key, mixed):
        return entries[key].response(mixed, draws[0].sc)[0].gain
    pooled = {key: gain(key, mixed) for key, mixed in laws.items()}
    total = sum(abs(g) for g in pooled.values())
    errors = {}
    for key in laws:
        gains = [gain(key, mixed_law([_law(c, key, entries) for c in replica])) for replica in replicas]
        scale = max(abs(pooled[key]), NEGLIGIBLE * total)
        errors[key] = float(np.std(gains, ddof=1)) / math.sqrt(len(replicas)) / scale if scale > 0 else 0.0
    return laws, errors


def mixed_law(laws: Sequence[GradientLaw]) -> GradientLaw:
    """One gradient law of K uses whose latent draws are independent, from its law at each draw: E ||G||_F^2 their
    mean; a dense or constant input's per-use energy w = delta^2 x^2 keeps its first two moments over the draws
    (`expected_l1`'s Gamma match: delta = s g, E w^2 = E s^4 E x^4); one use, or a one-hot input's columns, the draws'
    mean of E|G|. The covariance along fixed axes is kept where every draw has the same."""
    first = laws[0]
    if any((law.rows, law.multiplier, law.uses, law.matrix, law.dense, law.stored_std,
            tuple(c.count for c in law.columns)) != (first.rows, first.multiplier, first.uses, first.matrix, first.dense,
                                                     first.stored_std, tuple(c.count for c in first.columns))
           or not _same(law.delta.profile, first.delta.profile) for law in laws):
        raise FirstStepRefused("gradient laws over the latent's draws of different structure or signal profile")

    def mean(f) -> float:
        return float(np.mean([f(law) for law in laws]))
    deltas, xs = [law.delta for law in laws], [law.x for law in laws]
    signal_ms = mean(lambda law: law.delta.rms ** 2)
    x = None
    if first.x is not None:
        x_ms = mean(lambda law: law.x.rms ** 2)
        x = replace(first.x, rms=math.sqrt(x_ms), abs_mean=mean(lambda law: law.x.abs),
                    kurt=mean(lambda law: law.x.rms ** 4 * law.x.kurt) / x_ms ** 2 if x_ms else 3.0,
                    along=_common(xs))
    if x is not None and first.uses > 1:
        e1 = mean(lambda law: law.delta.rms ** 2 * law.x.rms ** 2)
        e2 = mean(lambda law: law.delta.rms ** 4 * law.x.rms ** 4 * law.delta.kurt * law.x.kurt) / 3.0
        rms = math.sqrt(e1 / x.rms ** 2) if x.rms else 0.0
        delta = replace(first.delta, rms=rms, abs_mean=mean(lambda law: law.delta.abs * law.x.rms) / x.rms,
                        kurt=3.0 * e2 / e1 ** 2 / x.kurt if e1 else 3.0, along=_common(deltas))
        root = math.sqrt(e1) * gamma_root_var(first.uses, max(e2 / e1 ** 2 - 1.0, 0.0)) / rms if rms else 0.0
        roots = [root] * len(first.columns)
    else:
        rms = math.sqrt(signal_ms)
        abs_mean = mean(lambda law: law.delta.abs)
        delta = replace(first.delta, rms=rms, abs_mean=abs_mean,
                        kurt=mean(lambda law: law.delta.rms ** 4 * law.delta.kurt) / signal_ms ** 2 if rms else 3.0,
                        along=_common(deltas))
        if x is None:
            roots = [mean(lambda law, c=c: law.delta.rms * law.columns[c].root) / rms if rms else 0.0
                     for c in range(len(first.columns))]
        else:
            roots = [mean(lambda law, c=c: law.delta.abs * law.columns[c].root) / abs_mean if abs_mean else 0.0
                     for c in range(len(first.columns))]
    columns = tuple(Column(col.count, mean(lambda law, c=c: law.delta.rms ** 2 * law.columns[c].energy) / rms ** 2
                           if rms else 0.0, root, mean(lambda law, c=c: law.columns[c].active))
                    for c, (col, root) in enumerate(zip(first.columns, roots)))
    population = mean(lambda law: law.mean)
    spread = mean(lambda law: law.mean_sd ** 2 + law.mean ** 2) - population ** 2
    return replace(first, columns=columns, delta=delta, x=x, mean=population, mean_sd=math.sqrt(max(spread, 0.0)),
                   corr=mean(lambda law: law.corr))


def _same(a, b) -> bool:
    return (a is None) == (b is None) and (a is None or np.array_equal(a, b))


def _common(stats: Sequence[Stat]) -> Along | None:
    """The stats' shared `Stat.along`; None where the draws' differ."""
    first = stats[0].along
    if first is None or any(s.along is None or s.along.mean != first.mean or not _same(s.along.cov, first.cov)
                            for s in stats):
        return None
    return first


def mixed_stat(stats: Sequence[Stat]) -> Stat:
    """A tensor's statistics over the latent's draws: its mean square, mean absolute value, fourth moment and second
    moments along fixed axes averaged (the latter where every draw derives them)."""
    first = stats[0]
    ms = float(np.mean([s.rms ** 2 for s in stats]))
    if ms == 0.0:
        return replace(first, value=None)
    along = None
    if all(s.along is not None and s.along.mean is not None for s in stats):
        size = max(1 if s.along.cov is None else len(s.along.cov) for s in stats)
        second = np.mean([s.rms ** 2 * s.along.second(size) for s in stats], axis=0)
        along = of_second(second, float(np.mean([s.rms * s.along.mean for s in stats])))[1]
    return replace(first, rms=math.sqrt(ms), abs_mean=float(np.mean([s.abs for s in stats])),
                   kurt=float(np.mean([s.rms ** 4 * s.kurt for s in stats])) / ms ** 2, along=along, value=None)
