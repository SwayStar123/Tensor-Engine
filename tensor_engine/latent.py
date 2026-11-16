"""The first step conditioned on its per-use latent (`step_constants`).

A normalisation whose statistic carries per-use factors (`Stat.gated`: gates weighing a fixed number of streams, copies
of a fixed-size value) does not concentrate, and its backward shares the factors' per-use draw (it carries 1 / G where
the factors' own backward carries A_j), so neither the at-mean reading nor the factors' law alone gives the step. The
factors are functions of the sources: fixed-size outputs of a parameter read from one growing input, Gaussian given
that input (`Stat.row`). Across uses a source is a part every use shares (the weight draw applied to the input's
shared component, its fraction the input's use correlation) plus an independent per-use part. Conditioned on one draw
the statistics concentrate again: each composition sets the sources to it (`Stat.value`), executes the ops on values
(their `run`, Jacobians by autograd) and composes the rest by the rules. Draws come in groups of `GROUP` sharing the
common part: a step's K uses read independent per-use draws given it, so each gain is integrated over the per-use draws
within a group and over the groups (`mixed_law`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Callable, Sequence

import numpy as np
from scipy.special import gammaln

from .along import INDEPENDENT, Along, of_second
from .assumptions import Stated
from .errors import FirstStepRefused
from .gaussian_quadrature import normal_stream
from .step_constants import (GAUSSIAN_ROWS, SCALED_ROWS, Column, GradientLaw, Stat, StepContext, StepRule,
                             _unit_diagonal)
from .use_kernels import Uses

LATENT_QUADRATURE = Stated(
    "latent first-step quadrature",
    "per-use factors are read conditioned on their Gaussian sources (`latent`): randomized QMC over groups of per-use "
    "draws sharing a common draw, its error one standard error of the scramblings' gains taken as the pooled gain's "
    "(refused above `TOLERANCE`; a 95% interval is 2.36 of it), not a bound; factors whose entries are one-signed and "
    "nonvanishing with at most exponential decay toward 0 (`Primitive.noncancelling`) keep the conditioned statistic's "
    "inverse moments finite (not proved); a source's shared part is its input's across-sequence use correlation, the "
    "within-sequence excess read per use; given the common draw the uses' energies are Gamma-matched and one-hot "
    "columns read at the draws' mean, neither error bounded")
REPLICAS, POINTS, MAX_POINTS = 8, 8, 64      # scramblings, and the groups of each, doubled up to the most
GROUP = 8                   # per-use draws given one common draw
TOLERANCE = 0.03            # the largest relative standard error (one SE) of a gain over the latent
NEGLIGIBLE = 1e-6           # a gain below this share of the total is judged against the total


@dataclass(frozen=True)
class Latent:
    """One draw of the latent: each source instance's offset into ``normals`` (its per-use part) and ``common`` (its
    part every use shares), and each input row's offset of its chi^2 scale in ``normals`` (``scales``; None: a probe
    recording which rows need one in ``wanted``)."""
    sources: dict[int, int]
    size: int
    scales: dict | None
    normals: np.ndarray
    common: np.ndarray
    wanted: set = field(default_factory=set, compare=False)

    @staticmethod
    def executes(op, xs: Sequence[Stat]) -> bool:
        """Whether ``op`` acts on values only: every input conditioned, no growing dims in or out."""
        return bool(xs) and all(x.value is not None for x in xs) and not any(
            d.size.powers for t in (*op.inputs, op.output) for d in t.dims)

    @staticmethod
    def admit(op, xs: Sequence[Stat]) -> None:
        """Refuse a value read by an op the rules compose (a per-use factor) unless its op's entries cannot cancel
        (`Primitive.noncancelling`): a factor that can vanish or change sign lets a normalisation's conditioned
        statistic reach 0, where its inverse moments may diverge (a read of copies by gates summing to 0)."""
        from .primitives import of
        from .primitives.base import UnsupportedFirstStepError
        for t, x in zip(op.inputs, xs):
            if x.value is not None and not of(t.producer).noncancelling(t.producer):
                raise UnsupportedFirstStepError(op.kind, op, f"{t.name}: a per-use factor that can vanish or change "
                                                "sign (`Primitive.noncancelling`): a normalisation's statistic "
                                                "conditioned on it may reach 0")

    def condition(self, iid: int, op, xs: Sequence[Stat], stat: Stat, sc: StepContext, origin) -> Stat:
        """The source's statistics ``stat`` set to this draw: mean plus a root of its covariance times the shared and
        per-use normals (weighted by its input's across-sequence use correlation and its complement), times its input
        row's chi^2 scale for `SCALED_ROWS` (``origin``: that row)."""
        from .primitives.base import UnsupportedFirstStepError
        if stat.along is None or stat.along.mean is None or stat.row not in (GAUSSIAN_ROWS, SCALED_ROWS):
            raise UnsupportedFirstStepError(op.kind, op, "a fixed-size source of per-use factors whose law given its "
                                            "input is not a derived Gaussian (`Stat.row`)")
        ((t, x),) = [(t, x) for t, x in zip(op.inputs, xs) if any(d.size.powers for d in t.dims)]
        scale = 1.0
        if stat.row == SCALED_ROWS and self.scales is None:
            self.wanted.add(origin)
        elif stat.row == SCALED_ROWS:   # its input row's mean square m ~ ms chi^2_k / k scales it
            from scipy import stats
            k = sc.ctx.numel(t.dims)
            scale = math.sqrt(stats.chi2.ppf(stats.norm.cdf(self.normals[self.scales[origin]]), k) / k)
        # the across-sequence correlation is the part every use shares; the within-sequence excess is read per use
        shared = x.rho if x.rho_across is None else x.rho_across
        if not -1e-12 <= shared <= 1.0 + 1e-12:
            raise UnsupportedFirstStepError(op.kind, op, f"a source whose input's use correlation {shared:.3g} across "
                                            "sequences is no shared part (negative or above 1)")
        shared = min(max(shared, 0.0), 1.0)
        size = sc.ctx.numel(op.output.dims)
        offset = self.sources[iid]
        normals = (math.sqrt(shared) * self.common[offset:offset + size]
                   + math.sqrt(1.0 - shared) * self.normals[offset:offset + size])
        values, vectors = np.linalg.eigh(stat.along.fluctuation_cov(size))
        root = vectors * np.sqrt(np.clip(values, 0.0, None))
        return valued(scale * stat.rms * (stat.along.mean + root @ normals), stat, sc, op.output.dims)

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
                                                "values: a draw is shared by every use, a constant init not executed")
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
            if g.along is None or g.along.mean != 0.0:
                raise UnsupportedFirstStepError(op.kind, op, "a cotangent on the latent's values whose covariance over "
                                                "their entries is not derived, or of nonzero mean")
            cotangent = g.along.second(len(value))
            if g.profile is not None:
                scale = np.sqrt(g.profile)
                cotangent = scale[:, None] * cotangent * scale[None, :]
            return tuple(_through(g, cotangent, j) for j in jacobians)
        return (StepRule(backward, gradient=None if rule is None else rule.gradient, structured=True),
                valued(value, xs[0], sc, op.output.dims))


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


def valued(value: np.ndarray, like: Stat, sc: StepContext, dims) -> Stat:
    """The statistics of a value (`Stat.value`): its entries' moments; across uses its fluctuation about their mean
    correlated as ``like``, the source it is computed from (two uses hold draws of the latent correlated by its shared
    part), so its raw correlation is m^2 + (1 - m^2) rho for its mean ratio m."""
    value = np.asarray(value, dtype=float).reshape(-1)
    ms = float(np.mean(value ** 2))
    _, along = of_second(np.outer(value, value), float(value.mean()))
    square = along.mean ** 2

    def raw(u):
        return square + (1.0 - square) * u
    uses = None if like.uses is None else Uses(_unit_diagonal(raw(like.uses.within)), raw(like.uses.across_matrix))
    across = None if like.rho_across is None else raw(like.rho_across)
    return Stat(math.sqrt(ms), raw(like.rho), float(np.abs(value).mean()),
                float(np.mean(value ** 4)) / ms ** 2 if ms else 3.0, across, uses, positions=like.positions,
                along=along, row=frozenset(dims), value=value)


def row_origin(i, instances, stats, ctx):
    """The instance whose output row the input instance ``i`` (None: a graph input, ``t``) carries unchanged: up through
    single-input ops of equal size whose input and output rows are both `GAUSSIAN_ROWS` (a reshape of one row)."""
    while True:
        op, _, ins = instances[i]
        if not (len(ins) == 1 and ins[0] is not None and stats[i].row == GAUSSIAN_ROWS
                and stats[ins[0]].row == GAUSSIAN_ROWS and ctx.numel(op.output.dims) == ctx.numel(op.inputs[0].dims)):
            return i
        i = ins[0]


def sources(instances, ctx) -> Latent:
    """The latent's sources (`Latent`, a probe without row scales): fixed-size outputs of a parameter read from one
    input with growing dims, consumed by another op (the logits are not), each parameter use once."""
    consumed = {i for _, _, ins in instances for i in ins if i is not None}
    found, keys, offset = {}, set(), 0
    for iid, (op, layer, ins) in enumerate(instances):
        growing = [t for t in op.inputs if any(d.size.powers for d in t.dims)]
        if op.param is None or iid not in consumed or any(d.size.powers for d in op.output.dims) or not growing:
            continue
        if len(growing) > 1 or (op.param.name, layer) in keys:
            raise FirstStepRefused(f"{op.param.name}: a source of the per-use latent reading several growing inputs, "
                                   "or a parameter that is two sources")
        keys.add((op.param.name, layer))
        found[iid] = offset
        offset += ctx.numel(op.output.dims)
    return Latent(found, offset, None, np.zeros(offset), np.zeros(offset))


def conditioned(model, instances, compose: Callable, refused: Exception):
    """The composition conditioned on the latent, its laws mixed over every draw and each gain's relative standard
    error over the scramblings: (composition, laws, errors). ``compose(latent)``: one composition (`step_constants`)."""
    import torch

    from .primitives.base import GatedStatistic, UnsupportedFirstStepError
    probe = sources(instances, model.ctx)
    if not probe.sources:
        raise refused
    threads = torch.get_num_threads()
    torch.set_num_threads(1)                # the executed ops are tiny: a thread pool only adds its overhead
    try:
        try:
            first = compose(probe)
        except GatedStatistic as error:
            raise UnsupportedFirstStepError("norm", None, "per-use factors that are not functions of the latent's "
                                            f"fixed-size Gaussian sources ({error})") from error
        for key, entry in first.entries.items():
            if not entry.transform.entrywise:
                raise FirstStepRefused(f"{key[0]}: a step that is not entrywise ({entry.transform.name}) on a gradient "
                                       "law mixed over the latent's draws (its covariance along fixed axes not "
                                       "carried)")
        scales = {origin: probe.size + k for k, origin in enumerate(sorted(probe.wanted, key=str))}
        latent = replace(probe, scales=scales)
        common, own = probe.size, probe.size + len(scales)
        streams = [normal_stream(common + GROUP * own, seed) for seed in range(REPLICAS)]
        replicas = [[] for _ in streams]
        points = POINTS
        while True:
            for replica, draw in zip(replicas, streams):
                for z in draw(points - len(replica) // GROUP).numpy():   # a group sharing the common part
                    replica += [compose(replace(latent, common=z[:common], normals=z[common + k * own:][:own]))
                                for k in range(GROUP)]
            draws = [c for replica in replicas for c in replica]
            laws, errors = _quadrature(draws, replicas)
            if max(errors.values(), default=0.0) <= TOLERANCE or points >= MAX_POINTS:
                break
            points *= 2
    finally:
        torch.set_num_threads(threads)
    worst = max(errors, key=errors.get, default=None)
    if worst is not None and errors[worst] > TOLERANCE:
        raise FirstStepRefused(f"{worst[0]}: the latent quadrature's relative standard error {errors[worst]:.3g} at "
                               f"{REPLICAS} x {points} draw groups exceeds {TOLERANCE}")
    first = draws[0]
    for c in draws:
        for assumption in c.sc.stated:
            first.sc.state(assumption)
    first.sc.state(LATENT_QUADRATURE)

    def mean(f) -> float:
        return float(np.mean([f(c) for c in draws]))

    def entry_mean(key, name):      # a draw without a gradient for the use: no Jacobian, the others' readings
        held = [getattr(c.entries[key], name) for c in draws if key in c.entries]
        return float(np.sum(held)) / len(draws) if name == "jacobian" else float(np.mean(held))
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
    if not all(math.isfinite(g) for g in pooled.values()):
        raise FirstStepRefused(f"a gain over the latent's draws is not finite: {pooled}")
    total = sum(abs(g) for g in pooled.values())
    errors = {}
    for key in laws:
        gains = [gain(key, mixed_law([_law(c, key, entries) for c in replica])) for replica in replicas]
        scale = max(abs(pooled[key]), NEGLIGIBLE * total)
        errors[key] = float(np.std(gains, ddof=1)) / math.sqrt(len(replicas)) / scale if scale > 0 else 0.0
    return laws, errors


def mixed_law(laws: Sequence[GradientLaw]) -> GradientLaw:
    """One gradient law of K uses from its law at each draw, the draws in groups of `GROUP` sharing the latent's common
    part c: E ||G||_F^2 their mean, the uses' coherent excess weighted by E_c E[s|c]^2 / E s^2 of the per-use amplitude
    s (`GradientLaw.coherent`); a dense or constant input's E|G_ij| = sqrt(2/pi) E_c E[sqrt(S) | c], S the variance of
    its K terms given the forward values (`GradientLaw.root`), per row: given c the uses' energies w = delta^2 x^2 are
    i.i.d. (Gamma-matched, `gamma_root_var`), their coherent excess at E[s|c]^2, the groups' estimates jackknifed over
    their draws; one use, or a one-hot input's columns, the draws' mean of E|G|. The covariance along fixed axes is
    kept where every draw has the same."""
    first = laws[0]
    if len(laws) % GROUP or any((law.rows, law.multiplier, law.uses, law.matrix, law.dense, law.stored_std,
                                 tuple(c.count for c in law.columns))
                                != (first.rows, first.multiplier, first.uses, first.matrix, first.dense,
                                    first.stored_std, tuple(c.count for c in first.columns))
                                or not _same(law.delta.profile, first.delta.profile) for law in laws):
        raise FirstStepRefused("gradient laws over the latent's draw groups of different structure or signal profile")

    def mean(f) -> float:
        return float(np.mean([f(law) for law in laws]))
    deltas, xs = [law.delta for law in laws], [law.x for law in laws]
    signal_ms = mean(lambda law: law.delta.rms ** 2)
    x, root, coherent = None, None, 1.0
    if first.x is not None:
        x_ms = mean(lambda law: law.x.rms ** 2)
        x = replace(first.x, rms=math.sqrt(x_ms), abs_mean=mean(lambda law: law.x.abs),
                    kurt=mean(lambda law: law.x.rms ** 4 * law.x.kurt) / x_ms ** 2 if x_ms else 3.0,
                    along=_common(xs))
    if x is not None and first.uses > 1:
        spread = [_rows(law) for law in laws]
        rows = np.array([np.broadcast_to(r, max(map(len, spread))) for r in spread])
        energy = np.array([law.delta.rms ** 2 * law.x.rms ** 2 for law in laws])[:, None] * rows   # draws x rows
        # a row's w^2 over w's square: the input's kurtosis times the signal's beyond its rows' spread (Gaussian: 1)
        fourth = energy ** 2 * np.array([law.x.kurt * law.delta.kurt / 3.0 / np.mean(r ** 2)
                                         for law, r in zip(laws, rows)])[:, None]
        e1 = float(energy.mean())
        rms = math.sqrt(e1 / x.rms ** 2) if x.rms else 0.0
        if e1:          # in units of the mean energy (a vanishing one would underflow its square)
            energy, fourth = energy / e1, fourth / e1 / e1
            groups = energy.reshape(-1, GROUP, energy.shape[1]), fourth.reshape(-1, GROUP, energy.shape[1])
            root = float(np.mean([_jackknife(e, f, first) for e, f in zip(*groups)]))
            coherent = float(np.mean([_amplitude_square(e) for e in groups[0]]))
        delta = replace(first.delta, rms=rms, abs_mean=mean(lambda law: law.delta.abs * law.x.rms) / x.rms,
                        kurt=3.0 * float(fourth.mean()) / x.kurt if e1 else 3.0, along=_common(deltas))
        roots = [math.sqrt(e1) * (root or 0.0) / rms if rms else 0.0] * len(first.columns)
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
                           if rms else 0.0, root_c, mean(lambda law, c=c: law.columns[c].active))
                    for c, (col, root_c) in enumerate(zip(first.columns, roots)))
    population = mean(lambda law: law.mean)
    spread = mean(lambda law: law.mean_sd ** 2 + law.mean ** 2) - population ** 2
    return replace(first, columns=columns, delta=delta, x=x, mean=population, mean_sd=math.sqrt(max(spread, 0.0)),
                   corr=mean(lambda law: law.corr), root=root, coherent=coherent)


def _amplitude_square(energy: np.ndarray) -> np.ndarray:
    """E[s|c]^2 per row from one group's energies s^2 (draws x rows): the mean product of two distinct draws'
    amplitudes (unbiased)."""
    amplitude = np.sqrt(energy)
    n = len(energy)
    return (amplitude.sum(0) ** 2 - energy.sum(0)) / (n * (n - 1))


def _group_root(energy: np.ndarray, fourth: np.ndarray, law: GradientLaw) -> float:
    """E[sqrt(S) | c] over the rows from one group's draws (draws x rows): S's mean K m + (K_eff - K) a^2 (m the
    rows' mean energy, a^2 `_amplitude_square`), its i.i.d. part Gamma-matched (`gamma_root_var`)."""
    k, effective = law.uses, law.effective_uses
    m = energy.mean(0)
    variance = np.maximum(k * m + (effective - k) * _amplitude_square(energy), 0.0)
    live = m > 1e-100           # energies in units of their mean: a row below this has no energy to read
    nu = np.clip(np.where(live, fourth.mean(0) / np.where(live, m, 1.0) ** 2 - 1.0, 0.0), 0.0, 1e12)
    # `gamma_root_var` over the rows, over sqrt(k): sqrt(nu / k) Gamma(s + 1/2) / Gamma(s), s = k / nu; 1 - 1/(8 s)
    # to O(s^-2) where s is too large for the log-gamma difference
    shape = k / np.maximum(nu, 1e-300)
    ratio = np.where(shape > 1e6, 1.0 - 1.0 / (8.0 * shape),
                     np.sqrt(1.0 / np.minimum(shape, 1e6)) * np.exp(gammaln(np.minimum(shape, 1e6) + 0.5)
                                                                 - gammaln(np.minimum(shape, 1e6))))
    return float(np.mean(np.sqrt(variance) * ratio))


def _jackknife(energy: np.ndarray, fourth: np.ndarray, law: GradientLaw) -> float:
    """`_group_root` with its O(1 / GROUP) bias removed by the jackknife over the group's draws."""
    n = len(energy)
    drop = [_group_root(np.delete(energy, i, 0), np.delete(fourth, i, 0), law) for i in range(n)]
    return n * _group_root(energy, fourth, law) - (n - 1) * float(np.mean(drop))


def _rows(law: GradientLaw) -> np.ndarray:
    """The law's rows' signal mean squares over their mean (its along's diagonal; alike where it carries none)."""
    along = law.delta.along
    if along is None or along.cov is None or len(along.cov) != law.rows:
        return np.ones(1)
    spread = np.clip(np.diag(along.second(law.rows)), 0.0, None)     # a cancelling sum's rounding below 0
    return spread if spread.mean() > 0 else np.ones(1)     # a vanishing signal: no spread to read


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
