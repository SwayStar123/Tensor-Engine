"""The first-step quadratic model of the loss in the Tensor Programs limit (`assumptions.KAPPA_AT_INIT`,
`docs/research/cross_arch_conversion.md` §2).

L_h(c): the mean cross-entropy on a held-out probe batch after group h alone takes its first optimizer step (on an
independent batch) at base constant c from init; a_h = -L_h'(0), b_h = L_h''(0), of the logits' r^0 coefficients in
the width limit (`program.LimitModel`) at fixed batch, positions, depth and vocabulary. kappa = E[b] / E[a] over
replicas, at virtual widths V/2, V and 2V. The held-out loss integrates its targets exactly
(`validate.expected_loss`: the data law draws them independently of the inputs), so only the inputs, the step batch
and the particles are sampled.

Every limit update is linear in its lr, so a run steps once at c = 1 and evaluates theta0 + c u (`_Line`) on one
conditioned sample path (separate runs per c draw a changed input's fresh part |c| times one draw: a kink at 0).
Central differences at h (`MOVE`) and h/2 give per replica a, b; the replicas are adjusted by control variates of known
mean 0 (`_controls`, leave-one-out coefficients: `_adjusted`), and every estimate is a smooth function of their means
(`_delta`: its value, influence per replica and O(1/R) bias): per stencil kappa_h = E[b] / E[a] (refused unless both
means are positive), kappa = (4 kappa_(h/2) - kappa_h) / 3. A stencil reaching a rule's nearest singularity in c
(`LimitModel.smooth_reach`, the distance ratio rho = |c| / R at 1: a normaliser row's complex zero; a kink
crossed on entries the limit does not average, `LimitModel.crossing_reach`) or moving the statistic of one degenerate
at init (`LimitModel.degenerate_at_init`) beyond float64 rounding (`tp.MOVED_TOL`) refuses.

`FirstStep.error` bounds kappa (read at 2V): t-quantile standard errors; the particle bias from virtual widths V/2, V,
2V on the same replicas (`_particle`: its 1/V and 1/V^2 terms solved, the next bounded by the last, under
`KAPPA_PARTICLE_BIAS`; refused where a readout's K / N is not small); the O(1/R) delta-method bias;
and the h^2 term the extrapolation removed (`FirstStep.step_error`) with its paired standard error, widened by its
remainder (`_step_bound`, under `KAPPA_STEP_EXPANSION`: the expansion of kappa_h in h^2 has coefficients decaying at
ratio rho^2 per order, rho the stencil's largest, no singularity nearer than the recorded ones). A bound reaching
kappa refuses, as does a value resting on `FIXED_EPS_PARTICLES` whose paired replicas' particle variance does not
halve per doubling of V (`_doubling`). Two models' kappas run on the same seeds draw every source they share alike
(`LimitModel.stream`), so `ratio` bounds kappa_g / kappa_h on the paired replicas, pairing a side `Unbounded` by its
own particle bias too.
"""
from __future__ import annotations

import functools
import gc
import math
from itertools import product
from dataclasses import dataclass, field, replace

import torch
from scipy import optimize, stats

from ..assumptions import FIXED_EPS_PARTICLES, KAPPA_PARTICLE_BIAS, KAPPA_STEP_EXPANSION, DataLaw, Stated
from ..errors import LimitRefusal, UnsupportedMeasurementError
from ..init_law import InitLaw
from ..parameterization import Status
from ..sde import Undetermined
from ..torch_ops import ENCODINGS
from ..torch_optim import DEFAULT_EPS
from ..param_geometry import param_geometry
from ..validate import expected_loss, mean_loss
from .compare import ZERO_TOL
from .program import GroupedMatrix, GrownMatrix, LimitModel, LogitsGrow, transform_of, with_init
from .series import Saturated
from .tape import Layout, Node
from .updates import take_unreached

REPLICAS = 12       # replicas per virtual width: the controls' leave-one-out fit needs 4 per control (`_adjusted`)
VIRTUAL = LimitModel.VIRTUAL    # V (even); the estimate is read at 2V, its particle bias from V/2, V, 2V
SAMPLE = LimitModel.SAMPLE // LimitModel.VIRTUAL    # Adam's coordinate sample per unit of V: its O(1/sample) bias
TAIL = 0.00135      # each Student-t term bounds |deviation| at two-sided 0.27% (3 sigma's); the ratio's is approximate
MOVE = 1e-2         # the step h moves the logits by this RMS (to first order, from a pilot); h / 2 beside it
_NO_MOVE = "its first step does not move the logits at leading order (a -> 0 in the limit)"
REFUSES = "read what the limit refuses: "      # `_logits`' refusal, before the refusals the logits read


def _uniform_targets(data: DataLaw) -> bool:
    """Whether ``data``'s target law is uniform (a random target)."""
    law = data.targets
    return law is None or all(math.isclose(p, 1 / len(law), rel_tol=0, abs_tol=1e-12) for p in law)


def _class_constant(logits: list[torch.Tensor]) -> bool:
    """Whether every loss input's logits are the same across classes (the last axis), for every input row."""
    return all(_rms(x - x.mean(-1, keepdim=True)) <= ZERO_TOL * _rms(x) for x in logits)


_NO_GRADIENT = ("the targets' law is uniform and the init logits are class-constant: the population gradient "
                "p(x) - E[y|x] vanishes at the init prediction, so the held-out E[a] is zero in the limit and kappa = "
                "E[b] / E[a] needs a declared DataLaw with a skewed target law (or an input-dependent init prediction)")


@dataclass(frozen=True)
class FirstStep:
    """A group's first-step quadratic model at virtual width 2V: ``a``, ``b`` the replica means Richardson-extrapolated
    in the step, ``a_se`` E[a]'s standard error, ``kappa`` (4 kappa_(h/2) - kappa_h) / 3 with standard error ``se``;
    ``bias`` the 2V value's estimated particle bias (`_particle`); ``step_error`` (kappa_(h/2) - kappa_h) / 3, the h^2
    term the extrapolation removed; ``ratio_bias`` the ratios' O(1/R) delta-method bias; ``error`` the bound (module
    docstring); ``stated`` what the limit's value rests on; ``reach`` the stencil's largest rho (`_step_bound`);
    ``seeds`` the replica seeds and ``virtual`` V, ``replicas`` per replica
    (rows, in seed order) a and b at h and h / 2 at V/2, V and 2V, ``controls`` its control variates (`_controls`): what
    `ratio` pairs across models; ``doubling`` `_doubling`'s reading where the value rests on `FIXED_EPS_PARTICLES`."""
    kappa: float
    se: float
    a: float
    a_se: float
    b: float
    bias: float
    step_error: float
    ratio_bias: float
    error: float
    stated: tuple[Stated, ...]
    reach: float
    seeds: tuple[int, ...]
    virtual: int
    replicas: torch.Tensor = field(compare=False)     # their summaries above compare
    controls: torch.Tensor = field(compare=False)
    doubling: float | None = None


def _sizes(graph, base: dict) -> tuple[int, int]:
    """(token ids, target classes) of a probe: below every id-encoded input's size, over the smallest loss input's
    classes."""
    inputs = [t for t in graph.tensors.values() if t.producer is None]
    return (min((base[t.dims[0].name] for t in inputs if ENCODINGS[t.encoding].from_ids), default=1),
            min(base[t.dims[-1].name] for t in graph.loss_inputs if t.dims))


def _laws(graph, base: dict, data: DataLaw) -> tuple[torch.Tensor, torch.Tensor]:
    """The probe's (token, target) laws (`probe`; uniform where ``data`` declares none)."""
    return tuple(torch.full((size,), 1 / size, dtype=torch.float64) if law is None else
                 torch.tensor(law, dtype=torch.float64) for law, size in zip((data.tokens, data.targets),
                                                                              _sizes(graph, base)))


def probe(graph, base: dict, batch: int, seq_len: int, data: DataLaw, gen: torch.Generator):
    """(tokens, targets, dense inputs) of one probe batch: ids from the tokens' law below every id-encoded input's size,
    standard normal dense inputs (`reference.limit_data`'s), targets from the targets' law over the smallest loss
    input's classes (`_sizes`)."""
    inputs = [t for t in graph.tensors.values() if t.producer is None]

    def draw(law, size: int, what: str) -> torch.Tensor:
        if law is None:
            return torch.randint(0, size, (batch, seq_len), generator=gen)
        if len(law) != size:
            raise ValueError(f"DataLaw.{what} has {len(law)} entries for {size} classes")
        return torch.multinomial(torch.tensor(law, dtype=torch.float64), batch * seq_len, True,
                                 generator=gen).reshape(batch, seq_len)
    ids, classes = _sizes(graph, base)
    tokens = draw(data.tokens, ids, "tokens")
    dense = {t.name: torch.randn(batch, seq_len, *(base[d.name] for d in t.dims), generator=gen, dtype=torch.float64)
             for t in inputs if ENCODINGS[t.encoding].build is None}
    targets = draw(data.targets, classes, "targets")
    return tokens, targets, dense


def _matrices(limit: LimitModel):
    for p in limit.params.values():
        yield from p.members if isinstance(p, GroupedMatrix) else [p] if isinstance(p, GrownMatrix) else []


def _logits(limit: LimitModel) -> list[torch.Tensor]:
    """The loss inputs' r^0 coefficients (0 where absent) of the last forward; refused where they read a refusal
    (`Node.refused`: one at init refuses every group; a step's gradient or input refusals reach them through the
    stepped group's parameters) or grow."""
    out = []
    for t in limit.graph.loss_inputs:
        node = limit.values[(t.name, limit._final_layer(t))]
        if node.refused:
            raise LimitRefusal(f"the logits {t.name} {REFUSES}{'; '.join(sorted(node.refused))}")
        if node.value.lead is not None and node.value.lead > 0:
            raise LimitRefusal(f"its first step makes the logits {t.name} grow like r^{node.value.lead}")
        if node.axes != ("B", "P", *t.dims):
            raise LimitRefusal(f"loss input {t.name} has the layout {node.axes}: its loss is not read in the limit")
        coef = node.value.coef(0)
        out.append(torch.zeros(node.shape, dtype=limit.dtype) if coef is None else coef)
    return out


def _flat(logits: list[torch.Tensor]) -> torch.Tensor:
    return torch.cat([x.reshape(-1) for x in logits])


def _rms(x: torch.Tensor) -> float:
    return x.pow(2).mean().sqrt().item()


@dataclass(frozen=True)
class _Scaled:
    """An update times c: its lr times c (every limit update is linear in its lr)."""
    update: object
    c: float

    def apply(self, y, transpose: bool = False):
        return self.update.apply(y, transpose).scale(self.c)


class _Line:
    """theta0 + c u on a run stepped once at base constant 1 (``explicit``: its explicit parameters, each rebuilt from
    its init and its moves, `with_init`): `forward` sets c and reads the held-out rows' logits (``joint``'s from
    ``held`` on). A step moving the input of a rule degenerate at init (`LimitModel.degenerate_at_init`: a normaliser's
    statistic zero or eps-dominated) is refused through the logits it reaches (`_logits`), with each degeneracy's
    consequence (`cross_arch_conversion.md` §2, R1 / R2)."""

    def __init__(self, limit: LimitModel, explicit: list, joint, held: int, law: torch.Tensor):
        self.limit, self.joint, self.held, self.law = limit, joint, held, law
        limit.tape.clear()
        limit.tape.recording = False        # only forwards from here: nothing is differentiated
        self.explicit = explicit
        self.grown = [(m, list(m.updates)) for m in _matrices(limit) if m.updates]

    def forward(self, c: float) -> list[torch.Tensor]:
        for key in self.explicit:
            self.limit.params[key].value = with_init(self.limit.param_init[key], self.limit.moves[key].scale(c))
        for m, updates in self.grown:
            m.updates = [_Scaled(u, c) for u in updates] if c else []
        tokens, _, inputs = self.joint
        try:
            self.limit.forward(tokens, step=1, inputs=inputs)
        except Saturated as e:
            raise LimitRefusal(f"its first step saturates a bounded map: {e}") from None
        return [x[self.held:] for x in _logits(self.limit)]


@dataclass
class _Replica:
    """One run: the loss at init, the step h, the losses at +-h and +-h/2, and the stencil's largest rho."""
    loss: float
    stated: tuple[Stated, ...]
    step: float
    losses: list
    reach: float


def _stepped(model, rules: dict, optimizer, betas, virtual: int, seed: int, data: DataLaw, step_batch,
             held_out) -> tuple:
    """A run stepped once at c = 1 on ``step_batch``: its `_Line` on ``held_out``, there the init logits (flat) and
    loss; refused where uniform targets meet class-constant init logits (a refusal the stepped group's gradient or
    inputs read reaches the line's logits, `_logits`). The two batches run as
    one (the step weighs the held-out rows 0): a held-out forward after the step would draw its new directions' fresh
    parts with a kink in c."""
    (tokens, targets, inputs), held = [torch.cat(pair) for pair in zip(step_batch[:2], held_out[:2])] + [
        {name: torch.cat((x, held_out[2][name])) for name, x in step_batch[2].items()}], step_batch[0].shape[0]
    limit = LimitModel(model.graph, model.derivation, rules, optimizer, dict(model.shape.base),
                       dict(model.shape.base_depth), dict(model.shape.ratios), base_lr=1.0, base_eps=DEFAULT_EPS,
                       betas=betas, virtual=virtual, sample=SAMPLE * virtual, seed=seed)
    take_unreached()
    try:
        limit.forward(tokens, step=0, inputs=inputs)
    except Saturated as e:
        raise LimitRefusal(f"the init forward saturates a bounded map: {e}") from None
    init = [x[held:].clone() for x in _logits(limit)]
    if _uniform_targets(data) and _class_constant(init):
        raise LimitRefusal(_NO_GRADIENT)
    law = _laws(model.graph, model.shape.base, data)[1]
    loss = expected_loss(limit.graph, init, law, tokens.shape[0] - held)
    weights = torch.zeros(tokens.shape[:2], dtype=torch.float64)
    weights[:held] = 1 / weights[:held].numel()
    limit.backward(targets, weights, release=True)
    explicit = [key for key, p in limit.params.items()
                if isinstance(p, Node) and limit.hyper[key.rsplit("__", 1)[0]].transform is not None]
    limit.step(1)
    line = _Line(limit, explicit, (tokens, targets, inputs), held, law)
    return line, _flat(init), loss.item()


def _pilot(forward, f0: torch.Tensor) -> float:
    """The step h (`MOVE`), read from the logits ``forward(c)`` at c = 1 and then at its first estimate (in the limit
    the later forwards are conditioned on these, one sample path); refused where the step does not move the logits at
    leading order."""
    moved = _flat(forward(1.0))
    if _rms(moved - f0) <= ZERO_TOL * _rms(moved):
        raise LimitRefusal(_NO_MOVE)
    step = MOVE / _rms(moved - f0)
    return step * MOVE / _rms(_flat(forward(step)) - f0)


def _admissible(line: _Line, c: float) -> tuple[list[torch.Tensor], float]:
    """The forward at c and its largest rho, refused where its change leaves a rule's smooth region
    (`LimitModel.smooth_reach` at 1: its nearest singularity in c, `cross_arch_conversion.md` §2 R3):
    outside it no step is admissible."""
    logits = line.forward(c)
    left = [f"{name} (reach {r:.3g})" for name, r in line.limit.smooth_reach.items() if not r < 1]
    if left:
        raise LimitRefusal(f"no admissible step: at c = {c:.3g} its change leaves the smooth region of {', '.join(left)}, "
                       "where the loss along it is not analytic in c")
    return logits, max(line.limit.smooth_reach.values(), default=0.0)


def _replica(line: _Line, f0: torch.Tensor, loss: float, step: float) -> _Replica:
    """The run at +-h and +-h/2, after checking that the forward at c = 0 reproduces the init logits; refused where a
    damping regime starts beyond the widths the limit reaches."""
    limit, rows = line.limit, line.joint[0].shape[0] - line.held
    if _rms(_flat(line.forward(0.0)) - f0) > ZERO_TOL * _rms(f0):
        raise LimitRefusal("the forward at the init parameters does not reproduce the init logits (a random op draws "
                       "afresh): the loss is not a smooth function of c")
    losses, reach = [], 0.0
    for c in (step, step / 2):
        pair = [_admissible(line, s) for s in (c, -c)]
        losses.append([expected_loss(limit.graph, x, line.law, rows).item() for x, _ in pair])
        reach = max(reach, *(r for _, r in pair))
    unreached = take_unreached()
    if unreached:
        raise LimitRefusal("; ".join(f"a damping regime starts only beyond width ratio {x:g}" for x in unreached))
    return _Replica(loss, tuple(dict.fromkeys(s for _, s in limit.stated)), step, losses, reach)


def _run(model, rules: dict, optimizer, betas, virtual: int, seed: int, data: DataLaw, batches,
         step: float | None) -> _Replica:
    """One replica (the step ``step``, or the pilot's): its run is released on return, so no two are alive at once."""
    line, f0, loss = _stepped(model, rules, optimizer, betas, virtual, seed, data, *batches)
    replica = _replica(line, f0, loss, _pilot(line.forward, f0) if step is None else step)
    del line
    gc.collect()
    return replica


def _differences(runs: list[_Replica]) -> torch.Tensor:
    """Per replica (rows) a and b by central differences at h, then at h / 2."""
    rows = []
    for r in runs:
        row = []
        for i, (plus, minus) in enumerate(r.losses):
            c = r.step / 2 ** i
            row += [(minus - plus) / (2 * c), (plus - 2 * r.loss + minus) / c ** 2]
        rows.append(row)
    return torch.tensor(rows, dtype=torch.float64)


def _richardson(m: torch.Tensor) -> torch.Tensor:
    """(4 kappa_(h/2) - kappa_h) / 3 of means (a_h, b_h, a_(h/2), b_(h/2)), kappa_h = E[b] / E[a]."""
    return (4 * m[3] / m[2] - m[1] / m[0]) / 3


def _step(m: torch.Tensor) -> torch.Tensor:
    """(kappa_(h/2) - kappa_h) / 3: the h^2 term `_richardson` removes."""
    return (m[3] / m[2] - m[1] / m[0]) / 3


def _quadratic(x: torch.Tensor) -> None:
    """Refused unless every stencil's mean a and b (columns a, b, a, b, ...) are positive: a quadratic optimum."""
    mean = x.mean(0)
    if not bool((mean > 0).all()):
        raise LimitRefusal(f"no quadratic optimum along its first step (E[a], E[b] per stencil: "
                       f"{', '.join(f'{v:g}' for v in mean.tolist())})")


def _delta(f, x: torch.Tensor) -> tuple[float, torch.Tensor, float]:
    """(f at the replica means of ``x`` (replicas x p), its influence per replica (the delta method's linearisation),
    and its O(1/R) bias E f(x-bar) - f(E x) = tr(H Cov x) / 2R to second order)."""
    mean = x.mean(0)
    grad = torch.autograd.functional.jacobian(f, mean)
    hessian = torch.autograd.functional.hessian(f, mean)
    cov = torch.atleast_2d(torch.cov(x.T))
    return f(mean).item(), (x - mean) @ grad, (hessian * cov).sum().item() / (2 * len(x))


def _se(influence: torch.Tensor) -> float:
    return influence.std().item() / math.sqrt(len(influence))


def _adjusted(x: torch.Tensor, controls: torch.Tensor) -> torch.Tensor:
    """``x`` (replicas x p) less its regression on ``controls`` (replicas x q, each of mean exactly 0, `_controls`),
    each replica's coefficients fitted on the other replicas (leave one out): independent of the replica they adjust,
    so the adjusted mean stays unbiased; a useless control inflates its variance by about q / (R - q - 2), so q live
    controls need R >= 4 q, else x is returned unadjusted. The adjusted replicas share their fits: the standard errors
    and t-quantiles read from them as independent are approximate, as the delta method already is."""
    c = torch.unique(controls[:, controls.std(0) > 0], dim=1)
    if not c.shape[1] or len(x) < 4 * c.shape[1]:
        return x
    design = torch.cat((torch.ones(len(x), 1, dtype=x.dtype), c), 1)
    out = x.clone()
    for i in range(len(x)):
        keep = torch.arange(len(x)) != i
        out[i] -= c[i] @ torch.linalg.lstsq(design[keep], x[keep]).solution[1:]
    return out


def _histogram(ids: torch.Tensor, law: torch.Tensor) -> torch.Tensor:
    """The ids' empirical law less ``law``."""
    return torch.bincount(ids.reshape(-1), minlength=len(law)).to(law.dtype) / ids.numel() - law


def _controls(graph, base: dict, data: DataLaw, batches) -> torch.Tensor:
    """A replica's control variates, statistics of its two probe batches of mean 0 under ``data`` (the batches
    independent, their entries i.i.d.), where the init gradient's data dependence enters: the step batch's targets along
    the target law's skew (the mean gradient 1/V - pi), the step and held-out token laws' overlap (which rows the step
    and the held-out loss share), and the step batch's token dispersion less its multinomial mean (how concentrated the
    step is)."""
    tokens, targets = _laws(graph, base, data)
    (step_ids, step_targets, _), (held_ids, _, _) = batches
    step, held, target = (_histogram(step_ids, tokens), _histogram(held_ids, tokens),
                          _histogram(step_targets, targets))
    dispersion = step.pow(2).sum() - (tokens * (1 - tokens)).sum() / step_ids.numel()
    return torch.stack((target @ (targets - 1 / len(targets)), step @ held, dispersion))


def _step_bound(term: float, reach: float) -> float:
    """``term`` (a bound on the h^2 term T the extrapolation removed) plus the remainder beyond it. With kappa_h =
    kappa + sum_j k_j h^(2j), |k_j h^(2j)| <= rho^(2j-2) K, K = |k_1 h^2| (module docstring), q = rho^2 / (1 - rho^2):
    T = sum_j k_j h^(2j) (4^-j - 1) / 3 gives |T| >= K / 4 - K q / 3, and Richardson leaves
    sum_(j>=2) k_j h^(2j) (4^(1-j) - 1) / 3, at most K q / 3; so T and it total at most 3 |T| / (3 - 4 q). Refused at
    rho^2 >= 3/7, where T no longer bounds K."""
    q = reach ** 2 / (1 - reach ** 2)
    if 4 * q >= 3:
        raise LimitRefusal(f"its stencil reaches rho {reach:.3g} of the way to a singularity: at rho^2 >= 3/7 the removed "
                       "h^2 term no longer bounds the step's remainder")
    return 3 * term / (3 - 4 * q)


def _quantile(replicas: int) -> float:
    return float(stats.t.ppf(1 - TAIL, replicas - 1))


def _particle(y: torch.Tensor, at, z: float) -> tuple[float, float]:
    """(the 2V value's particle bias, the bound on it) of an estimate ``at(m, i)`` at virtual widths V/2, V, 2V
    (i = 0, 1, 2) under `KAPPA_PARTICLE_BIAS`: with d0, d1 the V/2-to-V and V-to-2V changes, c1 / V and c2 / V^2
    solved from them give the bias d1 - (d0 - 2 d1) / 3; the next order at 2V is at most the c2 term, |d0 - 2 d1| / 6;
    each with its paired t-quantile se (the bias's own c2 part counted again in the remainder: conservative)."""
    def d(m, i):
        return at(m, i) - at(m, i + 1)
    bias, psi_bias, _ = _delta(lambda m: d(m, 1) - (d(m, 0) - 2 * d(m, 1)) / 3, y)
    curve, psi_curve, _ = _delta(lambda m: (d(m, 0) - 2 * d(m, 1)) / 6, y)
    return bias, abs(bias) + z * _se(psi_bias) + abs(curve) + z * _se(psi_curve)


@functools.lru_cache
def _sech_tail(replicas: int) -> float:
    """The a with exp(-R sup_theta (theta a + log cos(pi theta))) = `TAIL`: the Chernoff bound on the mean of R terms
    2 log|C|, C standard Cauchy (E e^(theta X) = sec(pi theta), |theta| < 1/2), exceeding its mean by a."""
    def rate(a):
        return -optimize.minimize_scalar(lambda t: -(t * a + math.log(math.cos(math.pi * t))), bounds=(0, 0.5 - 1e-12),
                                         method="bounded").fun
    return optimize.brentq(lambda a: replicas * rate(a) - math.log(1 / TAIL), 1e-9, 1e3)


def _doubling(x: torch.Tensor) -> float:
    """`FIXED_EPS_PARTICLES`' detector on the replicas ``x`` (`FirstStep.replicas`): per Richardson-extrapolated a and
    b, the replicas' mean of log(d0^2 / d1^2), d0 and d1 a replica's V/2-to-V and V-to-2V changes. Under the premise
    (a particle error ~ V^-1/2, Gaussian given the replica's data, its draws shared alike at each doubling) each term
    is log 2 + 2 log|C| for nested draws (C standard Cauchy, whatever the replica's scale), less dispersed for
    correlated ones, its mean moved toward log 4 by the `KAPPA_PARTICLE_BIAS` series' c1 / V. Returns the larger
    distance outside [log 2, log 4] in units of `_sech_tail` at its term count (each side at most `TAIL`): above 1 it
    fires. A screen, not a certificate: it fires on about a third of the replica sets of an eps-free order-1 tail at
    R = 12."""
    worst = 0.0
    for j in (0, 1):
        at = [(4 * x[:, 4 * i + 2 + j] - x[:, 4 * i + j]) / 3 for i in range(3)]
        early, late = (at[0] - at[1]).square(), (at[1] - at[2]).square()
        moved = (early > 0) | (late > 0)        # both 0: no particle error on that replica
        if moved.any():
            t = (early[moved].log() - late[moved].log()).mean().item()     # nan: +inf and -inf, a change 0
            off = math.inf if math.isnan(t) else max(math.log(2) - t, t - math.log(4))
            worst = max(worst, off / _sech_tail(int(moved.sum())))     # its mean's own term count
    return worst


def _readout_ratio(model, virtual: int) -> float:
    """The largest K / N over the loss inputs: K its classes, N the particles (`tape.Layout.grows`, ``virtual`` per unit
    of base size) of the fan-in of the matrix reading it out, found back through single-input ops (a scale, a cap, a
    bias); a readout Gram read as a particle average carries 1 + K / N (`KAPPA_PARTICLE_BIAS`). 0 where none samples:
    no matrix readout, or a fan-in of fixed dims only (its Gram exact)."""
    from ..primitives import of
    ratios = [0.0]
    for t in model.graph.loss_inputs:
        op = t.producer
        while op is not None and not (op.param is not None and of(op).applies_matrix) and len(op.inputs) == 1:
            op = op.inputs[0].producer
        if op is None or op.param is None or not of(op).applies_matrix or not t.dims:
            continue
        fan_in = op.param.out_dims if op.attrs.get("transpose") else op.param.in_dims
        if not any(Layout.grows(d) for d in fan_in):
            continue
        particles = math.prod(max(round(model.shape.base[d.name] * virtual), 1) if Layout.grows(d)
                              else model.shape.base[d.name] for d in fan_in)
        ratios.append(model.shape.base[t.dims[-1].name] / particles)
    return max(ratios)


def _averaged(model, group: str, optimizer) -> bool:
    """Whether ``group``'s step is not linear in its gradient while none of its dims grows but a tensor on its way to
    the loss has one: its gradient entries are then particle averages (contractions over that dim), and a nonlinear
    map of them (a sign's V^-1/2 term) is not the power series in 1/V the particle bias reads."""
    graph, param = model.graph, model.graph.params[group]
    if any(Layout.grows(d) for d in param.shape):
        return False
    reached = [op.output for op in graph.ops if op.param is param]
    seen = set()
    while reached:
        t = reached.pop()
        if t.name in seen:
            continue
        seen.add(t.name)
        if any(Layout.grows(d) for d in t.dims):
            return not transform_of(optimizer, param, param_geometry(graph)[group]).linear
        reached += [op.output for op in graph.ops if t in op.inputs]
    return False


def _group(model, h: str, optimizer, betas, batch, seq_len, data, replicas, virtual, seed) -> FirstStep | Unbounded:
    if _averaged(model, h, optimizer):
        raise LimitRefusal("a step not linear in the gradient on a parameter of no growing dim: its gradient entries are "
                       "particle averages, whose nonlinear map (a sign's V^-1/2 term) is not the power series in 1/V "
                       "the particle bias reads (`KAPPA_PARTICLE_BIAS`)")
    readout = _readout_ratio(model, virtual // 2)
    if readout >= 0.5:
        raise LimitRefusal(f"its readout has K / N = {readout:.3g} classes per particle at virtual {virtual // 2}: the "
                       "particle bias's series in K / N is not small there (`KAPPA_PARTICLE_BIAS`)")
    rules = {name: rule if name == h else replace(rule, lr=None) for name, rule in model.rules.items()}
    seeds = tuple(range(seed, seed + replicas))
    blocks, controls, stated, reach, step = [], [], [], 0.0, None
    for v in (virtual // 2, virtual, 2 * virtual):    # the same replicas at each: the particle bias's se is paired
        runs = []
        for r in seeds:
            gen = torch.Generator().manual_seed(r)
            batches = [probe(model.graph, model.shape.base, batch, seq_len, data, gen) for _ in range(2)]
            runs.append(_run(model, rules, optimizer, betas, v, r, data, batches, step))
            step = runs[0].step
            if v == virtual:
                controls.append(_controls(model.graph, model.shape.base, data, batches))
        blocks.append(_differences(runs))
        reach = max(reach, *(r.reach for r in runs))
        stated += [s for run in runs for s in run.stated]
    x, c = torch.cat(blocks, 1), torch.stack(controls)
    y = _adjusted(x, c)
    _quadratic(y)
    z = _quantile(replicas)
    kappa, psi, ratio_bias = _delta(lambda m: _richardson(m[8:]), y)
    bias, particle = _particle(y, lambda m, i: _richardson(m[4 * i:4 * i + 4]), z)
    step_error, psi_step, _ = _delta(lambda m: _step(m[8:]), y)
    se, step_se = _se(psi), _se(psi_step)
    error = z * se + particle + abs(ratio_bias) + _step_bound(abs(step_error) + z * step_se, reach)
    a = (4 * y[:, 10] - y[:, 8]) / 3
    stated = tuple(dict.fromkeys((*stated, KAPPA_STEP_EXPANSION, KAPPA_PARTICLE_BIAS)))
    doubling = _doubling(x) if FIXED_EPS_PARTICLES in stated else None
    found = FirstStep(kappa, se, a.mean().item(), _se(a), ((4 * y[:, 11] - y[:, 9]) / 3).mean().item(), bias,
                      step_error, ratio_bias, error, stated, reach, seeds, virtual, x, c, doubling)
    if doubling is not None and doubling > 1:
        return Unbounded(f"its particle error does not halve per doubling of V (`FIXED_EPS_PARTICLES`): the paired "
                         f"replicas' mean log variance ratio leaves [log 2, log 4] by {doubling:.3g} times its "
                         "Chernoff bound", found)
    if error < kappa:
        return found
    return Unbounded(f"kappa {kappa:.6g} is within its error bound {error:.3g} of 0 (se {se:.2g}, particle bias "
                     f"{bias:.3g} bounded by {particle:.3g} over virtual {virtual // 2} to {2 * virtual}, ratio bias "
                     f"{ratio_bias:.2g}, step error {step_error:.3g} +- {step_se:.2g})", found)


@dataclass(frozen=True)
class Unbounded(Undetermined):
    """kappa undetermined by its own bound; ``estimate`` its `FirstStep` (``error`` >= ``kappa``), whose replicas a
    paired `ratio` may still bound."""
    estimate: FirstStep


@dataclass(frozen=True)
class Ratio:
    """kappa_source / kappa_target from replicas paired across the two models (`ratio`): ``value``, its standard
    error ``se`` and the interval ``bounds``."""
    value: float
    se: float
    bounds: tuple[float, float]


def ratio(source: FirstStep | Unbounded, target: FirstStep | Unbounded) -> Ratio | Undetermined:
    """kappa_source / kappa_target on the replicas the two first steps share (the same seeds and V: common random
    numbers wherever the models' draws coincide, `LimitModel.stream`, and the same probe batches where their inputs
    do; the pairing is valid regardless, only its gain depends on the overlap), adjusted by both sides' controls
    (`_adjusted`). The bound is the ratio's own, as kappa's (`_group`): its t-quantile se, its particle bias over
    V/2, V, 2V (`_particle`, `KAPPA_PARTICLE_BIAS` for R), its O(1/R) delta-method bias, and the h^2 term the
    extrapolation of R_h = kappa_source,h / kappa_target,h removed with its paired se, widened by its remainder
    (`_step_bound` at the larger reach, `KAPPA_STEP_EXPANSION` for R_h). A side whose own kappa is `Unbounded` still
    pairs if its kappa at each width is bounded away from 0 by its Monte Carlo, second-order and step terms alone
    (only the particle bias, which the pairing bounds on R, excused): R's delta method then holds and R_h has no pole
    from a vanishing kappa_target,h nearer than the stencil's. Undetermined where a paired stencil mean is not
    positive, a side is not so bounded, or the bound reaches the ratio."""
    source, target = (s.estimate if isinstance(s, Unbounded) else s for s in (source, target))
    if any(s.doubling is not None and s.doubling > 1 for s in (source, target)):
        return Undetermined("a side's particle error does not halve per doubling of V (`FIXED_EPS_PARTICLES`): "
                            "the paired particle bias does not bound it")
    if (source.seeds, source.virtual) != (target.seeds, target.virtual):
        raise ValueError(f"a paired ratio needs the same replica seeds and virtual width on both sides "
                         f"({source.seeds}, {source.virtual} vs {target.seeds}, {target.virtual})")
    y = _adjusted(torch.cat((source.replicas, target.replicas), 1), torch.cat((source.controls, target.controls), 1))
    try:
        _quadratic(y)
    except LimitRefusal as e:
        return Undetermined(f"paired: {e}")
    width = source.replicas.shape[1]    # each side: a, b at h and h / 2 per virtual width

    def at(m, i):       # R at width i
        return _richardson(m[4 * i:4 * i + 4]) / _richardson(m[width + 4 * i:width + 4 * i + 4])

    def step(m):        # R's (R_(h/2) - R_h) / 3 at 2V
        source_at, target_at = m[width - 4:width], m[2 * width - 4:]
        return (source_at[3] / source_at[2] / (target_at[3] / target_at[2])
                - source_at[1] / source_at[0] / (target_at[1] / target_at[0])) / 3
    z, reach, last = _quantile(len(y)), max(source.reach, target.reach), width // 4 - 1
    try:
        for (side, at_side), i in product((("source", 0), ("target", width)), range(width // 4)):    # no pole
            columns = slice(at_side + 4 * i, at_side + 4 * i + 4)
            kappa, psi, second = _delta(lambda m: _richardson(m[columns]), y)
            step_error, psi_step, _ = _delta(lambda m: _step(m[columns]), y)
            if z * _se(psi) + abs(second) + _step_bound(abs(step_error) + z * _se(psi_step), reach) >= kappa:
                return Undetermined(f"paired: the {side}'s kappa {kappa:.4g} at width {i} is not bounded away from 0 "
                                    "by its Monte Carlo and step terms alone")
        value, psi, second = _delta(lambda m: at(m, last), y)
        bias, particle = _particle(y, at, z)
        step_error, psi_step, _ = _delta(step, y)
        steps = _step_bound(abs(step_error) + z * _se(psi_step), reach)
    except LimitRefusal as e:
        return Undetermined(f"paired: {e}")
    error = z * _se(psi) + particle + abs(second) + steps
    if error >= value:
        return Undetermined(f"paired: the ratio {value:.4g} is within its error bound {error:.3g} of 0 (se "
                            f"{_se(psi):.2g}, particle bias {bias:.3g} bounded by {particle:.3g}, second-order bias "
                            f"{second:.2g}, step term {steps:.2g})")
    return Ratio(value, _se(psi), (value - error, value + error))


def first_steps(model, optimizer, *, betas: tuple[float, float], batch: int, seq_len: int, data: DataLaw,
                replicas: int = REPLICAS, virtual: int = VIRTUAL, seed: int = 0,
                groups=None) -> dict[str, FirstStep | Undetermined]:
    """Every stepped group's (of ``groups``, default all) `FirstStep` (module docstring) of a `torch_model.GraphModel`
    rendered for ``optimizer``, or why it is undetermined (`Unbounded`: by its own bound, its estimate kept). Adam's eps
    is what `EngineOptimizer` runs, `DEFAULT_EPS` times the rule's (in the limit: vanishing, held or dominating by its
    width exponent against the gradient's). ``batch`` x ``seq_len``: the probe batch, drawn from ``data`` per replica;
    uniform targets with class-constant init logits refuse a group (`_NO_GRADIENT`); replica seeds ``seed`` onwards
    (``replicas``, the same at V and 2V), shared by the model's groups."""
    if replicas < 2:
        raise ValueError("the standard error needs at least two replicas")
    if virtual < 2 or virtual % 2:
        raise ValueError(f"virtual {virtual}: the particle bias reads V/2, so an even V of at least 2")
    probe(model.graph, model.shape.base, batch, seq_len, data, torch.Generator())   # its laws fit
    groups = [name for name, rule in model.rules.items()
              if rule.status is Status.STEPPED and (groups is None or name in groups)]
    unrun = ["the model carries no derivation"] if model.derivation is None else []
    unrun += [f"the model's {name} is not what the limit runs" for name, differs in (
        ("unit scaling", model.unit), ("init law", model.init_law is not InitLaw.GAUSSIAN),
        ("base std", bool(model.base_std))) if differs]
    if unrun:
        return {h: Undetermined(f"the limit does not run this model: {'; '.join(unrun)}") for h in groups}
    found = {}
    for h in groups:
        try:
            found[h] = _group(model, h, optimizer, betas, batch, seq_len, data, replicas, virtual, seed)
        except LimitRefusal as e:
            found[h] = Undetermined(str(e))
        except LogitsGrow as e:
            found[h] = Undetermined(f"the limit refuses: {e}")
    return found


@dataclass(frozen=True)
class Executed:
    """The executed first step's quadratic model at one finite width: ``kappa`` (`_richardson`'s) with standard error
    ``se``, ``a`` = E[a] (Richardson-extrapolated) with ``a_se``."""
    kappa: float
    se: float
    a: float
    a_se: float


def executed(model, optimizer, group: str, *, betas: tuple[float, float], batch: int, seq_len: int, seeds,
             data: DataLaw) -> Executed:
    """`first_steps`' estimator on the executed model at ``model``'s shape (a `torch_model.GraphModel` rebuilt per
    seed in float64, stepped by `torch_optim.EngineOptimizer`): per seed a fresh init, a step batch and a held-out
    batch, ``group`` alone stepped at base constant 1, a and b by central differences at h (`MOVE`, piloted on the
    first seed and shared, `_pilot`) and h / 2, the held-out loss's target integrated as there (`expected_loss`),
    kappa Richardson-extrapolated and adjusted by the same controls (`_controls`); refused
    (`UnsupportedMeasurementError`: the finite network, not the limit) without a quadratic optimum, a step moving the
    logits, or under uniform targets with class-constant init logits (`_NO_GRADIENT`)."""
    from ..torch_model import GraphModel, param_groups
    from ..torch_optim import EngineOptimizer
    rows, controls, h = [], [], None
    law = _laws(model.graph, model.shape.base, data)[1]
    for seed in seeds:
        torch.manual_seed(seed)
        net = GraphModel(model.graph, model.derivation, model.rules, model.shape).double()
        gen = torch.Generator().manual_seed(seed)
        batches = [probe(model.graph, model.shape.base, batch, seq_len, data, gen) for _ in range(2)]
        (tokens, targets, inputs), held_out = batches
        controls.append(_controls(model.graph, model.shape.base, data, batches))
        mean_loss(model.graph, net(tokens, inputs=inputs or None)[0], targets, batch).backward()
        before = {k: p.detach().clone() for k, p in net.params.items()}
        EngineOptimizer([g for g in param_groups(net, 1.0, DEFAULT_EPS, optimizer=optimizer, base_betas=betas)
                         if g["name"].rsplit("__", 1)[0] == group]).step()
        step = {k: net.params[k].detach() - before[k] for k in before}

        @torch.no_grad()
        def at(c: float) -> list[torch.Tensor]:
            for k, p in net.params.items():
                p.copy_(before[k] + c * step[k])
            return net(held_out[0], inputs=held_out[2] or None)[0]

        def loss(c: float) -> float:
            return expected_loss(model.graph, at(c), law, batch).item()
        if h is None:
            if _uniform_targets(data) and _class_constant(at(0.0)):
                raise UnsupportedMeasurementError(_NO_GRADIENT)
            try:
                h = _pilot(at, _flat(at(0.0)))
            except LimitRefusal as e:
                raise UnsupportedMeasurementError(str(e)) from None
        zero, row = loss(0.0), []
        for c in (h, h / 2):
            plus, minus = loss(c), loss(-c)
            row += [(minus - plus) / (2 * c), (plus - 2 * zero + minus) / c ** 2]
        rows.append(row)
    y = _adjusted(torch.tensor(rows, dtype=torch.float64), torch.stack(controls))
    try:
        _quadratic(y)
    except LimitRefusal as e:
        raise UnsupportedMeasurementError(str(e)) from None
    kappa, psi, _ = _delta(_richardson, y)
    a = (4 * y[:, 2] - y[:, 0]) / 3
    return Executed(kappa, _se(psi), a.mean().item(), _se(a))
