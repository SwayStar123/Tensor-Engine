"""The first-step quadratic model of the loss in the Tensor Programs limit (`assumptions.KAPPA_AT_INIT`,
`docs/research/cross_arch_conversion.md` §2).

L_h(c): the mean cross-entropy on a held-out probe batch after group h alone takes its first optimizer step (on an
independent batch) at base constant c from init; a_h = -L_h'(0), b_h = L_h''(0), of the logits' r^0 coefficients in
the width limit (`program.LimitModel`) at fixed batch, positions, depth and vocabulary. kappa = E[b] / E[a] over
replicas, at virtual widths V / 2, V and 2V.

Every limit update is linear in its lr, so a run steps once at c = 1 and evaluates theta0 + c u (`_Line`) on one
conditioned sample path (separate runs per c draw a changed input's fresh part |c| times one draw: a kink at 0).
Central differences at h (`MOVE`) and h/2 give per replica a, b and per stencil kappa_h = mean b / mean a (refused
unless both means are positive); kappa = (4 kappa_(h/2) - kappa_h) / 3, its delta-method influence combined alike. A
stencil reaching a rule's nearest singularity in c (`LimitModel.smooth_reach`, the distance ratio rho = |c| / R at 1:
a normaliser row's complex zero; a kink or top-k crossed on entries the limit does not average,
`LimitModel.crossing_reach`) or moving the statistic of one degenerate at init (`LimitModel.degenerate_at_init`)
beyond float64 rounding (`program.MOVED_TOL`) refuses.

`FirstStep.error` bounds kappa: t-quantile standard errors; the 2V value's particle bias read off V / 2, V and 2V
(`_particle_bias`, under `KAPPA_PARTICLE_BIAS`; refused at K / N >= 1 on V / 2) with its standard error paired over
the same replicas; the ratios' O(1/R) bias (`_stencil`, combined as kappa); and the h^2 term the extrapolation removed
(`FirstStep.step_error`) with its paired standard error, widened by its remainder (`_step_bound`, under
`KAPPA_STEP_EXPANSION`: the expansion of kappa_h in h^2 has coefficients decaying at ratio rho^2 per order, rho the
stencil's largest, no singularity nearer than the recorded ones). A bound reaching kappa refuses.
"""
from __future__ import annotations

import gc
import math
from dataclasses import dataclass, replace

import torch
from scipy import stats

from ..assumptions import KAPPA_PARTICLE_BIAS, KAPPA_STEP_EXPANSION, DataLaw, Stated
from ..errors import DerivationError
from ..init_law import InitLaw
from ..parameterization import Status
from ..sde import Undetermined
from ..torch_ops import ENCODINGS
from ..torch_optim import DEFAULT_EPS
from ..validate import mean_loss
from .compare import ZERO_TOL
from .program import GroupedMatrix, GrownMatrix, LimitModel, LogitsGrow, mark_init
from .atoms import law_atoms
from .reference import _where, has_limit_rule
from .series import Saturated
from .tape import Layout, Node
from .updates import take_unreached

REPLICAS = 8        # replicas per virtual width
VIRTUAL = LimitModel.VIRTUAL    # V; the estimate is read at 2V, its particle bias off V / 2, V and 2V
SAMPLE = LimitModel.SAMPLE // LimitModel.VIRTUAL    # Adam's coordinate sample per unit of V: its O(1/sample) bias
TAIL = 0.00135      # each Student-t term bounds |deviation| at two-sided 0.27% (3 sigma's); the ratio's is approximate
MOVE = 1e-2         # the step h moves the logits by this RMS (to first order, from a pilot); h / 2 beside it


class _Refused(Exception):
    """Why a group's first step has no determined quadratic model."""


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
    ``bias`` the 2V value's particle bias (`_particle_bias`); ``step_error`` (kappa_(h/2) - kappa_h) / 3, the h^2
    term the extrapolation removed; ``ratio_bias`` the ratios' O(1/R) delta-method bias; ``error`` the bound (module
    docstring); ``stated`` what the limit's value rests on; ``reach`` the stencil's largest rho (`_step_bound`)."""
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


def alphabets(graph, base: dict) -> tuple[int, int]:
    """The probe's token alphabet (every id-encoded input's smallest size; 1 without one) and target classes (the
    smallest loss input's)."""
    inputs = [t for t in graph.tensors.values() if t.producer is None]
    return (min((base[t.dims[0].name] for t in inputs if ENCODINGS[t.encoding].from_ids), default=1),
            min(base[t.dims[-1].name] for t in graph.loss_inputs if t.dims))


def probe(graph, base: dict, batch: int, seq_len: int, data: DataLaw, gen: torch.Generator):
    """(tokens, targets, dense inputs) of one probe batch: ids from the tokens' law over `alphabets`' tokens, standard
    normal dense inputs (`reference.limit_data`'s), targets from the targets' law over its classes."""
    inputs = [t for t in graph.tensors.values() if t.producer is None]
    size, classes = alphabets(graph, base)

    def draw(law, size: int, what: str) -> torch.Tensor:
        if law is None:
            return torch.randint(0, size, (batch, seq_len), generator=gen)
        if len(law) != size:
            raise ValueError(f"DataLaw.{what} has {len(law)} entries for {size} classes")
        return torch.multinomial(torch.tensor(law, dtype=torch.float64), batch * seq_len, True,
                                 generator=gen).reshape(batch, seq_len)
    tokens = draw(data.tokens, size, "tokens")
    dense = {t.name: torch.randn(batch, seq_len, *(base[d.name] for d in t.dims), generator=gen, dtype=torch.float64)
             for t in inputs if ENCODINGS[t.encoding].build is None}
    targets = draw(data.targets, classes, "targets")
    return tokens, targets, dense


def _matrices(limit: LimitModel):
    for p in limit.params.values():
        yield from p.members if isinstance(p, GroupedMatrix) else [p] if isinstance(p, GrownMatrix) else []


def _logits(limit: LimitModel) -> list[torch.Tensor]:
    """The loss inputs' r^0 coefficients (0 where absent) of the last forward; growing logits are refused."""
    out = []
    for t in limit.graph.loss_inputs:
        node = limit.values[(t.name, limit._final_layer(t))]
        if node.value.lead is not None and node.value.lead > 0:
            raise _Refused(f"its first step makes the logits {t.name} grow like r^{node.value.lead}")
        if node.axes != ("B", "P", *t.dims):
            raise _Refused(f"loss input {t.name} has the layout {node.axes}: its loss is not read in the limit")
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
    """theta0 + c u on a run stepped once at base constant 1 (``before``: its explicit parameters' values before the
    step): `forward` sets c and reads the held-out rows' logits (``joint``'s from ``held`` on). A step moving the input
    of a rule degenerate at init (`LimitModel.degenerate_at_init`: a normaliser's statistic zero or eps-dominated) is
    refused, with each degeneracy's consequence (`cross_arch_conversion.md` §2, R1 / R2)."""

    def __init__(self, limit: LimitModel, before: dict, joint, held: int):
        self.limit, self.joint, self.held = limit, joint, held
        limit.tape.clear()
        limit.tape.recording = False        # only forwards from here: nothing is differentiated
        self.explicit = {key: (value, limit.params[key].value - value) for key, value in before.items()}
        self.grown = [(m, list(m.updates)) for m in _matrices(limit) if m.updates]

    def forward(self, c: float) -> list[torch.Tensor]:
        for key, (init, delta) in self.explicit.items():
            value = (init + delta.scale(c)).prune()
            mark_init(value, init)
            self.limit.params[key].value = value
        for m, updates in self.grown:
            m.updates = [_Scaled(u, c) for u in updates] if c else []
        tokens, _, inputs = self.joint
        try:
            self.limit.forward(tokens, step=1, inputs=inputs)
        except Saturated as e:
            raise _Refused(f"its first step saturates a bounded map: {e}") from None
        if self.limit.step_refused:
            why = "; ".join(self.limit.step_refused.values())
            raise _Refused(f"its first step leaves what the limit determines: {why}")
        return [x[self.held:] for x in _logits(self.limit)]


@dataclass
class _Replica:
    """One run: the loss at init, the step h, the losses at +-h and +-h/2, and the stencil's largest rho."""
    loss: float
    stated: tuple[Stated, ...]
    step: float
    losses: list
    reach: float


def _stepped(model, group: str, rules: dict, optimizer, betas, virtual: int, seed: int, data: DataLaw, step_batch,
             held_out, atoms: dict) -> tuple:
    """A run stepped once at c = 1 on ``step_batch``: its `_Line` on ``held_out``, there the init logits (flat) and
    loss; refused where ``group``'s gradient flows back through a tensor whose backward the limit could not determine
    (`LimitModel.refuse_backward`), where uniform targets meet class-constant init logits, or where its first step is
    an undamped sign step and some positive-probability batch makes an atom that may move its a (`tp.atoms.law_atoms`,
    kept in ``atoms``; one moving only b refuses the group in `_group`: the particles carry no atom correction or
    bound, `tp.kernel` does). The two batches run as
    one (the step weighs the held-out rows 0): a held-out forward after the step would draw its new directions' fresh
    parts with a kink in c."""
    (tokens, targets, inputs), held = [torch.cat(pair) for pair in zip(step_batch[:2], held_out[:2])] + [
        {name: torch.cat((x, held_out[2][name])) for name, x in step_batch[2].items()}], step_batch[0].shape[0]
    limit = LimitModel(model.graph, model.derivation, rules, optimizer, dict(model.shape.base),
                       dict(model.shape.base_depth), dict(model.shape.ratios), base_lr=1.0, base_eps=DEFAULT_EPS,
                       betas=betas, virtual=virtual, sample=SAMPLE * virtual, seed=seed, data=data)
    take_unreached()
    try:
        limit.forward(tokens, step=0, inputs=inputs)
    except Saturated as e:
        raise _Refused(f"the init forward saturates a bounded map: {e}") from None
    through = [why for name, whys in limit.backward_refused.items() for why, params in whys.items()
               if group in (limit.behind(name) if params is None else params)]
    if through:
        raise _Refused(f"its gradient flows back through what the limit refuses: {'; '.join(through)}")
    init = [x[held:].clone() for x in _logits(limit)]
    if _uniform_targets(data) and _class_constant(init):
        raise _Refused(_NO_GRADIENT)
    loss = mean_loss(limit.graph, init, targets[held:], tokens.shape[0] - held)
    weights = torch.zeros(tokens.shape[:2], dtype=torch.float64)
    weights[:held] = 1 / weights[:held].numel()
    limit.backward(targets, weights, release=True)
    before = {key: p.value for key, p in limit.params.items()
              if isinstance(p, Node) and limit.hyper[key.rsplit("__", 1)[0]].transform is not None}
    limit.step(1)
    if group in limit.sign_steps:
        if group not in atoms:
            atoms[group] = law_atoms(limit, group, data, held, tokens.shape[1])
        if atoms[group][0]:
            raise _Refused(f"an undamped sign step: {atoms[group][0]}")
    line = _Line(limit, before, (tokens, targets, inputs), held)
    return line, _flat(init), loss.item()


def _pilot(line: _Line, f0: torch.Tensor) -> float:
    """The step h (`MOVE`), read on the run itself at c = 1 and then at its first estimate (the later forwards are
    conditioned on these, one sample path); refused where the step does not move the logits at leading order."""
    moved = _flat(line.forward(1.0))
    if _rms(moved - f0) <= ZERO_TOL * _rms(moved):
        raise _Refused("its first step does not move the logits at leading order (a -> 0 in the limit)")
    step = MOVE / _rms(moved - f0)
    return step * MOVE / _rms(_flat(line.forward(step)) - f0)


def _admissible(line: _Line, c: float) -> tuple[list[torch.Tensor], float]:
    """The forward at c and its largest rho, refused where its change leaves a rule's smooth region
    (`LimitModel.smooth_reach` at 1: its nearest singularity in c, `cross_arch_conversion.md` §2 R3):
    outside it no step is admissible."""
    logits = line.forward(c)
    left = [f"{name} (reach {r:.3g})" for name, r in line.limit.smooth_reach.items() if not r < 1]
    if left:
        raise _Refused(f"no admissible step: at c = {c:.3g} its change leaves the smooth region of {', '.join(left)}, "
                       "where the loss along it is not analytic in c")
    return logits, max(line.limit.smooth_reach.values(), default=0.0)


def _replica(line: _Line, f0: torch.Tensor, loss: float, step: float) -> _Replica:
    """The run at +-h and +-h/2, after checking that the forward at c = 0 reproduces the init logits; refused where the
    limit could not determine something."""
    limit, targets = line.limit, line.joint[1][line.held:]
    if _rms(_flat(line.forward(0.0)) - f0) > ZERO_TOL * _rms(f0):
        raise _Refused("the forward at the init parameters does not reproduce the init logits (a random op draws "
                       "afresh): the loss is not a smooth function of c")
    losses, reach = [], 0.0
    for c in (step, step / 2):
        pair = [_admissible(line, s) for s in (c, -c)]
        losses.append([mean_loss(limit.graph, x, targets, targets.shape[0]).item() for x, _ in pair])
        reach = max(reach, *(r for _, r in pair))
    scoped = {why for whys in limit.backward_refused.values() for why in whys}
    issues = [i for i in limit.issues if i not in scoped]
    issues += [f"a damping regime starts only beyond width ratio {x:g}" for x in take_unreached()]
    if issues:
        raise _Refused(f"the limit reports: {'; '.join(issues)}")
    return _Replica(loss, tuple(dict.fromkeys(s for _, s in limit.stated)), step, losses, reach)


def _run(model, group: str, rules: dict, optimizer, betas, virtual: int, seed: int, data: DataLaw, batches,
         step: float | None, atoms: dict) -> _Replica:
    """One replica (the step ``step``, or the pilot's): its run is released on return, so no two are alive at once."""
    line, f0, loss = _stepped(model, group, rules, optimizer, betas, virtual, seed, data, *batches, atoms)
    replica = _replica(line, f0, loss, _pilot(line, f0) if step is None else step)
    del line
    gc.collect()
    return replica


def _differences(runs: list[_Replica], i: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Per replica, a and b by central differences at the step h / 2^i."""
    h = [r.step / 2 ** i for r in runs]
    a = [(r.losses[i][1] - r.losses[i][0]) / (2 * c) for r, c in zip(runs, h)]
    b = [(r.losses[i][0] - 2 * r.loss + r.losses[i][1]) / c ** 2 for r, c in zip(runs, h)]
    return torch.tensor(a, dtype=torch.float64), torch.tensor(b, dtype=torch.float64)


def _ratio(a: torch.Tensor, b: torch.Tensor) -> tuple[float, torch.Tensor]:
    """(E[b] / E[a], its influence per replica: the delta method's linearisation); refused without a quadratic
    optimum."""
    mean_a, mean_b = a.mean().item(), b.mean().item()
    if not (mean_a > 0 and mean_b > 0):
        raise _Refused(f"no quadratic optimum along its first step (E[a] {mean_a:g}, E[b] {mean_b:g})")
    kappa = mean_b / mean_a
    return kappa, (b - kappa * a) / mean_a


def _stencil(a: torch.Tensor, b: torch.Tensor) -> tuple[float, torch.Tensor, float]:
    """`_ratio`'s (kappa, influence) and the ratio's bias E[b-bar / a-bar] - E[b] / E[a] to second order in the replica
    means, (kappa Var a-bar - Cov(a-bar, b-bar)) / a-bar^2 = -Cov(a, influence) / (a-bar R)."""
    kappa, psi = _ratio(a, b)
    cov = torch.cov(torch.stack((a, b)))
    return kappa, psi, ((kappa * cov[0, 0] - cov[0, 1]) / (a.mean() ** 2 * len(a))).item()


def _se(influence: torch.Tensor) -> float:
    return influence.std().item() / math.sqrt(len(influence))


def _richardson(stencils) -> tuple:
    """(kappa, its influence per replica, its ratio bias, the step error, its se) of per-replica (a, b) at h and h/2:
    kappa = (4 kappa_(h/2) - kappa_h) / 3, influence and ratio bias combined alike; the step error is the h^2 term it
    removes, (kappa_(h/2) - kappa_h) / 3, its se from the paired influences."""
    (k0, psi0, bias0), (k1, psi1, bias1) = (_stencil(a, b) for a, b in stencils)
    return (4 * k1 - k0) / 3, (4 * psi1 - psi0) / 3, (4 * bias1 - bias0) / 3, (k1 - k0) / 3, _se((psi1 - psi0) / 3)


def _estimate(runs: list[_Replica]) -> tuple:
    """(`_richardson`'s kappa, influence and ratio bias, a and b per replica Richardson-extrapolated, the step error,
    its se) of the stencils at h and h/2."""
    (a0, b0), (a1, b1) = stencils = _differences(runs, 0), _differences(runs, 1)
    kappa, psi, ratio_bias, step_error, step_se = _richardson(stencils)
    return kappa, psi, (4 * a1 - a0) / 3, (4 * b1 - b0) / 3, ratio_bias, step_error, step_se


def _step_bound(term: float, reach: float) -> float:
    """``term`` (a bound on the h^2 term T the extrapolation removed) plus the remainder beyond it. With kappa_h =
    kappa + sum_j k_j h^(2j), |k_j h^(2j)| <= rho^(2j-2) K, K = |k_1 h^2| (module docstring), q = rho^2 / (1 - rho^2):
    T = sum_j k_j h^(2j) (4^-j - 1) / 3 gives |T| >= K / 4 - K q / 3, and Richardson leaves
    sum_(j>=2) k_j h^(2j) (4^(1-j) - 1) / 3, at most K q / 3; so T and it total at most 3 |T| / (3 - 4 q). Refused at
    rho^2 >= 3/7, where T no longer bounds K."""
    q = reach ** 2 / (1 - reach ** 2)
    if 4 * q >= 3:
        raise _Refused(f"its stencil reaches rho {reach:.3g} of the way to a singularity: at rho^2 >= 3/7 the removed "
                       "h^2 term no longer bounds the step's remainder")
    return 3 * term / (3 - 4 * q)


def _particle_ratio(graph, base: dict, virtual: int) -> float:
    """x = K / N (`KAPPA_PARTICLE_BIAS`): a loss input's classes over the particles at ``virtual`` of the growing dims
    its readout sums (the first op upstream of it whose inputs carry a growing dim its output lacks), over which the
    readout Gram m R R^T is a particle average; the largest over loss inputs, 0 without such a sum. `_group` refuses
    at x >= 1 on V / 2: there the readout's Wishart term alone (the K-linear part of kappa's K-affine 1/N coefficients,
    P86; exactly 1 + K / N on E b, P77b (40)) moves E b by x >= 1, so the series in 1/N is no expansion."""
    ratios = [0.0]
    for logits in graph.loss_inputs:
        t = logits
        while t.producer is not None and not (
                summed := {d for x in t.producer.inputs for d in x.dims if Layout.grows(d)} - set(t.dims)):
            t = t.producer.inputs[0]
        if t.producer is not None:
            ratios.append(base[logits.dims[-1].name] / math.prod(round(base[d.name] * virtual) for d in summed))
    return max(ratios)


def _particle_bias(kappas: list):
    """The 2V value's particle bias from kappa at V/2, V, 2V (`KAPPA_PARTICLE_BIAS`): with kappa_N = kappa (1 + c1 / N
    + c2 / N^2 + c3 / N^3 + ...), (8 kappa_2V - 6 kappa_V + kappa_(V/2)) / 3 cancels c1 and c2, so kappa_2V minus it,
    (6 kappa_V - kappa_(V/2) - 5 kappa_2V) / 3, is the bias up to -kappa c3 / V^3 + O(V^-4)."""
    half, single, double = kappas
    return (6 * single - half - 5 * double) / 3


def _group(model, h: str, optimizer, betas, batch, seq_len, data, replicas, virtual, seed) -> FirstStep:
    x = _particle_ratio(model.graph, model.shape.base, virtual // 2)
    if x >= 1:
        raise _Refused(f"too few particles for the readout Gram: K / N = {x:.3g} >= 1 at virtual {virtual // 2} (the "
                       "readout's Wishart term alone moves E b by K / N there: no expansion in 1 / N, "
                       "KAPPA_PARTICLE_BIAS)")
    rules = {name: rule if name == h else replace(rule, lr=None) for name, rule in model.rules.items()}
    estimates, step, atoms = [], None, {}
    for v in (virtual // 2, virtual, 2 * virtual):    # the same replicas at each: the particle bias's se is paired
        runs = []
        for r in range(seed, seed + replicas):
            gen = torch.Generator().manual_seed(r)
            batches = [probe(model.graph, model.shape.base, batch, seq_len, data, gen) for _ in range(2)]
            runs.append(_run(model, h, rules, optimizer, betas, v, r, data, batches, step, atoms))
            step = runs[0].step
        if atoms.get(h, (None, None))[1]:     # the particles carry no atom correction or bound: b, hence kappa
            raise _Refused(f"an undamped sign step: {atoms[h][1]}")
        estimates.append((runs, *_estimate(runs)))
    runs, kappa, psi, a, b, ratio_bias, step_error, step_se = estimates[-1]
    bias = _particle_bias([k for _, k, *_ in estimates])
    z = float(stats.t.ppf(1 - TAIL, replicas - 1))
    reach = max(r.reach for run, *_ in estimates for r in run)
    se, bias_se = _se(psi), _se(_particle_bias([p for _, _, p, *_ in estimates]))
    error = (z * se + abs(bias) + z * bias_se + abs(ratio_bias)
             + _step_bound(abs(step_error) + z * step_se, reach))
    if error >= kappa:
        raise _Refused(f"kappa {kappa:.6g} is within its error bound {error:.3g} of 0 (se {se:.2g}, particle bias "
                       f"{bias:.3g} +- {bias_se:.2g} from virtual {virtual // 2} to {2 * virtual}, ratio bias "
                       f"{ratio_bias:.2g}, step error {step_error:.3g} +- {step_se:.2g})")
    stated = tuple(dict.fromkeys((*(s for run in runs for s in run.stated), KAPPA_STEP_EXPANSION,
                                  KAPPA_PARTICLE_BIAS)))
    return FirstStep(kappa, se, a.mean().item(), a.std().item() / math.sqrt(len(a)), b.mean().item(),
                     bias, step_error, ratio_bias, error, stated, reach)


def unrun(model) -> str:
    """Why the limit's conventions are not ``model``'s ('' where they are): no derivation, unit scaling, a non-Gaussian
    init law or a base std."""
    why = ["the model carries no derivation"] if model.derivation is None else []
    why += [f"the model's {name} is not what the limit runs" for name, differs in (
        ("unit scaling", model.unit), ("init law", model.init_law is not InitLaw.GAUSSIAN),
        ("base std", bool(model.base_std))) if differs]
    return "; ".join(why)


def first_steps(model, optimizer, *, betas: tuple[float, float], batch: int, seq_len: int, data: DataLaw,
                replicas: int = REPLICAS, virtual: int = VIRTUAL, seed: int = 0,
                groups=None) -> dict[str, FirstStep | Undetermined]:
    """Every stepped group's (of ``groups``, default all) `FirstStep` (module docstring) of a `torch_model.GraphModel`
    rendered for ``optimizer``, or why it is undetermined. Adam's eps is what `EngineOptimizer` runs, `DEFAULT_EPS`
    times the rule's (in the limit: vanishing, held or dominating by its width exponent against the gradient's).
    ``batch`` x ``seq_len``: the probe batch, drawn from ``data`` per replica; uniform targets with class-constant init
    logits refuse a group (`_NO_GRADIENT`); replica seeds ``seed`` onwards (``replicas``, the same at V / 2, V and 2V),
    shared by the model's groups."""
    if replicas < 2:
        raise ValueError("the standard error needs at least two replicas")
    if virtual < 2 or virtual % 2:
        raise ValueError("the particle bias reads V / 2: an even virtual width")
    probe(model.graph, model.shape.base, batch, seq_len, data, torch.Generator())   # its laws fit
    groups = [name for name, rule in model.rules.items()
              if rule.status is Status.STEPPED and (groups is None or name in groups)]
    why = "; ".join([f"op {op.kind} {op.output.name} has no limit rule" for op in model.graph.ops
                     if not has_limit_rule(op.kind)] + ([unrun(model)] if unrun(model) else []))
    if why:
        return {h: Undetermined(f"the limit does not run this model: {why}") for h in groups}
    found = {}
    for h in groups:
        try:
            found[h] = _group(model, h, optimizer, betas, batch, seq_len, data, replicas, virtual, seed)
        except _Refused as e:
            found[h] = Undetermined(str(e))
        except (NotImplementedError, ValueError, DerivationError) as e:
            found[h] = Undetermined(f"the limit refuses ({type(e).__name__} at {_where(e)}): {e}")
        except LogitsGrow as e:
            found[h] = Undetermined(f"the limit refuses: {e}")
    return found


@dataclass(frozen=True)
class Executed:
    """The executed first step's quadratic model at one finite width: ``kappa`` (`_richardson`'s) with standard error
    ``se``, ``a`` = E[a] and ``b`` = E[b] (Richardson-extrapolated) with ``a_se``, ``b_se``; ``gn`` = E of b's
    Gauss-Newton part fdot^T (d^2 loss / d logits^2) fdot (b - gn its network-curvature part) with ``gn_se``."""
    kappa: float
    se: float
    a: float
    a_se: float
    b: float
    b_se: float
    gn: float
    gn_se: float


def executed(model, optimizer, group: str, *, betas: tuple[float, float], batch: int, seq_len: int, seeds,
             data: DataLaw) -> Executed:
    """`first_steps`' estimator on the executed model at ``model``'s shape (a `torch_model.GraphModel` rebuilt per
    seed in float64, stepped by `torch_optim.EngineOptimizer`): per seed a fresh init, a step batch and a held-out
    batch, ``group`` alone stepped at base constant 1, a and b by central differences at h (`MOVE`, piloted on the
    first seed and shared) and h / 2, kappa Richardson-extrapolated as there (`_richardson`), b's Gauss-Newton part
    from the held-out logits' slope on the same stencil, Richardson-extrapolated alike; refused (ValueError)
    without a quadratic optimum or under uniform targets with class-constant init logits (`_NO_GRADIENT`)."""
    from ..torch_model import GraphModel, param_groups
    from ..torch_optim import EngineOptimizer
    stencils, gns, h = [], [], None
    for seed in seeds:
        torch.manual_seed(seed)
        net = GraphModel(model.graph, model.derivation, model.rules, model.shape).double()
        gen = torch.Generator().manual_seed(seed)
        (tokens, targets, inputs), held_out = [probe(model.graph, model.shape.base, batch, seq_len,
                                                     data, gen) for _ in range(2)]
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

        def loss(logits: list[torch.Tensor]) -> torch.Tensor:
            return mean_loss(model.graph, logits, held_out[1], batch)
        logits = at(0.0)
        if h is None:
            if _uniform_targets(data) and _class_constant(logits):
                raise ValueError(_NO_GRADIENT)
            f0 = _flat(logits)
            h = MOVE / _rms(_flat(at(1.0)) - f0)
            h *= MOVE / _rms(_flat(at(h)) - f0)
        zero, rows, slopes = loss(logits).item(), [], []
        for c in (h, h / 2):
            up, down = at(c), at(-c)
            plus, minus = loss(up).item(), loss(down).item()
            rows.append(((minus - plus) / (2 * c), (plus - 2 * zero + minus) / c ** 2))
            slopes.append((_flat(up) - _flat(down)) / (2 * c))
        stencils.append(rows)
        gns.append(_gauss_newton(loss, logits, (4 * slopes[1] - slopes[0]) / 3))
    (a0, b0), (a1, b1) = stencils = torch.tensor(stencils, dtype=torch.float64).permute(1, 2, 0)
    try:
        kappa, psi, *_ = _richardson(stencils)
    except _Refused as e:
        raise ValueError(str(e)) from None
    a, b, gn = (4 * a1 - a0) / 3, (4 * b1 - b0) / 3, torch.tensor(gns, dtype=torch.float64)
    return Executed(kappa, _se(psi), a.mean().item(), _se(a), b.mean().item(), _se(b), gn.mean().item(), _se(gn))


def _gauss_newton(loss, logits: list[torch.Tensor], fdot: torch.Tensor) -> float:
    """fdot^T (d^2 loss / d logits^2) fdot at ``logits`` (fdot flat, `_flat`'s order)."""
    sizes = [y.numel() for y in logits]

    def flat_loss(flat: torch.Tensor) -> torch.Tensor:
        return loss([x.reshape(y.shape) for x, y in zip(flat.split(sizes), logits)])
    _, hv = torch.autograd.functional.hvp(flat_loss, _flat(logits), fdot)
    return (hv @ fdot).item()
