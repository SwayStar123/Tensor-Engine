"""The first-step quadratic model of the loss in the Tensor Programs limit (`assumptions.KAPPA_AT_INIT`).

L_h(c): the mean cross-entropy (`validate.mean_loss`) on a probe batch after group h alone takes its first optimizer
step at base constant c from init, every other group frozen; a_h = -L_h'(0), b_h = L_h''(0) (the full second
derivative), of the logits' r^0 coefficients in the width limit (`program.LimitModel`) at fixed batch, positions,
depth and vocabulary. kappa_h = E[b_h] / E[a_h] over replicas (init law, particles, probe batch) with its delta-method
standard error, at virtual widths V and 2V.

Every limit update is linear in its lr (Adam's and Muon's normalised directions do not depend on it), so a run steps h
once at c = 1 and evaluates the forward at theta0 + c u (`_Line`). Separate runs per c are not smooth in c: a Gaussian
matrix draws the fresh part of a changed input as noise times the root of its residual Gram matrix, |c| times one draw,
a kink at 0. On one run each forward is conditioned on the earlier ones (a joint sample of the limit, in which -c
mirrors c), so the evaluations lie on one sample path, smooth in c up to residuals below `gaussian.PINV_RTOL`, dropped
at every point. Derivatives: central differences at h and h/2, Richardson-extrapolated. h is not taken small: an op
smooth only off a null set (a ReLU's kink, a normaliser near a vanishing input) makes the particles' L(c) smooth only
on average, which needs steps moving the logits by a small, not tiny, fraction (`MOVE`); the h^2 term Richardson
removes is reported (`FirstStep.step_error`).

The error bound (`FirstStep.error`): Z standard errors (the replica scatter at fixed V) plus |kappa_V - kappa_2V| (the
2V value's O(1/V) particle bias, read off its halving, `docs/research/cross_arch_conversion.md` §2) plus |step_error|.
A group whose bound reaches kappa itself has no determined kappa and is refused. The approximations the limit rests on
are carried (`FirstStep.stated`); what it could not determine refuses.
"""
from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass, replace

import torch

from ..assumptions import DataLaw, Stated
from ..errors import DerivationError
from ..init_law import InitLaw
from ..parameterization import Status
from ..sde import Undetermined
from ..torch_ops import ENCODINGS
from ..torch_optim import DEFAULT_EPS
from ..validate import mean_loss
from .compare import ZERO_TOL
from .program import GroupedMatrix, GrownMatrix, LimitModel, mark_init
from .reference import _where, has_limit_rule
from .series import Saturated
from .tape import Node
from .updates import take_unreached

REPLICAS = 8        # replicas per virtual width
VIRTUAL = LimitModel.VIRTUAL    # V; the estimate is read at 2V
SAMPLE = LimitModel.SAMPLE // LimitModel.VIRTUAL    # Adam's coordinate sample per unit of V: its O(1/sample) bias
Z = 3.0             # the error bound's standard errors: two-sided 0.27% under Gaussian scatter
MOVE = 1e-2         # the step h moves the logits by this RMS (to first order, from a pilot); h / 2 beside it


class _Refused(Exception):
    """Why a group's first step has no determined quadratic model."""


@dataclass(frozen=True)
class FirstStep:
    """A group's first-step quadratic model at virtual width 2V (Richardson-extrapolated in the step): ``a``, ``b`` the
    replica means, ``a_se`` E[a]'s standard error, ``kappa`` = b / a with standard error ``se``; ``cosine`` = E[a] /
    sqrt(E|dL/df|^2 E|f'(0)|^2), a diagnostic; ``bias`` kappa at V minus at 2V (the 2V value's O(1/V) bias);
    ``step_error`` (kappa at h/2 minus at h) / 3, the h^2 term the extrapolation removed; ``error`` the bound Z se +
    |bias| + |step_error| (module docstring); ``stated`` what the limit's value rests on."""
    kappa: float
    se: float
    a: float
    a_se: float
    b: float
    cosine: float
    bias: float
    step_error: float
    error: float
    stated: tuple[Stated, ...]


def probe(graph, base: dict, batch: int, seq_len: int, data: DataLaw, gen: torch.Generator):
    """(tokens, targets, dense inputs) of one probe batch: ids from the tokens' law below every id-encoded input's size,
    standard normal dense inputs (`reference.limit_data`'s), targets from the targets' law over the smallest loss
    input's classes."""
    inputs = [t for t in graph.tensors.values() if t.producer is None]

    def draw(law, size: int, what: str) -> torch.Tensor:
        if law is None:
            return torch.randint(0, size, (batch, seq_len), generator=gen)
        if len(law) != size:
            raise ValueError(f"DataLaw.{what} has {len(law)} entries for {size} classes")
        return torch.multinomial(torch.tensor(law, dtype=torch.float64), batch * seq_len, True,
                                 generator=gen).reshape(batch, seq_len)
    tokens = draw(data.tokens, min((base[t.dims[0].name] for t in inputs if ENCODINGS[t.encoding].from_ids),
                                   default=1), "tokens")
    dense = {t.name: torch.randn(batch, seq_len, *(base[d.name] for d in t.dims), generator=gen, dtype=torch.float64)
             for t in inputs if ENCODINGS[t.encoding].build is None}
    targets = draw(data.targets, min(base[t.dims[-1].name] for t in graph.loss_inputs if t.dims), "targets")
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


def _zero_norm_inputs(limit: LimitModel) -> list:
    """The (tensor, layer) keys of the normalisers' inputs exactly zero in the last forward."""
    names = {op.inputs[0].name for op in limit.graph.ops if op.kind == "norm"}
    return [key for key, node in limit.values.items() if key[0] in names and node.value.is_zero]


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
    step): `forward` sets c and reads the logits. A step moving a normaliser's input exactly zero at init (``zero``)
    is refused: the loss along it is eps-dominated, b ~ 1 / eps (`cross_arch_conversion.md` §2, R1 / R2)."""

    def __init__(self, limit: LimitModel, before: dict, probe_batch, zero: list):
        self.limit, self.probe, self.zero = limit, probe_batch, zero
        self.explicit = {key: (value, limit.params[key].value - value) for key, value in before.items()}
        self.grown = [(m, list(m.updates)) for m in _matrices(limit) if m.updates]

    def forward(self, c: float) -> list[torch.Tensor]:
        for key, (init, delta) in self.explicit.items():
            value = (init + delta.scale(c)).prune()
            mark_init(value, init)
            self.limit.params[key].value = value
        for m, updates in self.grown:
            m.updates = [_Scaled(u, c) for u in updates] if c else []
        tokens, _, inputs = self.probe
        try:
            self.limit.forward(tokens, step=1, inputs=inputs)
        except Saturated as e:
            raise _Refused(f"its first step saturates a bounded map: {e}") from None
        moved = [f"{name} (layer {layer})" for name, layer in self.zero if not self.limit.values[name, layer].value.is_zero]
        if moved:
            raise _Refused(f"its first step moves a normaliser's input exactly zero at init ({', '.join(moved)}): the "
                           "loss along it is eps-dominated (b ~ 1 / eps)")
        return _logits(self.limit)


@dataclass
class _Replica:
    """One run: the loss and its gradient on the logits at init, the step h, and at h and h/2 the losses and the logits
    at +-c."""
    loss: float
    grad_sq: float
    stated: tuple[Stated, ...]
    step: float
    losses: list
    logits: list


def _stepped(model, rules: dict, optimizer, betas, virtual: int, seed: int, probe_batch) -> tuple:
    """A run stepped once at c = 1 on its probe batch: its `_Line`, the init logits (flat), loss and gradient."""
    tokens, targets, inputs = probe_batch
    limit = LimitModel(model.graph, model.derivation, rules, optimizer, dict(model.shape.base),
                       dict(model.shape.base_depth), dict(model.shape.ratios), base_lr=1.0, base_eps=DEFAULT_EPS,
                       betas=betas, virtual=virtual, sample=SAMPLE * virtual, seed=seed)
    take_unreached()
    try:
        limit.forward(tokens, step=0, inputs=inputs)
    except Saturated as e:
        raise _Refused(f"the init forward saturates a bounded map: {e}") from None
    zero = _zero_norm_inputs(limit)
    init = [x.clone().requires_grad_() for x in _logits(limit)]
    loss = mean_loss(limit.graph, init, targets, tokens.shape[0])
    grad = torch.autograd.grad(loss, init)
    limit.backward(targets)
    before = {key: p.value for key, p in limit.params.items()
              if isinstance(p, Node) and limit.hyper[key.rsplit("__", 1)[0]].transform is not None}
    limit.step(1)
    return _Line(limit, before, probe_batch, zero), _flat([x.detach() for x in init]), loss.item(), _flat(grad)


def _pilot(line: _Line, f0: torch.Tensor) -> float:
    """The step h (`MOVE`), read on a copy of the run at c = 1 and then at its first estimate; refused
    where the step does not move the logits at leading order."""
    pilot = deepcopy(line)
    moved = _flat(pilot.forward(1.0))
    if _rms(moved - f0) <= ZERO_TOL * _rms(moved):
        raise _Refused("its first step does not move the logits at leading order (a -> 0 in the limit)")
    step = MOVE / _rms(moved - f0)
    return step * MOVE / _rms(_flat(pilot.forward(step)) - f0)


def _replica(line: _Line, f0: torch.Tensor, loss: float, grad: torch.Tensor, step: float) -> _Replica:
    """The run at +-h and +-h/2, after checking that the forward at c = 0 reproduces the init logits."""
    limit, (tokens, targets, _) = line.limit, line.probe
    if _rms(_flat(line.forward(0.0)) - f0) > ZERO_TOL * _rms(f0):
        raise _Refused("the forward at the init parameters does not reproduce the init logits (a random op draws "
                       "afresh): the loss is not a smooth function of c")
    losses, logits = [], []
    for c in (step, step / 2):
        pair = [line.forward(s) for s in (c, -c)]
        losses.append([mean_loss(limit.graph, x, targets, tokens.shape[0]).item() for x in pair])
        logits.append([_flat(x) for x in pair])
    issues = limit.issues + [f"a damping regime starts only beyond width ratio {x:g}" for x in take_unreached()]
    if issues:
        raise _Refused(f"the limit reports: {'; '.join(issues)}")
    return _Replica(loss, grad.pow(2).sum().item(), tuple(dict.fromkeys(s for _, s in limit.stated)), step, losses,
                    logits)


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


def _se(influence: torch.Tensor) -> float:
    return influence.std().item() / math.sqrt(len(influence))


def _estimate(runs: list[_Replica]) -> tuple:
    """(kappa, se, a, b per replica, the step error) Richardson-extrapolated from h and h/2; the step error is the h^2
    term it removes, (kappa at h/2 - kappa at h) / 3."""
    (a0, b0), (a1, b1) = _differences(runs, 0), _differences(runs, 1)
    a, b = (4 * a1 - a0) / 3, (4 * b1 - b0) / 3
    kappa, psi = _ratio(a, b)
    return kappa, _se(psi), a, b, (_ratio(a1, b1)[0] - _ratio(a0, b0)[0]) / 3


def _group(model, h: str, optimizer, betas, batch, seq_len, data, replicas, virtual, seed) -> FirstStep:
    rules = {name: rule if name == h else replace(rule, lr=None) for name, rule in model.rules.items()}
    estimates = []
    for v, offset in ((virtual, 0), (2 * virtual, replicas)):
        runs, step = [], None
        for r in range(seed + offset, seed + offset + replicas):
            batch_r = probe(model.graph, model.shape.base, batch, seq_len, data, torch.Generator().manual_seed(r))
            line, f0, loss, grad = _stepped(model, rules, optimizer, betas, v, r, batch_r)
            step = _pilot(line, f0) if step is None else step
            runs.append(_replica(line, f0, loss, grad, step))
        estimates.append((runs, *_estimate(runs)))
    (_, k_v, *_), (runs, kappa, se, a, b, step_error) = estimates
    error = Z * se + abs(k_v - kappa) + abs(step_error)
    if error >= kappa:
        raise _Refused(f"kappa {kappa:.6g} is within its error bound {error:.3g} of 0 ({Z:g} se {se:.2g}, particle bias "
                       f"{k_v - kappa:.3g} from virtual {virtual} to {2 * virtual}, step error {step_error:.3g}): the loss "
                       "is not resolved as quadratic along the step")
    slopes = [(4 * (r.logits[1][0] - r.logits[1][1]) / (r.step / 2) - (r.logits[0][0] - r.logits[0][1]) / r.step) / 6
              for r in runs]          # f'(0) per replica, Richardson-extrapolated
    norm_sq = sum(s.pow(2).sum().item() for s in slopes) / len(slopes)
    cosine = a.mean().item() / math.sqrt(sum(r.grad_sq for r in runs) / len(runs) * norm_sq)
    stated = tuple(dict.fromkeys(s for run in runs for s in run.stated))
    return FirstStep(kappa, se, a.mean().item(), a.std().item() / math.sqrt(len(a)), b.mean().item(), cosine,
                     k_v - kappa, step_error, error, stated)


def first_steps(model, optimizer, *, betas: tuple[float, float], batch: int, seq_len: int, data: DataLaw | None = None,
                replicas: int = REPLICAS, virtual: int = VIRTUAL, seed: int = 0,
                groups=None) -> dict[str, FirstStep | Undetermined]:
    """Every stepped group's (of ``groups``, default all) `FirstStep` (module docstring) of a `torch_model.GraphModel`
    rendered for ``optimizer``, or why it is undetermined. Adam's eps is what `EngineOptimizer` runs, `DEFAULT_EPS`
    times the rule's (in the limit: vanishing, held or dominating by its width exponent against the gradient's).
    ``batch`` x ``seq_len``: the probe batch, drawn from ``data`` (default uniform) per replica; replica seeds ``seed``
    onwards (2 ``replicas``), shared by the model's groups."""
    if replicas < 2:
        raise ValueError("the standard error needs at least two replicas")
    groups = [name for name, rule in model.rules.items()
              if rule.status is Status.STEPPED and (groups is None or name in groups)]
    unrun = [f"op {op.kind} {op.output.name} has no limit rule" for op in model.graph.ops
             if not has_limit_rule(op.kind)]
    if model.derivation is None:
        unrun.append("the model carries no derivation")
    unrun += [f"the model's {name} is not what the limit runs" for name, differs in (
        ("unit scaling", model.unit), ("init law", model.init_law is not InitLaw.GAUSSIAN),
        ("base std", bool(model.base_std))) if differs]
    if unrun:
        return {h: Undetermined(f"the limit does not run this model: {'; '.join(unrun)}") for h in groups}
    found = {}
    for h in groups:
        try:
            found[h] = _group(model, h, optimizer, betas, batch, seq_len, data or DataLaw(), replicas, virtual, seed)
        except _Refused as e:
            found[h] = Undetermined(str(e))
        except (NotImplementedError, ValueError, DerivationError) as e:
            found[h] = Undetermined(f"the limit refuses ({type(e).__name__} at {_where(e)}): {e}")
        except RuntimeError as e:   # growing logits at init (`LimitModel.backward`)
            if "grow like" not in str(e):
                raise
            found[h] = Undetermined(str(e))
    return found


@dataclass(frozen=True)
class Executed:
    """The executed first step's quadratic model at one finite width: ``kappa`` = E[b] / E[a] with standard error
    ``se``, ``a`` = E[a] with ``a_se``."""
    kappa: float
    se: float
    a: float
    a_se: float


def executed(model, optimizer, group: str, *, betas: tuple[float, float], batch: int, seq_len: int, seeds,
             data: DataLaw | None = None) -> Executed:
    """`first_steps`' estimator on the executed model at ``model``'s shape (a `torch_model.GraphModel` rebuilt per
    seed in float64, stepped by `torch_optim.EngineOptimizer`): per seed a fresh init and probe batch, ``group`` alone
    stepped at base constant 1, a and b by central differences at h (`MOVE`, from a pilot) and h / 2,
    Richardson-extrapolated; refused (ValueError) without a quadratic optimum."""
    from ..torch_model import GraphModel, param_groups
    from ..torch_optim import EngineOptimizer
    a, b = [], []
    for seed in seeds:
        torch.manual_seed(seed)
        net = GraphModel(model.graph, model.derivation, model.rules, model.shape).double()
        tokens, targets, inputs = probe(model.graph, model.shape.base, batch, seq_len, data or DataLaw(),
                                        torch.Generator().manual_seed(seed))

        def logits(c: float | None = None) -> list[torch.Tensor]:
            if c is not None:
                for k, p in net.params.items():
                    p.copy_(before[k] + c * step[k])
            return net(tokens, inputs=inputs or None)[0]

        def at(c: float) -> torch.Tensor:
            with torch.no_grad():
                return _flat(logits(c))

        def loss(c: float) -> float:
            with torch.no_grad():
                return mean_loss(model.graph, logits(c), targets, batch).item()
        mean_loss(model.graph, logits(), targets, batch).backward()
        before = {k: p.detach().clone() for k, p in net.params.items()}
        EngineOptimizer([g for g in param_groups(net, 1.0, DEFAULT_EPS, optimizer=optimizer, base_betas=betas)
                         if g["name"].rsplit("__", 1)[0] == group]).step()
        step = {k: net.params[k].detach() - before[k] for k in before}
        f0 = at(0.0)
        h = MOVE / _rms(at(1.0) - f0)
        h *= MOVE / _rms(at(h) - f0)
        zero, rows = loss(0.0), []
        for c in (h, h / 2):
            plus, minus = loss(c), loss(-c)
            rows.append(((minus - plus) / (2 * c), (plus - 2 * zero + minus) / c ** 2))
        a.append((4 * rows[1][0] - rows[0][0]) / 3)
        b.append((4 * rows[1][1] - rows[0][1]) / 3)
    a, b = torch.tensor(a, dtype=torch.float64), torch.tensor(b, dtype=torch.float64)
    try:
        kappa, psi = _ratio(a, b)
    except _Refused as e:
        raise ValueError(str(e)) from None
    return Executed(kappa, _se(psi), a.mean().item(), a.std().item() / math.sqrt(len(a)))
