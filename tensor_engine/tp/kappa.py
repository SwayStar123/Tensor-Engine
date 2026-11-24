"""The first-step quadratic model of the loss in the Tensor Programs limit (`assumptions.KAPPA_AT_INIT`,
`docs/research/cross_arch_conversion.md` §2).

L_h(c): the mean cross-entropy on a held-out probe batch after group h alone takes its first optimizer step (on an
independent batch) at base constant c from init; a_h = -L_h'(0), b_h = L_h''(0) in the width limit
(`program.LimitModel`) at fixed batch, positions, depth and vocabulary K. kappa = E[b] / E[a] over replicas.

The readout is taken to its width limit before any particle (P115 §1, `KAPPA_LIMIT_READOUT`): the init logits vanish,
the residual is r0 = 1/K - e_y, the Hessian H0 = I/K - 1 1^T/K^2, and b = fdot^T H0 fdot + r0^T fddot (the network
curvature, from the stencil's second differences, `_replica`; 0 in the limit unless a decay moves the init) plus the
finite-K term b_perp of the readout rows outside the step residuals' span (`_perp`). A run carries no K-sized array
(`_classes`); the step's targets are integrated under SGD, else sampled. b reads fdot's square as the product of two
independent particle halves (`_Line._halves`), so no readout Wishart self-term. The hidden law's population statistics
stay particle-biased: their 1/V series is read from virtual widths V/2, V and 2V (`_particle`, `KAPPA_PARTICLE_BIAS`).

Every limit update is linear in its lr, as is decoupled weight decay (`EngineOptimizer`'s), so a run steps once at
c = 1 and evaluates theta0 + c (u - k theta0) (`_Line`) on one conditioned sample path. Central differences at h
(`MOVE`) and h/2 give a, b per replica; control variates of known mean 0 adjust them (`_controls`, `_adjusted`); E[a],
E[b] are Richardson-extrapolated in the step and bounded (`_bounded`: t-quantile se under `KAPPA_SAMPLING_NORMAL`,
particle bias, the removed h^2 term widened by its remainder under `KAPPA_STEP_EXPANSION`); kappa = E[b] / E[a] by
P115 (92), refused (`Unbounded`) unless E[a] > e_a and the bound is below kappa. A stencil reaching past `REACH` of the
way to a rule's nearest singularity in c (`LimitModel.smooth_reach`) runs at a smaller h (`_replica`); one on a
singularity at init or on a rule degenerate at init (`LimitModel.degenerate_at_init`) refuses. Under
`FIXED_EPS_PARTICLES`, `_doubling` screens the paired replicas for particle variance halving per doubling of V. Two
models' kappas on the same seeds share their common draws, so `ratio` bounds kappa_g / kappa_h on the paired replicas,
its Monte Carlo term certified (`fieller`, `KAPPA_SAMPLING_KURTOSIS`).
"""
from __future__ import annotations

import copy
import functools
import gc
import math
from itertools import product
from dataclasses import dataclass, field, replace

import torch
from scipy import optimize, stats

from ..assumptions import (FIXED_EPS_PARTICLES, KAPPA_LIMIT_READOUT, KAPPA_PARTICLE_BIAS, KAPPA_SAMPLING_KURTOSIS,
                           KAPPA_SAMPLING_NORMAL, KAPPA_STEP_EXPANSION, DataLaw, Stated)
from ..errors import LimitRefusal, UnsupportedMeasurementError
from ..graph import Dim, Op
from ..init_law import InitLaw
from ..parameterization import Status
from ..sde import Undetermined
from ..torch_ops import ENCODINGS
from ..torch_optim import DEFAULT_EPS
from ..param_geometry import param_geometry
from ..primitives import of
from ..primitives.linear import executes_plain_linear
from ..solve import upstream_params
from ..validate import expected_loss, mean_loss
from . import MOVED_TOL
from .compare import ZERO_TOL
from .program import GroupedMatrix, GrownMatrix, LimitModel, LogitsGrow, keyed, transform_of, with_init
from .series import Saturated, Scalar
from .tape import Layout, Node
from .updates import take_unreached

REPLICAS = 12       # replicas per virtual width: the controls' leave-one-out fit needs 4 per control (`_adjusted`)
VIRTUAL = LimitModel.VIRTUAL    # V (even); the estimate is read at 2V, its particle bias from V/2, V, 2V
SAMPLE = LimitModel.SAMPLE // LimitModel.VIRTUAL    # Adam's coordinate sample per unit of V: its O(1/sample) bias
TAIL = 0.00135      # each Student-t term bounds |deviation| at two-sided 0.27% (3 sigma's); the ratio's is approximate
MISS = 2 * TAIL     # each event of a ratio's bound misses at most this: Fieller's mean and variance, the t-terms
RATIO_MISS = 5 * MISS   # a ratio interval's: Fieller's two events, the particle bias's two t-terms and the step's
KURTOSIS = 9        # `KAPPA_SAMPLING_KURTOSIS`'s bound on a paired kernel's kurtosis
MOVE = 1e-2         # the step h moves the logits by this RMS (to first order, from a pilot); h / 2 beside it
REACH = math.sqrt(3 / 11)   # a stencil's largest rho: up to it the extrapolation's remainder is at most the h^2 term it
                            # removed (q <= 3/8 in `_step_bound`); a stencil reaching further runs at a smaller h
FLOOR = math.sqrt(torch.finfo(torch.float64).eps / MOVED_TOL)   # the smallest share of the piloted h a stencil runs at:
# below it a second difference's rounding, eps / c^2, leaves `MOVED_TOL`'s margin of the piloted stencil's
_NO_MOVE = "its first step does not move the logits at leading order (a -> 0 in the limit)"
REFUSES = "read what the limit refuses: "      # `_logits`' refusal, before the refusals the logits read
REDUCED = "~classes"   # marks the reduced class dim (`_reclassed`) and its readout's evaluations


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
    """A group's first-step quadratic model at virtual width 2V (module docstring): ``a``, ``b`` the replica means
    Richardson-extrapolated in the step, with standard errors ``a_se``, ``b_se`` and error bounds ``a_error``,
    ``b_error`` (`_bounded`); ``kappa`` = b / a with its delta-method standard error ``se``, its particle bias ``bias``
    (`_particle`) and ``step_error`` (kappa_(h/2) - kappa_h) / 3; ``error`` P115 (92)'s bound on kappa; ``stated`` what
    the limit's value rests on; ``reach`` the stencil's largest rho (`_step_bound`); ``seeds`` the replica seeds and
    ``virtual`` V, ``replicas`` per replica (rows, in seed order) a and b at h and h / 2 at V/2, V and 2V, ``controls``
    its control variates (`_controls`): what `ratio` pairs across models; ``doubling`` the detector's reading under
    `FIXED_EPS_PARTICLES`."""
    kappa: float
    se: float
    a: float
    a_se: float
    a_error: float
    b: float
    b_se: float
    b_error: float
    bias: float
    step_error: float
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


# ----- the limit readout (module docstring) ---------------------------------------------------------------------------

def _readout(graph) -> Op:
    """The loss input's producer, refused unless it is the limit readout the estimator integrates (`KAPPA_LIMIT_READOUT`):
    one loss input, a plain linear map of an untied parameter from growing to fixed dims, the classes one fixed dim."""
    if len(graph.loss_inputs) != 1:
        raise LimitRefusal(f"{len(graph.loss_inputs)} loss inputs: the limit readout reads one")
    (t,) = graph.loss_inputs
    op = t.producer
    if op is None or op.param is None or not executes_plain_linear(op):
        raise LimitRefusal(f"the loss input {t.name} is not a plain linear readout's output: the class contractions of the "
                       "limit readout do not apply")
    p = op.param
    fan_in, classes = (p.out_dims, p.in_dims) if op.attrs.get("transpose") else (p.in_dims, p.out_dims)
    if (sum(o.param is p for o in graph.ops) > 1 or p.group_dims or op.attrs.get("parameter_map") is not None
            or op.attrs.get("parameter_detached") or not any(map(Layout.grows, fan_in))
            or any(map(Layout.grows, classes))):
        raise LimitRefusal(f"the readout {p.name} is not an untied map from growing to fixed dims: the class contractions of "
                       "the limit readout do not apply")
    if len(t.dims) != 1 or t.dims[0] in fan_in:
        raise LimitRefusal(f"the loss input {t.name} has dims {t.dims}: the limit readout reads one class dim")
    return op


def _reclassed(graph, readout: Op, classes: int) -> tuple:
    """(a copy of ``graph`` whose readout writes ``classes`` classes on a dim of its own, that dim's name): the
    reduced class space (`_Classes`); the class dim's other uses (an untied embedding's vocabulary) keep theirs."""
    g = copy.deepcopy(graph)
    t = g.tensors[readout.output.name]
    old = t.dims[0]
    new = Dim(f"{old.name}{REDUCED}", old.size, classes)
    swap = (lambda dims: tuple(new if d is old else d for d in dims))
    op = t.producer
    op.param = replace(op.param, out_dims=swap(op.param.out_dims), in_dims=swap(op.param.in_dims))
    g.params[op.param.name] = op.param
    t.dims = swap(t.dims)
    if t.layout is not None:
        t.layout = swap(t.layout)
    op.attrs = {k: swap(v) if isinstance(v, tuple) else new if v is old else v for k, v in op.attrs.items()}
    g.dims[new.name] = new
    return g, new.name


def _radial(model, group: str, op: Op) -> bool:
    """Whether ``group``'s b_perp (`_perp`) reads d^2/dc^2 ||z||^2 of the readout's input z along the line: False where
    it is exactly 0 (z does not depend on ``group``, or z's producer has a fixed radius, `Primitive.fixed_radius`, and
    a uniform parameter that is not ``group``); else the stencil's second difference (`_replica`), exact where z is
    affine in c (a norm's gain), with an h^2 term otherwise that b's extrapolation removes and bounds. The rule itself
    is first order in v ||z||^2: that remainder is not in `FirstStep.b_error` (`KAPPA_LIMIT_READOUT`)."""
    z = op.inputs[0]
    if group not in upstream_params([z]):
        return False
    p = z.producer
    if not of(p).fixed_radius(p) or (p.param is not None and p.param.name == group):
        return True
    gains = [] if p.param is None else [v for k, v in model.params.items() if k.rsplit("__", 1)[0] == p.param.name]
    return not all(bool((v == v.reshape(-1)[0]).all()) for v in gains)


def _perp(model, group: str, op: Op, classes: _Classes, decay: float = 0.0) -> float:
    """P, the finite-K loss term L_perp(c) = P (1 - c k)^2 q(c) of the readout's rows outside the step residuals'
    span at the model's own shape (`KAPPA_LIMIT_READOUT`), q = ||z||^2 / n, k the readout's own decay ``decay``
    (`_decay`): P = (K - 1 - D) v n / (2K), v the readout's entry variance, n its growing fan-in, D the step's distinct
    targets (at most K - 1 independent residuals); 0 where `_radial` reads nothing and the readout does not decay.
    Refused under integrated targets, which draw no D."""
    if not decay and not _radial(model, group, op):
        return 0.0
    if classes.labels is None:
        raise LimitRefusal("its finite-K term reads the readout's rows outside the span of the step's D distinct "
                           "targets, which the integrated targets (a step linear in the gradient) do not draw")
    k, d = classes.classes, len(classes.labels)
    fan_in = op.param.out_dims if op.attrs.get("transpose") else op.param.in_dims
    n = math.prod(model.shape.size(model.graph, dim.name) for dim in fan_in if Layout.grows(dim))
    return (k - 1 - min(d, k - 1)) / (2 * k) * model.weight_std(op) ** 2 * n


def _decay(model, group: str, op: Op, weight_decay: float) -> float:
    """k = lr wd of the readout's decoupled decay at the model's shape where ``group`` is the readout (its rows
    outside the step residuals' span scale by 1 - c k), else 0."""
    rule = model.rules[group]
    if op.param.name != group or rule.weight_decay is None:
        return 0.0
    return weight_decay * rule.lr.value(model.shape.ratios) * rule.weight_decay.value(model.shape.ratios)


def kernel_step(k: torch.Tensor, lam: float, q: torch.Tensor, v: torch.Tensor, law: torch.Tensor) -> tuple[float, float]:
    """(A, B) of a step linear in the gradient from its exact row kernel ``k`` (held-out x step rows: fdot_a =
    -lam sum_i q_i k_ai r_(c_i), `tp.kernel.row_kernels`' on `cl-kappa-exact-a`), row weights ``q``, ``v`` and the
    targets' ``law`` pi, the step's targets i.i.d. from pi integrated (P115 §4.2): A = lam (||pi||^2 - 1/K)
    sum_a v_a sum_i q_i k_ai, B = (lam^2 / K) sum_a v_a [(1 - ||pi||^2) sum_i q_i^2 k_ai^2 + (||pi||^2 - 1/K)
    (sum_i q_i k_ai)^2]. Exact: no particle bias. The particle path (`_classes`, integrated) estimates the same A, B."""
    classes, pi2 = len(law), float(law @ law)
    t, d = k @ q, (k * k) @ (q * q)
    return (lam * (pi2 - 1 / classes) * float(v @ t),
            lam ** 2 / classes * float(v @ ((1 - pi2) * d + (pi2 - 1 / classes) * t * t)))


@dataclass(frozen=True)
class _Classes:
    """The reduced class space a replica's run reads its logits in (module docstring): ``seeds`` (step rows x m) the
    step rows' loss gradient on the m reduced logits, ``scales`` each reduced readout row's init factor, and the held-out
    a and b as maps of the logits' first-order change F (held-out rows x m; b of two independent particle halves')."""
    seeds: torch.Tensor
    scales: torch.Tensor
    pi2: float          # ||pi||^2 of the targets' law
    classes: int        # K
    labels: torch.Tensor | None     # sampled: the training classes C (D of them); None: integrated (SGD)
    pi: torch.Tensor | None         # sampled: pi on C
    rest: bool                      # sampled: a last row stands for the K - D classes outside C

    def gain(self, f: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
        """a = sum_a v_a (pi - 1/K)^T fdot_a, the held-out targets integrated."""
        if self.labels is None:
            return -(self.pi2 - 1 / self.classes) * f[:, 0].mean()
        return (self._shifted(f, beta) @ (self.pi - 1 / self.classes)).mean()

    def curvature(self, f: torch.Tensor, g: torch.Tensor, beta_f: torch.Tensor, beta_g: torch.Tensor) -> torch.Tensor:
        """b = sum_a v_a fdot_a^T H0 fdot_a, H0 = I/K - 1 1^T / K^2, its square read as the product of ``f`` and ``g``,
        the halves' (unbiased for the square of their mean where each half's is unbiased)."""
        k = self.classes
        if self.labels is None:
            return ((1 - self.pi2) * f[:, 1] * g[:, 1] + (self.pi2 - 1 / k) * f[:, 0] * g[:, 0]).mean() / k
        x, y = self._shifted(f, beta_f), self._shifted(g, beta_g)
        return ((x * y).sum(1) - x.sum(1) * y.sum(1) / k).mean() / k

    def _shifted(self, f: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
        """fdot on C less its value alpha on every class outside C (the same there in the limit; the loss is blind to a
        shift of every class): the rest row reads (K - D) alpha's init part plus the readout's own per-class update
        ``beta``."""
        if not self.rest:
            return f
        d = len(self.labels)
        alpha = (f[:, d] - beta) / (self.classes - d) + beta
        return f[:, :d] - alpha[:, None]


def _classes(law: torch.Tensor, targets: torch.Tensor, rows: int, integrated: bool,
             gen: torch.Generator) -> _Classes:
    """A replica's reduced class space. The readout's rows on it are i.i.d. Gaussians (an orthonormal reduction of the
    untied readout's K rows), its backward exact: step row i seeds W^T r_(c_i) / N, r_c = 1/K - e_c.

    - ``integrated`` (a step linear in the gradient, SGD): two rows, step row i seeded (1, e_i) / N with e_i Rademacher,
      their tangents -lam sum_i k_ai / N and -lam sum_i k_ai e_i / N; the step's targets i.i.d. from pi integrated:
      A = lam (||pi||^2 - 1/K) sum_a v_a sum_i q_i k_ai, B = (lam^2 / K) sum_a v_a [(1 - ||pi||^2) sum_i q_i^2 k_ai^2 +
      (||pi||^2 - 1/K) (sum_i q_i k_ai)^2] (P115 §4.2 with the labels' expectation).
    - sampled (any other step, whose hidden law depends on the targets' equality pattern): one row per class c of the
      step's targets C (seed (1/K - [c = c_i]) / N) and, where D = |C| < K, one for the rest, drawn sqrt(K - D) times a
      row (their sum's law), seeded 1 / (K N) (each rest class's own gradient)."""
    k, pi2 = len(law), float(law @ law)
    y = targets.reshape(-1)
    if integrated:
        signs = 2.0 * torch.randint(0, 2, (rows,), generator=gen, dtype=torch.float64) - 1
        seeds = torch.stack((torch.ones(rows, dtype=torch.float64), signs), 1) / rows
        return _Classes(seeds, torch.ones(2, dtype=torch.float64), pi2, k, None, None, False)
    labels = torch.unique(y)
    d, rest = len(labels), len(labels) < k
    onehot = (y[:, None] == labels[None]).to(torch.float64)
    seeds = torch.cat((1 / k - onehot, torch.full((rows, int(rest)), 1 / k, dtype=torch.float64)), 1) / rows
    scales = torch.cat((torch.ones(d, dtype=torch.float64), torch.full((int(rest),), math.sqrt(k - d),
                                                                       dtype=torch.float64)))
    return _Classes(seeds, scales, pi2, k, labels, law[labels], rest)


@dataclass
class _ReadoutRun:
    """The reduced readout of a run: its op, layer and parameter key, the halves' particle masks (`_halves`) and the
    reduced classes."""
    op: Op
    layer: int
    key: str
    masks: tuple
    classes: _Classes


def _masks(node: Node, op: Op) -> tuple:
    """Two masks over the readout's first growing fan-in axis, each keeping alternate particles at twice their weight:
    each half's logits estimate the whole's from independent particles."""
    fan_in = op.param.out_dims if op.attrs.get("transpose") else op.param.in_dims
    axis = next(i for i, d in enumerate(node.axes) if isinstance(d, Dim) and d in fan_in and Layout.grows(d))
    index = torch.arange(node.shape[axis])
    shape = [1] * len(node.shape)
    shape[axis] = node.shape[axis]
    return tuple((2.0 * (index % 2 == h)).to(torch.float64).reshape(shape) for h in (0, 1))


@dataclass(frozen=True)
class _Scaled:
    """An update times c: its lr times c (every limit update is linear in its lr)."""
    update: object
    c: float

    def apply(self, y, transpose: bool = False):
        return self.update.apply(y, transpose).scale(self.c)


class _Line:
    """theta0 + c (u - k theta0) on a run stepped once at base constant 1, k its decoupled decay's lr x wd
    (`LimitModel.change`, `GrownMatrix.shrink`; ``explicit``: its explicit parameters, each rebuilt from its init and
    its moves, `with_init`): `forward` sets c and returns the held-out rows' reduced logits (r^0) per
    particle half. A step moving the input of a rule degenerate at init (`LimitModel.degenerate_at_init`: a
    normaliser's statistic zero or eps-dominated) is refused through the logits it reaches (`_logits`), with each
    degeneracy's consequence (`cross_arch_conversion.md` §2, R1 / R2)."""

    def __init__(self, limit: LimitModel, explicit: list, joint, held: int, readout: _ReadoutRun):
        self.limit, self.joint, self.held, self.readout = limit, joint, held, readout
        limit.tape.clear()
        limit.tape.recording = False        # only forwards from here: nothing is differentiated
        self.explicit = explicit
        self.grown = [(m, list(m.updates), m.shrink) for m in _matrices(limit) if m.updates or m.shrink]
        self.decays = any(h.decay is not None for h in limit.hyper.values())

    def forward(self, c: float) -> torch.Tensor:
        for key in self.explicit:
            self.limit.params[key].value = with_init(self.limit.param_init[key], self.limit.change(key).scale(c))
        for m, updates, shrink in self.grown:
            m.updates = [_Scaled(u, c) for u in updates] if c else []
            m.shrink = Scalar(c * shrink.coef, shrink.exp) if shrink is not None and c else None
        tokens, _, inputs = self.joint
        try:
            self.limit.forward(tokens, step=1, inputs=inputs)
        except Saturated as e:
            raise LimitRefusal(f"its first step saturates a bounded map: {e}") from None
        _logits(self.limit)
        return self._halves(self.limit.params[self.readout.key].value)

    def update_part(self) -> torch.Tensor:
        """Per half, the rest row's own update times the readout's input at the last forward (0 without a rest row or
        a readout step): the per-class part of the rest's change (`_Classes._shifted`)."""
        classes = self.readout.classes
        if not classes.rest or self.readout.key not in self.explicit:
            tokens = self.joint[0]
            return torch.zeros(2, (tokens.shape[0] - self.held) * tokens.shape[1], dtype=self.limit.dtype)
        rest = torch.zeros(len(classes.scales), dtype=self.limit.dtype)
        rest[-1] = 1.0
        node = self.limit.params[self.readout.key]
        axis = next(i for i, d in enumerate(node.axes) if isinstance(d, Dim) and d.name.endswith(REDUCED))
        shape = [1] * len(node.shape)
        shape[axis] = len(rest)
        delta = self.limit.moves[self.readout.key].map(lambda x: x * rest.reshape(shape))
        return self._halves(delta)[..., -1]

    def _input(self) -> Node:
        """The readout's input z at the last forward."""
        r = self.readout
        return self.limit.values[self.limit._key(r.op.inputs[0], r.layer, None)]

    def squared(self) -> float:
        """||z||^2 / n of the readout's input z at the last forward: per held-out row, its squares summed over its fixed
        axes and averaged over its growing ones (particles), averaged over the rows."""
        node = self._input()
        coef = node.value.coef(0)
        if coef is None:
            return 0.0
        x = coef[self.held:].pow(2)
        for i in reversed(range(2, x.dim())):
            d = node.axes[i]
            x = x.mean(i) if isinstance(d, Dim) and Layout.grows(d) else x.sum(i)
        return x.mean().item()

    def _halves(self, value) -> torch.Tensor:
        """(half, held-out row, reduced class): the readout of the last forward's input with its parameter at ``value``,
        masked to each half's particles."""
        limit, r = self.limit, self.readout
        node = limit.params[r.key]
        x = self._input()
        kept, out = node.value, []
        try:
            for mask in r.masks:
                node.value = value.map(lambda c, mask=mask: c * mask)
                logits = of(r.op).limit(r.op, limit, [x], r.layer, f"{r.op.output.name}{REDUCED}")
                coef = logits.value.coef(0)
                rows = (logits.shape[0] - self.held) * logits.shape[1]
                out.append(torch.zeros(rows, logits.shape[-1], dtype=limit.dtype) if coef is None
                           else coef[self.held:].reshape(-1, logits.shape[-1]))
        finally:
            node.value = kept
        return torch.stack(out)


def _stepped(model, group: str, rules: dict, optimizer, betas, eps: float, virtual: int, seed: int, data: DataLaw,
             step_batch, held_out, weight_decay: float = 0.0) -> _Line:
    """A run stepped once at c = 1 on ``step_batch`` in its reduced class space (`_classes`): its `_Line` on
    ``held_out``. Refused where ``group``'s gradient flows back through a tensor whose backward the limit could not
    determine (`Tape.refuse_gradient`, read through `_logits`), where the init logits do not vanish (the limit
    readout's r0 = 1/K - e_y) and under uniform targets (`_NO_GRADIENT`). The two batches run as one (the step seeds
    the held-out rows 0): a held-out forward after the step would draw its new directions' fresh parts with a kink in
    c. An id dim runs at the two batches' ids alone (`program.lookup_dims`): exact in law, and alike on both models."""
    (tokens, targets, inputs), held = [torch.cat(pair) for pair in zip(step_batch[:2], held_out[:2])] + [
        {name: torch.cat((x, held_out[2][name])) for name, x in step_batch[2].items()}], step_batch[0].shape[0]
    if _uniform_targets(data):
        raise LimitRefusal(_NO_GRADIENT)
    op = _readout(model.graph)
    law = _laws(model.graph, model.shape.base, data)[1]
    integrated = transform_of(optimizer, model.graph.params[group],
                              param_geometry(model.graph)[group]).linear
    rows = step_batch[1].numel()
    classes = _classes(law, step_batch[1], rows, integrated, keyed(seed, "kappa signs"))
    graph, dim = _reclassed(model.graph, op, len(classes.scales))
    limit = LimitModel(graph, model.derivation, rules, optimizer, {**model.shape.base, dim: len(classes.scales)},
                       dict(model.shape.base_depth), dict(model.shape.ratios), base_lr=1.0, base_eps=eps,
                       betas=betas, virtual=virtual, sample=SAMPLE * virtual, seed=seed, base_std=model.base_std,
                       base_weight_decay=weight_decay, present_ids=torch.unique(tokens))
    op = limit.graph.tensors[op.output.name].producer
    layer = limit._final_layer(op.output)
    key = limit._param_key(op, layer)
    node = limit.params[key]
    axis = next(i for i, d in enumerate(node.axes) if isinstance(d, Dim) and d.name == dim)
    shape = [1] * len(node.shape)
    shape[axis] = len(classes.scales)
    scales = classes.scales.reshape(shape)
    node.value = node.value.map(lambda x: x * scales)       # one array for every slice's view (`slices._pointwise`)
    limit.param_init[key] = node.value
    take_unreached()
    try:
        limit.forward(tokens, step=0, inputs=inputs)
    except Saturated as e:
        raise LimitRefusal(f"the init forward saturates a bounded map: {e}") from None
    if _rms(_flat(_logits(limit))) > 0:
        raise LimitRefusal("its init logits do not vanish in the limit: the limit readout's residual 1/K - e_y and Hessian "
                       "I/K - 1 1^T/K^2 hold at zero logits (`KAPPA_LIMIT_READOUT`)")
    (t,) = limit.graph.loss_inputs
    seed_rows = torch.zeros(limit.values[(t.name, layer)].shape, dtype=limit.dtype)
    seed_rows[:held] = classes.seeds.reshape(held, -1, len(classes.scales))
    limit.backward(targets, loss_grads={t.name: seed_rows}, release=True)
    explicit = [key for key, p in limit.params.items()
                if isinstance(p, Node) and limit.hyper[key.rsplit("__", 1)[0]].transform is not None]
    limit.step(1)
    return _Line(limit, explicit, (tokens, targets, inputs), held, _ReadoutRun(op, layer, key, _masks(node, op), classes))


def _pilot(change) -> float:
    """The step h (`MOVE`), read from the logits' change ``change(c)`` at c = 1 and then at its first estimate (in the
    limit the later forwards are conditioned on these, one sample path); refused where the step does not move the
    logits at leading order."""
    moved = change(1.0)
    if _rms(moved) <= ZERO_TOL * _rms(moved):
        raise LimitRefusal(_NO_MOVE)
    step = MOVE / _rms(moved)
    return step * MOVE / _rms(change(step))


def _admissible(line: _Line, c: float) -> tuple[torch.Tensor, dict[str, float]]:
    """The forward at c and each rule's rho there (`LimitModel.smooth_reach`, by its op's output, the largest over its
    layers: the distance ratio to its nearest singularity in c, `cross_arch_conversion.md` §2 R3); refused at an
    infinite rho (an entry on a kink at init, an undetermined gap): no step is inside its smooth region."""
    logits = line.forward(c)
    left = [f"{name} (reach {r:.3g})" for name, r in line.limit.smooth_reach.items() if not r < math.inf]
    if left:
        raise LimitRefusal(f"no admissible step: at c = {c:.3g} its change leaves the smooth region of {', '.join(left)}, "
                       "where the loss along it is not analytic in c at any step")
    reach: dict[str, float] = {}
    for name, r in line.limit.smooth_reach.items():
        output = name.rsplit("@", 1)[0]
        reach[output] = max(r, reach.get(output, 0.0))
    return logits, reach


@dataclass
class _Replica:
    """One run: a and b at h and h / 2 (`_row`), the step h it ran, the stencil's largest rho and what the limit
    stated; ``radial`` and ``first`` the second and (under decay; 0 by parity without) first differences of
    ||z||^2 / n at h and h / 2 (`_Line.squared`, `_perp`), ``start`` its value at init; ``pilot`` the step it was given, before any halving."""
    row: list
    stated: tuple[Stated, ...]
    step: float
    reach: float
    radial: tuple
    first: tuple
    start: float
    pilot: float


def _replica(line: _Line, step: float) -> _Replica:
    """The run's a and b at h and h / 2: fdot by central differences of the reduced logits per half, a of the halves'
    mean, b of their product (`_Classes`) plus, under decay, r0^T fddot (-a's contraction of the halves' mean second
    difference), after checking that the forward at c = 0 gives the init (vanishing) logits; refused where the limit
    could not determine something. h is ``step`` halved until the stencil's rho is at most `REACH` (rho is linear in c
    to first order): this run's own h, extrapolated and bounded per replica (`_step_term`); refused below `FLOOR` of
    ``step`` or where halving does not shrink rho. `FIXED_EPS_PARTICLES` is stated only of a normaliser whose input the
    stencil moves: a and b read no derivative of another."""
    limit, classes = line.limit, line.readout.classes
    if _rms(line.forward(0.0)) > 0:
        raise LimitRefusal("the forward at the init parameters does not reproduce the init logits (a random op draws "
                       "afresh): the loss is not a smooth function of c")
    q0, beta = line.squared(), line.update_part()
    still = torch.zeros_like(beta[0])       # the readout's own update is linear in c: no second difference
    curved = 1.0 if line.decays else 0.0     # r0^T fddot and q' vanish by parity without decay: their noise unread
    pilot, last = step, math.inf
    while True:
        row, radial, first, reached = [], [], [], {}
        for c in (step, step / 2):
            (plus, r_plus, q_plus), (minus, r_minus, q_minus) = [(*_admissible(line, s), line.squared())
                                                                 for s in (c, -c)]
            f, s = (plus - minus) / (2 * c), (plus + minus) / c ** 2     # the init logits vanish (above)
            row += [classes.gain(f.mean(0), beta.mean(0)).item(),
                    classes.curvature(f[0], f[1], beta[0], beta[1]).item()
                    - curved * classes.gain(s.mean(0), still).item()]
            radial.append((q_plus - 2 * q0 + q_minus) / c ** 2)
            first.append(curved * (q_plus - q_minus) / (2 * c))
            for name, r in (*r_plus.items(), *r_minus.items()):
                reached[name] = max(r, reached.get(name, 0.0))
            reach = max(reached.values(), default=0.0)
            if reach > REACH:       # the half step's rho is below this one's: decided here
                break
        if reach <= REACH:
            break
        if not reach < last:
            raise LimitRefusal(f"no admissible step: at c = {step:.3g} a smaller step does not bring its reach "
                               f"{reach:.3g} nearer a rule's smooth region: not a distance in c")
        last = reach
        step /= 2 ** math.ceil(math.log2(reach / REACH))
        if step < FLOOR * pilot:
            raise LimitRefusal(f"no admissible step: its reach {reach:.3g} needs a step below {FLOOR:.3g} of the "
                               "piloted one, where the stencil's second differences are float64 rounding")
    unreached = take_unreached()
    if unreached:
        raise LimitRefusal("; ".join(f"a damping regime starts only beyond width ratio {x:g}" for x in unreached))
    # every normaliser records its reach in each stencil forward (`LimitModel.record_reach`), so a missing key is a bug
    stated = tuple(dict.fromkeys(s for where, s in limit.stated
                                 if s is not FIXED_EPS_PARTICLES or reached[where] > 0))
    return _Replica(row, stated, step, reach, tuple(radial), tuple(first), q0, pilot)


def _run(model, group: str, rules: dict, optimizer, betas, eps: float, virtual: int, seed: int, data: DataLaw, batches,
         step: float | None, weight_decay: float = 0.0) -> _Replica:
    """One replica (the step ``step``, or the pilot's), its finite-K term added (`_perp`): a_perp = -L_perp'(0) =
    P (2 k q0 - q'), b_perp = L_perp''(0) = P (q'' - 4 k q' + 2 k^2 q0), with k the readout's own decay (then z, which
    an untied readout does not read, stays put) or 0. Its run is released on return, so no two are alive at once."""
    line = _stepped(model, group, rules, optimizer, betas, eps, virtual, seed, data, *batches, weight_decay)
    readout = line.readout
    replica = _replica(line, _pilot(lambda c: line.forward(c).mean(0)) if step is None else step)
    del line        # nothing else holds it (a kept bound `forward` would): collected here, not during the next run
    gc.collect()
    op = model.graph.tensors[readout.op.output.name].producer
    decay = _decay(model, group, op, weight_decay)
    perp = _perp(model, group, op, readout.classes, decay)
    gain = [2 * decay * replica.start - q for q in replica.first]
    curvature = [r - 4 * decay * q + 2 * decay ** 2 * replica.start for r, q in zip(replica.radial, replica.first)]
    replica.row = [x + perp * (curvature if i % 2 else gain)[i // 2] for i, x in enumerate(replica.row)]
    return replica


def _richardson(m: torch.Tensor) -> torch.Tensor:
    """(4 kappa_(h/2) - kappa_h) / 3 of means (a_h, b_h, a_(h/2), b_(h/2)), kappa_h = E[b] / E[a]."""
    return (4 * m[3] / m[2] - m[1] / m[0]) / 3


def _kappa(m: torch.Tensor) -> torch.Tensor:
    """E[b] / E[a] of the step-extrapolated means (4 m_(h/2) - m_h) / 3 of means (a_h, b_h, a_(h/2), b_(h/2))."""
    return (4 * m[3] - m[1]) / (4 * m[2] - m[0])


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
    sum_(j>=2) k_j h^(2j) (4^(1-j) - 1) / 3, at most K q / 3; so T and it total at most 3 |T| / (3 - 4 q): at most
    2 |T| at rho <= `REACH`, which every stencil keeps (`_replica`)."""
    if reach > REACH:
        raise ValueError(f"reach {reach:.3g} is beyond REACH {REACH:.3g}, where the remainder bound has no denominator")
    q = reach ** 2 / (1 - reach ** 2)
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


def _removed(f, y: torch.Tensor) -> torch.Tensor:
    """Per replica, the h^2 term its extrapolation removed from ``f`` of the means (columns a, b at h then h / 2 per
    block), to first order in f: sum over the h / 2 columns c of df/dm_c (x_r(h/2) - x_r(h)) / 4 (an extrapolated
    (4 m_(h/2) - m_h) / 3 moves by its removed (m_(h/2) - m_h) / 3; df/dm_c is 4/3 of f's derivative in it)."""
    grad = torch.autograd.functional.jacobian(f, y.mean(0))
    return sum(grad[c] * (y[:, c] - y[:, c - 2]) for c in range(y.shape[1]) if c % 4 >= 2) / 4


def _step_term(removed: torch.Tensor, z: float, reach: float) -> float:
    """The bound on a step error from the replicas' ``removed`` h^2 terms T_r: their mean |T_r| with its t-quantile
    se, widened by the remainder (`_step_bound`: each replica's series in its own h, rho at most ``reach``). Per
    replica: their steps differ (`_replica`), so the mean is no one series whose removed term bounds the rest."""
    size = removed.abs()
    return _step_bound(size.mean().item() + z * _se(size), reach)


def _bounded(y: torch.Tensor, column: int, z: float, reach: float) -> tuple[float, float, float]:
    """(the 2V value of a mean, Richardson-extrapolated in the step, of columns ``column`` (h) and ``column`` + 2
    (h/2) per width; its se; e, the bound on its error: t se, its particle bias over V/2, V, 2V (`_particle`) and its
    step term (`_step_term`))."""
    def at(m, i):
        return (4 * m[4 * i + column + 2] - m[4 * i + column]) / 3
    value, psi, _ = _delta(lambda m: at(m, 2), y)
    _, particle = _particle(y, at, z)
    return value, _se(psi), z * _se(psi) + particle + _step_term(_removed(lambda m: at(m, 2), y), z, reach)


def _group(model, h: str, optimizer, betas, eps, batch, seq_len, data, replicas, virtual, seed,
           weight_decay: float = 0.0) -> FirstStep | Unbounded:
    if _averaged(model, h, optimizer):
        raise LimitRefusal("a step not linear in the gradient on a parameter of no growing dim: its gradient entries are "
                       "particle averages, whose nonlinear map (a sign's V^-1/2 term) is not the power series in 1/V "
                       "the particle bias reads (`KAPPA_PARTICLE_BIAS`)")
    rules = {name: rule if name == h else replace(rule, lr=None) for name, rule in model.rules.items()}
    seeds = tuple(range(seed, seed + replicas))
    blocks, controls, stated, reach, step = [], [], [], 0.0, None
    for v in (virtual // 2, virtual, 2 * virtual):    # the same replicas at each: the particle bias's se is paired
        runs = []
        for r in seeds:
            gen = torch.Generator().manual_seed(r)
            batches = [probe(model.graph, model.shape.base, batch, seq_len, data, gen) for _ in range(2)]
            runs.append(_run(model, h, rules, optimizer, betas, eps, v, r, data, batches, step, weight_decay))
            step = runs[0].pilot    # piloted once: a halving stays its own run's
            if v == virtual:
                controls.append(_controls(model.graph, model.shape.base, data, batches))
        blocks.append(torch.tensor([run.row for run in runs], dtype=torch.float64))
        reach = max(reach, *(r.reach for r in runs))
        stated += [s for run in runs for s in run.stated]
    x, c = torch.cat(blocks, 1), torch.stack(controls)
    y = _adjusted(x, c)
    _quadratic(y)
    z = _quantile(replicas)
    a, a_se, e_a = _bounded(y, 0, z, reach)
    b, b_se, e_b = _bounded(y, 1, z, reach)
    def at(m, i):       # E[b] / E[a] at width i, each Richardson-extrapolated in the step
        return _kappa(m[4 * i:4 * i + 4])
    kappa, psi, _ = _delta(lambda m: at(m, 2), y)
    bias, _ = _particle(y, at, z)
    step_error = _delta(lambda m: _step(m[8:]), y)[0]
    stated = tuple(dict.fromkeys((*stated, KAPPA_LIMIT_READOUT, KAPPA_STEP_EXPANSION, KAPPA_PARTICLE_BIAS,
                                  KAPPA_SAMPLING_NORMAL)))
    error = (e_b + abs(kappa) * e_a) / (a - e_a) if a > e_a else math.inf      # P115 (92)
    doubling = _doubling(x) if FIXED_EPS_PARTICLES in stated else None
    found = FirstStep(kappa, _se(psi), a, a_se, e_a, b, b_se, e_b, bias, step_error, error, stated, reach, seeds,
                      virtual, x, c, doubling)
    if doubling is not None and doubling > 1:
        return Unbounded(f"its particle error does not halve per doubling of V (`FIXED_EPS_PARTICLES`): the paired "
                         f"replicas' mean log variance ratio leaves [log 2, log 4] by {doubling:.3g} times its "
                         "Chernoff bound", found)
    if error < found.kappa:
        return found
    return Unbounded(f"kappa {found.kappa:.6g} is within its error bound {error:.3g} of 0 (E[a] {a:.4g} with error "
                     f"bound {e_a:.3g}, E[b] {b:.4g} with {e_b:.3g}; kappa's particle bias {bias:.3g}, step term "
                     f"{step_error:.3g})", found)


@dataclass(frozen=True)
class Unbounded(Undetermined):
    """kappa undetermined by its own bound; ``estimate`` its `FirstStep` (``error`` >= ``kappa``), whose replicas a
    paired `ratio` may still bound."""
    estimate: FirstStep


@dataclass(frozen=True)
class Ratio:
    """kappa_source / kappa_target paired across two models (`ratio`): ``value`` the plug-in estimate at 2V (context),
    ``moments`` its Fieller kernels' (`fieller`) over ``replicas``, ``rest`` the particle and step bounds that widen
    them, ``bounds`` the interval (`interval`; None where it is not certified at ``replicas``)."""
    value: float
    moments: tuple[float, float, float, float, float]
    rest: float
    replicas: int
    bounds: tuple[float, float] | None


def _kernels(source: torch.Tensor, target: torch.Tensor) -> tuple[float, float, float, float, float]:
    """`fieller`'s moments of the replicas' (rows) step-extrapolated a, b at 2V: kernels U = B_g,r A_h,s and
    W = B_h,r A_g,s over disjoint replica pairs (r, s), so E[U] / E[W] = kappa_g / kappa_h with the draws shared
    across the models paired; then the means of U, W and the half mean squares and product of the differences of
    disjoint kernel pairs. The estimand is `ratio`'s: kappa_g / kappa_h of step-extrapolated means (`_kappa`)."""
    def extrapolated(x, column):
        return (4 * x[:, column + 2] - x[:, column]) / 3
    last = source.shape[1] - 4
    a_g, b_g, a_h, b_h = (extrapolated(x, last + j) for x in (source, target) for j in (0, 1))
    pairs = len(source) // 2 * 2
    u = b_g[:pairs:2] * a_h[1:pairs:2]
    w = b_h[:pairs:2] * a_g[1:pairs:2]
    half = len(u) // 2 * 2
    du, dw = u[:half:2] - u[1:half:2], w[:half:2] - w[1:half:2]
    return (u.mean().item(), w.mean().item(), (du * du).mean().item() / 2, (du * dw).mean().item() / 2,
            (dw * dw).mean().item() / 2)


def fieller(moments, replicas: int) -> tuple[float, float] | None:
    """The interval of E[U] / E[W] from ``moments`` (`_kernels`) of m = ``replicas`` // 2 i.i.d. kernels, or None
    where it is unbounded or not positive: {rho : (U-bar - rho W-bar)^2 <= K S(rho)}, S(rho) = suu - 2 rho suw +
    rho^2 sww. At the true rho, under `KAPPA_SAMPLING_KURTOSIS` (mu4 <= k sigma^4), each with chance >= 1 - `MISS`:
    sigma^2 <= S / (1 - c), c = sqrt((k + 3) ln(1 / MISS) / n) over the n = m // 2 differences (Maurer's lower tail
    of the nonnegative D^2 / 2, E (D^2 / 2)^2 = (mu4 + 3 sigma^4) / 2), and Q-bar^2 <= sigma^2 sqrt((k + 3 (m - 1)) /
    (m^3 MISS)) (Markov on E Q-bar^4 = (mu4 + 3 (m - 1) sigma^4) / m^3)."""
    u, w, suu, suw, sww = moments
    m = replicas // 2
    n = m // 2
    if not n:
        return None
    c = math.sqrt((KURTOSIS + 3) * math.log(1 / MISS) / n)
    if c >= 1:
        return None
    k = math.sqrt((KURTOSIS + 3 * (m - 1)) / (m ** 3 * MISS)) / (1 - c)
    square, linear, constant = w * w - k * sww, u * w - k * suw, u * u - k * suu
    if square <= 0:
        return None
    root = math.sqrt(max(linear * linear - square * constant, 0.0))     # >= 0: rho = U-bar / W-bar is inside
    low, high = (linear - root) / square, (linear + root) / square
    return (low, high) if low > 0 else None


def interval(moments, rest: float, replicas: int) -> tuple[float, float] | None:
    """`fieller`'s interval at ``replicas`` widened by ``rest`` on each side, or None where it is not certified or
    reaches 0."""
    found = fieller(moments, replicas)
    if found is None or found[0] <= rest:
        return None
    return found[0] - rest, found[1] + rest


def ratio(source: FirstStep | Unbounded, target: FirstStep | Unbounded) -> Ratio | Undetermined:
    """kappa_source / kappa_target on the replicas the two first steps share (the same seeds and V: common random
    numbers wherever the models' draws coincide, `LimitModel.stream`, and the same probe batches where their inputs
    do; the pairing is valid regardless, only its gain depends on the overlap). Its Monte Carlo term at 2V is certified
    by `fieller` on the unadjusted replicas (controls fitted on them would make them dependent); its particle bias over
    V/2, V, 2V (`_particle`, `KAPPA_PARTICLE_BIAS`) and its step term (the replicas' removed h^2 terms of the ratio,
    linearised in the four means and paired: `_removed`, `_step_term` at the larger reach) widen it, read on the
    control-adjusted replicas (`_adjusted`) with t-quantile sampling parts. A side whose own kappa is `Unbounded` still
    pairs if its kappa at each width is bounded away from 0 by its Monte Carlo, second-order and step terms alone (a
    screen: then the ratio has no pole nearer than the stencil's). Undetermined where a paired stencil mean is not
    positive or a side is not so bounded."""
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

    def at(m, i):       # R at width i: the kernels' estimand (`_kernels`)
        return _kappa(m[4 * i:4 * i + 4]) / _kappa(m[width + 4 * i:width + 4 * i + 4])

    z, reach, last = _quantile(len(y)), max(source.reach, target.reach), width // 4 - 1
    for (side, at_side), i in product((("source", 0), ("target", width)), range(width // 4)):    # no pole
        columns = slice(at_side + 4 * i, at_side + 4 * i + 4)
        kappa, psi, second = _delta(lambda m: _kappa(m[columns]), y)
        steps = _step_term(_removed(lambda m: _kappa(m[columns]), y), z, reach)
        if z * _se(psi) + abs(second) + steps >= kappa:
            return Undetermined(f"paired: the {side}'s kappa {kappa:.4g} at width {i} is not bounded away from 0 "
                                "by its Monte Carlo and step terms alone")
    value = _delta(lambda m: at(m, last), y)[0]
    rest = _particle(y, at, z)[1] + _step_term(_removed(lambda m: at(m, last), y), z, reach)
    moments = _kernels(source.replicas, target.replicas)
    return Ratio(value, moments, rest, len(y), interval(moments, rest, len(y)))


def _unstarted(model) -> list[str]:
    """The parameters whose traced module init (`Param.init_law`) is not the model's start: a module tensor kept and
    rescaled, or a nonzero constant without its base value (``model.base_std``: `Traced.base_std`) or on a matrix the
    limit runs as Gaussian."""
    found = []
    for p in model.graph.params.values():
        ops = [op for op in model.graph.ops if op.param is p]
        constant = p.init_law == "const" and not p.zero_init
        if p.init_law == "rescaled" or constant and (p.name not in model.base_std
                                                       or any(of(op).applies_matrix for op in ops)):
            found.append(p.name)
    return found


def first_steps(model, optimizer, *, betas: tuple[float, float], batch: int, seq_len: int, data: DataLaw,
                eps: float = DEFAULT_EPS, weight_decay: float = 0.0, replicas: int = REPLICAS, virtual: int = VIRTUAL,
                seed: int = 0, groups=None) -> dict[str, FirstStep | Undetermined]:
    """Every stepped group's (of ``groups``, default all) `FirstStep` (module docstring) of a `torch_model.GraphModel`
    rendered for ``optimizer``, or why it is undetermined (`Unbounded`: by its own bound, its estimate kept). ``eps``:
    the optimizer's base eps the trained model runs, times the rule's (in the limit: vanishing, held at that value or
    dominating by its width exponent against the gradient's); the model's base init stds (``model.base_std``) are the
    limit's, a traced constant's base value among them (`_unstarted` refuses one without). ``weight_decay``: the
    trained optimizer's base decay, run on the line (`_Line`; L2 coupled into the gradient refuses,
    `program.COUPLED_DECAY`). ``batch`` x
    ``seq_len``: the probe batch, drawn from ``data`` per replica; uniform targets with class-constant init logits
    refuse a group (`_NO_GRADIENT`); replica seeds ``seed`` onwards (``replicas``, the same
    at V and 2V), shared by the model's groups."""
    if replicas < 2:
        raise ValueError("the standard error needs at least two replicas")
    if virtual < 2 or virtual % 2:
        raise ValueError(f"virtual {virtual}: the particle bias reads V/2, so an even V of at least 2")
    probe(model.graph, model.shape.base, batch, seq_len, data, torch.Generator())   # its laws fit
    groups = [name for name, rule in model.rules.items()
              if rule.status is Status.STEPPED and (groups is None or name in groups)]
    unrun = ["the model carries no derivation"] if model.derivation is None else []
    unrun += [f"the model's {name} is not what the limit runs" for name, differs in (
        ("unit scaling", model.unit), ("init law", model.init_law is not InitLaw.GAUSSIAN)) if differs]
    unrun += [f"{name} starts at its traced module's init, not the model's draw" for name in _unstarted(model)]
    if unrun:
        return {h: Undetermined(f"the limit does not run this model: {'; '.join(unrun)}") for h in groups}
    found = {}
    for h in groups:
        try:
            found[h] = _group(model, h, optimizer, betas, eps, batch, seq_len, data, replicas, virtual, seed,
                              weight_decay)
        except LimitRefusal as e:
            found[h] = Undetermined(str(e))
        except LogitsGrow as e:
            found[h] = Undetermined(f"the limit refuses: {e}")
    return found


@dataclass(frozen=True)
class Executed:
    """The executed first step's quadratic model at one finite width: ``kappa`` (`_richardson`'s) with standard error
    ``se``, ``a`` = E[a] and ``b`` = E[b] (Richardson-extrapolated) with ``a_se``, ``b_se``; ``seeded`` per seed its
    extrapolated (a, b) before the controls: what a paired difference across runs on the same seeds reads."""
    kappa: float
    se: float
    a: float
    a_se: float
    b: float
    b_se: float
    seeded: torch.Tensor = field(compare=False)


def executed(model, optimizer, group: str, *, betas: tuple[float, float], batch: int, seq_len: int, seeds,
             data: DataLaw, eps: float = DEFAULT_EPS, weight_decay: float = 0.0) -> Executed:
    """`first_steps`' estimator on the executed model at ``model``'s shape (a `torch_model.GraphModel` rebuilt per
    seed in float64 with its base stds, stepped by `torch_optim.EngineOptimizer` at base eps ``eps`` and base decay
    ``weight_decay``, coupled or decoupled linear in the lr as the update is): per seed a fresh
    init, a step batch and a held-out batch, ``group`` alone stepped at base constant 1, a and b by central differences
    at h (`MOVE`, piloted on the first seed and shared, `_pilot`) and h / 2, the held-out loss's target integrated as
    there (`expected_loss`), kappa Richardson-extrapolated and adjusted by the same controls (`_controls`); refused
    (`UnsupportedMeasurementError`: the finite network, not the limit) without a quadratic optimum, a step moving the
    logits, or under uniform targets with class-constant init logits (`_NO_GRADIENT`)."""
    from ..torch_model import GraphModel, param_groups
    from ..torch_optim import EngineOptimizer
    rows, controls, h = [], [], None
    law = _laws(model.graph, model.shape.base, data)[1]
    for seed in seeds:
        torch.manual_seed(seed)
        net = GraphModel(model.graph, model.derivation, model.rules, model.shape, model.base_std).double()
        gen = torch.Generator().manual_seed(seed)
        batches = [probe(model.graph, model.shape.base, batch, seq_len, data, gen) for _ in range(2)]
        (tokens, targets, inputs), held_out = batches
        controls.append(_controls(model.graph, model.shape.base, data, batches))
        mean_loss(model.graph, net(tokens, inputs=inputs or None)[0], targets, batch).backward()
        before = {k: p.detach().clone() for k, p in net.params.items()}
        EngineOptimizer([g for g in param_groups(net, 1.0, eps, optimizer=optimizer, base_weight_decay=weight_decay,
                                                 base_betas=betas)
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
                f0 = _flat(at(0.0))
                h = _pilot(lambda c: _flat(at(c)) - f0)
            except LimitRefusal as e:
                raise UnsupportedMeasurementError(str(e)) from None
        zero, row = loss(0.0), []
        for c in (h, h / 2):
            plus, minus = loss(c), loss(-c)
            row += [(minus - plus) / (2 * c), (plus - 2 * zero + minus) / c ** 2]
        rows.append(row)
    x = torch.tensor(rows, dtype=torch.float64)
    y = _adjusted(x, torch.stack(controls))
    try:
        _quadratic(y)
    except LimitRefusal as e:
        raise UnsupportedMeasurementError(str(e)) from None
    kappa, psi, _ = _delta(_richardson, y)
    a, b = (4 * y[:, 2] - y[:, 0]) / 3, (4 * y[:, 3] - y[:, 1]) / 3
    return Executed(kappa, _se(psi), a.mean().item(), _se(a), b.mean().item(), _se(b), (4 * x[:, 2:] - x[:, :2]) / 3)
