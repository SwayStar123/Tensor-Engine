"""The first-step quadratic model of the loss in the Tensor Programs limit (`assumptions.KAPPA_AT_INIT`,
`docs/research/cross_arch_conversion.md` §2).

L_h(c): the mean cross-entropy on a held-out probe batch after group h alone takes its first optimizer step (on an
independent batch) at base constant c from init; a_h = -L_h'(0), b_h = L_h''(0) in the width limit
(`program.LimitModel`) at fixed batch, positions, depth and vocabulary K. kappa = E[b] / E[a] over replicas.

The readout is taken to its width limit before any particle (P115 §1, `KAPPA_LIMIT_READOUT`): the init logits vanish,
so the residual is r0 = 1/K - e_y and the Hessian H0 = I/K - 1 1^T/K^2, and b = fdot^T H0 fdot (the network-curvature
term vanishes), plus the finite-K term b_perp of the readout's rows outside the step residuals' span (`_perp`: 0
behind an eps-free norm of uniform fixed gain, read along the line where the readout's input is affine in c, refused
otherwise). The class contractions are exact (r_c^T r_d = [c = d] - 1/K, r_c^T H0 r_d = ([c = d] - 1/K) / K); the
held-out targets are integrated over the data law. A run carries no K-sized array: its readout writes a reduced class
space (`_classes`) on which every hidden backward is exact. Under a step linear in the gradient (SGD) the step's
targets are integrated too (two reduced rows); otherwise they are sampled (one row per class of the step's targets and
one for the rest). b reads fdot's square as the product of two independent particle halves of the readout's fan-in
(`_Line._halves`): no readout Wishart self-term, so no K / V bias. What stays particle-biased is the hidden law's
population statistics (normalisers, attention, conditioning): its 1/V series, with K-free coefficients, is read from
virtual widths V/2, V and 2V (`_particle`, `KAPPA_PARTICLE_BIAS`, Stated). That series assumes a deterministic limit:
after its own step a fixed-size map shared across heads (KDA's f_down) has a random rank-d Gram, and kappa is then the
init-averaged E[b] / E[a] over replicas.

Every limit update is linear in its lr, so a run steps once at c = 1 and evaluates theta0 + c u (`_Line`) on one
conditioned sample path. Central differences of the reduced logits at h (`MOVE`) and h/2 give per replica a, b at each
step; the replicas are adjusted by control variates of known mean 0 (`_controls`, leave-one-out coefficients:
`_adjusted`); E[a] and E[b] are Richardson-extrapolated in the step and each bounded (`_bounded`: t-quantile se under
`KAPPA_SAMPLING_NORMAL`, particle bias, removed h^2 term widened by its remainder under `KAPPA_STEP_EXPANSION`), and
kappa = E[b] / E[a] by P115 (92): |kappa-bar - kappa| <= (e_b + |kappa-bar| e_a) / (E[a] - e_a), refused (`Unbounded`)
unless E[a] > e_a and the bound is below kappa. A stencil reaching a rule's nearest singularity in c
(`LimitModel.smooth_reach`, rho = |c| / R at 1) or moving the statistic of one degenerate at init
(`LimitModel.degenerate_at_init`) refuses. Under `FIXED_EPS_PARTICLES`, `_doubling` screens the paired replicas for
particle variance halving per doubling of V. Two models' kappas run on the same seeds draw every source they share
alike (`LimitModel.stream`), so `ratio` bounds kappa_g / kappa_h on the paired replicas and refuses a fired side.
"""
from __future__ import annotations

import contextvars
import copy
import functools
import gc
import io
import math
import multiprocessing
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from fractions import Fraction
from itertools import product

import numpy as np
import torch
from scipy import optimize, stats

from ..activations import is_builtin
from ..assumptions import (FIXED_EPS_PARTICLES, KAPPA_LIMIT_READOUT, KAPPA_PARTICLE_BIAS, KAPPA_SAMPLING_NORMAL,
                           KAPPA_STEP_EXPANSION, DataLaw, Stated)
from ..calculus import Chain
from ..errors import LimitRefusal, UnsupportedMeasurementError
from ..exponents import Scale, _STEPS, search_steps_remaining
from ..graph import Dim, Op
from ..init_law import InitLaw
from ..parameterization import Status
from ..sde import Undetermined
from ..torch_ops import ENCODINGS
from ..torch_optim import DEFAULT_EPS
from ..param_geometry import param_geometry
from ..primitives import of
from ..primitives.act import executed as executed_activation
from ..primitives.base import PARAM
from ..primitives.linear import executes_plain_linear
from ..solve import upstream_params
from ..validate import expected_loss, mean_loss
from .compare import ZERO_TOL
from .program import (GroupedMatrix, GrownMatrix, LimitCoefficients, LimitModel, LogitsGrow, keyed, transform_of,
                      with_init)
from .series import Saturated, _WINDOW, kept_window
from .tape import Layout, Node
from .updates import take_unreached

REPLICAS = 12       # replicas per virtual width: the controls' leave-one-out fit needs 4 per control (`_adjusted`)
VIRTUAL = LimitModel.VIRTUAL    # V (even); the estimate is read at 2V, its particle bias from V/2, V, 2V
SAMPLE = LimitModel.SAMPLE // LimitModel.VIRTUAL    # Adam's coordinate sample per unit of V: its O(1/sample) bias
TAIL = 0.00135      # each Student-t term bounds |deviation| at two-sided 0.27% (3 sigma's); the ratio's is approximate
MOVE = 1e-2         # the step h moves the logits by this RMS (to first order, from a pilot); h / 2 beside it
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
    it is 0 (z does not depend on ``group``, or z's producer has a fixed radius, `Primitive.fixed_radius`, and a
    uniform parameter that is not ``group``), True where z is affine in c (``group``'s parameter enters only z's
    producer, linearly, its inputs fixed: d^2 ||z||^2 = 2 ||zdot||^2, exact from three points); refused otherwise."""
    graph, z = model.graph, op.inputs[0]
    if group not in upstream_params([z]):
        return False
    p = z.producer
    if of(p).fixed_radius(p):
        gains = [] if p.param is None else [v for k, v in model.params.items() if k.rsplit("__", 1)[0] == p.param.name]
        if (p.param is None or p.param.name != group) and all(bool((v == v.reshape(-1)[0]).all()) for v in gains):
            return False
    if p.param is not None and p.param.name == group and p.attrs.get("parameter_map") is None:
        stream = model.in_block.get(p)
        once = sum(o.param is p.param for o in graph.ops) == 1 and (
            stream is None or model.shape.blocks(graph, stream) == 1)
        linear = PARAM in of(p).linear_inputs(p) or bool(of(p).parameter_multiplied_inputs(p))
        if once and linear and group not in upstream_params(list(p.inputs)):
            return True
    raise LimitRefusal(f"its readout's input {z.name} is neither on a fixed sphere along its step nor affine in it: "
                       "d^2/dc^2 ||z||^2, so the finite-vocabulary term b_perp (`KAPPA_LIMIT_READOUT`), is not derived")


def _perp(model, group: str, op: Op, classes: _Classes) -> float:
    """b_perp per unit of d^2/dc^2 (||z||^2 / n) (`_Replica.radial`) at the model's own shape (`KAPPA_LIMIT_READOUT`):
    (K - 1 - D) v n / (2K), v the readout's entry variance, n its growing fan-in, D the step's distinct targets (at
    most K - 1 independent residuals); 0 where `_radial` reads nothing. Refused under integrated targets, which draw
    no D."""
    if not _radial(model, group, op):
        return 0.0
    if classes.labels is None:
        raise LimitRefusal("its b_perp reads d^2 ||z||^2 with the step's distinct targets D, which the integrated "
                           "targets (a step linear in the gradient) do not draw")
    k, d = classes.classes, len(classes.labels)
    fan_in = op.param.out_dims if op.attrs.get("transpose") else op.param.in_dims
    n = math.prod(model.shape.size(model.graph, dim.name) for dim in fan_in if Layout.grows(dim))
    return (k - 1 - min(d, k - 1)) / (2 * k) * model.weight_std(op) ** 2 * n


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
    """theta0 + c u on a run stepped once at base constant 1 (``explicit``: its explicit parameters, each rebuilt from
    its init and its moves, `with_init`): `forward` sets c and returns the held-out rows' reduced logits (r^0) per
    particle half. A step moving the input of a rule degenerate at init (`LimitModel.degenerate_at_init`: a
    normaliser's statistic zero or eps-dominated) is refused through the logits it reaches (`_logits`), with each
    degeneracy's consequence (`cross_arch_conversion.md` §2, R1 / R2)."""

    def __init__(self, limit: LimitModel, explicit: list, joint, held: int, readout: _ReadoutRun):
        self.limit, self.joint, self.held, self.readout = limit, joint, held, readout
        limit.tape.clear()
        limit.tape.recording = False        # only forwards from here: nothing is differentiated
        self.explicit = explicit
        self.grown = [(m, list(m.updates)) for m in _matrices(limit) if m.updates]

    def forward(self, c: float) -> torch.Tensor:
        for key in self.explicit:
            self.limit.params[key].value = with_init(self.limit.param_init[key], self.limit.moves[key].scale(c))
        for m, updates in self.grown:
            m.updates = [_Scaled(u, c) for u in updates] if c else []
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


def _stepped(model, group: str, rules: dict, optimizer, betas, virtual: int, seed: int, data: DataLaw, step_batch,
             held_out) -> _Line:
    """A run stepped once at c = 1 on ``step_batch`` in its reduced class space (`_classes`): its `_Line` on
    ``held_out``. Refused where ``group``'s gradient flows back through a tensor whose backward the limit could not
    determine (`LimitModel.refuse_backward`), where the init logits do not vanish (the limit readout's r0 = 1/K - e_y)
    and under uniform targets (`_NO_GRADIENT`). The two batches run as one (the step seeds the held-out rows 0): a
    held-out forward after the step would draw its new directions' fresh parts with a kink in c."""
    (tokens, targets, inputs), held = [torch.cat(pair) for pair in zip(step_batch[:2], held_out[:2])] + [
        {name: torch.cat((x, held_out[2][name])) for name, x in step_batch[2].items()}], step_batch[0].shape[0]
    if _uniform_targets(data):
        raise LimitRefusal(_NO_GRADIENT)
    op = _readout(model.graph)
    law = _laws(model.graph, model.shape.base, data)[1]
    integrated = transform_of(optimizer, model.graph.params[group], param_geometry(model.graph)[group]).linear
    rows = step_batch[1].numel()
    classes = _classes(law, step_batch[1], rows, integrated, keyed(seed, "kappa signs"))
    graph, dim = _reclassed(model.graph, op, len(classes.scales))
    limit = LimitModel(graph, model.derivation, rules, optimizer, {**model.shape.base, dim: len(classes.scales)},
                       dict(model.shape.base_depth), dict(model.shape.ratios), base_lr=1.0, base_eps=DEFAULT_EPS,
                       betas=betas, virtual=virtual, sample=SAMPLE * virtual, seed=seed)
    op = limit.graph.tensors[op.output.name].producer
    layer = limit._final_layer(op.output)
    key = limit._param_key(op, layer)
    node = limit.params[key]
    axis = next(i for i, d in enumerate(node.axes) if isinstance(d, Dim) and d.name == dim)
    shape = [1] * len(node.shape)
    shape[axis] = len(classes.scales)
    node.value = node.value.map(lambda x: x * classes.scales.reshape(shape))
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


def _admissible(line: _Line, c: float) -> tuple[torch.Tensor, float]:
    """The forward at c and its largest rho, refused where its change leaves a rule's smooth region
    (`LimitModel.smooth_reach` at 1: its nearest singularity in c, `cross_arch_conversion.md` §2 R3):
    outside it no step is admissible."""
    logits = line.forward(c)
    left = [f"{name} (reach {r:.3g})" for name, r in line.limit.smooth_reach.items() if not r < 1]
    if left:
        raise LimitRefusal(f"no admissible step: at c = {c:.3g} its change leaves the smooth region of {', '.join(left)}, "
                       "where the loss along it is not analytic in c")
    return logits, max(line.limit.smooth_reach.values(), default=0.0)


@dataclass
class _Replica:
    """One run: a and b at h and h / 2 (`_row`), the step h, the stencil's largest rho and what the limit stated;
    ``radial`` the second differences of ||z||^2 / n at h and h / 2 (`_Line.squared`, `_perp`)."""
    row: list
    stated: tuple[Stated, ...]
    step: float
    reach: float
    radial: tuple


def _replica(line: _Line, step: float) -> _Replica:
    """The run's a and b at h and h / 2: fdot by central differences of the reduced logits per half, a of the halves'
    mean, b of their product (`_Classes`), after checking that the forward at c = 0 gives the init (vanishing) logits;
    refused where the limit could not determine something."""
    limit, classes = line.limit, line.readout.classes
    if _rms(line.forward(0.0)) > 0:
        raise LimitRefusal("the forward at the init parameters does not reproduce the init logits (a random op draws "
                       "afresh): the loss is not a smooth function of c")
    q0, beta = line.squared(), line.update_part()
    row, radial, reach = [], [], 0.0
    for c in (step, step / 2):
        (plus, r_plus, q_plus), (minus, r_minus, q_minus) = [(*_admissible(line, s), line.squared()) for s in (c, -c)]
        f = (plus - minus) / (2 * c)
        row += [classes.gain(f.mean(0), beta.mean(0)).item(), classes.curvature(f[0], f[1], beta[0], beta[1]).item()]
        radial.append((q_plus - 2 * q0 + q_minus) / c ** 2)
        reach = max(reach, r_plus, r_minus)
    unreached = take_unreached()
    if unreached:
        raise LimitRefusal("; ".join(f"a damping regime starts only beyond width ratio {x:g}" for x in unreached))
    return _Replica(row, tuple(dict.fromkeys(s for _, s in limit.stated)), step, reach, tuple(radial))


def _run(model, group: str, rules: dict, optimizer, betas, virtual: int, seed: int, data: DataLaw, batches,
         step: float | None) -> _Replica:
    """One replica (the step ``step``, or the pilot's): its run is released on return, so no two are alive at once."""
    line = _stepped(model, group, rules, optimizer, betas, virtual, seed, data, *batches)
    readout = line.readout
    if step is None:
        step = _pilot(lambda c: line.forward(c).mean(0))
    replica = _replica(line, step)
    del line
    gc.collect()
    perp = _perp(model, group, model.graph.tensors[readout.op.output.name].producer, readout.classes)
    replica.row = [x + perp * replica.radial[i // 2] if i % 2 else x for i, x in enumerate(replica.row)]
    return replica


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


def _bounded(y: torch.Tensor, column: int, z: float, reach: float) -> tuple[float, float, float]:
    """(the 2V value of a mean, Richardson-extrapolated in the step, of columns ``column`` (h) and ``column`` + 2
    (h/2) per width; its se; e, the bound on its error: t se, its particle bias over V/2, V, 2V (`_particle`) and its
    removed h^2 term with its remainder (`_step_bound`))."""
    def at(m, i):
        return (4 * m[4 * i + column + 2] - m[4 * i + column]) / 3
    value, psi, _ = _delta(lambda m: at(m, 2), y)
    _, particle = _particle(y, at, z)
    step, psi_step, _ = _delta(lambda m: (m[10 + column] - m[8 + column]) / 3, y)
    return value, _se(psi), z * _se(psi) + particle + _step_bound(abs(step) + z * _se(psi_step), reach)


def _group(model, h: str, optimizer, betas, batch, seq_len, data, replicas, virtual, seed) -> FirstStep | Unbounded:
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
            runs.append(_run(model, h, rules, optimizer, betas, v, r, data, batches, step))
            step = runs[0].step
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
        return (4 * m[4 * i + 3] - m[4 * i + 1]) / (4 * m[4 * i + 2] - m[4 * i])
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


def _first_step(h, *, model, **options):
    try:
        return _group(model, h, **options)
    except LimitRefusal as e:
        return Undetermined(str(e))
    except LogitsGrow as e:
        return Undetermined(f"the limit refuses: {e}")


@dataclass
class _LimitRule:
    multiplier: Scale
    init_std: Scale | None
    lr: Scale | Undetermined | None
    eps: Scale | Undetermined | None


class _WorkerModel:
    """Inputs to LimitModel and the finite readout checks in _radial and _perp."""

    def __init__(self, model):
        self.graph, self.shape = model.graph, model.shape
        self.rules = {k: _LimitRule(r.multiplier, r.init_std, r.lr, r.eps) for k, r in model.rules.items()}
        self.derivation = LimitCoefficients(model.derivation)
        readout = _readout(self.graph)
        self._readout_std = {readout: model.weight_std(readout)}
        producer = readout.inputs[0].producer
        self.in_block = {producer: model.in_block[producer]} if producer in model.in_block else {}
        self.params = {}
        if producer is not None and producer.param is not None and of(producer).fixed_radius(producer):
            self.params = {k: v.detach() for k, v in model.params.items()
                           if k.rsplit("__", 1)[0] == producer.param.name}

    def weight_std(self, op):
        return self._readout_std[op]


def _in_engine_scope():
    # Keep active identity-keyed memos, observers and shared search budgets in their owning interpreter.
    active = set(contextvars.copy_context()) - {_WINDOW, _STEPS}
    return search_steps_remaining() is not None or any(
        isinstance(v, contextvars.ContextVar) and v in active
        for name, module in sys.modules.copy().items() if name.startswith("tensor_engine.") and module is not None
        for v in vars(module).values())


def _plain_cpu_context():
    from torch.utils._python_dispatch import _get_current_dispatch_mode
    # PyTorch exposes only a setter for flush-to-zero. Require gradual underflow on both sides.
    return (sys.float_info.min * 0.5 != 0 and torch.get_default_device().type == "cpu"
            and not torch.is_inference_mode_enabled() and not torch.is_autocast_enabled("cpu")
            and not torch.is_anomaly_enabled() and torch.overrides._get_current_function_mode() is None
            and _get_current_dispatch_mode() is None and not torch._C._are_functorch_transforms_active()
            and torch.autograd.forward_ad._current_level < 0
            and not torch._C._autograd._top_saved_tensors_default_hooks(True)
            and torch._C._autograd._saved_tensors_hooks_get_disabled_error_message() is None
            and np.geterrcall() is None)


class _InputPickler(pickle.Pickler):
    def reducer_override(self, obj):
        # A picklable user transform or buffer sampler can still depend on globals in its defining module.
        if callable(obj):
            module = getattr(obj, "__module__", None) or type(obj).__module__
            root = module.partition(".")[0]
            if root not in sys.stdlib_module_names and root not in ("tensor_engine", "numpy", "torch"):
                raise pickle.PicklingError(f"external worker callback {module}")
        return NotImplemented


def _spawn_can_reload_main():
    main = sys.modules.get("__main__")
    if main is None:
        return False
    if getattr(getattr(main, "__spec__", None), "name", None) is not None:
        return True
    path = getattr(main, "__file__", None)
    if path is None:  # Spawn leaves a fileless main alone, including in xdist workers.
        return True
    path = os.fsdecode(path)
    if path.startswith("<") and path.endswith(">"):
        return False
    if not os.path.isabs(path) and multiprocessing.process.ORIGINAL_DIR is not None:
        path = os.path.join(multiprocessing.process.ORIGINAL_DIR, path)
    return os.path.isfile(os.path.normpath(path))


def _worker_inputs(model, options):
    from ..frontend import _transpose_embedding
    from ..torch_model import GraphModel
    # Assignment predicates and user-supplied parameter maps can read process state or object identity.
    if (type(model) is not GraphModel or type(options["optimizer"]) is not Chain
            or multiprocessing.current_process().daemon or model._dtype_anchor.device.type != "cpu"
            or any(m.apply is not _transpose_embedding for op in model.graph.ops
                   if (m := op.attrs.get("parameter_map")) is not None)):
        return None
    try:
        if not _plain_cpu_context() or _in_engine_scope() or not _spawn_can_reload_main():
            return None
        if any(not (is_builtin(op.attrs["fn"]) and is_builtin(executed_activation(op)))
               for op in model.graph.ops if op.kind == "act"):
            return None
        buf = io.BytesIO()
        _InputPickler(buf, protocol=pickle.HIGHEST_PROTOCOL).dump((_WorkerModel(model), options))
        return buf.getvalue(), _WorkerSettings.current()
    except Exception:
        # Projection can reach a readout the serial run would refuse before using. Pickle reducers can also fail.
        return None


@dataclass(frozen=True)
class _WorkerSettings:
    threads: int
    interop_threads: int
    dtype: torch.dtype
    deterministic: bool
    warn_only: bool
    fill_uninitialized: bool
    matmul_precision: str
    mkldnn: bool
    mkldnn_deterministic: bool
    mkldnn_precision: tuple
    grad_enabled: bool
    autograd_threads: bool
    numpy_errors: dict
    window: Fraction

    @classmethod
    def current(cls):
        get_precision = getattr(torch._C, "_get_fp32_precision_getter", None)
        ops = ("all", "matmul", "conv", "rnn")
        precision = tuple(get_precision("mkldnn", op) for op in ops) if get_precision else ()
        return cls(torch.get_num_threads(), torch.get_num_interop_threads(), torch.get_default_dtype(),
                   torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
                   torch.utils.deterministic.fill_uninitialized_memory, torch.get_float32_matmul_precision(),
                   torch.backends.mkldnn.enabled, torch.backends.mkldnn.deterministic, precision,
                   torch.is_grad_enabled(), torch.autograd.is_multithreading_enabled(), np.geterr(), kept_window())

    def install(self):
        torch.set_num_threads(self.threads)
        if torch.get_num_interop_threads() != self.interop_threads:
            torch.set_num_interop_threads(self.interop_threads)
        torch.set_default_dtype(self.dtype)
        torch.use_deterministic_algorithms(self.deterministic, warn_only=self.warn_only)
        torch.utils.deterministic.fill_uninitialized_memory = self.fill_uninitialized
        if torch.get_float32_matmul_precision() != self.matmul_precision:
            torch.set_float32_matmul_precision(self.matmul_precision)
        torch.backends.mkldnn.enabled = self.mkldnn
        torch.backends.mkldnn.deterministic = self.mkldnn_deterministic
        torch.set_grad_enabled(self.grad_enabled)
        torch.autograd.set_multithreading_enabled(self.autograd_threads)
        np.seterr(**self.numpy_errors)
        _WINDOW.set(self.window)


class _WorkerUnavailable(Exception):
    pass


def _start_worker(payload, settings):
    global _worker_step, param_geometry
    _worker_step = None
    try:
        settings.install()
        model, options = pickle.loads(payload)
        if not _plain_cpu_context() or _WorkerSettings.current() != settings:
            return
    except Exception:
        return
    # This module reads only the original graph. Each reduced LimitModel computes its own geometry in program.py.
    param_geometry = functools.cache(param_geometry)
    _worker_step = functools.partial(_first_step, model=model, **options)


def _in_worker(h):
    if _worker_step is None:
        raise _WorkerUnavailable
    result = _worker_step(h)
    gc.collect()  # also release cyclic tapes after a refusal, which exits _run before its collection
    return result


def first_steps(model, optimizer, *, betas: tuple[float, float], batch: int, seq_len: int, data: DataLaw,
                replicas: int = REPLICAS, virtual: int = VIRTUAL, seed: int = 0,
                groups=None, workers: int = 1) -> dict[str, FirstStep | Undetermined]:
    """Every stepped group's (of ``groups``, default all) `FirstStep` (module docstring) of a `torch_model.GraphModel`
    rendered for ``optimizer``, or why it is undetermined (`Unbounded`: by its own bound, its estimate kept). Adam's eps
    is what `EngineOptimizer` runs, `DEFAULT_EPS` times the rule's (in the limit: vanishing, held or dominating by its
    width exponent against the gradient's). ``batch`` x ``seq_len``: the probe batch, drawn from ``data`` per replica;
    uniform targets with class-constant init logits refuse a group (`_NO_GRADIENT`); replica seeds ``seed`` onwards
    (``replicas``, the same at V and 2V), shared by the model's groups. Multiple workers run eligible CPU groups in
    spawned processes in the caller's numerical context. Results retain rule order. Guard scripts for spawn."""
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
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
    options = dict(optimizer=optimizer, betas=betas, batch=batch, seq_len=seq_len, data=data, replicas=replicas,
                   virtual=virtual, seed=seed)
    if workers > 1 and len(groups) > 1 and (inputs := _worker_inputs(model, options)) is not None:
        try:
            with ProcessPoolExecutor(min(workers, len(groups)), mp_context=multiprocessing.get_context("spawn"),
                                     initializer=_start_worker, initargs=inputs) as pool:
                return dict(zip(groups, pool.map(_in_worker, groups), strict=True))
        except _WorkerUnavailable:
            pass
    return {h: _first_step(h, model=model, **options) for h in groups}


@dataclass(frozen=True)
class Executed:
    """The executed first step's quadratic model at one finite width: ``kappa`` (`_richardson`'s) with standard error
    ``se``, ``a`` = E[a] and ``b`` = E[b] (Richardson-extrapolated) with ``a_se``, ``b_se``."""
    kappa: float
    se: float
    a: float
    a_se: float
    b: float
    b_se: float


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
                f0 = _flat(at(0.0))
                h = _pilot(lambda c: _flat(at(c)) - f0)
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
    a, b = (4 * y[:, 2] - y[:, 0]) / 3, (4 * y[:, 3] - y[:, 1]) / 3
    return Executed(kappa, _se(psi), a.mean().item(), _se(a), b.mean().item(), _se(b))
