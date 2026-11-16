"""Train an engine graph in the infinite-width limit (Tensor Programs), under the engine's rules.

`LimitModel` runs the network `torch_model.GraphModel` runs (cross-entropy loss, `EngineOptimizer`'s
Adam / Muon / SGD with the engine's per-parameter lr and eps), but every tensor is a `Series` in the
width ratio r: the exact limit of (tensor / r^e) for each order e, sampled over particles. Matrices
whose two sides grow are never materialised: their init part is a `GaussianMatrix` (NETSOR-transpose),
their updates finite-rank or entrywise (`updates.py`). Everything else (embeddings, heads, gains,
biases) is an explicit series of arrays.

What the network *is* comes from the executor's single sources, not from this module: each op's
computation on arrays, its parameter's init and its base constants (its primitive's execution half,
`tensor_engine.primitives`), the inputs' encodings (`torch_ops.ENCODINGS`), the repeated blocks
(`roles.blocks`) and each stream's block count (`torch_model.Shape.blocks`). Which series operation an
op is (a moment over growing dims, a smooth map expanded in r, a fixed linear map, a sum) is its
primitive's `limit`; Gaussian conditioning, parities and the update terms are here. Two properties of a
smooth map, being odd and its degree of positive homogeneity, are probed numerically on the executed
function.

Scope and approximations (each one says where a mismatch with finite width could come from):
* width -> infinity at fixed batch, positions, depth and number of steps (TP's limit);
* backward passes retain the represented series window; a normaliser uses its exact derivative at the full series
  (`Tape.smooth`'s ``radial``);
* moments are their LLN limits; their r^-1/2 fluctuations are dropped, except that a moment whose LLN limit is
  exactly zero (the logits of a muP head, a LoRA's A x with the rank fixed, per-head scores over growing heads) is
  kept as its fluctuation: a scaled particle contraction per output coordinate (`series.bilinear`,
  `Layout.collapsed`), shared by every later use. For a normalized fresh Gaussian readout with V particles this is
  V^-1/2 sum_i v_i F_i, conditionally Gaussian with covariance V^-1 sum_i F_i F_i^T. This is a Monte Carlo
  approximation of the limiting covariance; under the fresh-readout theorem's assumptions its error vanishes as
  V -> infinity. The unconditional finite-V law can be a Gaussian mixture (the unit-variance linear witness has excess
  kurtosis 6/V). After step 0 the reader is trained: `claim_bridge.TRAINED_READER_OPEN`.
  `fluctuations=False` reports them at init in `Trace.fluctuations` instead (an RMS estimate under
  independent centered-coordinate assumptions; the LLN-only limit, in which a LoRA's adapters never move);
* entrywise updates (Adam) integrate over a fixed sample of coordinates (`sample`);
* Gaussian conditioning and Z-dot regressions are in-sample over the particles: their error grows with `Trace.fill`,
  which every step raises
  (findings 2026-10-13 'Four-step TP depth slopes were a particle artifact and a layer-average transient');
* a random init (one that differs between two seeds) is assumed sign-symmetric: it is a parity
  source (true of the registry's Gaussian inits).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction

import torch
import torch.nn.functional as F

from .. import roles
from .. import torch_ops as ops
from ..assumptions import NORM_EPS_DOMINANCE, DataLaw, Stated
from ..calculus import Transform, with_settings
from ..exponents import Envelope
from ..errors import LimitUnsupported
from ..graph import Dim, Graph, Op, Tensor
from ..param_geometry import param_geometry
from ..parameterization import rule_for
from ..primitives import of
from ..primitives.base import weight_std
from ..provenance import source
from ..sde import Undetermined
from ..solve import upstream_ops, upstream_params
from ..torch_model import AxisRatios, Shape
from . import BASE_EPS, MOVED_TOL
from .claim_bridge import gaussian_weight_power, sum_power
from .gaussian import GaussianMatrix
from .nulltest import Resolution
from .series import Saturated, Scalar, Series, Term, par_generic, par_mul
from .spaces import split
from .tape import Layout, Node, Tape, regroup
from .updates import Hyper, take_unreached



INDEPENDENT_COORDINATES = Stated(
    "independent summed coordinates",
    "without fluctuations, an init fluctuation recorded for a zero-limit sum, or carried through a reduction, is an RMS "
    "estimate reading the summed coordinates as independent and centred (sqrt(n)), not derived from their covariance")


def to_scalar(m, ratios: dict) -> Scalar:
    """A rule (Mono or Envelope) at width ratio r as c * r^e, other axes at their ratios. An envelope
    keeps the term that dominates as r -> infinity."""
    if isinstance(m, Undetermined):
        raise ValueError(f"coefficient is undetermined: {m.reason}")
    at = AxisRatios({**ratios, "width": 1.0})
    groups = m.groups if isinstance(m, Envelope) else ((m,),)
    e, c = max(min((t.get("width"), t.value(at)) for t in g) for g in groups)
    return Scalar(c, e)


def transform_of(optimizer, param, geometry, momentum: float | None = None) -> Transform:
    """The transform `EngineOptimizer` runs on this parameter (its ``geometry``) under the engine descriptor
    (unconstrained: the limit has no manifolds; ``momentum`` overrides its own, as `EngineOptimizer`'s), checked to
    have an update rule in the limit (`Transform.limit_rule`)."""
    manifold = optimizer.manifold_for(param, geometry)
    if manifold is not None:
        raise LimitUnsupported(
            f"limit of {optimizer.name}: parameter {param.name!r} uses the unsupported "
            f"{manifold.description}")
    transform = with_settings(optimizer.transform_for(param, geometry), momentum=momentum)
    transform.limit_rule()
    return transform


def _vanishing(node: Node) -> bool:
    """Whether a tensor's r^0 coefficient is zero (scores of a softmax that is uniform in the limit)."""
    return node.value.lead is None or node.value.lead < 0


def mark_init(value: Series, init: Series | None) -> None:
    """Record in each order of ``value`` the part that is the same random variable as at init."""
    if init is None:
        return
    for e, t in list(value.terms.items()):
        t0 = init.terms.get(e)
        if t0 is not None and t0.coef.shape == t.coef.shape and not t.comps and not torch.equal(t0.coef, t.coef):
            value.terms[e] = Term.of([(t0.coef, t0.parity, t0.dependencies),
                                      (t.coef - t0.coef, t.parity, t.dependencies)])


def symmetry(fn, shape: tuple, dtype) -> tuple[int | None, bool]:
    """(degree, odd) of an array map, probed on a random input of ``shape``: degree 0 or 1 if fn is
    positively homogeneous of that degree (fn(2x) = 2^d fn(x)), else None; odd if fn(-x) = -fn(x)."""
    x = torch.randn(shape, generator=torch.Generator().manual_seed(0), dtype=dtype)
    y = fn(x)

    def same(a, b):
        return torch.allclose(a, b, rtol=1e-9, atol=1e-12)
    y2 = fn(2 * x)
    degree = 0 if same(y2, y) else 1 if same(y2, 2 * y) else None
    return degree, same(fn(-x), -y)


class LogitsGrow(RuntimeError):
    """The loss inputs grow with width (`LimitModel.backward`): the limit has no finite loss."""


@dataclass
class Trace:
    """What a limit run recorded. values[t][(tensor, layer)]: Series of the tensor in the forward pass
    before update t+1 (t = 0 is init; t = steps is after the last update). grads[t][(tensor, layer)]:
    its loss gradient at step t. updates[t][param key]: (exponent, RMS coefficient) of the effective
    weight's change at update t+1. fluctuations[(tensor, layer)]: (exponent, RMS coefficient) of the
    init fluctuation of moments whose LLN limit is zero."""
    values: list = field(default_factory=list)
    grads: list = field(default_factory=list)
    updates: list = field(default_factory=list)
    fluctuations: dict = field(default_factory=dict)
    issues: list = field(default_factory=list)     # what the limit could not determine (`LimitModel.issue`)
    stated: list = field(default_factory=list)     # (where, Stated): approximations it rests on (`LimitModel.rests_on`)
    masks: list = field(default_factory=list)      # masks[t][(tensor, layer)]: entries that are exactly -inf, if any
    saturated: int | None = None                   # the step whose forward pass met a bounded map's input growing with r
    resolution: Resolution | None = None           # the run's null tests of law-of-large-numbers sums (`nulltest`)
    crossover: float | None = None                 # smallest reported impractical optimizer or norm-eps crossover
    fill: float = 0.0                              # the largest `GaussianMatrix.fill` of the run
    zdot_raw_moment_standard_errors: dict = field(default_factory=dict)  # pre-whitening cross-product mean SEMs

    def movement_rms(self, key: tuple[str, int], start: int, end: int, width_ratio: float = 1.0) -> float:
        """RMS of a tensor's change between two recorded forward passes."""
        if not 0 <= start < end < len(self.values):
            raise ValueError(f"movement needs 0 <= start < end < {len(self.values)}, got {start}, {end}")
        if key not in self.values[start] or key not in self.values[end]:
            raise KeyError(f"tensor {key!r} was not recorded at both movement endpoints")
        return (self.values[end][key] - self.values[start][key]).value_rms(width_ratio)


class GrownMatrix:
    """A weight whose two sides grow: Gaussian init (never materialised) plus a list of updates."""

    def __init__(self, key: str, layout: Layout, out_dims, in_dims, scale: Scalar | None, hyper: Hyper,
                 gen: torch.Generator, dtype, sample: int, resolution: Resolution | None = None):
        self.key, self.hyper, self.gen, self.sample, self.resolution = key, hyper, gen, sample, resolution
        self.c_out, self.base_out, self.grow_out = layout.space(out_dims)
        self.c_in, self.base_in, self.grow_in = layout.space(in_dims)
        self.scale = scale
        self.members = 1                          # members of a stack that a per-member rule treats on their own
        # the parities that can zero a moment over the input side and over the output side (`Layout.along`)
        self.along = (lambda parity: layout.along(parity, in_dims), lambda parity: layout.along(parity, out_dims))
        self.gauss = None
        if scale is not None:
            layout.add_source(key, tuple(out_dims) + tuple(in_dims))
            self.gauss = GaussianMatrix(key, self.c_in, self.c_out, self.base_out / self.base_in, gen, dtype,
                                        along=self.along)
        self.updates: list = []
        self.step_updates: list[list] = []        # per update: the FiniteRank terms it added
        self.pairs: list = []                     # this step's (D, X) gradient factors, column series
        self.history: list = []                   # per step: its list of (D, X)
        # the transform's update in the limit (`tp.limits`) and its own state term, if any (Adam's)
        self.rule = None if hyper.transform is None else hyper.transform.limit_rule()
        self.own = None if self.rule is None else self.rule.grown_state(self)
        if self.own is not None:
            self.updates.append(self.own)

    def act(self, x: Series, transpose: bool) -> Series:
        """W x (or W^T x) for x a series of (coords, columns) arrays. The Gaussian's variance ratio and Z-dot factor
        (rho = fan_out / fan_in in `GaussianMatrix`) carry the base sizes; their powers of r are added here: W^T y is
        r^((p_out - p_in) / 2) larger than ``scale`` says and its Z-dot r^(p_out - p_in), W x's Z-dot
        r^((p_in - p_out) / 2) (p: a side's number of growing dims)."""
        out = Series()
        if self.gauss is not None:
            skew = Fraction(self.grow_out - self.grow_in, 2)
            hat_shift, dot_shift = (skew, 2 * skew) if transpose else (Fraction(0), -skew)
            for e, t in x.terms.items():
                parts = self.gauss.parts(t.coef, t.parity, transpose, t.dependencies)
                for shift, part in ((hat_shift, parts.hat), (dot_shift, parts.dot)):
                    if part is not None:
                        z, par, dependencies = part
                        out.add_parts(e + self.scale.exp + shift, [(z * self.scale.coef, par, dependencies)], t.origin)
        for u in self.updates:
            out = out + u.apply(x, transpose)
        return out.prune()

    def discard(self) -> None:
        """Forget this step's gradient factors (a frozen weight is never updated)."""
        self.pairs = []

    def step(self, t: int) -> list:
        """Apply update t (1-based) from the gradient factors recorded since the last step."""
        self.history.append(self.pairs)
        self.pairs = []
        added = self.rule.grown_step(self, t)
        self.updates.extend(added)
        self.step_updates.append(added)
        return added

    def step_rms(self, t: int):
        """(exponent, RMS coefficient) of the effective weight's change at update t."""
        return self.rule.grown_rms(self, t)


class GroupedMatrix:
    """A stack of independent weights (`Param.group_dims`, a fixed number of members) whose two sides grow: one
    `GrownMatrix` per member, each with its own Gaussian init, gradient factors and update (per-member Muon, per-member
    sphere). Members read the shared input (broadcast) or each its own slice of the input (batched)."""

    def __init__(self, key: str, layout: Layout, group_dims, out_dims, in_dims, scale: Scalar | None, hyper: Hyper,
                 gen: torch.Generator, dtype, sample: int, resolution: Resolution | None = None):
        self.out_dims = out_dims
        self.members = [GrownMatrix(f"{key}[{g}]", layout, out_dims, in_dims, scale, hyper, gen, dtype, sample, resolution)
                        for g in range(math.prod(layout.vsize(d) for d in group_dims))]

    def discard(self) -> None:
        for m in self.members:
            m.discard()

    def step(self, t: int) -> list:
        return [u for m in self.members for u in m.step(t)]

    def step_rms(self, t: int):
        """(exponent, RMS coefficient over the members) of the effective weights' change at update t."""
        sizes = [m.step_rms(t) for m in self.members]
        live = [s for s in sizes if s is not None]
        if not live:
            return None
        top = max(e for e, _ in live)
        return top, (sum(c * c for e, c in live if e == top) / len(sizes)) ** 0.5


class LimitModel:
    """An engine graph trained in the infinite-width limit (see module docstring).

    ``base``: base size per dim (sizes are base * r^width_exponent, as `Shape`); ``base_depth``: blocks per
    stream; ``ratios``: other axes' ratios (depth, ...), width is the limit's variable. ``virtual``:
    particles per unit of base size of a growing dim; ``sample``: coordinate sample for Adam's
    entrywise updates; ``test_updates``: the update rules' inner products are tested against zero like the tape's sums
    (`nulltest`). Off by default: an update's sums are weak means of sign-like or low-rank factors that the test's resolution
    floor at few particles reads as zero (K3 AttnRes, SGD, V = 2: 23 delta rows move to r^-1/2 with the test, none without;
    `docs/findings_log.md`), and no residue of an update sum has been found; ``training``: random ops (dropout) draw their masks, fresh at every forward pass (False: the
    mean-field network, every mask replaced by its mean). ``self.graph`` is ``graph`` with one dim per index space
    (`spaces.split`): its ops, not the caller's, key the model's maps (tensor and parameter names are the caller's)."""

    VIRTUAL, SAMPLE = 64, 1024      # the defaults of ``virtual`` and ``sample``

    def __init__(self, graph: Graph, derivation, rules, optimizer, base: dict, base_depth: dict | None = None,
                 ratios: dict | None = None, *, base_lr: float = 1e-2, base_eps: float | None = BASE_EPS,
                 betas=(0.9, 0.99), momentum: float | None = None, virtual: int = VIRTUAL, sample: int = SAMPLE,
                 seed: int = 0, dtype=torch.float64, fluctuations: bool = True, training: bool = True,
                 test_updates: bool = False, data: DataLaw | None = None):
        if any(p.ball is not None for p in graph.params.values()):
            raise NotImplementedError("a parameter with a norm ball: the limit does not execute the forward-time "
                                      "renormalisation")
        graph, base = split(graph, base)        # one dim per index space: the layout reads dims by name
        self.graph, self.rules, self.optimizer, self.data = graph, rules, optimizer, data
        self.layout = Layout(graph, base, virtual)
        self.resolution = Resolution()          # the run's null tests, of the tape's sums and the update rules' (`nulltest`)
        self.update_resolution = self.resolution if test_updates else None
        self.ratios = {k: float(v) for k, v in (ratios or {}).items() if k != "width"}
        self.base_depth = dict(base_depth or {})
        self.dtype, self.sample = dtype, sample
        self.gen = torch.Generator().manual_seed(seed)
        self.betas = betas
        self.shape = Shape(self.layout.base, AxisRatios({**self.ratios, "width": 1.0}), self.base_depth)
        self.blocks = roles.blocks(graph)
        self.in_block = {op: s for s, block in self.blocks.items() for op in block.ops}
        self.factors = {name: to_scalar(m, self.ratios) for name, m in derivation.factors.items()}
        # op -> the width exponent of the moment its fixed eps outgrows (`Derivation.eps_crossovers`): a limit rule
        # that can hold eps at that scale (the derivation's regime) and adds the op to ``held``
        self.eps_moments = {c.tensor: c.leading for (_, name), found in derivation.crossovers.items() for c in found
                            if c.claim == NORM_EPS_DOMINANCE.name and c.axis == "width" and c.tensor == name}
        self.held: set[str] = set()
        self.hyper = {}
        geometry = param_geometry(graph)
        self.init: dict[str, Scalar | None] = {}     # effective weight's init scale (multiplier folded in)
        for name, p in graph.params.items():
            r = rule_for(rules, name, p.trainable)
            if r.lr is None:                # frozen or untrained: kept at its init, never stepped (`step`)
                self.hyper[name] = Hyper(None, None, None, to_scalar(r.multiplier, self.ratios), betas)
            else:
                lr = Scalar(base_lr) * to_scalar(r.lr, self.ratios)
                eps = None if (base_eps is None or r.eps is None) else Scalar(base_eps) * to_scalar(r.eps, self.ratios)
                self.hyper[name] = Hyper(transform_of(optimizer, p, geometry[name], momentum), lr, eps,
                                         to_scalar(r.multiplier, self.ratios), betas)
            self.init[name] = None if r.init_std is None else to_scalar(r.init_std, self.ratios) * self.hyper[name].mult
        # the executor's context at the base shape (growing dims at their virtual size); factors and multipliers
        # are 1 there because the limit applies them as series scalars (their exponents in r)
        self.ctx = ops.Context(size=self.layout.vsize, base_size=lambda d: self.layout.base[d.name],
                               factor=lambda op: 1.0, init_scale=self._init_coef, multiplier=lambda op: 1.0,
                               base_residuals=self._base_residuals, base_std={}, training=training,
                               runtime_size=self._runtime_size, ratios=self.shape.ratios)
        self._runtime_shapes: dict[str, tuple[int, ...]] = {}
        self._symmetry: dict[Op, tuple] = {}
        self.params: dict[str, object] = {}
        self.state: dict[str, dict] = {}
        for op in graph.ops:
            if op.param is None:
                continue
            for layer in range(self._copies(op)):
                key = self._param_key(op, layer)
                if key not in self.params:
                    self.params[key] = self._init(op, key)
                    transform = self.hyper[op.param.name].transform
                    self.state[key] = {} if transform is None else transform.limit_rule().new_state()
        self.tape = Tape(self.layout, dtype, fluctuations, self.resolution)
        self.fluctuations: dict = {}
        self.issues: list = []                 # what the limit could not determine (`Trace.issues`)
        self.stated: list = []                 # `Trace.stated`
        self.backward_refused: dict = {}       # tensor -> {why gradients through it are undetermined: for which params}
        self.residual = None                   # the last cross-entropy seed (batch, positions, classes)
        self.sign_steps: set[str] = set()      # the groups whose first step was an undamped sign step
        self.step_refused: dict = {}           # op output -> why a step moving its input is undetermined
        self._degenerate: dict = {}            # op output -> (why its rule degenerates at init, on which entries)
        self._init_inputs: dict = {}           # op output -> its input at init (`init_input`)
        self.smooth_reach: dict = {}           # op output -> how far into its smooth region the last step reached
        self._fluct_step = 0
        self.init_values: dict = {}
        self.param_init = {k: p.value for k, p in self.params.items() if isinstance(p, Node)}

    # ----- setup ----------------------------------------------------------------------------
    def blocks_of(self, stream: str) -> int:
        """Blocks of a stream: its base depth scaled by its own depth axis (`Shape.blocks`)."""
        return self.shape.blocks(self.graph, stream)

    def _copies(self, op: Op) -> int:
        return self.blocks_of(self.in_block[op]) if op in self.in_block else 1

    def _init_coef(self, op: Op) -> float | None:
        init = self.init[op.param.name]
        return None if init is None else init.coef

    def _base_residuals(self, op: Op) -> int:
        stream = self.in_block[op]
        return self.blocks[stream].residuals * self.base_depth[stream]

    def _init(self, op: Op, key: str):
        p, h, init = op.param, self.hyper[op.param.name], self.init[op.param.name]
        shape = tuple(self.layout.vsize(d) for d in p.shape)
        axes = tuple(p.shape)
        group = p.group_dims
        group_grows = any(self.layout.grows(d) for d in group)
        # a broadcast stack whose group grows is one Gaussian matrix with the group among its output dims (every member
        # reads the same input); a stack of a fixed number of members is that many matrices; a batched stack with a
        # growing group is block-diagonal with fixed blocks, an explicit array
        stacked = bool(group) and group_grows and not op.attrs.get("batched")
        out_dims = group + p.out_dims if stacked else p.out_dims
        grows_out = any(self.layout.grows(d) for d in out_dims)
        grows_in = any(self.layout.grows(d) for d in p.in_dims)
        if of(op).applies_matrix and grows_out and grows_in and (not group_grows or stacked):
            scale = None
            if init is not None:     # relative to entries 1/sqrt(fan-in): weight_std r^e x sqrt(base_in r^growing)
                _, base_in, growing = self.layout.space(p.in_dims)
                scale = Scalar(weight_std(op, self.ctx) * math.sqrt(base_in), init.exp + gaussian_weight_power(growing))
            if group and not stacked:
                return GroupedMatrix(key, self.layout, group, p.out_dims, p.in_dims, scale, h, self.gen, self.dtype,
                                     self.sample, self.update_resolution)
            matrix = GrownMatrix(key, self.layout, out_dims, p.in_dims, scale, h, self.gen, self.dtype, self.sample,
                                 self.update_resolution)
            if stacked:         # the members of the stack: their own matrices to a per-member rule (Muon)
                matrix.members = math.prod(self.layout.vsize(d) for d in group)
            return matrix
        parameter_map = op.attrs.get("parameter_map")
        if parameter_map is not None and parameter_map.storage_shape:   # stored as the executor stores it (`param`)
            axes = tuple(parameter_map.storage_shape)
            shape = tuple(self.layout.vsize(d) for d in axes)
        if init is None:
            return Node(Series(), axes, shape, key)
        seed = int(torch.randint(0, 2 ** 62, (1,), generator=self.gen))
        value, again = (self._draw(op, shape, init.coef, s) for s in (seed, seed + 1))
        if not bool(torch.any(value != 0)):
            return Node(Series(), axes, shape, key)
        if torch.equal(value, again):
            parity = {}
        else:       # a random init is a parity source of the sums along its own dims (`Layout.along`)
            parity = source(key)
            self.layout.add_source(key, axes)
        return Node(Series.of(value, init.exp, parity), axes, shape, key)

    def _draw(self, op: Op, shape: tuple, scale: float, seed: int) -> torch.Tensor:
        """The parameter's init as the executor draws it (`Primitive.init`), at the virtual shape."""
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)       # the CPU stream only, as the fork restores
            return of(op).init(op, list(shape), scale, self.ctx).to(self.dtype)

    def factor(self, op: Op) -> Scalar:
        """The op's fused multiplier: fixed, or derived times its base value (`Primitive.base_factor`)."""
        fixed = op.attrs.get("factor")
        if fixed is not None:
            value = to_scalar(fixed, self.ratios)
            return Scalar(op.attrs.get("base_factor", 1.0) * value.coef, value.exp)
        s = self.factors[op.output.name]
        return Scalar(op.attrs.get("base_factor", 1.0) * of(op).base_factor(op, s.coef, self.ctx), s.exp)

    # ----- forward ----------------------------------------------------------------------------
    def _key(self, t: Tensor, layer: int, block: str | None) -> tuple:
        op = t.producer
        if op is not None and of(op).stream_role == "start" and t.name in self.blocks:
            last = self.blocks[t.name].output.name
            if block == t.name:
                return (t.name, 0) if layer == 0 else (last, layer - 1)
            return (last, self.blocks_of(t.name) - 1)
        if op is not None and op in self.in_block:
            stream = self.in_block[op]
            return (t.name, layer) if block == stream else (t.name, self.blocks_of(stream) - 1)
        return (t.name, 0)

    def forward(self, tokens: torch.Tensor, step: int = 0, inputs: dict | None = None) -> dict:
        """One forward pass on the tape; returns {(tensor, layer): Node}. Graph inputs are built by their
        encoding (`torch_ops.ENCODINGS`) from ``tokens`` (batch, positions), or given in ``inputs`` (name ->
        (batch, positions, *dims)), as `GraphModel.forward`."""
        self.tape.clear()
        self.values = {}                # the previous pass's arrays are released before this one's are built
        self.batch, self.positions = tokens.shape
        self.tokens = tokens
        values: dict[tuple, Node] = {}
        given = dict(inputs or {})
        self._runtime_shapes = {}
        for t in self.graph.tensors.values():
            if t.producer is not None:
                continue
            if any(self.layout.grows(d) for d in t.dims):
                raise NotImplementedError(f"input {t.name!r} has a width-growing dim")
            if t.name in given:
                x = given[t.name]
            else:
                build = ops.ENCODINGS[t.encoding].build
                if build is None:
                    raise ValueError(f"input {t.name!r} is {t.encoding}: pass it as inputs={{{t.name!r}: tensor}}")
                x = build(tokens, self.layout.base[t.dims[0].name])
            x = x.to(self.dtype)
            self._runtime_shapes[t.name] = tuple(x.shape)
            axes = self.act_axes(t)
            if len(axes) != x.ndim:
                raise ValueError(f"input {t.name!r}: TP physical rank {x.ndim} does not match axes {axes}")
            values[(t.name, 0)] = Node(Series.of(x), axes, tuple(x.shape), t.name)
        done = set()
        self._fluct_step = step
        for op in self.graph.ops:
            if op in done:
                continue
            if op in self.in_block:
                stream = self.in_block[op]
                block = self.blocks[stream].ops
                for layer in range(self.blocks_of(stream)):
                    for bop in block:
                        self._run(bop, values, layer, stream)
                done.update(block)
            else:
                self._run(op, values, 0, None)
        self.values = values
        return values

    def _runtime_size(self, name: str, axis: int) -> int:
        if name not in self._runtime_shapes:
            raise ValueError(f"runtime extent source input {name!r} was not provided")
        return self._runtime_shapes[name][axis]

    # ----- what a primitive's `limit` uses ---------------------------------------------------------------
    @property
    def at_init(self) -> bool:
        """Whether this forward pass is at init (step 0), where fluctuations are recorded."""
        return self._fluct_step == 0

    def param(self, op: Op, layer: int):
        """The op's parameter in this layer (a tape node, a `GrownMatrix` or a `GroupedMatrix`)."""
        key = self._param_key(op, layer)
        value = self.params[key]
        if op.attrs.get("parameter_detached"):
            value = self.tape.detach(value, f"{key}.detach")       # named per layer, like the map node below
        parameter_map = op.attrs.get("parameter_map")
        if parameter_map is None:
            return value
        if self.is_grown(value):
            raise NotImplementedError(f"parameter map on grown parameter {op.param.name!r}")
        fn = parameter_map.apply
        degree, odd = symmetry(fn, value.shape, self.dtype)
        return self.tape.smooth(fn, [value], [degree], self._mapped_axes(op, value.axes), odd=odd,
                                name=f"{key}.map")     # `compare._floor` reads the parameter off the key

    @staticmethod
    def _mapped_axes(op: Op, stored: tuple) -> tuple:
        """The axes of a mapped parameter: each output axis's storage axis (`ParameterMap.axes`)."""
        parameter_map = op.attrs["parameter_map"]
        if not parameter_map.storage_shape:
            return stored
        if None in parameter_map.axes:
            raise NotImplementedError(f"parameter map of {op.param.name!r} merges storage axes")
        return tuple(stored[axis] for axis in parameter_map.axes)

    def _param_key(self, op: Op, layer: int) -> str:
        """Depth ties reuse both the weight and its accumulated gradient/update state."""
        if op not in self.in_block or op.param.name in self.graph.depth_tied:
            layer = 0
        return f"{op.param.name}__{layer}"

    @staticmethod
    def is_grown(w) -> bool:
        return isinstance(w, (GrownMatrix, GroupedMatrix))

    def act_axes(self, tensor_or_dims) -> tuple:
        """Tape axes in the tensor's verified physical order, or the canonical order for bare feature dims."""
        if isinstance(tensor_or_dims, Tensor):
            layout = tensor_or_dims.physical_layout
            if layout is not None:
                canonical = (len(layout) == 2 + len(tensor_or_dims.dims) and layout[0] == "batch"
                             and layout[2:] == tensor_or_dims.dims)
                if canonical:
                    return ("B", "P", *tensor_or_dims.dims)
                return tuple("B" if axis == "batch" else axis if isinstance(axis, Dim) else ("P", index)
                             for index, axis in enumerate(layout))
            dims = tensor_or_dims.dims
        else:
            dims = tensor_or_dims
        return ("B", "P") + tuple(dims)

    def validate_axes(self, node: Node, tensor: Tensor, op: Op, name: str) -> None:
        expected = self.act_axes(tensor)
        if node.axes != expected:
            parameter = "" if op.param is None else f" (parameter {op.param.name!r})"
            raise ValueError(f"{op.kind} {name}{parameter}: TP axis order for input {tensor.name!r} is "
                             f"{node.axes}, expected {expected}")

    def linear_map(self, op: Op, x: Node, fn, name: str, sums: tuple = (), axes: tuple | None = None) -> Node:
        """Apply a fixed map after checking its traced input and carrying its traced output layout (a regroup's keys
        mapped onto its output dims, `tape.regroup`)."""
        axes = self.map_axes(op, x, name, axes)
        return self.fixed_map(x, fn, axes, name, sums, segments=regroup(op, self.layout.base))

    def map_axes(self, op: Op, x: Node, name: str, axes: tuple | None = None) -> tuple:
        """A fixed map's output axes (default its output's traced layout), after checking its traced input."""
        self.validate_axes(x, op.inputs[0], op, name)
        if axes is None and op.inputs[0].physical_layout is not None and op.output.physical_layout is None:
            raise ValueError(f"{op.kind} {name}: TP physical layout for output {op.output.name!r} is unverified")
        return self.act_axes(op.output) if axes is None else axes

    def fixed_map(self, x: Node, fn, axes: tuple, name: str = "", sums: tuple = (),
                  expected_axes: tuple | None = None, what: str = "fixed map", segments: tuple = ()) -> Node:
        """The single checked path for fixed maps, including maps of internal tape nodes."""
        expected = x.axes if expected_axes is None else expected_axes
        if x.axes != expected:
            raise ValueError(f"{what} is {x.axes}, expected {expected}")
        return self.tape.linear_map(x, fn, axes, name, sums=sums, segments=segments)

    def fn(self, op: Op):
        """The op's computation on arrays, as the executor runs it (`Primitive.run`), at factor 1:
        fn(*inputs) without a parameter, fn(input, w) with one."""
        run = of(op).run
        if op.param is None:
            return lambda *xs: run(op, list(xs), None, self.ctx)
        return lambda x, w: run(op, [x], w, self.ctx)

    def smooth(self, fn, op: Op, x: Node, axes, name: str, shift=0, radial: tuple | None = None) -> Node:
        """A single-input smooth map, its degree and oddness probed once per op (`symmetry`); ``radial``: a normaliser's
        (`Tape.smooth`)."""
        if op not in self._symmetry:
            self._symmetry[op] = symmetry(fn, x.shape, self.dtype)
        degree, odd = self._symmetry[op]
        return self.tape.smooth(fn, [x], [degree], axes, shift=shift, odd=odd, name=name, radial=radial)

    def _run(self, op: Op, values: dict, layer: int, block: str | None) -> None:
        primitive = of(op)
        if not primitive.executed:
            raise NotImplementedError(f"op kind {op.kind!r} is not executed (its primitive has no `run`)")
        xs = [values[self._key(t, layer, block)] for t in op.inputs]
        for tensor, node in zip(op.inputs, xs):
            if tensor.physical_layout is not None:
                self.validate_axes(node, tensor, op, f"{op.output.name}@{layer}")
        carries_noncanonical = any(tensor.physical_layout is not None
                                   and node.axes != ("B", "P", *tensor.dims)
                                   for tensor, node in zip(op.inputs, xs))
        if carries_noncanonical and op.output.physical_layout is None and not primitive.tp_layout_transform:
            raise ValueError(f"{op.kind} {op.output.name}@{layer}: TP physical layout for output "
                             f"{op.output.name!r} is unverified")
        if not primitive.limit_masked and any(x.mask is not None for x in xs):
            raise NotImplementedError(f"{op.kind} {op.output.name}: an input is key-masked (-inf entries) and the "
                                      "op's limit does not read the mask")
        try:
            out = primitive.limit(op, self, xs, layer, f"{op.output.name}@{layer}")
        except Saturated as e:
            raise Saturated(f"{op.kind} {op.output.name} (layer {layer}): {e}") from None
        expected_axes = self.act_axes(op.output)
        if op.output.physical_layout is not None and out.axes != expected_axes:
            raise ValueError(f"{op.kind} {op.output.name}@{layer}: TP axis order for output {op.output.name!r} is "
                             f"{out.axes}, expected {expected_axes}")
        key = (op.output.name, layer)
        if self._fluct_step == 0:
            self.init_values[key] = out.value
            self._carry_fluctuation(op, out, layer)
        else:
            mark_init(out.value, self.init_values.get(key))
        values[key] = out

    def _carry_fluctuation(self, op: Op, out: Node, layer: int) -> None:
        """An op linear in a tensor whose LLN limit is zero at init carries its fluctuation
        (`Primitive.limit_fluctuation`)."""
        if not out.value.is_zero:
            return
        src = f"{op.inputs[0].name}@{self._key(op.inputs[0], layer, self.in_block.get(op))[1]}"
        if src not in self.fluctuations:
            return
        carried = of(op).limit_fluctuation(op, self, layer, *self.fluctuations[src])
        if carried is not None:
            self.fluctuations[out.name] = carried

    def issue(self, message: str) -> None:
        """Record something the limit could not determine (`Trace.issues`), once."""
        if message not in self.issues:
            self.issues.append(message)

    def refuse_backward(self, tensor: str, message: str, params: frozenset | None = None) -> None:
        """Record that gradients flowing back through ``tensor`` are undetermined for ``params`` (None: every parameter
        `behind` it) (`issue`, and `backward_refused` for readers that can scope it)."""
        self.issue(message)
        self.backward_refused.setdefault(tensor, {})[message] = params

    def behind(self, name: str) -> set[str]:
        """The parameters whose gradient flows back through tensor ``name``: those upstream of it, and in a repeated
        block every parameter of the block (the next layer's copy reads them through the stream)."""
        op = self.graph.tensors[name].producer
        stream = self.in_block.get(op)
        block = self.blocks[stream].ops if stream is not None and self.blocks_of(stream) > 1 else ()
        return upstream_params([self.graph.tensors[name]]) | {o.param.name for o in block if o.param is not None}

    def coincident_rows(self, tensor: str) -> bool:
        """Whether a held-out row of ``tensor`` can equal a step row with positive probability: it reads token ids
        (a finite law, `data`'s, sum_t p_t^2 > 0; no law given: not assumed otherwise) and no continuous input."""
        inputs = {t.name: t for op in upstream_ops([self.graph.tensors[tensor]]) for t in op.inputs
                  if t.producer is None}.values()
        if not inputs or not all(ops.ENCODINGS[t.encoding].from_ids for t in inputs):
            return False
        law = None if self.data is None else self.data.tokens
        return law is None or math.fsum(p * p for p in law) > 0

    def init_input(self, name: str, x: Series) -> Series:
        """At init, record ``x`` as the input of the rule producing ``name``; return the recorded one."""
        if self.at_init:
            self._init_inputs[name] = x
        return self._init_inputs[name]

    def degenerate_at_init(self, name: str, why: str, where=None) -> None:
        """At init, record that the rule producing ``name`` degenerates at its input (``why``), on the entries of its
        reach that ``where`` marks (None: all)."""
        self._degenerate[name] = (why, where)

    def record_reach(self, name: str, reach) -> None:
        """After init, record the distance ratio (a float, or per entry) toward its nearest singularity (1 its edge) to
        which this forward's change takes the input of the rule producing ``name`` (`smooth_reach`, its largest; its
        rounding zeroed by the rule); a reach above 0 where the rule is degenerate at init is refused (`issue`, and
        `step_refused`)."""
        reach = torch.as_tensor(reach, dtype=torch.float64)
        self.smooth_reach[name] = reach.max().item()
        why, where = self._degenerate.get(name, (None, None))
        if why is not None and (reach if where is None or not reach.dim() else reach[where]).gt(0).any():
            message = f"{name}: {why}, and the step moves it"
            self.issue(message)
            self.step_refused[name] = message

    def crossing_reach(self, axes, shape, gap0: Series, gap: Series, at: float = 0.0,
                       scale: float | None = None) -> torch.Tensor:
        """Per entry (over ``axes`` of ``shape``), how far the step takes the series ``gap`` - ``at`` (a kink's input minus
        the kink, a selection's margin; ``gap0`` at init) toward a sign change in the limit's lexicographic order:
        |change| / |gap0| at gap0's highest nonzero order (the entry's deciding order), infinite where a higher order
        moves (a tie the step breaks). An entry whose deciding order varies along a growing dim (in gap0 or gap) is
        averaged (the limit reads its law, smooth in the step), so only an infinite one counts (an atom at the kink); a
        fixed-size tensor's, or one constant there along its growing dims, keeps its kink. A change within `MOVED_TOL`
        of ``scale`` (default gap0's largest entry) is rounding."""
        def coef(s: Series, e):
            c = s.coef(e)
            c = torch.zeros((), dtype=torch.float64) if c is None else c.double()
            return c - at if e == 0 else c
        orders = sorted(gap0.terms.keys() | gap.terms.keys() | ({Fraction(0)} if at else set()), reverse=True)
        if scale is None:
            scale = max((coef(gap0, e).abs().max().item() for e in orders), default=0.0)
        grows = [i for i, a in enumerate(axes) if isinstance(a, Dim) and self.layout.grows(a)]
        reach = torch.zeros(shape, dtype=torch.float64)
        settled = torch.zeros(shape, dtype=torch.bool)
        averaged = torch.zeros(shape, dtype=torch.bool)
        for e in orders:
            a0 = coef(gap0, e).expand(shape)
            change = (coef(gap, e) - coef(gap0, e)).expand(shape)
            change = torch.where(change.abs() > MOVED_TOL * scale, change, 0.0)
            deciding, moved = ~settled & (a0 != 0), ~settled & (a0 == 0) & (change != 0)
            reach = torch.where(deciding, change.abs() / a0.abs(), torch.where(moved, math.inf, reach))
            varies = torch.zeros(shape, dtype=torch.bool)
            for c in (a0, a0 + change):
                for i in grows:
                    varies |= (c.amax(i, keepdim=True) > c.amin(i, keepdim=True)).expand(shape)
            averaged |= deciding & varies
            settled |= deciding | moved
        return torch.where(averaged & ~reach.isinf(), 0.0, reach)

    def rests_on(self, where: str, stated: Stated) -> None:
        """Record that the value at ``where`` rests on ``stated`` (`Trace.stated`), once."""
        if (where, stated) not in self.stated:
            self.stated.append((where, stated))

    def record_fluctuation(self, name: str, fn, a: Series, b: Series, summed, scale: Scalar) -> None:
        """At init, a moment the tape dropped a nonzero CLT part of (`Tape.dropped`: no fluctuations) records its RMS
        estimate (`moment_fluctuation`) times ``scale`` in `fluctuations`; a sum read as exactly zero records none."""
        if not (self.at_init and name in self.tape.dropped):
            return
        best = self.moment_fluctuation(fn, a, b, summed)
        if best is not None:
            self.read_independent(name)
            self.fluctuations[name] = (best[0] + scale.exp, best[1] * abs(scale.coef))

    def read_independent(self, name: str) -> None:
        """Record (`rests_on`) that ``name``'s init fluctuation rests on `INDEPENDENT_COORDINATES`."""
        self.rests_on(name, INDEPENDENT_COORDINATES)

    def moment_fluctuation(self, fn, a: Series, b: Series, summed) -> tuple | None:
        """Estimate the CLT-order exponent and RMS coefficient of a zero-limit moment at init.
        The RMS formula assumes independent centered coordinate products with finite second moment;
        parity alone does not establish those assumptions or a Gaussian limit, nor a sum coherent along some of its
        dims (`Layout.sum_of`), which is rejected."""
        coef, power = self.layout.sum_factor(summed)
        independent = sum_power(power, zero_mean=True)
        best = None
        for ea, ta in a.terms.items():
            for eb, tb in b.terms.items():
                for _, pa, _ in ta.parts():
                    for _, pb, _ in tb.parts():
                        _, shift, clt = self.layout.sum_of(par_mul(pa, pb), summed)
                        if clt and shift != independent:
                            raise NotImplementedError(
                                f"an init fluctuation coherent along some of the summed dims {sorted(map(str, summed))}:"
                                " its RMS is not the independent-coordinates estimate")
                e = ea + eb + independent
                if best is None or e > best[0]:
                    best = (e, (fn(ta.coef ** 2, tb.coef ** 2) * coef).mean().sqrt().item())
        return best

    def grown(self, w, x: Node, transpose: bool, out_dims, axes, name, batched: bool | None = None) -> Node:
        """W x (or W^T x) of a weight whose two sides grow, recording its gradient factors for the update. A stack
        (`GroupedMatrix`) applies each member to the shared input or, ``batched``, to its own slice of it."""
        if isinstance(w, GroupedMatrix):
            return self._grown_stack(w, x, axes, name, bool(batched))
        prefix_rank = len(axes) - len(out_dims)
        prefix_shape = x.shape[:prefix_rank]
        m = math.prod(prefix_shape)
        cols = x.value.map(lambda c: c.reshape(m, -1).T)
        out_shape = tuple(prefix_shape) + tuple(self.layout.vsize(d) for d in out_dims)
        value = w.act(cols, transpose).map(lambda c: c.T.reshape(out_shape))
        node = Node(value, axes, out_shape, name)
        x_lead = cols.leading()

        def vjp(g: Series):
            g_cols = g.map(lambda c: c.reshape(m, -1).T)
            w.pairs.append((x_lead, g_cols) if transpose else (g_cols, x_lead))
            back = w.act(g_cols, not transpose)
            return [back.map(lambda c: c.T.reshape(x.shape))]
        return self.tape.record(node, [x], vjp)

    def _grown_stack(self, w: GroupedMatrix, x: Node, axes, name, batched: bool) -> Node:
        """y[g] = W[g] x (or x[g]) for the members of a stack: member g's columns are the positions' vectors of its
        input; its output and its input's gradient are placed in slot g of (batch x positions, G, features)."""
        members = len(w.members)
        m = math.prod(x.shape[:2])
        n_out = math.prod(self.layout.vsize(d) for d in w.out_dims)
        out_shape = tuple(x.shape[:2]) + (members,) + tuple(self.layout.vsize(d) for d in w.out_dims)

        def columns(c, g):               # (m, [G,] in) -> (in, m): member g's input vectors
            return (c.reshape(m, members, -1)[:, g] if batched else c.reshape(m, -1)).T

        def slot(c, g, size):            # (size, m) -> (m, G, size) with only slot g filled
            out = c.new_zeros(m, members, size)
            out[:, g] = c.T
            return out

        value, x_leads = Series(), []
        for g, member in enumerate(w.members):
            cols = x.value.map(lambda c, g=g: columns(c, g))
            x_leads.append(cols.leading())
            value = value + member.act(cols, False).map(lambda c, g=g: slot(c, g, n_out))
        node = Node(value.map(lambda c: c.reshape(out_shape)), axes, out_shape, name)

        def vjp(grad: Series):
            back = Series()
            for g, member in enumerate(w.members):
                g_cols = grad.map(lambda c, g=g: c.reshape(m, members, n_out)[:, g].T)
                member.pairs.append((g_cols, x_leads[g]))
                n_in = math.prod(x.shape[2:]) // (members if batched else 1)
                back = back + member.act(g_cols, True).map(
                    lambda c, g=g, n_in=n_in: slot(c, g, n_in).reshape(x.shape) if batched else c.T.reshape(x.shape))
            return [back]
        return self.tape.record(node, [x], vjp)

    # ----- loss, backward, update ----------------------------------------------------------------
    def backward(self, targets: torch.Tensor, weights: torch.Tensor | None = None,
                 loss_grads: dict[str, torch.Tensor] | None = None, release: bool = False) -> None:
        """Seed every loss input and differentiate the tape once. Explicit ``loss_grads`` (fixed cotangents per loss
        input, the same at every step) replace the cross-entropy seed; otherwise a loss input is the cross-entropy over
        its classes against ``targets`` (the first positions if it has fewer, e.g. after a pooling), or, for a pairwise
        (batch, queries, keys, *dims) tensor (an auxiliary objective such as a top-k selector's, `keymask.objective`),
        the cross-entropy over its visible keys against a uniformly random visible key per row; the loss is their sum
        divided by B T, T the loss inputs' common position count (a pairwise input's: its queries), as
        `validate.mean_loss` (different counts raise, as there). ``weights`` (batch, positions), summing to 1: the
        loss is instead the weighted sum of the positions' cross-entropies (renormalised over the positions a loss
        input reads), and ``targets`` may then be target distributions (batch, positions, classes): a batch of repeated
        examples given by their counts, at the cost of its distinct ones; not with ``loss_grads`` or a pairwise input.
        ``release``: the activations' gradients are dropped as consumed (`Tape.backward`); the
        parameters' stay."""
        expected_losses = {t.name for t in self.graph.loss_inputs}
        if loss_grads is not None and set(loss_grads) != expected_losses:
            raise ValueError(f"loss gradients name {set(loss_grads)}, expected {expected_losses}")
        if weights is not None and loss_grads is not None:
            raise ValueError("position weights apply to the cross-entropy seed, not to explicit loss gradients")
        seeds, counts = [], set()
        for t in self.graph.loss_inputs:
            node = self.values[(t.name, self._final_layer(t))]
            lead = node.value.lead
            if lead is not None and lead > 0:
                raise LogitsGrow(f"logits {t.name} grow like r^{lead}")
            base = node.value.coef(0)
            base = node.zeros(self.dtype) if base is None else base
            par = node.value.terms[Fraction(0)].parity if Fraction(0) in node.value.terms else {}
            if loss_grads is not None:
                grad = loss_grads[t.name].to(self.dtype)
                if grad.shape != base.shape:
                    raise ValueError(f"loss gradient for {t.name!r} has shape {tuple(grad.shape)}, expected {tuple(base.shape)}")
            elif "K" in node.axes:
                if weights is not None:
                    raise NotImplementedError(f"position weights on the pairwise loss input {t.name!r}")
                batch, positions = self._loss_rows(node)
                counts.add(positions)
                grad = self._objective_seed(node, base) / (batch * positions)
            else:
                if len(t.dims) != 1 or t.dims[0] not in node.axes:
                    raise NotImplementedError(f"cross-entropy over {t.name!r} requires one traced class axis")
                class_axis = node.axes.index(t.dims[0])
                logits = base.movedim(class_axis, -1)
                expected = logits.shape[:-1]
                distributions = targets.is_floating_point()
                target_prefix = targets.shape[:-1] if distributions else targets.shape
                target_rank = len(expected) + int(distributions)
                classes_match = not distributions or targets.shape[-1] == logits.shape[-1]
                if (targets.ndim != target_rank or not classes_match
                        or any(have < want for have, want in zip(target_prefix, expected))):
                    raise ValueError(f"logits {t.name!r}: targets shape {tuple(targets.shape)} cannot label "
                                     f"physical axes {tuple(axis for index, axis in enumerate(node.axes) if index != class_axis)} "
                                     f"with shape {tuple(expected)}")
                slices = tuple(slice(0, size) for size in expected)
                goal = targets[(*slices, slice(None))] if distributions else targets[slices]
                probabilities = torch.softmax(logits, -1)
                dist = goal.to(self.dtype) if distributions else F.one_hot(goal, logits.shape[-1]).to(self.dtype)
                if weights is not None:
                    if weights.ndim != len(expected) or any(have < want for have, want in zip(weights.shape, expected)):
                        raise ValueError(f"logits {t.name!r}: weights shape {tuple(weights.shape)} cannot weight "
                                         f"physical target shape {tuple(expected)}")
                    read = weights[slices].to(self.dtype)
                    grad = (probabilities - dist) * (read / read.sum()).unsqueeze(-1)
                else:
                    batch, positions = self._loss_rows(node)
                    counts.add(positions)
                    grad = (probabilities - dist) / (batch * positions)
                self.residual = grad
                grad = grad.movedim(-1, class_axis)
            seeds.append((node, Series.of(grad, 0, par_generic(par))))
        if len(counts) > 1:
            raise NotImplementedError(f"a mean loss over loss inputs of different position counts {sorted(counts)}")
        self.tape.backward(seeds, release)

    @staticmethod
    def _loss_rows(node: Node) -> tuple[int, int]:
        """(batch, positions) of a loss input: its "B" axis and its position axes (a pairwise tensor's queries, not its
        keys "K")."""
        positions = math.prod(size for axis, size in zip(node.axes, node.shape)
                              if axis == "P" or isinstance(axis, tuple) and axis[0] == "P")
        return node.shape[node.axes.index("B")], positions

    def _objective_seed(self, node: Node, scores: torch.Tensor) -> torch.Tensor:
        """The summed gradient of a pairwise objective (see `backward`) at the scores' limit (0 where they vanish)."""
        visible = torch.ones(node.shape, dtype=torch.bool) if node.mask is None else ~node.mask
        rows = visible.movedim(2, -1).reshape(-1, node.shape[2])
        live = rows.any(1, keepdim=True)
        logits = scores.masked_fill(~visible, float("-inf")).movedim(2, -1).reshape(-1, node.shape[2])
        p = torch.softmax(torch.where(live, logits, torch.zeros_like(logits)), -1) * live
        chosen = torch.multinomial(torch.where(live, rows, torch.ones_like(rows)).to(self.dtype), 1, generator=self.gen)
        grad = p - F.one_hot(chosen.squeeze(1), node.shape[2]).to(self.dtype) * live
        shape = (node.shape[0], node.shape[1]) + tuple(node.shape[3:]) + (node.shape[2],)
        return grad.reshape(shape).movedim(-1, 2)

    def _final_layer(self, t: Tensor) -> int:
        return self._key(t, 0, None)[1]

    def step(self, t: int) -> dict:
        """Apply update t to every parameter; returns {key: (exponent, RMS coefficient) of the change}."""
        sizes = {}
        for key, p in self.params.items():
            if self.hyper[key.rsplit("__", 1)[0]].transform is None:
                if self.is_grown(p):
                    p.discard()
                else:
                    p.clear()
                sizes[key] = None
            elif self.is_grown(p):
                for m in (p.members if isinstance(p, GroupedMatrix) else [p]) if t == 1 else ():
                    live = [(d, x) for d, x in m.pairs if not (d.is_zero or x.is_zero)]
                    self._sign_check(key, [[(e + o.lead, term.coef) for f, o in pairs for e, term in f.terms.items()]
                                           for pairs in (live, [(x, d) for d, x in live])])
                p.step(t)
                sizes[key] = p.step_rms(t)
            else:
                g = p.cotangent()
                if t == 1 and g is not None and not g.is_zero:
                    coefs = torch.broadcast_tensors(*(term.coef for term in g.terms.values()))
                    self._sign_check(key, [[(e, c.reshape(-1, 1)) for e, c in zip(g.terms, coefs)]])
                elif t == 1:
                    self._sign_check(key, [])
                sizes[key] = self._step_explicit(key, p, t, g)
        return sizes

    def _sign_check(self, key: str, sides: list) -> None:
        """A first undamped sign step (`LimitRule.undamped_sign`) reads its gradient's leading order only: where its
        rows cancel an entry exactly (a sign atom on this batch, `tp.atoms.batch_cancels`) or a factor's coordinate is
        zero there and nonzero at a lower order, it takes at finite width the sign of an order the limit drops (E b
        moves at O(1), `cross_arch_conversion.md` §2): refused (`issue`). A zero-init readout leaves the logits exactly
        zero (the true gradient is its leading term); a group with no growing axis moves the logits at O(r^-1/2)
        (`MAXIMAL_UPDATE_STEP`). ``sides``: per gradient factor its terms (the product's order, coordinates x columns),
        the gradient a sum of the factors' outer products (none: exactly zero, checked only for a step without
        damping, its order unknown)."""
        from . import atoms
        name = key.rsplit("__", 1)[0]
        h = self.hyper[name]
        order = max((e for side in sides for e, _ in side), default=None)
        size = math.prod(max((c.abs().max().item() for e, c in side if e == order), default=0.0) for side in sides)
        if not h.transform.limit_rule().undamped_sign(h, order, size):
            return
        self.sign_steps.add(name)
        why = []

        def rows(coefs):
            return torch.stack([c.reshape(len(c), -1).ne(0).any(1) for c in coefs]).any(0)
        for side in sides:
            lead, lower = [c for e, c in side if e == order], [c for e, c in side if e < order]
            if lead and lower and (~rows(lead) & rows(lower)).any():
                why.append("a gradient factor's coordinate is exactly zero at the leading order, not at a lower one")
        if atoms.fluctuating(self) and self.residual is not None:
            try:
                role = atoms.Role.of(self, name)
                cancel = None if role.pooled and not role.readout else atoms.batch_cancels(
                    self, self.tokens.numpy(), self.residual.numpy(), self.uniform(), role)
            except atoms.Undecided as e:
                cancel = f"its exact cancellations are not decided: {e}"
            if cancel:
                why.append(cancel)
        if why:
            self.issue(f"{key}: an undamped sign step on a gradient whose leading-order entries are exactly zero "
                       f"({'; '.join(dict.fromkeys(why))}): their sign is read from orders the limit drops")

    def uniform(self) -> frozenset:
        """The (softmax output, layer) pairs of the last forward whose scores vanish at r^0: uniform in the limit."""
        return frozenset((op.output.name, layer) for (out, layer) in self.values
                         for op in [self.graph.tensors[out].producer] if op is not None and op.kind == "softmax"
                         and _vanishing(self.values[self._key(op.inputs[0], layer, self.in_block.get(op))]))

    def _step_explicit(self, key: str, node: Node, t: int, g: Series | None):
        name = key.rsplit("__", 1)[0]
        h, st = self.hyper[name], self.state[key]
        g = g or Series()
        node.clear()
        delta = h.transform.limit_rule().explicit_step(self, key, node, g, t, h, st)
        node.value = (node.value + delta).prune()
        mark_init(node.value, self.param_init.get(key))
        if delta.is_zero:
            return None
        return delta.lead, delta.terms[delta.lead].coef.pow(2).mean().sqrt().item()

    def noise(self, tokens: torch.Tensor, inputs: dict | None = None, step: int = 0) -> dict:
        """The fresh-mask noise of every tensor at the current parameters: two forward passes with independent masks
        (random ops draw anew; Gaussian matrices are conditioned on everything applied so far, which is the law of a fixed
        matrix applied to a new vector), their difference over sqrt 2 as a series per (tensor, layer). The orders of the
        result are the noise's, to be compared with `Derivation.noise`. ``step``: the update count the parameters are at
        (0 at init; call after `train` with its ``steps``)."""
        first = {k: v.value for k, v in self.forward(tokens, step=step, inputs=inputs).items()}
        second = {k: v.value for k, v in self.forward(tokens, step=step, inputs=inputs).items()}
        self.tape.clear()
        return {k: (first[k] - second[k]).scale(2 ** -0.5) for k in first}

    # ----- training --------------------------------------------------------------------------------
    def train(self, tokens: torch.Tensor, targets: torch.Tensor, steps: int, inputs: dict | None = None,
              loss_grads: dict[str, torch.Tensor] | None = None) -> Trace:
        trace = Trace()
        take_unreached()
        self.fluctuations = trace.fluctuations
        self.issues, self.stated = trace.issues, trace.stated
        for t in range(steps + 1):
            self.resolution.step = t        # the null tests' floors are per training state (`Resolution.floors`)
            try:
                values = self.forward(tokens, step=t, inputs=inputs)
            except Saturated as e:       # the run left the regime of bounded maps: report it and stop
                trace.issues.append(f"step {t}: {e}")
                trace.saturated = t
                break
            trace.values.append({k: v.value for k, v in values.items()})
            trace.masks.append({k: v.mask for k, v in values.items() if v.mask is not None})
            if t == steps:
                break
            self.backward(targets, loss_grads=loss_grads)
            trace.grads.append({k: v.cotangent() for k, v in values.items() if v.cotangent() is not None})
            trace.updates.append(self.step(t + 1))
            for v in values.values():
                v.clear()
        self.tape.clear()
        trace.resolution = self.resolution
        unreached = take_unreached()
        trace.crossover = min(unreached, default=None)
        matrices = [m for p in self.params.values()
                    for m in (p.members if isinstance(p, GroupedMatrix) else [p]) if isinstance(m, GrownMatrix)]
        trace.fill = max((m.gauss.fill for m in matrices if m.gauss is not None), default=0.0)
        trace.zdot_raw_moment_standard_errors = {
            m.key: m.gauss.zdot_raw_moment_standard_errors for m in matrices
            if m.gauss is not None and m.gauss.zdot_raw_moment_standard_errors}
        return trace
