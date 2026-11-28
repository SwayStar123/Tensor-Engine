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

import contextlib
import dataclasses
import functools
import hashlib
import math
from dataclasses import dataclass, field
from fractions import Fraction
from typing import NamedTuple

import numpy
import torch
import torch.nn.functional as F

from .. import roles
from .. import torch_ops as ops
from ..assumptions import Stated, buffer_law
from ..crossover import FLOORED_DIVISOR
from ..buffers import BufferFamily
from ..calculus import Transform, with_settings
from ..errors import LimitRefusal
from ..exponents import is_envelope
from ..objectives import law as objective_law
from ..objectives import batch_scale, seed as objective_seed
from ..graph import Dim, Graph, Op, Tensor
from ..init_law import InitLaw
from ..param_geometry import param_geometry
from ..parameterization import rule_for
from ..physical_layout import expanded
from ..primitives import of
from ..primitives.base import Primitive, sign_symmetric_draw, weight_std
from ..provenance import Parity, source
from ..sde import Undetermined
from ..torch_model import AxisRatios, Shape
from . import BASE_EPS, MOVED_TOL
from .claim_bridge import gaussian_weight_power, sum_power
from .gaussian import GaussianMatrix
from .nulltest import Resolution
from .series import (MAX_PARTS, UNDETERMINED, WINDOW, Families, Origin, Saturated, Scalar, Series, Term,
                     _fast_zero_tangents, kept, merged, par_generic, par_merge, par_mul, smooth as series_smooth,
                     sum_origin)
from .slices import Slices, SliceView
from .spaces import split
from .tape import Exact, Layout, Node, Tape, Unknown, exact, regroup
from .updates import Hyper, take_unreached

SATURATED = ("a Gaussian basis spans all of a side's particles: its Z-dot regressions fit any input in-sample, so "
             "their coefficients are Monte Carlo noise (`GaussianMatrix.fill`); the limit needs more particles")
DRAW_BLOCK = 1 << 24      # entries per block of a row-held parameter's draw (`LimitModel._held_draw`)


class RankSaturation(NamedTuple):
    """A Gaussian basis that came to span all of its side's particles (`SATURATED`)."""
    param: str          # the parameter the matrix is of
    matrix: str         # `GrownMatrix.key`
    side: str           # "W x" (the input side's particles) or "W^T y" (the output side's)
    basis: str          # "conditioning" or "regression"
    step: int           # the first step by whose forward or backward pass it is full
    rank: int           # the retained rank, equal to ``particles``
    particles: int      # the side's coordinate count
    bound: int          # the most the run's offered columns can span, repeats and the last product counted
    clearing: int       # the smallest `virtual` (at the run's rounding, `Layout.space`) whose particles exceed ``bound``


INDEPENDENT_COORDINATES = Stated(
    "independent summed coordinates",
    "without fluctuations, an init fluctuation recorded for a zero-limit sum, or carried through a reduction, is an RMS "
    "estimate reading the summed coordinates as independent and centred (sqrt(n)), not derived from their covariance")


def to_scalar(m, ratios: dict) -> Scalar:
    """A rule (Mono or Envelope) at width ratio r as c * r^e, other axes at their ratios. An envelope
    keeps the term that dominates as r -> infinity."""
    if isinstance(m, Undetermined):
        raise LimitRefusal(f"coefficient is undetermined: {m.reason}")
    at = AxisRatios({**ratios, "width": 1.0})
    groups = m.groups if is_envelope(m) else ((m,),)
    e, c = max(min((t.get("width"), t.value(at)) for t in g) for g in groups)
    return Scalar(c, e)


def transform_of(optimizer, param, geometry, momentum: float | None = None) -> Transform:
    """The transform `EngineOptimizer` runs on this parameter (its ``geometry``) under the engine descriptor
    (unconstrained: the limit has no manifolds; ``momentum`` overrides its own, as `EngineOptimizer`'s), checked to
    have an update rule in the limit (`Transform.limit_rule`)."""
    manifold = optimizer.manifold_for(param, geometry)
    if manifold is not None:
        raise LimitRefusal(
            f"limit of {optimizer.name}: parameter {param.name!r} uses the unsupported "
            f"{manifold.description}")
    transform = with_settings(optimizer.transform_for(param, geometry), momentum=momentum)
    transform.limit_rule()
    return transform


def _takes(transform: Transform | None, setting: str) -> bool:
    """Whether `with_settings` would set ``setting`` on ``transform`` or a transform it wraps."""
    if transform is None:
        return False
    inner = (getattr(transform, f.name) for f in dataclasses.fields(transform))
    return setting in {f.name for f in dataclasses.fields(transform)} or any(
        _takes(t, setting) for t in inner if isinstance(t, Transform))


def mark_init(value: Series, init: Series | None) -> Series:
    """``value`` with each order holding apart the part that is the same random variable as at init (a new series:
    an output's series may be shared, e.g. a detached parameter's)."""
    out = Series(value.terms, value.floor)
    if init is None:
        return out
    for e, t in value.terms.items():
        t0 = init.terms.get(e)
        if t0 is not None and t0.coef.shape == t.coef.shape and not t.comps and not torch.equal(t0.coef, t.coef):
            rest = (t.coef - t0.coef, par_merge(t.parity, t0.parity), t.dependencies | t0.dependencies)
            out.terms[e] = _with_init_parts(t0, [rest], Origin.ALGEBRAIC)
    return out


def with_init(init: Series, moves: Series) -> Series:
    """Combine initialization and unpruned updates before choosing the retained window."""
    out = Series(moves.terms, merged(init.floor, moves.floor))
    for e, t0 in init.terms.items():
        tm = moves.terms.get(e)
        out.terms[e] = t0 if tm is None else _with_init_parts(t0, tm.parts(), sum_origin(t0.origin, tm.origin))
    return out.prune()


def _with_init_parts(t0: Term, rest: list, origin) -> Term:
    """An order of a value holding its init's parts (each with its own parity) apart from ``rest``, whose own parts
    merge beyond `MAX_PARTS` (one rest part, as `mark_init`'s, never merges)."""
    if len(rest) == 1 and t0.comps and t0._unique_keys and t0._live:
        cr, pr, dr = rest[0]
        if type(cr) is not SliceView and bool(cr.any()):
            pr = pr if type(pr) is Parity else Parity.of(pr)
            dr = dr if type(dr) is Families else Families.of(dr)
            if len(t0.comps) > MAX_PARTS:
                keys = t0._key_set
                if keys is None:
                    keys = t0._key_set = frozenset((p, d) for _, p, d in t0.comps)
                collides = (pr, dr) in keys
            else:
                collides = any(p == pr and d == dr for _, p, d in t0.comps)
            if not collides:
                coef = t0.coef + cr
                nt = Term(coef, par_merge(t0.parity, pr), (*t0.comps, (cr, pr, dr)), origin=origin)
                nt._unique_keys = True
                if bool(coef.any()):
                    nt._live = True
                return nt
    return Term.of([*t0.parts(), *rest], origin, bound=len(t0.parts()) + MAX_PARTS)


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


def keyed(seed: int, name: str) -> torch.Generator:
    """A fresh stream of the source ``name`` at ``seed``, independent of every other name's (`LimitModel.stream`)."""
    digest = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little")
    state = numpy.random.SeedSequence([seed, digest]).generate_state(1, numpy.uint64)[0]
    return torch.Generator().manual_seed(int(state))


class LogitsGrow(RuntimeError):
    """The loss inputs grow with width (`LimitModel.backward`): the limit has no finite loss."""


@dataclass
class Trace:
    """What a limit run recorded. values[t][(tensor, layer)]: Series of the tensor in the forward pass
    before update t+1 (t = 0 is init; t = steps is after the last update). grads[t][(tensor, layer)]:
    its loss gradient at step t. updates[t][param key]: (exponent, RMS coefficient) of the effective
    weight's change at update t+1. fluctuations[(tensor, layer)]: (exponent, RMS coefficient) of the
    init fluctuation of moments whose LLN limit is zero."""
    source: Graph | None = None                    # the graph the run is of (as given, before `split`)
    values: list = field(default_factory=list)
    grads: list = field(default_factory=list)
    updates: list = field(default_factory=list)
    fluctuations: dict = field(default_factory=dict)
    stated: list = field(default_factory=list)     # (where, Stated): approximations it rests on (`LimitModel.rests_on`)
    refusals: list = field(default_factory=list)   # what the limit could not determine (`Tape.refuse`)
    refused: dict = field(default_factory=dict)    # ("value" / "grad" / "delta", t, key) or ("update", t, param key): the
                                                   # refusals it reads, where any (`Node.refused`)
    masks: list = field(default_factory=list)      # masks[t][(tensor, layer)]: entries that are exactly -inf, if any
    saturated: int | None = None                   # the step whose forward pass met a bounded map's input growing with r
    saturation: str = ""                           # why (`Saturated`)
    saturation_refused: frozenset = frozenset()    # the refusals the saturating input reads
    resolution: Resolution | None = None           # the run's null tests of law-of-large-numbers sums (`nulltest`)
    crossover: float | None = None                 # smallest reported impractical optimizer or norm-eps crossover
    fill: float = 0.0                              # the largest `GaussianMatrix.fill` of the run
    rank_saturated: dict = field(default_factory=dict)   # (matrix, side, basis) -> `RankSaturation`, the first step full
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

    def __init__(self, param: str, key: str, layout: Layout, out_dims, in_dims, columns, scale: Scalar | None,
                 hyper: Hyper, gen: torch.Generator, dtype, sample: int, resolution: Resolution | None = None):
        self.param, self.key, self.hyper, self.gen, self.sample, self.resolution = param, key, hyper, gen, sample, resolution
        self.c_out, self.base_out, self.grow_out = layout.space(out_dims)
        self.c_in, self.base_in, self.grow_in = layout.space(in_dims)
        self.scale = scale
        self.layout, self.dims = layout, {False: in_dims, True: out_dims}     # per side (transpose): its dims
        self.members = 1                          # members of a stack that a per-member rule treats on their own
        self.sampled = False                      # whether the last `act` read a sampled moment
        self.read: frozenset[str] = frozenset()   # the refusals the last `act` read (`act`)
        self.refused: frozenset[str] = frozenset()    # the refusals its updates read
        self.applied = {False: frozenset(), True: frozenset()}  # per side (transpose), the refusals of the vectors its
                                                                # Gaussian saw there: a product conditions on its side's
        self.uses: list = []                      # this step's (output node, input node)
        # the parities that can zero a moment over the input side and over the output side, its vectors also varying
        # along the growing dims ``columns`` (`Layout.along`)
        self.along = (lambda parity: layout.along(parity, in_dims, columns),
                      lambda parity: layout.along(parity, out_dims, columns))
        self.gauss = None
        if scale is not None:
            layout.add_source(key, tuple(out_dims) + tuple(in_dims))
            self.gauss = GaussianMatrix(key, self.c_in, self.c_out, self.base_out / self.base_in, gen, dtype,
                                        along=self.along)
        self.updates: list = []
        self.step_updates: list[list] = []        # per update: the FiniteRank terms it added
        self.pairs: list = []                     # this step's (D, X) gradient factors, column series
        self.history: list = []                   # per step: its list of (D, X)
        self.leads: list = []                     # `updates.leading_common` of the history's steps, as a rule reads them
        # the transform's update in the limit (`tp.limits`) and its own state term, if any (Adam's)
        self.rule = None if hyper.transform is None else hyper.transform.limit_rule()
        self.own = None if self.rule is None else self.rule.grown_state(self)
        if self.own is not None:
            self.updates.append(self.own)

    def act(self, x: Series, transpose: bool) -> Series:
        """W x (or W^T x) for x a series of (coords, columns) arrays. The Gaussian's variance ratio and Z-dot factor
        (rho = fan_out / fan_in in `GaussianMatrix`) carry the base sizes; their powers of r are added here: W^T y is
        r^((p_out - p_in) / 2) larger than ``scale`` says and its Z-dot r^(p_out - p_in), W x's Z-dot
        r^((p_in - p_out) / 2) (p: a side's number of growing dims). ``sampled`` records whether a Z-dot regression or
        an update (sampled moments both) contributed, ``read`` the refusals it read: its updates', its side's applied
        vectors' (the other side's too where a Z-dot regressed on them) and `SATURATED` where the side it applies
        saturates."""
        out = Series()
        self.sampled = regressed = False
        # a product conditions on the basis before it, and regresses on the Z-dot basis it brings up to date first
        saturated = self.gauss is not None and self.gauss.side_fill(transpose, ("basis",)) >= 1
        if self.gauss is not None:
            skew = Fraction(self.grow_out - self.grow_in, 2)
            hat_shift, dot_shift = (skew, 2 * skew) if transpose else (Fraction(0), -skew)
            if x.floor is not None:
                out.floor = x.floor.shifted(self.scale.exp + max(hat_shift, dot_shift),
                                            self.gauss.unknown_parity(x.floor.parity, transpose))
            for e, t in x.terms.items():
                parts = self.gauss.parts(t.coef, t.parity, transpose, t.dependencies)
                for shift, part in ((hat_shift, parts.hat), (dot_shift, parts.dot)):
                    if part is not None:
                        self.sampled |= part is parts.dot
                        regressed |= part is parts.dot
                        z, par, dependencies = part
                        z = z if self.scale.coef == 1.0 else z * self.scale.coef
                        out.add_parts(e + self.scale.exp + shift, [(z, par, dependencies)], t.origin)
        for u in self.updates:
            applied = u.apply(x, transpose)
            self.sampled |= applied.prune().top is not None
            out = out + applied
        saturated = saturated or self.gauss is not None and self.gauss.side_fill(transpose, ("regression",)) >= 1
        conditioned = self.applied[transpose] | (self.applied[not transpose] if regressed else frozenset())
        self.read = self.refused | conditioned | ({f"{self.key}: {SATURATED}"} if saturated else frozenset())
        return out.prune()

    def saturations(self, t: int) -> list[RankSaturation]:
        """The full bases of both sides, as of step ``t``. A conditioning basis holds at most the columns offered to it; a
        regression basis at most its side's controls (conditioning directions) plus the other side's conditioning ones."""
        if self.gauss is None:
            return []
        found = []
        for transpose in (False, True):
            offered = {side: self.gauss.side_bases(side, ("basis",))["basis"].offered
                       for side in (transpose, not transpose)}
            dims = self.dims[transpose]
            for name, b in self.gauss.side_bases(transpose).items():
                if b.size < b.cols.data.shape[0]:
                    continue
                bound = offered[transpose] + (offered[not transpose] if name == "regression" else 0)
                virtual = self.layout.virtual
                while self.layout.space(dims, virtual)[0] <= bound:
                    virtual += 1
                found.append(RankSaturation(self.param, self.key, "W^T y" if transpose else "W x",
                                            "conditioning" if name == "basis" else name, t, b.size,
                                            b.cols.data.shape[0], bound, virtual))
        return found

    def discard(self) -> None:
        """Forget this step's gradient factors (a frozen weight is never updated)."""
        self.pairs, self.uses = [], []

    def step(self, t: int) -> list:
        """Apply update t (1-based) from the gradient factors recorded since the last step."""
        self.history.append(self.pairs)
        self.pairs = []
        # an update reads the gradient (even an exactly zero one that reads a refusal) and the input of each use
        self.refused = self.refused.union(*(node.grad_refused | x.refused for node, x in self.uses
                                            if node.grad_refused or node.cotangent() is not None))
        self.uses = []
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

    def __init__(self, param: str, key: str, layout: Layout, group_dims, out_dims, in_dims, columns,
                 scale: Scalar | None, hyper: Hyper, stream, dtype, sample: int, resolution: Resolution | None = None):
        """``stream``: a member's key -> its random stream (`LimitModel.stream`)."""
        self.out_dims = out_dims
        self.members = [GrownMatrix(param, f"{key}[{g}]", layout, out_dims, in_dims, columns, scale, hyper,
                                    stream(f"{key}[{g}]"), dtype, sample, resolution)
                        for g in range(math.prod(layout.vsize(d) for d in group_dims))]

    def discard(self) -> None:
        for m in self.members:
            m.discard()

    @property
    def refused(self) -> frozenset[str]:
        return frozenset().union(*(m.refused for m in self.members))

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


def _kept(method):
    """Runs ``method`` keeping its model's ``window`` orders (`series.kept`)."""
    @functools.wraps(method)
    def run(self, *args, **kwargs):
        with kept(self.window):
            return method(self, *args, **kwargs)
    return run


class LookupInput(Node):
    """A graph input built from token ``ids`` (batch, positions) by ``build`` (its encoding's) over ``size`` classes,
    held as the ids: a row lookup gathers its rows (`LimitModel.lookup`); its value, the built array, is built on each
    read."""
    __slots__ = ("ids", "size", "dtype", "build")

    def __init__(self, ids: torch.Tensor, size: int, dtype, build, axes: tuple, name: str):
        super().__init__(Series(), axes, (*ids.shape, size), name)
        self.ids, self.size, self.dtype, self.build = ids.clone(), size, dtype, build
        self.set_noise(exact)

    @property
    def value(self) -> Series:
        return Series.of(self.build(self.ids, self.size).to(self.dtype))

    @value.setter
    def value(self, value: Series) -> None:
        if hasattr(self, "build"):          # set only by `Node.__init__`, before its ids
            raise AttributeError(f"{self.name}: a lookup input's value is its ids'")


class LimitModel:
    """An engine graph trained in the infinite-width limit (see module docstring).

    ``base``: base size per dim (sizes are base * r^width_exponent, as `Shape`); ``base_depth``: blocks per
    stream; ``ratios``: other axes' ratios (depth, ...), width is the limit's variable. ``virtual``:
    particles per unit of base size of a growing dim; ``sample``: coordinate sample for Adam's
    entrywise updates; ``test_updates``: the update rules' inner products are tested against zero like the tape's sums
    (`nulltest`). Off by default: an update's sums are weak means of sign-like or low-rank factors that the test's resolution
    floor at few particles reads as zero (K3 AttnRes, SGD, V = 2: 23 delta rows move to r^-1/2 with the test, none without;
    `docs/findings_log.md`); untested, an update sum that parity cannot prove zero keeps its sampled mean;
    ``training``: random ops (dropout) draw their masks, fresh at every forward pass (False: the mean-field network,
    every mask replaced by its mean). ``window``: the orders kept below each leading one (`series.WINDOW`); a run
    whose unknown parts climb with each step (a CLT-sized gradient's unknown part read through an LLN sum) needs a
    wider one to decide its later steps. ``self.graph`` is ``graph`` with one dim per index space
    (`spaces.split`): its ops, not the caller's, key the model's maps (tensor and parameter names are the caller's).
    ``buffers`` maps graph buffer names to fixed arrays or declared `BufferFamily` laws;
    fixed arrays may only vary along fixed axes. Families share the features' ordered virtual coordinates.
    ``rows``: the token ids every pass reads, in every token input (None: any); a parameter only row lookups read is
    then held on those rows of its lookup axis (`_held_axis`), the rest never read."""

    VIRTUAL, SAMPLE = 64, 1024      # the defaults of ``virtual`` and ``sample``

    def __init__(self, graph: Graph, derivation, rules, optimizer, base: dict, base_depth: dict | None = None,
                 ratios: dict | None = None, *, base_lr: float = 1e-2, base_eps: float | None = BASE_EPS,
                 betas=(0.9, 0.99), momentum: float | None = None, virtual: int = VIRTUAL, sample: int = SAMPLE,
                 seed: int = 0, dtype=torch.float64, fluctuations: bool = True, training: bool = True,
                 test_updates: bool = False, buffers: dict | None = None, window: Fraction = WINDOW,
                 rows: torch.Tensor | None = None):
        if any(p.ball is not None for p in graph.params.values()):
            raise LimitRefusal("a parameter with a norm ball: the limit does not execute the forward-time "
                               "renormalisation")
        self.source = graph
        graph, base = split(graph, base)        # one dim per index space: the layout reads dims by name
        self.graph, self.rules, self.optimizer = graph, rules, optimizer
        self.layout = Layout(graph, base, virtual)
        self.resolution = Resolution()          # the run's null tests, of the tape's sums and the update rules' (`nulltest`)
        self.update_resolution = self.resolution if test_updates else None
        self.ratios = {k: float(v) for k, v in (ratios or {}).items() if k != "width"}
        self.base_depth = dict(base_depth or {})
        self.dtype, self.sample = dtype, sample
        self.buffers = dict(buffers or {})
        self._buffer_values: dict = {}
        self.seed, self._streams = seed, {}
        self.betas, self.window = betas, window
        self.shape = Shape(self.layout.base, AxisRatios({**self.ratios, "width": 1.0}), self.base_depth)
        self.blocks = roles.blocks(graph)
        self.in_block = {op: s for s, block in self.blocks.items() for op in block.ops}
        self.factors = {name: to_scalar(m, self.ratios) for name, m in derivation.factors.items()}
        # op -> the width exponent of the moment its fixed eps outgrows (a "below" eps crossover): a limit rule
        # that can hold eps at that scale (the derivation's regime) and adds the op to ``held``
        self.eps_moments = {c.tensor: c.leading for (_, name), found in derivation.crossovers.items() for c in found
                            if c.claim == FLOORED_DIVISOR and c.leading < 0 and c.axis == "width" and c.tensor == name}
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
        if momentum is not None and not any(_takes(h.transform, "momentum") for h in self.hyper.values()):
            raise ValueError(f"momentum={momentum}: no trained parameter's transform takes it (SGD's heavy ball runs "
                             "betas[0])")
        # the executor's context at the base shape (growing dims at their virtual size); factors and multipliers
        # are 1 there because the limit applies them as series scalars (their exponents in r)
        self.ctx = ops.Context(size=self.layout.vsize, base_size=lambda d: self.layout.base[d.name],
                               factor=lambda op: 1.0, init_scale=self._init_coef, multiplier=lambda op: 1.0,
                               base_residuals=self._base_residuals, base_std={}, training=training,
                               runtime_size=self._runtime_size, ratios=self.shape.ratios, buffer=self.buffer)
        self._runtime_shapes: dict[str, tuple[int, ...]] = {}
        self._symmetry: dict[Op, tuple] = {}
        self.rows = None if rows is None else rows.unique()
        self.row_held: dict[str, tuple[int, int]] = {}      # a row-held parameter -> (its lookup axis, that axis's size)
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
        self.stated: list = []                 # `Trace.stated`
        self._degenerate: dict = {}            # op output -> (why its rule degenerates at init, on which entries)
        self._init_inputs: dict = {}           # op output -> its input at init (`init_input`)
        self.smooth_reach: dict = {}           # op output -> how far into its smooth region the last step reached
        self._fluct_step = 0
        self.init_values: dict = {}
        self.init_batch: dict = {}              # the init pass's inputs (`_on_init_batch`)
        self.param_init = {k: p.value for k, p in self.params.items() if isinstance(p, Node)}
        self.moves: dict[str, Series] = {}      # unpruned: initialization may cancel the leading updates
        self.noise_refused: dict = {}           # the last `noise`'s refusals per tensor
        self.update_refused: dict = {}          # the last `step`'s undetermined explicit updates' refusals
        self._cached_schedule = self._schedule()
        self._free_cache: tuple | None = None
        self._act_axes_cache: dict[int, tuple] = {}
        self._act_axes_cache = {id(t): self.act_axes(t) for t in graph.tensors.values()}

    # ----- setup ----------------------------------------------------------------------------
    def stream(self, name: str) -> torch.Generator:
        """The random stream of the source ``name`` ("param <key>", "op <output>", "objective <loss input>") at this
        run's seed, continued across calls: two runs at one seed draw alike from a source they share while its draws
        coincide (common random numbers across architectures, `tp.kappa`; a matrix's noise is drawn per product, so
        it desynchronises once the products' columns differ)."""
        if name not in self._streams:
            self._streams[name] = keyed(self.seed, name)
        return self._streams[name]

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
        return self.blocks[stream].residuals * self.shape.base_blocks(stream)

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
        if of(op).applies_matrix(op) and grows_out and grows_in and (not group_grows or stacked):
            scale = None
            if init is not None:     # relative to entries 1/sqrt(fan-in): weight_std r^e x sqrt(base_in r^growing)
                _, base_in, growing = self.layout.space(p.in_dims)
                scale = Scalar(weight_std(op, self.ctx) * math.sqrt(base_in), init.exp + gaussian_weight_power(growing))
            # the growing dims its applications' vectors vary along besides its sides (`Layout.along`)
            columns = {d for o in self.graph.ops if o.param is not None and o.param.name == p.name
                       for t in (*o.inputs, o.output) for d in t.dims if self.layout.grows(d)}
            columns = tuple(columns - set(out_dims) - set(p.in_dims))
            if group and not stacked:
                return GroupedMatrix(p.name, key, self.layout, group, p.out_dims, p.in_dims, columns, scale, h,
                                     lambda member: self.stream(f"param {member}"), self.dtype, self.sample,
                                     self.update_resolution)
            matrix = GrownMatrix(p.name, key, self.layout, out_dims, p.in_dims, columns, scale, h, self.stream(f"param {key}"),
                                 self.dtype, self.sample, self.update_resolution)
            if stacked:         # the members of the stack: their own matrices to a per-member rule (Muon)
                matrix.members = math.prod(self.layout.vsize(d) for d in group)
            return matrix
        parameter_map = op.attrs.get("parameter_map")
        if parameter_map is not None and parameter_map.storage_shape:   # stored as the executor stores it (`param`)
            axes = tuple(parameter_map.storage_shape)
            shape = tuple(self.layout.vsize(d) for d in axes)
        axis = self._held_axis(op, axes, shape)
        full = shape
        if axis is not None:
            self.row_held[p.name] = (axis, shape[axis])
            shape = tuple(len(self.rows) if k == axis else n for k, n in enumerate(shape))
        if init is None:
            return Node.leaf(Series(), axes, shape, key)
        seed = int(torch.randint(0, 2 ** 62, (1,), generator=self.stream(f"param {key}")))
        value, held = (self._draw(op, full, init.coef, seed), None) if axis is None else self._held_draw(
            op, full, init.coef, seed, axis)
        if not bool(held[1].any() if held else torch.any(value != 0)):
            return Node.leaf(Series(), axes, shape, key)
        if not sign_symmetric_draw(op):     # by its declared law, not by what the draw consumed
            return Node.leaf(Series.of(value, init.exp), axes, shape, key)
        self.layout.add_source(key, axes)
        slices = self._slices(value, axes, held)
        if slices is None:
            return Node.leaf(Series.of(value, init.exp, source(key)), axes, shape, key)
        parts = []
        for i, view in enumerate(slices.views()):
            self.layout.add_source(f"{key}[{i}]", axes)
            parts.append((view, par_mul(source(key), source(f"{key}[{i}]")), Families()))
        term = Term.of(parts, bound=len(parts))
        if bool(value.any()) and bool(slices.live.all()):
            term._live = True
        return Node.leaf(Series({Fraction(init.exp): term}), axes, shape, key)

    def _slices(self, value: torch.Tensor, axes: tuple, held: tuple | None = None) -> Slices | None:
        """The slices of a random init along its fixed axes, each a parity source (`Layout.along`), if it has a growing
        axis: moments between slices are exactly zero until a merge past `MAX_PARTS` mixes their keys. Assumes the init
        law invariant under flipping one slice (iid symmetric entries, or rows / columns of an orthogonal matrix).
        ``held``: a row-held init's (its rows' slices are `rows`; every slice's peaks and live, `_held_draw`)."""
        shape = value.shape
        fixed = [k for k, a in enumerate(axes) if not self.layout.grows(a)]
        count = len(held[0]) if held else math.prod(shape[k] for k in fixed)
        if len(fixed) == len(axes) or count == 1:
            return None
        index = torch.zeros((), dtype=torch.long)
        for k in fixed:     # a held init's one fixed axis is its rows' (`_held_axis`)
            ids = self.rows if held else torch.arange(shape[k])
            index = index * shape[k] + ids.reshape([shape[k] if j == k else 1 for j in range(len(shape))])
        return Slices(value, index, count, tuple(axes[k] for k in fixed), held)

    def _held_axis(self, op: Op, axes: tuple, shape: tuple) -> int | None:
        """The axis on which a parameter only row lookups of token inputs read (`_gathered`) is held on `rows` alone.
        None without ``rows`` and where exactness is not shown: a draw other than `Primitive.init`'s torch CPU Gaussian
        (`_held_draw`), another fixed axis, a storage map other than a permutation, an update coupling entries (Muon's;
        an entrywise one steps an unread row's zero gradient by zero)."""
        p, transform = op.param, self.hyper[op.param.name].transform
        if self.rows is None or self.ctx.init_law is not InitLaw.GAUSSIAN or (
                type(of(op)).init is not Primitive.init) or (transform is not None and not transform.entrywise):
            return None
        readers = [o for o in self.graph.ops if o.param is p]
        if not all(of(o).reads_rows(o) and self._gathered(o.inputs[0]) for o in readers):
            return None
        dims = {o.inputs[0].dims[0] for o in readers}
        fixed = [a for a in axes if not self.layout.grows(a)]
        if len(dims) != 1 or fixed != list(dims):
            return None
        axis = axes.index(fixed[0])
        parameter_map = op.attrs.get("parameter_map")
        if parameter_map is not None:
            held = tuple(len(self.rows) if k == axis else n for k, n in enumerate(shape))
            probe = torch.arange(math.prod(held), dtype=self.dtype).reshape(held)
            order = parameter_map.axes or range(len(shape))
            if parameter_map.value_changing or None in order or not torch.equal(parameter_map.apply(probe),
                                                                                probe.permute(*order)):
                return None
        return axis

    def _draw(self, op: Op, shape: tuple, scale: float, seed: int) -> torch.Tensor:
        """The parameter's init as the executor draws it (`Primitive.init`), at the virtual shape, from ``seed``."""
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)       # the CPU stream only, as the fork restores
            return of(op).init(op, list(shape), scale, self.ctx).to(self.dtype)

    def _held_draw(self, op: Op, shape: tuple, scale: float, seed: int, axis: int) -> tuple:
        """`_draw`'s `rows` along ``axis`` (`_held_axis`) and (each row's peak |entry|, whether it has a nonzero one),
        drawn by blocks of its first axis of a multiple of 16 entries (`DRAW_BLOCK`, the last at least 16), each the
        one-shot draw's block: torch's CPU Gaussian fills its stream in order, 16 entries at a time."""
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            per = math.prod(shape[1:])
            starts = list(range(0, shape[0], 16 * max(1, DRAW_BLOCK // (16 * per))))
            if len(starts) > 1 and (shape[0] - starts[-1]) * per < 16:
                starts.pop()
            others = [k for k in range(len(shape)) if k != axis]
            kept, peaks = [], torch.zeros(shape[axis], dtype=self.dtype)
            live = torch.zeros(shape[axis], dtype=torch.bool)
            for start, end in zip(starts, starts[1:] + [shape[0]]):
                x = of(op).init(op, [end - start, *shape[1:]], scale, self.ctx).to(self.dtype)
                at = slice(start, end) if axis == 0 else slice(None)
                peaks[at] = torch.maximum(peaks[at], x.abs().amax(others) if others else x.abs())
                live[at] |= (x != 0).any(others) if others else x != 0
                kept.append(x[self.rows[(self.rows >= start) & (self.rows < end)] - start] if axis == 0
                            else x.index_select(axis, self.rows))
            return torch.cat(kept), (peaks, live)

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

    @_kept
    def forward(self, tokens: torch.Tensor, step: int = 0, inputs: dict | None = None, keep: set | None = None) -> dict:
        """One forward pass on the tape; returns {(tensor, layer): Node}. Graph inputs are built by their
        encoding (`torch_ops.ENCODINGS`) from ``tokens`` (batch, positions), or given in ``inputs`` (name ->
        (batch, positions, *dims)), as `GraphModel.forward`. ``keep``: the keys read after the pass; every other value
        is dropped after its last use (a pass nothing differentiates: the tape holds no node)."""
        if keep is not None and self.tape.recording:
            raise ValueError("a recorded pass keeps its values for the backward: pass keep only when not recording")
        self.tape.clear()
        self.batch, self.positions = tokens.shape
        values: dict[tuple, Node] = {}
        self.values = values            # this pass's, as it is built: the previous pass's arrays are released first
        given = dict(inputs or {})
        self._runtime_shapes = {}
        self.drawn = set()      # the keys a fresh draw (`Primitive.noise_channel`) reaches in this pass
        self._buffer_values = {}
        for t in self.graph.tensors.values():
            if t.producer is not None:
                continue
            if any(self.layout.grows(d) for d in t.dims):
                raise LimitRefusal(f"input {t.name!r} has a width-growing dim")
            if t.name in given:
                x = given[t.name]
            elif self._gathered(t):
                axes, size = self.act_axes(t), self.layout.base[t.dims[0].name]
                values[(t.name, 0)] = LookupInput(tokens, size, self.dtype, ops.ENCODINGS[t.encoding].build, axes,
                                                  t.name)
                self._runtime_shapes[t.name] = (*tokens.shape, size)
                continue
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
            values[(t.name, 0)] = Node.leaf(Series.of(x), axes, tuple(x.shape), t.name)
        self._batch = {k: v.ids if isinstance(v, LookupInput) else v.value.coef(0) for k, v in values.items()}
        self._same_batch = None
        if step == 0:
            self.init_batch = self._batch
        self._fluct_step = step
        schedule = self._cached_schedule
        if keep is None:
            free = {}
        else:
            keep_key = frozenset(keep)
            if self._free_cache is not None and self._free_cache[0] == keep_key:
                free = self._free_cache[1]
            else:
                free = self._last_uses(schedule, keep)
                self._free_cache = (keep_key, free)
        with _fast_zero_tangents() if step != 0 else contextlib.nullcontext():
            for i, (op, layer, block) in enumerate(schedule):
                self._run(op, values, layer, block)
                if keep is not None:    # resolved in producer order (its inputs' already are): no closure holds its operands
                    values[(op.output.name, layer)].noise()
                for key in free.get(i, ()):
                    del values[key]
        return values

    def _schedule(self) -> list[tuple]:
        """The pass's (op, layer, block) in run order: each block's ops once per layer."""
        out, done = [], set()
        for op in self.graph.ops:
            if op in done:
                continue
            if op in self.in_block:
                stream = self.in_block[op]
                block = self.blocks[stream].ops
                out += [(bop, layer, stream) for layer in range(self.blocks_of(stream)) for bop in block]
                done.update(block)
            else:
                out.append((op, 0, None))
        return out

    def _last_uses(self, schedule: list, keep: set) -> dict[int, list]:
        """Schedule index -> the keys outside ``keep`` produced or read there last."""
        last = {}
        for i, (op, layer, block) in enumerate(schedule):
            last[(op.output.name, layer)] = i
            for t in op.inputs:
                last[self._key(t, layer, block)] = i
        free: dict[int, list] = {}
        for key, i in last.items():
            if key not in keep:
                free.setdefault(i, []).append(key)
        return free

    def _on_init_batch(self) -> bool:
        """Whether this pass reads the init pass's batch: only there is an output its init value plus a change."""
        if self._same_batch is None:
            now, then = self._batch, self.init_batch
            self._same_batch = now.keys() == then.keys() and all(
                x is None and then[k] is None or x is not None and then[k] is not None and x.shape == then[k].shape
                and torch.equal(x, then[k]) for k, x in now.items())
        return self._same_batch

    def _runtime_size(self, name: str, axis: int) -> int:
        if name not in self._runtime_shapes:
            raise ValueError(f"runtime extent source input {name!r} was not provided")
        return self._runtime_shapes[name][axis]

    # ----- what a primitive's `limit` uses ---------------------------------------------------------------
    def refuse_gradient_of(self, t: Tensor, consumer: Op, layer: int, message: str) -> None:
        """Refuse the gradient pulled back through ``t`` as ``consumer`` reads it at ``layer`` in this pass
        (`Tape.refuse_gradient`); an unrecorded pass pulls no gradient, and may have released ``t``: the message only."""
        if not self.tape.recording:
            self.tape.refusal(message)
            return
        self.tape.refuse_gradient(self.values[self._key(t, layer, self.in_block.get(consumer))], message)

    def buffer(self, name: str, op: Op | None = None):
        """Resolve a fixed array or a declared family at this program's ordered virtual coordinates."""
        family = None if op is None else self.declared_family(op)
        value = self.buffers.get(name) if family is None else family
        if value is None:
            raise LimitRefusal(f"buffer {name!r}: supply a fixed array or a declared width family")
        if isinstance(value, BufferFamily):
            if op is None:
                raise ValueError(f"buffer {name!r}: its width family needs the consuming op")
            self.rests_on(name, buffer_law(value.law))
            value = value.sample(op, self.ctx)
        return torch.as_tensor(value, dtype=self.dtype)

    def context(self, op: Op):
        if "buffer" not in op.attrs:
            return self.ctx
        resolved = self._buffer_values

        def buffer(name):
            key = (id(op), name)
            if key not in resolved:
                resolved[key] = self.buffer(name, op)
            return resolved[key]
        return dataclasses.replace(self.ctx, buffer=buffer)

    def declared_family(self, op: Op) -> BufferFamily | None:
        """The width family of ``op``'s buffer: the caller's, else the one its graph recorded."""
        if "buffer" not in op.attrs:
            return None
        value = self.buffers.get(op.attrs["buffer"], op.attrs.get("buffer_family"))
        return value if isinstance(value, BufferFamily) else None

    def check_table(self, op: Op, table: torch.Tensor, axes: tuple, shape: tuple) -> None:
        """``table`` against the ``shape`` of its input ``axes``. A fixed array may broadcast across growing
        coordinates but cannot prescribe their width law; a declared family must hold one value per coordinate
        of every growing axis it covers and match every other axis or be 1 there."""
        if table.ndim > len(axes):
            raise ValueError(f"{op.kind} {op.output.name}: table rank {table.ndim} exceeds input rank {len(axes)}")
        family = self.declared_family(op)
        if family is not None and table.ndim == 0:
            raise ValueError(f"{op.kind} {op.output.name}: the sample of {family.law!r} is a scalar, not one value "
                             "per coordinate")
        aligned = tuple(zip(axes[len(axes) - table.ndim:], shape[len(shape) - table.ndim:], table.shape))
        def grows(axis):
            return isinstance(axis, Dim) and self.layout.grows(axis)

        mismatched = [(axis, extent, size) for axis, extent, size in aligned
                      if size != extent and (size != 1 or grows(axis) and family is not None)]
        if family is not None and mismatched:
            raise ValueError(f"{op.kind} {op.output.name}: the sample of {family.law!r} has shape "
                             f"{tuple(table.shape)}, not the input's {tuple(shape[len(shape) - table.ndim:])}")
        if family is None:
            name = op.attrs.get("buffer", op.attrs.get("table", "frequencies"))
            if any(grows(axis) and size != 1 for axis, _, size in aligned):
                raise LimitRefusal(f"{op.kind} {op.output.name}: buffer/table {name!r} "
                                   "along a growing axis needs a declared joint width family")
            for axis, extent, size in mismatched:
                raise ValueError(f"{op.kind} {op.output.name}: buffer/table {name!r} has size {size} on axis "
                                 f"{axis}, not its extent {extent} or 1")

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
            raise LimitRefusal(f"parameter map on grown parameter {op.param.name!r}")
        axes = self._mapped_axes(op, value.axes)
        if self.layout._names(value.axes) - self.layout._names(axes):
            raise LimitRefusal(f"parameter_map_coordinate_provenance: {op.param.name!r} drops growing storage "
                               "axes without a certificate distinguishing selection from summation")
        fn, name = parameter_map.apply, f"{key}.map"      # `compare._floor` reads the parameter off the key
        if not parameter_map.value_changing:        # a layout map (a view, reshape or index read): fixed and linear
            return self.tape.linear_map(value, fn, axes, name)
        sym_key = (op, "param_map")
        if sym_key not in self._symmetry:
            self._symmetry[sym_key] = symmetry(fn, value.shape, self.dtype)
        degree, odd = self._symmetry[sym_key]
        return self.tape.smooth(fn, [value], [degree], axes, odd=odd, name=name)

    @staticmethod
    def _mapped_axes(op: Op, stored: tuple) -> tuple:
        """The axes of a mapped parameter: each output axis's storage axis (`ParameterMap.axes`)."""
        parameter_map = op.attrs["parameter_map"]
        if not parameter_map.storage_shape:
            return stored
        if None in parameter_map.axes:
            raise LimitRefusal(f"parameter map of {op.param.name!r} merges storage axes")
        return tuple(stored[axis] for axis in parameter_map.axes)

    def _param_key(self, op: Op, layer: int) -> str:
        """Depth ties reuse both the weight and its accumulated gradient/update state."""
        if op not in self.in_block or op.param.name in self.graph.depth_tied:
            layer = 0
        return f"{op.param.name}__{layer}"

    def _gathered(self, t: Tensor) -> bool:
        """Whether input ``t`` is held as its ids (`LookupInput`): built from token ids, and read only by ops that read
        it by row lookup (`Primitive.reads_rows`, which gather its rows: `lookup`)."""
        return ops.ENCODINGS[t.encoding].from_ids and all(
            of(op).reads_rows(op) for op in self.graph.ops if t in op.inputs)

    def lookup(self, op: Op, w: Node, x: "LookupInput", transpose: bool, axes: tuple, name: str) -> Node:
        """W x of a one-hot input held as its ids: a fixed linear map of W, its rows gathered (`torch_ops.lookup`; a
        row-held W's at each id's place in `rows`)."""
        n_out, ids = len(op.param.out_dims), self.held_ids(op.param.name, x.ids)
        uniform = n_out == 1 and len(w.shape) == 2
        return self.tape.linear_map(w, lambda ww: ops.lookup(ids, ww, n_out, transpose=transpose), axes, name,
                                    slice_uniform=uniform)

    def held_ids(self, name: str, ids: torch.Tensor) -> torch.Tensor:
        """Token ``ids`` as rows of parameter ``name``'s table: their places in `rows` where it is row-held."""
        if name not in self.row_held:
            return ids
        held = torch.searchsorted(self.rows, ids).clamp(max=len(self.rows) - 1)
        if not torch.equal(self.rows[held], ids):
            raise ValueError(f"{name}: a token id outside the run's rows")
        return held

    @staticmethod
    def is_lookup(x: Node) -> bool:
        return isinstance(x, LookupInput)

    @staticmethod
    def is_grown(w) -> bool:
        return isinstance(w, (GrownMatrix, GroupedMatrix))

    def act_axes(self, tensor_or_dims) -> tuple:
        """Tape axes in the tensor's verified physical order, or the canonical order for bare feature dims."""
        if isinstance(tensor_or_dims, Tensor):
            cached = self._act_axes_cache.get(id(tensor_or_dims))
            if cached is not None:
                return cached
            layout = tensor_or_dims.physical_layout
            if layout is not None:
                layout = expanded(layout)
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

    def linear_map(self, op: Op, x: Node, fn, name: str, sums: tuple = (), axes: tuple | None = None,
                   bijective: bool = False) -> Node:
        """Apply a fixed map after checking its traced input and carrying its traced output layout (a regroup's keys
        mapped onto its output dims, `tape.regroup`)."""
        axes = self.map_axes(op, x, name, axes)
        return self.fixed_map(x, fn, axes, name, sums, segments=regroup(op, self.layout.base), bijective=bijective)

    def map_axes(self, op: Op, x: Node, name: str, axes: tuple | None = None) -> tuple:
        """A fixed map's output axes (default its output's traced layout), after checking its traced input."""
        self.validate_axes(x, op.inputs[0], op, name)
        if axes is None and op.inputs[0].physical_layout is not None and op.output.physical_layout is None:
            raise LimitRefusal(f"{op.kind} {name}: TP physical layout for output {op.output.name!r} is unverified")
        return self.act_axes(op.output) if axes is None else axes

    def fixed_map(self, x: Node, fn, axes: tuple, name: str = "", sums: tuple = (),
                  expected_axes: tuple | None = None, what: str = "fixed map", segments: tuple = (),
                  data: tuple = (), selection: Series | None = None, bijective: bool = False) -> Node:
        """The single checked path for fixed maps, including maps of internal tape nodes (``data``, ``selection``:
        `Tape.linear_map`)."""
        expected = x.axes if expected_axes is None else expected_axes
        if x.axes != expected:
            raise ValueError(f"{what} is {x.axes}, expected {expected}")
        return self.tape.linear_map(x, fn, axes, name, sums=sums, segments=segments, data=data, selection=selection,
                                    bijective=bijective)

    def fn(self, op: Op):
        """The op's computation on arrays, as the executor runs it (`Primitive.run`), at factor 1:
        fn(*inputs) without a parameter, fn(input, w) with one."""
        run = of(op).run
        ctx = self.context(op)
        if op.param is None:
            return lambda *xs: run(op, list(xs), None, ctx)
        return lambda x, w: run(op, [x], w, ctx)

    def smooth(self, fn, op: Op, x: Node, axes, name: str, shift=0, radial: tuple | None = None,
               all_orders: bool = False) -> Node:
        """A single-input smooth map, its degree and oddness probed once per op (`symmetry`); ``radial``: a normaliser's."""
        if op not in self._symmetry:
            self._symmetry[op] = symmetry(fn, x.shape, self.dtype)
        degree, odd = self._symmetry[op]
        return self.tape.smooth(fn, [x], [degree], axes, shift=shift, odd=odd, name=name, radial=radial,
                                all_orders=all_orders)

    def _run(self, op: Op, values: dict, layer: int, block: str | None) -> None:
        primitive = of(op)
        xs = [values[self._key(t, layer, block)] for t in op.inputs]
        for tensor, node in zip(op.inputs, xs):
            if tensor.physical_layout is not None:
                self.validate_axes(node, tensor, op, f"{op.output.name}@{layer}")
        carries_noncanonical = any(tensor.physical_layout is not None
                                   and node.axes != ("B", "P", *tensor.dims)
                                   for tensor, node in zip(op.inputs, xs))
        if carries_noncanonical and op.output.physical_layout is None and not primitive.tp_layout_transform:
            raise LimitRefusal(f"{op.kind} {op.output.name}@{layer}: TP physical layout for output "
                               f"{op.output.name!r} is unverified")
        if not primitive.limit_masked and any(x.mask is not None for x in xs):
            raise LimitRefusal(f"{op.kind} {op.output.name}: an input is key-masked (-inf entries) and the "
                               "op's limit does not read the mask")
        try:
            out = primitive.limit(op, self, xs, layer, f"{op.output.name}@{layer}")
        except Saturated as e:
            refused = frozenset().union(e.refused, self.tape.pending, *(x.refused for x in xs))
            raise Saturated(f"{op.kind} {op.output.name} (layer {layer}): {e}", refused) from None
        out.refused = out.refused.union(self.tape.pending, *(x.refused for x in xs))   # it reads all its inputs
        self.tape.pending.clear()
        expected_axes = self.act_axes(op.output)
        if op.output.physical_layout is not None and out.axes != expected_axes:
            raise ValueError(f"{op.kind} {op.output.name}@{layer}: TP axis order for output {op.output.name!r} is "
                             f"{out.axes}, expected {expected_axes}")
        key = (op.output.name, layer)
        if self._fluct_step == 0:
            self.init_values[key] = out.value
            self._carry_fluctuation(op, out, layer)
        elif self._on_init_batch():
            out.value = mark_init(out.value, self.init_values.get(key))
        values[key] = out
        if primitive.noise_channel(op) is not None or any(self._key(t, layer, block) in self.drawn for t in op.inputs):
            self.drawn.add(key)

    def _carry_fluctuation(self, op: Op, out: Node, layer: int) -> None:
        """A zero-limit output of inputs with recorded init fluctuations: the one input 0's carries
        (`Primitive.limit_fluctuation`); the output (and so every reader) refused where there is no rule or another
        input fluctuates."""
        if not out.value.is_zero:
            return
        sources = [f"{t.name}@{self._key(t, layer, self.in_block.get(op))[1]}" for t in op.inputs]
        fluctuating = [i for i, src in enumerate(sources) if src in self.fluctuations]
        carried = (of(op).limit_fluctuation(op, self, layer, *self.fluctuations[sources[0]])
                   if fluctuating == [0] else None)
        if carried is not None:
            self.fluctuations[out.name] = carried
        elif fluctuating:
            out.refused = out.refused | self.tape.refusal(
                f"{out.name}: {op.kind} has no rule for the init fluctuation of inputs {fluctuating}")

    def refuse(self, message: str) -> None:
        """Record something the limit could not determine (`Tape.refuse`): `compare` decides no row reading it."""
        self.tape.refuse(message)

    @property
    def refusals(self) -> list[str]:
        """`Trace.refusals` (`Tape.refusals`)."""
        return self.tape.refusals

    def init_input(self, name: str, x: Series) -> Series:
        """At init, record ``x`` as the input of the rule producing ``name``; return the recorded one."""
        if self.at_init:
            self._init_inputs[name] = x
        elif name not in self._init_inputs:
            raise ValueError(f"{name}: a forward after init, but no init forward reached it")
        return self._init_inputs[name]

    def degenerate_at_init(self, name: str, why: str | None, where=None) -> None:
        """At init, record that the rule producing ``name`` degenerates at its input (``why``; None: it does not), on
        the entries of its reach that ``where`` marks (None: all)."""
        if why is None:
            self._degenerate.pop(name, None)
        else:
            self._degenerate[name] = (why, where)

    def record_reach(self, name: str, reach) -> None:
        """After init, record the distance ratio (a float, or per entry) toward its nearest singularity (1 its edge) to
        which this forward's change takes the input of the rule producing ``name`` (`smooth_reach`, its largest; its
        rounding zeroed by the rule); a reach above 0 where the rule is degenerate at init is refused (`refuse`: the
        value being computed reads it)."""
        reach = torch.as_tensor(reach, dtype=torch.float64)
        self.smooth_reach[name] = reach.max().item()
        why, where = self._degenerate.get(name, (None, None))
        if why is not None and (reach if where is None or not reach.dim() else reach[where]).gt(0).any():
            self.refuse(f"{name}: {why}, and the step moves it")

    def crossing_reach(self, axes, shape, gap0: Series, gap: Series, at: float = 0.0) -> torch.Tensor:
        """Per entry (over ``axes`` of ``shape``), how far the step takes the series ``gap`` - ``at`` (a kink's input minus
        the kink; ``gap0`` at init) toward a sign change in the limit's lexicographic order:
        |change| / |gap0| at gap0's highest nonzero order (the entry's deciding order), infinite where a higher order
        moves (a tie the step breaks). An entry whose deciding order varies along a growing dim (in gap0 or gap) is
        averaged (the limit reads its law, smooth in the step), so only an infinite one counts (an atom at the kink); a
        fixed-size tensor's, or one constant there along its growing dims, keeps its kink. A change within `MOVED_TOL`
        of gap0's largest entry is rounding. An undetermined gap (`Series.undetermined`, its value refused already) is
        infinite: its deciding order is unknown."""
        if gap0.undetermined or gap.undetermined:
            return torch.full(shape, math.inf, dtype=torch.float64)
        if (gap0.terms.keys() == gap.terms.keys()
                and all(gap0.terms[e].coef.shape == gap.terms[e].coef.shape
                        and torch.equal(gap0.terms[e].coef, gap.terms[e].coef) for e in gap0.terms)):
            return torch.zeros(shape, dtype=torch.float64)

        def coef(s: Series, e):
            c = s.coef(e)
            c = torch.zeros((), dtype=torch.float64) if c is None else c.double()
            return c - at if e == 0 else c
        orders = sorted(gap0.terms.keys() | gap.terms.keys() | ({Fraction(0)} if at else set()), reverse=True)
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
                        _, shift, clt = self.layout.sum_of(par_mul(pa, pb), summed, ())     # kept moves no CLT
                        if clt and shift != independent:
                            raise LimitRefusal(
                                f"an init fluctuation coherent along some of the summed dims {sorted(map(str, summed))}:"
                                " its RMS is not the independent-coordinates estimate")
                e = ea + eb + independent
                if best is None or e > best[0]:
                    best = (e, (fn(ta.coef ** 2, tb.coef ** 2) * coef).mean().sqrt().item())
        return best

    @staticmethod
    def _grown_noise(x: Node, sampled: bool, name: str):
        """A Gaussian matrix's product: exact from an exact input when no sampled moment (a Z-dot regression, an
        update) entered; else `Unknown` (its noise is not carried through the Gaussian conditioning)."""
        def noise():
            n = x.noise()
            return n if not sampled and isinstance(n, Exact) else Unknown(name)
        return noise

    def grown(self, w, x: Node, transpose: bool, out_dims, axes, name, batched: bool | None = None) -> Node:
        """W x (or W^T x) of a weight whose two sides grow, recording its gradient factors for the update. A stack
        (`GroupedMatrix`) applies each member to the shared input or, ``batched``, to its own slice of it."""
        if isinstance(w, GroupedMatrix):
            return self._grown_stack(w, x, axes, name, bool(batched))
        prefix_rank = len(axes) - len(out_dims)
        prefix_shape = x.shape[:prefix_rank]
        m = math.prod(prefix_shape)
        cols = x.value.view(lambda c: c.reshape(m, -1).T)
        out_shape = tuple(prefix_shape) + tuple(self.layout.vsize(d) for d in out_dims)
        if w.gauss is not None:
            w.applied[transpose] |= x.refused
        value = w.act(cols, transpose).view(lambda c: c.T.reshape(out_shape))
        self._read(w)
        node = Node(value, axes, out_shape, name)
        if self.tape.recording:      # a use the backward reaches (`GrownMatrix.step`)
            w.uses.append((node, x))
        node.set_noise(self._grown_noise(x, w.sampled, name))

        def vjp(g: Series):
            g_cols = g.view(lambda c: c.reshape(m, -1).T)
            w.pairs.append((cols, g_cols) if transpose else (g_cols, cols))
            if w.gauss is not None:
                w.applied[not transpose] |= node.grad_refused
            back = w.act(g_cols, not transpose)
            self._read(w)
            return [back.view(lambda c: c.T.reshape(x.shape))]
        return self.tape.record(node, [x], vjp, reads=False)

    def _read(self, w: GrownMatrix) -> None:
        """The value or gradient being computed reads what ``w``'s last `GrownMatrix.act` read."""
        for why in sorted(w.read):
            self.refuse(why)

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

        value, xs_cols, sampled = Series(), [], False
        for g, member in enumerate(w.members):
            cols = x.value.view(lambda c, g=g: columns(c, g), bijective=not batched)
            xs_cols.append(cols)
            if member.gauss is not None:
                member.applied[False] |= x.refused
            value = value + member.act(cols, False).view(lambda c, g=g: slot(c, g, n_out), bijective=False)
            sampled |= member.sampled
            self._read(member)
        node = Node(value.view(lambda c: c.reshape(out_shape)), axes, out_shape, name)
        node.set_noise(self._grown_noise(x, sampled, name))
        if self.tape.recording:
            for member in w.members:
                member.uses.append((node, x))

        def vjp(grad: Series):
            back = Series()
            for g, member in enumerate(w.members):
                g_cols = grad.view(lambda c, g=g: c.reshape(m, members, n_out)[:, g].T, bijective=False)
                member.pairs.append((g_cols, xs_cols[g]))
                if member.gauss is not None:
                    member.applied[True] |= node.grad_refused
                n_in = math.prod(x.shape[2:]) // (members if batched else 1)
                back = back + member.act(g_cols, True).view(
                    lambda c, g=g, n_in=n_in: slot(c, g, n_in).reshape(x.shape) if batched else c.T.reshape(x.shape),
                    bijective=not batched)
                self._read(member)
            return [back]
        return self.tape.record(node, [x], vjp, reads=False)

    # ----- loss, backward, update ----------------------------------------------------------------
    @_kept
    def backward(self, targets: torch.Tensor, weights: torch.Tensor | None = None,
                 loss_grads: dict[str, torch.Tensor] | None = None, release: bool = False) -> None:
        """Seed every loss input and differentiate the tape once. A loss input's seed is its loss gradient expanded over
        its full logits series (`series.smooth`, ``all_orders``), so the logits' fluctuations reach the backward; a
        window whose exact Taylor degree exceeds `series.DIRECTIONAL_JVP_DEGREE` raises LimitRefusal. Explicit
        ``loss_grads`` (fixed cotangents per loss input, the same at every step, unscaled) replace the law's seed;
        otherwise a loss input's objective law (`objectives.law`) seeds it: a cross-entropy over its classes against
        ``targets`` (the first positions if it has fewer, e.g. after a pooling), or, for a pairwise (batch, queries,
        keys, *dims) tensor (an auxiliary objective such as a top-k selector's, `keymask.objective`), over its visible
        keys against a uniformly random visible key per row; a squared error against real ``targets`` in its physical
        layout; its value; or a supplied cotangent law. Each is times its objective's seed (`objectives.seed`); the loss
        is their sum divided by B T, T the loss inputs' common position count (a pairwise input's: its queries), as
        `validate.mean_loss` (different counts raise, as there). ``weights`` (batch, positions), summing to 1: the loss
        is instead the weighted sum of the positions' cross-entropies (renormalised over the positions a loss input
        reads), and ``targets`` may then be target distributions (batch, positions, classes): a batch of repeated
        examples given by their counts, at the cost of its distinct ones; not with ``loss_grads`` or a pairwise input.
        ``release``: the activations' gradient arrays are dropped as consumed (`Tape.backward`); the parameters'
        stay."""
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
            base = node.zeros(self.dtype)
            if loss_grads is not None:
                grad = loss_grads[t.name].to(self.dtype)
                if grad.shape != base.shape:
                    raise ValueError(f"loss gradient for {t.name!r} has shape {tuple(grad.shape)}, expected {tuple(base.shape)}")
                parities = [p for term in node.value.terms.values() for _, p, _ in term.parts()]
                seeds.append((node, Series.of(grad, 0, par_generic(*parities))))      # a caller's gradient: any logit source
                continue
            law = objective_law(self.graph, t)
            if "K" in node.axes or law == "cross_entropy":
                if "K" in node.axes and law != "cross_entropy":
                    raise LimitRefusal(f"the pairwise loss input {t.name!r} under law {law!r}: its seed is a "
                                       "cross-entropy over the keys")
                fn = self._cross_entropy_seed(t, node, base, targets, weights, counts)
            else:
                if weights is not None:
                    raise LimitRefusal(f"position weights on {t.name!r} under law {law!r}: they weight cross-entropies")
                fn = self._law_seed(law, node, base, targets, counts)
            seed = series_smooth(fn, [node.value], [None], like=[base], all_orders=True, name=f"{t.name} loss gradient")
            # times the objective's seed (`objectives.seed`), r^e in the limit, and its batch reduction's factor
            seeds.append((node, seed.times(to_scalar(objective_seed(self.graph, t), self.ratios))
                          .scale(batch_scale(self.graph, t, self._loss_rows(node)[0]))))
            node.grad_refused |= node.refused       # the cross-entropy gradient reads the logits
        if len(counts) > 1:
            raise LimitRefusal(f"a mean loss over loss inputs of different position counts {sorted(counts)}")
        # what no update or kept gradient reads: frozen parameters, then the pure maps of those alone
        kept = set() if release else {id(v) for v in self.values.values()}
        unread = {id(p) for key, p in self.params.items() if isinstance(p, Node) and id(p) not in kept
                  and self.hyper[key.rsplit("__", 1)[0]].transform is None}
        for entry in self.tape.entries:         # recorded in forward order: inputs before their consumers
            if entry.pure and id(entry.out) not in kept and all(x is None or id(x) in unread for x in entry.inputs):
                unread.add(id(entry.out))
        with _fast_zero_tangents():
            self.tape.backward(seeds, release, frozenset(unread))

    @staticmethod
    def _loss_rows(node: Node) -> tuple[int, int]:
        """(batch, positions) of a loss input: its "B" axis and its position axes (a pairwise tensor's queries, not its
        keys "K")."""
        positions = math.prod(size for axis, size in zip(node.axes, node.shape)
                              if axis == "P" or isinstance(axis, tuple) and axis[0] == "P")
        return node.shape[node.axes.index("B")], positions

    def _law_seed(self, law, node: Node, base: torch.Tensor, targets: torch.Tensor | None, counts: set):
        """The mean loss's gradient under ``law`` as a function of the loss input's values in its physical layout (see
        `backward`): a squared error's 2 (y - targets), the value's one, or a supplied cotangent law's, over B T."""
        batch, positions = self._loss_rows(node)
        counts.add(positions)
        if law == "mse" and (targets is None or targets.shape != base.shape):
            raise ValueError(f"a squared error's targets: shape {None if targets is None else tuple(targets.shape)}, "
                             f"expected the loss input's {tuple(base.shape)}")
        goal = None if targets is None else targets.to(self.dtype)

        def gradient(values: torch.Tensor) -> torch.Tensor:
            grad = (2 * (values - goal) if law == "mse" else torch.ones_like(values) if law == "value"
                    else law(values, goal))
            return grad / (batch * positions)
        return gradient

    def _cross_entropy_seed(self, t: Tensor, node: Node, base: torch.Tensor, targets: torch.Tensor,
                            weights: torch.Tensor | None, counts: set):
        """The cross-entropy gradient of loss input ``t`` as a function of its logits (see `backward`)."""
        if "K" in node.axes:
            if weights is not None:
                raise LimitRefusal(f"position weights on the pairwise loss input {t.name!r}")
            batch, positions = self._loss_rows(node)
            counts.add(positions)
            return self._objective_seed(node, batch * positions)
        if len(t.dims) != 1 or t.dims[0] not in node.axes:
            raise LimitRefusal(f"cross-entropy over {t.name!r} requires one traced class axis")
        class_axis = node.axes.index(t.dims[0])
        classes = base.shape[class_axis]
        expected = base.movedim(class_axis, -1).shape[:-1]
        distributions = targets.is_floating_point()
        target_prefix = targets.shape[:-1] if distributions else targets.shape
        target_rank = len(expected) + int(distributions)
        classes_match = not distributions or targets.shape[-1] == classes
        if (targets.ndim != target_rank or not classes_match
                or any(have < want for have, want in zip(target_prefix, expected))):
            raise ValueError(f"logits {t.name!r}: targets shape {tuple(targets.shape)} cannot label "
                             f"physical axes {tuple(axis for index, axis in enumerate(node.axes) if index != class_axis)} "
                             f"with shape {tuple(expected)}")
        slices = tuple(slice(0, size) for size in expected)
        goal = targets[(*slices, slice(None))] if distributions else targets[slices]
        dist = goal.to(self.dtype) if distributions else F.one_hot(goal, classes).to(self.dtype)
        if weights is not None:
            if weights.ndim != len(expected) or any(have < want for have, want in zip(weights.shape, expected)):
                raise ValueError(f"logits {t.name!r}: weights shape {tuple(weights.shape)} cannot weight "
                                 f"physical target shape {tuple(expected)}")
            weight = weights[slices].to(self.dtype)
            if weight.sum() == 0:
                raise ValueError(f"logits {t.name!r}: weights are zero on every row this loss input reads")
            weight = (weight / weight.sum()).unsqueeze(-1)
        else:
            batch, positions = self._loss_rows(node)
            counts.add(positions)

        def gradient(logits: torch.Tensor) -> torch.Tensor:
            residual = torch.softmax(logits.movedim(class_axis, -1), -1) - dist
            residual = residual * weight if weights is not None else residual / (batch * positions)
            return residual.movedim(-1, class_axis)
        return gradient

    def _objective_seed(self, node: Node, rows: int):
        """The mean gradient of a pairwise objective (see `backward`) as a function of its scores, its random target
        keys drawn once per backward pass. Its expansion over a fluctuating score series is tested only end to end
        (the compressed-attention limit test)."""
        visible = torch.ones(node.shape, dtype=torch.bool) if node.mask is None else ~node.mask
        visible_rows = visible.movedim(2, -1).reshape(-1, node.shape[2])
        live = visible_rows.any(1, keepdim=True)
        chosen = torch.multinomial(torch.where(live, visible_rows, torch.ones_like(visible_rows)).to(self.dtype), 1,
                                   generator=self.stream(f"objective {node.name}"))
        target = F.one_hot(chosen.squeeze(1), node.shape[2]).to(self.dtype) * live
        shape = (node.shape[0], node.shape[1]) + tuple(node.shape[3:]) + (node.shape[2],)

        def gradient(scores: torch.Tensor) -> torch.Tensor:
            logits = scores.masked_fill(~visible, float("-inf")).movedim(2, -1).reshape(-1, node.shape[2])
            p = torch.softmax(torch.where(live, logits, torch.zeros_like(logits)), -1) * live
            return ((p - target) / rows).reshape(shape).movedim(-1, 2)
        return gradient

    def _final_layer(self, t: Tensor) -> int:
        return self._key(t, 0, None)[1]

    @_kept
    def step(self, t: int) -> dict:
        """Apply update t to every parameter; returns {key: (exponent, RMS coefficient) of the change}."""
        sizes, self.update_refused = {}, {}
        for key, p in self.params.items():
            if self.hyper[key.rsplit("__", 1)[0]].transform is None:
                if self.is_grown(p):
                    p.discard()
                else:
                    p.clear()
                sizes[key] = None
            elif self.is_grown(p):
                p.step(t)
                sizes[key] = p.step_rms(t)
            else:
                sizes[key] = self._step_explicit(key, p, t)
        return sizes

    def _step_explicit(self, key: str, node: Node, t: int):
        name = key.rsplit("__", 1)[0]
        h, st = self.hyper[name], self.state[key]
        g = node.cotangent() or Series()
        # its value and state read its gradients from now on; an undetermined one's floor reaches the update (`explicit_step`)
        node.refused |= node.grad_refused - {node.undetermined}
        node.clear()
        delta = h.transform.limit_rule().explicit_step(self, key, node, g, t, h, st)
        moved = self.moves.get(key, Series())
        moves = Series(moved.terms, merged(moved.floor, delta.floor))
        for e, term in delta.terms.items():
            moves.add_parts(e, term.parts(), term.origin)
        if name in self.row_held and moves.floor is not None and moves.floor.support is not None:
            raise LimitRefusal(f"{key}: a row-held parameter's update has an unknown part on some coordinates: which of "
                               "its orders are decided would read the rows it does not hold")
        self.moves[key] = moves
        node.value = with_init(self.param_init[key], self.moves[key])
        if delta.undetermined:
            self.update_refused[key] = self.tape.refusal(f"{key} (update {t}): {UNDETERMINED}")
        if node.value.undetermined:
            node.refused |= self.tape.refusal(f"{key}: {UNDETERMINED}")
        if self.moves[key].top is not None:          # its gradient's sampled moments are not tracked
            node.set_noise(lambda: Unknown(f"{key} (updated)"))
        if delta.is_zero:
            return None
        coef = delta.terms[delta.lead].coef
        square = coef.pow(2)
        if name in self.row_held:       # the dense table's squares in its memory order: its mean to the bit
            axis, size = self.row_held[name]
            if square.ndim != len(node.shape) or square.shape[axis] != len(self.rows):
                raise LimitRefusal(f"{key}: a row-held parameter's update is not held on its rows")
            # its lookup gradient's layout (`_held_axis`: only gathers read it): the held axis outermost
            order = [axis] + sorted((k for k in range(square.ndim) if k != axis), key=lambda k: -square.stride(k))
            full = [size if k == axis else n for k, n in enumerate(square.shape)]
            dense = square.new_zeros([full[k] for k in order]).permute(*(order.index(k) for k in range(square.ndim)))
            square = dense.index_copy_(axis, self.rows, square)
        return delta.lead, square.mean().sqrt().item()

    @_kept
    def noise(self, tokens: torch.Tensor, inputs: dict | None = None, step: int = 0) -> dict:
        """The fresh-mask noise of every tensor at the current parameters: two forward passes with independent masks
        (random ops draw anew; Gaussian matrices are conditioned on everything applied so far, which is the law of a fixed
        matrix applied to a new vector), their difference over sqrt 2 as a series per (tensor, layer). The orders of the
        result are the noise's, to be compared with `Derivation.noise`. ``step``: the update count the parameters are at
        (0 at init; call after `train` with its ``steps``); ``noise_refused``: the refusals each reads."""
        first = dict(self.forward(tokens, step=step, inputs=inputs))
        second = dict(self.forward(tokens, step=step, inputs=inputs))
        self.tape.clear()
        # a tensor no fresh draw reaches is the same random variable in both passes
        noise = {k: (first[k].value - second[k].value).scale(2 ** -0.5) if k in self.drawn else Series() for k in first}
        undetermined = {k: self.tape.refusal(f"{k[0]}@{k[1]} (noise): {UNDETERMINED}") for k in first
                        if noise[k].undetermined}
        self.noise_refused = {k: first[k].refused | second[k].refused | undetermined.get(k, frozenset()) for k in first
                              if first[k].refused | second[k].refused or k in undetermined}
        return noise

    # ----- training --------------------------------------------------------------------------------
    @_kept
    def train(self, tokens: torch.Tensor, targets: torch.Tensor, steps: int, inputs: dict | None = None,
              loss_grads: dict[str, torch.Tensor] | None = None) -> Trace:
        trace = Trace(self.source)
        take_unreached()
        matrices = [m for p in self.params.values()
                    for m in (p.members if isinstance(p, GroupedMatrix) else [p]) if isinstance(m, GrownMatrix)]

        def record(t: int) -> None:
            for m in matrices:
                for found in m.saturations(t):      # the first step full, the columns offered through the last record
                    key = (found.matrix, found.side, found.basis)
                    trace.rank_saturated[key] = found._replace(step=trace.rank_saturated.get(key, found).step)
        self.fluctuations = trace.fluctuations
        self.stated, self.tape.refusals = trace.stated, trace.refusals
        for t in range(steps + 1):
            self.resolution.step = t        # the null tests' floors are per training state (`Resolution.floors`)
            try:
                values = self.forward(tokens, step=t, inputs=inputs)
            except Saturated as e:       # the run left the regime of bounded maps: report it and stop
                trace.saturated, trace.saturation, trace.saturation_refused = t, f"step {t}: {e}", e.refused
                break
            record(t)
            trace.values.append({k: v.value for k, v in values.items()})
            if t:
                trace.refused.update({("delta", t, k): self.tape.refusal(f"{k[0]}@{k[1]} (change {t}): {UNDETERMINED}")
                                      for k, v in values.items()
                                      if k in trace.values[t - 1] and (v.value - trace.values[t - 1][k]).undetermined})
            trace.masks.append({k: v.mask for k, v in values.items() if v.mask is not None})
            trace.refused.update({("value", t, k): v.refused for k, v in values.items() if v.refused})
            if t == steps:
                break
            self.backward(targets, loss_grads=loss_grads)
            record(t)
            trace.grads.append({k: v.cotangent() for k, v in values.items() if v.cotangent() is not None})
            trace.refused.update({("grad", t, k): v.grad_refused for k, v in values.items() if v.grad_refused})
            trace.updates.append(self.step(t + 1))
            trace.refused.update({("update", t + 1, k): p.refused | self.update_refused.get(k, frozenset())
                                  for k, p in self.params.items() if p.refused or k in self.update_refused})
            for v in values.values():
                v.clear()
        record(t)       # a run stopped by `Saturated`: its last update's products (a full run: a repeat, no change)
        self.tape.clear()
        trace.resolution = self.resolution
        unreached = take_unreached()
        trace.crossover = min(unreached, default=None)
        trace.fill = max((m.gauss.fill for m in matrices if m.gauss is not None), default=0.0)
        trace.zdot_raw_moment_standard_errors = {
            m.key: m.gauss.zdot_raw_moment_standard_errors for m in matrices
            if m.gauss is not None and m.gauss.zdot_raw_moment_standard_errors}
        return trace
