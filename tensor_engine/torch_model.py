"""Run an engine graph as a PyTorch model, with engine-derived hyperparameters applied.

This exists to *validate* the engine against real training (coordinate checks,
transfer sweeps); derivations never depend on it.

Concrete sizes: every dim has a base size, scaled by its growth exponent, e.g. a
``width=1`` dim with base 64 has size ``64 * width/base_width``. A residual stream's
representative block is instantiated ``L`` times with separate parameters.

Sequence semantics: activations have shape ``(batch, seq, *feature_dims)``. The
attention ops pair positions: ``contract`` produces scores for every (query, key)
pair, ``softmax`` normalises over the keys its mask allows (causal or all), ``attend`` sums values over
keys.
Inputs are built by their declared encoding (`Graph.input`): token ids one-hot over the input dim,
the one-hot position index (for learned position embeddings), or dense features passed in.
The loss is cross-entropy.

What each op kind does (its execution, parameter init, init-RMS prediction and base constants) is the
execution half of its primitive (`tensor_engine.primitives`); the repeated blocks come from `roles.blocks`.
"""
from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Iterable, Mapping

import torch
import torch.nn.functional as F

from .assumptions import Assumptions
from .exponents import Mono, moved
from .graph import DENSE, Graph, Op, Tensor
from .init_law import ENTRY_KURTOSIS, InitLaw
from .norm_ball import applies_ball, renorm
from .parameterization import Rule, rule_for
from . import roles
from . import torch_ops as ops
from .own_rows import OwnNumbers, OwnRow, own_rows
from .primitives import of
from .primitives.base import Moments, Primitive, weight_std
from .primitives.route import Run
from .provenance import copy_sum_sites, correlated_operands, init_provenance, scoped
from .scalar_maps import ScalarMap, scalar_maps
from .solve import Derivation, _growth_limits, forward_scales, require_ray_domain, resolve_assumptions
from .torch_bridge import param_groups as bridge_param_groups
from .errors import DerivationError


class MissingBaseDepth(KeyError):
    """A stream the caller gave no base block count for (``base_depth``)."""

    def __init__(self, stream: str):
        super().__init__(stream)
        self.stream = stream


class AxisRatios(dict):
    """Scaling-axis ratios (`Shape.ratios`), 1 for axes not given."""
    def __missing__(self, key):
        return 1.0


@dataclass
class Shape:
    base: Mapping[str, int]          # base size per dim name
    ratios: Mapping[str, float]      # axis -> current/base, e.g. {"width": 4, "depth": 2}
    base_depth: Mapping[str, int]    # stream name -> base number of blocks

    def size(self, graph: Graph, dim_name: str) -> int:
        d = graph.dims[dim_name]
        d.validate_extent(self.base[dim_name])
        return max(1, d.size.count(self.ratios, self.base[dim_name]))

    def dim_size(self, graph: Graph, d) -> int:
        return self.size(graph, d.name)

    def validate(self, graph: Graph) -> None:
        for d in graph.dims.values():
            d.validate_extent(self.base[d.name])

    def blocks(self, graph: Graph, stream: str) -> int:
        """Number of blocks of a stream: its base depth scaled by the stream's own depth (`Graph.stream`'s
        ``depth``, e.g. ``Mono.of(depth_outer=1)``)."""
        start = graph.tensors[stream].producer
        depth = of(start).stream_depth(start)
        return max(1, depth.count(self.ratios, self.base_blocks(stream)))

    def base_blocks(self, stream: str) -> int:
        if stream not in self.base_depth:
            raise MissingBaseDepth(stream)
        return self.base_depth[stream]


class _Params(torch.nn.ParameterDict):
    """A `ParameterDict` whose keys may contain '.', which torch forbids in a module's names (frontend-traced graphs name
    their parameters by module path): stored under the one-dot leader U+2024, read back as given."""
    DOT = "\u2024"

    def __setitem__(self, key, value):
        super().__setitem__(key.replace(".", self.DOT), value)

    def __getitem__(self, key):
        return super().__getitem__(key.replace(".", self.DOT))

    def __contains__(self, key):
        return super().__contains__(key.replace(".", self.DOT))

    def keys(self):
        return [k.replace(self.DOT, ".") for k in super().keys()]

    def __iter__(self):
        return iter(self.keys())

    def items(self):
        return [(k.replace(self.DOT, "."), v) for k, v in super().items()]


class GraphModel(torch.nn.Module):
    def __init__(self, graph: Graph, derivation: Derivation | None, rules: Mapping[str, Rule], shape: Shape,
                 base_std: Mapping[str, float] | None = None, unit: bool = False, seq_len: int | None = None,
                 init_law: InitLaw | str = InitLaw.GAUSSIAN, *, product_trial: bool = False):
        """``init_law``: how random parameters are drawn (`init_law`).
        ``unit``: unit scaling. Stored matrices start with unit entries and a forward multiplier
        carries their base gain, 1/sqrt(base fan-in) (use with the `UnitInit` gauge, whose rules move the
        width dependence into the multiplier too); with ``seq_len``, the ops with a unit-scaling constant
        (activations, attention's average) and the own-row uses (`own_rows`) are also divided by their theoretical
        init RMS (`unit_op_scales`), so every tensor starts at unit scale. ``product_trial``: execute externally chosen
        trial coefficients, not an engine prediction."""
        super().__init__()
        self.register_buffer("_dtype_anchor", torch.empty(0), persistent=False)
        refused = None if derivation is None else derivation.outside_domain
        if not product_trial or refused is not None:
            limits = _growth_limits(graph) if derivation is None else derivation.ray_limits
            limits = tuple(dict.fromkeys((*limits, *(limit for rule in rules.values() for limit in rule.ray_limits))))
            require_ray_domain(limits, shape.ratios, refused)
        self.graph, self.derivation, self.shape, self.rules, self.unit = graph, derivation, shape, rules, unit
        self._init_reading = None
        shape.validate(graph)
        self.init_law = InitLaw(init_law)
        graph_inputs = {tensor.name for tensor in graph.tensors.values() if tensor.producer is None}

        def validate_lineage(value, op):
            if not isinstance(value, tuple):
                return
            if value and value[0] == "input":
                if value[1] not in graph_inputs:
                    raise ValueError(f"{op.output.name}: runtime extent source {value[1]!r} is not a graph input")
                return
            for operand in value[1:]:
                validate_lineage(operand, op)

        for op in graph.ops:
            for extent in op.attrs.get("physical_shape", ()):
                validate_lineage(extent, op)
        self.base_std = dict(base_std or {})
        for op in graph.ops:
            of(op).validate_shape(op, self.ctx)
        self.op_scale: dict[tuple[Op, int], float] = {}   # unit scaling: (op, layer) -> output scale
        self.blocks = roles.blocks(graph)
        self.in_block = {op: s for s, block in self.blocks.items() for op in block.ops}
        self._fixed_buffer_names: dict[tuple[str, int], str] = {}
        self._buffer_families = {op.attrs["buffer"]: op for op in graph.ops if "buffer_family" in op.attrs}
        for op in graph.ops:
            if "buffer" not in op.attrs:
                continue
            for layer in range(self.copies(op)):
                key = op.attrs["buffer"], layer
                if key not in self._fixed_buffer_names:
                    storage = f"_fixed_buffer_{len(self._fixed_buffer_names)}"
                    self.register_buffer(storage, torch.empty(0))
                    self._fixed_buffer_names[key] = storage
        self.factors = {} if derivation is None else {
            name: m.value(shape.ratios) for name, m in derivation.factors.items()
        }
        self.factor_scales = {} if derivation is None else dict(derivation.factors)
        self.numeric_scales = {} if derivation is None else derivation.numeric_scales
        self.derivation_init = {} if derivation is None or not derivation.derived_with else derivation.derived_with[1]
        # the sums over copies read coherent at init (a derivation's: on its stepped graph, the uses it pruned pass no
        # gradient; unsupplied: the graph's defaults): the first step's backward reads them so
        if derivation is None:
            with scoped({}):
                self.coherent_copies, self.bounded_copies = copy_sum_sites(
                    graph, resolve_assumptions(graph, Assumptions()), {})
        else:
            self.coherent_copies, self.bounded_copies = derivation.copy_sites
        # unit scaling: each use's base gain, the base of its forward multiplier. Per use, not per parameter: the
        # uses of a shared (tied) weight differ (an embedding of one-hot ids: 1; a head reading the stream: CLT)
        self.base_multiplier: dict[Op, float] = {}
        if unit:        # an initialising use `Graph.reaching` pruned included (`Param.init_use`)
            uses = [*(op for op in graph.ops if op.param is not None),
                    *(p.init_use for p in graph.params.values() if p.init_use is not None)]
            self.base_multiplier = {op: of(op).base_gain(op, self.ctx) for op in uses}
        # parameter name -> the use it is created (and initialised) at
        self.first_use = {name: p.init_use for name, p in graph.params.items() if p.init_use is not None}
        self.params = _Params()
        for key, value in self.initial_params().items():
            self.params[key] = value
        if unit and seq_len is not None:
            self.op_scale = self.unit_op_scales(seq_len)
        # ops whose largest |output| per feature coordinate (e.g. per head) training forwards record, (op, layer) ->
        # tensor over the output's feature dims (`score_clip.ScoreClip` adds its scores and reads them after a step)
        self.track: set[Op] = set()
        self.tape: list | None = None       # a list: each executed (op, layer, inputs, output) is appended (`liveness`)
        # (tensor name, layer) -> a zero tensor added to that output: the loss's gradient with respect to it is the
        # output's, where retain_grad is unavailable (under torch.func transforms: `validate.measure_signals_batched`)
        self.probes: dict[tuple[str, int], torch.Tensor] = {}
        self.output_max: dict[tuple[Op, int], torch.Tensor] = {}

    @property
    def ctx(self) -> ops.Context:
        """The execution context at the model's current shape (built on demand from bound methods, so the
        model pickles and copies, and later changes of ``shape`` / ``unit`` reach every op)."""
        return ops.Context(size=self._dim_size, base_size=self._base_dim_size, factor=self.factor,
                           init_scale=self._init_scale, multiplier=self.use_multiplier,
                           base_residuals=self._base_residuals, base_std=self.base_std, unit=self.unit,
                           init_op=self._init_op, training=self.training,
                           dtype=self._dtype_anchor.dtype, runtime_size=self._runtime_size,
                           ratios=self.shape.ratios, position_extents=self.graph.counts.position_extents,
                           constant=self.numeric_constant,
                           buffer=lambda name: self.fixed_buffer(name, 0), init_law=self.init_law,
                           factor_scale=self.factor_scale, forward_scale=self.forward_scale,
                           init_growth=self.init_growth)

    def fixed_buffer(self, name: str, layer: int) -> torch.Tensor:
        key = name, layer
        if key not in self._fixed_buffer_names:
            raise ValueError(f"unknown fixed graph buffer {name!r} at layer {layer}")
        value = getattr(self, self._fixed_buffer_names[key])
        if name in self._buffer_families:     # a declared family: its values at this shape
            op = self._buffer_families[name]
            sample = op.attrs["buffer_family"].sample(op, self.ctx)
            if value.numel() == 0:
                return sample.to(self._dtype_anchor)
            rounding = 16 * torch.finfo(value.dtype if value.is_floating_point() else torch.float64).eps
            if sample.shape != value.shape or not torch.allclose(
                    sample.to(torch.float64), value.to(torch.float64), rtol=rounding,
                    atol=rounding * float(sample.abs().max())):
                raise ValueError(f"fixed graph buffer {name!r} at layer {layer} differs from its declared family "
                                 "at the current sizes")
        if value.numel() == 0:
            raise ValueError(f"fixed graph buffer {name!r} at layer {layer} has not been loaded")
        return value

    def _runtime_size(self, name: str, axis: int) -> int:
        if name not in self._runtime_shapes:
            raise ValueError(f"runtime extent source input {name!r} was not provided")
        return self._runtime_shapes[name][axis]

    def _init_op(self, op: Op) -> Op:
        return self.first_use[op.param.name]

    def _collision(self, t, seq_len: int) -> float:
        """Two uses of computed-ids input ``t`` holding one row, at its executed extent (its own, else ``seq_len``)."""
        positions = (self.ctx.input_extents(t.name) or [seq_len])[0]
        return float((ops.id_law(t, self._dim_size, positions=positions) ** 2).sum())

    def _dim_size(self, d) -> int:
        return self.shape.dim_size(self.graph, d)

    def _base_dim_size(self, d) -> int:
        return self.shape.base[d.name]

    def _init_scale(self, op: Op) -> float | None:
        if op.param.name not in self.rules and not op.param.trainable:
            return 1.0
        rule = rule_for(self.rules, op.param.name, op.param.trainable)
        return None if rule.init_std is None else rule.init_std.value(self.shape.ratios)

    def _base_residuals(self, op: Op) -> int:
        stream = self.in_block[op]
        return self.blocks[stream].residuals * self.shape.base_blocks(stream)

    # ----- init-time scale theory ---------------------------------------------------------------
    @cached_property
    def correlated(self) -> dict:
        """The ops reading correlated operands as independent (`provenance.correlated_operands`) by output name, with
        their records: every constant read from their independence rejects."""
        out = {}
        for c in correlated_operands(self.graph, self.derivation_init)[0]:
            out.setdefault(c.op, []).append(c)
        return out

    @cached_property
    def scalar_maps(self) -> dict[str, ScalarMap]:
        """The ops of `correlated` whose output is a scalar function of one zero-mean Gaussian tensor in their own block
        (`scalar_maps.scalar_maps`), by output name: their init moments are computed under its Gaussian law."""
        return scalar_maps(self.graph, init_provenance(self.graph, self.derivation_init), self.correlated)

    def _dependent(self, op: Op) -> list:
        """The records of `correlated` that ``op``'s init moment reads (a sum needs only E[a b] = 0; a meeting only
        across positions is carried by an `across_moment` rule's position correlation, as is a shared mean of terms
        its inputs' law gives, `Correlated.law_mean`)."""
        found = self.correlated.get(op.output.name, ())
        dependence = of(op).dependence(op)
        return [c for c in found if not (c.uncorrelated and dependence.sum or c.across and dependence.across_moment
                                         or c.law_mean)]

    @cached_property
    def own_rows(self) -> dict[str, OwnRow]:
        """The linear uses reading their weight's own rows (`own_rows.own_rows`), by output name; their moment reads the
        init law's fourth moment, of independent entries only."""
        rows = own_rows(self.graph, init_provenance(self.graph, self.derivation_init))
        law = f"its rows are drawn by the {self.init_law.value} law, whose entries are not independent"
        return {name: row if row.missing or self.init_law in ENTRY_KURTOSIS else replace(row, missing=law)
                for name, row in rows.items()}

    @cached_property
    def unpredicted(self) -> dict[str, str]:
        """Why each op whose init moment has no rule has none, by output name: dependent operands (not a `scalar_maps`
        op) through its first dependent record, or an own-row use whose coefficient `own_rows` does not derive.
        `predicted_rms` rejects them."""
        ops = (self.graph.tensors[name].producer for name in self.correlated if name not in self.scalar_maps)
        out = {op.output.name: found[0].refusal("init moment") for op in ops if (found := self._dependent(op))}
        for name, row in self.own_rows.items():
            out.pop(name, None)
            if row.missing:
                out[name] = row.refusal()
        return out

    def weight_std(self, op: Op) -> float:
        """Entry std of the effective weight (multiplier x stored) at init, from the rules."""
        return weight_std(op, self.ctx)

    def predicted_rms(self, seq_len: int, unit_inputs: bool = False, input_rho: float | None = None,
                      with_rho: bool = False, make_unit: bool = False, batch: int | None = None,
                      inputs: Mapping[str, float] | None = None, with_laws: bool = False,
                      through: Iterable[str] | None = None):
        """RMS of every tensor at init (block tensors per layer), from the rules and the constants of
        `constants.py`, under their stated assumptions (Gaussian pre-activations, independent product
        inputs or a scalar function of one tensor (`scalar_maps`), a use reading its weight's own rows (`own_rows`),
        i.i.d. scores). Each tensor also carries its cross-position correlation rho, which attention and non-zero-mean
        nonlinearities create and later layers inherit. One-hot token inputs select one embedding row, so an
        embedding's output RMS is its weight std; ``input_rho``: the chance two positions hold the same token (default
        1/vocab, random tokens).
        ``unit_inputs``: every op sees unit-RMS, uncorrelated inputs (unit scaling's op constants); an op that is a
        scalar function of one tensor (`scalar_maps`) sees that tensor so.
        ``make_unit``: set the output scale (per layer) of each op with a unit-scaling constant, and of each own-row
        use not already set (`unit_op_scales`), so its predicted output is exactly unit (unit scaling's op constants).
        ``batch``: the sequences (needed by a reduction over the batch axis). ``inputs``: the stated mean square of
        dense graph inputs, by name (default 1, `torch_ops.ENCODINGS`), the same at every position.
        Returns {name: [rms per layer]}, or {name: [(rms, rho) per layer]} with ``with_rho``; with
        ``with_laws`` return each tensor's law. Its ``stated(dims)`` gives the variance dropped when its energy
        and Gram over those features are read at their means, under the indicated assumptions.
        ``through``: only these tensors, by name, running only the ops they depend on (`_upstream`); an op outside
        them is not run, so its refusal does not fire."""
        from .defn.laws import Law, LawMoments, opaque
        if through is not None and make_unit:
            raise ValueError("make_unit sets every op's scale: it predicts the whole graph, not `through` tensors")
        through = None if through is None else tuple(through)
        needed = None if through is None else self._upstream(through)
        state: dict[Tensor, Law] = {}
        ctx = replace(self.ctx, seq_len=seq_len, batch=batch, notes={}, moments=None if unit_inputs else state)
        own: dict[Tensor, dict[Op, float]] = {}        # each tensor's coefficient on an own-row source's output
        out: dict[str, list] = {}

        def even(t):
            if state[t].coords is not None:
                raise DerivationError(f"{t.name}: its entries are uneven or have a mean (`laws.Coords`), which this "
                                      "init moment reads as even and mean zero")
            return state[t].moments

        def run(op, layer):
            row = self.own_rows.get(op.output.name)
            scalar = self.scalar_maps.get(op.output.name)
            derived = (row is None and (scalar is None or not self._dependent(op))
                       and type(of(op)).predict is Primitive.predict)       # reads the laws in ``state`` itself
            xs = [(1.0, 0.0) if unit_inputs else LawMoments(state[t]) if derived else even(t) for t in op.inputs]
            state.pop(op.output, None)
            if op.output.name in self.unpredicted:
                raise DerivationError(self.unpredicted[op.output.name])
            if row is not None:
                if unit_inputs:
                    raise DerivationError(f"{op.output.name}: its init moment reads its input's own component "
                                          "(`own_rows`), which unit inputs do not carry")
                c = own.get(op.inputs[0], {}).get(row.source, 0.0)
                y = row.moments(xs[0], c, even(row.source.inputs[0]), self.init_law,
                                replace(ctx, moments=None))
            elif scalar is None or not self._dependent(op):
                y = of(op).predict(op, xs, ctx)
            else:
                z = (1.0, 0.0) if unit_inputs else even(scalar.source)
                y = scalar.moments(z, ctx, lambda o: 1.0 if o is op else
                                   self.op_scale.get((o, layer if o in self.in_block else 0), 1.0))
            fixed = row is not None and (op, layer) in self.op_scale        # set at the base shape (`unit_op_scales`)
            if (make_unit and y[0] > 0 and (of(op).unit_constant or row is not None) and not fixed
                    and op not in self._fact_producers):
                self.op_scale[(op, layer)] = 1.0 / y[0]
            factor = self.op_scale.get((op, layer), 1.0)
            own[op.output] = {s: factor * c for s, c in self._own(op, xs, y, own, ctx).items()}
            law = state.get(op.output) or opaque(y)
            state[op.output] = law = law.scaled(factor)
            out.setdefault(op.output.name, []).append(law if with_laws else law.moments if with_rho else law.rms)

        stated = dict(inputs or {})
        for t in self.graph.tensors.values():
            if t.producer is not None:
                continue
            if t.name in stated and t.encoding != DENSE:
                raise ValueError(f"input {t.name!r} is {t.encoding}: only a dense input has a stated mean square")
            if t.name in stated:
                state[t] = opaque((math.sqrt(stated.pop(t.name)), 0.0))
            else:
                rho = input_rho if t.ids is None else self._collision(t, seq_len)
                state[t] = opaque(ops.ENCODINGS[t.encoding].moments(self.ctx.numel(t.dims), rho))
        if stated:
            raise ValueError(f"no graph input named {sorted(stated)}")
        self._walk(run, state, own, only=needed)
        return out if through is None else {name: out[name] for name in through}

    def _upstream(self, names: Iterable[str]) -> set[Op]:
        """The ops `predicted_rms` runs to predict the tensors ``names``: their producers and, recursively, every op an
        op reads from: its inputs' producers and, in a block, the block output (its stream at the next layer). A
        scalar map's and an own-row use's source are among an op's inputs' ancestors."""
        needed: set[Op] = set()
        stack = [self.graph.tensors[name].producer for name in names]
        while stack:
            op = stack.pop()
            if op is None or op in needed:
                continue
            needed.add(op)
            reads = list(op.inputs)
            if op in self.in_block:
                reads.append(self.blocks[self.in_block[op]].output)
            stack.extend(t.producer for t in reads)
        return needed

    @cached_property
    def _fact_producers(self) -> frozenset[Op]:
        """The ops a rule reads by value (`Primitive.fact_producers`): unit scaling gives them no constant."""
        assumptions = (resolve_assumptions(self.graph, Assumptions()) if self.derivation is None
                       else self.derivation.assumptions)
        return frozenset(producer for op in self.graph.ops for producer in of(op).fact_producers(op, assumptions))

    def _own(self, op: Op, xs: list, y: Moments, own: dict, ctx) -> dict[Op, float]:
        """``op``'s output's coefficients on the own-row sources' outputs (`own_rows`) from its inputs' (``own``). An op
        with no own rule drops them: its output is even in the own key (c = 0), or reaches no own-row use (whose paths
        `own_rows` checks)."""
        if any(row.source is op for row in self.own_rows.values()):
            return {op: 1.0}
        ins = [own.get(t, {}) for t in op.inputs]
        sources = set().union(*ins)
        rule = of(op).own_gains(op) if sources else None
        if rule is None or rule.inexact:
            return {}
        gains = rule.gains([x[0] for x in xs], y[0], OwnNumbers(ctx))
        return {s: sum(g * c.get(s, 0.0) for g, c in zip(gains, ins) if g is not None) for s in sources}

    def unit_op_scales(self, seq_len: int) -> dict[tuple[Op, int], float]:
        """Unit scaling's op constants: divide the output of each op with a unit-scaling constant (per layer) by its
        predicted init RMS, correlations across positions included, so it starts at unit scale; a producer a rule reads
        by value (`Primitive.fact_producers`) keeps its range instead. A derived own-row use
        (`own_rows`), whose base gain reads a CLT sum, is divided by its predicted RMS with the axes its derived
        multiplier carries held at the base: its constant does not repeat what that multiplier already scales (the
        width; not a depth the multiplier does not carry, which the constant then absorbs)."""
        self.op_scale = {}
        derived = [row.target for row in self.own_rows.values() if row.missing is None]
        if derived:
            carried = set().union(*(self._multiplier_scale(op).axes for op in derived))
            with self._base_shape(carried):
                self.predicted_rms(seq_len, make_unit=True)
            self.op_scale = {key: value for key, value in self.op_scale.items()
                             if key[0].output.name in self.own_rows}
        self.predicted_rms(seq_len, make_unit=True)
        return self.op_scale

    def _multiplier_scale(self, op: Op) -> Mono:
        """How the derived multiplier of a use grows (its parameter's rule times its fused factor)."""
        rule = self.rules.get(op.param.name)
        return self.factor_scale(op) + (rule.multiplier if rule is not None else Mono())

    @contextmanager
    def _base_shape(self, axes: set[str]):
        """For the duration, the ratios of ``axes`` at 1 (the base) and every derived factor re-evaluated."""
        shape, factors = self.shape, self.factors
        self.shape = replace(shape, ratios={a: 1.0 if a in axes else r for a, r in shape.ratios.items()})
        self.factors = {name: m.value(self.shape.ratios) for name, m in self.factor_scales.items()}
        try:
            yield
        finally:
            self.shape, self.factors = shape, factors

    @staticmethod
    def key(name: str, layer: int) -> str:
        return f"{name}__{layer}"

    def _key(self, op: Op, layer: int) -> str:
        """The stored parameter ``op`` reads at ``layer``: its layer's own copy, or the one shared by every layer
        (`Graph.tie_depth`)."""
        return self.key(op.param.name, 0 if op.param.depth_tied else layer)

    def _init(self, op: Op) -> torch.nn.Parameter:
        """A parameter at its engine init; a frozen one (`Param.trainable`) does not require gradients."""
        shape = op.attrs.get("parameter_shape", op.param.shape)
        shape = [self.shape.size(self.graph, extent.name) if hasattr(extent, "name") else extent
                 for extent in shape]
        scale = self._init_scale(op)
        value = torch.zeros(shape) if scale is None else of(op).init(op, shape, scale, self.ctx)
        return torch.nn.Parameter(value, requires_grad=op.param.trainable)

    def initial_params(self) -> dict[str, torch.nn.Parameter]:
        """Every stored parameter at a fresh engine init (`_init`), drawn in graph order from the global RNG; a shared
        parameter at its first use."""
        params = {}
        for op in self.graph.ops:
            if op.param is None:
                continue
            for layer in range(self.copies(op)):
                key = self._key(op, layer)
                if key not in params:
                    params[key] = self._init(op)
        return params

    def copies(self, op: Op) -> int:
        """How many layers run ``op``: its stream's block count, else 1."""
        return self.shape.blocks(self.graph, self.in_block[op]) if op in self.in_block else 1

    def use_multiplier(self, op: Op) -> float:
        """The forward multiplier of one use of a parameter: its rule's, times the use's base gain under unit
        scaling (`Primitive.base_gain`)."""
        if op.param.name not in self.rules and not op.param.trainable:
            multiplier = 1.0
        else:
            multiplier = rule_for(self.rules, op.param.name, op.param.trainable).multiplier.value(self.shape.ratios)
        return multiplier * self.base_multiplier.get(op, 1.0)

    def multiplier(self, name: str) -> float:
        """The forward multiplier of a parameter at its first use (`use_multiplier`; the same at every use unless
        the parameter is shared between uses with different base gains under unit scaling)."""
        return self.use_multiplier(self.first_use[name])

    def factor(self, op: Op) -> float:
        """The op's fused multiplier: fixed, or derived (relative to the base shape) times the op's base
        value (`Primitive.base_factor`)."""
        fixed = op.factor
        if fixed is not None:
            value = fixed.value(self.shape.ratios)
        else:
            value = of(op).base_factor(op, self.factors[op.output.name], self.ctx)
        return op.attrs.get("base_factor", 1.0) * value

    def factor_scale(self, op: Op) -> Mono:
        """How `factor` grows: the fixed factor's scale, or the derived one's."""
        return op.factor if op.factor is not None else self.factor_scales[op.output.name]

    def forward_scale(self, name: str) -> Mono | None:
        """How tensor ``name``'s init RMS grows under the model's rules (None without a derivation, or where the rules
        fail a forward requirement: no scale is then read). A zero-init parameter is read at its grown part, an upper
        bound: safe where a larger scale gates (logits); `init_growth` where it would drop a flag (sum parts)."""
        forward, failed = self.init_reading()
        return None if forward is None or failed else forward[name]

    def init_growth(self, name: str) -> Mono | None:
        """`forward_scale` where no zero-init parameter lies upstream (None there: the forward rules read its grown
        part, not its init)."""
        value = self.forward_scale(name)
        return None if name in self._grown_reads else value

    @cached_property
    def _grown_reads(self) -> frozenset[str]:
        """The tensors downstream of a zero-init parameter."""
        zero = {name for name, p in self.graph.params.items()
                if p.zero_init or (name in self.rules and self.rules[name].init_std is None)}
        reads = set()
        for op in self.graph.ops:
            if (op.param is not None and op.param.name in zero) or any(t.name in reads for t in op.inputs):
                reads.add(op.output.name)
        return frozenset(reads)

    def init_reading(self, *, refresh=False) -> tuple:
        """Every tensor's init scale under the rules: `solve.forward_scales` at sigma = init std x multiplier."""
        if self.derivation is None:
            return None, ()
        d = self.derivation
        if not self.graph.params.keys() <= d.scales.keys():
            return None, ()
        scales = {}
        for name, s in d.scales.items():
            rule = self.rules.get(name)
            if rule is not None:
                s = replace(s, sigma=None if rule.init_std is None else rule.init_std + rule.multiplier)
            scales[name] = s
        from .rule_memo import scales_key
        key = (self.graph, d.assumptions, scales_key(scales), tuple(self.factor_scales.items()))
        if not refresh and self._init_reading is not None and key == self._init_reading[0]:
            return self._init_reading[1]
        self.__dict__.pop("_grown_reads", None)
        executed = replace(d, graph=self.graph, evaluated_factors=self.factor_scales)
        result = forward_scales(executed, scales, d.assumptions)
        self._init_reading = key, result
        return result

    def numeric_constant(self, op: Op, attribute: str) -> float:
        """An executed numeric attribute at this shape, relative to its value in the base graph, rounded once
        (`exponents.moved`, as setup's)."""
        value = op.attrs[attribute]
        derived = self.numeric_scales.get((op.output.name, attribute))
        what = f"{op.output.name}.{attribute}"
        return value if derived is None else moved(derived[0], self.shape.ratios, what, value)

    # ----- execution ----------------------------------------------------------------------------
    def _walk(self, run, *values: dict, only: set[Op] | None = None) -> None:
        """Call ``run(op, layer)`` for every op in order (``only``: those of these ops), each stream's block once per
        layer; the next block reads the previous block's output as its stream (``values``: the per-tensor states)."""
        done: set[Op] = set()
        for op in self.graph.ops:
            if op in done or (only is not None and op not in only):
                continue
            if op in self.in_block:
                block = self.blocks[self.in_block[op]]
                for layer in range(self.shape.blocks(self.graph, self.in_block[op])):
                    for block_op in block.ops:
                        if only is None or block_op in only:
                            run(block_op, layer)
                    for state in values:
                        state[block.stream] = state[block.output]
                done.update(block.ops)
            else:
                run(op, 0)

    def forward(self, tokens: torch.Tensor | None, record: bool = False, retain_grad: bool = False,
                inputs: Mapping[str, torch.Tensor] | None = None, fold: bool = False):
        """Returns logits for each loss input and, if ``record``, every tensor (block tensors per layer).

        Graph inputs are built by their encoding (`Graph.input`): one-hot inputs from ``tokens`` (batch,
        positions), position-index inputs from the positions, dense inputs only from ``inputs`` (name ->
        (batch, positions, *dims)), which may also give any other input directly.
        With ``retain_grad`` the recorded tensors stay in the autograd graph and keep their
        gradients after ``backward()``, for gradient diagnostics.
        """
        self._retain = retain_grad
        values: dict[Tensor, torch.Tensor] = {}
        recorded: dict[str, list[torch.Tensor]] = {}
        given = dict(inputs or {})
        self._runtime_shapes = {name: tuple(value.shape) for name, value in given.items()}
        for inp in (t for t in self.graph.tensors.values() if t.producer is None):
            if inp.name in given:
                values[inp] = given[inp.name]
                continue
            build = ops.ENCODINGS[inp.encoding].build
            if build is None:
                raise ValueError(f"input {inp.name!r} is {inp.encoding}: pass it as forward(..., inputs={{"
                                 f"{inp.name!r}: tensor}})")
            if tokens is None:
                raise ValueError(f"input {inp.name!r} is built from token ids, but tokens is None")
            value = build(ops.input_ids(inp, tokens, self._dim_size, fold), self._dim_size(inp.dims[0]))
            dtype = next(self.parameters(), value).dtype
            value = value.to(dtype) if value.is_floating_point() else value
            values[inp] = value
            self._runtime_shapes[inp.name] = tuple(value.shape)
        self._walk(lambda op, layer: self._run(op, values, layer, recorded if record else None), values)
        return [values[t] for t in self.graph.loss_inputs], recorded

    def used_parameter(self, op: Op, layer: int):
        """The op's parameter at ``layer`` as the op uses it: multiplier x stored, then any parameter map."""
        w = self.params[self._key(op, layer)] * self.use_multiplier(op)
        if op.attrs.get("parameter_detached"):
            w = w.detach()
        return op.attrs["parameter_map"].apply(w) if "parameter_map" in op.attrs else w

    def execute(self, op: Op, xs, layer: int) -> torch.Tensor:
        """``op`` at ``layer`` on inputs ``xs``: its used parameter, its layer's buffers and unit scale."""
        w = None if op.param is None else self.used_parameter(op, layer)
        out = of(op).run(op, xs, w, replace(self.ctx, buffer=lambda name: self.fixed_buffer(name, layer)))
        return out * self.op_scale[(op, layer)] if (op, layer) in self.op_scale else out

    def _run(self, op: Op, values, layer: int, recorded) -> None:
        xs = [values[t] for t in op.inputs]
        if op.param is not None and applies_ball(op):
            renorm(op, xs, self.params[self._key(op, layer)], self.use_multiplier(op))
        out = self.execute(op, xs, layer)
        if (op.output.name, layer) in self.probes:
            out = out + self.probes[op.output.name, layer]
        values[op.output] = out
        if self.tape is not None:
            self.tape.append((op, layer, xs, out))
        if op in self.track and self.training:
            lead = out.dim() - len(op.output.dims)       # batch and position dims (scores: batch, query, key)
            self.output_max[(op, layer)] = out.detach().abs().amax(dim=tuple(range(lead)))
        if recorded is not None:
            if self._retain and out.requires_grad:
                out.retain_grad()
            recorded.setdefault(op.output.name, []).append(out if self._retain else out.detach())


def param_groups(model: GraphModel, base_lr: float, base_eps: float | None = None, optimizer=None,
                 base_weight_decay: float | None = None, *, base_betas: tuple[float, float],
                 base_steps: float | Run | None = None, confirmed: frozenset[str] = frozenset(),
                 stock: bool = False) -> list[dict]:
    """`torch_bridge.param_groups` for a `GraphModel`: one group per parameter copy (named
    ``{engine name}__{layer}``) with its scaled lr, betas (and eps, and weight decay if ``base_weight_decay``), for
    `torch_optim.EngineOptimizer` with an engine ``optimizer`` descriptor or a torch.optim class (``stock``). Every
    coefficient is normalised at the model's base build, as the rest of the engine model (`Scale.value`). Refused at
    sizes past a crossover (`Rule.past_crossover`, ``confirmed`` as `torch_bridge.param_groups` reads it)."""
    return bridge_param_groups(model.params, model.rules, model.shape.ratios, base_lr, base_eps, optimizer=optimizer,
                               graph=model.graph, engine_name=lambda key: key.rsplit("__", 1)[0],
                               base_weight_decay=base_weight_decay, base_betas=base_betas, base_steps=base_steps,
                               moving=lambda value, ratios, what: value, confirmed=confirmed, stock=stock)


def _measuring_param_groups(model: GraphModel, base_lr: float, base_eps: float | None = None, optimizer=None,
                            base_weight_decay: float | None = None, *, base_betas: tuple[float, float],
                            base_steps: float | Run | None = None, stock: bool = False) -> list[dict]:
    """`param_groups` for the engine's measuring executors only: they run sizes past a crossover to check the rules
    there (its rows are then undetermined, not compared), so the application guard is bypassed, never for training."""
    rules = {name: replace(rule, past_crossover=()) for name, rule in model.rules.items()}
    return bridge_param_groups(model.params, rules, model.shape.ratios, base_lr, base_eps, optimizer=optimizer,
                               graph=model.graph, engine_name=lambda key: key.rsplit("__", 1)[0],
                               base_weight_decay=base_weight_decay, base_betas=base_betas, base_steps=base_steps,
                               moving=lambda value, ratios, what: value, stock=stock)


def loss_fn(logits: list[torch.Tensor], targets: torch.Tensor) -> torch.Tensor:
    (y,) = logits
    if targets.shape != y.shape[:-1]:
        raise ValueError(f"targets shape {tuple(targets.shape)} does not match logits prefix {tuple(y.shape[:-1])}")
    return F.cross_entropy(y.reshape(-1, y.shape[-1]), targets.reshape(-1))
