"""PyTorch frontend: turn an ordinary nn.Module into an engine graph, and apply derived rules.

The model is built at two widths (and a third that checks the readings) and traced with torch.fx. Walking the traces
in lockstep with concrete example inputs, every tensor axis whose size differs between the builds grows with width
(its exponent comes from the size ratio) and every scalar constant that differs (e.g. 1/sqrt(head_dim)) becomes a
fixed width-dependent factor. Each axis has a role (batch, position or feature) tracked through reshapes, transposes
and splits; the engine graph sees only feature axes. Engine parameter names are the torch names, so rules turn into
optimizer param groups and a re-initialisation (`Traced.param_groups`, `Traced.init_`).

Supported: the primitives' traced functions and modules (`Primitive.traced`, `activations.ACTIVATIONS`), the layout,
indexing, slicing, concatenation and broadcast ops around them, and fixed buffers and tables (cos / sin, position
and index tables, fixed maps) read as offsets, scales or gathers; a buffer growing with width is loaded from the module
at each scale (`LOADED_TABLE_ENTRIES`). Dynamo graphs (transformers 5, diffusers) are canonicalised first (hand-written
RMS norms, registry activation formulas, inlined ConvNd calls, addmm, RoPE written out with its tables, masks and
angles built from position indices). Anything else raises an error naming the op.

Depth: a residual stack is a module (its container, "" for the model root) whose block children repeat, with the
depth axis it grows along, e.g. {"h": "depth"}; the container's other children (an embedding, a final norm) are not
blocks. Found by building at depths 1 and 2 (the parameters the deeper build adds are copies of a block,
`repeated_blocks`, paired by executed structure, not attribute names) or declared with ``stacks`` (a container holding
only blocks). The model is traced with one block per stack; residual adds inside a stack become residual ops on its
stream, a map of the stream the block reads it through from there on (post-norm's ``LN(x + f(x))``) continues it
(`_Builder.continue_streams`), and every block's parameters map to the representative block's rules by
block-relative path, so blocks that name their attributes differently are refused. A found stack's graph is also
checked against the deeper build.

Modelling notes: a fixed constant or table added is an offset (O(1) whatever its magnitude); BatchNorm is a norm over
batch x positions per channel (in eval mode a fixed per-channel affine map from the buffers); pools and position
means need a pooled count that does not change between builds; a parameter used directly as an activation (a position
table, a CLS token) is an embedding of the ids indexing it; a parameter with requires_grad=False is frozen
(`Param.trainable`), and a frozen all-zero bias is left out.
"""
from __future__ import annotations

import contextlib
import copy
import enum
import functools
import hashlib
import inspect
import itertools
import math
import numbers
import operator
import os
import pickle
import random
import re
import site
import struct
import sys
import sysconfig
import weakref
from collections import Counter
from dataclasses import dataclass, field, fields, replace
from fractions import Fraction
from types import CellType, CodeType, FunctionType, ModuleType, SimpleNamespace
from typing import Any, Callable, Mapping, NamedTuple, Sequence

import numpy as np
import sympy
import torch
import torch.fx as fx
from torch.utils._python_dispatch import TorchDispatchMode
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.modules.batchnorm import _BatchNorm
from torch.nn.parameter import UninitializedTensorMixin
from torch.nn.utils import parametrize


from . import aten_lowering, certified, shape_guards
from . import torch_ops as ops
from .activations import ACTIVATIONS, member, traced_modules, traced_shifted
from .assumptions import (IN_BATCH_SCORES, LOADED_COMPARISON_SDS, SPREAD_IDS, WINDOW_IDS, Stated, structural_depth,
                          traced_power_law)
from .buffers import BufferFamily
from .checks import Fired, Passed
from .defn import term
from .defn.surface import numeric_args
from .errors import DerivationError, FrontendError
from .read_log import REGISTRIES, Reads, kind_of
from .forward_check import (REMEDY, Fold, Law, Rounded, TracedForward, Unscaled, check, entries, links, qualified,
                            rounds_power_law)
from .exponents import ONE, Envelope, Mono, joint, moved
from .fused_reference import op_roles, operand_role, usable_roles
from .fx_ops import (ACTIVATION_FUNCTIONS, ACTIVATION_METHODS, ARITHMETIC, IDENTITY_METHODS, SUBTRACTIONS, VALUE_FREE,
                     VARYING_READS, Recorded, Written, attribute, call_key, identity_root, node_argument, op_key,
                     overwritten, returns_input, size_read, storages, written_later)
from .fx_rewrites import (CLAMPS, AugmentedProxy, canonical_activations, canonical_addmm, canonical_depth_to_space,
                          canonical_functionals, canonical_maps, einsums_as_matmul, inherit_inserted, inherit_meta,
                          narrows_as_slices, out_of_place_augmented, parameter_matmuls_as_linear,
                          parameter_repeats_as_broadcast, parameter_splits_as_indexing, positional_shapes,
                          slice_writes_as_cat, stacks_as_cat, summed_stacks_promote_nothing)
from .objectives import REDUCTIONS, Objective
from .graph import (DENSE, ONE_HOT, POSITION_INDEX, Count, Dim, Graph, IdMap, Op, Param, Reduction, Tensor,
                    count_value)
from .init_law import InitLaw, base_law, matrices, same_draw_law
from .norm_ball import NormBall
from .param_geometry import contracted
from . import roundoff
from .parameterization import (STEP_FIELDS, Rule, Status, factor_branches, require_branch,
                               require_factor_branch, rule_for, unit_rules)
from .primitives import of, traced_functions
from .primitives.base import MASKED, ZERO, PairCounts, visible_counts
from .primitives.offset import selected_table, slot_rows, table_axes
from .primitives.route import Run
from .primitives.stream import stream_updates
from .primitives.stop_gradient import StopGradient
from .roles import maps_stream
from .sde import B
from .topk_dispatch import EXPERT_CHOICE, NOT_ROUTING, canonical_routes, off_members, routes_experts
from . import setup_runtime
from .setup_plan import Groups, Multipliers, SetAt, setup_plan
from .setup_runtime import APPLIED, is_setup, original_parameter_name, parameters, unique
from .torch_bridge import param_groups

_MULTIPLIERS: dict[str, float] = {}


TRANSPOSED_CONVOLUTION_UNSUPPORTED = (
    "transposed convolution is not supported: its effective input/output tap-count fans need rule-model encoding "
    "and rulecheck differential witnesses")

TRANSPOSED_CONVOLUTION_FUNCTIONS = (F.conv_transpose1d, F.conv_transpose2d, F.conv_transpose3d)

CONVOLUTION_MODULES = (nn.Conv1d, nn.Conv2d, nn.Conv3d)


def _spatial_tuple(value, dimensions: int) -> tuple:
    return (value,) * dimensions if isinstance(value, int) else tuple(value)


def _expression(value) -> str:
    """An FX scalar expression as source text, for messages."""
    if not isinstance(value, fx.Node):
        return str(value)
    if value.op in ("placeholder", "get_attr"):
        return value.name
    args = [_expression(arg) for arg in value.args]
    name = getattr(value.target, "__name__", str(value.target))
    symbol = {"add": "+", "sub": "-", "mul": "*", "floordiv": "//", "mod": "%"}.get(name)
    if symbol and len(args) == 2:
        return f"({args[0]} {symbol} {args[1]})"
    if value.target is getattr:
        return f"{args[0]}.{value.args[1]}"
    if name == "getitem":
        return f"{args[0]}[{args[1]}]"
    if name == "sym_size.int" or value.op == "call_method" and name == "size":
        return f"{args[0]}.shape[{args[1]}]" if len(args) == 2 else f"{args[0]}.size()"
    if value.op == "call_method":
        return f"{args[0]}.{name}({', '.join(args[1:])})"
    return f"{name}({', '.join(args)})"


def multiplier(x: torch.Tensor, name: str) -> torch.Tensor:
    """Mark a multiplier for the engine to derive (identity until `Traced.set_multipliers`). It is one graph node under
    FX tracing, however the caller references it, and under Dynamo export."""
    if isinstance(x, fx.Proxy):
        return x.tracer.create_proxy("call_function", multiplier, (x, name), {})
    return x * float(_MULTIPLIERS.get(name, 1.0))


def set_multiplier_values(values: Mapping[str, float], ratios: Mapping[str, Fraction]) -> None:
    """Set values read by public :func:`multiplier` markers, derived at ``ratios`` (`SetAt`)."""
    _MULTIPLIERS.update({name: SetAt(value, ratios) for name, value in values.items()})


@dataclass
class Axis:
    role: str                  # "batch", "pos" or "feat"
    dim: Dim | None = None     # engine dim for feature axes
    # Execution lineage (`lineage`: RUNTIME, FIXED or UNKNOWN) is not part of structural axis equality (e.g. token and
    # position embeddings align).
    runtime_position: tuple | int | None = field(default=None, compare=False)
    source_extent: tuple | None = field(default=None, compare=False)
    # batch and position axes a reshape flattened into this batch axis, with their sizes (`_Builder.reshape`)
    merged: tuple | None = field(default=None, compare=False)
    # the key positions of pairwise (query, key) scores; None: keys flattened with other positions (no loss role)
    keys: bool | None = field(default=False, compare=False)
    # a size-1 axis the model inserted (None indexing, unsqueeze, a view's literal 1), not a selected or reduced one
    inserted: bool = field(default=False, compare=False)


def position_axis(n, value: "Value") -> Axis:
    """The innermost position axis of a value."""
    axis = next((axis for axis in reversed(value.axes) if axis.role == "pos"), None)
    if axis is None:
        raise FrontendError(f"{n.name}: attention operand has no position axis")
    return axis


def canonical_extent(extent):
    """An extent expression with sums and products flattened, integer literals folded, a sum's equal terms combined
    (those cancelling dropped: a crop to a literal stop is that literal) and operands in a fixed order."""
    if not isinstance(extent, tuple) or extent[0] == "input":
        return extent
    kind, *operands = extent
    operands = [canonical_extent(operand) for operand in operands]
    if kind not in ("add", "mul"):
        return (kind, *operands)
    operands = [part for operand in operands
                for part in (operand[1:] if isinstance(operand, tuple) and operand[0] == kind else [operand])]
    literals = [operand for operand in operands if isinstance(operand, int)]
    rest = [operand for operand in operands if not isinstance(operand, int)]
    if kind == "add":
        rest = _combined_terms(rest)
    folded = sum(literals) if kind == "add" else math.prod(literals)
    if folded != (0 if kind == "add" else 1) or not rest:
        rest.append(folded)
    return rest[0] if len(rest) == 1 else (kind, *sorted(rest, key=repr))


def _combined_terms(terms: list) -> list:
    """A sum's canonical non-literal terms with equal ones combined: each a term times its integer coefficient."""
    coefficients = {}
    for term in terms:
        factors = term[1:] if isinstance(term, tuple) and term[0] == "mul" else (term,)
        base = tuple(factor for factor in factors if not isinstance(factor, int))
        coefficient = math.prod(factor for factor in factors if isinstance(factor, int))
        found = coefficients.setdefault(repr(base), [base, 0])
        found[1] += coefficient
    return [base[0] if len(base) == 1 and coefficient == 1 else canonical_extent(("mul", *base, coefficient))
            for base, coefficient in coefficients.values() if coefficient]


RUNTIME, FIXED, UNKNOWN = "runtime", "fixed", "unknown"


def lineage(extent) -> str:
    """An extent lineage's kind: RUNTIME (an expression reading a model input's extent), FIXED (literals alone, or
    runtime terms that cancel, `canonical_extent`; recorded only from a source proving it fixed: a literal or fixed
    index, a fixed table, a parameter, fixed parts) or UNKNOWN (None: no lineage, so possibly runtime)."""
    def reads(e) -> bool:
        if isinstance(e, tuple) and e[0] != "input":
            return any(reads(operand) for operand in e[1:])
        return e is not None and not isinstance(e, (int, float))
    return UNKNOWN if extent is None else RUNTIME if reads(canonical_extent(extent)) else FIXED


def fixed_extent(axis: "Axis") -> bool:
    """Whether a position axis's extent is positively fixed: a FIXED lineage, or a size-1 axis the model inserted."""
    return axis.inserted or lineage(axis.runtime_position) == FIXED


def padded_extent(source, before, after):
    """The extent of ``source`` padded by runtime amounts: the slice it keeps where it only crops to literal bounds (a
    stop computed from the extent, ``x[..., :6]``), else the sum."""
    stop = canonical_extent(("add", source, after))
    if isinstance(before, int) and before <= 0 and isinstance(stop, int):
        return ("slice", source, -before, stop, None)
    return ("add", source, before, after)


def checked_key_count(n, query_axis: Axis, key_axis: Axis, query_sizes, key_sizes, same_inputs: bool | None):
    """The key positions' count expression when it differs from the queries' (cross-attention, appended positions),
    else None. Keys of UNKNOWN lineage are counted only as the queries, themselves UNKNOWN, at equal traced extents
    and, where the query and key tensors are at hand (``same_inputs`` not None), computed from the same model inputs:
    equal traced extents alone do not make them the queries' (an encoder-decoder traced with source length = target
    length). None: scores whose keys their contraction checked."""
    key, query = canonical_extent(key_axis.runtime_position), canonical_extent(query_axis.runtime_position)
    if lineage(key) == UNKNOWN and (lineage(query) != UNKNOWN or query_sizes != key_sizes or same_inputs is False):
        raise FrontendError(f"{n.name}: attention keys (extents {key_sizes}) have no extent lineage to count them "
                            f"from beside queries of {lineage(query)} extent (extents {query_sizes})"
                            + (", computed from other model inputs (no size source makes them the queries')"
                               if same_inputs is False else ""))
    return None if key == query else key


@dataclass
class Value:
    """What a traced tensor is to the engine: its graph tensor and the role of each torch axis."""
    tensor: Tensor | None      # None for integer token/position ids (not yet embedded)
    axes: list[Axis]
    # "float", "ids", "const" (a fixed buffer), "param" (a parameter used directly), "feature_map" (computed
    # from integer inputs and fixed tables only, `_Builder.feature_input`) or "gathered" (a parameter's entries copied
    # to fixed places, `_Builder.gathered_lookup`)
    kind: str = "float"
    param: str | None = None   # parameter name, for kinds "param" and "gathered"
    encoding: str = ONE_HOT  # for kind "ids": what an embedding of them reads ("position_index": torch.arange)
    parameter_map: ParameterMap | None = None
    detached: bool = False
    physical_axes: list[str] | None = None  # recorded executor order
    storage_axes: tuple[str, ...] | None = None
    # kind "const" read by runtime-extent selectors: (fixed source node, steps `offset.selected_table` replays)
    selection: tuple[str, tuple] | None = None
    reads: tuple[Callable, ...] = ()   # for kind "gathered": per build, the parameter's value -> this tensor
    # for kind "ids": (the unrolled ids' node, ((shifts, dims), ...)): read only by a lookup, rolled after it
    rolled: tuple[str, tuple] | None = None
    # for kind "ids" computed from token ids (`_Builder.window_ids`), or a feature map of them: the (token ids' FX node,
    # d) pairs whose token at position i - d each entry at position i reads; None: the token ids themselves (ids), none
    window: frozenset[tuple[str, int]] | None = None
    # kind "objective" (a mean or sum over every axis, the batch's included): the reductions it folds into the loss
    # boundary, this value's tensor (`_Builder.objective_reduction`)
    objective: Objective | None = None

    def __post_init__(self):
        if self.storage_axes is None and self.tensor is not None:
            self.storage_axes = (tuple(self.physical_axes) if self.physical_axes is not None else
                                 tuple(role for kind in ("batch", "pos", "feat")
                                       for role in self.part_roles() if role == kind))

    def part_roles(self) -> tuple[str, ...]:
        """The axes' roles, a flattened axis's as its parts' (how it is stored)."""
        return tuple(part.role for axis in self.axes
                     for part in ([p for p, _ in axis.merged] if axis.merged else [axis]))

    def loss_roles(self) -> tuple[str, ...] | None:
        """The roles of the torch axes as a loss reads them: pairwise scores' key axis is "key" (its loss positions
        are the queries); None for pairwise scores in a recorded executor order (the key axis is not located there) or
        with the keys flattened into other positions."""
        if any(axis.keys is None for axis in self.axes):
            return None
        if self.physical_axes is None:
            return tuple("key" if axis.keys else axis.role for axis in self.axes)
        return None if any(axis.keys for axis in self.axes) else tuple(self.physical_axes)


@dataclass(frozen=True)
class ParameterMap:
    value: float
    derivative: float
    apply: Callable[[torch.Tensor], torch.Tensor] = field(repr=False, compare=False)
    source_shape: tuple[int, ...] = ()
    value_changing: bool = field(default=False, repr=False)
    storage_shape: tuple[Dim | int, ...] = field(default=(), repr=False)
    axes: tuple[int | None, ...] = field(default=(), repr=False)
    sign: int | None = None      # of every mapped value at every parameter value: +1 (>= 0), -1 (<= 0) (`_map_sign`)

    def __deepcopy__(self, memo):
        # immutable, and ``apply`` reads the trace (its fx nodes, whose export metadata holds fake tensors): shared
        return self


def _identity(value):
    return value


def _one_copy(axes: tuple[int, ...], value):
    """``value`` cut to its first entry along each of ``axes``."""
    for axis in axes:
        value = value.narrow(axis, 0, 1)
    return value


@dataclass(frozen=True)
class _Composed:
    """``outer`` after ``inner``: a parameter map's step, a value (so a traced graph pickles)."""
    inner: Callable
    outer: Callable

    def __call__(self, value):
        return self.outer(self.inner(value))


def _evaluate(expression, shape):
    """A selector bound (`_selected`) at the executed ``shape``."""
    if expression is None or isinstance(expression, int):
        return expression
    if expression[0] == "extent":
        return shape[expression[1]]
    operation = {"add": operator.add, "sub": operator.sub, "mul": operator.mul,
                 "floordiv": operator.floordiv, "mod": operator.mod}[expression[0]]
    return operation(_evaluate(expression[1], shape), _evaluate(expression[2], shape))


def _selected(spec, value):
    """``value`` indexed by a selector spec, its bounds read at its own shape."""
    index = []
    for item in spec:
        if item[0] == "newaxis":
            index.append(None)
        elif item[0] == "index":
            index.append(_evaluate(item[1], value.shape))
        else:
            index.append(slice(*(_evaluate(bound, value.shape) for bound in item[1:])))
    return value[tuple(index)]


def _reshaped(spec, value):
    """``value`` reshaped to a spec of its own axes' extents and constants."""
    return value.reshape(tuple(value.shape[index] if kind == "axis" else index for kind, index in spec))


CONSTANT_PARAMETER_MAP = Stated(
    "regular map of a constant parameter",
    "a value-changing elementwise map f of one parameter is represented by that parameter when its initial value is a "
    "fixed O(1) constant (`Graph.fixed_inits`: init held at one, steps O(1)), its gauge multiplier is one, and f and "
    "f' are finite and nonzero there; consequently its forward, chain-rule and step exponents are unchanged")
BOUNDED_PARAMETER_MAP = Stated(
    "regular map of a bounded parameter",
    "a value-changing elementwise map f of one parameter whose initial entries are not all equal (e.g. A_log = log "
    "U(1, 16)) is represented by that parameter as for a constant one (`Graph.fixed_inits`: init scale O(1), steps "
    "O(1), gauge multiplier one): its initial entries are taken to follow one O(1) law at every size (the init plan "
    "keeps or redraws them at the base build's scale), and f and f' (exact, by autograd) are finite and nonzero at "
    "each traced entry, f' bounded away from zero (checked; in training: `REGULAR_MAP_IN_TRAINING`); so f(w) and f'(w)"
    " are O(1) per entry and its forward, chain-rule and step exponents are unchanged. Per-entry constants read the "
    "map at one representative entry (an approximation)")
REGULAR_MAP_IN_TRAINING = Stated(
    "regular map in training",
    "a value map of a parameter with spread initial entries keeps f and f' finite and bounded away from zero, uniformly "
    "in the size, at every value the parameter takes in training: checked only at the traced initial entries "
    "(`BOUNDED_PARAMETER_MAP`), so the map's O(1) reading at every step rests on it")

# what traces to each activation (`activations.ACTIVATIONS`)
ACTIVATION_MODULES = traced_modules()
SHIFTED_FUNCTIONS, SHIFTED_METHODS = traced_shifted()      # e.g. cos(x) = sin(x + pi/2)
SHAPE_ONLY = {"expand", "view", "reshape", "repeat", "zeros", "ones"}     # scalar arguments set only the shape
FACTORIES = {torch.ones, torch.zeros, torch.full}     # a fixed table of the given shape
COPIES = {"expand", "expand_as", "broadcast_to", "repeat", "tile", "repeat_interleave"}  # sizes: `copy_extents`
BROADCASTS = {"expand", "expand_as", "broadcast_to"}     # the copies that only broadcast their source
DYNAMO_EXTENTS = "tensor_engine_dynamo_extents"     # an input node's ``meta`` key: `_dynamo_extents`
EXPORT_CONSTANT = "_tensor_engine_export_constant_"   # a Dynamo graph's tensor constant, as a module buffer
EXPONENT_DENOMINATOR = 16     # `exponents` reads the nearest rational exponent with at most this denominator
INDEX_READS = {"getitem", "__getitem__", "index_select", "take", "gather"}      # ops reading their first argument at indices
# elementwise integer ops computing new ids from token ids and fixed integers (`_Builder.window_ids`): a hash
ID_ARITHMETIC = {"add", "iadd", *SUBTRACTIONS, "mul", "imul", "neg", "mod", "remainder", "fmod", "floordiv",
                 "floor_divide", "xor", "bitwise_xor", "and_", "bitwise_and", "or_", "bitwise_or", "lshift", "rshift",
                 "bitwise_left_shift", "bitwise_right_shift"}
# views and selections of a runtime-selected fixed table, replayed by its executor (`_Builder.select_table`)
TABLE_VIEWS = {"getitem", "reshape", "view", "flatten", "unsqueeze", "expand"}
SELECTOR_OPERATIONS = {operator.add: "add", operator.sub: "sub", operator.mul: "mul", operator.floordiv: "floordiv",
                      operator.mod: "mod"}
SELECTOR_CLASS = ("an integer expression of runtime position extents (+, -, negation, *, and floor division or "
                  "remainder by a positive constant)")
# ops that shift or view position indices, keeping them indices (`_Builder.call_function`)
POSITION_VIEWS = {"add", "iadd", *SUBTRACTIONS, "getitem", "unsqueeze", "expand", "repeat", "view", "reshape",
                  *IDENTITY_METHODS}
# the `op_key`s of random draws; those read as data inputs (`_Builder.random_draw`), the rest refused
RANDOM_DRAWS = {"rand", "rand_like", "randn", "randn_like", "randint", "randint_like", "randperm", "normal",
                "multinomial", "bernoulli", "bernoulli_", "uniform_", "normal_", "random_", "exponential_"}
STANDARD_NORMAL_DRAWS = {"randn", "randn_like", "normal_"}
UNIFORM_DRAWS = {"rand", "rand_like"}
DATA_DRAWS = STANDARD_NORMAL_DRAWS | UNIFORM_DRAWS
INDEX_WRITES = {"index_add", "index_add_", "index_copy", "index_copy_", "scatter", "scatter_", "scatter_add",
                "scatter_add_", "scatter_reduce", "scatter_reduce_", "index_put", "index_put_"}
HAND_WRITTEN_MASK = ("a dropout mask traces as nn.Dropout, F.dropout, timm's drop_path / DropPath, torchvision's "
                     "stochastic_depth / StochasticDepth or tensor_engine.primitives.dropout.drop_path")
SORTS = {"sort", "argsort"}     # data-dependent permutations (`_Builder.selection_refusal`)
RELABELS = {"where", "masked_fill", *CLAMPS}    # an integer result replacing ids at chosen entries (`_Builder.relabel`)
# library losses: the module returns its prediction and the trace declares the loss (`objectives.Objective`)
LOSS_FUNCTIONS = {F.cross_entropy: "CROSS_ENTROPY", F.mse_loss: "MSE"}
MASK_HINT = ("for normalized attention use F.scaled_dot_product_attention with is_causal=True or a fixed causal "
             "or causal-window attn_mask (True means visible)")
FEATURE_MAP_USE = ("a feature map of integer or per-sample scalar inputs (e.g. a sinusoidal timestep embedding) enters "
                   "the network only through a linear map")
EMBEDDED_FEATURE_MAP = ("a reshape or arithmetic left these integer ids out of the canonical (batch, position) layout "
                        "an embedding reads")
GATHERED_USE = ("a parameter table read at a fixed index table (e.g. relative-position buckets) enters the network "
                "only added to attention scores, as a learned score bias")
GATHERED_MAP = ("an op on a parameter table read at a fixed index table must copy its entries or fill fixed values "
                "(a layout change, a mask fill)")
# a learned linear map over positions (MLP-Mixer's token mixing) would need its own primitive: positions are implicit
TOKEN_MIXING = ("{} (a learned map over positions, e.g. MLP-Mixer token mixing) needs a primitive the engine does "
                "not have")
# a fixed map over the batch axis (a gather, a segment sum, a fixed adjacency) makes one example read another's entries
BATCH_COUPLING = ("{} along the batch axis couples the examples, which a batch axis declares independent (e.g. a "
                  "graph's nodes declared as the batch); declare the coupled axis as positions: layout 'TF' for one "
                  "graph, "
                  "'BTF' for a batch of graphs sharing the index table")
SEGMENT_SUMS = {"index_add", "index_add_", "scatter_add", "scatter_add_"}     # a fixed table's transposed gather
ZERO_FACTORIES = {"zeros", "zeros_like", "new_zeros"}                         # the base a segment sum accumulates into
LAYOUT_ROLES = {"B": "batch", "F": "feat", "C": "feat", **dict.fromkeys("THWSD", "pos")}   # input layout letters
_LAYOUT_LETTERS = ", ".join(f"{'/'.join(letter for letter, r in LAYOUT_ROLES.items() if r == role)} ({role})"
                            for role in dict.fromkeys(LAYOUT_ROLES.values()))
POOL_MODULES = (nn.AdaptiveAvgPool2d, nn.AvgPool2d, nn.MaxPool2d, nn.AdaptiveMaxPool2d)
POOL_FUNCTIONS = (F.avg_pool2d, F.max_pool2d, F.adaptive_avg_pool2d, F.adaptive_max_pool2d)


# The ops the frontend lowers on a physical (executor-order) layout (`_Builder.handles_layout`), besides any function a
# primitive traces (`_leaf_functions`), a pad and an interpolate: by traced function or method name, by callable and by
# `op_key`. Entrywise ops, arithmetic, feature splits, gathers and score masks act on entries wherever the layout puts
# them; two operands stored in different orders are executed in one by `_Builder.materialize_virtual_broadcast`.
LAYOUT_NAMES = frozenset({
    "reshape", "view", "flatten", "unsqueeze", "mean", "sum", "amax", "getitem", "softmax", "permute", "transpose",
    "movedim", "size", "sym_size.int", "getattr", "get_attribute", "t", "unfold", "matmul", "expand", "repeat",
    "repeat_interleave", "roll", "cumsum", "cumprod", *VALUE_FREE, "chunk", "split", "tensor_split", "unbind", "cos",
    "neg", "clone", "detach", "pow", "square", "rsqrt", "log", "index_select", "masked_fill", "where", "unflatten"})
LAYOUT_TARGETS = (*POOL_FUNCTIONS, F.group_norm, F.scaled_dot_product_attention, torch.cat)
LAYOUT_KEYS = frozenset({*ARITHMETIC, *SEGMENT_SUMS})
TRAILING_FEATURE_TARGETS = (F.layer_norm, F.rms_norm, F.normalize, F.linear, torch.lerp)     # need features last

# methods whose other arguments give only a dtype, device or shape
FIRST_ARGUMENT_VALUES = {*IDENTITY_METHODS, "expand_as", "view_as", "reshape_as"}
SCORE_CONTRACTIONS = {"matmul", "bmm", "einsum", "baddbmm"}


def _recorded_call(node, record, operands, *xs):
    """fx ``node``'s call on ``record``'s values, tensor ``operands`` replaced by ``xs``."""
    env = dict(zip(operands, xs))
    args, kwargs = fx.map_arg((node.args, node.kwargs), lambda m: env.get(m, record[m.name]))
    if node.op == "call_method":
        return getattr(args[0], node.target)(*args[1:], **kwargs)
    return node.target(*args, **kwargs)


class _Draws(TorchDispatchMode):
    """Whether any op run under it draws from a random generator."""
    drew = False

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.drew |= torch.Tag.nondeterministic_seeded in func.tags
        return func(*args, **(kwargs or {}))


def _replay(gm: fx.GraphModule, nodes: set, outs: list, record, given: Mapping, drew: set | None = None):
    """The values of ``outs`` recomputed from ``nodes`` (their ancestors, by name) in graph order, on a clone of ``gm``,
    the nodes named in ``given`` taking its values and the others that are not computed (inputs, fixed attributes)
    clones of ``record``'s (a non-tensor attribute, e.g. a configuration object, as recorded, so that it compares
    equal), the global RNG left as it was. ``drew`` collects the names of the nodes that draw random numbers."""
    if any(n.op == "call_module" for n in nodes):
        gm = copy.deepcopy(gm)
    interpreter, names, values = fx.Interpreter(gm), {n.name for n in nodes}, {}

    def cloned(value):
        return value.detach().clone() if isinstance(value, torch.Tensor) else copy.deepcopy(value)

    with torch.no_grad(), torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
        for n in gm.graph.nodes:
            if n.name in given:
                value = given[n.name]
            elif n.name not in names:
                continue
            elif n.op == "placeholder":
                value = cloned(record[n.name])
            elif n.op == "get_attr":
                value = cloned(record[n.name]) if isinstance(record[n.name], torch.Tensor) else record[n.name]
            else:
                with _Draws() as draws:
                    value = interpreter.run_node(n)
                if draws.drew and drew is not None:
                    drew.add(n.name)
            interpreter.env[n] = values[n.name] = value
    return [values[out.name] for out in outs]


def _resized(x, axes: dict[int, int]):
    """Tensor ``x`` with each axis ``k`` of ``axes`` cut to or extended (by copies of its own entries) to
    ``axes[k]`` entries."""
    for k, extent in axes.items():
        x = x.index_select(k, torch.arange(extent) % x.shape[k])
    return x


def _replayed_equal(value, recorded, resize: str | None) -> bool:
    """Whether replayed ``value`` is ``recorded`` (NaN equal to NaN): a tensor of its rank, dtype and (``resize``
    None) shape; ``resize="repeat"``: equal to ``recorded`` with each axis whose length differs resized to
    ``value``'s (`_resized`: entries repeated in turn); ``"prefix"``: on the index range both cover. Anything else
    exactly, elementwise through tuples and lists."""
    if isinstance(recorded, torch.Tensor):
        if not isinstance(value, torch.Tensor) or value.dtype != recorded.dtype or value.dim() != recorded.dim():
            return False
        axes = {j: v for j, (v, r) in enumerate(zip(value.shape, recorded.shape)) if v != r}
        if resize == "repeat":
            if not all(recorded.shape[j] for j in axes):
                return False
            recorded = _resized(recorded, axes)
        elif resize == "prefix":
            common = tuple(slice(0, min(a, b)) for a, b in zip(value.shape, recorded.shape))
            value, recorded = value[common], recorded[common]
        elif axes:
            return False
        return bool(((value == recorded) | (value != value) & (recorded != recorded)).all())
    if isinstance(recorded, (tuple, list)):
        return isinstance(value, (tuple, list)) and len(value) == len(recorded) and all(
            _replayed_equal(v, r, resize) for v, r in zip(value, recorded))
    return type(value) is type(recorded) and value == recorded


def _certificate_inputs(n) -> list:
    """`_value_inputs` for `_Builder.extent_free`: a value-free factory (`VALUE_FREE`) reads no values of the tensor it
    takes its shape from, but does read its other arguments' (``new_full``'s fill value)."""
    if op_key(n) in VALUE_FREE and not size_read(n):
        source = n.args[0] if n.args else n.kwargs.get("input")
        return [m for m in n.all_input_nodes if m is not source]
    return _value_inputs(n)


def _unsupported(op, node) -> str:
    """An op's readable name at its node, with the traced-through module it came from (fx `nn_module_stack`)."""
    name = op if isinstance(op, str) else getattr(op, "__qualname__", None) or getattr(op, "__name__", None) or str(op)
    stack = list((node.meta.get("nn_module_stack") or {}).values())
    where = ""
    if stack:
        path, kind = stack[-1]
        where = f" in module {path} ({kind.__name__ if isinstance(kind, type) else kind})"
    return f"{name} at {node.name}{where}"


def _value_inputs(n) -> list:
    """The inputs whose values reach ``n`` (shape and metadata reads and value-free factories pass none, dtype casts
    and ``*_as`` methods only their first argument's)."""
    called = op_key(n)
    if size_read(n) or called in VALUE_FREE:
        return []
    if n.op == "call_method" and called in FIRST_ARGUMENT_VALUES:
        return [n.args[0]]
    return n.all_input_nodes


def _multiplied(contraction) -> list:
    """The operands a score contraction multiplies (baddbmm's added term is not one)."""
    if op_key(contraction) == "baddbmm":
        return [node_argument(contraction, "batch1", 1), node_argument(contraction, "batch2", 2)]
    return contraction.all_input_nodes


def _ancestors(nodes, through=lambda n: True, inputs=lambda n: n.all_input_nodes) -> set:
    """``nodes`` and every node they are computed from (along ``inputs``), walking only nodes ``through`` accepts."""
    seen, stack = set(), list(nodes)
    while stack:
        n = stack.pop()
        if n not in seen and through(n):
            seen.add(n)
            stack.extend(inputs(n))
    return seen


def trailing_copies(axes, k: int) -> bool:
    """Whether a size-1 axis ``k`` copied to more entries is unambiguously a feature axis of copies: a position axis
    precedes it and only feature axes follow it."""
    return any(a.role == "pos" for a in axes[:k]) and all(a.role == "feat" for a in axes[k + 1:])


def _mask_positions(name: str, mask, extents: tuple[int, ...]) -> list[int]:
    """The positions a boolean mask keeps, refused unless its length is the position axis's extent in every build."""
    if set(extents) != {len(mask)}:
        raise FrontendError(f"{name}: a boolean position mask of length {len(mask)} on a position axis of extent "
                            f"{sorted(set(extents))} across builds (torch requires the extent, fixed)")
    return [k for k, keep in enumerate(mask) if keep]


def _index_items(index, rank: int) -> list:
    """A getitem index as a list of items, an Ellipsis expanded to the whole axes it stands for."""
    items = list(index) if isinstance(index, tuple) else [index]
    k = next((k for k, item in enumerate(items) if item is Ellipsis), None)
    if k is not None:
        items[k:k + 1] = [slice(None)] * (rank - sum(item is not None and item is not Ellipsis for item in items))
    return items


def _chain(node, accepts) -> tuple[Any, list]:
    """``node`` read back along first arguments through the nodes ``accepts`` takes: the first node it does not, and
    the nodes passed (outermost first)."""
    links = []
    while isinstance(node, fx.Node) and accepts(node):
        links.append(node)
        node = node.args[0]
    return node, links


def _runtime_sources(values, own: set) -> list[str]:
    """The runtime inputs whose values reach ``values`` other than through the ``own`` nodes."""
    return sorted(n.name for n in _ancestors(values, lambda n: n not in own, _value_inputs) if n.op == "placeholder")


def _score_path(softmax_input, layers: set) -> tuple[list, list]:
    """The ops between a softmax's input and the score contractions it is computed from (any op but a
    parameterised module, ``layers``), and those contractions; both empty if the softmax reads no contraction (it is
    not attention)."""
    reaches, stack = {}, [softmax_input]
    while stack:
        n = stack[-1]
        if n in reaches:
            stack.pop()
            continue
        if op_key(n) in SCORE_CONTRACTIONS:
            reaches[n] = True
        elif n in layers:
            reaches[n] = False
        elif pending := [i for i in _value_inputs(n) if i not in reaches]:
            stack.extend(pending)
            continue
        else:
            reaches[n] = any(reaches[i] for i in _value_inputs(n))
        stack.pop()
    path = [n for n, on in reaches.items() if on and op_key(n) not in SCORE_CONTRACTIONS]
    return path, [n for n, on in reaches.items() if on and op_key(n) in SCORE_CONTRACTIONS]


def runtime_mask_reason(inputs) -> str:
    """Why an attention mask or score bias computed from the runtime ``inputs`` rejects."""
    return (f"an attention mask or score bias whose values depend on the runtime input{'s' * (len(inputs) > 1)} "
            f"{', '.join(map(repr, inputs))} cannot be shown the same for every sequence: it needs a stated law of "
            "its per-sequence visible keys or bias (their distribution sets the init-time attention moments and the "
            "unit-scaling, first-step and limit constants) and a runtime mask mode to execute it")


def _is_pad_target(target) -> bool:
    return target in (F.pad, torch._C._nn.pad)


def _is_interpolate_target(target) -> bool:
    return target is F.interpolate


def _validate_gqa_heads(name: str, query: int, key: int, value: int) -> None:
    if key != value:
        raise FrontendError(f"{name}: scaled_dot_product_attention enable_gqa requires equal key and value head "
                            f"counts, got {key} and {value}")
    if key <= 0 or query % key:
        raise FrontendError(f"{name}: scaled_dot_product_attention enable_gqa requires query heads divisible by "
                            f"key/value heads, got {query} and {key}")


class _Recorder(fx.Interpreter):
    """Runs a module keeping every node's output, its in-place writes (``meta["writes"]``, `fx_ops.overwritten`) and
    the tables a ``max_norm`` lookup renormalises (restored by `restore`)."""

    def __init__(self, gm):
        super().__init__(gm)
        self.values: dict[str, Any] = {}
        self.held: set = set()      # the storages of the values so far
        self.tables: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def renormalised_table(self, n) -> torch.Tensor | None:
        """The table node ``n``'s lookup with ``max_norm`` renormalises in place (None: no such lookup)."""
        if n.op == "call_module":
            module = self.module.get_submodule(n.target)
            lookup = isinstance(module, nn.Embedding)
            return module.weight if lookup and module.max_norm is not None else None
        if n.op == "call_function" and n.target in (F.embedding, F.embedding_bag):
            args, kwargs = self.fetch_args_kwargs_from_env(n)
            arguments = inspect.signature(n.target).bind(*args, **kwargs).arguments
            return arguments["weight"] if arguments.get("max_norm") is not None else None
        return None

    def restore(self) -> None:
        for table, saved in self.tables.values():
            table.data.copy_(saved)       # .data: no version bump, so views recorded during the run stay usable

    def run_node(self, n):
        table = self.renormalised_table(n)
        if table is not None and id(table) not in self.tables:
            self.tables[id(table)] = (table, table.detach().clone())
        if n.target is F.scaled_dot_product_attention:
            args, kwargs = self.fetch_args_kwargs_from_env(n)
            enable_gqa = kwargs.get("enable_gqa", args[7] if len(args) > 7 else False)
            if enable_gqa:
                _validate_gqa_heads(n.name, *(value.shape[-3] for value in args[:3]))
        written = Written()
        try:
            with written:
                out = super().run_node(n)
        except RuntimeError as exc:
            target = getattr(n.target, "__name__", str(n.target))
            raise FrontendError(f"{n.name}: operation {target} failed: {exc}") from exc
        modelled = set() if table is None else storages(table)        # the lookup's renormalisation is a NormBall
        n.meta["writes"] = frozenset(written.storages & (self.held - modelled))
        self.held |= storages(out)
        self.values[n.name] = out
        return out


IN_PLACE_REMEDY = ("the traced graph's edges carry no in-place write (e.g. m[6:] = 1 on a position-sized table would "
                   "act only past the traced extent), so write it out of place (torch.where, masked_fill, cat)")
CAP_KEEPING = {"cat", "neg", "flatten", "squeeze", "transpose", "permute", *TABLE_VIEWS, *IDENTITY_METHODS}


def _view_of(node, leaf) -> bool:
    """Whether fx ``node`` is a ``leaf`` node or a view, cast, sign flip or join of such nodes."""
    if not isinstance(node, fx.Node):
        return False
    if leaf(node):
        return True
    if op_key(node) not in CAP_KEEPING or not node.args:
        return False
    first = node.args[0]
    return all(_view_of(m, leaf) for m in first) if isinstance(first, (list, tuple)) else _view_of(first, leaf)


def _activation_names(m, modules: dict) -> list[str]:
    """The registry activations fx node ``m`` may execute (a shifted one's; any options), none for another op."""
    if m.op == "call_module":
        return list(ACTIVATION_MODULES.get(kind_of(modules[m.target]), {}).values())
    if m.op == "call_function":
        shifted = SHIFTED_FUNCTIONS.get(m.target)
        return [shifted.activation] if shifted else list(ACTIVATION_FUNCTIONS.get(m.target, {}).values())
    if m.op == "call_method":
        name = getattr(SHIFTED_METHODS.get(m.target), "activation", ACTIVATION_METHODS.get(m.target))
        return [name] if name else []
    return []


def _capped_node(node, modules: dict) -> bool:
    """Whether every entry of fx ``node``'s value lies in a fixed range at every size, from its last ops: an activation
    with a cap (`Activation.magnitude`; a shifted one's), or a view, cast, sign flip or join of such values."""
    def leaf(m):
        names = _activation_names(m, modules)
        return bool(names) and all((c := ACTIVATIONS[name].magnitude) is not None and c[2] is not None
                                   for name in names)
    return _view_of(node, leaf)


def _map_sign(node, modules: dict, previous: int | None) -> int | None:
    """The sign at every parameter value (+1: >= 0, -1: <= 0, None: not derived) of a parameter map after its step
    ``node``, the map before it of sign ``previous``: a nonnegative activation (exp) is +1 whatever its input, a
    negation flips the sign, a product or quotient with a nonzero number keeps or flips it."""
    names = _activation_names(node, modules)
    if names and all(ACTIVATIONS[name].nonnegative for name in names):
        return 1
    if previous is None or node.kwargs:
        return None
    if op_key(node) == "neg":
        return -previous
    scalars = [a for a in node.args if not isinstance(a, fx.Node)]
    if op_key(node) in ("mul", "truediv", "div") and len(node.args) == 2 and len(scalars) == 1 \
            and isinstance(scalars[0], numbers.Real) and scalars[0] != 0:
        return previous if scalars[0] > 0 else -previous
    return None


def _placeholder_view(node) -> bool:
    """Whether fx ``node``'s value is the caller's data itself: a view, cast, sign flip or join of placeholders only."""
    return _view_of(node, lambda m: m.op == "placeholder")


def _storage_blocks(extents: Sequence[int], stored: Sequence[int]) -> list[tuple[list[int], list[int]]] | None:
    """Consecutive blocks ``(extent indices, stored dim indices)`` of equal entry counts, size-1 dims left out (None:
    the two do not factor into common blocks): ``(8, 3, 9)`` against ``(8, 3, 3, 3)`` gives ``([0], [0]), ([1], [1]),
    ([2], [2, 3])``."""
    left = [(i, size) for i, size in enumerate(extents) if size != 1]
    right = [(j, size) for j, size in enumerate(stored) if size != 1]
    blocks, a, b = [], 0, 0
    while a < len(left) and b < len(right):
        owners, dims = [left[a][0]], [right[b][0]]
        count, entries = left[a][1], right[b][1]
        a, b = a + 1, b + 1
        while count != entries:
            if count < entries and a < len(left):
                owners.append(left[a][0])
                count *= left[a][1]
                a += 1
            elif count > entries and b < len(right):
                dims.append(right[b][0])
                entries *= right[b][1]
                b += 1
            else:
                return None
        blocks.append((owners, dims))
    return blocks if a == len(left) and b == len(right) else None


def _singleton_placements(blocks, extents: Sequence[int], stored: Sequence[int], dims) -> list[list]:
    """``blocks`` (`_storage_blocks`) with each scaling extent of base size 1 placed where it may be stored: inside
    the block around it, in the block before or after it, or as its own size-1 stored dim between them."""
    choices = []
    for i, extent in enumerate(dims):
        if extents[i] != 1 or not (isinstance(extent, Dim) and extent.size.axes):
            continue
        around = [k for k, (owners, _) in enumerate(blocks) if min(owners) < i < max(owners)]
        before = [k for k, (owners, _) in enumerate(blocks) if max(owners) < i][-1:]
        after = [k for k, (owners, _) in enumerate(blocks) if min(owners) > i][:1]
        low = max(blocks[before[0]][1]) if before else -1
        high = min(blocks[after[0]][1]) if after else len(stored)
        own = [("dim", j) for j in range(low + 1, high) if stored[j] == 1]
        choices.append([(i, place) for place in (around and [("block", around[0])]
                                                 or [("block", k) for k in before + after] + own)])
    placements = []
    for combo in itertools.product(*choices):
        own = [place[1] for _, place in combo if place[0] == "dim"]
        if len(own) != len(set(own)):
            continue
        placed = [(list(owners), list(dims_)) for owners, dims_ in blocks]
        for i, (kind, where) in combo:
            if kind == "block":
                placed[where][0].append(i)
            else:
                placed.append(([i], [where]))
        placements.append(placed)
    return placements


@dataclass
class Traced:
    """What `trace` returns: the engine graph of a torch model, its traced bases and the bridge that applies rules to
    a model built at a target scale (`init_`, `apply_multipliers`, `param_groups`, checked by `check_forward`)."""
    graph: Graph
    bases: dict[str, float]                  # base value of each width-like axis
    # name -> ("const", value) | ("normal", std) | ("rescaled", rms) (`init_law.base_law`)
    base_init: dict[str, tuple[str, float]] = field(default_factory=dict)
    multiplier_names: list[str] = field(default_factory=list)
    free_modules: list[str] = field(default_factory=list)
    aliases: dict[str, str] = field(default_factory=dict)   # torch name of a tied parameter -> engine name
    stacks: dict[str, str] = field(default_factory=dict)    # stack container -> depth axis
    # stack container -> the names on it that are not blocks: other children, its own parameters and buffers
    stack_outside: dict[str, frozenset[str]] = field(default_factory=dict)
    stack_members: dict[str, tuple[str, ...]] = field(default_factory=dict)  # container -> blocks in execution order
    stack_blocks: dict[str, str] = field(default_factory=dict)   # stack container -> the traced block's name
    # stack container -> where a deeper build's blocks carry its stream in the canonical graph (`stream_positions`)
    stream_carried: dict[str, tuple] = field(default_factory=dict)
    transposed: set[str] = field(default_factory=set)       # stored as (fan-in, fan-out), e.g. nn.Embedding
    base_sizes: dict[str, int] = field(default_factory=dict)   # dim name -> its size in the base build
    # dim name -> the open interval its unrounded base size lies in, read from its rounded size at every build
    base_bounds: dict[str, tuple[float, float]] = field(default_factory=dict)
    tensor_nodes: dict[str, str] = field(default_factory=dict)  # engine tensor -> base-build FX node
    layout_nodes: dict[str, str] = field(default_factory=dict)  # engine tensor holding a node's entries -> that node
    unobservable: dict[tuple[str, str], str] = field(default_factory=dict)   # (quantity, engine tensor) no FX node has
    # engine tensor inside a fused op -> (its FX node, role): measured on the op's reference path (`fused_reference`)
    internal_nodes: dict[str, tuple[str, str]] = field(default_factory=dict)
    storage_member_dims: dict[str, tuple[Dim, Dim]] = field(default_factory=dict)
    build_with_keywords: bool = False
    build_axes: tuple[str, ...] = ()             # axes passed to the model builder
    use_export: bool = False                     # the traces went through torch.export (`canonical_graph`)
    integer_inputs: dict[str, str] = field(default_factory=dict)  # graph input -> FX ids node
    parameter_layouts: dict[str, str] = field(default_factory=dict)
    generated_inputs: dict[str, tuple[str, tuple[int, ...]]] = field(default_factory=dict)
    unused: tuple[str, ...] = ()                 # module parameters the traced forward never reads (tied names read)
    # base-build FX node of a returned or `objective`-marked value -> its torch axes' roles (`Value.loss_roles`; absent
    # where they are not located: module conformance then raises)
    loss_roles: dict[str, tuple[str, ...]] = field(default_factory=dict)
    objective_tensors: dict[str, str] = field(default_factory=dict)   # `objective`-marked base-build node -> loss input
    # "mean" or "sum": the module returns its objective, that reduction of the loss boundary over every axis
    objective_reduction: str | None = None
    stored_shapes: dict[str, tuple[int, ...]] = field(default_factory=dict)   # engine parameter -> base-build shape
    # engine tensor -> the executed axis of each torch axis of the value its FX node (or stack stream) records
    executed_layouts: dict[str, tuple[int, ...]] = field(default_factory=dict)
    # engine tensor -> the dim the trace tracked along each torch axis of that value (None: a batch or position axis)
    axis_dims: dict[str, tuple] = field(default_factory=dict)
    # module path -> the training flag that selects its traced function (BatchNorm: batch or running statistics)
    held_modes: dict[str, bool] = field(default_factory=dict)
    use_names: dict[str, str] = field(default_factory=dict)  # a linear use's output -> the torch name it reads
    forward: TracedForward | None = None         # the base build's operations and the builder's inputs (`check_forward`)
    # every quantity the builder read from the probe builds: (where, its value in each probe, its law; None: fixed)
    reads: tuple = ()
    unscaled: tuple[Unscaled, ...] = ()          # `lint`'s size_scalar
    # target module -> the scale its forward was checked at (`check_forward`; setup's own parametrizations come after)
    checked: weakref.WeakKeyDictionary = field(default_factory=weakref.WeakKeyDictionary, init=False, repr=False,
                                               compare=False)
    # (scale, `_forward_state`) -> the passed checks' trace forms, records, reads and folds' records (`check_forward`)
    passed: dict = field(default_factory=dict, init=False, repr=False, compare=False)
    # engine name -> (the base build's value before any forward, each axis' extent: fixed, a graph dim's name, or None
    # growing as no dim) of each module buffer the graph loads from outside every stack
    buffers: dict[str, tuple[torch.Tensor, tuple[int | str | None, ...]]] = field(default_factory=dict)
    # (op, attribute) of a numeric constant (`defn.surface.numeric_args`) -> its exponent per axis over the probes: the
    # forward's own law, which setup holds to the derived scale (`setup_plan`)
    numeric_laws: dict[tuple[str, str], dict[str, Fraction]] = field(default_factory=dict)
    # engine op output -> each literal fused into its base factor: (its value in each probe build, its traced law)
    probe_literals: dict[str, list[tuple[tuple, Mono]]] = field(default_factory=dict)

    def _unstacked_name(self, torch_name: str) -> str:
        torch_name = original_parameter_name(torch_name)
        member = stack_member(self.stack_outside, torch_name)
        if member is None:
            return torch_name
        prefix, block = member
        return child_path(prefix, self.stack_blocks[prefix]) + torch_name[len(child_path(prefix, block)):]

    def hold_modes(self, model: nn.Module) -> None:
        """Put every module whose training flag selects its traced function (`held_modes`) in the traced mode."""
        for name, module in model.named_modules():
            if (training := self.held_modes.get(self._unstacked_name(name))) is not None:
                module.train(training)

    def engine_name(self, torch_name: str) -> str:
        torch_name = self._unstacked_name(torch_name)
        return self.aliases.get(torch_name, torch_name)

    def layer(self, torch_name: str) -> int:
        """The layer a module parameter name stands for: its block's index in `stack_members`, the traced build's
        execution order (0 outside every stack)."""
        return _stack_layer(self, torch_name)

    def _alias_tied_names(self, model: nn.Module) -> None:
        """Alias every name of a parameter the graph reads under another name to it (tied weights are one tensor)."""
        named = list(model.named_parameters(remove_duplicate=False))
        read = {parameter_identity(p): self.engine_name(name) for name, p in named
                if self.engine_name(name) in self.graph.params}
        for name, p in named:
            if self.engine_name(name) not in self.graph.params and parameter_identity(p) in read:
                self.aliases[self._unstacked_name(name)] = read[parameter_identity(p)]

    def ratios(self, scale: Mapping[str, float], required: set[str] | None = None) -> dict[str, Fraction]:
        """Exact ratios of absolute target ``scale`` values to the trace's recorded axis bases (a float read as the
        rational it is, as `Mono.value` reads it)."""
        if not isinstance(scale, Mapping):
            raise TypeError(f"a scale maps each traced axis to its size, e.g. {{'width': 64}}, not {scale!r}")
        invalid = next((axis for axis, value in scale.items()
                        if isinstance(value, bool) or not isinstance(value, numbers.Real)
                        or not math.isfinite(value) or value <= 0), None)
        if invalid is not None:
            raise ValueError(f"scaling axis {invalid!r} must have a finite positive target value")
        unknown = sorted(set(scale) - set(self.bases))
        if unknown:
            raise ValueError(f"unknown scaling axis {unknown[0]!r}: no base value was recorded by the trace; "
                             f"scale keys are the traced axes {sorted(self.bases)}")
        required = set(self.bases) if required is None else required
        missing = sorted(required - set(scale))
        if missing:
            raise ValueError(f"missing scaling axis {missing[0]!r}; scale needs a target for each of {sorted(required)}")
        return {axis: Fraction(value) / Fraction(self.bases[axis]) for axis, value in scale.items()}

    @staticmethod
    def _numel(dims, sizes: Mapping[str, int]) -> int:
        """Entries of ``dims``, each of the size the model was built with (`_built_sizes`)."""
        return math.prod(sizes[dim.name] for dim in dims)

    def _extent_options(self, extent, ratios: Mapping[str, Fraction]) -> set[int]:
        """The floor and ceil of a dim's ``base * ratio`` (exactly, `certified.floor_ceil`; at least 1), a fixed integer
        extent as is."""
        if not isinstance(extent, Dim):
            return {max(1, extent)}
        return {max(1, n) for n in certified.floor_ceil(extent.size.power_terms(ratios, self.base_sizes[extent.name]))}

    def _built_sizes(self, param: Param, extents, ratios: Mapping[str, float], shape: tuple[int, ...]):
        """Each dim's size in ``param`` stored as ``shape`` where ``extents`` at ``ratios`` are expected; None if
        ``shape`` is not that. A builder may floor or ceil ``base * ratio``, or, failing that, have rounded the base too
        (``int(8 * width / 3)``: the unrounded base within `Traced.base_bounds`). The stored dims are matched to the
        extents in blocks of equal entries in the base build (`_storage_blocks`: a convolution's kernel dims are one
        extent, a grouped convolution's merged channels several), each block compared dim by dim."""
        rounded = [self._extent_options(extent, ratios) for extent in extents]
        widened = [self._rounded_base_sizes(extent, ratios) or options for extent, options in zip(extents, rounded)]
        sizes = {dim.name: max(1, dim.size.count(ratios, self.base_sizes[dim.name]))
                 for dim in (*param.shape, *(extent for extent in extents if isinstance(extent, Dim)))}
        base_stored = self.stored_shapes[param.name]
        base = [self.base_sizes[extent.name] if isinstance(extent, Dim) else extent for extent in extents]
        blocks = _storage_blocks(base, base_stored)
        if blocks is None:
            raise FrontendError(f"{param.name}: its stored shape {base_stored} in the traced build does not factor into "
                             f"its dims {tuple(base)}, so the size at another scale cannot be checked per dim")
        if len(shape) != len(base_stored):
            return None
        for options in (rounded, widened):
            found, unclear = set(), set()
            for placed in _singleton_placements(blocks, base, base_stored, extents):
                outcome = self._block_sizes(param, placed, base_stored, extents, options, shape)
                if isinstance(outcome, str):
                    unclear.add(outcome)
                elif outcome is not None:
                    found.add(tuple(sorted(outcome.items())))
            if found or unclear:
                break
        if unclear or len(found) > 1:
            raise FrontendError(f"{param.name}: {'; '.join(sorted(unclear)) or 'its stored dims'} at {tuple(shape)}: "
                             "the dims' sizes cannot be told apart")
        return sizes | dict(found.pop()) if found else None

    def _rounded_base_sizes(self, extent, ratios: Mapping[str, Fraction]) -> set[int] | None:
        """The sizes a scaled dim may have been built at where its builder rounded the base too (`base_bounds`); None
        for a fixed or unscaled extent."""
        if not isinstance(extent, Dim):
            return None
        size = extent.size.value(ratios, self.base_sizes[extent.name])
        if self.base_sizes[extent.name] == size:
            return None
        lo, hi = (bound * size / self.base_sizes[extent.name] for bound in self.base_bounds[extent.name])
        return set(range(max(1, math.floor(lo)), math.ceil(hi) + 1))

    @staticmethod
    def _block_sizes(param: Param, blocks, base_stored, extents, options, shape) -> dict[str, int] | str | None:
        """Each dim's built size where ``shape`` matches ``blocks`` (`_singleton_placements`; a stored dim in none
        must stay 1); None where it does not; why not, where the sizes cannot be told apart."""
        covered = {j for _, stored in blocks for j in stored}
        if any(shape[j] != 1 for j in range(len(shape)) if j not in covered):
            return None
        built: dict[str, int] = {}
        for owners, stored in blocks:
            if len(stored) > 1:
                if any(isinstance(extents[i], Dim) and extents[i].size.axes for i in owners):
                    return f"stored dims {tuple(base_stored[j] for j in stored)} hold a dim that scales"
                if tuple(shape[j] for j in stored) != tuple(base_stored[j] for j in stored):
                    return None
                continue
            fits = [choice for choice in itertools.product(*(sorted(options[i]) for i in owners))
                    if math.prod(choice) == shape[stored[0]]]
            if not fits:
                return None
            if len(fits) > 1:
                return f"a stored dim of size {shape[stored[0]]} could be several merged dims {fits}"
            for i, size in zip(owners, fits[0]):
                if isinstance(extents[i], Dim) and built.setdefault(extents[i].name, size) != size:
                    return None
        return built

    def built_sizes(self, model: nn.Module, scale: Mapping[str, float]) -> dict[str, int]:
        """Each parameter dim's size in ``model`` built at ``scale``, its builder's rounding included."""
        built, _ = self._check_built_at(model, scale, frozenset())
        return {dim: size for sizes in built.values() for dim, size in sizes.items()}

    def _check_built_at(self, model: nn.Module, scale: Mapping[str, float],
                        required: frozenset[str]) -> tuple[dict[str, dict[str, int]], dict[str, float]]:
        """Raise unless ``model`` is the traced model built at ``scale`` (graph parameters at their stored sizes, one
        block per stack unit, all else frozen zeros the graph omits). Returns each engine parameter's built dim sizes
        and ``scale``'s ratios; ``required``: axes ``scale`` must name besides the model's."""
        storage = {op.param.name: op.attrs.get("parameter_shape", op.param.shape)
                   for op in reversed(self.graph.ops) if op.param is not None}
        axes = {axis for param in self.graph.params.values()
                for extent in (*param.shape, *storage[param.name]) if isinstance(extent, Dim)
                for axis in extent.size.axes}
        ratios = self.ratios(scale, axes | set(self.stacks.values()) | required)
        named = [(original_parameter_name(name), p) for name, p in model.named_parameters(remove_duplicate=False)]
        built = {}
        for name, p in named:
            param = self.graph.params.get(self.engine_name(name))
            if param is None:
                if p.requires_grad or self.base_init.get(self.engine_name(name)) != ("const", 0.0):
                    raise FrontendError(f"{name}: the traced forward never reads it (and it is not a frozen zero), "
                                        "so the engine has no rule for it; make the forward read it, or trace it as a "
                                        "frozen zero")
                continue
            sizes = self._built_sizes(param, storage[param.name], ratios, tuple(p.shape))
            if sizes is None:
                raise ValueError(f"{name}: {tuple(p.shape)} is not its shape at scale {dict(scale)}; "
                                 "build the model at the scale you pass")
            built[param.name] = sizes
        absent = sorted(set(self.graph.params) - set(built))
        if absent:
            raise ValueError(f"the model has no parameter for engine parameters {absent}: it is not the traced model; "
                             "pass the module that was traced, built the same way")
        for prefix, axis in self.stacks.items():
            blocks = {block for name, _ in named
                      if (block := stack_block(prefix, self.stack_outside[prefix], name)) is not None}
            if len(blocks) != ratios[axis]:
                raise ValueError(f"stack {prefix!r} has {len(blocks)} blocks, not {axis} = {scale[axis]}; "
                                 "build the model with that many blocks or pass its depth in scale")
        self.check_forward(model, scale)
        return built, ratios

    def check_forward(self, model: nn.Module, scale: Mapping[str, float]) -> None:
        """Raise unless ``model``'s forward, before setup, is the traced graph at ``scale`` (`forward_check.check`,
        `_check_folds`), on a copy (`_isolated`); rechecked when its state (`_forward_state`) or ``scale`` changes,
        reusing a passed verdict (`passed`) for an equal trace, record and reads."""
        if self.forward is None:
            raise FrontendError("this Traced records no traced forward to check a target against: trace the model")
        self.ratios(scale, set(self.forward.probes.axes) | set(self.stacks.values()))
        _refuse_hooks(model)
        state = _forward_state(model)
        key = (tuple(sorted(scale.items())), state)
        if state is not None and self.checked.get(model, (None,))[0] == key:
            return
        if state is None:
            raise FrontendError("the target has tensors on the meta device, where its forward cannot run and its "
                                "entries cannot be verified: set it up where it holds its tensors")

        def refuse(problem: str):
            raise FrontendError(f"at {dict(scale)}, the target's forward is not the traced graph: {problem}; {REMEDY}")

        isolated = _isolated(model)
        with _fixed_rng(0), torch.inference_mode(False), torch.enable_grad():   # grad mode as the probes traced
            inputs = self.forward.example(isolated)
            gm = _symbolic_trace(isolated, inputs, use_export=self.forward.use_export)
        blocks, folds, placed = self._folded(isolated, inputs, gm, refuse)
        # the check reads these and ``key``, and record values only through `decided_on` or a fixed table's match
        trace = (trace_form(gm), recorded_form(gm, isolated, inputs), graph_reads(isolated, fetched([gm])),
                 input_signature(inputs), tuple(recorded_form(folded, folded, placed) for _, folded in folds))
        passed = self.passed.setdefault(key, [])
        if not any(same_form(trace, held) for held in passed):
            try:   # the folds draw their own selections, outside any caller's chooser (e.g. `validate.HeldSelection`)
                with _fixed_rng(0), torch.inference_mode(False), torch.enable_grad(), ops.selection_chooser(None):
                    decided = self._check_folds(folds, placed, scale)
                # a fold holds one block per stack, and the copy one Parameter per Parameter: checked on the target
                _check_parameter_sharing({"the base build": self.forward.probes.models[0], "the target": model},
                                         self.forward.probes.outside)
            except FrontendError as error:
                refuse(str(error))
            if None not in (*trace[:4], *trace[4]) and not decided:
                passed.append(trace)
        self.checked[model] = (key, blocks)

    def _folded(self, isolated: nn.Module, inputs: tuple, gm: fx.GraphModule, refuse: Callable) -> tuple:
        """The target's copy ``isolated`` traced as ``gm`` on ``inputs`` checked (`forward_check.check`, else
        ``refuse``): each stack's executed blocks, its distinct folds (label, graph) and their inputs."""
        def block_of(node):
            return node_block(node, self.stack_outside)

        target = entries(gm, block_of, self._unstacked_name)
        index = {node: k for k, node in enumerate(gm.graph.nodes)}
        carried = stream_inputs(gm.graph.nodes, block_of, self.forward.probes.traced_carried)
        streams = {block: index[node] for block, node in carried.items()}
        registered = {prefix: tuple(name for name, block in isolated.get_submodule(prefix)._modules.items()
                                    if block is not None and name not in self.stack_outside[prefix])
                      for prefix in self.stacks}      # every slot, one block object in two included
        fold = check(self.forward.entries, self.forward.links, target, streams, registered, refuse)
        try:
            with torch.inference_mode(False), torch.enable_grad():     # copies of the target's modules, as traced
                return fold.blocks, self._folds(isolated, gm, target, fold), _placed(inputs, isolated,
                                                                                     self.forward.probes.dtype)
        except FrontendError as error:
            refuse(str(error))

    def _folds(self, isolated: nn.Module, gm: fx.GraphModule, target: list, fold: Fold) -> list:
        """(label, graph) of each distinct fold of the target (`_fold`: fold k runs each stack's k-th block, or its
        last), skipping one whose blocks hold an earlier fold's literals and state (`_forward_state`). Parameters are
        the target's, constant-initialised ones at the trace's constant as setup gives them."""
        nodes = list(gm.graph.nodes)
        digests = {block: (tuple((type(v).__qualname__, v) for k in indices for v in target[k].numbers),
                           _forward_state(isolated.get_submodule(child_path(*block))))
                   for block, indices in fold.members.items()}
        memo, folds, seen = {}, [], set()
        for k in range(max(map(len, fold.blocks.values()), default=1)):
            chosen = {stack: blocks[min(k, len(blocks) - 1)] for stack, blocks in fold.blocks.items()}
            digest = tuple(digests[(stack, block)] for stack, block in chosen.items())
            if digest in seen:
                continue
            seen.add(digest)
            later = [f"block {block!r} of stack {stack!r}" for stack, block in chosen.items()
                     if block != fold.blocks[stack][0]]
            label = "the target" + (f" (with {', '.join(later)})" if later else "")
            folded = self._fold(nodes, fold, chosen, gm, memo, isolated)
            with torch.no_grad():       # a constant init is the trace's, which init_ restores (`init_plan`)
                for name, parameter in folded.named_parameters():
                    engine = self.engine_name(name)
                    kind, value = self.base_init.get(engine, (None, None))
                    graph_param = self.graph.params.get(engine)        # None: a frozen zero the graph omits
                    if kind == "const" and not (graph_param is not None and graph_param.pretrained):
                        parameter.fill_(value)
            folds.append((label, folded))
        return folds

    def _check_folds(self, folds: list, inputs: tuple, scale: Mapping[str, float]) -> bool:
        """Build the probes again with each of ``folds`` (`_folds`) appended, so that every reading of the builder is
        checked at the target's scale (`_Builder.law`); whether a fold's rewrite decided on a value
        (`fx_ops.decided_on`)."""
        probes = self.forward.probes
        point = {axis: scale[axis] for axis in (*probes.axes, *self.stacks.values()) if axis in scale}
        models, gms, records, exact_records = (list(builds) for builds in (probes.models, probes.gms, probes.records,
                                                                          probes.exact_records))
        for _, folded in folds:
            models.append(folded)
            gms.append(folded)
            records.append(_canonical(folded, folded, inputs))
            exact_records.append(_exact_record(folded, inputs))
        probes.built(models, gms, records, exact_records, [(label, point) for label, _ in folds])
        return any(VARYING_READS in folded.meta for _, folded in folds)

    def _fold(self, nodes: list, fold: Fold, chosen: Mapping[str, str], gm: fx.GraphModule, memo: dict,
              isolated: nn.Module) -> fx.GraphModule:
        """The target's graph with one block per stack, ``chosen``, run as the traced block (named as the base build's
        operations and modules), on copies of the modules it calls (``memo``: shared by the folds of one check), with
        the target's declared buffer families."""
        first = {stack: blocks[0] for stack, blocks in fold.blocks.items()}
        traced = self.forward.probes.stack_blocks
        alias, realized = {}, {}    # a block's operation -> the chosen block's at its place; position -> operation
        for (stack, block), indices in fold.members.items():
            alias.update(zip(indices, fold.members[(stack, chosen[stack])]))
        for k in sorted(fold.position):        # an outside or first-block operation is the first at its position
            realized.setdefault(fold.position[k], alias.get(k, k))
        entering = {fold.streams[(stack, block)]: fold.streams[(stack, first[stack])]
                    for stack, block in chosen.items() if block != first[stack] and (stack, block) in fold.streams}
        renamed = {child_path(stack, block): child_path(stack, traced[stack]) for stack, block in chosen.items()}

        def rename(path: str) -> str:
            head = next((old for old in renamed if path == old or path.startswith(old + ".")), None)
            return path if head is None else renamed[head] + path[len(head):]

        graph, env, root = fx.Graph(), {}, {}
        index = {node: k for k, node in enumerate(nodes)}
        probe_targets = self.forward.probes.traced_targets

        def read(node):
            k = index[node]
            return env[entering.get(k, alias.get(k, k))]

        for position, base in enumerate(self.forward.entries):
            node = nodes[realized[position]]
            if node.op in ("call_module", "get_attr"):
                name = probe_targets[position]      # the base build's own name
                root[name] = attribute(gm, node.target)
            else:
                name = node.target
            new = graph.create_node(node.op, name, fx.map_arg(node.args, read), fx.map_arg(node.kwargs, read),
                                    name=base.name, type_expr=node.type)
            new.meta = dict(node.meta)
            if "nn_module_stack" in node.meta:
                new.meta["nn_module_stack"] = {key: (rename(path), kind)
                                               for key, (path, kind) in node.meta["nn_module_stack"].items()}
            env[realized[position]] = new
        # the base trace's names (the fold's own are its entries', a subset): the rewrites name added nodes as there
        used, counts = self.forward.probes.traced_names
        graph._graph_namespace._used_names, graph._graph_namespace._base_count = set(used), dict(counts)
        folded = fx.GraphModule(_deep_copy(root, memo), graph)
        folded.tensor_engine_buffer_families = {rename(key): family for key, family in
                                                getattr(isolated, "tensor_engine_buffer_families", {}).items()}
        for module in folded.modules():     # hooks on a called module are no part of the traced graph
            for hooks in (module._forward_hooks, module._forward_pre_hooks, module._forward_hooks_with_kwargs,
                          module._forward_pre_hooks_with_kwargs, module._forward_hooks_always_called):
                hooks.clear()
        return folded

    def param_groups(self, model: nn.Module, rules: Mapping[str, Rule], scale: Mapping[str, float],
                     base_lr: float | Mapping[str, float], base_eps: float | Mapping[str, float] | None = None,
                     optimizer=None, base_weight_decay: float | Mapping[str, float | None] | None = None,
                     *, reference: Mapping[str, float],
                     base_betas: tuple[float, float] | Mapping[str, tuple[float, float]],
                     base_steps: float | Run | tuple[float, float] | None = None, moving=joint,
                     confirmed: frozenset[str] = frozenset(),
                     reference_confirmed: frozenset[str] = frozenset(), stock: bool = False) -> list[dict]:
        """`torch_bridge.param_groups` for the traced module: one group per torch parameter, with its engine-scaled lr,
        betas (``base_betas``, required), eps (``base_eps``, required where the rule scales it) and weight decay (0
        unless ``base_weight_decay``), for the target asked for: `torch_optim.EngineOptimizer` with an engine
        ``optimizer`` descriptor (e.g. a `Sphere`), a torch.optim class with ``stock``. ``scale`` must be the one the
        model is built at; ``base_steps``, ``moving`` and ``confirmed`` as `torch_bridge.param_groups` takes them, and
        each base value one for every parameter or one per engine name (`stock_reading.read_optimizer`'s). The
        base values are those at ``reference``, the build they were tuned at: each group gets base x F(scale) /
        F(reference) (`exponents.moved`), so both builds must lie on the branch the rules rest on: the target checked
        with ``confirmed``, the reference with ``reference_confirmed`` (each build's own evidence,
        `parameterization.require_branch`). Refused as `init_` is where `apply_multipliers` has not run. An
        `EngineOptimizer` re-checks the model before each step (`SetupGuard`); ``stock`` groups carry no guard, so a
        stock optimizer's steps are unguarded."""
        plan = setup_plan(self, model, rules, scale, confirmed=confirmed, groups=Groups(
            base_lr, base_betas, reference, base_eps, optimizer, base_weight_decay, base_steps, reference_confirmed,
            stock, moving), markers=_MULTIPLIERS)
        groups = setup_runtime.param_groups(model, plan.groups)
        if stock:
            return groups
        guard = SetupGuard(self, model)
        return [{**group, "guard": guard} for group in groups]

    def _groups(self, model: nn.Module, rules: Mapping[str, Rule], scale: Mapping[str, float], spec: Groups,
                confirmed: frozenset[str]) -> list[dict]:
        """`param_groups`' groups (`setup_plan`'s section)."""
        base_lr, base_eps, base_steps = spec.base_lr, spec.base_eps, spec.base_steps
        reference, reference_confirmed = spec.reference, spec.reference_confirmed
        built, at = self._check_built_at(model, scale, frozenset())
        absent = sorted(set(scale) - set(reference))
        if absent:
            raise ValueError(f"missing scaling axis {absent[0]!r} in reference: add it (the value the base values were "
                             f"tuned at); reference names every axis of scale, {sorted(scale)}")
        tuned = self.ratios(reference, set())
        for rule in rules.values():
            require_branch(rule, tuned, STEP_FIELDS, reference_confirmed, tuned, kwarg="reference_confirmed")
        ratios = {axis: at[axis] / tuned[axis] for axis in at.keys() & tuned.keys()}
        member_shapes = {name: tuple(built[name][dim.name] for dim in dims)
                         for name, dims in self.storage_member_dims.items()}
        return param_groups(unique(parameters(model)), rules, ratios, base_lr, base_eps,
                            optimizer=spec.optimizer, graph=self.graph, engine_name=self.engine_name,
                            transposed=self.transposed, base_weight_decay=spec.base_weight_decay,
                            base_betas=spec.base_betas, base_steps=base_steps,
                            member_shapes=member_shapes, moving=spec.moving, confirmed=confirmed, branch_ratios=at,
                            branch_reference=tuned, stock=spec.stock)

    def kept_init(self) -> dict[str, str]:
        """Per parameter the module keeps at its own init, not the rules' zero-mean draw, why: a non-zero constant (a zero
        one starts at zero on every gauge, `start_value`) or a rescaled module init."""
        return {name: (f"initialised to the constant {value} by the module" if kind == "const" else
                       "its module init is kept, rescaled (not a zero-mean draw)")
                for name, (kind, value) in self.base_init.items()
                if (kind == "const" and value != 0) or kind == "rescaled"}

    def engine_model(self, scale: Mapping[str, float], rules: Mapping[str, Rule], derivation=None,
                     init_law: InitLaw | str = InitLaw.GAUSSIAN, seq_len: int | None = None,
                     confirmed: frozenset[str] = frozenset()):
        """The engine-init `GraphModel` (float64) of the graph at ``scale`` with ``rules`` (and ``derivation``, for
        derived factors); one base block, the scale's depth sets the layers. At the base init the trace recorded (a
        draw's std, a constant: `start_value`), or, for a unit gauge's rules (`unit_rules`), unit scaling with its op
        constants at ``seq_len``. Refused where the build may lie off the branch its init, multipliers or factors rest
        on (``confirmed``: as `parameterization.require_branch`); measurement builds unchecked (`_engine_model`)."""
        ratios = self.ratios(scale)
        for rule in rules.values():
            require_branch(rule, ratios, ("init_std", "multiplier"), confirmed)
        if derivation is not None:
            require_factor_branch(factor_branches(derivation), list(derivation.factors), ratios, confirmed)
        return self._engine_model(scale, rules, derivation, init_law, seq_len)

    def _engine_model(self, scale: Mapping[str, float], rules: Mapping[str, Rule], derivation=None,
                      init_law: InitLaw | str = InitLaw.GAUSSIAN, seq_len: int | None = None):
        """`engine_model` without its branch guard: a measurement's build, read for whether it lies on the branch."""
        if unit_rules(rules) and seq_len is None:
            raise ValueError("a unit gauge's rules execute as unit scaling: pass the seq_len its op constants are "
                             "computed at")
        return self._graph_model(self.ratios(scale), rules, derivation, init_law, seq_len).double()

    def _graph_model(self, ratios: Mapping[str, float], rules: Mapping[str, Rule], derivation, init_law,
                     seq_len: int | None):
        from . import roles
        from .torch_model import GraphModel, Shape
        base = {name: size for name, size in self.base_sizes.items() if name in self.graph.dims}
        blocks = {stream: 1 for stream in roles.blocks(self.graph)}
        unit = unit_rules(rules)
        base_std = {} if unit else {name: value for name, (kind, value) in self.base_init.items() if kind == "normal"}
        return GraphModel(self.graph, derivation, rules, Shape(base, ratios, blocks), base_std, unit=unit,
                          seq_len=seq_len, init_law=init_law)

    @torch.no_grad()
    def init_(self, model: nn.Module, rules: Mapping[str, Rule], scale: Mapping[str, float],
              init_law: InitLaw | str = InitLaw.GAUSSIAN,
              confirmed: frozenset[str] = frozenset()) -> tuple[Stated, ...]:
        """Re-initialise fresh parameters with the scaled base-model init, zero-mean random ones drawn from
        ``init_law``, the others' own tensors rescaled; returns what the law's limits, the derived constants, the plan
        and the rules' coefficients assume (`init_law.stated`, `init_law.plan_stated`, `qualified_stated`: the
        parameters' premises; a factor's are `codegen.generate`'s).

        Parameters declared ``pretrained=True`` are checkpoint state and are deliberately left untouched, as are
        unreached ones (`UNREACHED_PARAMETER`). Fresh frozen parameters are still initialised. ``confirmed``: as
        `torch_bridge.param_groups` takes it. Refused on a model whose plan has multipliers, factors or numeric
        writes that `apply_multipliers` has not set: call it first.
        """
        plan = setup_plan(self, model, rules, scale, init_law=init_law, confirmed=confirmed, init=True,
                          markers=_MULTIPLIERS)
        setup_runtime.init_(model, plan.init)
        return plan.stated

    def init_plan(self, model: nn.Module, rules: Mapping[str, Rule], scale: Mapping[str, float],
                  init_law: InitLaw | str = InitLaw.GAUSSIAN, confirmed: frozenset[str] = frozenset()
                  ) -> list[tuple[str, str, float | tuple[float, int, int]]]:
        """Concrete ``(name, kind, value)`` initialization operations, shared with code generation: ``orthogonal`` ones
        carry (std, members, rows) (`setup_runtime.orthogonal_`), ``uniform`` ones the std (`setup_runtime.uniform_`),
        ``rescaled`` ones the RMS the module's own tensor is scaled to. Under a unit gauge's rules (`unit_rules`) every
        non-zero base init is unit, not the module's (unit scaling; `parameter_multipliers` carries the base gains).
        ``scale`` must be the one the model is built at; ``confirmed`` as `torch_bridge.param_groups` takes it."""
        law = InitLaw(init_law)
        unit = unit_rules(rules)
        built, ratios = self._check_built_at(model, scale, frozenset())
        growing = {op.param.name for op in self.graph.ops if op.param is not None and contracted(op).axes}

        plan = []
        for name in unique(parameters(model)):
            engine = self.engine_name(name)
            graph_param = self.graph.params.get(engine)
            trainable = graph_param is None or graph_param.trainable
            rule = rule_for(rules, engine, trainable) if engine in rules else None     # a refusal surfaces here
            if (graph_param is not None and graph_param.pretrained) or rule and rule.status is Status.UNREACHED:
                continue
            kind, value = self.base_init[engine]
            if kind == "const" and value == 0:
                plan.append((name, "zero", 0.0))
                continue
            rule = rule or rule_for(rules, engine, trainable)
            if rule.init_std is None:
                plan.append((name, "zero", 0.0))
                continue
            require_branch(rule, ratios, ("init_std",), confirmed)
            scaled = moved(rule.init_std, ratios, f"{engine}.init_std", 1.0 if unit else value)
            if kind == "normal" and law == InitLaw.ORTHOGONAL:
                numel = functools.partial(self._numel, sizes=built[engine])
                plan.append((name, "orthogonal", (scaled, *matrices(graph_param, numel, engine in self.transposed))))
            elif kind == "normal" and law == InitLaw.UNIFORM:
                plan.append((name, "uniform", scaled))
            elif kind == "rescaled" and engine in growing:
                raise FrontendError(f"{name}: a use sums over a growing fan-in, and the engine's init exponent for it is "
                                 "derived for zero-mean i.i.d. entries, but its base init is not read as one: "
                                 "initialise it as a zero-mean draw, or declare it pretrained (`trace(..., pretrained=...)`)")
            else:
                plan.append((name, kind, scaled))
        return plan

    def check_multiplier(self, name: str, value: float) -> None:
        """Raise for a non-unit multiplier on a parameter the module must read as stored: a pretrained checkpoint, a
        value-changing parameter map, or a norm ball (torch's ``max_norm`` would renormalise the scaled temporary, not
        the stored table)."""
        engine_name = self.engine_name(name)
        graph_param = self.graph.params.get(engine_name)
        if graph_param is not None and graph_param.pretrained:
            raise FrontendError(f"{name}: pretrained checkpoint parameters require a unit multiplier, got {value}")
        if engine_name in self.graph.fixed_inits:
            raise FrontendError(f"{name}: a value-changing map of a parameter requires a unit multiplier, got {value}")
        if graph_param is not None and graph_param.ball is not None:
            raise FrontendError(f"{name}: a parameter with a norm ball (max_norm) requires a unit multiplier, got "
                                f"{value}: torch would renormalise the scaled temporary, not the stored table")

    def parameter_multipliers(self, model: nn.Module, rules: Mapping[str, Rule], ratios: Mapping[str, float],
                              derivation=None, seq_len: int | None = None,
                              init_law: InitLaw | str = InitLaw.GAUSSIAN,
                              confirmed: frozenset[str] = frozenset()) -> dict[str, float]:
        """Each parameter's non-unit multiplier at ``ratios``, by its original name (`check_multiplier`-checked); under
        a unit gauge's rules times its unit factor (`unit_factors`, from ``derivation`` at ``seq_len`` and the init
        law of `init_`); ``confirmed`` as `torch_bridge.param_groups` takes it."""
        unit = self.unit_factors(model, rules, ratios, derivation, seq_len, init_law) if unit_rules(rules) else {}
        multipliers = {}
        for stored_name, _ in model.named_parameters(remove_duplicate=False):
            name = original_parameter_name(stored_name)
            engine_name = self.engine_name(name)
            if engine_name not in self.graph.params:
                continue                # the graph leaves it out (a frozen zero bias): nothing to multiply
            rule = rule_for(rules, engine_name, self.graph.params[engine_name].trainable)
            require_branch(rule, ratios, ("multiplier",), confirmed)
            value = moved(rule.multiplier, ratios, f"{engine_name}.multiplier", unit.get(name, 1.0))
            if value != 1:
                self.check_multiplier(name, value)
                multipliers[name] = value
        return multipliers

    def unit_factors(self, model: nn.Module, rules: Mapping[str, Rule], ratios: Mapping[str, float], derivation,
                     seq_len: int | None, init_law: InitLaw | str = InitLaw.GAUSSIAN) -> dict[str, float]:
        """Unit scaling's forward factor of each parameter name of ``model`` at ``ratios``: its use's base gain
        (`Primitive.base_gain`) times the op constants (`GraphModel.unit_op_scales` at ``seq_len``, under ``init_law``)
        moved exactly into it (`rescaling.absorbed`), as `GraphModel` with ``unit`` executes them. Refused where one
        name would need two factors (uses or layers of one stored tensor that differ). Approximate: the op constants
        read activation moments in closed form or certified only to `MOMENT_TOLERANCE` (`constants.act_moment`) and
        each factor is a product of separately rounded floats, not one rounding."""
        from .rescaling import absorbed
        if derivation is None or seq_len is None:
            raise ValueError("a unit gauge's rules execute as unit scaling: pass the derivation and seq_len, which its "
                             "op constants are computed from")
        for name, rule in rules.items():      # the constants read these normalised at the traced build
            for coefficient in ("init_std", "multiplier"):
                if isinstance((value := getattr(rule, coefficient)), (Mono, Envelope)):
                    moved(value, ratios, f"{name}.{coefficient}")
        for name, factor in derivation.factors.items():
            moved(factor, ratios, name)
        with torch.random.fork_rng(devices=[]), torch.device("meta"):      # read its constants only: no parameters
            engine = self._graph_model(ratios, rules, derivation, init_law, None)
        constants = absorbed(self.graph, engine.unit_op_scales(seq_len))
        uses: dict[str, list[Op]] = {}
        for op in self.graph.ops:
            if op.param is not None:
                uses.setdefault(op.param.name, []).append(op)

        def factor(op: Op, layer: int) -> float:
            return engine.base_multiplier[op] * float(constants.get((op, layer), 1))

        out = {}
        for stored_name, _ in model.named_parameters(remove_duplicate=False):
            name = original_parameter_name(stored_name)
            ops = uses.get(self.engine_name(name), [])
            layers = {op: {factor(op, layer) for layer in range(engine.copies(op))} for op in ops}
            if len({frozenset(values) for values in layers.values()}) > 1:   # a tied tensor's uses differ
                read = self._unstacked_name(name)
                unmapped = [op.output.name for op in ops if op.output.name not in self.use_names]
                ops = [op for op in ops if self.use_names.get(op.output.name) == read]
                if unmapped or not ops:
                    raise FrontendError(f"{name}: the uses of {self.engine_name(name)} differ in unit factor and the "
                                        f"trace maps {unmapped or 'none'} to no name it reads (only linear uses are "
                                        "mapped)")
            values = set().union(*(layers[op] for op in ops))
            if len(values) > 1 and stack_member(self.stack_outside, name) is not None:
                if model not in self.checked:       # the blocks' order is the one the setup check verified
                    self.check_forward(model, {axis: self.bases[axis] * ratio for axis, ratio in ratios.items()})
                members = self.checked[model][1]
                values = {factor(op, _stack_layer(self, name, members)) for op in ops}
            if len(values) > 1:
                raise FrontendError(f"{name}: one stored tensor serves uses or layers whose unit factors differ "
                                    f"({sorted(values)}): its multiplier cannot carry them")
            out[name] = values.pop() if values else 1.0
        return out

    @property
    def reached(self) -> Graph:
        """The graph without the ops no loss reaches (`Graph.reaching`): what a derivation's factors and numeric scales
        cover."""
        return self.graph.reaching()

    def apply_multipliers(self, model: nn.Module, rules: Mapping[str, Rule],
                          scale: Mapping[str, float],
                          factors: Mapping[str, Mono | Envelope] | None = None, *, branches=None, derivation=None,
                          seq_len: int | None = None, init_law: InitLaw | str = InitLaw.GAUSSIAN,
                          confirmed: frozenset[str] = frozenset()) -> list:
        """Apply gauge multipliers to every parameter use and derived ``free`` module factors (``scale``: the one the
        model is built at); free factors need ``branches`` (their derivation's `parameterization.factor_branches`), a
        unit gauge's rules the ``derivation``, the ``seq_len`` its op constants are computed at and the ``init_law``
        given to `init_` (not checked: another law's own-row constants differ).

        Parameterizations retain the unscaled parameter as the optimizer's leaf, so autograd includes the
        multiplier in both the forward pass and its gradient. Registering each named use also handles tied weights.
        Call it before :meth:`init_` and :meth:`param_groups` (they refuse a model without it where the plan has
        multipliers, factors or numeric writes), and only once. Parametrization
        changes state-dict keys from ``module.weight`` to ``module.parametrizations.weight.original``; save and load
        checkpoints in the same parametrization state. The returned handles are the forward-hook handles for free
        module factors (parameterizations live with ``model``). ``confirmed``: as `torch_bridge.param_groups`.
        """
        plan = setup_plan(self, model, rules, scale, init_law=init_law, confirmed=confirmed,
                          multipliers=Multipliers(dict(factors or {}), branches, derivation, seq_len),
                          markers=_MULTIPLIERS)
        return setup_runtime.apply_multipliers(model, plan.parameter_multipliers, plan.factors, plan.writes)

    def numeric_writes(self, model: nn.Module, values: Mapping[tuple[str, str], float]) -> tuple[tuple, ...]:
        """Where setup writes each numeric constant the forward holds at its traced value, ``values``: (op,
        attribute) -> its value at the target: (module path, attribute, traced value, value), once per module (the
        trace names a module shared by several paths by one).
        The attribute is the one float setting of the module executing the call that the call reads: confirmed by
        writing it on a copy and tracing again (an inlined literal has none, and is refused). With every write made the
        whole forward must trace and read as before (`trace_form`, `graph_reads`) but for those constants, each at its
        value."""
        def traced_at(target: nn.Module) -> tuple[fx.GraphModule, dict[tuple, list]]:
            with _fixed_rng(0), torch.inference_mode(False), torch.enable_grad():
                gm = _symbolic_trace(target, self.forward.example(target), use_export=self.forward.use_export)
            found = {}
            for key, node, argument, value in _numeric_sites(gm, lambda n: node_block(n, self.stack_outside)):
                stack = list(node.meta.get("nn_module_stack", {}).values())
                found.setdefault(key, []).append((stack[-1][0] if stack else "", node, argument, value))
            return gm, found

        base = {(name, argument): key for key, (name, argument, _) in
                _numeric_values(self.forward.probes.gms[0], lambda n: node_block(n, self.stack_outside)).items()}
        names = {key: "/".join(f"{op}.{argument}" for (op, argument), k in base.items() if k == key)
                 for key in set(base.values())}
        isolated = _isolated(model)
        gm, held = traced_at(isolated)
        writes = []
        for (op, argument), value in values.items():
            key = base[(op, argument)]
            calls = held[key]      # each at its traced value (`check_forward` held it to its law)
            traced = self.graph.tensors[op].producer.attrs[argument]
            settings = {name for path, *_ in calls for name, setting in vars(isolated.get_submodule(path)).items()
                        if name not in REGISTRIES and type(setting) is float and setting == traced}
            confirmed = []
            for name in sorted(settings):
                probe = _isolated(model)
                for path, *_ in calls:
                    setattr(probe.get_submodule(path), name, 2 * traced)
                found = traced_at(probe)[1].get(key, [])      # a setting the call does not read: not confirmed
                if len(found) == len(calls) and all(read == 2 * traced for *_, read in found):
                    confirmed.append(name)
            if len(confirmed) != 1:
                raise FrontendError(
                    f"{op}.{argument}: the derivation moves it to {value:.6g} at the target, where the forward holds "
                    f"its traced {traced:.6g}, and setup finds no one module setting the call reads it from "
                    f"({confirmed or 'none'}): hold it in a float attribute of the module making the call, or "
                    "compute it in the forward from the scale")
            writes += [w for w in dict.fromkeys((path, confirmed[0], traced, value) for path, *_ in calls)
                       if w not in writes]
        probe = _isolated(model)
        for path, name, _, value in writes:
            setattr(probe.get_submodule(path), name, value)
        probe_gm, written = traced_at(probe)
        intended = {base[op_attribute]: value for op_attribute, value in values.items()}
        targeted = frozenset((node.name, argument) for key in intended for _, node, argument, _ in held[key])
        forms = [(trace_form(graph, targeted), graph_reads(root, fetched([graph])))
                 for graph, root in ((gm, isolated), (probe_gm, probe))]
        if None in (forms[0][1], forms[1][1]) or forms[0] != forms[1]:
            raise FrontendError(f"writing {sorted({(path, name) for path, name, *_ in writes})} changes the forward "
                                "beyond the numeric constants it moves (another call, literal or setting reads it): "
                                "hold each moved constant in a setting nothing else reads")
        if wrong := sorted({names[key] for key in intended for *_, found in written[key] if found != intended[key]}):
            raise FrontendError(f"the writes leave {wrong} off their values (one setting read by numeric constants the "
                                "derivation moves apart): hold each in a setting of its own")
        return tuple(writes)

    def set_multipliers(self, factors: Mapping[str, Mono | Envelope], scale: Mapping[str, float], branches,
                        confirmed: frozenset[str] = frozenset()) -> None:
        """Set derived multipliers (from `multiplier(x, name)` markers) at an absolute target scale; ``branches``:
        their derivation's `parameterization.factor_branches`, checked (`require_factor_branch`, with
        ``confirmed``). `init_` and `param_groups` refuse markers not set at their scale."""
        reached = self.reached.tensors
        missing = [name for name in self.multiplier_names if name in reached and name not in factors]
        if missing:
            raise ValueError(f"derived factors are missing marker multipliers: {missing}")
        names = [name for name in self.multiplier_names if name in factors]
        ratios = self.ratios(scale, set())
        require_factor_branch(branches, names, ratios, confirmed)
        set_multiplier_values({name: moved(factors[name], ratios, name) for name in names}, ratios)


def _manual_seed(seed: int) -> None:
    """Seed torch's default CPU generator and, where CUDA is present, its generators (`torch.manual_seed`, which on a
    machine without CUDA also formats and queues a stack per absent device on every call). No other library's RNG."""
    (torch.manual_seed if torch.cuda.device_count() else torch.default_generator.manual_seed)(seed)


@contextlib.contextmanager
def _fixed_rng(seed: int):
    """Torch's CPU and CUDA RNGs seeded with ``seed`` inside, the caller's state restored after (no other library's
    RNG)."""
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
        _manual_seed(seed)
        yield


@_fixed_rng(0)
def trace(build: Callable[..., nn.Module], example: Callable[[nn.Module], tuple], widths: tuple[float, float] | None,
          layouts: Mapping[str, str], free: Mapping[str, tuple[str, ...]] | None = None,
          stacks: Mapping[str, str] | None = None, *, axes: Mapping[str, tuple[float, float]] | None = None,
          scale_bases: Mapping[str, float] | None = None,
          pretrained: object = None, check: bool = True, use_export: bool = False,
          objective: Objective | None = None) -> Traced:
    """Trace ``build(width)`` from the two ``widths`` (low, high) into an engine graph. A builder that ignores its
    width argument (the same model at every width) is not detected.

    Several independent width-like axes: pass ``axes={"width_outer": (32, 64), "width_mid": (64, 128)}``
    (and ``widths=None``); ``build`` is then called with keyword arguments. The model is built at the
    base values and once more per axis with only that axis changed, so each tensor dimension gets an
    exponent along every axis. Each such axis gets a third build at ``high**2 / low`` (`_third_value`; one more build
    per axis, the largest of the three), which checks every exponent and refuses a size, scalar or RMS that is not
    one power law over the three (e.g. ``max(width, 128)``); `assumptions.traced_power_law` states what stays unseen.
    Depth axes get no third build: they are read from the block structure, not from sizes
    (`assumptions.structural_depth`).

    The example's batch x positions are the training step's uses per step (``base_uses``) and cap gradient ranks
    wherever a rule rests on a full rank (`calculus.declared_rank`): trace with the training step's shape.

    ``scale_bases`` records absolute base values for training axes that tracing cannot infer, such as effective
    ``batch`` (in the example's batch units: the step's uses are the traced ones times its ratio to the example's
    batch, `Graph.step_batch`) and total ``tokens``. Any other such axis (a runtime-only ``seq``) has no traced count
    law (`Graph.blind_axes`). Stack-axis bases are recorded as one.

    ``example(model)`` returns example inputs; ``layouts`` gives each input's axis roles as a
    string, one letter per axis: B = batch, F/C = feature, T/H/W/S/D = position, e.g. {"idx": "BT"} for token ids or
    {"x": "BCHW"} for images (integer inputs are ids, embedded later). ``free`` names modules
    whose use gets a multiplier for the engine to derive, with the axes it may depend on, e.g.
    {"lm_head": ("width",)} for a tied output head.

    Depth axes are found by building: an axis of ``axes`` whose build has parameters the base build does not
    (e.g. ``axes={"width": (32, 64), "depth": (1, 2)}`` with ``build(width, depth)``) adds blocks;
    `repeated_blocks` finds the residual stacks it repeats, which then act as ``stacks`` entries (explicit
    ``stacks`` entries take precedence). Its base value must be 1: one block per stack is traced, and each build
    must hold exactly one block in each stack (a container's other modules, a distinct first block, are not blocks).

    The first returned tensor is the loss boundary (`Graph.loss`) under ``objective`` (`objectives.Objective`, e.g.
    CROSS_ENTROPY): what the module traces of it is derived (a mean or sum over every axis, the batch's included, is
    its own loss, law "value", and its reductions) and must agree.

    The trace runs under `_fixed_rng`: each parameter's base init std (the user's base constant) is the sample std of
    one seed-0 draw (relative error about 1/sqrt(2 numel)), the same in every process. The base build is redrawn under
    seed 1 to classify each parameter's init (`init_law.base_law`).

    Parameters with requires_grad=False are frozen; ``pretrained`` (True, or the optimizer they were trained with)
    declares them frozen after training (`Graph.freeze`), e.g. a LoRA base loaded from a checkpoint.

    By default the base graph is executed with exactly the base module's parameters and the same ``example`` inputs.
    Its output and the gradients of a deterministic scalar projection are checked against the module.  Random
    operations use the same fixed RNG seed on both executions (the module's train/eval state is preserved).  Pass
    ``check=False`` only when deliberately tracing an op or input which :class:`GraphModel` cannot execute.
    A stack found from a depth axis is checked at its deeper build too (`assumptions.structural_depth` says which
    were); a value leaving a stack with its stream's features that is not the stream is refused in every trace.
    Returns:
        A :class:`Traced` bridge containing the structural graph, base sizes, and
        methods that apply rendered rules. The trace assumes the builds differ
        only along the declared axes; unsupported or inconsistent operations raise
        :class:`FrontendError` rather than being skipped.
    """
    if (widths is None) == (axes is None):
        raise TypeError("pass widths=(low, high) for one width axis, or widths=None and axes={axis: (low, high)}")
    pairs = {"width": widths} if axes is None else axes
    bad = next((a for a, v in pairs.items() if isinstance(v, str) or not hasattr(v, "__len__") or len(v) != 2), None)
    if bad is not None:
        raise ValueError(f"axis {bad!r}: pass two sizes (low, high), e.g. (32, 64), not {pairs[bad]!r}; the third "
                         "build is derived")
    if axes is None and widths[0] == widths[1]:
        raise FrontendError(f"axis 'width': two distinct widths needed, got {tuple(widths)}")
    if objective is not None and not isinstance(objective, Objective):
        raise TypeError(f"objective must be an Objective, e.g. tensor_engine.MSE or CROSS_ENTROPY, not {objective!r}")
    if axes is None:
        axes = {"width": tuple(widths)}
        call = lambda config: build(config["width"])  # noqa: E731
        build_with_keywords = False
    else:
        call = lambda config: build(**config)  # noqa: E731
        build_with_keywords = True
    base = {a: v[0] for a, v in axes.items()}
    built = {None: call(base)} | {a: call({**base, a: v[1]}) for a, v in axes.items()}
    initial = {name: value.detach().clone() for name, value in built[None].named_buffers(remove_duplicate=False)}
    probes = {"the base build": built[None]} | {f"the {a}={v[1]} build": built[a] for a, v in axes.items()}
    path, module = next(((path, module) for model in built.values() for path, module in model.named_modules()
                         if parametrize.is_parametrized(module)), (None, None))
    if module is not None:
        raise FrontendError(f"{path or 'model'}: torch parametrizations of {sorted(module.parametrizations)} are not "
                            "traced (the module uses a computed tensor, not its stored parameter)")
    unknown = sorted(set(free or {}) - {path for path, _ in built[None].named_modules()})
    if unknown:
        raise FrontendError(f"free names {unknown}, which are not modules of the base build")
    found: dict[str, str] = {}
    outside: dict[str, frozenset[str]] = {prefix: frozenset() for prefix in stacks or {}}
    stack_members: dict[str, tuple[str, ...]] = {}

    @functools.cache
    def concrete(model: nn.Module) -> fx.GraphModule:
        """``model``'s trace, the constants it lifted taken off the model again: fx numbers them past those it finds,
        so a build traced twice would name them unlike the others."""
        own = vars(model).keys() | model._buffers.keys()
        with _fixed_rng(3):         # the builds' draws and examples stay those of a trace that never asks for it
            gm = _symbolic_trace(model, example(model))
        for name in (vars(model).keys() | model._buffers.keys()) - own:
            delattr(model, name)
        return gm

    for a in axes:
        repeated = repeated_blocks(built[None], built[a], concrete)
        order = _check_stack_connections(built[None], built[a], repeated, concrete) if repeated else {}
        for prefix in repeated:
            if axes[a][0] != 1:
                raise FrontendError(f"depth axis {a!r}: trace one block per stack (base value 1, not {axes[a][0]}): "
                                    "the axis counts each stack's repeated blocks, not the modules before them")
            if found.setdefault(prefix, a) != a:
                raise FrontendError(f"stack {prefix!r} grows along two axes, {found[prefix]!r} and {a!r}")
            stack_members[prefix] = order[prefix]
        outside = {**repeated, **outside}
    deeper = {a: (built[a], axes[a][1]) for a in dict.fromkeys(found.values())}
    axes = {a: (*v, _third_value(a, *v)) for a, v in axes.items() if a not in found.values()}
    stacks = {**found, **(stacks or {})}
    with _fixed_rng(2):     # the other builds' draws and examples are those of a trace without third builds
        thirds = {f"the {a}={v[2]} build": call({**base, a: v[2]}) for a, v in axes.items() if v[2] != v[1]}
    models = [built[None]] + [built[a] for a in axes] + list(thirds.values())
    _check_stacks(outside, models)
    # a container's own parameters and buffers are not blocks (`repeated_blocks` adds them for the stacks it finds)
    outside = {prefix: names | _own_tensors(models[0].get_submodule(prefix)) for prefix, names in outside.items()}
    with _fixed_rng(1):
        redraw = call(base)
    _check_parameter_sharing(probes | thirds | {"the base build's init redraw": redraw}, outside)
    examples = [example(m) for m in models]
    with torch.enable_grad():       # Dynamo records grad mode changes: trace as `Traced.check_forward` binds a target
        gms = [_symbolic_trace(m, inputs, use_export=use_export) for m, inputs in zip(models, examples)]
    def block_of(node):
        return node_block(node, outside)

    forward = entries(gms[0], block_of)     # before any rewrite
    traced_targets = tuple(node.target for node in gms[0].graph.nodes)
    namespace = gms[0].graph._graph_namespace
    traced_names = (frozenset(namespace._used_names), dict(namespace._base_count))
    labels = ["the base build", *(f"the {a}={v[1]} build" for a, v in axes.items()), *thirds]
    records, exact_records = [], []
    for label, gm, m, inputs in zip(labels, gms, models, examples):
        try:
            records.append(_canonical(gm, m, inputs))
            exact_records.append(_exact_record(gm, inputs))
        except FrontendError as error:
            if not records:
                raise
            raise FrontendError(f"{label}, not the base build, was refused: {error}\nOne possible cause: `trace` calls "
                                "build(width) positionally (build(**axes) with keywords when `axes=` is given), so a "
                                "builder whose first parameter is not the scaled width, or an example that fits only the "
                                "base build, fails here") from error
    # where a deeper build's blocks carry the stream: in its trace as `Traced.check_forward` reads a target's, and in
    # the canonical graph the builder reads and the module measurements execute
    traced_carried, carried, traced_links, numeric_depths = {}, {}, {}, {}
    for a in dict.fromkeys(found.values()):
        with _fixed_rng(3):
            inputs = example(built[a])
        with torch.enable_grad():
            gm = _symbolic_trace(built[a], inputs, use_export=use_export)
        for key, exponent in _numeric_depths(gms[0], gm, block_of, deeper[a][1]).items():
            numeric_depths.setdefault(key, {})[a] = exponent
        traced_carried |= stream_positions(gm.graph.nodes, block_of)
        traced_links |= links(entries(gm, block_of))
        _canonical(gm, built[a], inputs)
        carried |= stream_positions(gm.graph.nodes, block_of)
    probes = Probes(dict(axes), models, gms, records, exact_records, dict(layouts), dict(free or {}), dict(stacks),
                    outside, dict(redraw.named_parameters(remove_duplicate=False)), pretrained, traced_targets,
                    traced_names, traced_carried, carried, objective, frozenset(found) if check else frozenset(),
                    numeric_depths)
    builder = probes.built(models, gms, records, exact_records)
    builder.result.build_axes = tuple(base)
    builder.result.use_export = use_export
    builder.result.reads = tuple(builder.reads)
    builder.result.unscaled = tuple(Unscaled(name, builder.node_tensors(readers), law)
                                    for name, readers, law in builder.unscaled)
    _check_families_consumed(models, builder.attached)
    _check_batch_unsplit(builder.g)
    builder.check_batch_copies()
    builder.result.forward = TracedForward(tuple(forward), traced_links, probes, example, use_export)
    builder.g.stated.extend(traced_power_law(a, v) for a, v in axes.items() if v[2] != v[1])
    builder.g.stated.extend(structural_depth(a, deeper[a][1] if check and a in deeper else None)
                            for a in sorted(set(stacks.values())))
    for prefix in stacks:
        stack_members.setdefault(prefix, tuple(dict.fromkeys(
            block for model in models for name, _ in model.named_parameters()
            if (block := stack_block(prefix, outside[prefix], name)) is not None)))
        if not stack_members[prefix]:
            raise FrontendError(f"stack {prefix!r}: no parameterized sibling blocks found")
    builder.result.stack_members = stack_members
    builder.result._alias_tied_names(models[0])
    builder.result.unused = tuple(name for name, _ in models[0].named_parameters(remove_duplicate=False)
                                  if builder.result.engine_name(name) not in builder.g.params)
    builder.result.stored_shapes = {builder.result.engine_name(name): tuple(p.shape)
                                    for name, p in models[0].named_parameters(remove_duplicate=False)}
    loaded = {op.attrs["buffer"] for op in builder.g.ops if "buffer" in op.attrs and "buffer_family" not in op.attrs}
    builder.result.buffers = {engine: (initial[name], builder.extents(
                                  [dict(model.named_buffers(remove_duplicate=False))[name].shape for model in models]))
                              for name in initial if (engine := builder.result.engine_name(name)) in loaded
                              and stack_member(outside, name) is None}
    stack_bases = {axis: 1 for axis in stacks.values()}
    extra_bases = dict(scale_bases or {})
    overlap = set(extra_bases) & (set(builder.result.bases) | set(stack_bases))
    if overlap:
        raise ValueError(f"scaling axis {sorted(overlap)[0]!r} already has a base value from the trace")
    recorded_bases = {**stack_bases, **extra_bases}
    invalid = next((axis for axis, value in recorded_bases.items()
                    if isinstance(value, bool) or not isinstance(value, numbers.Real)
                    or not math.isfinite(value) or value <= 0), None)
    if invalid is not None:
        raise ValueError(f"scaling axis {invalid!r} must have a finite positive base value")
    builder.result.bases.update(recorded_bases)
    if "batch" in extra_bases:
        if len(builder.batch_extents) != 1:
            raise ValueError("an effective batch needs one traced batch extent, the inputs have "
                             f"{sorted(builder.batch_extents)}")
        builder.g.step_batch = Fraction(extra_bases["batch"]) / builder.batch_extents.pop()
    builder.g.blind_axes = frozenset(extra_bases) - {"batch", "tokens"}     # tokens: the run's, not a step's
    builder.result.build_with_keywords = build_with_keywords
    _check_storage_overlap(models[0])
    for model, inputs in [*zip(models, examples), *((model, example(model)) for model, _ in deeper.values())]:
        _check_forward_writes(builder.result, model, inputs)
    _check_block_inits(builder.result, [model for model, _ in deeper.values()], outside)
    if check:
        streams = builder.kept_shapes(records[0])
        kept = {prefix: stack_members[prefix] for prefix in streams}
        calls = _block_calls(models[0], examples[0], kept)
        leaves = _stream_leaves(calls, streams)
        _check_stack_edges(calls, leaves)
        _check_graph(builder.result, models[0], examples[0], gms[0], exact_records[0])
        # each axis' nearest off-base build where the graph holds its sizes exactly (the high build: the dims fit
        # it; a builder's rounding may put the third off), the cheapest: a gradient channel the graph lacks may be
        # the identity at the base extents only
        points = [{**base, a: v[1]} for a, v in axes.items()] + [{**base, a: v[2]} for a, v in axes.items()
                                                                if v[2] != v[1]]

        def exact(build):
            ratios = builder.result.ratios({**builder.result.bases, **points[build - 1]})
            return all(max(1, d.size.count(ratios, builder.result.base_sizes[d.name])) == sizes[build]
                       for sizes, d in builder.dims.items())
        nearest = {a: max(moved, key=lambda build: (exact(build), -build)) for a in axes   # a depth axis: below
                   if (moved := [build for build, point in enumerate(points, 1) if point[a] != base[a]])}
        for build in sorted(set(nearest.values())):
            label, model, inputs, gm, record, point = (labels[build], models[build], examples[build], gms[build],
                                                       exact_records[build], points[build - 1])
            # a stack's axis at the blocks the probe holds, the traced ones (the deeper builds check its depth)
            ratios = builder.result.ratios({**builder.result.bases, **{a: v for a, v in point.items()
                                                                       if a not in builder.result.stacks.values()}})
            try:
                _check_graph(_at_probe(builder.result, build, ratios), model, inputs, gm, record, ratios, False)
            except FrontendError as error:
                raise FrontendError(f"{error} at {label}") from error
        for a, (model, blocks) in deeper.items():       # the repeated block is the deeper build's
            inputs = example(model)
            _check_stack_edges(_block_calls(model, inputs, kept), leaves)
            gm = _symbolic_trace(model, inputs, use_export=use_export)
            try:
                _check_graph(builder.result, model, inputs, gm, _exact_record(gm, inputs),
                             builder.result.ratios({**builder.result.bases, a: blocks}))
            except FrontendError as error:
                raise FrontendError(f"{error} at the {a}={blocks} build: the graph's one block repeated does not "
                                    "execute it") from error
    return builder.result


def _check_block_inits(traced: Traced, models: list[nn.Module], outside: Mapping[str, frozenset[str]]) -> None:
    """Every block of a stack's deeper builds holds each parameter at one init law (`init_law.same_draw_law`): the
    rules read one init per engine parameter, the traced block's, and `Traced.init_` draws every block from it, so a
    block initialised by its depth index (the last block's projection zeroed, stds growing with the index) is refused,
    not collapsed onto block 0's."""
    for model in models:
        first: dict[str, tuple[str, torch.Tensor]] = {}
        for name, p in model.named_parameters(remove_duplicate=False):
            if stack_member(outside, name) is None:
                continue
            engine = traced.engine_name(name)
            other, q = first.setdefault(engine, (name, p))
            if q.shape == p.shape and not same_draw_law(q, p):
                raise FrontendError(f"{name}: initialised unlike {other}, the same parameter in another block (one "
                                    "init law per stacked parameter is read, the traced block's): initialise every "
                                    "block alike")


def _at_probe(traced: Traced, build: int, ratios: Mapping[str, Fraction]) -> Traced:
    """``traced`` with each literal fused into an op's base factor at its value in probe ``build`` (`probe_literals`),
    not its law's continuation from the base build: a constant the forward rounds to its dtype (Gemma's float32
    ``embed_scale``) is executed as that build executes it."""
    graph = copy.deepcopy(traced.graph)
    for op in graph.ops:
        for values, law in traced.probe_literals.get(op.output.name, ()):
            op.attrs["base_factor"] *= float(values[build]) / (float(values[0]) * law.value(ratios))
    return replace(traced, graph=graph)


def _block_calls(model: nn.Module, inputs: tuple, members: Mapping[str, tuple[str, ...]]) -> dict[str, list]:
    """Per stack, each call of its blocks in one run of ``model`` on ``inputs`` (forward hooks): the block, the leaves
    of its arguments, their structure (`_arguments_structure`) and its output. The run leaves the RNG and registered
    state as they were (`_state_restored`: running statistics, renormalised tables, a lazy cache's None slot), the
    module's train or eval mode as it is."""
    modules = dict(model.named_modules())
    calls: dict[str, list] = {prefix: [] for prefix in members}
    hooks = [modules[path].register_forward_hook(
        lambda module, args, kwargs, output, prefix=prefix, block=block:
        calls[prefix].append((block, *_arguments_structure(args, kwargs), output)), with_kwargs=True)
        for prefix, blocks in members.items() for block in blocks if (path := child_path(prefix, block)) in modules]
    try:
        with torch.no_grad(), _fixed_rng(2), _state_restored(model):
            model(*inputs)
    finally:
        for hook in hooks:
            hook.remove()
    return calls


def _arguments_structure(args: tuple, kwargs: dict) -> tuple[list, tuple]:
    """A call's argument leaves and their structure: the pytree (None arguments included) and each leaf's type, a
    tensor (a parameter too) by its dtype and rank (not its sizes, which a build's batch may change)."""
    leaves, spec = torch.utils._pytree.tree_flatten((args, kwargs))
    return leaves, (spec, tuple((torch.Tensor, leaf.dtype, leaf.dim()) if isinstance(leaf, torch.Tensor)
                                else type(leaf) for leaf in leaves))


def _stream_leaves(calls: Mapping[str, list],
                   streams: Mapping[str, tuple[int, ...]]) -> dict[str, tuple[tuple[int, ...], tuple]]:
    """Per stack whose stream keeps its shape (``streams``, the base build's), the argument leaves its first block
    call receives a floating tensor of that shape at, and that call's argument structure."""
    leaves = {}
    for prefix, shape in streams.items():
        if not calls[prefix]:
            continue
        block, arguments, structure, _ = calls[prefix][0]
        positions = tuple(k for k, value in enumerate(arguments) if isinstance(value, torch.Tensor)
                          and value.is_floating_point() and tuple(value.shape) == shape)
        if not positions:
            raise FrontendError(f"stack {prefix!r}: block {block} receives no tensor of the stream's shape {shape}")
        leaves[prefix] = positions, structure
    return leaves


def _check_stack_edges(calls: Mapping[str, list], leaves: Mapping[str, tuple[tuple[int, ...], tuple]]) -> None:
    """Every block call (`_block_calls`) returns exactly one floating tensor of the shape of the stream it received,
    so the value the next block reads as its stream (`_check_stack_connections`: the blocks connect in sequence) is
    the one the graph feeds back, not a value beside it in a returned structure. Every call is taken to receive its
    stream where the base build's first call did (``leaves``, `_stream_leaves`), so a call whose arguments have
    another structure is refused."""
    for prefix, (positions, structure) in leaves.items():
        for block, arguments, called, output in calls[prefix]:
            if called != structure:
                raise FrontendError(f"stack {prefix!r}: block {block} is called with arguments structured otherwise "
                                    "than the base build's first block call: where it receives its stream is not known "
                                    "(also refused where the first call legitimately differs, e.g. a None cache)")
            shapes = {tuple(arguments[k].shape) for k in positions}
            if len(shapes) != 1:
                raise FrontendError(f"stack {prefix!r}: block {block} receives its stream's argument leaves "
                                    f"{list(positions)} at shapes {sorted(shapes)}, not one stream shape")
            shape = shapes.pop()
            found = {id(t) for t in torch.utils._pytree.tree_leaves(output)
                     if isinstance(t, torch.Tensor) and t.is_floating_point() and tuple(t.shape) == shape}
            if len(found) != 1:
                raise FrontendError(f"stack {prefix!r}: block {block} returns {len(found)} tensors of the stream's "
                                    f"shape {shape}, not one: which the next block reads as the stream is not known")


def _check_families_consumed(models: list[nn.Module], attached: set[str]) -> None:
    """Every declared buffer family names a module buffer an op reads (a mistyped or unread key is an error)."""
    declared = {key for model in models for key in getattr(model, "tensor_engine_buffer_families", {})}
    buffers = {name for model in models for name, _ in model.named_buffers()}
    if declared - buffers or declared - attached:
        raise FrontendError(f"tensor_engine_buffer_families keys {sorted(declared - buffers)} are not module buffers "
                            f"and keys {sorted(declared & buffers - attached)} are read by no traced op")


def _check_batch_unsplit(graph: Graph) -> None:
    """No recorded view splits the batch into several axes: the split's extent is not recorded, so it neither replays
    nor derives (a more specific refusal on the way, e.g. a fixed score table, is raised first)."""
    for op in graph.ops:
        if "physical_shape" in op.attrs and list(op.attrs["physical_shape"]).count("batch") > 1:
            raise FrontendError(f"{op.output.name}: a view splitting the batch into several axes is not modelled (the "
                                "split's extent is not recorded)")


def _sharing_key(outside: Mapping[str, frozenset[str]], name: str) -> str:
    """Parameter ``name`` with its stack block's index elided."""
    member = stack_member(outside, name)
    return name if member is None else child_path(member[0], "*") + name[len(child_path(*member)):]


def _sharing(model: nn.Module, outside: Mapping[str, frozenset[str]],
             identity: Callable) -> dict[str, set[tuple[str, ...]]]:
    """Each parameter name (`_sharing_key`, unparametrized) -> the name tuples of the tensors (by ``identity``) it names."""
    tensors: dict[Any, list[str]] = {}
    for name, parameter in model.named_parameters(remove_duplicate=False):
        tensors.setdefault(identity(parameter), []).append(_sharing_key(outside, original_parameter_name(name)))
    out: dict[str, set[tuple[str, ...]]] = {}
    for names in tensors.values():
        for name in names:
            out.setdefault(name, set()).add(tuple(sorted(names)))
    return out


def _parameter_fact(model: nn.Module, sharing: Mapping[str, set], common: set, outside: Mapping[str, frozenset[str]],
                    name: str, fact: str):
    """``model``'s parameter ``name``'s ``fact`` (`Reads.parameter`): its requires_grad, or the names of ``common``
    (those every build holds: a fold holds only the modules its graph calls) sharing its tensor (``sharing``, its
    `_sharing`); None where it has no such parameter."""
    if fact == "requires_grad":
        parameter = dict(model.named_parameters(remove_duplicate=False)).get(name)
        return None if parameter is None else parameter.requires_grad
    tensors = sharing.get(_sharing_key(outside, name))
    return None if tensors is None else sorted(tuple(n for n in names if n in common) for names in tensors)


def _check_parameter_sharing(builds: Mapping[str, nn.Module], outside: Mapping[str, frozenset[str]]) -> None:
    """Every build reads the same parameter names as one storage and as one `nn.Parameter` (aliases and owners are
    derived from the base build); names in a stack block are compared with the block index elided."""
    def shown(tensors: set[tuple[str, ...]], kind: str) -> str:
        return " and ".join(f"its own {kind}" if len(names) == 1 else f"one {kind} with {', '.join(names)}"
                            for names in sorted(tensors))

    (base_label, base), *others = builds.items()
    for identity, kind in _IDENTITIES:
        reference = _sharing(base, outside, identity)
        for label, model in others:
            found = _sharing(model, outside, identity)
            name = next((n for n in sorted(reference.keys() & found.keys()) if reference[n] != found[n]), None)
            if name is not None:
                raise FrontendError(f"parameter {name!r} is {shown(reference[name], kind)} in {base_label} but "
                                    f"{shown(found[name], kind)} in {label}: parameter sharing must be the same in "
                                    "every build")


def canonical_graph(model: nn.Module, inputs: tuple, *,
                    use_export: bool = False) -> tuple[fx.GraphModule, dict[str, Any]]:
    """The FX graph of ``model`` on ``inputs`` with every value-identical rewrite the trace applies, and its node
    values (`_canonical`). The trace and the module measurements execute this one graph."""
    gm = _symbolic_trace(model, inputs, use_export=use_export)
    return gm, _canonical(gm, model, inputs)


def _canonical(gm: fx.GraphModule, model: nn.Module, inputs: tuple) -> dict[str, Any]:
    """``gm``'s node values on ``inputs`` after rewriting ``model``'s trace ``gm`` in place to the canonical forms the
    builder reads; ``model``'s buffers as they were."""
    _refold_convolutions(gm, model)
    canonical_functionals(gm)
    canonical_addmm(gm)
    positional_shapes(gm)
    parameter_matmuls_as_linear(gm)
    canonical_activations(gm)
    for node in gm.graph.nodes:
        if node.op == "call_function" and _is_pad_target(node.target):
            pad = node.args[1]
            if any(type(amount) is bool for amount in (pad if isinstance(pad, (tuple, list)) else (pad,))):
                raise FrontendError(f"{node.name}: F.pad requires integer padding")
    with _state_restored(model):      # its record passes leave running statistics and route state as they were
        record = _record(gm, inputs)
        for canonical in (canonical_maps, out_of_place_augmented, slice_writes_as_cat):
            if canonical(gm, Recorded(record)):
                record = _record(gm, inputs)
        summed_stacks_promote_nothing(gm, Recorded(record))
        for canonical in (canonical_routes, _canonical_norms, canonical_depth_to_space, parameter_splits_as_indexing,
                          parameter_repeats_as_broadcast, _explicit_broadcast_ranks):
            if canonical(gm, Recorded(record)):
                record = _record(gm, inputs)
    return record


@contextlib.contextmanager
def _state_restored(model: nn.Module):
    """Each module's registered buffers, parameters and submodules as they were: a None slot (a lazy cache) None again,
    a name registered during the run removed, a reassigned one put back, each initialised tensor's value and shape
    restored (running statistics, route state, a ``max_norm`` table renormalised in place; through `.data`, no version
    bump). Kept as the run left them: plain attributes, and a lazy module materialised in place (its class change is not
    undone)."""
    slots = [(store, dict(store)) for module in model.modules()
             for store in (module._buffers, module._parameters, module._modules)]
    values = [(tensor, tensor.detach().clone()) for _, saved in slots for tensor in saved.values()
              if isinstance(tensor, torch.Tensor) and not isinstance(tensor, UninitializedTensorMixin)]
    try:
        yield
    finally:
        for store, saved in slots:
            store.clear()
            store.update(saved)
        for tensor, value in values:
            if tensor.shape == value.shape:
                tensor.data.copy_(value)        # the same storage: views of it stay views
            else:
                tensor.data = value


def owned_inputs(inputs: tuple, module: nn.Module) -> tuple:
    """``inputs`` on copies of their storages, laid out as they were, but ``module``'s (`_copied_storage`): a run writing
    into them leaves the caller's as they were. A tensor a pytree does not reach (in a dataclass) is kept."""
    kept = storages([*module.parameters(), *module.buffers()])
    copies, memo = {}, {}

    def owned(x):
        if not isinstance(x, torch.Tensor):
            return x
        if id(x) not in memo:      # the inputs hold ``x``: its id is not reused meanwhile
            memo[id(x)] = _copied_storage(x, copies, kept)
        return memo[id(x)]
    return torch.utils._pytree.tree_map(owned, inputs, is_leaf=lambda value: isinstance(value, torch.Size))


def _copied_storage(x: torch.Tensor, copies: dict, kept: set) -> torch.Tensor:
    """``x`` on a copy of its storage (one per storage in ``copies``; ``kept`` ones not copied), with its sizes, strides,
    offset, conjugate and negative bits; a subclass, quantized or non-strided tensor a clone (its strides may differ:
    no carrier holds it, `input_signature`)."""
    if type(x) not in (torch.Tensor, nn.Parameter) or x.layout != torch.strided or x.is_quantized:
        return x.detach().clone().requires_grad_(x.requires_grad)
    if (key := (x.device, x.untyped_storage().data_ptr())) in kept:
        return x
    storage = copies.setdefault(key, x.untyped_storage().clone())
    view = torch.empty(0, dtype=x.dtype, device=x.device).set_(storage, x.storage_offset(), x.shape, x.stride())
    view = torch._neg_view(view) if x.is_neg() else view
    view = view.conj() if x.is_conj() else view
    return nn.Parameter(view, x.requires_grad) if type(x) is nn.Parameter else view.requires_grad_(x.requires_grad)


def _record(gm: fx.GraphModule, inputs: tuple) -> dict[str, Any]:
    """Every node's value on ``inputs`` (`owned_inputs`), the caller's ``max_norm`` tables restored after the run
    (`_tables_restored`)."""
    recorder = _Recorder(gm)
    with torch.no_grad(), _tables_restored([recorder]):
        recorder.run(*owned_inputs(inputs, gm))
    return recorder.values


@contextlib.contextmanager
def _tables_restored(recorders: list[_Recorder]):
    """Runs the recorders without keeping ``max_norm``'s in-place renormalisation of the caller's tables: the builder
    reads their init and the graph check starts from unclipped rows. Gradients and buffers the runs change are not
    restored."""
    try:
        yield
    finally:
        for recorder in recorders:
            recorder.restore()


def _stack_layer(traced: Traced, name: str, members: Mapping[str, tuple[str, ...]] | None = None) -> int:
    """The concrete repeated-block index represented by a module parameter name."""
    found = stack_member(traced.stack_outside, name)
    if found is None:
        return 0
    prefix, member = found
    ordered = (members or traced.stack_members).get(prefix, ())
    if member not in ordered:
        raise FrontendError(f"stack {prefix!r}: parameter {name!r} belongs to unmapped member {member!r}")
    return ordered.index(member)


def _concrete_stack_members(traced: Traced, gm: fx.GraphModule) -> dict[str, tuple[str, ...]]:
    """Stack blocks in concrete FX execution order, not registration order."""
    order: dict[str, list[str]] = {prefix: [] for prefix in traced.stacks}
    for node in gm.graph.nodes:
        paths = [str(node.target)] if node.op in ("call_module", "get_attr") else []
        paths += [str(path) for path in node.meta.get("nn_module_stack", {})]
        for path in paths:
            member = stack_member(traced.stack_outside, path)
            if member is not None and member[1] not in order[member[0]]:
                order[member[0]].append(member[1])
    for prefix, members in order.items():
        if not members:
            raise FrontendError(f"stack {prefix!r}: no executed parameterized members in the concrete model")
    return {prefix: tuple(members) for prefix, members in order.items()}


def _stored_reshaped(traced: Traced, engine, name: str) -> bool:
    """Whether the engine stores parameter ``name`` reshaped from the module's (a conv or broadcast layout, not read
    through a parameter map in the module's own layout)."""
    return traced.parameter_layouts.get(name) in ("conv", "broadcast") and not any(
        op.param is not None and op.param.name == name and op.attrs.get("raw_parameter_view")
        for op in engine.graph.ops)


def _load_check_parameters(traced: Traced, model: nn.Module, engine,
                           members: Mapping[str, tuple[str, ...]] | None = None) -> dict[str, torch.Tensor]:
    """Copy module leaves into their engine copies, including repeated and aliased parameters."""
    parameters = {original_parameter_name(name): value
                  for name, value in model.named_parameters(remove_duplicate=False)}
    with torch.no_grad():
        for key, target in engine.params.items():
            engine_name, layer_text = key.rsplit("__", 1)
            layer = int(layer_text)
            candidates = [name for name in parameters if traced.engine_name(name) == engine_name
                          and _stack_layer(traced, name, members) == layer]
            if not candidates:
                raise FrontendError(f"graph check: no module parameter maps to {key!r}")
            raw_values = [parameters[name] for name in candidates]
            if any(value.shape != raw_values[0].shape or not torch.equal(value, raw_values[0])
                   for value in raw_values[1:]):
                raise FrontendError(f"graph check: aliases for {key!r} do not hold equal values")
            value = parameters[candidates[0]]
            if _stored_reshaped(traced, engine, engine_name):
                value = value.reshape(target.shape)
            if value.shape != target.shape:
                raise FrontendError(f"graph check: parameter {candidates[0]!r} has shape {tuple(value.shape)}, "
                                    f"but the graph stores {tuple(target.shape)}")
            if target.dtype != value.dtype or target.device != value.device:
                target.data = torch.empty_like(value)
            target.copy_(value)
    return parameters


def _load_check_buffers(traced: Traced, model: nn.Module, engine,
                        members: Mapping[str, tuple[str, ...]] | None = None) -> None:
    buffers = dict(model.named_buffers(remove_duplicate=False))
    with torch.no_grad():
        for (graph_name, layer), storage in engine._fixed_buffer_names.items():
            # a buffer outside every stack (e.g. a rotary frequency buffer on the top module) serves every layer
            candidates = [name for name in buffers if traced.engine_name(name) == graph_name
                          and (_stack_layer(traced, name, members) == layer
                               or stack_member(traced.stack_outside, name) is None)]
            if not candidates:
                raise FrontendError(f"graph check: no module buffer maps to {graph_name!r} at layer {layer}")
            values = [buffers[name] for name in candidates]
            if any(value.shape != values[0].shape or not torch.equal(value, values[0]) for value in values[1:]):
                raise FrontendError(f"graph check: aliases for buffer {graph_name!r} at layer {layer} "
                                    "do not hold equal values")
            value = values[0]
            setattr(engine, storage, value.detach().clone())


def _build_check_graph(traced: Traced, model: nn.Module, ratios: Mapping[str, float] | None = None,
                       gm: fx.GraphModule | None = None, engine=None):
    """The check's engine model of ``traced`` at ``ratios`` (``engine``: one `_graph_engine` made) holding ``model``'s
    parameters and buffers, and those parameters."""
    engine = _graph_engine(traced, ratios) if engine is None else engine
    members = _concrete_stack_members(traced, gm) if gm is not None and traced.stacks else None
    _load_check_buffers(traced, model, engine, members)
    return engine, _load_check_parameters(traced, model, engine, members)


def _graph_engine(traced: Traced, ratios: Mapping[str, float] | None):
    from .torch_model import GraphModel, Shape
    from . import roles

    # Roles are not derived: the check graph is multi-axis and a projection's roles are not its roles.
    rules = {name: Rule(name, "check", ONE, ONE, ONE if param.trainable else None,
                        ONE if param.trainable else None, role=None, stock=None,
                        status=Status.STEPPED if param.trainable else Status.FROZEN)
             for name, param in traced.graph.params.items()}
    base = {name: size for name, size in traced.base_sizes.items() if name in traced.graph.dims}
    blocks = {stream: 1 for stream in roles.blocks(traced.graph)}
    ratios = ratios or {axis: 1.0 for axis in set(traced.bases) | set(traced.stacks.values())}
    engine = GraphModel(traced.graph, None, rules, Shape(base, ratios, blocks)).double()
    engine.factors = {op.output.name: 1.0 for op in traced.graph.free_scales}
    # each numeric constant at the forward's own law (`Traced.numeric_laws`), as the build executes it
    engine.numeric_scales = {key: (Mono.from_dict(law), "the forward's traced law")
                             for key, law in traced.numeric_laws.items()}
    return engine


def _run_check_graph(traced: Traced, model: nn.Module, engine, inputs: tuple, gm: fx.GraphModule,
                     recorded: Mapping[str, Any]):
    states = generator_states()
    engine_outputs = _engine_outputs(traced, engine, inputs, gm, recorded)
    restore_generators(states)
    return _module_outputs(model, inputs, gm, recorded), engine_outputs


def _engine_outputs(traced: Traced, engine, inputs: tuple, gm: fx.GraphModule, recorded: Mapping[str, Any]) -> list:
    placeholders = [node.name for node in gm.graph.nodes if node.op == "placeholder"]
    given = dict(zip(placeholders, inputs))
    for graph_name, node_name in traced.integer_inputs.items():
        graph_input = traced.graph.tensors[graph_name]
        ids = given[node_name] if node_name in given else recorded[node_name]
        size = engine.shape.size(traced.graph, graph_input.dims[0].name)
        given[graph_name] = torch.nn.functional.one_hot(ids.long(), size).to(torch.float64)
    given.update({tensor.name: recorded[tensor.name] for tensor in traced.graph.tensors.values()
                  if tensor.producer is None and tensor.name not in given and tensor.name in recorded})
    try:
        for name, (node_name, dimensions) in traced.generated_inputs.items():
            value = recorded[node_name]
            tokens = torch.zeros(tuple(value.shape[k] for k in dimensions), dtype=torch.long, device=value.device)
            tensor = traced.graph.tensors[name]
            given[name] = ops.ENCODINGS[tensor.encoding].build(
                tokens, engine.shape.size(traced.graph, tensor.dims[0].name)).to(torch.float64)
        graph_inputs = {tensor.name for tensor in traced.graph.tensors.values() if tensor.producer is None}
        given = {name: value for name, value in given.items() if name in graph_inputs}
        with _RowMajorDropout():
            outputs, values = engine(None, inputs=given, record=True, retain_grad=True)
    except Exception as exc:
        raise FrontendError(f"graph check could not run an engine op: {exc}") from exc
    engine_outputs = []
    for tensor in traced.graph.return_inputs:
        if tensor in traced.graph.loss_inputs:
            out = outputs[traced.graph.loss_inputs.index(tensor)]
            folded = traced.objective_reduction is not None and tensor is traced.graph.return_inputs[0]
            engine_outputs.append(getattr(out, traced.objective_reduction)() if folded else out)
        elif tensor.producer is None:
            engine_outputs.append(given[tensor.name])
        else:
            engine_outputs.append(values[tensor.name][-1])
    return engine_outputs


def _module_outputs(model: nn.Module, inputs: tuple, gm: fx.GraphModule, recorded: Mapping[str, Any]) -> list:
    # the gradient check's cancellation bound can differentiate this output twice (only past the relative bound); the
    # fused SDPA kernels have no double backward on some torch versions, and the math kernel computes the same function
    replay = _ReplayedDraws([recorded[node.name] for node in gm.graph.nodes
                             if op_key(node) in DATA_DRAWS])
    try:
        with sdpa_kernel(SDPBackend.MATH), replay, _RowMajorDropout():
            output = model(*inputs)
    except RuntimeError as exc:
        raise FrontendError(f"graph check could not run the module in float64: {exc}") from exc
    if replay.draws:
        raise FrontendError(f"graph check: the module did not make {len(replay.draws)} of its traced random draws")
    return list(output) if isinstance(output, (tuple, list)) else [output]


def _compare_check_outputs(module_outputs, engine_outputs) -> None:
    if len(module_outputs) != len(engine_outputs):
        raise FrontendError(f"graph check returned {len(engine_outputs)} tensors, module returned {len(module_outputs)}")
    global_scale = max((float(output.detach().abs().max()) for output in module_outputs), default=0.0)
    for module_output, engine_output in zip(module_outputs, engine_outputs):
        _compare_check_tensor(module_output, engine_output, "output", global_scale)


class _Float64(torch.overrides.TorchFunctionMode):
    """Runs torch in float64 whatever precision a call asks for: a floating dtype it names is read as float64 and a
    precision cast (``float``, ``half``, ``bfloat16``) as ``double``. A model's hard-coded single-precision steps and
    the dtypes its trace wrote down (a cast to ``self.dtype``) then compute alike in its float64 copy and its graph's."""
    CASTS = (torch.Tensor.float, torch.Tensor.half, torch.Tensor.bfloat16)

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func in self.CASTS:
            return args[0].double()

        def promoted(a):
            return torch.float64 if isinstance(a, torch.dtype) and a.is_floating_point else a
        return func(*map(promoted, args), **{key: promoted(a) for key, a in (kwargs or {}).items()})


def _same_outputs(expected: list, computed: list) -> Passed:
    """Whether a graph's float64 outputs ``computed`` are its model's ``expected``: floating tensors within the graph
    check's band (`_compare_check_outputs`), anything else (an empty one included) exactly."""
    if len(expected) != len(computed) or any(
            type(e) is not type(c) or isinstance(e, torch.Tensor) and e.dtype != c.dtype
            for e, c in zip(expected, computed)):
        return False
    floating = [isinstance(e, torch.Tensor) and e.is_floating_point() and e.numel() > 0 for e in expected]
    try:
        _compare_check_outputs(*([x for x, banded in zip(outputs, floating) if banded]
                                 for outputs in (expected, computed)))
    except FrontendError:
        return False
    return all(torch.equal(e, c) if isinstance(e, torch.Tensor) else e == c
               for e, c, banded in zip(expected, computed, floating) if not banded)


CHECK_SEED = 1729       # the graph check's draws


def _flat(gradient: torch.Tensor | None, like: torch.Tensor) -> torch.Tensor:
    """A gradient flattened, zero where autograd reached no use of its parameter (None)."""
    return torch.zeros_like(like) if gradient is None else gradient.reshape(-1).to(like.dtype)


@dataclass
class _CheckRun:
    """One graph check's float64 module and graph and what they ran on; the module's draws are those of the seed the
    check sets. ``start``: copies of both taken before the check's forward (which can change them: a ``max_norm``
    table renormalised in place)."""
    traced: Traced
    model: nn.Module
    engine: Any
    start: tuple[nn.Module, Any]
    inputs: tuple
    gm: fx.GraphModule
    recorded: Mapping[str, Any]
    devices: list[int]

    def emulated(self, projection: torch.Tensor, parameters: list, inputs: list, seed: int,
                 lost: int) -> tuple[dict, dict]:
        """The module's gradients by ``projection`` (by parameter id) and the graph's (by engine key), and both's for
        ``inputs`` (by id), under `roundoff.Emulated` with ``seed`` and ``lost`` bits, on copies of both as their
        check runs started, with those runs' draws."""
        module, graph = copy.deepcopy(self.start)
        own = {id(tensor): name for name, tensor in self.model.named_parameters(remove_duplicate=False)}
        copied = dict(module.named_parameters(remove_duplicate=False))
        keys = [key for key, tensor in graph.params.items() if tensor.requires_grad]

        def seeded(outputs):
            with torch.random.fork_rng(devices=self.devices):
                _manual_seed(CHECK_SEED)
                return outputs()

        module_gradients = roundoff.emulated_gradients(
            lambda: seeded(lambda: _module_outputs(module, self.inputs, self.gm, self.recorded)), projection,
            [copied[own[id(parameter)]] for parameter in parameters] + inputs, seed, lost)
        graph_gradients = roundoff.emulated_gradients(
            lambda: seeded(lambda: _engine_outputs(self.traced, graph, self.inputs, self.gm, self.recorded)),
            projection, [graph.params[key] for key in keys] + inputs, seed, lost)
        return (dict(zip([*map(id, parameters), *map(id, inputs)], module_gradients)),
                dict(zip([*keys, *map(id, inputs)], graph_gradients)))


def _compare_check_gradients(traced: Traced, parameters, engine, module_outputs, engine_outputs,
                             members: Mapping[str, tuple[str, ...]] | None, inputs: tuple,
                             run: _CheckRun) -> None:
    module_output = torch.cat([output.reshape(-1) for output in module_outputs])
    engine_output = torch.cat([output.reshape(-1) for output in engine_outputs])
    dtype = torch.promote_types(module_output.dtype, engine_output.dtype)

    generator = torch.Generator(device=module_output.device).manual_seed(1729)
    scale = math.sqrt(module_output.numel())
    projections = [torch.ones_like(module_output, dtype=dtype) / scale,
                   torch.randn(module_output.shape, dtype=dtype, device=module_output.device,
                               generator=generator) / scale]
    for index, projection in enumerate(projections):
        projection.requires_grad_(True)
        for parameter in parameters.values():
            parameter.grad = None
        engine.zero_grad(set_to_none=True)
        trainable = [parameter for parameter in parameters.values() if parameter.requires_grad]
        differentiable = [value for value in inputs if isinstance(value, torch.Tensor) and value.requires_grad]
        for value in differentiable:
            value.grad = None
        differentiated = trainable if module_output.requires_grad else []
        targets = differentiated + differentiable

        def module_gradients_of(create_graph: bool, projection=projection, targets=targets):
            try:
                return torch.autograd.grad((module_output.to(dtype) * projection).sum(), targets, retain_graph=True,
                                           create_graph=create_graph, allow_unused=True) if targets else []
            except RuntimeError as exc:
                raise FrontendError(f"graph check could not differentiate the module's gradients: {exc}") from exc

        def differentiable_gradients(targets=targets):
            return dict(zip(map(id, targets), module_gradients_of(True)))

        def emulated(projection=projection, differentiated=differentiated, differentiable=differentiable):
            return {lost: [run.emulated(projection.detach(), differentiated, differentiable, seed, lost)
                           for seed in roundoff.seeds(lost)] for lost in roundoff.PRECISIONS}

        gradients = module_gradients_of(False)
        module_gradients = dict(zip((id(parameter) for parameter in differentiated), gradients))
        module_inputs = gradients[len(differentiated):]
        if engine_output.requires_grad:
            (engine_output.to(dtype) * projection).sum().backward(retain_graph=index == 0)
        engine_inputs = [value.grad for value in differentiable]
        _compare_one_projection_gradients(traced, parameters, engine, members, projection, module_gradients,
                                          differentiable_gradients, emulated,
                                          list(zip(differentiable, module_inputs, engine_inputs)))


def _no_gradient(a: torch.Tensor | None, b: torch.Tensor | None) -> bool:
    """Whether neither side has a gradient: no autograd path (None) on one, None or exactly zero on the other."""
    return (a is None or b is None) and (a is None or not torch.count_nonzero(a)) and (
        b is None or not torch.count_nonzero(b))


def _compare_one_projection_gradients(traced: Traced, parameters, engine,
                                      members: Mapping[str, tuple[str, ...]] | None, projection,
                                      gradients, differentiable_gradients: Callable[[], dict],
                                      emulated: Callable[[], dict[int, list[tuple[dict, dict]]]],
                                      inputs: list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]]
                                      ) -> None:
    """Compare each parameter's and each of ``inputs``' gradients (input, module's, graph's) within roundoff
    (`_within_roundoff`): the module's gradients by id (``gradients``; with their graph, ``differentiable_gradients``),
    the graph's parameters' in ``engine``, ``emulated``'s runs keyed alike (an input by id on both sides)."""
    def dense(gradients):
        return {key: value.to_dense() if value is not None and value.layout != torch.strided else value
                for key, value in gradients.items()}

    gradients, graphed, runs = dense(gradients), {}, {}

    def graphed_of(target):
        if not graphed:
            graphed.update(dense(differentiable_gradients()))
        return graphed[id(target)]

    def samples(target, key):
        def of(differences):
            runs.update(runs or {lost: [(dense(module), dense(graph)) for module, graph in drawn]
                                 for lost, drawn in emulated().items()})
            return tuple([_flat(module.get(id(target)), differences) - _flat(graph.get(key), differences)
                          for module, graph in runs[lost]] for lost in roundoff.PRECISIONS)
        return of

    global_scale = max((float(gradient.detach().abs().max()) for gradient in gradients.values()
                        if gradient is not None), default=0.0)
    compared: set[tuple[str, int]] = set()
    for name, parameter in parameters.items():
        engine_name = traced.engine_name(name)
        layer = _stack_layer(traced, name, members)
        identity = (engine_name, layer)
        if identity in compared:
            continue
        compared.add(identity)
        key = engine.key(engine_name, layer)
        if key not in engine.params or not parameter.requires_grad:
            continue
        graph_gradient = engine.params[key].grad
        if graph_gradient is not None and _stored_reshaped(traced, engine, engine_name):
            graph_gradient = graph_gradient.reshape_as(parameter)
        if graph_gradient is not None and graph_gradient.shape != parameter.shape:
            raise FrontendError(f"graph check: parameter gradient {name!r} has shape {tuple(parameter.shape)}, "
                                f"but the graph gradient has {tuple(graph_gradient.shape)}")
        _within_roundoff(f"parameter gradient differs for {name!r}", gradients.get(id(parameter)), graph_gradient,
                         global_scale, lambda parameter=parameter: graphed_of(parameter), projection,
                         samples(parameter, key))
    for index, (value, expected, actual) in enumerate(inputs):
        _within_roundoff(f"input gradient for input {index} differs", expected, actual,
                         max(1.0, float(expected.detach().abs().max())) if expected is not None else 0.0,
                         lambda value=value: graphed_of(value), projection, samples(value, id(value)))


def _within_roundoff(what: str, expected, actual, global_scale: float, graphed: Callable[[], torch.Tensor],
                     projection: torch.Tensor, samples: Callable[[torch.Tensor], tuple]) -> None:
    """Refuse a module gradient ``expected`` and a graph gradient ``actual`` that differ past roundoff, entrywise. A
    well-conditioned entry is held to the relative and global budget (1e-8 relative: a smaller real mismatch passes).
    Past it, the cancellation bound (which differentiates the module's gradient by the projection, so it is recomputed
    with its graph, ``graphed``) admits the final reduction's roundoff; an entry past that too is accepted only if
    precision scaling explains it as roundoff (`roundoff.explained` on the module-graph differences of the emulated
    runs, ``samples``, made once): there a real mismatch within `roundoff.window` estimated sigmas of its roundoff passes
    (19 for one entry examined, more for more)."""
    if _no_gradient(expected, actual):
        return
    if expected is None or actual is None:
        raise FrontendError(f"graph check {what} (max abs difference inf)")
    differences = (expected - actual).abs()
    difference = float(differences.detach().max())
    budget = 1e-8 * expected.abs() + 1e-12 * global_scale
    if not math.isfinite(difference):
        raise FrontendError(f"graph check {what} (max abs difference {difference:.3g})")
    if not torch.any(differences > budget):
        return
    try:
        expected = graphed().reshape(-1)
    except FrontendError as exc:
        raise FrontendError(f"graph check {what} (max abs difference {difference:.3g}) and the cancellation bound "
                            f"needs a double backward: {exc}") from exc
    # flat and contiguous: a gradient's layout (e.g. a transposed weight's) would make `reshape` a copy and drop the
    # per-entry bound written into it
    differences = (expected - actual.reshape(-1)).abs()
    budget = (1e-8 * expected.abs() + 1e-12 * global_scale).contiguous()
    explained, over = None, torch.nonzero(differences > budget).flatten().tolist()
    for entry in over:
        contributions = torch.autograd.grad(expected[entry], projection, retain_graph=True)[0] * projection
        # Sum absolute backward operands before cancellation, with a reduction roundoff bound.
        count = contributions.numel()
        epsilon = torch.finfo(contributions.dtype).eps
        budget[entry] += count * epsilon / (1 - count * epsilon) * contributions.detach().abs().sum()
        if differences[entry] > budget[entry] and explained is None:
            explained = roundoff.explained(differences, *samples(differences), len(over))
            budget[explained] = math.inf        # this gradient's budget, for this projection
        if differences[entry] > budget[entry]:
            raise FrontendError(f"graph check {what} (max abs difference {difference:.3g})")


def _exact_record(gm: fx.GraphModule, inputs: tuple) -> dict[str, Any]:
    """Every node's value with the module and floating inputs (`owned_inputs`) in float64 (`_FloatDtype`)."""
    recorder, owned = _Recorder(copy.deepcopy(gm).double()), owned_inputs(inputs, gm)    # copied in their own dtype
    with torch.no_grad(), _FloatDtype():
        recorder.run(*(value.double() if isinstance(value, torch.Tensor) and value.is_floating_point() else value
                       for value in owned))
    return recorder.values


# the dropout family as a torch function mode sees it: the functional forms and the torch functions
_MASKED = (F.dropout, F.dropout1d, F.dropout2d, F.dropout3d, F.alpha_dropout, F.feature_alpha_dropout,
           torch.dropout, torch.alpha_dropout, torch.feature_dropout, torch.feature_alpha_dropout)
_MASKED_INPLACE = (torch.dropout_, torch.alpha_dropout_, torch.feature_dropout_, torch.feature_alpha_dropout_)


class _RowMajorDropout(torch.overrides.TorchFunctionMode):
    """Draw each dropout mask over a row-major copy of its input: torch fills a mask in its input's memory order, which
    the graph's executed strides need not share with the module's (a fused norm returns a contiguous tensor, the
    graph's entrywise norm keeps its input's strides), so the same draw would land on other coordinates."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        if func not in _MASKED and func not in _MASKED_INPLACE:
            return func(*args, **kwargs)
        x, rest = (args[0], args[1:]) if args else (kwargs.pop("input"), ())
        if x.is_contiguous():
            return func(x, *rest, **kwargs)
        output = func(x.contiguous(), *rest, **kwargs)
        # the functional forms' `inplace` arrives as a keyword (handle_torch_function passes their options by name)
        return x.copy_(output) if func in _MASKED_INPLACE or kwargs.get("inplace") else output


class _FloatDtype(torch.overrides.TorchFunctionMode):
    """Compute in one floating dtype through explicit floating casts and dtypes (e.g. a norm computed in float32):
    the graph models casts as identity, so a float64 check compares the function, not the module's rounding. Inside a
    leaf function (`_leaf_functions`, executed whole by the graph, e.g. a certified float32 cap) dtypes are kept."""
    CASTS = {torch.Tensor.to, torch.Tensor.float, torch.Tensor.half, torch.Tensor.bfloat16, torch.Tensor.type,
             torch.Tensor.type_as}

    def __init__(self, dtype: torch.dtype = torch.float64):
        super().__init__()
        self.dtype = dtype
        self.leaves = {fn.__code__ for fn in _leaf_functions()}

    def __enter__(self):
        self.entry = sys._getframe(1)
        return super().__enter__()

    def __exit__(self, *exc):
        self.entry = None
        return super().__exit__(*exc)

    def in_leaf(self) -> bool:
        """Whether a leaf function runs inside the ``with`` block (the frames above it are not searched)."""
        frame = inspect.currentframe()
        while frame is not None and frame is not self.entry:
            if frame.f_code in self.leaves:
                return True
            frame = frame.f_back
        return False

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if self.in_leaf():
            return func(*args, **(kwargs or {}))
        kwargs = dict(kwargs or {})
        if isinstance(kwargs.get("dtype"), torch.dtype) and kwargs["dtype"].is_floating_point:
            kwargs["dtype"] = self.dtype
        result = func(*args, **kwargs)
        if not isinstance(result, torch.Tensor) or not result.is_floating_point() or result.dtype == self.dtype:
            return result
        if func in self.CASTS:
            return args[0].to(device=result.device, dtype=self.dtype)
        floating = []
        torch.utils._pytree.tree_map(lambda value: floating.append(value) if isinstance(value, torch.Tensor)
                                     and value.is_floating_point() else None, (args, kwargs))
        return result if floating else result.to(self.dtype)      # a factory in the default dtype


class _ReplayedDraws(_FloatDtype):
    """`_FloatDtype` with the module's random draws (`random_draw`'s) replaced, in order, by the traced ones the graph
    reads as inputs, so module and graph see one draw and the RNG of the module's other draws (dropout) is untouched."""
    def __init__(self, draws: list[torch.Tensor]):
        super().__init__()
        self.draws = list(draws)

    def __torch_function__(self, func, types, args=(), kwargs=None):
        key = call_key("call_function", func)
        if key not in DATA_DRAWS or self.in_leaf():
            return super().__torch_function__(func, types, args, kwargs)
        if not self.draws:
            raise FrontendError(f"graph check: the module draws {key} more often than its trace")
        drawn = self.draws.pop(0)
        if key == "normal_":
            return args[0].copy_(drawn)
        return drawn.to(self.dtype, copy=True)


def _check_graph(traced: Traced, model: nn.Module, inputs: tuple, gm: fx.GraphModule,
                 recorded: Mapping[str, Any], ratios: Mapping[str, float] | None = None, at_init: bool = True) -> None:
    """Compare every returned tensor and each return's joint deterministic projection gradient with the module's
    constant parameters redrawn (`_redrawn_constants`), and, ``at_init``, also at its parameters as they are."""
    devices = sorted({value.device.index for value in inputs
                      if isinstance(value, torch.Tensor) and value.is_cuda})
    try:
        check_model = copy.deepcopy(model)
    except Exception as exc:
        raise FrontendError(f"graph check could not copy the module for float64 execution: {exc}") from exc
    for name, parameter in check_model.named_parameters():
        if not parameter.is_floating_point():
            raise FrontendError(f"graph check cannot convert parameter {name!r} with dtype {parameter.dtype} to float64")
    for name, buffer in check_model.named_buffers():
        if buffer.is_complex():
            raise FrontendError(f"graph check cannot convert buffer {name!r} with dtype {buffer.dtype} to float64")
    for index, value in enumerate(inputs):
        if isinstance(value, torch.Tensor) and value.is_complex():
            raise FrontendError(f"graph check cannot convert input {index} with dtype {value.dtype} to float64")
    check_model.to(dtype=torch.float64)
    # an input the graph reads only as a feature map (`_Builder.feature_input`) is data: the forward comparison checks
    # the map, and no gradient flows to it in the graph
    graph_inputs = {name for name, tensor in traced.graph.tensors.items() if tensor.producer is None}
    placeholders = [node.name for node in gm.graph.nodes if node.op == "placeholder"]
    if len(placeholders) != len(inputs):
        raise FrontendError(f"graph check: {len(inputs)} inputs for {len(placeholders)} module inputs")
    check_inputs = tuple(value.detach().to(torch.float64).requires_grad_(name in graph_inputs)
                         if isinstance(value, torch.Tensor) and value.is_floating_point()
                         else copy.deepcopy(value) for name, value in zip(placeholders, inputs))
    check_recorded = {name: value.detach().to(torch.float64)
                      if isinstance(value, torch.Tensor) and value.is_floating_point() else value
                      for name, value in recorded.items()}
    redrawn = _redrawn_constants(check_model)
    runs = (check_model,) if redrawn is None else (check_model, redrawn) if at_init else (redrawn,)
    built = _graph_engine(traced, ratios)
    for checked in runs:
        with torch.random.fork_rng(devices=devices):
            with torch.enable_grad():
                members = _concrete_stack_members(traced, gm) if traced.stacks else None
                engine, parameters = _build_check_graph(traced, checked, ratios, gm,
                                                        copy.deepcopy(built) if len(runs) > 1 else built)
                engine.train()
                start = copy.deepcopy((checked, engine))
                _manual_seed(CHECK_SEED)
                module_outputs, engine_outputs = _run_check_graph(
                    traced, checked, engine, check_inputs, gm, check_recorded)
                _compare_check_outputs(module_outputs, engine_outputs)
                _compare_check_constrained_parameters(traced, parameters, engine, members)
                run = _CheckRun(traced, checked, engine, start, check_inputs, gm, check_recorded, devices)
                _compare_check_gradients(traced, parameters, engine, module_outputs, engine_outputs, members,
                                         check_inputs, run)


def _redrawn_constants(model: nn.Module) -> nn.Module | None:
    """A copy of ``model`` with each trainable parameter whose entries are all equal (a zero readout, a ReZero or a
    gate at zero, a norm's unit gain) redrawn from a fixed seed, keeping its sign (the domain of a square root or a log
    it feeds): about a nonzero value by a log-normal factor, from zero by a half-normal draw. So no gradient it
    multiplies or sizes compares only zeros (None: no such parameter); the copy's run checks the graph off the init
    point."""
    constant = [name for name, p in model.named_parameters() if p.requires_grad and p.numel()
                and bool((p == p.reshape(-1)[0]).all())]
    if not constant:
        return None
    redrawn = copy.deepcopy(model)
    generator = torch.Generator().manual_seed(CHECK_SEED)
    tensors = dict(redrawn.named_parameters())
    with torch.no_grad():
        for name in constant:
            p = tensors[name]
            value = float(p.reshape(-1)[0])
            fan = p[0].numel() if p.dim() > 1 else 1
            noise = (torch.randn(p.shape, generator=generator, dtype=p.dtype) / math.sqrt(fan)).to(p.device)
            p.copy_(value * (0.5 * noise).exp() if value else noise.abs())
    return redrawn


def _compare_check_constrained_parameters(traced: Traced, parameters, engine,
                                          members: Mapping[str, tuple[str, ...]] | None) -> None:
    """After the forward pass, a parameter with a norm ball holds exactly the module's renormalised values (so rows the
    module did not look up are untouched in both)."""
    balled = {name for name, param in traced.graph.params.items() if param.ball is not None}
    for name, parameter in parameters.items():
        engine_name = traced.engine_name(name)
        if engine_name not in balled:
            continue
        key = engine.key(engine_name, _stack_layer(traced, name, members))
        stored = engine.params[key].detach().reshape_as(parameter)
        _compare_check_tensor(parameter.detach(), stored, f"constrained parameter {name!r} after the forward pass",
                              max(1.0, float(parameter.detach().abs().max())))


def _compare_check_tensor(module_value: torch.Tensor, graph_value: torch.Tensor, what: str,
                          global_scale: float) -> None:
    dtype = torch.promote_types(module_value.dtype, graph_value.dtype)
    expected, actual = module_value.to(dtype), graph_value.to(dtype)
    equal = module_value.shape == graph_value.shape and torch.all(
        (expected - actual).abs() <= 1e-8 * expected.abs() + 1e-12 * global_scale)
    if not equal:
        difference = math.inf if module_value.shape != graph_value.shape else float(
            (module_value.detach().to(dtype) - graph_value.detach().to(dtype)).abs().max())
        shapes = "" if module_value.shape == graph_value.shape else \
            f"; module shape {tuple(module_value.shape)}, graph shape {tuple(graph_value.shape)}"
        raise FrontendError(f"graph check {what} differs (max abs difference {difference:.3g}{shapes})")


@functools.cache
def _testing_overrides() -> dict:
    """torch's signature stand-ins of its builtins (`torch.overrides.get_testing_overrides`, rebuilt on every call)."""
    return torch.overrides.get_testing_overrides()


def _leaf_functions() -> dict:
    """The plain Python functions the tracer keeps as single nodes: those a primitive traces (`Primitive.traced`) and
    activations defined as Python functions (`activations.ACTIVATIONS`, e.g. a composite router score)."""
    import types
    leaves = dict(traced_functions())
    for fn in ACTIVATION_FUNCTIONS:
        if isinstance(fn, types.FunctionType):
            leaves.setdefault(fn, None)
    return leaves


def parameter_identity(tensor: torch.Tensor) -> tuple:
    """Which parameter a tensor is: its storage address, shape and strides on its device (tied nn.Parameters are one
    object; other views of one storage are other parameters). An empty tensor has no storage: it is its own object."""
    if tensor.numel() == 0:
        return id(tensor),
    return tensor.device, tensor.data_ptr(), tensor.shape, tensor.stride()


def _check_storage_overlap(model: nn.Module) -> None:
    """Refuses two parameters, or a parameter and a buffer, of different identity whose storage byte ranges meet:
    an update to one moves the other, which the derivation reads as independent."""
    spans = {}
    tensors = [(name, p) for name, p in model.named_parameters(remove_duplicate=False)] + [
        (name, b) for name, b in model.named_buffers(remove_duplicate=False) if b is not None]
    for name, tensor in tensors:
        if tensor.numel() == 0:
            continue
        start = tensor.storage_offset() * tensor.element_size()
        end = start + (1 + sum((n - 1) * abs(k) for n, k in zip(tensor.shape, tensor.stride()))) * tensor.element_size()
        spans.setdefault((tensor.device, tensor.untyped_storage().data_ptr()), {}).setdefault(
            parameter_identity(tensor), (name, start, end, isinstance(tensor, nn.Parameter)))
    for held in spans.values():
        for (a, a0, a1, a_param), (b, b0, b1, b_param) in itertools.combinations(sorted(held.values()), 2):
            if (a_param or b_param) and a0 < b1 and b0 < a1:
                raise FrontendError(f"{a} and {b} share storage as different tensors (other shapes, strides or "
                                    "offsets): an update to the parameter moves the other, which the rules read as "
                                    "independent: tie them as one nn.Parameter or give each its own storage")


_IDENTITIES = ((parameter_identity, "storage"), (id, "parameter"))    # a tie by storage, and by `nn.Parameter`


def _data_dependent_branch(error: Exception) -> str | None:
    """The rejection for a forward that branches on a tensor value (torch's graph-break type), naming the ops torch
    reports computing the condition; it is a random draw only if a random op is among them (torch may list only the
    last ops); None for any other error."""
    if getattr(error, "gb_type", None) != "Data-dependent branching":
        return None
    # the report's wording is torch 2.14's ("computed as follows:", one "name = op(...)" line per op, "Hint:")
    report = str(error).split("computed as follows:", 1)[-1].split("Hint:", 1)[0]
    ops = re.findall(r"^\s+\w+ = (\w+)\(", report, re.MULTILINE)
    drawn = RANDOM_DRAWS.intersection(ops)
    cause = "a random draw (e.g. LayerDrop: `if torch.rand([]) < p`)" if drawn else "tensor values"
    computed = (f"torch reports its condition computed by {', '.join(ops)}" if ops
                else "torch's report lists no ops for its condition")
    return (f"the forward branches on {cause}; {computed}: no single graph describes both outcomes, so no trace is "
            "made (trace with the branch off, e.g. in eval mode, or write it without Python control flow)")


def _global_generators() -> list[tuple[Callable, Callable]]:
    """The (get, set) state functions of the global generators a forward may draw from: torch's CPU generator, CUDA's
    once initialised (reading them would initialise it), Python's ``random`` and numpy's; no other device's."""
    generators = [(torch.get_rng_state, torch.set_rng_state), (random.getstate, random.setstate),
                  (np.random.get_state, np.random.set_state)]
    if torch.cuda.is_initialized():
        generators.append((torch.cuda.get_rng_state_all, torch.cuda.set_rng_state_all))
    return generators


def _fingerprint(states: list) -> bytes:
    """Bytes equal for equal generator states (a tensor's pickle depends on its storage; CUDA's is one per device)."""
    def listed(state):
        if isinstance(state, list):
            return [listed(item) for item in state]
        return state.tolist() if isinstance(state, torch.Tensor) else state
    return pickle.dumps([listed(state) for state in states])


def generator_states(listed: list | None = None) -> list:
    """(get, set, state) of each global generator (`_global_generators`), or of those of an earlier ``listed`` (so a
    generator first initialised since is not compared)."""
    return [(get, put, get()) for get, put, *_ in (_global_generators() if listed is None else listed)]


def restore_generators(states: list) -> None:
    """Set each generator of ``states`` (`generator_states`) back to its state there."""
    for _, put, state in states:
        put(state)


def drew(states: list) -> Fired:
    """Whether a generator of ``states`` (`generator_states`) has moved since."""
    return _fingerprint([now for *_, now in generator_states(states)]) != _fingerprint([then for *_, then in states])


def _symbolic_trace(m: nn.Module, inputs: tuple = (), *, use_export: bool = False,
                    leaf_modules: tuple[str, ...] = (), stack_traces: bool = False) -> fx.GraphModule:
    """FX trace (`_fx_trace`) with einsums lowered to matmuls."""
    return einsums_as_matmul(_fx_trace(m, inputs, use_export=use_export, leaf_modules=leaf_modules,
                                       stack_traces=stack_traces), inputs)


@dataclass
class Probes:
    """The builder's inputs from the probe builds (which it reads without changing): `Traced.check_forward` builds them
    again with a target's folds appended."""
    axes: dict
    models: list
    gms: list
    records: list
    exact_records: list
    layouts: dict
    free: dict
    stacks: dict
    outside: dict
    redraw: dict
    pretrained: object
    traced_targets: tuple        # the base build's node targets before the rewrites (`entries`' order)
    traced_names: tuple          # its fx namespace then: (used names, counts)
    traced_carried: dict         # a deeper build's stream positions (`stream_positions`) before the rewrites
    carried: dict                # and after
    objective: Objective | None  # `trace`'s
    witnessed: frozenset         # `_Builder.witnessed`
    # (base-build call, attribute) of a numeric constant -> its exponent per depth axis, read off the deeper build
    # (`_numeric_depths`): a constant of the total depth, the same in every block of one build
    numeric_depths: dict = field(default_factory=dict)

    @functools.cached_property
    def dtype(self) -> torch.dtype | None:
        """The base build's floating parameter dtype (None: none, or several)."""
        dtypes = {p.dtype for p in self.models[0].parameters() if p.is_floating_point()}
        return next(iter(dtypes)) if len(dtypes) == 1 else None

    @functools.cached_property
    def stack_blocks(self) -> dict[str, str]:
        """Each stack's traced block."""
        return {prefix: next(name for name, _ in self.models[0].get_submodule(prefix).named_children()
                             if name not in self.outside[prefix]) for prefix in self.stacks}

    def built(self, models: list, gms: list, records: list, exact_records: list, targets=()) -> "_Builder":
        """A builder run over these builds (the probes', then ``targets``' folds), its readings held to every build
        (`_Builder.check_reads`)."""
        reads = Reads()
        with reads.capturing(gms):
            builder = _Builder(self.axes, models, gms, records, exact_records, self.layouts, self.free, self.stacks,
                               self.outside, _rotary_candidates(gms, models, exact_records), self.redraw,
                               self.carried, self.pretrained, self.objective, targets, reads)
            builder.result.stack_blocks = self.stack_blocks
            builder.witnessed = set(self.witnessed)
            builder.numeric_depths = self.numeric_depths
            builder.run()
            builder.check_reads()
        return builder


def _placed(inputs: tuple, model: nn.Module, traced: torch.dtype | None) -> tuple:
    """The example ``inputs`` on ``model``'s device, those in the probes' parameter dtype ``traced`` in its own (one
    each, if it has; inputs stay as they are where the probes or the target have none or several)."""
    tensors = list(itertools.chain(model.parameters(), model.buffers()))
    devices = {t.device for t in tensors}
    dtypes = {p.dtype for p in model.parameters() if p.is_floating_point()}
    device, dtype = (next(iter(found)) if len(found) == 1 else None for found in (devices, dtypes))

    def place(value):
        if not isinstance(value, torch.Tensor):
            return value
        return value.to(device=device or value.device, dtype=dtype if value.dtype == traced and dtype else None)

    return tuple(torch.utils._pytree.tree_map(place, list(inputs)))


def _deep_copy(value, memo: dict):
    """``copy.deepcopy`` of ``value``, the functions its modules hold copied with their closures (deepcopy shares
    functions), so a closure's module or tensor is the copy's."""
    copied = copy.deepcopy(value, memo)
    for root in copied.values() if isinstance(copied, dict) else [copied]:
        for module in root.modules() if isinstance(root, nn.Module) else ():
            for key, held in list(vars(module).items()):
                vars(module)[key] = _closures_copied(held, memo)
    return copied


def _closures_copied(value, memo: dict, path: frozenset = frozenset()):
    """``value`` (a deep copy's own) with every function it holds, in its lists, dicts, tuples and partials too, copied
    once with its closure: lists and dicts updated in place, so their aliasing stays the copy's."""
    if id(value) in path:
        return value
    path = path | {id(value)}
    if inspect.isfunction(value) and value.__closure__:
        key = ("closure", id(value))
        if key not in memo:
            memo[key] = _closure_copied(value, memo)
        return memo[key]
    if isinstance(value, functools.partial):
        function = _closures_copied(value.func, memo, path)
        return value if function is value.func else functools.partial(function, *value.args, **value.keywords)
    if type(value) in (list, dict):
        for key, item in list(value.items() if isinstance(value, dict) else enumerate(value)):
            value[key] = _closures_copied(item, memo, path)
    elif type(value) is tuple:
        items = tuple(_closures_copied(item, memo, path) for item in value)
        return value if all(new is old for new, old in zip(items, value)) else items
    return value


def _closure_copied(function, memo: dict):
    """``function`` with copies of the values its closure holds (a Python module shared, as its globals are)."""
    cells = tuple(CellType(value if isinstance(value, ModuleType) else copy.deepcopy(value, memo))
                  if (value := _cell(cell)) is not _cell else CellType() for cell in function.__closure__)
    copied = FunctionType(function.__code__, function.__globals__, function.__name__, function.__defaults__, cells)
    copied.__kwdefaults__, copied.__dict__ = function.__kwdefaults__, dict(function.__dict__)
    return copied


def _isolated(model: nn.Module) -> nn.Module:
    """A copy of ``model`` to trace and run without changing it: every tensor and attribute copied (a function's
    closure too: deepcopy shares functions), setup's own multipliers (`setup_runtime.is_setup`) removed and its
    numeric constants back at their traced values (`_setup_writes`); any other parametrization is refused."""
    memo = {id(p): nn.Parameter(p.detach().clone(), requires_grad=p.requires_grad) for p in model.parameters()}
    memo.update((id(value), value.detach().clone()) for module in model.modules() for value in vars(module).values()
                if isinstance(value, torch.Tensor) and not value.is_leaf)      # deepcopy refuses a non-leaf
    try:
        isolated = _deep_copy(model, memo)
    except (TypeError, ValueError, AttributeError, NotImplementedError, RuntimeError, copy.Error) as error:
        raise FrontendError(f"the target cannot be copied to trace it without changing it: {error}") from error
    for path, module in list(isolated.named_modules()):
        if parametrize.is_parametrized(module):
            if not all(is_setup(step) for steps in module.parametrizations.values() for step in steps):
                raise FrontendError(f"{path or 'model'}: torch parametrizations are not traced; check and set up a "
                                    "freshly built target")
            originals = {name: steps.original for name, steps in module.parametrizations.items()}
            # by hand: torch's remove_parametrizations deletes the property from the class the model shares
            module.__class__ = parametrize.type_before_parametrizations(module)
            del module._modules["parametrizations"]
            for name, original in originals.items():
                module.register_parameter(name, original)
    for path, name, traced in _setup_writes(isolated):
        setattr(isolated.get_submodule(path), name, traced)
    for module in isolated.modules():
        for key in [key for key, hook in module._forward_hooks.items() if is_setup(hook)]:
            del module._forward_hooks[key]
    isolated.__dict__.pop(APPLIED, None)
    return isolated


def _setup_writes(model: nn.Module) -> list[tuple[str, str, float]]:
    """The numeric constants setup wrote into ``model`` that still hold its value (`setup_runtime.Applied`): (module
    path, attribute, traced value). One changed since reads as the target's own."""
    applied = getattr(model, APPLIED, None)
    return [(path, name, traced) for path, name, traced, value in (applied.writes if is_setup(applied) else ())
            if getattr(model.get_submodule(path), name) == value]


def _state_digest(model: nn.Module, contents: list | None = None, unread: frozenset[str] = frozenset()) -> bytes:
    """Bytes equal for equal buffers (``unread`` ones' entries aside) and parameter dtypes, shapes, layouts, grad flags
    and sharing (values aside)."""
    digest = hashlib.sha256()
    for name, buffer in model.named_buffers(remove_duplicate=False):
        entries = _entries(buffer, None if name in unread else contents)
        digest.update(repr((name, buffer.dtype, tuple(buffer.shape), entries)).encode())
    parameters = {original_parameter_name(name): (parameter.dtype, tuple(parameter.shape), parameter.requires_grad,
                                                  str(parameter.device), tuple(parameter.stride()),
                                                  parameter.storage_offset(), parameter.is_contiguous())
                  for name, parameter in model.named_parameters(remove_duplicate=False)}
    digest.update(repr(sorted(parameters.items())).encode())
    for identity, _ in _IDENTITIES:
        digest.update(repr(sorted((name, sorted(tensors)) for name, tensors in _sharing(model, {}, identity).items()))
                      .encode())
    return digest.digest()


_MODULE_REGISTRIES = frozenset(vars(nn.Module())) - {"training", "_forward_hooks", "_forward_pre_hooks"}


def _refuse_hooks(model: nn.Module) -> None:
    """Hooks run code the trace does not see: refuse a target with any but setup's own (`setup_runtime.is_setup`), on a
    module or on a parameter's or buffer's tensor (a gradient hook can mask its gradient)."""
    hooks = ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks")
    for path, module in model.named_modules():
        if any(not is_setup(hook) for name in hooks for hook in getattr(module, name).values()):
            raise FrontendError(f"{path or 'model'}: module hooks run code the trace does not see")
    for name, tensor in itertools.chain(model.named_parameters(remove_duplicate=False), model.named_buffers()):
        if tensor._backward_hooks or tensor._post_accumulate_grad_hooks:
            raise FrontendError(f"{name}: tensor hooks run code the trace does not see")
    registry = torch.nn.modules.module
    if any((registry._global_forward_hooks, registry._global_forward_pre_hooks, registry._global_backward_hooks,
            registry._global_backward_pre_hooks)):
        raise FrontendError("global module hooks run code the trace does not see")


# what a batch norm using batch statistics writes and its forward never reads (torch/nn/modules/batchnorm.py)
_BATCH_STATISTICS = ("running_mean", "running_var", "num_batches_tracked")


def _carried_out(module: nn.Module, path: str, held: frozenset[int]) -> None:
    """Refuse a tensor with an autograd history a forward left on ``module``'s attributes, but those of ids ``held``
    before it ran (an auxiliary loss stashed on the module leaves the forward by a channel the graph does not have)."""
    for key, value in vars(module).items():
        if key in _MODULE_REGISTRIES:
            continue
        for leaf in torch.utils._pytree.tree_leaves(value):
            if isinstance(leaf, torch.Tensor) and leaf.grad_fn is not None and id(leaf) not in held:
                raise FrontendError(f"{child_path(path, key)}: the forward leaves a differentiable value on the "
                                    "module, a result outside its returned outputs: return it")


def _tensor_state(tensor: torch.Tensor) -> tuple:
    """A parameter's or buffer's identity, layout, grad flag and entries."""
    contents = []
    _entries(tensor, contents)
    return parameter_identity(tensor), tensor.dtype, tensor.requires_grad, tuple(contents)


def _attributes(model: nn.Module) -> dict[tuple[str, str], tuple]:
    """(module path, attribute) -> its value's state (`_state_of`) and the ids of the tensors it holds, for every
    attribute outside the registries."""
    return {(path, key): (_state_of(value), tuple(id(leaf) for leaf in torch.utils._pytree.tree_leaves(value)
                                                  if isinstance(leaf, torch.Tensor)))
            for path, module in model.named_modules() for key, value in vars(module).items()
            if key not in _MODULE_REGISTRIES and not isinstance(value, nn.Module)}


def _unread_buffers(traced: Traced, model: nn.Module) -> frozenset[str]:
    """``model``'s buffers its batch norms write and do not read: each one's running statistics where it uses batch
    statistics (`Traced.held_modes`); `_check_forward_writes` certifies the rest of the forward does not read them."""
    return frozenset(child_path(path, name) for path, module in model.named_modules()
                     if isinstance(module, _BatchNorm) and traced.held_modes.get(traced._unstacked_name(path))
                     for name in _BATCH_STATISTICS if getattr(module, name, None) is not None)


class _StatisticsReads(torch.overrides.TorchFunctionMode):
    """The batch statistics (by storage, `storages`: ``watched``) a torch function reads outside the batch norms holding
    them (``norms``, whose forwards may read and update them), through any alias (``.data``, ``.T``, a view). A getter
    only makes an alias or reads metadata, and the metadata methods (`_METADATA`) read no entry."""

    def __init__(self, watched: dict[tuple, str], norms: list[nn.Module]):
        super().__init__()
        self.watched, self.inside, self.read = watched, 0, set()
        self.handles = [hook for norm in norms for hook in (norm.register_forward_pre_hook(self.enter),
                                                             norm.register_forward_hook(self.leave))]

    def enter(self, *args):
        self.inside += 1

    def leave(self, *args):
        self.inside -= 1

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if not self.inside and getattr(func, "__name__", None) not in _METADATA:
            self.read |= {self.watched[key] for key in storages((args, kwargs)) if key in self.watched}
        return func(*args, **(kwargs or {}))


_METADATA = frozenset({"__get__", "size", "dim", "numel", "stride", "storage_offset", "is_contiguous",
                       "is_floating_point", "is_complex", "element_size", "untyped_storage", "data_ptr"})


def _scaled(model: nn.Module, inputs: tuple, scale: float) -> tuple:
    """``inputs`` ``model`` may own, their floating tensors times ``scale``."""
    return torch.utils._pytree.tree_map(
        lambda x: x * scale if isinstance(x, torch.Tensor) and x.is_floating_point() else x, owned_inputs(inputs, model))


def _run_fixed(model: nn.Module, inputs: tuple):
    """``model``'s outputs on ``inputs`` under a fixed seed."""
    with _fixed_rng(0), torch.enable_grad():
        return model(*inputs)


def _check_forward_writes(traced: Traced, model: nn.Module, inputs: tuple) -> None:
    """Refuse a forward that changes its module's own state from one call to the next: after a first run of a copy
    (which may fill a cache or store a shape), a second on other inputs (the floating ones doubled: state read off
    integer inputs alone is unseen) must leave every parameter, buffer, attribute
    (and the globals and classes its methods read, `_forward_state`) as the first left it and write no parameter or
    buffer storage. The graph has no edge for such a write, so a later forward would compute what was not traced (a
    step counter gating a branch, an EMA of parameters, a running statistic of the inputs, an auxiliary loss stashed on
    the module). Only writes proved unread pass: a ``max_norm`` table's renormalisation (its parameter's `NormBall`)
    and `_unread_buffers`, which no torch function outside their norms may read (`_StatisticsReads`). Also refuses a
    custom ``autograd.Function`` (`_check_autograd_functions`)."""
    copied = _isolated(model)
    _run_fixed(copied, _scaled(copied, inputs, 1.0))
    buffers = _unread_buffers(traced, copied)
    unread = {("buffer", name) for name in buffers} | {
        ("parameter", name) for name, _ in copied.named_parameters(remove_duplicate=False)
        if (param := traced.graph.params.get(traced.engine_name(name))) is not None and param.ball is not None}

    def tensors():
        return {**{("parameter", name): p for name, p in copied.named_parameters(remove_duplicate=False)},
                **{("buffer", name): b for name, b in copied.named_buffers(remove_duplicate=False)}}
    before = {key: _tensor_state(tensor) for key, tensor in tensors().items()}
    held = _attributes(copied)
    state = _forward_state(copied, buffers)
    statistics = dict(copied.named_buffers(remove_duplicate=False))
    other = _scaled(copied, inputs, 2.0)
    written = Written()
    reads = _StatisticsReads({key: name for name in buffers for key in storages(statistics[name])},
                             [m for m in copied.modules() if isinstance(m, _BatchNorm)])
    with written, reads:
        outputs = _run_fixed(copied, other)
    for handle in reads.handles:
        handle.remove()
    for path, module in copied.named_modules():
        _carried_out(module, path, frozenset(i for _, ids in held.values() for i in ids))
    after = tensors()
    changed = sorted((key for key in before.keys() | after.keys() if key not in unread and (
        key not in before or key not in after or _tensor_state(after[key]) != before[key]
        or storages(after[key]) & written.storages)), key=lambda key: key[1])
    if changed:
        kind, name = changed[0]
        raise FrontendError(f"{name}: the forward writes this {kind} (or registers or removes it), which the traced "
                            "graph does not carry: a later forward would compute another function; keep such state "
                            "outside the module's forward")
    now = _attributes(copied)
    altered = sorted(key for key in held.keys() | now.keys() if held.get(key) != now.get(key))
    if altered or _forward_state(copied, buffers) != state:
        where = f" (attribute {child_path(*altered[0])})" if altered else ""
        raise FrontendError(f"the forward changes its module's state{where}: an attribute, a global or a class its "
                            "methods read, which the traced graph read as constants; keep such state outside the "
                            "module's forward")
    if reads.read:
        raise FrontendError(f"the forward reads a batch norm's running statistics ({', '.join(sorted(reads.read))}) "
                            "outside the norm, which uses batch statistics: they change every step")
    _check_autograd_functions(outputs)


def _check_autograd_functions(outputs) -> None:
    """Refuse a custom ``torch.autograd.Function`` in the autograd graph of ``outputs``: the trace records its forward,
    never its backward, so the gradient the rules size is not the one the module computes."""
    seen, stack = set(), [t.grad_fn for t in torch.utils._pytree.tree_leaves(outputs)
                          if isinstance(t, torch.Tensor) and t.grad_fn is not None]
    while stack:
        node = stack.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        if isinstance(node, torch.autograd.function.BackwardCFunction):
            raise FrontendError(f"the forward applies the custom autograd.Function {type(node).__name__[:-8]}: its "
                                "backward is not traced, so the gradients it makes are not the graph's; write it with "
                                "torch operations")
        stack.extend(next_node for next_node, _ in node.next_functions)


class SetupGuard:
    """A set-up model's state, re-checked before every `EngineOptimizer` step: its hooks (`_refuse_hooks`), the modes
    its traced functions were chosen by (`Traced.held_modes`) and what its forward reads (`_step_state`), as setup left
    it; at the first step an entry may only have been filled (None, or absent with no class member but None, before:
    a cache the first forward made).
    A trainer's change to any of them (a temperature schedule, a config value, an update counter gating a branch, a
    module put in another mode, dtype or device, a grad flag, a hook registered) makes the forward one the rules were
    not derived for."""

    def __init__(self, traced: Traced, model: nn.Module):
        self.traced, self.model = traced, model
        self.unread = _unread_buffers(traced, model)
        self.state, self.stepped = _step_state(model, self.unread), False

    def check(self) -> None:
        _refuse_hooks(self.model)
        for path, module in self.model.named_modules():
            held = self.traced.held_modes.get(self.traced._unstacked_name(path))
            if held is not None and module.training != held:
                raise FrontendError(f"{path}: stepped with training={module.training}, traced with training={held}, "
                                    "which selects another function (batch or running statistics): train in the "
                                    "traced mode")
        state = _step_state(self.model, self.unread)
        filled = {key for key in state if self.state.get(key, self.shadowed(key)) in (None, (_encoded(None), ()))}
        changed = sorted(key for key in state.keys() | self.state.keys()
                         if state.get(key) != self.state.get(key) and (self.stepped or key not in filled))
        if changed:
            raise FrontendError(f"the model's forward state changed since setup ({' '.join(changed[0])}: an "
                                "attribute, buffer, mode, dtype, device, grad flag or class attribute its forward "
                                "reads): the rules were derived for the forward set up; set the model up again in the "
                                "state it trains in")
        self.state, self.stepped = state, True

    def shadowed(self, key: tuple[str, ...]):
        """What an instance attribute ``key`` absent at setup read then: its class's member (None if it has none; a
        class's None is a cache the instance fills, its value an override of what was traced)."""
        path, kind, name = key
        cls = type(self.model.get_submodule(path))
        if kind != "attribute" or not hasattr(cls, name):
            return None
        return _encoded(getattr(cls, name)), ()


def _step_state(model: nn.Module, unread: frozenset[str]) -> dict[tuple[str, ...], object]:
    """What `SetupGuard` compares between steps, by (module path, kind, name), reading no tensor's entries: each
    module's mode, its attributes and its user classes' members (`_encoded`, tensors by identity, dtype and version),
    its parameters' dtypes, devices and grad flags, and its buffers but ``unread`` alike."""
    def leaf(value):
        if isinstance(value, torch.Tensor):
            return id(value), value.dtype, value._version
        return _encoded(value)

    state = {}
    for path, module in model.named_modules():
        state[path, "mode", ""] = module.training
        state.update(((path, "attribute", key), (leaf(value), tuple(
            map(leaf, (t for t in torch.utils._pytree.tree_leaves(value) if isinstance(t, torch.Tensor))))))
            for key, value in vars(module).items()
            if key not in _MODULE_REGISTRIES and not isinstance(value, nn.Module) and key != "_compiled_call_impl")
        state.update(((path, "class", qualified(cls)), _encoded(_class_members(cls)))
                     for cls in type(module).__mro__[:-1] if not _library(cls))
        state.update(((path, "parameter", name), (p.dtype, p.device, p.requires_grad))
                     for name, p in module.named_parameters(recurse=False))
        state.update(((path, "buffer", name), leaf(b)) for name, b in module.named_buffers(recurse=False)
                     if child_path(path, name) not in unread)
    return state


def _forward_state(model: nn.Module, unread: frozenset[str] = frozenset()) -> bytes | None:
    """A digest of ``model``'s forward-relevant state: each module's class (user classes' methods by code, constants and
    closure, and class attributes; library code by name, `_library`), attributes, the globals its methods read, and
    every tensor's entries and layout (device, stride, offset; parameters' entries aside), without setup's own
    multipliers (`_isolated`) and the entries of the ``unread`` buffers (`_unread_buffers`). None when a tensor is on
    the meta device: its entries cannot be verified. A state this cannot encode stably reads as changed; one it cannot
    read at all (`_hidden_bytes`) is refused."""
    contents = []
    structure = _state(model, contents, unread=unread)
    if None in contents or any(p.device.type == "meta" for p in model.parameters()):
        return None
    return hashlib.sha256(structure + repr(contents).encode()).digest()


def _attached(module: nn.Module) -> dict:
    """``module``'s forward hooks and pre-hooks, and its parametrizations' steps by parameter name."""
    return {"_forward_hooks": list(module._forward_hooks.values()),
            "_forward_pre_hooks": list(module._forward_pre_hooks.values()),
            "parametrizations": {name: list(chain) for name, chain in
                                 (module.parametrizations.items() if parametrize.is_parametrized(module) else ())}}


def _setup_state(model: nn.Module) -> tuple:
    """What `_forward_state` leaves out: setup's own objects (`setup_runtime.is_setup`) with their attributes."""
    found = []
    for path, module in model.named_modules(remove_duplicate=False):
        attached = _attached(module)
        steps = [step for chain in attached["parametrizations"].values() for step in chain]
        found.extend((path, qualified(type(value)), {key: item for key, item in vars(value).items()
                                                     if key not in _MODULE_REGISTRIES})
                     for value in (*steps, *attached["_forward_hooks"], *attached["_forward_pre_hooks"],
                                   vars(module).get(APPLIED)) if is_setup(value))
    return _state_of(found)


class _Same:
    """An object compared by identity: held weakly where it can be, so a form pins no model (a module can be), else
    held; a collected one equals nothing (its id could be reused)."""

    def __init__(self, value):
        self.id = id(value)
        try:
            self.ref = weakref.ref(value)
        except TypeError:
            self.ref = lambda: value

    def __eq__(self, other):
        if not isinstance(other, _Same):
            return NotImplemented
        held = self.ref()
        return held is not None and held is other.ref()

    def __hash__(self):
        return self.id


def same_form(form, other) -> bool:
    """Whether two forms (`trace_form`, `record_form`) are equal with every object ``form`` compares by identity
    alive: a container's identity shortcut finds a collected one equal to itself."""
    return form == other and _alive(form)


def _alive(form) -> bool:
    if isinstance(form, _Same):
        return form.ref() is not None
    if isinstance(form, slice):
        return all(map(_alive, (form.start, form.stop, form.step)))
    return all(map(_alive, form.values() if isinstance(form, dict) else form)) if isinstance(
        form, (tuple, list, dict, set, frozenset)) else True


_BY_VALUE = (str, bytes, type(None), type(Ellipsis), torch.dtype, torch.device, torch.layout, torch.memory_format)


def _form_leaf(value):
    """A trace's argument or target as `trace_form` compares it: a node by name, a number by type and bits (-0.0 is
    not 0.0, nor 1 1.0 or True; a NaN by its payload), a tensor or array by `_state_of`, a string or torch enum by
    value, any other object by identity."""
    # a number's type by name, not identity: `_encoded` digests its repr
    if isinstance(value, fx.Node):
        return "node", value.name
    if isinstance(value, (bool, int)):
        return type(value).__qualname__, int(value)
    if isinstance(value, float):
        return type(value).__qualname__, struct.pack("<d", value)
    if isinstance(value, complex):
        return type(value).__qualname__, struct.pack("<dd", value.real, value.imag)
    if isinstance(value, (torch.Tensor, np.ndarray)):
        return _state_of(value)
    return value if type(value) in _BY_VALUE else _Same(value)


# the node meta the rewrites and layouts read: module paths (`node_block`, `observed`), Dynamo's example values and
# stack traces; the rest the rewrites write themselves (``writes``, `fx_rewrites.SUMMED_STACK`)
FORM_META = ("nn_module_stack", "example_value", "val", "stack_trace")


def tensor_metadata(x: torch.Tensor) -> tuple:
    """What a trace or rewrite may read of a (fake) tensor but its entries: its type, dtype, layout, shape, strides and
    offset (a strided one's; symbolic ones by name), device, grad flag, and conjugate and negative bits."""
    strided = x.layout == torch.strided
    return (type(x), x.dtype, x.layout, tuple(map(str, x.shape)),
            tuple(map(str, x.stride())) if strided else None, str(x.storage_offset()) if strided else None,
            str(x.device), x.requires_grad, x.is_conj(), x.is_neg())


def _meta_leaf(value):
    """A meta value as `trace_form` compares it: a (fake) tensor by `tensor_metadata`, a symbol by name."""
    if isinstance(value, torch.Tensor):
        return tensor_metadata(value)
    if isinstance(value, (torch.SymInt, torch.SymFloat, torch.SymBool)):
        return type(value).__qualname__, str(value)
    return _form_leaf(value)


def trace_form(gm: fx.GraphModule, masked: frozenset[tuple[str, str]] = frozenset()) -> tuple:
    """``gm``'s nodes as two traces compare (`_form_leaf`): each one's op, name, target, arguments and `FORM_META`
    (Dynamo's module ids, keys of ``nn_module_stack``, by their order of appearance); the numeric constants ``masked``
    ((node name, attribute): `defn.surface.numeric_args`) left out."""
    ids: dict = {}

    def meta(key, value):
        if key == "nn_module_stack":
            value = {("module", ids.setdefault(k, len(ids))) if k.isdigit() else k: v for k, v in value.items()}
        return key, fx.node.map_aggregate(value, _meta_leaf)

    def arguments(n) -> tuple:
        args, kwargs = list(n.args), dict(n.kwargs)
        primitive = traced_functions().get(n.target) if masked and n.op == "call_function" else None
        for argument, (index, key, _) in numeric_args(primitive).items():
            if (n.name, argument) in masked:
                kwargs.pop(key, None)
                args[index:index + 1] = [None] * (len(args) > index)
        return fx.node.map_aggregate(tuple(args), _form_leaf), fx.node.map_aggregate(kwargs, _form_leaf)
    return tuple((n.op, n.name, _form_leaf(n.target), *arguments(n),
                  tuple(meta(key, n.meta[key]) for key in FORM_META if key in n.meta)) for n in gm.graph.nodes)


def _value_leaf(value):
    """A recorded value as `record_form` compares it: a tensor by `tensor_metadata`, anything else by `_form_leaf`."""
    return tensor_metadata(value) if isinstance(value, torch.Tensor) else _form_leaf(value)


def record_form(gm: fx.GraphModule, values: Mapping) -> tuple:
    """What a rewrite may read of ``gm``'s record ``values`` (`fx_ops.Recorded`): each node's value by `_value_leaf`,
    and the storages its tensors hold and it writes (``meta["writes"]``), numbered by first appearance."""
    number: dict = {}
    form = []
    for node in gm.graph.nodes:
        value = values.get(node.name)
        held = tuple(number.setdefault(key, len(number)) for leaf in torch.utils._pytree.tree_leaves(value)
                     for key in storages(leaf))
        form.append((node.name, fx.node.map_aggregate(value, _value_leaf), held,
                     frozenset(number.get(key) for key in node.meta.get("writes", ()))))
    return tuple(form)


def recorded_form(gm: fx.GraphModule, model: nn.Module, inputs: tuple) -> tuple | None:
    """`record_form` of a run of ``model``'s trace ``gm`` on ``inputs`` that leaves no state, random draw or
    ``meta["writes"]`` behind; None where the run fails (its canonicalisation then reports it)."""
    with _fixed_rng(0), _state_restored(model):
        try:
            values = _record(gm, inputs)
        except FrontendError:
            return None
        finally:
            for node in gm.graph.nodes:
                node.meta.pop("writes", None)
    return record_form(gm, values)


def fetched(graphs) -> tuple:
    """What ``graphs`` read beyond their nodes, as (op, target) in their order: each attribute fetched, module called
    and function of the user's called (`_library`), and each module a rewrite consulted (`CONSULTED`)."""
    return tuple(dict.fromkeys([*((node.op, node.target) for graph in graphs for node in graph.graph.nodes
                                  if node.op in ("get_attr", "call_module") or node.op == "call_function"
                                  and not _library(node.target)),
                                *(("call_module", path) for graph in graphs
                                  for path in sorted(graph.meta.get(CONSULTED, ())))]))


def tensor_layout(root: nn.Module) -> tuple:
    """Each parameter's and buffer's name and `tensor_metadata`, and which names the same tensor or storage
    (`_IDENTITIES`): what loading another build's tensors into ``root`` must find alike."""
    # not `_sharing`: that reads parameters alone, by unparametrized name; a load copies buffers too, by registered name
    tensors = [*root.named_parameters(remove_duplicate=False), *root.named_buffers(remove_duplicate=False)]
    return (tuple((name, tensor_metadata(x)) for name, x in tensors),
            tuple(tuple(sorted(groups.values())) for identity, _ in _IDENTITIES
                  for groups in [_groups(tensors, identity)]))


def _groups(tensors: list, identity: Callable) -> dict:
    """The names of ``tensors`` by ``identity``."""
    groups: dict = {}
    for name, tensor in tensors:
        groups.setdefault(identity(tensor), []).append(name)
    return {key: tuple(names) for key, names in groups.items()}


def graph_reads(root: nn.Module, targets: tuple) -> tuple | None:
    """`tensor_layout` of ``root`` and, in order, each of ``targets``' (`fetched`) value (parameters' entries aside) or
    state (`_forward_state`, `_setup_state`, `_state_of`); None if unread."""
    found = [tensor_layout(root)]
    for op, target in targets:
        if op == "call_function":
            try:
                found.append((qualified(target), _state_of(target)))
            except FrontendError:       # a state hidden from its attributes
                return None
            continue
        value = attribute(root, target, _UNSET_SLOT)
        if value is _UNSET_SLOT:
            return None
        if op == "call_module":
            try:
                state = _forward_state(value), _setup_state(value)
            except FrontendError:       # a state hidden from its attributes
                return None
            if state[0] is None:
                return None
            found.append((target, state))
        elif isinstance(value, nn.Parameter):       # laid out in `tensor_layout`
            found.append((target, "parameter"))
        else:
            found.append((target, _state_of(value), getattr(value, "requires_grad", None)))
    return tuple(found)


def input_signature(inputs: tuple) -> tuple | None:
    """What a trace and its rewrites may read of ``inputs`` but their entries: their structure, and each tensor's
    `tensor_metadata` and which storage it shares with which. None for a non-tensor input or a tensor that is not a
    dense, unquantized one."""
    leaves, spec = torch.utils._pytree.tree_flatten(list(inputs))
    if not all(isinstance(x, torch.Tensor) and x.layout == torch.strided and not x.is_quantized for x in leaves):
        return None
    shared: dict = {}
    return str(spec), tuple((tensor_metadata(x), shared.setdefault(frozenset(storages(x)), len(shared)))
                            for x in leaves)


def _state(model: nn.Module, contents: list | None, memo: dict | None = None,
           unread: frozenset[str] = frozenset()) -> bytes:
    digest, memo = hashlib.sha256(), {} if memo is None else memo
    for path, module in model.named_modules(remove_duplicate=False):    # encoded below: met again, only their index
        if "parametrizations" not in path.split("."):
            memo.setdefault(id(module), (len(memo), module))
    encode = functools.partial(_encoded, memo=memo, contents=contents, modules=True)
    written = {(path, name): traced for path, name, traced in _setup_writes(model)}
    for path, module in model.named_modules(remove_duplicate=False):
        if "parametrizations" in path.split("."):
            continue
        state = {key: written.get((path, key), value) for key, value in vars(module).items()   # setup's writes: traced
                 if key not in _MODULE_REGISTRIES and not is_setup(value)}
        attached = _attached(module)
        for hooks in ("_forward_hooks", "_forward_pre_hooks"):
            state[hooks] = [hook for hook in attached[hooks] if not is_setup(hook)]
        foreign = {name: [encode(step) for step in chain if not is_setup(step)]
                   for name, chain in attached["parametrizations"].items()}
        if any(foreign.values()):     # setup's own `Scale` leaves the state as it was
            state["parametrizations"] = foreign
        kind = parametrize.type_before_parametrizations(module)
        methods = [(qualified(cls), _class_members(cls))       # each class's own: `super()` reads it
                   for cls in kind.__mro__[:kind.__mro__.index(nn.Module)]]
        digest.update(repr((path, qualified(kind), encode(methods), encode(state))).encode())
    digest.update(_state_digest(model, contents, unread))
    return digest.digest()


_UNREAD = itertools.count()     # an unread tensor's token: a fresh one each time, so it always reads as changed


def _entries(tensor: torch.Tensor, contents: list | None) -> None:
    """Append ``tensor``'s entries' digest to ``contents`` (None on the meta device; an unreadable one's identity)."""
    if contents is None:
        return
    if tensor.device.type == "meta":
        contents.append(None)
        return
    if (tensor.layout != torch.strided or tensor.is_quantized or tensor.is_conj()
            or type(tensor) not in (torch.Tensor, nn.Parameter)):
        contents.append(("unread", next(_UNREAD)))     # sparse, quantized, a conjugate view, a subclass: never a hit
        return
    contents.append((str(tensor.device), tuple(tensor.stride()), tensor.storage_offset(), tensor.is_contiguous()))
    entries = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
    contents.append(hashlib.sha256(entries.tobytes()).hexdigest())


def _names(code: CodeType) -> set[str]:
    """The global names ``code`` and the code it nests read."""
    return set(code.co_names).union(*(_names(const) for const in code.co_consts if isinstance(const, CodeType)))


def _cell(cell):
    try:
        return cell.cell_contents
    except ValueError:      # a closure variable not yet bound
        return _cell


def _state_of(value) -> tuple:
    """``value``'s encoding with its tensors' entries (`_encoded`)."""
    contents = []
    return _encoded(value, contents=contents), tuple(contents)


def _encoded(value, memo: dict | None = None, contents: list | None = None, modules: bool = False):
    """``value`` as nested builtins equal for equal states (`_forward_state`; tensors and arrays by dtype and shape,
    their entries' digests appended to ``contents``; a number by `_form_leaf`; a module by class, or with ``modules``
    by its whole state). An object met again in ``memo`` (one per state) is its index there."""
    if isinstance(value, (bool, int, float, complex)) and not isinstance(value, enum.Enum):
        return _form_leaf(value)
    if value is None or isinstance(value, (str, bytes, enum.Enum, torch.dtype, torch.device)):
        return type(value).__qualname__, repr(value)
    memo = {} if memo is None else memo
    if id(value) in memo:
        return "seen", memo[id(value)][0]
    memo[id(value)] = (len(memo), value)       # holding the value keeps its id from being reused
    encode = functools.partial(_encoded, memo=memo, contents=contents, modules=modules)
    if isinstance(value, torch.Tensor):
        return "tensor", value.dtype, tuple(value.shape), _entries(value, contents)
    if isinstance(value, np.ndarray):
        if contents is not None:
            entries = repr(value.tolist()).encode() if value.dtype.hasobject else np.ascontiguousarray(value).tobytes()
            contents.append(hashlib.sha256(entries).hexdigest())
        return "array", value.dtype.str, value.shape
    if isinstance(value, nn.Module):      # with ``modules``, one outside the model's registry (a method's receiver)
        return "module", _state(value, contents, memo) if modules else qualified(type(value))
    if isinstance(value, ModuleType):
        return "python module", value.__name__
    if isinstance(value, (staticmethod, classmethod)):
        return type(value).__qualname__, encode(value.__func__)
    if isinstance(value, property):
        return "property", encode((value.fget, value.fset, value.fdel))
    if isinstance(value, (tuple, list)):
        return type(value).__qualname__, tuple(map(encode, value))
    if isinstance(value, (set, frozenset)):      # in a canonical order: each item on its own
        items = sorted(((repr(_encoded(item, contents=entries, modules=modules)), entries)
                        for item in value for entries in [[]]), key=lambda item: item[0])
        if contents is not None:
            contents.extend(entry for _, entries in items for entry in entries)
        return type(value).__qualname__, tuple(item for item, _ in items)
    if isinstance(value, dict):
        return "dict", tuple((repr(key), encode(item)) for key, item in value.items())
    if inspect.ismethod(value):
        return "method", encode(value.__func__), encode(value.__self__)
    if isinstance(value, CodeType):
        return "code", value.co_code, value.co_names, encode(value.co_consts)
    if inspect.isfunction(value) and _library(value):     # its state, not its code (`_library`)
        return ("library function", qualified(value), encode(value.__defaults__), encode(value.__kwdefaults__),
                encode([_cell(cell) for cell in value.__closure__ or ()]))
    if isinstance(value, type) and _library(value):
        return "library", qualified(value)
    if inspect.isfunction(value):
        return ("function", qualified(value), encode(value.__code__), encode(value.__defaults__),
                encode(value.__kwdefaults__), encode([_cell(cell) for cell in value.__closure__ or ()]),
                encode({name: value.__globals__[name] for name in sorted(_names(value.__code__))
                        if name in value.__globals__}))
    kind = type(value)
    slots = [] if isinstance(value, type) else _slots(kind)     # before callables: a slotted one holds state too
    if not slots and (isinstance(value, type) or callable(value) and not hasattr(value, "__dict__")):
        return "callable", qualified(value)
    if isinstance(value, functools.partial):
        return "partial", encode((value.func, value.args, value.keywords))
    hidden = 0 if _library(kind) else _hidden_bytes(kind)
    if hidden and kind.__repr__ is object.__repr__:
        raise FrontendError(f"the forward reads a {qualified(kind)}, which holds {hidden} bytes outside its attributes "
                            "and slots (a C-implemented base) and no repr shows them, so a change to them cannot be "
                            "told from none; hold its settings in plain attributes")
    if hasattr(value, "__dict__") or slots:     # its classes' data too (a method reads it through ``self``)
        attributes = [(qualified(cls), _class_members(cls, slots)) for cls in kind.__mro__[:-1]]
        own = {**{name: getattr(value, name, _UNSET_SLOT) for name in slots}, **getattr(value, "__dict__", {})}
        return qualified(kind), encode(attributes), encode(own), repr(value) if hidden else None
    return qualified(kind), repr(value)


def _class_members(cls: type, slots=()) -> dict:
    """What ``cls``'s own body holds that a method reads through ``self``: its functions and, for user code, its data;
    a library class's data is fixed, which functions it holds is not (a patched method; each by name and state)."""
    library = _library(cls)
    return {key: item for key, item in vars(cls).items() if key not in slots
            and (inspect.isfunction(item) or isinstance(item, (staticmethod, classmethod, property))
                 or not library and not key.startswith("__"))}


# library code (Python's own, the engine's, installed distributions': torch, numpy, transformers, ...), fixed while a
# process runs unless patched: its functions are encoded by name and state, never by code or globals, and its classes
# by their members' identities (`_class_members`). Library objects' C-level state is not read (a torch Generator's).
_LIBRARY_DIRS = tuple({os.path.normcase(os.path.realpath(path)) for path in (
    *(sysconfig.get_paths()[key] for key in ("stdlib", "platstdlib", "purelib", "platlib")),
    *site.getsitepackages(), site.getusersitepackages(), os.path.dirname(os.path.abspath(__file__)))})


@functools.cache
def _library_file(file: str | None) -> bool:
    if file is None:
        return False
    file = os.path.normcase(os.path.realpath(file))
    return any(os.path.commonpath((file, root)) == root for root in _LIBRARY_DIRS if os.path.splitdrive(file)[0]
               == os.path.splitdrive(root)[0])


def _library(value) -> bool:
    """Whether ``value`` (a function or class) is library code: a function by its code's file (a `functools.wraps`
    wrapper is its own code's), a class by its module's (a builtin module is)."""
    if inspect.isfunction(value):
        return _library_file(value.__code__.co_filename)
    module = getattr(value, "__module__", None)
    if not isinstance(module, str):
        return False
    return module in sys.builtin_module_names or _library_file(getattr(sys.modules.get(module), "__file__", None))


def _hidden_bytes(kind: type) -> int:
    """The bytes of ``kind``'s instance layout beyond `object`'s, its slots and its dict and weakref pointers: state a
    C-implemented base keeps where no attribute reads it (CPython 3.12+'s layout: a managed dict and weakref)."""
    pointer = struct.calcsize("P")
    return (kind.__basicsize__ - object.__basicsize__ - pointer * len(_slots(kind))
            - pointer * ((kind.__dictoffset__ > 0) + (kind.__weakrefoffset__ > 0)))


class _Unset:
    """A slot holding no value (one instance, so equal states encode alike)."""


_UNSET_SLOT = _Unset()


def _slots(kind: type) -> list[str]:
    """The attribute names ``kind``'s ``__slots__`` store values under (a private one mangled by its class)."""
    found = []
    for cls in kind.__mro__:
        names = vars(cls).get("__slots__", ())
        for name in (names,) if isinstance(names, str) else names:
            if name not in ("__dict__", "__weakref__"):
                private = name.startswith("__") and not name.endswith("__")
                found.append(f"_{cls.__name__.lstrip('_')}{name}" if private else name)
    return found


def _unregistered(graph: fx.Graph) -> fx.Graph:
    """``graph`` without fx's ``is_wrapped`` marks: for each, every recompile's code calls ``fx.wrap``, which adds that
    code's globals to fx's process-wide patch table for good, and every later trace patches them all."""
    for node in graph.nodes:
        node.meta.pop("is_wrapped", None)
    return graph


FX_TRACE_ERRORS = (AssertionError, RuntimeError, TypeError, torch.fx.proxy.TraceError)


class _UntracedForward(torch.fx.proxy.TraceError):
    """FX could not trace the forward of a torch.nn module without a module rule (named innermost)."""


def _fx_trace(m: nn.Module, inputs: tuple = (), *, use_export: bool = False,
              leaf_modules: tuple[str, ...] = (), stack_traces: bool = False) -> fx.GraphModule:
    """FX trace, using Dynamo's Python-level graph when symbolic shape control flow prevents it; ``m``'s state as it
    was (`_state_restored`), the graph module holding what the traced forward made and the graph reads.
    ``stack_traces``: each node records the stack making its call (Dynamo's always do)."""
    class ModuleTracer(fx.Tracer):
        def is_leaf_module(self, module, path):     # a torch.nn module without a rule: traced through its forward
            return path in leaf_modules or super().is_leaf_module(module, path) and _module_rule(module) is not None

        def call_module(self, module, forward, args, kwargs):
            try:
                return super().call_module(module, forward, args, kwargs)
            except FX_TRACE_ERRORS as error:
                path = self.path_of_module(module)
                traced_through = fx.Tracer.is_leaf_module(self, module, path) and not self.is_leaf_module(module, path)
                if isinstance(error, _UntracedForward) or not traced_through:
                    raise
                raise _UntracedForward(f"{path}: {type(module).__name__} has no module rule and its forward does not "
                                       f"trace ({error})") from error

        def proxy(self, node):
            return AugmentedProxy(node, self)

    tracer = ModuleTracer(autowrap_functions=tuple(_leaf_functions()))
    tracer.record_stack_traces = stack_traces
    symbolic_error = None
    if not use_export:
        states = generator_states()        # not a user torch.Generator
        try:
            with _state_restored(m):     # the graph module copies what the graph reads before ``m`` is restored
                gm = fx.GraphModule(m, _unregistered(tracer.trace(m)))
            if not drew(states):
                return narrows_as_slices(stacks_as_cat(gm))
            symbolic_error = "the forward drew random numbers in Python, which the graph would fix"
        except FX_TRACE_ERRORS as error:
            symbolic_error = error
        restore_generators(states)
    if not hasattr(torch.fx.experimental._config, "use_duck_shape"):
        raise FrontendError("torch.fx.experimental._config.use_duck_shape is missing in this torch: Dynamo export "
                            "would give equal input extents one symbol")
    try:
        exported, guards = _dynamo_export(m, inputs)
    except Exception as export_error:
        branch = _data_dependent_branch(export_error)
        if branch is not None:
            raise FrontendError(branch) from export_error
        prefix = "forced torch.export tracing failed" if symbolic_error is None else \
            f"FX tracing failed ({symbolic_error}); torch.export tracing also failed"
        raise FrontendError(f"{prefix}: {export_error}") from export_error
    try:
        parameters = {}
        for name, parameter in m.named_parameters(remove_duplicate=False):
            parameters.setdefault(parameter_identity(parameter), name)
        buffers = {}
        for name, buffer in m.named_buffers(remove_duplicate=False):
            buffers.setdefault(parameter_identity(buffer), name)
        argument_names = list(inspect.signature(m.forward).parameters)
        for node in exported.graph.nodes:     # Dynamo names values after variables, e.g. ``x = conv(x)``
            if node.op != "placeholder" and node.name in argument_names:
                node._rename(f"{node.name}_value")
        argument_names = iter(argument_names)

        for index, node in enumerate(exported.graph.nodes):
            if node.op == "placeholder":
                node.name = node.target = next(argument_names)
                node.meta[DYNAMO_EXTENTS] = _dynamo_extents(node, guards)
            if node.op != "get_attr":
                continue
            value = attribute(exported, node.target)
            pointer = parameter_identity(value) if isinstance(value, torch.Tensor) else None
            if isinstance(value, nn.Parameter) and pointer in parameters:
                node.target = parameters[pointer]
            elif isinstance(value, torch.Tensor) and pointer in buffers:
                node.target = buffers[pointer]
            else:
                target = f"{EXPORT_CONSTANT}{index}"
                if isinstance(value, torch.Tensor):
                    m.register_buffer(target, value.detach().clone())
                else:
                    setattr(m, target, value)
                node.target = target
        return narrows_as_slices(stacks_as_cat(fx.GraphModule(m, exported.graph)))
    except Exception as reconstruction_error:
        raise FrontendError(f"torch.export graph reconstruction failed: {reconstruction_error}") \
            from reconstruction_error


def _dynamo_export(m: nn.Module, inputs: tuple):
    """Dynamo's graph of ``m`` on ``inputs`` and its guards, ``m``'s state as it was; equal extents keep their own
    symbols."""
    torch._dynamo.allow_in_graph(multiplier)           # a no-op once registered
    with torch.fx.experimental._config.patch(use_duck_shape=False), _state_restored(m):
        return torch._dynamo.export(m, aten_graph=False)(*inputs)


def _dynamo_structure(m: nn.Module, inputs: list) -> tuple[list, tuple[str, ...], dict]:
    """The tensor nodes of Dynamo's graph of ``m`` on ``inputs`` as (op, target, arguments), a node argument by its
    position and a size-valued one by its expression over the inputs' extents (``x0_1``: input 0's axis 1, the first
    axis of its symbol), so a graph differing only in extent arithmetic differs; the graph's shape guards
    (`_dynamo_extents`); and each input axis's extent as the graph sizes it (another axis's symbol where Dynamo
    identified them, a literal where it specialised it), which its guards imply (`_same_graph`)."""
    states = generator_states()
    try:
        exported, guards = _dynamo_export(m, tuple(inputs))
    finally:
        restore_generators(states)
    graph = exported.graph
    sized = (int, torch.SymInt, torch.SymFloat, torch.SymBool)
    placeholders = [n for n in graph.nodes if n.op == "placeholder"]
    axes = {(i, j): size for i, p in enumerate(placeholders)
            if isinstance(value := p.meta.get("example_value"), torch.Tensor) for j, size in enumerate(value.shape)}
    names = {}
    for (i, j), size in axes.items():
        if isinstance(size, torch.SymInt) and isinstance(size.node.expr, sympy.Symbol):
            names.setdefault(size.node.expr, sympy.Symbol(f"x{i}_{j}"))
    nodes = [n for n in graph.nodes if not isinstance(n.meta.get("example_value"), sized)]
    position = {node: k for k, node in enumerate(nodes)}

    def extent(value):
        return value.node.expr.xreplace(names) if isinstance(value, sized[1:]) else sympy.sympify(value)

    def argument(a):
        if isinstance(a, fx.Node):
            return ("node", position[a]) if a in position else ("extent", extent(a.meta.get("example_value")))
        if isinstance(a, (list, tuple)):
            return type(a).__name__, *map(argument, a)
        if isinstance(a, dict):
            return "dict", *((k, argument(v)) for k, v in a.items())
        if isinstance(a, slice):
            return "slice", argument(a.start), argument(a.stop), argument(a.step)
        return repr(a)
    structure = [(n.op, str(n.target), argument(n.args), argument(n.kwargs)) for n in nodes]
    guarded = tuple(dict.fromkeys(g for p in placeholders for g in _dynamo_extents(p, guards)[1]))
    return structure, guarded, {sympy.Symbol(f"x{i}_{j}"): extent(size) for (i, j), size in axes.items()}


def _same_graph(traced: list, retraced: list, axes: Mapping) -> bool:
    """Whether a re-trace's structure (`_dynamo_structure`) is the traced one with each input axis's extent as the
    re-trace sizes it (``axes``): the same graph wherever the re-trace's guards hold."""
    def renamed(a):
        if isinstance(a, tuple) and len(a) == 2 and a[0] == "extent":
            return "extent", a[1].xreplace(axes)
        return tuple(map(renamed, a)) if isinstance(a, (tuple, list)) else a
    return [renamed(entry) for entry in traced] == retraced


def _dynamo_extents(placeholder, guards) -> tuple[dict[int, int], tuple[str, ...]]:
    """A Dynamo graph input's axes specialised to a literal size, and the graph's shape guards (`_Builder.
    dynamo_guards`): their conjuncts reading an input's size, strides, storage offsets and view base (the example's
    storage, not the model's) left out. Each dynamic extent's ``2 <= size`` is one of them: Dynamo specialises 0 and
    1, so the graph says nothing of a branch the model takes there."""
    value = placeholder.meta.get("example_value")
    static = {k: size for k, size in enumerate(value.shape) if isinstance(size, int)} \
        if isinstance(value, torch.Tensor) else {}
    shape = tuple(part for guard in guards if guard.create_fn_name() == "SHAPE_ENV" for code in guard.code_list
                  for part in code.split(" and ") if ".size()" in part and "stride()" not in part
                  and "storage_offset()" not in part and "._base" not in part)
    return static, shape


ONE_BATCH = Stated("one batch extent", "every input's batch axis is one runtime extent: Dynamo's shape guards are "
                   "solved with all of them moving together")
FLOAT_GUARDS = Stated("float shape guards", "Dynamo shape guards Python evaluates in floating point (a root, a float "
                      "constant) are read as exact reals, matching Python's float while its values are exact (below "
                      "2^52)")
RETRACES = 8    # `_Builder.solve_guards`'s rounds of re-traces above the traced extents
RUN_GROWTH = 256    # `_Builder.solve_guards` runs the model at inputs at most this many times the traced ones' size
GUARD_NAMES = {"__builtins__": {}, "Max": max, "Min": min, "math": math, "torch": torch}    # what guard source calls


class _Sizes:
    """An input's sizes at a replay point, as a shape guard reads them (``x.size()[k]``)."""
    def __init__(self, sizes):
        self.sizes = tuple(sizes)

    def size(self):
        return self.sizes


CONSULTED = "tensor_engine_consulted"     # a graph's ``meta`` key: the modules a rewrite read beyond its graph's calls


def _refold_convolutions(gm: fx.GraphModule, model: nn.Module) -> None:
    """Make ``convNd(x, weight, bias, ...)`` a call of the `nn.ConvNd` that owns that weight and bias when its options
    are that module's (Dynamo inlines modules into functional calls), so the module rule applies."""
    defaults = (None, 1, 0, 1, 1)
    owners = {id(module.weight): (path, module) for path, module in model.named_modules()
              if type(module) in CONVOLUTION_MODULES}
    parameters = dict(model.named_parameters(remove_duplicate=False))
    refolded = False
    for node in list(gm.graph.nodes):
        weight = node.args[1] if node.op == "call_function" and len(node.args) > 1 else None
        if not isinstance(weight, fx.Node) or weight.op != "get_attr" \
                or id(parameters.get(weight.target)) not in owners:
            continue
        path, module = owners[id(parameters[weight.target])]
        gm.meta.setdefault(CONSULTED, set()).add(path)
        rank = len(module.kernel_size)
        if node.target is not getattr(torch, f"conv{rank}d"):
            continue
        options = [node_argument(node, name, k + 2, default)
                   for k, (name, default) in enumerate(zip(("bias", "stride", "padding", "dilation", "groups"),
                                                           defaults))]
        bias, stride, padding, dilation, groups = options
        if isinstance(bias, fx.Node) and (bias.op != "get_attr" or bias.target not in parameters):
            continue                                # a computed or buffer bias is not the module's
        bound_bias = parameters[bias.target] if isinstance(bias, fx.Node) else bias
        if module.padding_mode != "zeros" or bound_bias is not module.bias \
                or _spatial_tuple(stride, rank) != module.stride or groups != module.groups \
                or _spatial_tuple(dilation, rank) != module.dilation \
                or (padding if isinstance(padding, str) else _spatial_tuple(padding, rank)) != module.padding:
            continue
        gm.add_submodule(path, module)
        with gm.graph.inserting_before(node):
            call = gm.graph.call_module(path, (node.args[0],))
        inherit_meta(node, [call])
        node.replace_all_uses_with(call)
        gm.graph.erase_node(node)
        refolded = True
    if refolded:
        gm.recompile()


def _third_value(axis: str, low, high):
    """The value of ``axis`` continuing its traced pair geometrically (``high**2 / low``, rounded for an integer pair):
    the third build that checks each exponent read from the pair (`_Builder.exponents`); ``high`` for an axis the pair
    does not move (its build reads nothing, so no third is built)."""
    if low == high:
        return high
    value = high * high / low
    if isinstance(low, int) and isinstance(high, int):
        value = round(value)
    if value <= 0 or value in (low, high):
        raise FrontendError(f"axis {axis!r}: no third build continues its traced values ({low}, {high}) geometrically")
    return value


def _exponent_reading(change: float, ratio: float) -> Fraction:
    """The exponent `_Builder.exponents` reads from a quantity that changed by ``change`` when a size changed by
    ``ratio``."""
    return Fraction(math.log(change) / math.log(ratio)).limit_denominator(EXPONENT_DENOMINATOR)


def _rms_spread(table: torch.Tensor) -> tuple[float, float]:
    """A table's RMS and the relative standard deviation 1 / sqrt(2 n) of the RMS of n Gaussian entries drawn again
    (kurtosis 3, stated in `LOADED_TABLE_ENTRIES`: not the sample's, which a sparse table would inflate to n)."""
    return float(table.detach().double().square().mean().sqrt()), 1 / math.sqrt(2 * table.numel())


def _apply(node, args, kwargs, modules=None):
    """The call a function, method or module node makes, on evaluated arguments (``modules``: path to module)."""
    if node.op == "call_function":
        return node.target(*args, **kwargs)
    if node.op == "call_method":
        return getattr(args[0], node.target)(*args[1:], **kwargs)
    return modules[node.target](*args, **kwargs)


def _activation(node, names: Mapping[tuple, str], options: tuple) -> tuple[str, dict]:
    """(registry activation, parameter values) a call with these non-default options (``inplace`` aside) executes: a
    family's parameter (leaky_relu's ``negative_slope``) selects its member (`activations.member`); another option
    (softplus's beta) is a different function than any registry entry."""
    parameters = {p.option for p in (ACTIVATIONS[name].parameter for name in names.values()) if p is not None}
    rest = tuple(o for o in options if o[0] not in parameters)
    if rest not in names:
        raise FrontendError(f"{node.name}: activation options {dict(options)} select no registry activation")
    try:
        return member(names[rest], dict(o for o in options if o[0] in parameters))
    except (ValueError, DerivationError) as e:
        raise FrontendError(f"{node.name}: {e}") from None


def _reduced_dims(node, record, op: str, options=("keepdim",)):
    """``(x, dims)`` when ``node`` is ``op(x, dims, keepdim=True)`` with no keyword but ``dim`` and ``options``
    (``dims`` sorted, nonnegative)."""
    if not isinstance(node, fx.Node) or op_key(node) != op or node.kwargs.keys() - {"dim", *options} \
            or len(node.args) > (3 if op == "mean" else 2):      # var's third positional argument is unbiased
        return None
    x, *rest = node.args
    dims = node.kwargs.get("dim", rest[0] if rest else None)
    keepdim = node.kwargs.get("keepdim", rest[1] if len(rest) > 1 else False)
    if not isinstance(x, fx.Node) or dims is None or keepdim is not True:
        return None
    rank = record[x.name].ndim
    return x, tuple(sorted({d % rank for d in (dims if isinstance(dims, (tuple, list)) else (dims,))}))


def _centered(node, record):
    """``(x, dims, nodes read)`` when ``node`` computes ``x - mean(x, dims, keepdim=True)`` (x read through identity
    casts)."""
    if not isinstance(node, fx.Node) or op_key(node) not in ("sub", "subtract") or len(node.args) != 2 or node.kwargs:
        return None
    x, mean = node.args
    found = _reduced_dims(mean, record, "mean")
    if found is None or identity_root(found[0]) is not identity_root(x):
        return None
    return x, found[1], (node, mean)


def _norm_statistic(node, record):
    """``(kind, x, dims, eps, nodes read)`` when ``node`` computes ``s + eps`` for the statistic ``s`` of a norm over
    ``dims``: ``mean(x ** 2, dims, keepdim=True)`` ("rms"), or the biased variance ``mean((x - mean(x, dims,
    keepdim=True)) ** 2, dims, keepdim=True)`` or ``var(x, dims, keepdim=True, unbiased=False)`` ("layer")."""
    if not isinstance(node, fx.Node) or op_key(node) != "add" or len(node.args) != 2 or node.kwargs:
        return None
    statistic, eps = node.args if isinstance(node.args[1], numbers.Real) else node.args[::-1]
    if not isinstance(eps, numbers.Real) or isinstance(eps, bool):
        return None
    variance = _reduced_dims(statistic, record, "var", ("keepdim", "unbiased", "correction"))
    if variance is not None and (statistic.kwargs.get("unbiased") is False or statistic.kwargs.get("correction") == 0):
        return "layer", *variance, float(eps), (node, statistic)
    mean = _reduced_dims(statistic, record, "mean")
    if mean is None:
        return None
    square, dims = mean
    if square.kwargs or not (op_key(square) == "pow" and square.args[1:] == (2,)
                             or op_key(square) == "square" and len(square.args) == 1
                             or op_key(square) == "mul" and len(square.args) == 2 and square.args[0] is square.args[1]):
        return None
    read = (node, statistic, square)
    centered = _centered(square.args[0], record)
    if centered is not None and centered[1] == dims:
        return "layer", centered[0], dims, float(eps), read + centered[2]
    return "rms", square.args[0], dims, float(eps), read


def _canonical_norms(gm: fx.GraphModule, record: Mapping[str, Any]) -> bool:
    """Rewrite the hand-written RMS norm ``x * rsqrt(mean(x ** 2, dims, keepdim=True) + eps)`` (or ``x / sqrt(...)``)
    and layer norm (``x - mean(x, dims, keepdim=True)`` over the root of its biased variance plus eps,
    `_norm_statistic`) to the identical ``F.rms_norm`` / ``F.layer_norm``, over ``dims`` moved last and back when they
    are not the trailing ones (a channels-first norm); x may be read through identity casts. Returns whether it
    rewrote."""
    rewritten = False
    for node in list(gm.graph.nodes):
        if node.kwargs:                                 # options (rounding_mode, out) change the computation
            continue
        if op_key(node) == "mul" and len(node.args) == 2:
            pairs, root = (node.args, node.args[::-1]), "rsqrt"
        elif op_key(node) in ("truediv", "div") and len(node.args) == 2:
            pairs, root = (node.args,), "sqrt"
        else:
            continue
        for value, scale in pairs:
            if not (isinstance(scale, fx.Node) and op_key(scale) == root and len(scale.args) == 1):
                continue
            statistic = _norm_statistic(scale.args[0], record)
            if statistic is None:
                continue
            kind, x, dims, eps, read = statistic
            if kind == "layer":
                centered = _centered(value, record)
                if centered is None or centered[1] != dims or identity_root(centered[0]) is not identity_root(x):
                    continue
                read += centered[2]
            elif identity_root(x) is not identity_root(value):
                continue
            rank = record[x.name].ndim
            last = tuple(range(rank - len(dims), rank))
            shape = tuple(record[x.name].shape[d] for d in dims)
            with gm.graph.inserting_before(node):
                moved = x if dims == last else gm.graph.call_method("movedim", (x, dims, last))
                norm = gm.graph.call_function(*((F.layer_norm, (moved, shape, None, None, eps)) if kind == "layer"
                                                else (F.rms_norm, (moved, shape, None, eps))))
                created = [norm] if moved is x else [moved, norm]
                if dims != last:
                    norm = gm.graph.call_method("movedim", (norm, last, dims))
                    created.append(norm)
            inherit_meta(node, created)
            node.replace_all_uses_with(norm)
            candidates = {node, scale, *read}
            for dead in reversed([m for m in gm.graph.nodes if m in candidates]):
                if not dead.users:
                    gm.graph.erase_node(dead)
            rewritten = True
            break
    if rewritten:
        gm.recompile()
    return rewritten


def _explicit_broadcast_ranks(gm: fx.GraphModule, record: Mapping[str, Any]) -> bool:
    """Rewrite an elementwise sum or product of a tensor computed from the inputs with a higher-rank one (e.g. a
    per-sample vector times tokens-first activations) to the identical form with the leading size-1 axes torch
    broadcasts it along written as ``unsqueeze(0)``s. Returns whether it rewrote."""
    rewritten = False
    for node in list(gm.graph.nodes):
        if op_key(node) not in ("add", "sub", "rsub", "mul", "truediv", "div") or len(node.args) < 2:
            continue
        a, b = node.args[:2]
        if not (isinstance(a, fx.Node) and isinstance(b, fx.Node)
                and all(isinstance(record.get(x.name), torch.Tensor) for x in (a, b))):
            continue
        shorter, longer = sorted((a, b), key=lambda x: record[x.name].ndim)
        missing = record[longer.name].ndim - record[shorter.name].ndim
        if not missing or all(x.op != "placeholder" for x in _ancestors([shorter], inputs=_value_inputs)):
            continue
        operand, start = shorter, node.prev
        with gm.graph.inserting_before(node):
            for _ in range(missing):
                operand = gm.graph.call_method("unsqueeze", (operand, 0))
        inherit_inserted(start, node)
        node.args = tuple(operand if x is shorter else x for x in node.args[:2]) + node.args[2:]
        rewritten = True
    if rewritten:
        gm.recompile()
    return rewritten


PIECES = "concat pieces"     # a concat read only as its operands (`_Builder.concat_pieces`)


def _piece_range(piece, record) -> tuple[fx.Node, int, int] | None:
    """(the concat, start, stop) when ``piece`` selects a contiguous range of a ``torch.cat``'s concatenated axis and
    the whole of its other axes with build-fixed bounds: a slice of literal bounds, or one output of a split / chunk /
    tensor_split of literal sizes."""
    if op_key(piece) != "getitem" or len(piece.args) != 2:
        return None
    container, index = piece.args
    if isinstance(container, fx.Node) and op_key(container) in ("split", "chunk", "tensor_split") \
            and isinstance(index, int):
        key = op_key(container)
        source = node_argument(container, "tensor" if key == "split" else "input", 0)
        dim = node_argument(container, "dim", 2, 0)
        read = []
        fx.node.map_arg((container.args, container.kwargs), read.append)
        if not (isinstance(source, fx.Node) and op_key(source) == "cat") or not isinstance(dim, int) \
                or read != [source]:
            return None         # sizes or counts read at run time (e.g. x.size(1)) are no build-fixed range
        rank = record[source.name].ndim
        outs = record[container.name]
        if dim % rank != node_argument(source, "dim", 1, 0) % rank:
            return None
        start = sum(out.shape[dim] for out in outs[:index])
        return source, start, start + outs[index].shape[dim]
    if not (isinstance(container, fx.Node) and op_key(container) == "cat"):
        return None
    rank = record[container.name].ndim
    items = index if isinstance(index, tuple) else (index,)
    if items[:1] == (Ellipsis,):
        items = (slice(None),) * (rank - len(items) + 1) + items[1:]
    if len(items) > rank or not all(isinstance(item, slice) and item.step in (None, 1) for item in items):
        return None
    dim = node_argument(container, "dim", 1, 0) % rank
    if any(item != slice(None) for k, item in enumerate(items) if k != dim) or len(items) <= dim \
            or not all(isinstance(e, (int, type(None))) for e in (items[dim].start, items[dim].stop)):
        return None
    start, stop, _ = items[dim].indices(record[container.name].shape[dim])
    return container, start, stop


# ops that move entries or scale them by a literal without reading their values, and the shape arithmetic their
# arguments may use
ENTRY_MOVES = {"getitem", "neg", "mul", "cat", "chunk", "split", "narrow", "contiguous", "clone", "floordiv", "getattr",
               "size", "sym_size.int"}


def _fixed_table(gm: fx.GraphModule, node) -> bool:
    """Whether ``node`` reads no parameter and the module's inputs only through their sizes: a function of positions
    and buffers."""
    parameters = dict(gm.named_parameters())
    return not any(
        current.op == "placeholder" or current.op == "get_attr" and current.target in parameters
        or current.op == "call_module" and any(True for _ in gm.get_submodule(current.target).parameters())
        for current in _ancestors([node], lambda current: not size_read(current)))


def _rotate_half_sign(node, source, shape) -> tuple[int, set] | None:
    """``(1, read)`` when ``node`` computes rotate_half(source) = cat(-x2, x1) over the last axis through entry moves
    only (`ENTRY_MOVES`; evaluated on distinct entries, which fixes the signed permutation), ``(-1, read)`` for
    cat(x2, -x1); ``read`` holds the nodes between them."""
    probe = torch.arange(1, math.prod(shape) + 1, dtype=torch.float64).reshape(shape)
    values = {source: probe}

    def evaluate(current):
        if not isinstance(current, fx.Node):
            return current
        if current not in values:
            if op_key(current) not in ENTRY_MOVES:
                raise LookupError
            args, kwargs = fx.map_arg((current.args, current.kwargs), evaluate)
            tensors = sum(isinstance(arg, torch.Tensor) for arg in args)
            if op_key(current) == "floordiv" and tensors or op_key(current) == "mul" and tensors > 1:
                raise LookupError           # a floor of entries or a product of two reads their values
            values[current] = _apply(current, args, kwargs)
        return values[current]

    try:
        value = evaluate(node)
    except (LookupError, TypeError, IndexError, ValueError, RuntimeError):
        return None
    first, second = probe.chunk(2, -1)
    read = set(values) - {source}
    for sign in (1, -1):
        if isinstance(value, torch.Tensor) and torch.equal(value, torch.cat([-sign * second, sign * first], -1)):
            return sign, read
    return None


VIEW_READS = {*IDENTITY_METHODS, "unsqueeze", "expand", "double", "transpose", "permute"}


_RATIONALS = sorted({Fraction(p, q) for q in range(1, EXPONENT_DENOMINATOR + 1) for p in range(-4 * q, 4 * q + 1) if p})


def _power(r: Fraction, e: Fraction) -> Fraction | None:
    """r^e, where it is a rational number (r a perfect power of e's denominator); else None."""
    roots = [round(abs(x) ** (1 / e.denominator)) for x in (r.numerator, r.denominator)]
    roots = [next((c for c in (root - 1, root, root + 1) if c >= 0 and c ** e.denominator == abs(x)), None)
             for root, x in zip(roots, (r.numerator, r.denominator))]
    if None in roots or r < 0:
        return None
    return Fraction(roots[0], roots[1]) ** e.numerator


def _monomial(factors: list[tuple[Fraction, Fraction]]) -> Fraction | None:
    """prod r^e over ``factors`` where the product is rational (each factor need not be: sqrt(2) sqrt(2)); else None."""
    root = math.lcm(*(e.denominator for _, e in factors))
    return _power(math.prod((r ** int(e * root) for r, e in factors), start=Fraction(1)), Fraction(1, root))


def _log(r: Fraction) -> float:
    """log r of a positive rational of any size."""
    return math.log(r.numerator) - math.log(r.denominator)


def _token_root(node):
    """The node whose entries ``node`` holds through casts and views (`_keeps_entries`)."""
    while _keeps_entries(node) and isinstance(node.args[0], fx.Node):
        node = node.args[0]
    return node


def _extracted(graph: fx.Graph, node: str, source: str, used: set[str], leaves: dict) -> fx.GraphModule:
    """The map from ``source`` (its only input) to ``node`` of ``graph``: the ``used`` nodes copied, each of ``leaves``
    a buffer of its traced value (shape and dtype kept) or the scalar itself."""
    g, root, env = fx.Graph(), nn.Module(), {}
    env[source] = g.placeholder("tokens")
    for m in graph.nodes:
        if m.name in leaves:
            value = leaves[m.name]
            if isinstance(value, torch.Tensor):
                root.register_buffer(m.name, value.detach().clone())
                env[m.name] = g.get_attr(m.name)
            else:
                env[m.name] = value
        elif m.name in used:
            env[m.name] = g.node_copy(m, lambda a: env[a.name])
    g.output(env[node])
    return fx.GraphModule(root, g)


def _same_map(a: fx.GraphModule, b: fx.GraphModule) -> bool:
    return a.code == b.code and a._buffers.keys() == b._buffers.keys() and all(
        a._buffers[k].dtype == b._buffers[k].dtype and torch.equal(a._buffers[k], b._buffers[k]) for k in a._buffers)


def _keeps_entries(node) -> bool:
    """Whether ``node`` is a dtype cast or a view that keeps its first argument's entries (`VIEW_READS`, axes added by
    indexing)."""
    if op_key(node) in VIEW_READS:
        return True
    if op_key(node) != "getitem":
        return False
    keys = node.args[1] if isinstance(node.args[1], tuple) else (node.args[1],)
    return all(k is None or k is Ellipsis or k == slice(None) for k in keys)


def _view_source(node):
    """``node`` read back through dtype casts and views that keep its entries (unsqueeze, expand, transposes, axes added
    by indexing)."""
    return _chain(node, _keeps_entries)[0]


def _literal_product(node) -> tuple[Any, float]:
    """``node`` as ``source * c`` for c a product of python numbers (1 when there is none), read through views."""
    node, factor = _view_source(node), 1.0
    while isinstance(node, fx.Node) and op_key(node) == "mul" and len(node.args) == 2 and not node.kwargs:
        literal = next(((source, c) for source, c in (node.args, node.args[::-1]) if isinstance(c, numbers.Real)
                        and not isinstance(c, bool) and isinstance(source, fx.Node)), None)
        if literal is None:
            break
        node, factor = _view_source(literal[0]), factor * float(literal[1])
    return node, factor


def _product_factors(node, record) -> tuple | None:
    """The two factors of ``node`` when it is their product entry by entry: an elementwise product, or a contraction
    (outer, einsum, matmul) whose contracted size is 1."""
    if not isinstance(node, fx.Node) or node.kwargs:
        return None
    key, args = op_key(node), node.args
    if key in ("mul", "outer", "ger") and len(args) == 2:
        return args
    if key in ("matmul", "bmm") and len(args) == 2 and all(isinstance(arg, fx.Node) for arg in args):
        return args if record[args[0].name].shape[-1] == 1 else None
    if key == "einsum" and len(args) == 3 and all(isinstance(arg, fx.Node) for arg in args[1:]):
        return args[1:]                 # an outer product: `einsums_as_matmul` made the others matmuls
    return None


def _rope_positions(node) -> float | None:
    """The scale s when ``node`` is ``arange(T) * s`` (s a python number, 1 if absent; an added literal 0 aside)."""
    node, scale = _literal_product(node)
    if not isinstance(node, fx.Node):
        return None
    if op_key(node) == "add" and len(node.args) == 2 and 0 in node.args[1:]:
        node = _view_source(node.args[0])
    if op_key(node) != "arange" or len(node.args) != 1 or node.kwargs.keys() - {"device", "dtype"}:
        return None
    return scale


def module_buffer(model: nn.Module, node) -> bool:
    """Whether ``node`` reads a buffer of the module itself (not a tensor constant the tracer stored)."""
    return isinstance(node, fx.Node) and node.op == "get_attr" and not node.target.startswith(EXPORT_CONSTANT) \
        and node.target in dict(model.named_buffers())


def _rope_frequencies(model: nn.Module, node) -> dict | None:
    """``{"frequencies": buffer node}`` for a module buffer (loaded at each scale), or ``{"base": b}`` for frequencies
    computed in forward from one literal ``b ** ...`` (its law base^(-2i/d) is checked at the traced sizes only)."""
    node = _view_source(node)
    if not isinstance(node, fx.Node):
        return None
    if node.op == "get_attr":
        return {"frequencies": node} if module_buffer(model, node) else None
    pending, powers = [node], set()
    while pending:
        current = pending.pop()
        if isinstance(current, fx.Node) and current.op == "call_function":
            if op_key(current) == "pow" and isinstance(current.args[0], numbers.Real):
                powers.add(float(current.args[0]))
            fx.map_arg((current.args, current.kwargs), pending.append)
    return {"base": powers.pop()} if len(powers) == 1 else None


def _rope_law(model: nn.Module, cos, sin, record) -> dict | str:
    """The rope law of tables ``c * cos(cat(f, f))`` and ``c * sin(cat(f, f))`` with f = positions x frequencies,
    read from the graph: ``{"position_scale", "frequencies" or "base", "factor"}``, else why not."""
    (cos, factor), (sin, other) = _literal_product(cos), _literal_product(sin)
    if op_key(cos) != "cos" or op_key(sin) != "sin" or len(cos.args) != 1 or len(sin.args) != 1:
        return "its tables are not computed as cos and sin of an angle law (e.g. they are read from cached buffers)"
    if factor != other:
        return "its cos and sin tables have different factors"
    angles = _view_source(cos.args[0])
    if _view_source(sin.args[0]) is not angles:
        return "its cos and sin read different angle tables"
    parts = node_argument(angles, "tensors", 0) if op_key(angles) == "cat" else ()
    dim = node_argument(angles, "dim", 1, 0)
    half = _view_source(parts[0]) if len(parts) == 2 else None
    rank = record[angles.name].ndim
    factors = _product_factors(half, record) if half is not None and dim % rank == rank - 1 \
        and _view_source(parts[1]) is half else None
    if factors is None:
        return "its angle table is not cat(f, f) over the last axis with f = positions x frequencies"
    for positions, frequencies in (factors, factors[::-1]):
        scale = _rope_positions(positions)
        if scale is not None:
            law = _rope_frequencies(model, frequencies)
            if law is None:
                return "its frequencies are neither a module buffer nor computed from one literal pow base"
            return {"position_scale": scale, "factor": factor, **law}
    return "its positions are not arange(T) times a literal"


def _rope_tables(law: dict, positions: int, width: int, record) -> tuple | None:
    """The (positions, width) cos and sin tables of ``law`` in float64 and their rounding tolerance (None when its
    frequency buffer does not hold one frequency per pair)."""
    frequencies = law.get("frequencies")
    if frequencies is not None and tuple(record[frequencies.name].shape) != (width // 2,):
        return None
    source = {"base": law["base"]} if frequencies is None else \
        {"frequencies": record[frequencies.name]}
    angles = ops.rope_angles(positions, width, position_scale=law["position_scale"], **source).repeat(1, 2)
    factor = law["factor"]
    tolerance = 4 * torch.finfo(torch.float64).eps * (1 + float(angles.abs().max())) * max(1.0, abs(factor))
    return factor * angles.cos(), factor * angles.sin(), tolerance


def _rotary_terms(node):
    """Each reading of ``node`` as ``x * cos + rotated * sin``: (x, cos, rotated, sin, the two products)."""
    if op_key(node) != "add" or node.kwargs or len(node.args) != 2 \
            or any(not isinstance(arg, fx.Node) or op_key(arg) != "mul" or arg.kwargs or len(arg.args) != 2
                   for arg in node.args):
        return
    for first, second in (node.args, node.args[::-1]):
        for x, cos in (first.args, first.args[::-1]):
            for rotated, sin in (second.args, second.args[::-1]):
                yield x, cos, rotated, sin, (first, second)


def _rotary_match(gm: fx.GraphModule, model: nn.Module, node, record) -> dict | None:
    """``node`` as ``x * C + rotate_half(x) * S`` with fixed tables C and S that vary along one axis of x besides its
    last: x, the rotation's sign, that axis, the rope law (`_rope_law`), the nodes read and the tables; the reason
    and the tables when that structure holds but the tables are not rope's; None when it does not hold."""
    for x, cos, rotated, sin, products in _rotary_terms(node):
        rotation = _rotary_operands(gm, record, x, cos, rotated, sin) and _rotate_half_sign(
            rotated, x, tuple(record[x.name].shape))
        if not rotation:
            continue
        shape = tuple(record[x.name].shape)
        tables = [record[table.name].expand(shape) for table in (cos, sin)]
        varying = [k for k in range(len(shape) - 1)
                   if any(not torch.equal(table, table.narrow(k, 0, 1).expand(shape)) for table in tables)]
        law = _rope_law(model, cos, sin, record) if len(varying) == 1 else \
            "its tables do not vary along exactly one axis"
        if isinstance(law, str):
            return {"reason": law, "tables": (cos.name, sin.name)}
        tables = [table.movedim(varying[0], 0).reshape(shape[varying[0]], -1, shape[-1])[:, 0] for table in tables]
        expected = _rope_tables(law, shape[varying[0]], shape[-1], record)
        if expected is None or any(float((table - value).abs().max()) > expected[2]
                                   for table, value in zip(tables, expected)):
            return {"reason": "its tables differ from c * cos and c * sin of positions times its frequencies",
                    "tables": (cos.name, sin.name)}
        return {"x": x, "sign": rotation[0], "axis": varying[0], "law": law, "tables": (cos.name, sin.name),
                "read": {current.name for current in rotation[1] | {node, *products}}}
    return None


def _rotary_operands(gm: fx.GraphModule, record, x, cos, rotated, sin) -> bool:
    """Whether ``x * cos + rotated * sin`` has recorded tensor operands, x not a fixed table and cos, sin fixed tables
    that broadcast to x, whose last axis is even."""
    if not all(isinstance(arg, fx.Node) and isinstance(record.get(arg.name), torch.Tensor)
               for arg in (x, cos, rotated, sin)) or record[x.name].ndim < 3 or record[x.name].shape[-1] % 2:
        return False
    shape = tuple(record[x.name].shape)
    broadcast = all(record[table.name].ndim <= len(shape) and all(
        a in (1, b) for a, b in zip(record[table.name].shape[::-1], shape[::-1])) for table in (cos, sin))
    return broadcast and not _fixed_table(gm, x) and _fixed_table(gm, cos) and _fixed_table(gm, sin)


def _grouped_softmaxes(gm: fx.GraphModule) -> dict[str, tuple[fx.Node, fx.Node, fx.Node]]:
    """Each division ``exp(s) / segment_sum(exp(s))[idx]`` -> its (exp, segment sum, gather), each read by nothing
    else (the sum's base too): an exp normalised over the groups of a fixed index table (`_Builder.group_softmax`)."""
    out = {}
    for n in gm.graph.nodes:
        if op_key(n) not in ("truediv", "div") or len(n.args) != 2 or n.kwargs:
            continue
        numerator, gathered = n.args
        if not isinstance(numerator, fx.Node) or op_key(numerator) != "exp" or not isinstance(gathered, fx.Node) \
                or op_key(gathered) != "getitem" or not isinstance(gathered.args[0], fx.Node):
            continue
        segment = gathered.args[0]
        if op_key(segment) not in SEGMENT_SUMS:
            continue
        source = node_argument(segment, "source" if op_key(segment).startswith("index") else "src", 3)
        base = segment.args[0]
        if source is numerator and set(numerator.users) == {segment, n} and set(segment.users) == {gathered} \
                and set(gathered.users) == {n} and isinstance(base, fx.Node) and set(base.users) == {segment}:
            out[n.name] = (numerator, segment, gathered)
    return out


def _read_only_by(gm: fx.GraphModule, nodes: set[str], roots: set[str]) -> set[str]:
    """The largest subset S of ``nodes`` whose every node is read only by S and ``roots`` (a fixpoint)."""
    users = {node.name: {user.name for user in node.users} for node in gm.graph.nodes}
    kept = set(nodes)
    while True:
        dropped = {name for name in kept if not users[name] <= kept | roots}
        if not dropped:
            return kept
        kept -= dropped


def _rotary_candidates(gms: list[fx.GraphModule], models: list[nn.Module],
                       records: list[Mapping[str, Any]]) -> dict[str, dict]:
    """The adds ``x * C + rotate_half(x) * S`` whose fixed tables are, in every build, ``c * cos`` and ``c * sin`` of
    positions times frequencies (a module buffer, or base^(-2i/d) from a literal pow base): RoPE written out with its
    tables, whatever their size (`_Builder.rotary_rope` reads it as rope when the varied axis is x's position axis).
    Tables that grow between builds and hold that structure but not rope's law reject. ``records`` are float64
    (`_exact_record`)."""
    named = [{node.name: node for node in gm.graph.nodes} for gm in gms]
    candidates = {}
    for name in [node.name for node in gms[0].graph.nodes if op_key(node) == "add"]:
        nodes = [names.get(name) for names in named]
        matches = [None if node is None else _rotary_match(gm, model, node, record)
                   for gm, model, node, record in zip(gms, models, nodes, records)]
        if any(match is None for match in matches):
            continue
        reason = next((match["reason"] for match in matches if "reason" in match), None)
        keys = {(m["x"].name, m["sign"], m["axis"], m["law"]["position_scale"], m["law"]["factor"],
                 m["law"].get("base"), getattr(m["law"].get("frequencies"), "name", None))
                for m in matches if "law" in m}
        if reason is None and len(keys) != 1:
            reason = "its rotation, position axis or rope law differs between builds"
        if reason is None:
            candidates[name] = matches[0]
        elif any(len({tuple(record[table].shape) for record in records}) > 1 for table in matches[0]["tables"]):
            raise FrontendError(f"{name}: x * cos + rotate_half(x) * sin with growing tables is not rope: {reason}")
    return candidates


def _parameter_operation(node, record, source_node, source, output, modules, parameter: str,
                         details: bool = False) -> str | tuple[str, float]:
    """Classify one use of a parameter as a storage view or a regular elementwise value map.

    Every probe uses a detached clone and restores the global RNG.  In particular, classification never relies on
    coincidental values in a synthetic input and never mutates either the recorded output or the model parameter.
    """
    target = node.target
    target_name = getattr(target, "__name__", str(target))
    if target_name == "detach":
        return "detached"

    def evaluate(replacement, *, preserve_dtypes=False):
        return _apply_parameter_operation(node, record, source_node, modules, replacement,
                                          parameter, preserve_dtypes=preserve_dtypes)

    if not isinstance(output, torch.Tensor) or output.dtype == torch.bool:
        raise FrontendError(f"{node.name}: operation {target_name} on parameter {parameter!r} must return a tensor")

    if output.untyped_storage().data_ptr() == source.untyped_storage().data_ptr():
        return "layout"
    if output.shape != source.shape or not source.is_floating_point():
        raise FrontendError(f"{node.name}: operation {target_name} "
                            f"on parameter {parameter!r} is not an elementwise map")

    if (output.is_floating_point() and output.dtype != source.dtype
            and torch.equal(output, source.to(dtype=output.dtype))):
        # Use high-precision inputs and preserve other operands' real dtypes: promoting a
        # low-precision parameter by multiplying an fp32 buffer is not a cast operation.
        generator = torch.Generator(device=source.device).manual_seed(0)
        probe = source.detach().to(torch.float64).clone(memory_format=torch.contiguous_format)
        random = torch.rand(probe.shape, dtype=probe.dtype, device=probe.device, generator=generator)
        for replacement in (probe + random + 0.5, random * 4 - 2):
            changed = evaluate(replacement, preserve_dtypes=True)
            if (not isinstance(changed, torch.Tensor) or changed.dtype != output.dtype
                    or not torch.equal(changed, replacement.to(output.dtype))):
                break
        else:
            return "layout"

    # These explicit storage-copy APIs are refused even at constant inputs, where equality cannot distinguish
    # a copy from a value map such as abs. Storage-sharing versions have already returned above.
    if target_name in {"clone", "contiguous", "reshape"}:
        raise FrontendError(f"{node.name}: copying operation {target_name} on parameter {parameter!r} is not supported")

    # Probe in float64: finite differences at the source dtype cannot distinguish the signal from rounding for
    # low-slope maps in fp16/bf16.  A contiguous clone is also essential for a transposed/sliced source: reshape on
    # a non-contiguous clone can itself be a copy, which used to silently discard the perturbation.
    probe = source.detach().to(dtype=torch.float64).clone(memory_format=torch.contiguous_format)
    flat = probe.reshape(-1)
    if not torch.isfinite(source).all():
        raise FrontendError(f"{node.name}: operation {target_name} "
                            f"on parameter {parameter!r} has non-finite initial values")
    if not flat.numel():
        raise FrontendError(f"{node.name}: value-changing map {target_name} of parameter {parameter!r} has no entries")
    if not torch.isfinite(output).all():
        raise FrontendError(f"{node.name}: operation {target_name} "
                            f"on parameter {parameter!r} has non-finite output at its real dtype")
    # one scalar function f of every entry, probed at a constant (the first entry's value everywhere); a non-constant
    # init is then read at each of its entries
    constant = torch.full_like(probe, float(flat[0]))
    positions = sorted({0, flat.numel() // 2, flat.numel() - 1})
    derivatives = []
    baseline = evaluate(constant)
    if not isinstance(baseline, torch.Tensor) or baseline.shape != source.shape or not baseline.is_floating_point():
        raise FrontendError(f"{node.name}: operation {target_name} "
                            f"on parameter {parameter!r} is not an elementwise map")
    finfo = max((torch.finfo(torch.float64), torch.finfo(baseline.dtype)), key=lambda info: info.eps)
    step = math.sqrt(finfo.eps) * max(1.0, float(flat.abs().max()))
    for position in positions:
        replacement = constant.clone(memory_format=torch.contiguous_format)
        replacement.reshape(-1)[position] += step
        changed = evaluate(replacement)
        if not isinstance(changed, torch.Tensor) or changed.shape != source.shape:
            raise FrontendError(f"{node.name}: operation {target_name} "
                                f"on parameter {parameter!r} is not an elementwise map")
        delta = (changed - baseline).reshape(-1)
        tolerance = 8 * finfo.eps * torch.maximum(baseline.abs(), changed.abs()).reshape(-1).clamp_min(1)
        affected = delta.abs() > tolerance
        if affected.sum().item() != 1 or not affected[position]:
            raise FrontendError(f"{node.name}: operation {target_name} "
                                f"on parameter {parameter!r} is not an elementwise map")
        derivatives.append(delta[position] / step)
    generator = torch.Generator(device=probe.device).manual_seed(0)
    perturbation = torch.rand(probe.shape, dtype=probe.dtype, device=probe.device, generator=generator).add_(0.5)
    slopes = (evaluate(constant + step * perturbation) - baseline) / (step * perturbation)
    if not torch.allclose(slopes, torch.full_like(slopes, derivatives[0]),
                          rtol=max(1e-4, 16 * math.sqrt(finfo.eps)), atol=1e-6):
        raise FrontendError(f"{node.name}: operation {target_name} "
                            f"on parameter {parameter!r} is a non-uniform elementwise map (dense perturbation)")
    # f and the exact f' (autograd) at every traced entry, in float64 and as executed (in float32 sigmoid'(17) is 0):
    # a forward difference reads a zero of f' as nonzero
    for values, executed in ((probe, False), (source.detach(), True)):
        entries = values.clone(memory_format=torch.contiguous_format).requires_grad_(True)
        at_init = evaluate(entries.clone(), preserve_dtypes=executed)     # a non-leaf: in-place maps replay too
        entry_slopes = (torch.autograd.grad(at_init.sum(), entries)[0] if at_init.requires_grad
                        else torch.zeros_like(entries))                     # no autograd path: no derivative
        at_init = at_init.detach()
        floor = math.sqrt(finfo.eps) * at_init.abs()        # f' bounded away from 0 relative to f (float64's eps)
        if not (torch.isfinite(at_init).all() and torch.all(at_init != 0)
                and torch.isfinite(entry_slopes).all() and torch.all(entry_slopes.abs() > floor)):
            raise FrontendError(f"{node.name}: value-changing map {target_name} of parameter {parameter!r} requires "
                                f"finite, nonzero f and f' at its initial values (in {entries.dtype})")
    result = ("value", float(sum(derivatives) / len(derivatives)))
    return result if details else result[0]


def _returned(item, value_of: Callable) -> list[tuple]:
    """Flattened (output leaf, value leaf) pairs of output ``item`` (``value_of``: a node's value)."""
    if isinstance(item, (tuple, list)):
        return [pair for child in item for pair in _returned(child, value_of)]
    return _leaves(item, value_of(item))


def _leaves(source, value) -> list[tuple]:
    if isinstance(value, (tuple, list)):
        return [pair for child in value for pair in _leaves(source, child)]
    return [(source, value)]


def _parameter_map_signature(value, source_node, record, modules):
    """Structural FX expression for a map, including literals and captured tensor values."""
    def encode(item):       # not itself recursive: a recursive closure is a reference cycle, keeping ``record`` alive
        return _parameter_map_signature(item, source_node, record, modules)

    if value is source_node or (isinstance(value, fx.Node) and value.op == source_node.op
                                and value.target == source_node.target):
        return ("parameter",)
    if isinstance(value, fx.Node):
        if value.op == "get_attr":
            captured = record[value.name]
            if isinstance(captured, torch.Tensor):
                captured = (str(captured.dtype), tuple(captured.shape), captured.detach().cpu().tolist())
            return (value.op, value.target, captured)
        if value.op == "call_module":
            module = modules[value.target]
            state = tuple((name, encode(tensor)) for name, tensor in module.state_dict().items())
            return (value.op, kind_of(module).__module__, kind_of(module).__qualname__, repr(module), state,
                    encode(value.args), encode(value.kwargs))
        target = getattr(value.target, "__module__", ""), getattr(value.target, "__qualname__", str(value.target))
        return (value.op, target, encode(value.args), encode(value.kwargs))
    if isinstance(value, (tuple, list)):
        return tuple(encode(item) for item in value)
    if isinstance(value, dict):
        return tuple(sorted((key, encode(item)) for key, item in value.items()))
    if isinstance(value, torch.Tensor):
        return (str(value.dtype), tuple(value.shape), value.detach().cpu().tolist())
    return value


def _apply_parameter_operation(node, record, source_node, modules, replacement, parameter,
                               *, preserve_dtypes=False):
    """Execute one retained elementwise parameter-map node on a new parameter value."""
    target_name = getattr(node.target, "__name__", str(node.target))
    if node.op not in ("call_function", "call_method", "call_module"):
        raise FrontendError(f"{node.name}: unsupported parameter operation {node.op!r}")

    def resolve(arg):
        if arg.name == source_node.name:
            return replacement
        value = record[arg.name]
        if isinstance(value, torch.Tensor):
            value = value.detach().clone().to(device=replacement.device)
        if not preserve_dtypes and isinstance(value, torch.Tensor) and value.is_floating_point():
            value = value.to(dtype=replacement.dtype)
        return value
    args = fx.map_arg(node.args, resolve)
    kwargs = fx.map_arg(node.kwargs, resolve)
    devices = [replacement.device] if replacement.device.type == "cuda" else []
    dtype = contextlib.nullcontext() if preserve_dtypes else _FloatDtype(replacement.dtype)
    try:
        if op_key(node) in BROADCASTS and node.args[0].name == source_node.name:     # a source axis not of one
            # entry is carried (`copy_extents`): the replacement's extent, not the base build's
            source, output = record[source_node.name].shape, record[node.name].shape
            lead = len(output) - len(source)
            return replacement.expand(*output[:lead], *(r if s != 1 else o
                                                        for o, s, r in zip(output[lead:], source, replacement.shape)))
        with torch.random.fork_rng(devices=devices), dtype:
            return _apply(node, args, kwargs, modules)
    except Exception as exc:
        raise FrontendError(f"{node.name}: operation {target_name} on parameter {parameter!r} "
                            f"is not an elementwise map: {exc}") from exc


def child_path(prefix: str, child: str) -> str:
    """The path of module ``prefix``'s child ``child`` ("" is the model root)."""
    return f"{prefix}.{child}" if prefix else child


def stack_stream(prefix: str) -> str:
    """The engine tensor of stack ``prefix``'s residual stream (a name with a '.', which no FX node has)."""
    return f"{prefix}.stream"


def stack_block(prefix: str, outside: frozenset[str], path: str) -> str | None:
    """The block of stack ``prefix`` holding module, parameter or buffer ``path``: the child of the stack's container
    it lies in, unless that name is ``outside`` the blocks (`Traced.stack_outside`)."""
    if prefix and not path.startswith(prefix + "."):
        return None
    block = path[len(prefix) + 1 if prefix else 0:].split(".", 1)[0]
    return block if block and block not in outside else None


def stack_member(outside: Mapping[str, frozenset[str]], path: str) -> tuple[str, str] | None:
    """(stack, block) for a ``path`` inside a block of one of the stacks ``outside`` is keyed by (`stack_block`)."""
    return next(((prefix, block) for prefix, names in outside.items()
                 if (block := stack_block(prefix, names, path)) is not None), None)


def module_paths(node) -> list[str]:
    """The module paths of FX ``node``'s module stack, in fx's and in Dynamo's (``L['self']...``) spelling."""
    module_stack = node.meta.get("nn_module_stack") or {}
    paths = list(module_stack)
    paths.extend(value[0] for value in module_stack.values()
                 if isinstance(value, tuple) and value and isinstance(value[0], str))
    paths.extend(re.sub(r"\[['\"]?([^'\"\]]+)['\"]?\]", r".\1", path.removeprefix("L['self']."))
                 for path in tuple(paths) if path.startswith("L['self']"))
    return paths


def node_block(node, outside: Mapping[str, frozenset[str]]) -> tuple[str, str] | None:
    """(stack, block) of the repeated block FX ``node`` lies in, None outside every block (`stack_member`)."""
    return next((member for path in module_paths(node) if (member := stack_member(outside, path)) is not None), None)


def _blocks(nodes, block_of: Callable) -> dict:
    """Each block's nodes in order, by its ``block_of`` key (stack, block; None outside every block)."""
    found = {}
    for n in nodes:
        if (key := block_of(n)) is not None:
            found.setdefault(key, []).append(n)
    return found


def carried_chains(nodes, block_of: Callable, streams: Mapping) -> dict:
    """Per stack block whose carried outgoing values (those read outside it that `_carried` finds a chain for, from its
    stream ``streams[key]`` where given) each lie on the way to the last: the outside value they are carried from, then
    the block's nodes from the last one back to it. The stream's updates are the adds among them: an add of the stream
    inside a branch (``x + f(x + cond)``) is not one. What else is read of the block is
    `_Builder.refuse_other_feedback`'s."""
    leaves, chains = _leaf_functions(), {}
    for n in nodes:
        key = block_of(n)
        if key is not None and any(block_of(user) != key for user in n.users):
            chains.setdefault(key, []).append(_carried(n, key, block_of, leaves, streams.get(key)))
    chains = {key: [chain for chain in found if chain is not None] for key, found in chains.items()}
    longest = {key: max(found, key=len) for key, found in chains.items() if found}
    return {key: chain for key, chain in longest.items() if all(set(other) <= set(chain) for other in chains[key])}


AFFINE_NORMS = (F.layer_norm, F.rms_norm)      # their first argument is the data, the others its gain and bias


def _carried(n, key, block_of: Callable, leaves: Mapping, stream) -> list | None:
    """The node outside block ``key`` that ``n`` is carried from inside it (``stream`` unless None), then the nodes
    from ``n`` back to it: through the skip of an add (the operand its other one is computed from; where neither is,
    the one that is that outside node or itself carried from it: ``x + f(x) + g(x)``; a subtraction's minuend), the
    stream of a stream-update call, the data operand of an affine norm and the one value input of any other node.
    None: no such chain (an add of two outside values, a node of several inputs) or one without an update (a block
    that is no residual)."""
    chain, updated = [], False
    while block_of(n) == key:
        chain.append(n)
        operands = [a for a in n.args[:2] if isinstance(a, fx.Node)]
        update = n.op == "call_function" and getattr(leaves.get(n.target), "stream_role", None) == "update"
        if op_key(n) in ("add", "iadd", *SUBTRACTIONS):
            # (a skip read through nn.Identity or a cast: its identity root is what the other operand reads)
            skips = [a for a in operands[:1 if op_key(n) in SUBTRACTIONS else 2]
                     if any(identity_root(a) in _ancestors([b]) for b in operands if b is not a)]
            skips = skips or [a for a in operands if block_of(a) != key and stream in (None, a)
                              or _carried(a, key, block_of, leaves, stream)]
        elif update:
            skips = operands[:1]
        elif n.op == "call_function" and n.target in AFFINE_NORMS:
            skips = [node_argument(n, "input", 0)]      # the data, not a gain or bias
        else:
            skips = [m for m in _value_inputs(n) if not size_read(m)]       # (not a shape it is laid out by)
        if len(skips) != 1:
            return None
        updated = updated or update or op_key(n) in ("add", "iadd", *SUBTRACTIONS)
        (n,) = skips
    return [n, *chain] if updated and stream in (None, n) else None


def _signature(block: list) -> tuple:
    """A block's structure: each node's op, its node operands as indices in the block or "outside"."""
    index = {n: i for i, n in enumerate(block)}
    return tuple((op_key(n) or n.op, tuple(index.get(a, "outside") for a in n.args if isinstance(a, fx.Node)))
                 for n in block)


def _candidates(block: list, key, block_of: Callable) -> dict:
    """A block's stream updates' operands from outside it, by position (index in the block, argument index): a residual
    add's one such operand, or the first argument of a traced function whose primitive updates a stream."""
    leaves, found = _leaf_functions(), {}

    def outside(a):
        return isinstance(a, fx.Node) and block_of(a) != key

    for i, n in enumerate(block):
        args = [identity_root(a) for a in n.args]      # a stream read through nn.Identity or a cast is the stream
        if op_key(n) in ("add", "iadd", *SUBTRACTIONS):
            operands = [j for j, a in enumerate(args) if outside(a)]
            if len(operands) == 1:
                found[i, operands[0]] = args[operands[0]]
        elif n.op == "call_function" and getattr(leaves.get(n.target), "stream_role", None) == "update" \
                and args and outside(args[0]):
            found[i, 0] = args[0]
    return found


def stream_positions(nodes, block_of: Callable) -> dict[str, tuple[tuple, frozenset]]:
    """Per stack with two blocks in ``nodes``: their one `_signature`, and the positions (`_candidates`) where a block
    reads a value its predecessors computed: where the blocks carry the stream."""
    blocks, found = _blocks(nodes, block_of), {}
    for prefix in dict.fromkeys(key[0] for key in blocks):
        keys = [key for key in blocks if key[0] == prefix]
        signatures = {_signature(blocks[key]) for key in keys}
        if len(signatures) > 1:
            raise FrontendError(f"stack {prefix!r}: its blocks execute different node structures (in a deeper build)")
        earlier, positions = set(), set()
        for key in keys:
            positions.update(at for at, a in _candidates(blocks[key], key, block_of).items() if _reads(a, earlier))
            earlier.update(blocks[key])
        if positions:
            found[prefix] = (signatures.pop(), frozenset(positions))
    return found


def stream_inputs(nodes, block_of: Callable, carried: Mapping[str, tuple[tuple, frozenset]]) -> dict:
    """Per block (``block_of``: a node's (stack, block), None outside every block), the node entering it as the residual
    stream: the start of its carried chain (`carried_chains`); where no one chain is found (two outside values carried
    to its output), its update operand at the positions its stack's blocks carry the stream at (`stream_positions` of
    ``nodes``, else ``carried``, read from a deeper build), else its one candidate."""
    carried = {**carried, **stream_positions(nodes, block_of)}
    chains, found = carried_chains(nodes, block_of, {}), {}
    for key, block in _blocks(nodes, block_of).items():
        if key in chains:
            found[key] = chains[key][0]
            continue
        if not (candidates := _candidates(block, key, block_of)):
            continue
        if key[0] in carried:
            signature, at = carried[key[0]]
            if _signature(block) != signature:
                raise FrontendError(f"stack {key[0]!r}: block {key[1]!r} differs in structure from the deeper build's "
                                    "blocks, so where they carry the stream does not apply to it")
            streams = list(dict.fromkeys(candidates[p] for p in at))
            reason = f"the deeper build's blocks carry it at {sorted(at)}"
        else:
            streams = list(dict.fromkeys(candidates.values()))
            reason = "no deeper build shows which one the blocks carry"
        if len(streams) != 1:
            raise FrontendError(f"stack {key[0]!r}: no unique residual stream in block {key[1]!r}: updates add "
                                f"{sorted(a.name for a in candidates.values())}; {reason}")
        found[key] = streams[0]
    return found


def _reads(node: fx.Node, sources: set) -> bool:
    """Whether ``node`` is computed from a node of ``sources``."""
    seen, todo = set(), [node]
    while todo:
        n = todo.pop()
        if n in sources:
            return True
        if n not in seen:
            seen.add(n)
            todo.extend(n.all_input_nodes)
    return False


def _own_tensors(module: nn.Module) -> frozenset[str]:
    """The names of the parameters and buffers registered on ``module`` itself."""
    return frozenset(name for name, _ in (*module.named_parameters(recurse=False), *module.named_buffers(recurse=False)))


def _check_stacks(outside: Mapping[str, frozenset[str]], models: list[nn.Module]) -> None:
    """Each stack's container holds exactly one block in every traced build, and no stack lies inside another's block."""
    nested = next(((outer, inner) for outer in outside for inner in outside
                   if inner != outer and stack_block(outer, outside[outer], inner) is not None), None)
    if nested is not None:
        raise FrontendError(f"stacks {nested[0]!r} and {nested[1]!r} are nested: a stack inside another stack's block "
                            "is not traced")
    for prefix, others in outside.items():
        for model in models:
            try:
                container = model.get_submodule(prefix)
            except AttributeError:
                raise FrontendError(f"stack {prefix!r}: the model has no module {prefix!r}") from None
            blocks = [name for name, _ in container.named_children() if name not in others]
            if len(blocks) != 1:
                raise FrontendError(f"stack {prefix!r}: trace one block per stack (the build has {len(blocks)} "
                                    f"blocks: {blocks})")


def _child_graphs(gm: fx.GraphModule, model: nn.Module, prefix: str) -> dict[str, tuple]:
    """The `_block_graph` of each child of ``model``'s container ``prefix`` that its concrete trace ``gm`` executes."""
    children, found = dict(model.get_submodule(prefix).named_children()), {}
    buffers = {name for name, _ in model.named_buffers(remove_duplicate=False)}
    for node in gm.graph.nodes:
        child = next((name for path in module_paths(node)
                      if (name := stack_block(prefix, frozenset(), path)) in children), None)
        if child is not None:
            found.setdefault(child, []).append(node)
    return {child: _block_graph(gm, child_path(prefix, child), nodes, buffers) for child, nodes in found.items()}


def _renumbered(base: nn.Module, deeper: nn.Module, name: str) -> str:
    """Why ``deeper`` lacks ``base``'s parameter ``name``, where a module that grew holds another child at its place."""
    parts, held = name.split("."), dict(deeper.named_modules(remove_duplicate=False))
    for i in range(1, len(parts)):
        prefix, child = ".".join(parts[:i - 1]), parts[i - 1]
        if child_path(prefix, child) not in held:       # the paths part before any container grew
            return ""
        if len(list(held[prefix].children())) > len(list(base.get_submodule(prefix).children())):
            return (f": module {prefix!r} grew and its child {child!r} is not the base build's (it has no "
                    f"{'.'.join(parts[i:])!r}): put each repeated run in its own container module")
    return ""


def repeated_blocks(base: nn.Module, deeper: nn.Module, concrete: Callable) -> dict[str, frozenset[str]]:
    """The stacks a deeper build repeats, as `Traced.stack_outside`: each parameter it adds over ``base`` lies in a new
    child of a module both builds have (the stack's container, "" for the root), paired by structure with the one
    child of the base container that executes the same operations, whatever its attribute names (`_block_graph` on
    the builds' traces ``concrete(model)``); the container's other children (a distinct first block among them) and
    own tensors are not blocks. Empty when the builds have the same parameters (a width axis)."""
    old = {name for name, _ in base.named_parameters(remove_duplicate=False)}
    new = {name for name, _ in deeper.named_parameters(remove_duplicate=False)}
    if old - new:
        lacking = sorted(old - new)
        raise FrontendError(f"a build lacks parameters of the base build: {lacking[:3]}"
                            + _renumbered(base, deeper, lacking[0]))
    modules = {name for name, _ in base.named_modules(remove_duplicate=False)}
    added = {}
    for name in sorted(new - old):
        parts = name.split(".")
        i = next(i for i in range(len(parts)) if ".".join(parts[:i + 1]) not in modules)
        if i == len(parts) - 1:
            raise FrontendError(f"{name}: a deeper build's parameter that is not in a new copy of a base build's block")
        added.setdefault(".".join(parts[:i]), set()).add(parts[i])
    found = {}
    for prefix, children in added.items():
        container = base.get_submodule(prefix)
        blocks = _child_graphs(concrete(base), base, prefix)
        deep = _child_graphs(concrete(deeper), deeper, prefix)
        paired = {}
        for child in sorted(children):
            if child not in deep:
                raise FrontendError(f"stack {prefix!r}: the forward does not execute added block {child!r}")
            pairs = [block for block, (graph, _) in blocks.items()
                     if _across_builds(graph) == _across_builds(deep[child][0])]
            if len(pairs) > 1:
                raise FrontendError(f"stack {prefix!r}: trace one block per stack (added block {child!r} pairs "
                                    f"ambiguously with base blocks {pairs})")
            if not pairs:
                raise FrontendError(f"stack {prefix!r}: added blocks do not execute the same operations as the base "
                                    f"block ({child!r} pairs with none of {sorted(blocks)}): the base build lacks one "
                                    "repeated block (after a distinct first block, count only the repeated ones)")
            paired.setdefault(pairs[0], []).append(child)
        if len(paired) > 1:
            raise FrontendError(f"module {prefix!r} holds the blocks of {len(paired)} stacks (added blocks pair with "
                                f"{paired}): put each stack in its own container module")
        (block,) = paired
        found[prefix] = (frozenset(name for name, _ in container.named_children()) - {block}) | _own_tensors(container)
        for model in (base, deeper):
            named = [(name, parameter_identity(parameter), stack_block(prefix, found[prefix], name))
                     for name, parameter in model.named_parameters(remove_duplicate=False)]
            outside = {identity for _, identity, owner in named if owner is None}
            owners = {}
            for name, identity, owner in named:
                if owner is None:
                    continue
                if identity in outside:
                    raise FrontendError(f"stack {prefix!r}: parameter {name!r} is shared outside the repeated stack")
                if owners.setdefault(identity, owner) != owner:
                    raise FrontendError(f"stack {prefix!r}: parameter {name!r} is shared between repeated blocks")
        held = {}       # the deeper build's blocks: one computation, numeric constants included
        for name, _ in deeper.get_submodule(prefix).named_children():
            if name in found[prefix]:
                continue
            graph, names = deep.get(name, ((), ()))
            if _across_builds(graph) != _across_builds(blocks[block][0]) or held.setdefault("graph", graph) != graph:
                raise FrontendError(f"stack {prefix!r}: added blocks do not execute the same operations as the base "
                                    "block")
            if names != blocks[block][1]:
                raise FrontendError(f"stack {prefix!r}: block {name!r} executes the same operations as base block "
                                    f"{block!r} on differently named attributes ({names} for {blocks[block][1]}); "
                                    "engine names are block-relative paths, so a stack's blocks name them alike")
    return found


def _node_operands(node: fx.Node) -> list[fx.Node]:
    """``node``'s node arguments in argument order, repeats kept (equal block structures list them alike)."""
    found = []
    fx.map_arg((node.args, node.kwargs), found.append)
    return found


def _check_stack_connections(base, deeper, outside, concrete):
    """Each stack's blocks in the deeper build's execution order, checked on the builds' traces ``concrete(model)``:
    a block reads its predecessor's one output where the first block reads the stream entering the stack, and
    otherwise the very nodes the first block reads; only the last block's output leaves the stack; and the deeper
    build with every stack collapsed to its first block is the base build."""
    signatures, order = [], {}
    for model in (base, deeper):
        gm = concrete(model)
        tensors = {name for name, _ in (*model.named_parameters(remove_duplicate=False),
                                        *model.named_buffers(remove_duplicate=False))}
        blocks = _blocks(gm.graph.nodes, lambda n: node_block(n, outside))
        stands = {}         # a later block's node -> the first block's node at its place
        for prefix in sorted(outside):
            members = {name for name, _ in model.get_submodule(prefix).named_children() if name not in outside[prefix]}
            chain = [key for key in blocks if key[0] == prefix]
            if {key[1] for key in chain} != members:
                raise FrontendError(f"stack {prefix!r}: blocks must execute once in sequential order (the forward "
                                    f"executes {[key[1] for key in chain]} of {sorted(members)})")
            first, entries, shared = blocks[chain[0]], set(), set()
            for previous, current in zip(chain, chain[1:]):
                block = blocks[current]
                if len(block) != len(first):
                    raise FrontendError(f"stack {prefix!r}: block {current[1]!r} differs in structure from block "
                                        f"{chain[0][1]!r}")
                refusal = f"stack {prefix!r}: repeated block connections are not sequential: block {current[1]!r} "
                carried = set()
                for node, twin in zip(block, first):
                    for read, entry in zip(_node_operands(node), _node_operands(twin)):
                        source = node_block(read, outside)
                        if read is entry:
                            shared.add(read)
                        if source == current or read is entry:
                            continue
                        if source == previous:
                            carried.add(read)
                            entries.add(entry)
                        elif source is not None and source[0] == prefix:
                            raise FrontendError(f"{refusal}reads block {source[1]!r}, not only its predecessor "
                                                f"{previous[1]!r}")
                        else:
                            via = " (computed outside the blocks from an earlier block's output)" if _reads(
                                read, {n for key in chain for n in blocks[key]}) else ""
                            raise FrontendError(
                                f"{refusal}reads {read.name}{via} where block {chain[0][1]!r} reads {entry.name}: "
                                "a tensor per block from outside the stack (a U-Net skip) has no depth rule")
                if len(carried) != 1 or len(entries) != 1:
                    raise FrontendError(f"{refusal}reads {sorted(n.name for n in carried)} of its predecessor "
                                        f"{previous[1]!r} where block {chain[0][1]!r} reads "
                                        f"{sorted(n.name for n in entries)} (one value, the stream, is carried)")
                leak = next(((n, user) for n in blocks[previous] for user in n.users
                             if node_block(user, outside) not in (previous, current)), None)
                if leak is not None:
                    raise FrontendError(
                        f"stack {prefix!r}: repeated block connections are not sequential: {leak[0].name} of block "
                        f"{previous[1]!r} is read by {leak[1].name} outside the next block: only the last block's "
                        "output leaves a stack")
                stands.update(zip(block, first))
            both = {identity_root(n) for n in entries} & {identity_root(n) for n in shared}
            if both:
                raise FrontendError(f"stack {prefix!r}: block {chain[0][1]!r} reads {sorted(n.name for n in both)} as "
                                    "both the stream entering the stack and a tensor every block reads, which one "
                                    "traced block cannot tell apart")
            order[prefix] = tuple(key[1] for key in chain)
        kept = [node for node in gm.graph.nodes if node not in stands]
        indices = {node: i for i, node in enumerate(kept)}

        def target(node):
            if node.op == "get_attr" and node.target not in tensors:      # a constant the trace lifted: fx numbers it
                return _fx_key(attribute(gm, node.target), None)
            member = node_block(node, outside)
            if member is not None and isinstance(node.target, str) and node.target.startswith(child_path(*member)):
                return member[0] + ":" + node.target[len(child_path(*member)):]
            return node.target

        signatures.append([(node.name, _across_builds((node.op, target(node), *_marked(node, *(
            _fx_key(value, lambda n: ("node", indices[stands.get(n, n)])) for value in (node.args, node.kwargs))))))
            for node in kept])
    differs = next((name for (name, one), (_, other) in zip(*signatures) if one != other), None)
    if differs is not None or len(signatures[0]) != len(signatures[1]):
        raise FrontendError(f"stacks {sorted(outside)!r}: deeper connections or returns differ from sequential "
                            f"stacking (at {differs or 'the end of the forward'})")
    return order


def _fx_key(value, node: Callable | None):
    """An fx argument or attribute as a comparable key: a node by ``node``, a tensor by dtype, shape and values."""
    if isinstance(value, fx.Node):
        return node(value)
    if isinstance(value, torch.Tensor):
        return (str(value.dtype), tuple(value.shape), value.detach().cpu().tolist())
    if isinstance(value, slice):
        return ("slice", *(_fx_key(part, node) for part in (value.start, value.stop, value.step)))
    if isinstance(value, (tuple, list)):
        return tuple(_fx_key(item, node) for item in value)
    if isinstance(value, dict):
        return tuple((key, _fx_key(item, node)) for key, item in sorted(value.items()))
    return value


def _block_graph(gm: fx.GraphModule, path: str, nodes: list, buffers: set[str]) -> tuple[tuple, tuple]:
    """(signature, names) of the block at module ``path``, from its ``nodes`` in the model's concrete trace ``gm``
    (``buffers``: the model's own): the executed operations, retaining constants but excluding parameter values, with
    each parameter, buffer and submodule bound by its first-use position (shared parameters share one) and each node
    read from outside the block marked as such; and the block-relative attribute paths at those positions. Equal
    signatures mean the same computation of the same outside reads whatever the attribute names."""
    indices = {node: k for k, node in enumerate(nodes)}
    parameters = dict(gm.named_parameters(remove_duplicate=False))
    paths = {}
    for name, parameter in parameters.items():
        if name.startswith(path + "."):
            paths.setdefault(parameter_identity(parameter), []).append(name[len(path) + 1:])
    slots, names = {}, []

    def slot(key, bound) -> int:
        if key not in slots:
            slots[key] = len(names)
            names.append(bound)
        return slots[key]

    def encode(value):      # a node of the block by its place; which outside node is read, `_check_stack_connections`
        return _fx_key(value, lambda n: ("node", indices[n]) if n in indices else ("outside",))

    def bind(parameter) -> tuple:
        identity = parameter_identity(parameter)
        return (slot(("parameter", identity), tuple(paths.get(identity, ()))), tuple(parameter.shape),
                parameter.stride(), str(parameter.dtype), parameter.requires_grad)

    def relative(target: str) -> str:
        return target[len(path) + 1:] if (target + ".").startswith(path + ".") else target

    result = []
    for node in nodes:
        target = node.target
        if node.op == "get_attr" and target in parameters:
            target = ("parameter", *bind(parameters[target]))
        elif node.op == "get_attr":
            # a tensor the trace lifted (a constant) is not the user's attribute: compared by value, named by none
            named = relative(target) if target in buffers else None
            target = ("tensor", slot(("tensor", target), named), _fx_key(attribute(gm, target), None))
        elif node.op == "call_module":
            child = gm.get_submodule(target)
            held = tuple((name, tuple(value.shape), str(value.dtype)) for name, value in child.named_buffers())
            target = (slot(("module", target), relative(target)), type(child),
                      _fx_key({key: value for key, value in vars(child).items() if not key.startswith("_")}, None),
                      held, tuple((name, *bind(parameter))
                                  for name, parameter in child.named_parameters(remove_duplicate=False)))
        args, kwargs = node.args, node.kwargs
        if target is torch._assert:     # its message names the trace's proxies, not the computation
            args = args[:1]
            kwargs = {key: value for key, value in kwargs.items() if key != "message"}
        result.append((node.op, target, *_marked(node, encode(args), encode(kwargs))))
    return tuple(result), tuple(names)


def _numeric_sites(gm: fx.GraphModule, block_of: Callable) -> list[tuple[tuple, fx.Node, str, Any]]:
    """Each numeric constant (`defn.surface.numeric_args`) of ``gm``'s traced calls: (its key, its call, the attribute,
    its value), keyed by (its stack or None, the call's target, its place among those in its block, the attribute),
    which the blocks of one stack share."""
    found, seen = [], Counter()
    for node in gm.graph.nodes:
        primitive = traced_functions().get(node.target) if node.op == "call_function" else None
        for argument, (index, key, default) in numeric_args(primitive).items():
            block = block_of(node)
            seen[block, node.target, argument] += 1
            value = node.kwargs.get(key, node.args[index] if len(node.args) > index else default)
            found.append(((None if block is None else block[0], node.target, seen[block, node.target, argument],
                           argument), node, argument, value))
    return found


def _numeric_values(gm: fx.GraphModule, block_of: Callable) -> dict[tuple, tuple[str, str, Any]]:
    """`_numeric_sites` outside every stack and in each stack's first block (the later ones hold its values,
    `repeated_blocks`): key -> (the call, the attribute, its value)."""
    found = {}
    for key, node, argument, value in _numeric_sites(gm, block_of):
        found.setdefault(key, (node.name, argument, value))
    return found


def _numeric_depths(base: fx.GraphModule, deeper: fx.GraphModule, block_of: Callable,
                    blocks: int) -> dict[tuple[str, str], Fraction]:
    """Each base-build numeric constant's exponent along a depth axis, from its value in the base build (one block per
    stack) and in a build of ``blocks`` blocks; one that moves is refused unless a power of the depth (the target build
    is its third reading, `_Builder.numeric`)."""
    deep = _numeric_values(deeper, block_of)
    out = {}
    for key, (name, argument, value) in _numeric_values(base, block_of).items():
        other = deep[key][2]
        if isinstance(value, fx.Node) or isinstance(other, fx.Node):
            raise FrontendError(f"{name}: numeric constant {argument} is computed at run time: pass it as a number")
        if other == value:
            continue
        if not value or other / value <= 0:
            raise FrontendError(f"{name}: numeric constant {argument} vanishes or changes sign with depth: "
                                f"{value} at 1 block, {other} at {blocks}")
        exponent = _exponent_reading(other / value, blocks)
        if not math.isclose(blocks ** float(exponent), other / value, rel_tol=1e-9):
            raise FrontendError(f"{name}: numeric constant {argument} is no power of the depth: {value} at 1 block, "
                                f"{other} at {blocks}")
        out[(name, argument)] = exponent
    return out


def _marked(node: fx.Node, args: tuple, kwargs: tuple) -> tuple[tuple, tuple]:
    """A call's encoded ``args`` and ``kwargs`` (`_fx_key`) with its numeric constants marked `_Numeric`: read through
    their law (`_Builder.numeric`), not compared across builds of other depths (`_across_builds`)."""
    primitive = traced_functions().get(node.target) if node.op == "call_function" else None
    for index, key, _ in numeric_args(primitive).values():
        args = tuple(_Numeric(a) if k == index else a for k, a in enumerate(args))
        kwargs = tuple((k, _Numeric(a) if k == key else a) for k, a in kwargs)
    return args, kwargs


@dataclass(frozen=True)
class _Numeric:
    """A numeric constant's value in a block's signature (`defn.surface.numeric_args`): the blocks of one build hold it
    equal; builds of other depths may not (a constant of the total depth), which its law over the probes reads."""
    value: Any


def _across_builds(signature):
    """``signature`` (`_block_graph`) with each numeric constant's value dropped: the blocks of two builds compared."""
    if isinstance(signature, _Numeric):
        return _Numeric(None)
    return tuple(map(_across_builds, signature)) if isinstance(signature, tuple) else signature


def _permutation_order(node: fx.Node, rank: int) -> list[int]:
    name = op_key(node)

    def argument(index: int, key: str):
        if key in node.kwargs:
            return node.kwargs[key]
        if len(node.args) > index:
            return node.args[index]
        raise FrontendError(f"{node.name}: {name} requires {key}")

    def axis(value, key: str) -> int:
        if not isinstance(value, int) or isinstance(value, bool):
            raise FrontendError(f"{node.name}: {name} {key} must be an integer axis")
        if not -rank <= value < rank:
            raise FrontendError(f"{node.name}: {name} {key} axis {value} is out of range for rank {rank}")
        return value % rank

    if name == "t" or name == "getattr" and node.args[1] == "T":
        return list(reversed(range(rank)))
    if name == "getattr" and node.args[1] == "mT":
        return [*range(rank - 2), rank - 1, rank - 2]
    if name == "permute":
        if "dims" in node.kwargs:
            dims = node.kwargs["dims"]
        else:
            dims = node.args[1:]
            if len(dims) == 1 and isinstance(dims[0], (tuple, list)):
                dims = dims[0]
        if not isinstance(dims, (tuple, list)):
            raise FrontendError(f"{node.name}: permute dims must be a sequence of integer axes")
        order = [axis(value, "dims") for value in dims]
        if len(order) != rank or len(set(order)) != rank:
            raise FrontendError(f"{node.name}: permute dims must contain each of {rank} axes exactly once")
        return order
    if name == "transpose":
        first = axis(argument(1, "dim0"), "dim0")
        second = axis(argument(2, "dim1"), "dim1")
        order = list(range(rank))
        order[first], order[second] = order[second], order[first]
        return order
    if name == "movedim":
        raw_sources = argument(1, "source")
        raw_destinations = argument(2, "destination")
        raw_sources = (raw_sources,) if isinstance(raw_sources, int) else raw_sources
        raw_destinations = (raw_destinations,) if isinstance(raw_destinations, int) else raw_destinations
        if not isinstance(raw_sources, (tuple, list)) or not isinstance(raw_destinations, (tuple, list)):
            raise FrontendError(f"{node.name}: movedim source and destination must be integer axes or sequences")
        sources = [axis(value, "source") for value in raw_sources]
        destinations = [axis(value, "destination") for value in raw_destinations]
        if len(sources) != len(destinations):
            raise FrontendError(f"{node.name}: movedim source and destination must have equal length")
        if len(set(sources)) != len(sources) or len(set(destinations)) != len(destinations):
            raise FrontendError(f"{node.name}: movedim source and destination axes must be unique")
        order = [value for value in range(rank) if value not in sources]
        for destination, source in sorted(zip(destinations, sources)):
            order.insert(destination, source)
        return order
    raise FrontendError(f"{node.name}: unsupported permutation operation {name}")


class _Part(NamedTuple):
    """A contiguous slice of a batch: the node holding the whole, the slice's [start, stop) rows and the whole's rows,
    per build."""
    whole: str
    ranges: tuple[tuple[int, int], ...]
    rows: tuple[int, ...]


class _Builder:
    def __init__(self, axes, models, gms, records, exact_records, layouts, free, stacks, outside, rotary, redraw,
                 carried, pretrained=None, objective=None, targets=(), read_log: Reads | None = None):
        self.objective = objective                   # `trace`'s
        self.read_log = Reads() if read_log is None else read_log       # what it reads off the builds' modules
        self.raw_modules = [dict(m.named_modules()) for m in models]
        models = [self.read_log.view(model, k, "") for k, model in enumerate(models)]
        self.axes, self.models, self.gms, self.records = axes, models, gms, records
        # builds after the probes: (label, axis values) of a target fold, whose readings must continue the probes' laws
        self.targets = list(targets)
        self.probe_count = len(models) - len(self.targets)
        self.reads: list[tuple[str, tuple, Law | None]] = []    # (where, its probe values, its law; None: fixed)
        self.rotary = rotary                 # add -> its rope reading (`_rotary_candidates`)
        # node -> the candidates reading it, for the nodes only candidates read (a rotation two of them share too)
        inner = _read_only_by(gms[0], {name for add, match in self.rotary.items() for name in match["read"] - {add}},
                              set(self.rotary))
        self.rotary_inner = {name: [add for add, match in self.rotary.items() if name in match["read"]]
                             for name in inner}
        self.exact_records = exact_records     # float64 values, for the fixed tables the graph stores
        self.attached: set[str] = set()        # buffers whose declared family an op carries
        self.copy_roles: dict[str, dict] = {}  # copy -> its axes (from the end) sized by an extent (`copy_extents`)
        self.batch_copies: set[tuple] = set()  # (node, axis from the end): a batch copy its uses must read as the batch
        self.grouped = _grouped_softmaxes(gms[0])        # division -> its grouped softmax's nodes
        self.grouped_inner = {m.name for parts in self.grouped.values() for m in (*parts, parts[1].args[0])}
        self.redraw = redraw                   # parameter -> its value in the base build under another seed
        self.pretrained = pretrained
        self.batch_extents: set[int] = set()       # the inputs' batch extents in the base build's example
        self.batch_sources: dict[str, frozenset[str]] = {}     # per node, the inputs whose batch rows it holds
        self.batch_parts: dict[str, tuple] = {}        # per node holding a slice of a batch: `_Part`
        self.batch_stacks: dict[str, list] = {}       # per batch cat of operands sharing examples: their blocks
        # models[1:] are one build per axis, then the third builds of the axes the pair moves: build_axes gives each
        # one's axis, third_builds each axis's third build's index (its pair build's for an axis the pair does not move)
        moving = [a for a, v in axes.items() if v[2] != v[1]]
        self.build_axes = [*axes, *moving, *(label for label, _ in self.targets)]
        self.third_builds = {a: 1 + len(axes) + moving.index(a) if a in moving else 1 + k for k, a in enumerate(axes)}
        self.current_node: str | None = None
        self.layouts, self.free, self.stacks = layouts, free, stacks
        self.stream_input: dict[str, str] = {}     # stack container -> name of the node that enters it
        self.streams: dict[str, Value] = {}        # stack container -> its stream value
        self._ancestors: dict = {}                 # `ancestors`
        self.certified: dict[str, list] = {}       # fx node -> its `extent_free` replays
        self.float64: dict[int, tuple] = {}        # build -> `graph_is_model`'s float64 model and graph
        self.handed_on: list[tuple] = []           # `note_feedback`
        self.witnessed: set[str] = set()           # stacks whose deeper build is executed (`hand_on`)
        self.carried: dict[str, set[str]] = {}     # stack container -> its block's carried chain (`carried_chains`)
        self.current_stack: str | None = None
        self.score_masks: dict[str, tuple] = {}     # mask fill -> (its fixed mask, true_means_visible), softmax applies
        self.g = Graph()
        self.dims: dict[tuple[int, ...], Dim] = {}
        self.unscaled: list[tuple] = []            # `Unscaled`'s (where, the nodes reading it, law)
        self.carried_readings: set[tuple] = set()  # readings a lowering carries into the graph (`carry`)
        self.values: dict[str, Any] = {}
        self.groups: dict[str, tuple] = {}         # node name -> the node in every build (base first)
        self.token_tables: dict[str, list] = {}    # token ids' node -> the rows (per build) of each table reading them
        self.computed_lookups: list[tuple] = []    # (node, ids node, window, ids input, its rows) per computed lookup
        self.lookup_balls: dict[str, set] = {}     # parameter -> its lookups' norm balls (None: none)
        self.param_owner: dict[tuple, str] = {}    # parameter_identity -> first parameter name (tied weights)
        self.param_orientation: dict[str, tuple[int, ...]] = {}
        self.traced = Traced(self.g, {a: v[0] for a, v in axes.items()}, stacks=dict(stacks),
                             stack_outside=dict(outside), stream_carried=carried)
        self.modules = [{path: self.read_log.view(module, k, path) for path, module in raw.items()}
                        for k, raw in enumerate(self.raw_modules)]
        self.params = [dict(m.named_parameters(remove_duplicate=False)) for m in models]

    @property
    def result(self) -> Traced:
        return self.traced

    # ----- helpers ------------------------------------------------------------------------------
    def exponents(self, values) -> dict[str, Fraction]:
        return dict(self.law(values).exponents)

    def law(self, values) -> Law:
        """A quantity's `Law` from its value in each build (base first, `probe_law`), continued at each target
        build."""
        if len(values) != len(self.models):
            raise RuntimeError(f"{self.current_node}: a reading of {len(values)} builds, not {len(self.models)}")
        probes = tuple(values[:self.probe_count])
        law, points = self.probe_law(probes), self.probe_points
        self.reads.append((self.current_node, probes, law))
        for build, ((label, point), actual) in enumerate(zip(self.targets, values[self.probe_count:]),
                                                         self.probe_count):
            observed = {axis: self.observed_extent(axis, rounded.extent, build, label)
                        for axis, rounded in law.rounded.items()}
            if not law.holds(actual, points, point, observed):
                traced = "; ".join(f"{axis} = {', '.join(f'{v:g}' for v in along)}"
                                   for axis, along in self.axes.items())
                raise FrontendError(f"{self.current_node}: {label} reads {actual!r}, where the trace predicts "
                                    f"{law.predicted(points, point):.6g} ({', '.join(map(repr, probes))} at {traced})")
        return law

    def observed_extent(self, axis: str, extent: tuple, build: int, label: str) -> int:
        """``build``'s own value of the rounded extent ``extent`` along ``axis``: refused where the places the probes
        read it at hold different values (which one a law rounds is then undetermined)."""
        values = {self.records[build][name].shape[dim]: f"{name} dim {dim}"
                  for name, dim in self.rounded_extents[axis][extent]}
        if len(values) > 1:
            raise FrontendError(f"{self.current_node}: {label} holds {extent} (the extent its law rounds at the "
                                f"probes) as {', '.join(f'{v} at {at}' for v, at in values.items())}: which one it "
                                "reads is ambiguous")
        return next(iter(values))

    def probe_law(self, probes: tuple) -> Law:
        """A quantity's `Law` from its value in each probe build: each axis's exponent read from its pair and checked
        at its third build (`_check_third_build`)."""
        out, rounded = {}, {}
        base = probes[0]
        for k, (axis, values_along) in enumerate(self.axes.items()):
            pair, third = probes[1 + k], probes[self.third_builds[axis]]
            if pair == base == third:      # fixed along this axis
                continue
            if any(v == 0 or (v < 0) != (base < 0) for v in (base, pair, third)):
                raise FrontendError(f"{self.current_node}: cannot scale quantities that vanish or change sign: "
                                    f"{probes}")
            ratio = values_along[1] / values_along[0]
            exponent = _exponent_reading(pair / base, ratio)
            if not math.isclose(ratio ** float(exponent), pair / base, rel_tol=1e-6):
                raise FrontendError(f"{self.current_node}: {probes} is not a power law along {axis} (e.g. a logarithm "
                                    "of a size)")
            power = self._check_third_build(axis, (base, pair, third), exponent)
            if pair != base:
                out[axis] = exponent
            if power is not None:
                extent, power = power
                rounded[axis] = Rounded(extent, values_along, _exponent_reading(extent[1] / extent[0], ratio), power)
        return Law(probes, out, rounded)

    def _check_third_build(self, axis: str, triple: tuple,
                           exponent: Fraction) -> tuple[tuple[int, int, int], float] | None:
        """Raise unless ``axis``'s third build continues the power law ``exponent`` its pair reads from ``triple``
        (values at base, pair, third): integers up to one rounding (`rounds_power_law`), scalars exactly or as an exact
        power of a `rounded_extents` integer (that extent and power returned, `rounded_power`)."""
        base, third, values_along = triple[0], triple[2], self.axes[axis]
        power = None
        if all(isinstance(v, numbers.Integral) for v in triple):
            fits = rounds_power_law(triple, [v ** float(exponent) for v in values_along])
        else:                          # or c * v**p of a rounded extent v, p read from the two pairs
            third_ratio = values_along[2] / values_along[0]
            fits = math.isclose(third_ratio ** float(exponent), third / base, rel_tol=1e-6) \
                or (power := self.rounded_power(axis, triple)) is not None
        if not fits:
            raise FrontendError(f"{self.current_node}: values {triple} at {axis} = {values_along} are not one "
                                f"power law: the pair reads {axis}^{exponent}, which the third build does not "
                                "continue (e.g. a clamped size)")
        return power

    @functools.cached_property
    def probe_points(self) -> list[dict[str, float]]:
        """Each probe build's axis values, base first (the build order `trace` gives: base, pairs, third builds)."""
        base = {axis: along[0] for axis, along in self.axes.items()}
        return [base, *({**base, axis: along[1]} for axis, along in self.axes.items()),
                *({**base, axis: along[2]} for axis, along in self.axes.items() if along[2] != along[1])]

    def rounded_power(self, axis: str, triple) -> tuple[tuple[int, int, int], float] | None:
        """A `rounded_extents` extent along ``axis`` whose (base, pair, third) values ``triple`` are an exact power of,
        with that power read from the pairs."""
        base, pair, third = triple
        for extent in sorted(self.rounded_extents[axis]):
            power = math.log(pair / base) / math.log(extent[1] / extent[0])
            if math.isclose((extent[2] / extent[0]) ** power, third / base, rel_tol=1e-6):
                return extent, power
        return None

    @functools.cached_property
    def rounded_extents(self) -> dict[str, dict[tuple[int, int, int], list[tuple[str, int]]]]:
        """Per axis, the traced integer extents (base, pair, third) that are one rounding of a power law but not an
        exact one, the integers a scalar the third build reads as off its law may be a power of, each with where it
        is read (node, axis): a target build's own extent there (`law`), one at every such place."""
        out = {}
        for k, (axis, values_along) in enumerate(self.axes.items()):
            builds = (self.records[0], self.records[1 + k], self.records[self.third_builds[axis]])
            out[axis] = {}
            for name, tensor in builds[0].items():
                if not isinstance(tensor, torch.Tensor) or not all(isinstance(b.get(name), torch.Tensor)
                                                                     and b[name].dim() == tensor.dim() for b in builds):
                    continue
                for dim, triple in enumerate(zip(*(b[name].shape for b in builds))):
                    base, pair, third = triple
                    if pair == base or 0 in triple:
                        continue
                    f = _exponent_reading(pair / base, values_along[1] / values_along[0])
                    exact = math.isclose((values_along[2] / values_along[0]) ** float(f), third / base, rel_tol=1e-6)
                    if not exact and rounds_power_law(triple, [v ** float(f) for v in values_along]):
                        out[axis].setdefault(triple, []).append((name, dim))
        return out

    def dim(self, *sizes: int) -> Dim:
        """The engine dim for an axis with these sizes in each build (base first)."""
        if sizes in self.dims:
            return self.dims[sizes]
        try:
            exps = self.exponents(sizes)
        except FrontendError as error:
            raise FrontendError(f"{error}{self.split_blocks(sizes)}") from error
        stem = f"n{sizes[0]}" if exps else f"f{sizes[0]}"
        name, i = stem, 1
        while name in self.g.dims:
            i += 1
            name = f"{stem}_{i}"
        d = self.g.dim(name, base_size=sizes[0], built_gcd=math.gcd(*sizes) if exps else None, **exps)
        self.dims[sizes] = d
        if exps:
            self.built(name, sizes)
        self.traced.base_sizes[name] = sizes[0]
        bounds = [(sizes[0] - 1, sizes[0] + 1)]
        for k, (axis, values_along) in enumerate(self.axes.items()):
            for i, at in ((1, 1 + k), (2, self.third_builds[axis])):
                ratio = (values_along[i] / values_along[0]) ** float(exps.get(axis, 0))
                bounds.append(((sizes[at] - 1) / ratio, (sizes[at] + 1) / ratio))
        self.traced.base_bounds[name] = (max(lo for lo, _ in bounds), min(hi for _, hi in bounds))
        return d

    def extents(self, shapes: list[torch.Size]) -> tuple[int | str | None, ...]:
        """Each axis of a tensor of these per-build ``shapes``: its fixed extent, else the name of the dim it grows as
        (None: none)."""
        return tuple(sizes[0] if len(set(sizes)) == 1 else self.dims[sizes].name if sizes in self.dims else None
                     for sizes in zip(*shapes))

    def split_blocks(self, sizes: tuple[int, ...]) -> str:
        """Why an axis of the current node with these ``sizes`` is refused where every read of it splits it into blocks
        (a fused projection's rows): which block is no power law, else that the blocks need a dim of their sum."""
        if self.current_node not in self.groups:
            return ""
        node = self.groups[self.current_node][0]
        users = list(node.users)
        if not users or any(op_key(user) not in {"split", "chunk", "tensor_split"} for user in users):
            return ""
        # each build's block sizes along an axis of ``sizes`` its pieces tile
        blocks = {tuple(tuple(piece.shape[k] for piece in r[user.name]) for r in self.records)
                  for user in users for k in range(len(self.shapes(node)[0])) if self.sizes(node, k) == sizes}
        blocks = {b for b in blocks if len(b[0]) > 1 and tuple(map(sum, b)) == sizes}
        if len(blocks) != 1:
            return ""
        blocks = list(zip(*blocks.pop()))
        for k, block in enumerate(blocks):
            try:
                self.exponents(block)
            except FrontendError:
                return f"; it is read split into blocks {blocks}, and block {k} is no power law either"
        return (f"; it is read split into blocks {blocks}, each a power law. Use separate tensors for blocks of "
                "different growth, for example separate projections")

    def factor(self, *values: float) -> Mono:
        return Mono.from_dict(self.exponents(values))

    def shapes(self, node) -> list[tuple]:
        return [tuple(r[node.name].shape) for r in self.records]

    def sizes(self, node, k: int) -> tuple[int, ...]:
        return tuple(s[k] for s in self.shapes(node))

    def record_extent(self, key: tuple[str, int], sizes: tuple[int, ...]):
        """Record a graph input axis's position extent (`extent`) and its least built size."""
        self.g.counts.position_extents[key] = self.extent(sizes)
        self.built(("input", *key), sizes)

    def built(self, leaf, sizes: tuple[int, ...]):
        """Lower a count leaf's `Graph.least_built` to its least size over these builds."""
        self.g.least_built[leaf] = min(self.g.least_built.get(leaf, min(sizes)), *sizes)

    def extent(self, sizes: tuple[int, ...]) -> tuple[int, Mono | None]:
        """A position count's base size (``sizes``: its size in each build) and scale (None: not a power law of the
        scaling axes)."""
        try:
            self.probe_law(tuple(sizes[:self.probe_count]))
        except FrontendError:           # no power law over the probes; a target's own is held to them below
            return sizes[0], None
        return sizes[0], self.factor(*sizes)

    def extent_entry(self, name: str, k: int) -> tuple:
        """Graph input ``name``'s axis ``k`` as a layout entry naming its recorded extent: the first input axis
        recording the same power law (`Graph.counts.position_extents`), so inputs of one extent share their layouts."""
        recorded = self.g.counts.position_extents[(name, k)]
        extents = self.g.counts.position_extents
        same = (key for key, extent in extents.items() if extent == recorded and extent[1] is not None)
        return ("input", *next(same, (name, k)))

    def input_layout(self, t: Tensor, axes) -> tuple:
        """Graph input ``t``'s layout from its traced axes, each position axis at its recorded extent; a per-sample
        feature vector keeps the one position `Graph.input` lays out a dense (batch, features) input at."""
        if [axis.role for axis in axes] == ["batch", "feat"]:
            return t.layout
        return tuple("batch" if axis.role == "batch" else axis.dim if axis.role == "feat"
                     else self.extent_entry(t.name, k) for k, axis in enumerate(axes))

    def axes_of(self, node) -> list[Axis] | None:
        """The axes of the traced value an FX node holds, if it holds one."""
        shaped = self.values.get(node.name) if isinstance(node, fx.Node) else None
        return list(shaped.axes) if isinstance(shaped, Value) else None

    def shape_axes(self, value) -> list[Axis] | None:
        """The axes a shape-valued FX expression lists (``x.shape``, ``x.size()``, a slice of one)."""
        if not isinstance(value, fx.Node):
            return None
        if (value.target is getattr and len(value.args) == 2 and value.args[1] == "shape"
                or value.op == "call_method" and value.target == "size" and len(value.args) == 1):
            return self.axes_of(value.args[0])
        if value.target is operator.getitem and len(value.args) == 2 and isinstance(value.args[1], slice):
            axes = self.shape_axes(value.args[0])
            return None if axes is None else axes[value.args[1]]
        return None

    def read_axis(self, value) -> Axis | None:
        """The axis of a traced value whose extent an FX scalar expression directly reads (``x.shape[k]``,
        ``b, t = x.shape[:2]``, ``x.size(k)``, ``sym_size``)."""
        if not isinstance(value, fx.Node):
            return None
        axes = None
        if value.target is operator.getitem and len(value.args) == 2:
            axes, axis = self.shape_axes(value.args[0]), value.args[1]
        elif (value.op == "call_method" and value.target == "size"
              or value.target is torch.ops.aten.sym_size.int) and len(value.args) == 2:
            axes, axis = self.axes_of(value.args[0]), value.args[1]
        if axes and isinstance(axis, int):
            return axes[axis % len(axes)]
        return None

    def extent_roles(self, extent) -> set[str] | None:
        """The roles of the axes a scalar extent reads through arithmetic (empty for a literal); None if it is built
        from anything else."""
        roles = set()
        pending = [extent]
        while pending:
            value = pending.pop()
            axis = value if isinstance(value, Axis) else self.read_axis(value)
            if axis is not None:
                roles.add(axis.role)
            elif isinstance(value, fx.Node) and value.op == "call_function" and value.target in SELECTOR_OPERATIONS:
                pending.extend(value.args)
            elif not isinstance(value, numbers.Number):
                return None
        return roles

    def reads_batch_arange(self, nodes) -> bool:
        """Whether an ``arange`` bounded by the batch extent reaches ``nodes`` (the index operands of a table read)."""
        def bounded_by_batch(node) -> bool:
            bounds = [*node.args, *(node.kwargs[key] for key in ("start", "end", "step") if key in node.kwargs)]
            return any("batch" in (self.extent_roles(bound) or ()) for bound in bounds)
        return any(op_key(node) == "arange" and bounded_by_batch(node) for node in _ancestors(nodes))

    def runtime_extent(self, value):
        """The runtime position extent read by an FX scalar expression, if it directly reads one."""
        axis = self.read_axis(value)
        return None if axis is None else axis.runtime_position

    def rebase_position_lineage(self, axes: list[Axis], graph_input: Tensor, source) -> list[Axis]:
        """Make extents represented by an encoded input (the FX node ``source``) read that Graph input's physical
        axes; an extent already read off a Graph input (the ids of ``arange(T)`` over the tokens') keeps it."""
        def graph_read(e) -> bool:
            if isinstance(e, tuple):
                return e[1] in self.g.tensors if e[0] == "input" else any(map(graph_read, e[1:]))
            return False
        replacements = {axis.runtime_position: ("input", graph_input.name, k)     # a FIXED literal stays itself
                        for k, axis in enumerate(axes)
                        if lineage(axis.runtime_position) == RUNTIME and not graph_read(axis.runtime_position)}
        for k, axis in enumerate(axes):
            if axis.role == "pos":
                self.record_extent((graph_input.name, k), self.sizes(source, k))

        def rewrite(value):
            if isinstance(value, slice):
                return slice(rewrite(value.start), rewrite(value.stop), rewrite(value.step))
            if value in replacements:
                return replacements[value]
            if isinstance(value, tuple):
                return tuple(rewrite(operand) for operand in value)
            return value

        def rewritten(current):
            return [replace(axis, runtime_position=rewrite(axis.runtime_position),
                            source_extent=rewrite(axis.source_extent)) for axis in current]

        for value in self.values.values():
            if isinstance(value, Value):
                value.axes = rewritten(value.axes)
                if value.selection is not None:
                    value.selection = (value.selection[0], rewrite(value.selection[1]))
        return rewritten(axes)

    def depends_on_runtime_extent(self, value, *, batch: bool) -> bool:
        """Whether ``value`` reads a runtime position extent (with ``batch``, or the batch extent)."""
        def runtime(axis):
            return axis.runtime_position is not None or batch and axis.role == "batch"

        if (axis := self.read_axis(value)) is not None:
            return runtime(axis)
        dependencies = []
        if isinstance(value, fx.Node):
            axes = self.shape_axes(value)
            if axes is None and value.op == "call_method" and op_key(value) in {"numel", "nelement"} and value.args:
                axes = self.axes_of(value.args[0])
            if axes is not None:
                return any(runtime(a) for a in axes)
            if isinstance(self.records[0].get(value.name), torch.Tensor):
                return False
            fx.map_arg((value.args, value.kwargs), dependencies.append)
        elif isinstance(value, (slice, tuple, list)):
            dependencies.extend((value.start, value.stop, value.step) if isinstance(value, slice) else value)
        return any(self.depends_on_runtime_extent(arg, batch=batch) for arg in dependencies)

    def extent_expression(self, n, value, what: str):
        """An integer argument computed from runtime position extents as a count expression the executor evaluates at
        the runtime extents (`selector_expression`), checked to give the traced value in every build; any other
        argument as traced (a literal)."""
        if not self.depends_on_runtime_extent(value, batch=False):     # no executor replays the batch extent
            self.reject_runtime_literal(value, f"{n.name}: {what}")
            values = {record[value.name] if isinstance(value, fx.Node) else value for record in self.records}
            if len(values) != 1:
                raise FrontendError(f"{n.name}: {what} literals differ between builds")
            return values.pop()
        try:
            expression = self.selector_expression(n, value)
        except FrontendError as exc:
            raise FrontendError(f"{n.name}: resolving a runtime position extent: {_expression(value)} is not "
                                f"{SELECTOR_CLASS}") from exc

        def leaf(record, extent):
            if isinstance(extent, Dim):
                raise FrontendError(f"{n.name}: {_expression(value)} reads a feature size and a runtime extent")
            return record[self.traced.integer_inputs.get(extent[1], extent[1])].shape[extent[2]]

        for node, record in zip(self.groups[value.name], self.records):
            if count_value(expression, functools.partial(leaf, record)) != record[node.name]:
                raise FrontendError(f"{n.name}: {_expression(value)} is not the same function of the runtime extents "
                                    "in every build, so it has no count expression to replay")
        return expression

    def reject_runtime_literal(self, value, what: str, sizes: bool = False) -> None:
        """Refuse to bake in an argument that is not the same at every input: each fx node in ``value`` whose record is
        not a tensor is certified by `extent_free`. ``sizes``: ``value`` only sets a view's sizes (`SHAPE_ONLY`), where
        the batch extent is the batch axis itself and passes; a runtime position extent refuses."""
        if sizes:
            if self.depends_on_runtime_extent(value, batch=False):
                raise FrontendError(f"{what}: resolving a runtime position extent to its traced value is not supported")
            return
        fx.map_arg(value, lambda m: None if isinstance(self.records[0].get(m.name), torch.Tensor)
                   else self.extent_free(m, what))

    def literal(self, n, index: int | None, key: str | None = None, default=None) -> tuple:
        """A python argument of node ``n`` (positional ``index`` or keyword ``key``) as each build traced it,
        base first. A scalar computed from a build's configuration (e.g. ``1 / width``, LoRA's ``alpha / r``, an
        sdpa ``scale=``) differs between builds; one computed from a traced shape is a node, read from each
        build's record."""
        def one(node, record):
            if key is not None and key in node.kwargs:
                arg = node.kwargs[key]
            elif index is not None and len(node.args) > index:
                arg = node.args[index]
            else:
                arg = default
            self.reject_runtime_literal(arg, n.name)
            return record[arg.name] if isinstance(arg, fx.Node) else arg
        return tuple(one(node, record) for node, record in zip(self.groups[n.name], self.records))

    def numeric(self, n, argument: str):
        """The base build's value of numeric constant ``argument`` of traced call ``n`` (`defn.surface.numeric_args`),
        read through its power law over the probes (continued at each target build) and recorded as the forward's own
        law (`Traced.numeric_laws`), which setup holds to the derived scale."""
        index, key, default = numeric_args(traced_functions()[n.target])[argument]
        values = self.literal(n, index, key, default)
        depths = self.numeric_depths.get((n.name, argument), {})      # every probe at base depth 1
        points = [dict.fromkeys(depths, 1)] * self.probe_count + [point for _, point in self.targets]
        held = [value / math.prod(point[axis] ** float(e) for axis, e in depths.items())
                for value, point in zip(values, points)]
        self.traced.numeric_laws[(n.name, argument)] = {**self.law(held).exponents, **depths}
        return values[0]

    def argument(self, node, key: str, index: int):
        """A traced call's argument, by keyword or position, as `val` reads it (None if absent)."""
        return self.val(node_argument(node, key, index))

    def val(self, arg):
        if not isinstance(arg, fx.Node):
            return arg
        prefix = self.current_stack
        if prefix is not None and self.stream_input.get(prefix) == identity_root(arg).name:
            return self.streams[prefix]
        return self.values[arg.name]

    # ----- residual stacks ----------------------------------------------------------------------
    def block_of(self, node) -> tuple[str, str] | None:
        return node_block(node, self.traced.stack_outside)

    def stack_of(self, node) -> str | None:
        block = self.block_of(node)
        return None if block is None else block[0]

    def find_stream_inputs(self, nodes) -> None:
        """For each stack, the name of the node whose value enters it as the residual stream (`stream_inputs`), and the
        names of the nodes carrying it through the block (`carried_chains`)."""
        found = stream_inputs(nodes, self.block_of, self.traced.stream_carried)
        chains = carried_chains(nodes, self.block_of, found)
        # keyed by its identity root, as `val` reads it: a stream entering through nn.Identity or a cast is the stream
        self.stream_input = {key[0]: identity_root(chain[0]).name for key, chain in chains.items()}
        self.carried = {key[0]: {n.name for n in chain} for key, chain in chains.items()}
        missing = set(self.stacks) - set(self.stream_input)
        unread = sorted(missing - {self.stack_of(n) for n in nodes if any(self.stack_of(u) != self.stack_of(n)
                                                                          for u in n.users)})
        if unread:
            raise FrontendError(f"stacks {unread}: nothing outside them reads a value their blocks compute, so no "
                                "residual stream leaves them")
        if missing:
            raise FrontendError(f"no residual add found in stacks {sorted(missing)}")

    def start_stream(self, prefix: str, node) -> None:
        """Start the stack's stream before its first node, so every op of the block (also one not reading the stream)
        is in its repeated block (`roles.blocks`): a start op on the stream input, or the input itself when it is
        a stream start nothing updates yet, which then takes the stack's depth."""
        if prefix in self.streams:
            return
        source = self.stream_input[prefix]
        if source not in self.values:
            raise FrontendError(f"stack {prefix!r}: {node.name} runs before the stack's stream input {source}")
        x = self.values[source]
        depth = Mono.of(**{self.stacks[prefix]: 1})
        producer = x.tensor.producer
        if producer is not None and producer.stream_role == "start" and not self._updated(x.tensor):
            producer.attrs["depth"] = depth
            self.streams[prefix] = x
        else:
            self.streams[prefix] = replace(x, tensor=self.g.stream(x.tensor, stack_stream(prefix), depth=depth))
        self.g.base_depths[self.streams[prefix].tensor.name] = 1     # the base build has one block per stack
        self.record_layout(self.streams[prefix])

    def continue_streams(self, n) -> None:
        """Where node ``n`` reads a stack's stream through a map of it the block applies (`continuation`), the stream
        continues there (a stream_map op), measured at the map's own node."""
        for m in _value_inputs(n):
            prefix = self.stack_of(m)
            x = self.continuation(m, prefix) if prefix in self.streams else None
            if x is not None:
                mapped = self.g.stream_map(self.stream_head(prefix), x.tensor, x.tensor.name + ".stream")
                self.values[m.name] = replace(x, tensor=mapped)
                self.traced.tensor_nodes[mapped.name] = m.name
                self.record_layout(self.values[m.name])

    def note_feedback(self, n) -> None:
        """Record what ``n`` reads from a stack it is outside of (`hand_on`)."""
        for m in _value_inputs(n):
            if self.stack_of(m) != self.current_stack:
                self.hand_on(n.name, m)

    def hand_on(self, reader: str | None, m) -> None:
        """Record node ``m`` of a stack if it has the stack's stream's features, read outside the stack by ``reader``
        or by nothing (None; unless the stack's deeper build executes the feedback edge, so an unread value is dead):
        what the block may hand on (`refuse_other_feedback`, once its last update is known)."""
        prefix = self.stack_of(m)
        if reader is None and prefix in self.witnessed:
            return
        x = self.values.get(m.name)
        if prefix in self.streams and isinstance(x, Value) and x.tensor is not None and x.kind == "float" \
                and x.tensor.dims == self.streams[prefix].tensor.dims:
            self.handed_on.append((prefix, reader, m.name, x.tensor))

    def refuse_other_feedback(self) -> None:
        """A block hands the next one a value it computes with its stream's features: the graph's repeated block feeds
        back the stream after its last update (`roles.Block.output`), so any other such value read outside the stack
        or left unread (an earlier state of the stream, a map out of its coordinates, a value beside it, computed from
        the stream or not) may be what the module feeds back instead, which one traced block cannot tell."""
        for prefix, reader, read, tensor in self.handed_on:
            head = self.stream_head(prefix)
            if tensor is not head:
                where = f"{reader} reads" if reader is not None else "nothing in this trace reads"
                raise FrontendError(
                    f"stack {prefix!r}: {where} {read} ({tensor.name}), computed in the block with the stack's "
                    f"stream's features, where the block's last stream update is {head.name}. If the block hands it "
                    "on, the stack is not that block repeated; a value beside the stream (an auxiliary head, an "
                    "earlier state) cannot be told from it in one traced block")

    def ancestors(self, n) -> set:
        if n not in self._ancestors:
            self._ancestors[n] = _ancestors([n])
        return self._ancestors[n]

    def kept_shapes(self, record) -> dict[str, tuple[int, ...]]:
        """Per stack whose block hands on its stream at the shape it entered with (not a depth stack, which grows; a head
        with no node of its own is read as kept), that shape in the build ``record`` holds."""
        out = {}
        for prefix in self.stacks:
            shape = tuple(record[self.stream_input[prefix]].shape)
            head = self.traced.tensor_nodes.get(self.stream_head(prefix).name)
            if head is None or tuple(record[head].shape) == shape:
                out[prefix] = shape
        return out

    def stream_head(self, prefix: str) -> Tensor:
        """The stack's stream after its last update so far."""
        start = self.streams[prefix].tensor
        updates = stream_updates(start, self.g)
        return updates[-1].output if updates else start

    def continuation(self, m, prefix: str) -> Value | None:
        """The value of node ``m`` if it is the stack's stream mapped: its head in its own coordinates
        (`roles.maps_stream`), every read of that head on the way to ``m`` (the block reads its stream again only
        through the map, so the map's value is its stream from there on). Refused where the block reads its stream
        so through a map `roles.maps_stream` does not admit."""
        x = self.values.get(m.name)
        if not isinstance(x, Value) or x.tensor is None or x.kind != "float" or self.is_stream(x, prefix):
            return None
        head = self.stream_head(prefix)
        if x.tensor.dims != head.dims:
            return None
        entered = head is self.streams[prefix].tensor         # the head and its copies (a cast)
        held = [self.groups[name][0] for name, v in self.values.items() if name in self.groups
                and (isinstance(v, Value) and v.tensor is head
                     or entered and identity_root(self.groups[name][0]).name == self.stream_input[prefix])]
        reads = [user for source in held for user in source.users
                 if user not in held and source in _value_inputs(user)]        # (not its shape's)
        if not held or any(user not in self.ancestors(m) for user in reads):
            return None
        if maps_stream(self.g, x.tensor, head) is None:
            raise FrontendError(
                f"stack {prefix!r}: the block reads its stream {head.name} only through {m.name} from there on, which "
                "is no map of it `roles.maps_stream` admits (one normaliser of the whole stream vector at a uniform "
                "positive init gain above its eps floor, identities beside it: not a rectifier, a linear map, two "
                "normalisers, a drawn or negative gain)")
        return x

    def _updated(self, start: Tensor) -> bool:
        """Whether some stream op already updates the stream ``start`` starts."""
        return bool(stream_updates(start, self.g))

    def is_stream(self, v, prefix: str) -> bool:
        if not isinstance(v, Value) or v.tensor is None or prefix not in self.streams:
            return False
        try:
            return Graph.stream_of(v.tensor) is self.streams[prefix].tensor
        except ValueError:
            return False

    def feat_dims(self, axes: list[Axis]) -> tuple[Dim, ...]:
        return tuple(a.dim for a in axes if a.role == "feat")

    def is_zero(self, name: str) -> bool:
        return self.traced.base_init.get(name) == ("const", 0.0)

    def refuse_zero_gain(self, node: str, name: str, source: fx.Node | None = None) -> None:
        """A learned gain (a norm's weight, a broadcast multiplier) whose rule reads it at its init scale: an entry of it
        exactly zero at this use (``source``'s traced value, after any selection or map such as 1 + w; None: the
        module's own parameter) in any traced build gates off what it multiplies (a concatenated branch, a group's
        statistic) at step 1, which the rules would read as live. Refused until zero support is tracked per entry."""
        values = ([params[name] for params in self.params[:self.probe_count]] if source is None else
                  [record[source.name] for record in self.records[:self.probe_count]])    # a target's init is setup's
        if not all(torch.all(value != 0) for value in values):
            raise FrontendError(f"{node}: learned gain {name!r} has an entry exactly zero at init (not supported: its "
                                "rule reads the gain at its init scale)")

    def record_param(self, name: str, p: torch.Tensor) -> None:
        if name in self.traced.base_init:
            return
        r = self.redraw.get(name)
        if r is None or r.shape != p.shape:
            found = "no such parameter" if r is None else f"shape {tuple(r.shape)}, not {tuple(p.shape)}"
            raise FrontendError(f"{name}: the base build under another seed has {found}: the build is not reproducible")
        law = base_law(p, r)
        self.traced.base_init[name] = law
        self.g.init_laws[name] = law[0]         # read at build time (`Gain.entry_tail`)
        if law[0] == "const":
            self.g.init_constants[name] = law[1]       # its start (`Param.init_constant`)

    def parameter_use(self, tensor: Tensor, value: Value) -> Tensor:
        op = tensor.producer
        if value.detached:
            op.attrs["parameter_detached"] = True
        if value.parameter_map is not None:
            if value.parameter_map.value_changing and op.kind not in ("gain", "norm"):
                raise FrontendError(f"{op.output.name}: parameter map on {op.param.name!r} is unsupported for {op.kind}")
            op.attrs["parameter_map"] = value.parameter_map
            op.attrs["parameter_shape"] = value.parameter_map.storage_shape
            op.attrs["raw_parameter_view"] = True
            self.use_raw_parameter_storage(op.param.name)
        return tensor

    def use_raw_parameter_storage(self, name: str) -> None:
        storage = self.parameter_storage_shape(name)
        for op in self.g.ops:
            if op.param is None or op.param.name != name:
                continue
            op.attrs["parameter_shape"] = storage
            op.attrs["raw_parameter_view"] = True
            op.attrs["execution_transpose"] = False

    def parameter_storage_shape(self, name: str) -> tuple[Dim, ...]:
        shapes = [parameters[name].shape for parameters in self.params]
        if len({len(shape) for shape in shapes}) != 1:
            raise FrontendError(f"parameter {name!r} changes rank between builds")
        return tuple(self.dim(*(shape[axis] for shape in shapes)) for axis in range(len(shapes[0])))

    def preserve_scalar_storage(self, op: Op, name: str) -> None:
        """Keep the concrete rank of a semantically scalar parameter in executable graphs."""
        shapes = {tuple(parameters[name].shape) for parameters in self.params}
        if len(shapes) != 1:
            raise FrontendError(f"{op.output.name}: scalar parameter {name!r} storage shape varies between builds")
        shape = shapes.pop()
        if math.prod(shape) != 1:
            raise FrontendError(f"{op.output.name}: scalar parameter {name!r} has storage shape {shape}")
        op.attrs["parameter_shape"] = shape

    # ----- main loop ----------------------------------------------------------------------------
    def run(self) -> None:
        nodes = [list(gm.graph.nodes) for gm in self.gms]
        if len({len(ns) for ns in nodes}) != 1:
            raise FrontendError("the builds trace to different graphs")
        for group in zip(*nodes):
            if any((n.op, n.target, n.name) != (group[0].op, group[0].target, group[0].name) for n in group):
                raise FrontendError(f"the builds trace differently at {group[0].name}")
        self.find_stream_inputs(nodes[0])
        self.reject_runtime_masks(nodes[0])
        writes = {}     # a base-build node -> a write that changes it while another node reads it, in any build
        for build, record in zip(nodes, self.records):
            index = {n: i for i, n in enumerate(build)}
            for m, writer in overwritten(build, Recorded(record)).items():
                writes.setdefault(nodes[0][index[m]], nodes[0][index[writer]])
        written = {nodes[0][index[m]] for build, record in zip(nodes, self.records)       # records not as made
                   for index in [{n: i for i, n in enumerate(build)}] for m in written_later(build, Recorded(record))}
        self.by_name = [{m.name: m for m in build} for build in nodes]
        self.dynamo_guards()
        creator = {}            # engine tensor -> the node whose lowering made it
        for group in zip(*nodes):
            n1 = group[0]
            read = next((m for m in _value_inputs(n1) if writes.get(m, n1) is not n1), None)
            if read is not None:
                writer = writes[read]
                raise FrontendError(f"{n1.name}: reads {read.name}, which {writer.name} "
                                    f"({op_key(writer) or writer.target}) writes in place while another node reads it; "
                                    f"{IN_PLACE_REMEDY}")
            given = next((m for m, writer in writes.items() if writer is n1 and m.op == "placeholder"), None)
            if given is not None:
                raise FrontendError(f"{n1.name} ({op_key(n1) or n1.target}) writes the input {given.name} in place, "
                                    f"which the caller reads; {IN_PLACE_REMEDY}")
            self.current_stack = self.stack_of(n1)
            self.current_node = n1.name
            self.groups[n1.name] = group
            first_op = len(self.g.ops)
            self.continue_streams(n1)       # first: a stack may start at another's mapped stream
            self.note_feedback(n1)
            if self.current_stack is not None:
                self.start_stream(self.current_stack, n1)
            if op_key(n1) in COPIES:
                self.copy_roles[n1.name] = self.copy_extents(n1)
            value = self.visit(n1)
            # every reader bakes a const in as traced; a runtime selection is replayed, a table written in place the
            # writer's (its record is not its value as made)
            if isinstance(value, Value) and value.kind == "const" and value.selection is None and n1 not in written \
                    and isinstance(self.records[0].get(n1.name), torch.Tensor):
                self.extent_free(n1, f"{n1.name} (a fixed table)")
            self.values[n1.name] = value
            self.check_batch_rows(n1)
            if self.copy_roles.get(n1.name):
                self.check_copy_roles(n1)
            if not n1.users:
                self.hand_on(None, n1)
            for op in self.g.ops[first_op:]:
                self.alias_layout(op)
                creator[op.output.name] = n1.name
                if op.output.name in self.traced.internal_nodes:
                    self.observe(op.output.name)
            if isinstance(value, Value) and value.tensor is not None:
                name = value.tensor.name
                self.traced.tensor_nodes[name] = n1.name
                self.record_layout(value)
                self.observe(name)
        self.current_stack = None
        streams = {stack_stream(prefix) for prefix in self.stacks}      # measured at the stack (`validate`)
        observed = (self.traced.tensor_nodes.keys() | self.traced.layout_nodes.keys()
                    | self.traced.internal_nodes.keys() | streams)
        for name, node in creator.items():
            if name not in observed:       # a reason recorded where it was lowered stands
                self.hide(name, f"internal to the lowering of {node}", tuple(
                    q for q in ("forward", "grad", "delta") if (q, name) not in self.traced.unobservable))
        self.reach_rows()
        self.refuse_other_feedback()
        self.tie_outside_reads()
        self.hide_shared_layout_grads()
        uses = {name: [op for op in self.g.ops if op.param is param]
                for name, param in self.g.params.items()}
        detached_only = {name for name, ops in uses.items()
                         if ops and all(op.attrs.get("parameter_detached") for op in ops)}
        self.g.freeze(*(name for name in self.g.params if self.frozen(name) or name in detached_only),
                      pretrained=self.pretrained)

    def tie_outside_reads(self) -> None:
        """A parameter outside every stack block that a block's op reads is one tensor at every layer
        (`Graph.tie_depth`), e.g. a stack's own position-bias table added to each block's scores."""
        from . import roles
        outside = {self.traced.engine_name(name) for name in self.params[0]
                   if stack_member(self.traced.stack_outside, name) is None}
        self.g.tie_depth(*{op.param.name for block in roles.blocks(self.g).values() for op in block.ops
                           if op.param is not None and op.param.name in outside})

    def observe(self, name: str) -> None:
        """The engine tensor ``name`` has its own measured value: not a layout alias, nothing hidden."""
        self.traced.layout_nodes.pop(name, None)
        for quantity in ("forward", "grad", "delta"):
            self.traced.unobservable.pop((quantity, name), None)

    def hide(self, name: str, reason: str, quantities=("forward", "grad", "delta")) -> None:
        """Record that no FX node observes these quantities of the engine tensor ``name``."""
        for quantity in quantities:
            self.traced.unobservable[(quantity, name)] = reason

    def alias_layout(self, op: Op) -> None:
        """A step whose output holds its input's entries, or repeats them equally, is measured through the node holding
        its input (module conformance). Only the quantities it keeps exactly (`Primitive.exact_quantities`) are the
        node's; the others, and what the input already hides, are hidden."""
        primitive = of(op)
        source = (self.traced.tensor_nodes.get(op.inputs[0].name)
                  or self.traced.layout_nodes.get(op.inputs[0].name)) if op.inputs else None
        exact = primitive.exact_quantities(op)
        if source is None or not exact:
            return
        name = op.output.name
        self.traced.layout_nodes[name] = source
        for quantity in ("forward", "grad", "delta"):
            if reason := self.traced.unobservable.get((quantity, op.inputs[0].name)):
                self.hide(name, reason, (quantity,))
            elif quantity not in exact:
                self.hide(name, f"{primitive.kind}: its {quantity} is not the node's "
                                "(an added constant, a factor, or a sum over copies)", (quantity,))

    def carries_gradient(self, user) -> bool:
        """Whether a traced node reads its input as a differentiable value (not a shape, an id or a detached copy)."""
        value = self.values.get(user.name)
        return user.op == "output" or (isinstance(value, Value) and value.kind == "float" and not value.detached
                                       and (value.tensor.producer is None
                                            or value.tensor.producer.kind != StopGradient.kind))

    def shared_source(self, name: str, consumers: Counter) -> str | None:
        """The tensor along ``name``'s layout chain whose node gradient is not ``name``'s own because it sums several
        consumers (graph or traced module, counting those that carry gradient), if any."""
        source = self.g.tensors[name].producer.inputs[0]
        while source.name in self.traced.layout_nodes:
            if consumers[source.name] != 1 or ("grad", source.name) in self.traced.unobservable:
                return source.name
            source = self.g.tensors[source.name].producer.inputs[0]
        node = self.groups[self.traced.tensor_nodes[source.name]][0]
        users = sum(self.carries_gradient(user) for user in node.users)
        return None if consumers[source.name] == 1 and users == 1 else source.name

    def hide_shared_layout_grads(self) -> None:
        consumers = Counter(t.name for op in self.g.ops if op.kind != StopGradient.kind for t in op.inputs)
        for name in self.traced.layout_nodes:
            if ("grad", name) not in self.traced.unobservable and (shared := self.shared_source(name, consumers)):
                self.hide(name, f"the node gradient of {shared} sums several consumers", ("grad",))

    def frozen(self, name: str) -> bool:
        """A torch parameter that is not trained (requires_grad=False)."""
        p = self.params[0].get(name)
        if p is not None:
            self.read_log.parameter(name, "requires_grad")
        return p is not None and not p.requires_grad

    def dropped(self, name: str) -> bool:
        """A frozen bias that is exactly zero adds nothing (pretrained, it carries what training added)."""
        return self.is_zero(name) and self.frozen(name) and not self.pretrained

    def visit(self, n1):
        if n1.name in self.grouped_inner:
            return None
        if n1.name in self.grouped:
            return self.group_softmax(n1)
        try:
            if n1.name in self.rotary and self.rotary_position(n1.name):
                return self.rotary_rope(n1)
            if n1.name in self.rotary_inner and all(map(self.rotary_position, self.rotary_inner[n1.name])):
                return None
            rolled = {value.rolled for value in (self.values.get(m.name) for m in _value_inputs(n1))
                      if isinstance(value, Value) and value.rolled}
            if len(rolled) > 1:
                raise FrontendError(f"{n1.name}: reads token ids rolled differently")
            value = self.visit_materialized(n1)
            return self.rolled_lookup(n1, value, *rolled) if rolled else value
        except (ValueError, DerivationError) as exc:    # a builder's input check on a traced model is its refusal
            raise FrontendError(f"{n1.name}: {exc}") from exc

    def rotary_position(self, add: str) -> bool:
        """Whether rotary candidate ``add`` varies its tables along the one position axis of its x (then it is rope;
        otherwise its tables stay fixed tables)."""
        match = self.rotary[add]
        x = self.val(match["x"])
        return isinstance(x, Value) and x.kind == "float" and x.axes[-1].role == "feat" \
            and [axis.role for axis in x.axes].count("pos") == 1 and x.axes[match["axis"]].role == "pos"

    def frequency_options(self, node, frequencies, sizes) -> dict:
        """The rope options of a module buffer of frequencies read by ``node``: recorded when every build holds the
        same values, else loaded from the module at each scale."""
        if not module_buffer(self.models[0], frequencies):
            raise FrontendError(f"rope {node.name}: frequencies must be a module buffer, loaded at each scale")
        values = [record[frequencies.name] for record in self.exact_records]
        if any(tuple(value.shape) != (size // 2,) for value, size in zip(values, sizes)):
            raise FrontendError(f"rope {node.name}: the frequency buffer does not hold one frequency per pair")
        if self.declared_family(frequencies.target) is not None or not all(
                torch.equal(value, values[0]) for value in values[1:]):
            return {"buffer": frequencies.target}
        return {"frequencies": tuple(values[0].tolist())}

    def declared_family(self, target: str):
        """The `BufferFamily` the modules declare for buffer ``target`` (None: none), identical in every build."""
        families = [getattr(model, "tensor_engine_buffer_families", {}).get(target) for model in self.models]
        if all(family is None for family in families):
            return None
        if not isinstance(families[0], BufferFamily) or any(family != families[0] for family in families):
            raise FrontendError(f"buffer {target!r}: its family must be declared, identically, in every build")
        return families[0]

    def attach_family(self, producer, x: Value, x_node, target: str) -> None:
        """Record buffer ``target``'s declared family on op ``producer`` (reading x) once it reproduces the buffer
        at every traced size."""
        family = self.declared_family(target)
        if family is None:
            return
        features, dims = [k for k, axis in enumerate(x.axes) if axis.role == "feat"], producer.inputs[0].dims
        if len(features) != len(dims):
            raise FrontendError(f"buffer {target!r}: its declared family needs the input's feature axes to match "
                                "its dims")
        for k, model in enumerate(self.models):
            sizes = {dim.name: self.sizes(x_node, axis)[k] for dim, axis in zip(dims, features)}
            try:
                ctx = SimpleNamespace(size=lambda dim: sizes[dim.name], runtime_size=None)
                sample = torch.as_tensor(family.sample(producer, ctx), dtype=torch.float64)
            except (KeyError, ValueError, FrontendError) as error:
                raise FrontendError(f"buffer {target!r}: its declared family cannot sample this op ({error!r})") \
                    from error
            buffer = model.get_buffer(target).detach()
            rounding = 16 * torch.finfo(buffer.dtype if buffer.is_floating_point() else torch.float64).eps
            value = buffer.to(torch.float64)
            if sample.shape != value.shape or not torch.allclose(
                    sample, value, rtol=rounding, atol=rounding * float(sample.abs().max())):
                raise FrontendError(f"buffer {target!r}: it differs from its declared family in build {k}")
        producer.attrs["buffer_family"] = family
        self.attached.add(target)

    def rope_tensor(self, x: Value, x_node, name: str, options: dict):
        """The rope op over x with ``options``, carrying the declared family of its frequency buffer."""
        tensor = self.g.rope(x.tensor, name, x.tensor.dims[-1], **options)
        if "buffer" in options:
            self.attach_family(tensor.producer, x, x_node, options["buffer"])
        return tensor

    def rotary_rope(self, n) -> Value:
        """Rotary candidate ``n`` as the rope op over its x, times its tables' factor."""
        match = self.rotary[n.name]
        law, x = match["law"], self.val(match["x"])
        options = {"inverse": match["sign"] < 0, "position_scale": law["position_scale"]}
        if "frequencies" not in law:
            options["base"] = law["base"]
        else:
            options.update(self.frequency_options(n, law["frequencies"], self.sizes(match["x"], -1)))
        tensor = self.rope_tensor(x, match["x"], n.name, options)
        if law["factor"] != 1:
            tensor = self.g.scale(tensor, Mono(), name=n.name + "_factor", base_factor=law["factor"])
        return replace(x, tensor=tensor)

    def handles_layout(self, n1, target: str, physical) -> bool:
        """Whether node ``n1`` acts on its inputs' physical (executor-order) layouts (`LAYOUT_NAMES`)."""
        if n1.op == "output":
            return True
        trailing = bool(physical) and all(value.axes[-1].role == "feat" for value in physical)
        return (n1.op in ("call_function", "call_method") and target in LAYOUT_NAMES or n1.target in LAYOUT_TARGETS
                or op_key(n1) in LAYOUT_KEYS or trailing and n1.target in TRAILING_FEATURE_TARGETS
                or n1.op == "call_function" and n1.target in _leaf_functions() or _is_pad_target(n1.target)
                or _is_interpolate_target(n1.target))

    def visit_materialized(self, n1):
        if n1.target in TRANSPOSED_CONVOLUTION_FUNCTIONS:
            raise FrontendError(f"{n1.name}: {TRANSPOSED_CONVOLUTION_UNSUPPORTED}")
        if op_key(n1) in RANDOM_DRAWS:
            return self.random_draw(n1)
        if op_key(n1) in SORTS | {"topk"}:      # a top-k here is no dispatch (`topk_dispatch.off_members`)
            raise self.selection_refusal(n1)
        if op_key(n1) in INDEX_READS | INDEX_WRITES and self.indexed_by_data(n1):
            raise FrontendError(f"{n1.name}: {op_key(n1)} at an integer input's values is a data-dependent gather or "
                                "scatter (e.g. message passing over an edge-list input), which no primitive models")
        operands = []
        fx.map_arg((n1.args, n1.kwargs), lambda node: operands.append(self.values.get(node.name)))
        if n1.op != "output" and any(isinstance(value, Value) and value.kind == "objective" for value in operands):
            raise FrontendError(f"{n1.name}: reads a reduction over the batch axis, the module's objective: return "
                                "it, read it nowhere")
        tensors = [value for value in operands if isinstance(value, Value) and value.kind == "float"]
        physical = [value for value in tensors if value.physical_axes is not None]
        target = getattr(n1.target, "__name__", str(n1.target))
        entrywise = (n1.target in ACTIVATION_FUNCTIONS or n1.target in ACTIVATION_METHODS
                     or n1.op == "call_method" and target in IDENTITY_METHODS)
        if n1.op == "call_module":
            entrywise = kind_of(self.modules[0][n1.target]) in ACTIVATION_MODULES or all(
                isinstance(modules[n1.target], nn.Dropout) and (modules[n1.target].p == 0
                                                                or not modules[n1.target].training)
                for modules in self.modules)          # an identity dropout
        token_order = physical and all(
            tuple(axis.role for axis in value.axes) == tuple(
                axis.role for role in ("batch", "pos", "feat")
                for axis in value.axes if axis.role == role)
            and len(value.axes) > 1 and value.axes[0].role == "batch" and value.axes[1].role == "pos"
            and value.axes[-1].role == "feat" for value in physical)
        handles_layout = self.handles_layout(n1, target, physical)
        if target == "dropout" and n1.op == "call_function":
            entrywise = entrywise or all(rate == 0 for rate in self.literal(n1, 1, "p", 0.5))
        if physical and not token_order and target == "repeat_interleave":
            raise FrontendError(f"{n1.name}: operation {target} does not handle non-token physical layout")
        if physical and not handles_layout and not entrywise:
            module = self.modules[0].get(n1.target) if n1.op == "call_module" else None
            linear = isinstance(module, nn.Linear) and all(
                value.axes[-1].role == "feat" and all(axis.role != "feat" for axis in value.axes[:-1])
                for value in physical)
            if not linear and not isinstance(module, (*CONVOLUTION_MODULES, nn.Unfold,
                                                       nn.Flatten, nn.MultiheadAttention, _BatchNorm,
                                                       nn.LayerNorm, nn.RMSNorm, nn.GroupNorm, *POOL_MODULES)):
                raise FrontendError(f"{n1.name}: operation {target} does not handle non-token physical layout")
        selected = self.selected_table_use(n1)
        if selected is not None:
            return selected
        op = n1.op
        if op == "placeholder":
            return self.placeholder(n1)
        if op == "output":
            out = n1.args[0]
            returned = _returned(out, self.val)
            values = [value for _, value in returned]
            if not all(isinstance(value, Value) and value.kind in ("float", "objective") for value in values) or any(
                    value.kind == "objective" for value in values[1:]):
                raise FrontendError("module outputs must be tensors, and only the first may be a traced loss: "
                                    "return the loss first, or only the prediction with trace(..., objective=...)")
            for k, ((item, _), value) in enumerate(zip(returned, values)):
                read = value.loss_roles()
                # a node returned more than once, a tuple value or a batch mean gets no roles: module conformance raises
                single = isinstance(item, torch.fx.Node) and sum(other is item for other, _ in returned) == 1
                if single and read is not None:
                    self.traced.loss_roles[item.name] = read
                roles = [axis.role for axis in value.axes]
                if value.physical_axes is None and tuple(roles) != value.storage_axes:
                    values[k] = self.materialize_layout(
                        n1, value, item, force=True, suffix=f"_{k}" if len(values) > 1 else "")
            self.g.return_inputs.extend(value.tensor for value in values)
            self.g.loss(values[0].tensor, self.boundary_objective(values[0]))
            if values[0].kind == "objective":
                self.traced.objective_reduction = values[0].objective.batch
            if len(values) > 1:
                self.g.stated.append(Stated(
                    "first return is the loss",
                    f"of the {len(values)} returned tensors only the first is a loss input; the others are returned "
                    "values the derivation does not differentiate (a loss returned in parts, e.g. a VAE's "
                    "(reconstruction, KL), keeps only its first part: return the summed loss)"))
            return None
        if op == "get_attr":
            if n1.target in self.params[0]:
                name = self.parameter_owner(n1.target, self.params[0][n1.target])
                self.record_param(name, self.params[0][name])
                return Value(None, [], "param", param=name)
            if getattr(self.records[0][n1.name], "requires_grad", False):
                raise FrontendError(f"{n1.target}: a tensor that requires grad but is no registered parameter is read "
                                    "as a fixed table, so training it trains a weight no rule sizes: register it as "
                                    "an nn.Parameter, or detach it")
            return Value(None, [], "const")   # a buffer: a fixed table with O(1) entries
        if op == "call_module":
            return self.call_module(n1)
        r1 = self.records[0][n1.name]
        operand_nodes = []
        fx.map_arg((n1.args, n1.kwargs), operand_nodes.append)
        tensor_args = [self.val(node) for node in operand_nodes]
        values = [v for v in tensor_args if isinstance(v, Value)]
        target = getattr(n1.target, "__name__", n1.target)
        if n1.target in LOSS_FUNCTIONS:
            raise FrontendError(f"unsupported op {_unsupported(n1.target, n1)}: return the prediction and pass "
                                f"trace(..., objective={LOSS_FUNCTIONS[n1.target]}), or write the loss from tensor ops")
        if any(v.kind == "gathered" for v in values):
            if all(v.kind in ("gathered", "const") for v in values):
                return self.gathered_view(n1, operand_nodes)
            attended = [self.val(node_argument(n1, key, k))
                        for k, key in enumerate(("query", "key", "value"))]          # SDPA reads it as its mask only
            if not (target in ("add", "iadd", *SUBTRACTIONS) or target == "scaled_dot_product_attention" and not any(
                    isinstance(v, Value) and v.kind == "gathered" for v in attended)):
                raise FrontendError(f"{n1.name}: {GATHERED_USE}")
        # scalar arguments: an expand's sizes, or numbers that are not a runtime position extent (a batch-derived one
        # may size or fill a const, which `extent_free` certifies when the const is classified)
        scalars = all(isinstance(v, Value) or isinstance(v, tuple) and all(isinstance(x, numbers.Number) for x in v)
                      and (target in SHAPE_ONLY or not self.depends_on_runtime_extent(node, batch=False))
                      for node, v in zip(operand_nodes, tensor_args))
        if values and scalars and target in VALUE_FREE or not values and scalars and n1.target in FACTORIES:
            return Value(None, [], "const")   # values independent of the operands', e.g. new_ones, torch.ones(n)
        integer = any(v.kind == "ids" and ops.ENCODINGS[v.encoding].from_ids for v in values)
        if integer and scalars and op_key(n1) in ID_ARITHMETIC and isinstance(r1, torch.Tensor) \
                and not (r1.is_floating_point() or r1.is_complex() or r1.dtype == torch.bool):
            return self.window_ids(n1, operand_nodes)
        feature_map = any(v.kind == "feature_map" for v in values)
        if scalars and op_key(n1) in RELABELS and not r1.is_floating_point() and (ids := self.relabel(n1)):
            return ids
        if scalars and all(v.kind in ("const", "ids", "feature_map") for v in values) and (
                feature_map or integer and any(v.kind == "const" for v in values)):
            return Value(None, [], "feature_map", window=self.operand_window(operand_nodes))
        if feature_map and n1.target is not F.linear:
            raise FrontendError(f"{n1.name}: {EMBEDDED_FEATURE_MAP if n1.target is F.embedding else FEATURE_MAP_USE}")
        positions = [v for v in values if v.kind == "ids" and v.encoding == POSITION_INDEX]
        tables = [v for v in values if v.kind == "const"]
        # A function of position indices and fixed tables only is a fixed table (a causal or window mask, rotary
        # angles). Shifting or viewing position indices keeps them indices (`call_function`).
        if values and scalars and len(positions) + len(tables) == len(values) and (
                tables or len(positions) > 1 or target not in POSITION_VIEWS):
            if op_key(n1) in INDEX_READS and self.reads_batch_arange(operand_nodes[1:]):
                raise FrontendError(f"{n1.name}: a fixed table read at indices built from the batch extent would be "
                                    "frozen at the traced batch size")
            return Value(None, [], "const")
        if not operand_nodes and isinstance(r1, torch.Tensor) and n1.target is not torch.arange \
                and op_key(n1) not in RANDOM_DRAWS:
            return Value(None, [], "const")   # a tensor literal, e.g. torch.tensor(2)
        if not isinstance(r1, torch.Tensor):
            # Metadata reads from parameters and activations are Python-side values, not scale operations.
            if isinstance(r1, (tuple, list)) and any(isinstance(x, torch.Tensor) for x in r1):
                return self.tuple_value(n1)
            return tuple(r[n1.name] for r in self.records)
        table, index = (self.val(arg) if isinstance(arg, fx.Node) else None for arg in n1.args[:2]) \
            if op_key(n1) == "getitem" else (None, None)
        if isinstance(table, Value) and table.kind == "param" and isinstance(index, Value) and index.kind == "const" \
                and not self.records[0][n1.args[1].name].is_floating_point() \
                and self.records[0][n1.args[1].name].dtype not in (torch.bool, torch.uint8):
            # a table's rows at a fixed index table: F.embedding(index, table)
            if table.parameter_map is not None or self.params[0][table.param].ndim != 2:
                raise FrontendError(f"{n1.name}: a fixed index table reads parameter {table.param!r} through a view "
                                    "or with a rank other than two")
            return self.gathered_lookup(n1, n1.args[1], table.param, None, None, False)
        if n1.target is F.embedding and isinstance(tensor_args[0], Value) and tensor_args[0].kind == "const":
            weight = self.val(node_argument(n1, "weight", 1))
            if not (isinstance(weight, Value) and weight.kind == "param" and weight.parameter_map is None):
                raise FrontendError(f"{n1.name}: a fixed index table looks up a table that is not a parameter")
            options = [self.literal(n1, k, key, default)[0] for k, key, default in
                       ((2, "padding_idx", None), (3, "max_norm", None), (5, "scale_grad_by_freq", False))]
            return self.gathered_lookup(n1, operand_nodes[0], weight.param, *options)
        if values and all(v.kind in ("param", "const") for v in values) and any(v.kind == "param" for v in values):
            params = sorted({v.param for v in values if v.kind == "param"})
            if len(params) > 1:
                raise FrontendError(f"{n1.name}: arithmetic between parameters {params} is not modelled")
            p = next(v for v in values if v.kind == "param")
            source_node = next(node for node in operand_nodes if self.val(node).kind == "param")
            target_name = getattr(n1.target, "__name__", str(n1.target))
            sources = [r[source_node.name] for r in self.records]
            outputs = [r[n1.name] for r in self.records]
            for node in self.groups[n1.name]:
                dependencies = []
                fx.map_arg((node.args, node.kwargs), dependencies.append)
                for dependency in dependencies:
                    if dependency is not source_node and op_key(node) not in COPIES:      # `copy_extents`
                        self.reject_runtime_literal(
                            dependency, f"{n1.name}: parameter map of {p.param!r}", sizes=op_key(node) in SHAPE_ONLY)
            classified = [_parameter_operation(node, record, source_node, source, output,
                                                modules, p.param, details=True)
                               for node, record, source, output, modules in
                               zip(self.groups[n1.name], self.records, sources, outputs, self.modules)]
            classifications = [item[0] if isinstance(item, tuple) else item for item in classified]
            if all(kind == "detached" for kind in classifications):
                return replace(p, detached=True)
            if all(kind == "layout" for kind in classifications):
                previous = p.parameter_map or ParameterMap(
                    0.0, 1.0, _identity, tuple(sources[0].shape), False,
                    self.parameter_storage_shape(p.param), tuple(range(sources[0].ndim)))
                node, record, modules = self.groups[n1.name][0], self.records[0], self.modules[0]
                apply = functools.partial(_apply_parameter_operation, node, record, source_node, modules,
                                          parameter=p.param)
                if node.target is operator.getitem:
                    raw_indices = [candidate.args[1] for candidate in self.groups[n1.name]]

                    integer_operations = {
                        operator.add: "add", operator.sub: "sub", operator.mul: "mul",
                        operator.floordiv: "floordiv", operator.mod: "mod",
                    }

                    def scalar_expression(value, source):
                        if value is None or isinstance(value, int):
                            return value
                        if not isinstance(value, fx.Node):
                            raise FrontendError(f"{n1.name}: unsupported parameter selector bound {value!r}")
                        if (value.op == "call_function" and value.target is getattr
                                and value.args == (source, "shape")):
                            return ("shape",)
                        if (value.op == "call_function" and value.target is operator.getitem
                                and scalar_expression(value.args[0], source) == ("shape",)
                                and isinstance(value.args[1], int)):
                            return ("extent", value.args[1])
                        if value.op == "call_method" and value.target == "size" and value.args[0] is source:
                            if len(value.args) != 2 or not isinstance(value.args[1], int):
                                raise FrontendError(f"{n1.name}: parameter size selector requires one integer axis")
                            return ("extent", value.args[1])
                        operation = integer_operations.get(value.target) if value.op == "call_function" else None
                        if operation is not None and len(value.args) == 2:
                            return (operation, scalar_expression(value.args[0], source),
                                    scalar_expression(value.args[1], source))
                        raise FrontendError(
                            f"{n1.name}: parameter selector bound {value.name!r} has unsupported integer lineage")

                    def selector_expression(index, source, rank):
                        items = index if isinstance(index, tuple) else (index,)
                        result = []
                        axis = 0
                        for item in items:
                            if item is Ellipsis:
                                fill = rank - sum(x is not None and x is not Ellipsis for x in items)
                                result.extend(("slice", None, None, None) for _ in range(fill))
                                axis += fill
                            elif item is None:
                                result.append(("newaxis",))
                            elif isinstance(item, slice):
                                result.append(("slice", scalar_expression(item.start, source),
                                               scalar_expression(item.stop, source),
                                               scalar_expression(item.step, source)))
                                axis += 1
                            elif isinstance(item, (int, fx.Node)):
                                result.append(("index", scalar_expression(item, source)))
                                axis += 1
                            else:
                                raise FrontendError(f"{n1.name}: unsupported parameter selector {item!r}")
                        result.extend(("slice", None, None, None) for _ in range(rank - axis))
                        return tuple(result)

                    selector_specs = [selector_expression(index, candidate.args[0], source.ndim)
                                      for index, candidate, source in
                                      zip(raw_indices, self.groups[n1.name], sources)]
                    if any(spec != selector_specs[0] for spec in selector_specs[1:]):
                        raise FrontendError(f"{n1.name}: parameter view of {p.param!r} has "
                                            "scaling-axis-dependent selector")
                    selector_spec = selector_specs[0]
                    axes = []
                    source_axis = 0
                    for item in selector_spec:
                        if item[0] == "newaxis":
                            axes.append(None)
                        elif item[0] == "slice":
                            axes.append(previous.axes[source_axis])
                            source_axis += 1
                        else:
                            source_axis += 1
                    source_shapes = [tuple(source.shape) for source in sources]
                    axis = 0
                    for item in selector_spec:
                        if item[0] == "newaxis":
                            continue
                        varies = len({shape[axis] for shape in source_shapes}) > 1
                        if (varies and item[0] == "slice"
                                and any(isinstance(bound, int) for bound in item[1:3])):
                            raise FrontendError(f"{n1.name}: parameter view of {p.param!r} has "
                                                "scaling-axis-dependent selector")
                        axis += 1

                    apply = functools.partial(_selected, selector_spec)
                elif getattr(node.target, "__name__", str(node.target)) in {"t", "transpose", "permute", "movedim"}:
                    signatures = [_parameter_map_signature(candidate, source_node, candidate_record,
                                                           candidate_modules)
                                  for candidate, candidate_record, candidate_modules in
                                  zip(self.groups[n1.name], self.records, self.modules)]
                    if any(signature != signatures[0] for signature in signatures[1:]):
                        raise FrontendError(f"{n1.name}: parameter view of {p.param!r} has "
                                            "scaling-axis-dependent permutation")
                    order = _permutation_order(node, len(previous.axes))
                    axes = [previous.axes[dim] for dim in order]
                else:
                    axis_maps = []
                    source_axis_maps = []
                    for source, output in zip(sources, outputs):
                        mapped = []
                        source_axes = []
                        for size, stride in zip(output.shape, output.stride()):
                            candidates = [axis for axis, (source_size, source_stride) in enumerate(
                                zip(source.shape, source.stride()))
                                if size == source_size and stride == source_stride]
                            mapped.append(previous.axes[candidates[0]] if len(candidates) == 1 else None)
                            source_axes.append(candidates[0] if len(candidates) == 1 else None)
                        axis_maps.append(tuple(mapped))
                        source_axis_maps.append(tuple(source_axes))
                    if any(mapped != axis_maps[0] for mapped in axis_maps[1:]):
                        raise FrontendError(f"{n1.name}: parameter view of {p.param!r} has "
                                            "scaling-axis-dependent axis lineage")
                    axes = list(axis_maps[0])
                    if getattr(node.target, "__name__", str(node.target)) in {"reshape", "view"}:
                        shape_spec = []
                        for output_axis, source_axis in enumerate(source_axis_maps[0]):
                            if source_axis is not None and all(
                                    mapped[output_axis] == source_axis for mapped in source_axis_maps[1:]):
                                shape_spec.append(("axis", source_axis))
                                continue
                            sizes = {output.shape[output_axis] for output in outputs}
                            if len(sizes) != 1:
                                raise FrontendError(f"{n1.name}: parameter view of {p.param!r} does not preserve "
                                                    "its matrix axes with an executable scaling-aware shape")
                            shape_spec.append(("constant", sizes.pop()))
                        apply = functools.partial(_reshaped, tuple(shape_spec))
                batch = tuple(j for j, role in self.copy_roles.get(n1.name, {}).items() if role == "batch")
                if batch:       # copies to the batch extent (`copy_extents`): one copy, broadcast over the batch
                    apply = _Composed(apply, functools.partial(_one_copy, batch))
                parameter_map = ParameterMap(
                    previous.value, previous.derivative,
                    _Composed(previous.apply, apply),
                    previous.source_shape, previous.value_changing, previous.storage_shape, tuple(axes),
                    previous.sign)
                return replace(p, parameter_map=parameter_map)
            signatures = [_parameter_map_signature(node, source_node, record, modules)
                          for node, record, modules in zip(self.groups[n1.name], self.records, self.modules)]
            if any(signature != signatures[0] for signature in signatures[1:]):
                raise FrontendError(f"{n1.name}: parameter map {target_name} of parameter {p.param!r} "
                                    "has scaling-axis-dependent structure")
            if any(kind != "value" for kind in classifications):
                raise FrontendError(f"{n1.name}: operation {target_name} on parameter {p.param!r} changes structure")
            constants = [x.detach().reshape(-1) for x in sources]
            uniform = all(torch.all(x == x[0]) for x in constants)
            if uniform and any(float(x[0]) != float(constants[0][0]) for x in constants[1:]):
                raise FrontendError(f"{n1.name}: value-changing map {target_name} of parameter {p.param!r}: its "
                                    "constant initial value changes with a scaling axis")
            derivatives = [item[1] for item in classified]
            previous = p.parameter_map or ParameterMap(
                float(constants[0][0]), 1.0, _identity, tuple(sources[0].shape), False,
                self.parameter_storage_shape(p.param), tuple(range(sources[0].ndim)))
            operations = [(node, record, source, modules) for node, record, source, modules in
                          zip(self.groups[n1.name], self.records, sources, self.modules)]
            derivative = derivatives[0]
            node, record, _, modules = operations[0]
            parameter_map = ParameterMap(float(outputs[0].detach().reshape(-1)[0]), previous.derivative * derivative,
                                         _Composed(previous.apply, functools.partial(
                                             _apply_parameter_operation, node, record, source_node, modules,
                                             parameter=p.param)),
                                         previous.source_shape, True, previous.storage_shape, previous.axes,
                                         _map_sign(node, modules, previous.sign))
            for assumption in (CONSTANT_PARAMETER_MAP,) if uniform else (BOUNDED_PARAMETER_MAP,
                                                                         REGULAR_MAP_IN_TRAINING):
                if assumption not in self.g.stated:
                    self.g.stated.append(assumption)
            return replace(p, parameter_map=parameter_map)
        return self.call_function(n1)

    def feature_input(self, node) -> Value:
        """A feature map computed from integer or per-sample scalar inputs and fixed tables only, as a dense graph
        input."""
        if any(len(shape) != 2 for shape in self.shapes(node)):
            raise FrontendError(f"{node.name}: a feature map of integer or per-sample scalar inputs must be (batch, "
                                "features)")
        assumption = Stated(
            "input feature map",
            "a feature map computed only from integer inputs, per-sample scalar inputs (no feature or position axis) "
            "and fixed tables (e.g. a sinusoidal timestep embedding) is a dense input of O(1) entries: on one draw of the "
            "inputs its RMS in each build is nonzero and equals the base build's (to a relative 1e-6)")
        if assumption not in self.g.stated:
            self.g.stated.append(assumption)
        # Θ(1) RMS in every build, compared on one draw of the data the map reads (the base build's)
        rms = [float(self.feature_map_on_base_data(node, k).double().square().mean().sqrt())
               for k in range(len(self.gms))]
        if not any(rms):
            raise FrontendError(f"{node.name}: the input feature map is zero on the traced draw of its inputs; its "
                                "entries are stated Θ(1)")
        if (axis := self.rms_exponent_drift(rms)) is not None:
            raise FrontendError(f"{node.name}: the input feature map's RMS changes with {axis} {rms} on one draw "
                                "of its inputs; its entries are stated Θ(1)")
        features = self.dim(*self.sizes(node, 1))
        origin = ("data" if _placeholder_view(node) else "capped_map" if _capped_node(node, self.modules[0])
                  else "fixed_map")
        value = Value(self.g.input(node.name, (features,), encoding=DENSE, origin=origin),
                      [Axis("batch"), Axis("feat", features)])
        self.record_layout(value)
        return value

    def rms_exponent_drift(self, rms: list[float]) -> str | None:
        """The first axis along which RMS values measured in each build (base first) vanish or differ from the base
        build's (relative 1e-6); None if all are zero or none does. For values compared on the same data in every
        build."""
        if not any(rms):
            return None
        for axis, value in zip(self.build_axes, rms[1:]):
            if rms[0] == 0 or not math.isclose(value, rms[0], rel_tol=1e-6):
                return axis
        return None

    def sampling_drift(self, tables: list[torch.Tensor]) -> tuple[str | None, list[float]]:
        """The first axis along which a table's RMS in the next build vanishes or differs from the base build's by
        more than `LOADED_COMPARISON_SDS` standard deviations of the two builds' sampling noise (`_rms_spread`), and the
        RMS in each build. For tables each build draws for itself, which two builds cannot resolve beyond that noise
        (a constant table is exactly equal, inside any band)."""
        stats = [_rms_spread(table) for table in tables]
        rms = [value for value, _ in stats]
        if not any(rms):
            return None, rms
        (base, base_spread), axes = stats[0], zip(self.build_axes, stats[1:])
        for axis, (value, spread) in axes:
            if base == 0 or value == 0 or abs(math.log(value / base)) > LOADED_COMPARISON_SDS * math.hypot(
                    spread, base_spread):
                return axis, rms
        return None, rms

    def feature_map_on_base_data(self, node, k: int) -> torch.Tensor:
        """Build ``k``'s feature map ``node`` evaluated (in float64, as `_exact_record`) on the base build's values of
        the inputs it reads as data (integer and per-sample scalar inputs); sizes it reads from other inputs and its
        tables are build ``k``'s. A data input whose shape differs between the builds (it scales with an axis, e.g.
        the batch) keeps build ``k``'s own draw: the comparison is like with like only along axes it does not scale
        with."""
        modules = dict(self.gms[k].named_modules(remove_duplicate=False))
        try:
            with torch.no_grad(), _FloatDtype():
                return self._on_base_data(self.groups[node.name][k], k, modules, {})
        except Exception as exc:
            raise FrontendError(f"{node.name}: the input feature map does not evaluate on the base build's data in "
                                f"build {k}: {exc}") from exc

    def _on_base_data(self, current, k: int, modules: dict, values: dict):
        """`feature_map_on_base_data`'s value of ``current`` (``values``: by node name, those evaluated)."""
        if not isinstance(current, fx.Node):
            return current
        if current.name not in values:
            source = self.values.get(current.name)
            drawn = op_key(current) in RANDOM_DRAWS
            if current.op in ("placeholder", "get_attr") or drawn:
                data = (current.op == "placeholder" or drawn) and getattr(source, "kind", None) in (
                    "ids", "feature_map")
                base, own = (record[current.name] for record in (self.exact_records[0], self.exact_records[k]))
                values[current.name] = base if data and base.shape == own.shape else own
            else:
                args, kwargs = fx.map_arg((current.args, current.kwargs),
                                          lambda arg: self._on_base_data(arg, k, modules, values))
                values[current.name] = _apply(current, args, kwargs, modules)
        return values[current.name]

    def selected_table_use(self, n1) -> Value | None:
        """A view or selection of a fixed (input-free) table with runtime-extent arguments (the batch's reject), or of
        a runtime-selected one, extends its selection; a cast that keeps every entry of a runtime-selected table is
        skipped; a tensor plus or times one is handled by `add_table` / `multiply` (None); any other use rejects."""
        target = op_key(n1) or str(n1.target)
        table = self.values.get(n1.args[0].name) if n1.args and isinstance(n1.args[0], fx.Node) else None
        if n1.op == "call_method" and target in IDENTITY_METHODS and getattr(table, "selection", None) is not None:
            source = table.selection[0]
            for record in self.records:
                fixed, dtype = record[source], record[n1.name].dtype
                if not torch.equal(fixed.to(dtype).to(fixed.dtype), fixed):
                    raise FrontendError(f"{n1.name}: {target} rounds the entries of a runtime-selected fixed table "
                                        f"({fixed.dtype} to {dtype})")
            return table
        if (target in TABLE_VIEWS and n1.op != "call_module" and isinstance(table, Value) and table.kind == "const"
                and (table.selection is not None or target != "expand"       # a broadcast starts no selection
                     and self.depends_on_runtime_extent(tuple(n1.args[1:]), batch=True)
                     and self.input_free(n1.args[0]))):
            if n1.kwargs:
                raise FrontendError(f"{n1.name}: {target} of a runtime-selected fixed table with keyword arguments")
            return self.select_table(n1, table, target)
        operands = []
        fx.map_arg((n1.args, n1.kwargs), operands.append)
        tables = [node for node in operands if getattr(self.values.get(node.name), "selection", None) is not None]
        if not tables:
            return None
        others = [node for node in operands if node is not tables[0]]
        if (target in ARITHMETIC and len(n1.args) == 2 and len(others) == 1
                and getattr(self.values.get(others[0].name), "kind", None) == "float"):
            return None
        raise FrontendError(f"{n1.name}: {target} reads a fixed table selected by runtime extents; only its views and "
                            "selections, and a tensor plus or times it, execute the selection")

    def select_table(self, n, x: Value, method: str) -> Value:
        """A view or selection of fixed table ``x`` whose integer arguments may be computed from runtime position
        extents: a step the executor replays at the runtime extents (`offset.selected_table`), never frozen at the
        traced ones. The first one names the fixed source table."""
        source, steps = x.selection or (n.args[0].name, ())
        if x.selection is None:
            if not self.input_free(n.args[0]):
                raise FrontendError(f"{n.name}: a runtime selector of a table computed from the input; only a fixed "
                                    "table's selection is executed")
            shapes = [tuple(record[n.args[0].name].shape) for record in self.records]
            if len(set(shapes)) == 1:
                self.fixed_table_values(n, n.args[0])
            else:
                views = self.buffer_views(n.args[0])
                if views is None:
                    raise FrontendError(f"{n.name}: a fixed table selected by runtime extents grows with a scaling "
                                        f"axis {shapes} and is not a module buffer (or its view), which the graph "
                                        "would load per scale")
                source = views[0].name
                steps = tuple(self.selection_step(view, op_key(view)) for view in views[1:])
        return Value(None, [], "const", selection=(source, steps + (self.selection_step(n, method),)))

    def buffer_views(self, node) -> list | None:
        """``[buffer, view, ...]`` when ``node`` is a module buffer read through views and selections (`TABLE_VIEWS`),
        else None."""
        node, views = _chain(node, lambda view: op_key(view) in TABLE_VIEWS and not view.kwargs)
        return [node, *reversed(views)] if module_buffer(self.models[0], node) else None

    def selection_step(self, n, method: str):
        """The selection step node ``n`` (a view or selection, ``method``) takes in every build, as one step."""
        built = []
        for node in self.groups[n.name]:
            args = node.args[1:]
            if method in ("reshape", "view", "expand") and len(args) == 1 and isinstance(args[0], (tuple, list)):
                args = tuple(args[0])
            if method == "getitem":
                args = tuple(args[0]) if isinstance(args[0], tuple) else args
            built.append((method, tuple(self.selector_expression(n, arg) for arg in args)))
        return self.unified_step(n, built)

    def unified_step(self, n, built: list):
        """One build-independent selection step from each build's: arguments equal in every build, or integers that
        are, build by build, the sizes of one feature `Dim` (a width-valued reshape of a growing table)."""
        if all(step == built[0] for step in built[1:]):
            return built[0]
        if all(type(step) is int for step in built) and tuple(built) in self.dims:
            return self.dims[tuple(built)]
        kinds = {type(step) for step in built}
        if kinds == {slice}:
            return slice(*(self.unified_step(n, [getattr(step, part) for step in built])
                           for part in ("start", "stop", "step")))
        if kinds == {tuple} and len({len(step) for step in built}) == 1:
            return tuple(self.unified_step(n, list(parts)) for parts in zip(*built))
        raise FrontendError(f"{n.name}: the runtime selection of a fixed table differs between builds "
                            "other than by a feature size")

    def arange_extent(self, n):
        """``torch.arange``'s length as a runtime extent expression (`extent_expression`) where a bound reads one and
        its step is 1; else None (UNKNOWN lineage)."""
        bounds = [node_argument(n, "start", 0, 0), node_argument(n, "end", 1), node_argument(n, "step", 2, 1)] \
            if len(n.args) > 1 else [n.kwargs.get("start", 0), node_argument(n, "end", 0), n.kwargs.get("step", 1)]
        if bounds[2] != 1 or not any(self.depends_on_runtime_extent(bound, batch=False) for bound in bounds[:2]):
            return None
        try:
            start, end = (self.extent_expression(n, bound, "arange's bound") for bound in bounds[:2])
        except FrontendError:      # no count expression: UNKNOWN, which every count reader refuses or checks
            return None
        return canonical_extent(("add", end, ("mul", start, -1)))

    def selector_expression(self, n, value):
        """An integer argument of a table selection as a count expression (`graph.count_value`) over runtime
        position extents; None, ``...`` and slices of such expressions pass through."""
        if value is None or value is Ellipsis or type(value) is int:
            return value
        if isinstance(value, slice):
            return slice(*(self.selector_expression(n, bound) for bound in (value.start, value.stop, value.step)))
        if isinstance(value, fx.Node):
            extent = self.runtime_extent(value)
            if extent is not None:
                return extent
            if value.target is operator.neg and len(value.args) == 1:
                return ("mul", self.selector_expression(n, value.args[0]), -1)
            operation = SELECTOR_OPERATIONS.get(value.target) if len(value.args) == 2 else None
            if operation is not None:
                left, right = (self.selector_expression(n, arg) for arg in value.args)
                if operation == "sub":
                    return ("add", left, ("mul", right, -1))
                if operation not in ("floordiv", "mod") or type(right) is int and right > 0:
                    return (operation, left, right)
        raise FrontendError(f"{n.name}: the table selector {value} is not {SELECTOR_CLASS}")

    def placeholder(self, n) -> Value:
        layout = self.layouts.get(n.name)
        if layout is None:
            raise FrontendError(f"no layout given for input {n.name!r}")
        if len(layout) != self.records[0][n.name].dim():
            raise FrontendError(f"input {n.name!r}: layout {layout!r} names {len(layout)} axes, the input has "
                                f"{self.records[0][n.name].dim()}")
        unknown = sorted(set(layout) - set(LAYOUT_ROLES))
        if unknown:
            raise FrontendError(f"input {n.name!r}: layout {layout!r} has letters {unknown}; use {_LAYOUT_LETTERS}")
        axes = []
        for k, letter in enumerate(layout):
            role = LAYOUT_ROLES[letter]
            if role == "batch":
                self.batch_extents.add(self.sizes(n, k)[0])
                self.built("batch", self.sizes(n, k))
            dynamic = ("input", n.name, k) if role == "pos" else None
            if dynamic is not None:
                self.record_extent((n.name, k), self.sizes(n, k))
            axes.append(Axis(role, self.dim(*self.sizes(n, k)) if role == "feat" else None,
                             runtime_position=dynamic,
                             source_extent=("input", n.name, k) if role != "feat" else None))
        if not self.records[0][n.name].is_floating_point():
            return Value(None, axes, "ids")
        return self.data_value(n.name, axes)

    def data_value(self, name: str, axes: list[Axis]) -> Value:
        """Floating data of these axes: a per-sample scalar without feature or position axes, else a dense input."""
        roles = [axis.role for axis in axes]
        if not {"feat", "pos"} & set(roles):
            return Value(None, axes, "feature_map")    # a per-sample scalar (a diffusion timestep), read as features
        value = Value(self.g.input(name, self.feat_dims(axes), encoding=DENSE), axes)
        if roles != ["batch", "feat"]:
            value.tensor.layout = self.input_layout(value.tensor, axes)
            if not self.standard_layout(value):
                value.physical_axes = [axis.role for axis in axes]
        return value

    def random_draw(self, n1) -> Value:
        """A draw in the forward independent of the parameters and the data is data: a standard-normal draw (e.g.
        reparameterisation noise) or a per-sample uniform draw (e.g. a label-drop coin) is an input of its traced
        axes, which the graph check feeds the module's draw (`_ReplayedDraws`). Masks and index draws are refused."""
        key = op_key(n1)
        if key not in DATA_DRAWS:
            raise FrontendError(f"{n1.name}: {key} is a random draw the engine does not read as data (it reads "
                                "standard-normal noise, randn / randn_like / normal_, and per-sample uniform draws); "
                                f"{HAND_WRITTEN_MASK}; any other draw needs a rule the engine does not have: pass it as "
                                "an input")
        if (stack := self.stack_of(n1)) is not None:
            raise FrontendError(f"{n1.name}: {key} draws inside a repeated block of stack {stack!r}: a fresh draw in "
                                "every block, which one data input read by every block does not model; draw it outside "
                                f"the stack or pass one noise input per block ({HAND_WRITTEN_MASK})")
        if any(generator is not None for generator in self.literal(n1, None, "generator", None)):
            raise FrontendError(f"{n1.name}: {key} with generator=: the draw's law across calls is that generator's "
                                "state (a reseeded one draws one fixed table), which the trace does not read; draw "
                                "from the global generator")
        if key == "normal_" and any(value != default for value, default in zip(
                (self.literal(n1, 1, "mean", 0.0)[0], self.literal(n1, 2, "std", 1.0)[0]), (0.0, 1.0))):
            raise FrontendError(f"{n1.name}: normal_ with a mean or std other than (0, 1); draw standard-normal noise "
                                "and scale or shift it")
        axes = self.drawn_axes(n1, key)
        if key in UNIFORM_DRAWS and {"feat", "pos"} & {axis.role for axis in axes}:
            raise FrontendError(f"{n1.name}: {key} draws uniform features on [0, 1): their mean 1/2 is not the "
                                "sign-symmetric law a dense input is read with; draw centred noise (torch.randn_like)")
        return self.data_value(n1.name, axes)

    def drawn_axes(self, n1, key: str) -> list[Axis]:
        """The axes of a draw: its like-tensor's (``randn_like(x)``, ``torch.zeros_like(x).normal_()``), or those its
        sizes read from traced tensors (``randn(x.shape)``, ``rand(x.shape[0])``)."""
        source = n1.args[0] if n1.args else n1.kwargs.get("input")
        if key == "normal_":
            fresh = isinstance(source, fx.Node) and (op_key(source) or "").endswith("_like") \
                and op_key(source) in VALUE_FREE and len(source.users) == 1
            if not fresh:
                raise FrontendError(f"{n1.name}: normal_ overwrites a tensor that is not a fresh *_like one read only "
                                    "by it; write torch.randn_like(x)")
            source = source.args[0]
        if key.endswith("_like") or key == "normal_":
            axes = self.axes_of(source)
            if axes is None:                            # not traced data or an activation
                axes = [None]
        else:
            sizes = n1.args or (n1.kwargs.get("size"),)
            axes = self.shape_axes(sizes[0]) if len(sizes) == 1 else None
            if axes is None:
                extents = sizes[0] if len(sizes) == 1 and isinstance(sizes[0], (tuple, list)) else sizes
                axes = [self.read_axis(extent) for extent in extents]
        if None in axes:
            raise FrontendError(f"{n1.name}: {key} sizes that are not read from traced tensors' shapes (e.g. a "
                                "literal, or a value that is not traced data or an activation) give no axis roles; "
                                "write torch.randn_like(x) or torch.randn(x.shape)"
                                + (f" ({HAND_WRITTEN_MASK})" if key in UNIFORM_DRAWS else ""))
        if any(axis.merged or axis.keys or axis.keys is None for axis in axes):
            raise FrontendError(f"{n1.name}: {key} over flattened axes or pairwise scores' keys is not modelled")
        return list(axes)

    def indexed_by_data(self, n1) -> bool:
        """Whether ``n1`` reads or writes activations (not a parameter or a fixed table: a lookup) at integer data."""
        nodes = []
        fx.map_arg((n1.args, n1.kwargs), nodes.append)
        kinds = [getattr(self.values.get(node.name), "kind", None) for node in nodes]

        def data(node, kind) -> bool:        # token ids, or integers computed from them
            return kind == "ids" and self.values[node.name].encoding == ONE_HOT or kind == "feature_map" \
                and not self.records[0][node.name].is_floating_point()
        return "float" in kinds and any(map(data, nodes, kinds))

    def selection_refusal(self, n1) -> FrontendError:
        """A sort (a data-dependent permutation) or a top-k off a linear map's output axis, named as expert-choice
        routing where it selects over a token axis (or one flattening tokens) and its result gates or gathers expert computations
        (`routes_experts`)."""
        key, source = op_key(n1), node_argument(n1, "input", 0)
        sort = (f"{key} gives " + ("the indices of " if key == "argsort" else "") + "a data-dependent permutation of "
                "entries along an axis, which no primitive models")
        found = off_members(n1, Recorded(self.records[0]))
        axis = self.values[source.name].axes[found[1]] if found else None
        tokens = axis is not None and "pos" in (p.role for p, _ in axis.merged or ((axis, None),))
        if tokens and routes_experts(n1, found[0]):
            scores = "" if key == "topk" else f"{key} of a router's scores over the token axis per expert: "
            return FrontendError(f"{n1.name}: {scores}{EXPERT_CHOICE}" + ("" if key == "topk" else f"; {sort}"))
        if key == "topk":
            return FrontendError(f"{n1.name}: {NOT_ROUTING}")
        return FrontendError(f"{n1.name}: {sort}")

    def relabel(self, n1) -> Value | None:
        """``where`` / ``masked_fill`` of token ids by fixed ids at entries a condition chooses (e.g. a label drop to a
        null class), or a clamp to bounds: computed ids (`window_ids`) of the same axes, an input independent of the
        parameters; None for anything else."""
        nodes = [node for node in (*n1.args, *n1.kwargs.values()) if isinstance(node, fx.Node)]
        ids = [node for node in nodes if getattr(self.values.get(node.name), "kind", None) == "ids"]
        if len(ids) != 1 or self.values[ids[0].name].encoding != ONE_HOT or self.values[ids[0].name].rolled \
                or any(getattr(self.values.get(node.name), "kind", None) not in ("const", "feature_map")
                       for node in nodes if node not in ids) \
                or self.shapes(n1) != self.shapes(ids[0]):
            return None
        source = self.values[ids[0].name]
        return replace(source, axes=list(source.axes), window=self.operand_window(nodes))

    # ----- modules ------------------------------------------------------------------------------
    def call_module(self, n) -> Value:
        """A leaf module (`_module_rule`) as its rule's ops."""
        mod = self.modules[0][n.target]
        path = n.target
        rule = _module_rule(mod)
        if rule is None:
            raise FrontendError(f"{path}: unsupported module {type(mod).__name__}")
        _check_module_flags(path, [modules[path] for modules in self.modules])
        x = self.val(n.args[0])
        if isinstance(x, Value) and x.kind == "gathered":
            raise FrontendError(f"{path}: {GATHERED_USE}")
        if isinstance(x, Value) and x.kind == "feature_map":
            if not isinstance(mod, nn.Linear):
                reason = EMBEDDED_FEATURE_MAP if isinstance(mod, nn.Embedding) else FEATURE_MAP_USE
                raise FrontendError(f"{path}: {reason}")
            x = self.feature_input(n.args[0])
        if all(returns_input(modules[path]) for modules in self.modules):
            return x            # no op of its own: a stream read through it stays the stream (`identity_root`)
        return rule(self, n, x, mod, path)

    def check_reads(self) -> None:
        """Each value read off the base build alone (`read_log`) held to every build: a number to the probes' power
        law (`law`), a sequence entry by entry, anything else to the base build's value (logged in `reads`). A reading
        made in every build is its rule's to compare."""
        builds, outside = len(self.models), self.traced.stack_outside
        sharing = [_sharing(self.raw_modules[k][""], outside, parameter_identity) for k in range(builds)]
        common = set.intersection(*(set(names) for names in sharing))
        found: dict[tuple, set] = {}
        for kind, where, slot, build in self.read_log.seen:
            found.setdefault((kind, where, slot), set()).add(build)
        for (kind, where, slot), read in sorted(found.items(), key=repr):
            if 0 in read and len(read) < builds:
                name = {"setting": f"{where}.{slot}", "parameter": f"{where} {slot}"}.get(
                    kind, f"{where} {'.'.join(map(str, slot))}")
                self.compare(name, [_parameter_fact(self.raw_modules[k][""], sharing[k], common, outside, where, slot)
                                    if kind == "parameter"
                                    else self.read_log.value(kind, where, slot, k, self.raw_modules)
                                    for k in range(builds)],
                             None if (kind, where, slot) in self.carried_readings else self.reading_nodes(kind, where),
                             kind == "arg" and len(slot) > 2)

    def compare(self, name: str, values: list, readers: list[fx.Node] | None = None, nested: bool = False) -> None:
        """``values`` of the reading ``name`` in each build; ``readers``: the base build's nodes reading it if the graph
        holds its base value (none `carry` it), ``nested`` if an entry of a sequence. A number that moves with the
        build size is `Unscaled` unless it is an extent: an entry of a sequence, or an argument of a shape op
        (`SHAPE_ONLY`)."""
        if all(isinstance(value, fx.Node) for value in values):
            return
        self.current_node = name
        if all(isinstance(v, numbers.Real) and not isinstance(v, bool) for v in values):
            law = self.law(values)
            if readers is not None and law.exponents and not nested \
                    and not any(op_key(node) in SHAPE_ONLY for node in readers):
                self.unscaled.append((name, readers, law))
            return
        if all(isinstance(v, (tuple, list)) and len(v) == len(values[0]) for v in values):
            for slot in zip(*values):
                self.compare(name, list(slot), readers, True)
            return
        labels = ["a probe build"] * (self.probe_count - 1) + [label for label, _ in self.targets]
        for label, value in zip(labels, values[1:], strict=True):
            if _state_of(value) != _state_of(values[0]):
                raise FrontendError(f"{name}: {label} reads {value!r}, the base build {values[0]!r}")
        self.reads.append((name, tuple(values[:self.probe_count]), None))

    def reading_nodes(self, kind: str, where: str) -> list[fx.Node]:
        """The base build's nodes that read a module setting (its call sites; ``where``: its path) or a node's
        argument (that node; ``where``: its name)."""
        return [n for n in self.gms[0].graph.nodes
                if (n.op == "call_module" and n.target == where if kind == "setting" else n.name == where)]

    def carry(self, n: fx.Node, *path) -> None:
        """Log that the lowering of ``n`` carries its argument at ``path`` into the graph through every build's sizes,
        so the graph does not hold its base value."""
        self.carried_readings.add(("arg", n.name, path))

    def node_tensors(self, nodes: list[fx.Node]) -> tuple[str, ...]:
        values = (self.values.get(n.name) for n in nodes)
        return tuple(sorted({v.tensor.name for v in values if isinstance(v, Value) and v.tensor is not None}))

    def embedding_module(self, n, x: Value, mod, path: str) -> Value:
        """`nn.Embedding`: a lookup of runtime ids, or a fixed-index gather."""
        if x.kind == "const":
            return self.gathered_lookup(n, n.args[0], self.parameter_owner(f"{path}.weight", mod.weight),
                                        mod.padding_idx, mod.max_norm, mod.scale_grad_by_freq)
        builds = [m[n.target] for m in self.modules]
        if len({(b.padding_idx, b.scale_grad_by_freq, b.sparse, b.max_norm, b.norm_type) for b in builds}) != 1:
            raise FrontendError(f"{path}: nn.Embedding options must not vary with a scaling axis")
        rows = tuple(m[n.target].num_embeddings for m in self.modules)
        vocab = self.dim(*rows)
        ids = self.g.input(n.name + "_ids", vocab, encoding=x.encoding)
        self.window_lookup(n, x, n.args[0], ids, rows)
        self.traced.integer_inputs[ids.name] = self.ids_source(n.args[0], x)
        axes = self.rebase_position_lineage(x.axes, ids, n.args[0])
        ids.layout = self.input_layout(ids, axes + [Axis("feat", vocab)])
        out = self.dim(*self.sizes(n, -1))
        name = f"{path}.weight"
        storage = self.parameter_storage_shape(name)
        parameter_map = ParameterMap(0.0, 1.0, torch.t, (), False, storage, (1, 0))
        y = self.param_linear(ids, out, name, mod.weight, n.name, parameter_map=parameter_map)
        self.parameter_use(y, Value(None, [], kind="param", param=name, parameter_map=parameter_map))
        y.producer.attrs["execution_transpose"] = False
        embedding = {}
        if mod.padding_idx is not None:
            embedding["padding_idx"] = mod.padding_idx
        if embedding:
            y.producer.attrs["embedding"] = embedding
        self.limit_lookup_rows(y, mod.max_norm, mod.norm_type)
        return Value(y, axes + [Axis("feat", out)])

    def linear_module(self, n, x: Value, mod, path: str) -> Value:
        """`nn.Linear` over the last (feature) axis."""
        if not x.axes:
            raise FrontendError(f"{path}: nn.Linear on a constant (a buffer or literal) has no traced feature axis")
        if x.axes[-1].role == "pos":
            raise FrontendError(TOKEN_MIXING.format(f"{path}: nn.Linear over a position axis"))
        if [a.role for a in x.axes].count("feat") != 1 or x.axes[-1].role != "feat":
            raise FrontendError(f"{path}: nn.Linear on an input with several feature axes")
        out = self.dim(*self.sizes(n, -1))
        y = self.param_linear(x.tensor, out, f"{path}.weight", mod.weight, n.name)
        if mod.bias is not None:
            y = self.param_bias(n, y, f"{path}.bias", mod.bias, n.name, -1)
        return replace(x, tensor=y, axes=x.axes[:-1] + [Axis("feat", out)])

    def unfold_module(self, n, x: Value, mod, path: str) -> Value:
        """`nn.Unfold` as the spatial unfold."""
        builds = [modules[path] for modules in self.modules]
        configs = [{"kernel_size": _spatial_tuple(module.kernel_size, 2),
                    "dilation": _spatial_tuple(module.dilation, 2),
                    "padding": _spatial_tuple(module.padding, 2),
                    "stride": _spatial_tuple(module.stride, 2)} for module in builds]
        if any(config != configs[0] for config in configs[1:]):
            raise FrontendError(f"{path}: nn.Unfold configuration differs between builds")
        return self.spatial_unfold(n, x, configs[0], path)

    def convolution_module(self, n, x: Value, mod, path: str) -> Value:
        """`nn.ConvNd`, grouped or not."""
        rank, kind = len(mod.kernel_size), type(mod).__name__
        roles = ("batch", "feat") + ("pos",) * rank
        if len(x.axes) > 1 and x.axes[1].role == "pos":
            raise FrontendError(TOKEN_MIXING.format(f"{n.name}: {kind} with a position axis as its channels"))
        if tuple(axis.role for axis in x.axes) != roles:
            raise FrontendError(f"{n.name}: {kind} requires batch, channel, and {rank} spatial axes")
        if x.physical_axes is None and x.storage_axes != roles:     # e.g. tokens transposed to channels-first
            x = self.materialize_layout(n, x, n.args[0], force=True)
        if any((modules[path].groups == 1) != (mod.groups == 1) for modules in self.modules):
            raise FrontendError(f"{path}: {kind} changes between grouped and ungrouped builds")
        for option in ("kernel_size", "stride", "padding", "dilation", "padding_mode"):
            values = [getattr(modules[path], option) for modules in self.modules]
            if any(value != values[0] for value in values[1:]):
                raise FrontendError(f"{path}: {kind} {option} differs between builds: {values}")
        out = self.dim(*self.sizes(n, 1))
        k = int(math.prod(mod.kernel_size))
        kernel = self.dim(*([k] * len(self.records)))
        name = self.parameter_owner(f"{path}.weight", mod.weight)
        self.record_param(name, mod.weight)
        counts = self.use_counts(n.name, feature_axis=1)
        if mod.groups == 1:
            self.traced.parameter_layouts[name] = "conv"
            y = self.g.conv(x.tensor, out, kernel, self.use_name(name, n.name), zero_init=self.is_zero(name),
                            uses=self.factor(*counts), base_uses=counts[0], param_name=name)
        else:
            self.traced.parameter_layouts[name] = "broadcast"
            groups = self.dim(*(m[n.target].groups for m in self.modules))
            inp = self.dim(*(m[n.target].in_channels // m[n.target].groups for m in self.modules))
            out_per_group = self.dim(*(m[n.target].out_channels // m[n.target].groups for m in self.modules))
            # its merged channels are (group, member channel): each member reads its own group's channels
            members = self.g.reshape(x.tensor, (groups, inp), n.name + "_split_groups")
            members.producer.attrs["physical_identity"] = True
            grouped = self.g.grouped_conv(members, groups, out_per_group, inp, kernel, self.use_name(name, n.name),
                                          zero_init=self.is_zero(name), uses=self.factor(*counts),
                                          base_uses=counts[0], param_name=name)
            grouped.placement = ("batch", ("mul", groups, out_per_group),
                                 *(("position", grouped.name, k) for k in range(rank)))
            self.traced.storage_member_dims[name] = (groups, out_per_group)
            # The module exposes the merged channel layout, but both engine tensors are the same FX value:
            # RMS measurements are invariant to this reshape and must cover the parameter-producing tensor too.
            self.traced.tensor_nodes[grouped.name] = n.name
            y = self.g.reshape(grouped, (out,), n.name + "_merge_groups")
            y.producer.attrs["physical_identity"] = True
        convolution = grouped.producer if mod.groups != 1 else y.producer
        spatial = {"kernel_size": tuple(mod.kernel_size)}
        if tuple(mod.stride) != (1,) * rank:
            spatial["stride"] = tuple(mod.stride)
        if mod.padding != (0,) * rank and mod.padding_mode == "zeros":
            spatial["padding"] = mod.padding if isinstance(mod.padding, str) else tuple(mod.padding)
        if mod.padding_mode != "zeros":
            spatial["padding_mode"] = mod.padding_mode
            spatial["pre_padding"] = tuple(mod._reversed_padding_repeated_twice)
        if tuple(mod.dilation) != (1,) * rank:
            spatial["dilation"] = tuple(mod.dilation)
        if mod.groups != 1:
            spatial["groups"] = groups
        convolution.attrs["spatial"] = spatial
        if mod.bias is not None:
            unbiased, y = y, self.param_bias(n, y, f"{path}.bias", mod.bias, n.name, 1, channel_axis=1)
            if mod.groups != 1 and unbiased.name in self.traced.internal_nodes:     # the same entries, before the bias
                self.traced.internal_nodes[grouped.name] = self.traced.internal_nodes[unbiased.name]
        position_axes = []
        for index, axis in enumerate(x.axes[2:]):
            source = axis.runtime_position
            padding = mod.padding if isinstance(mod.padding, str) else mod.padding[index]
            if padding == "same":
                if mod.stride[index] != 1:
                    raise FrontendError(f"{path}: same-padded convolution requires unit stride")
            else:
                padding = 0 if padding == "valid" else padding
                if source is not None and (mod.kernel_size[index] != 1 or mod.stride[index] != 1
                        or padding != 0 or mod.dilation[index] != 1):
                    source = ("conv", source, mod.kernel_size[index], mod.stride[index],
                              padding, mod.dilation[index])
            position_axes.append(Axis("pos", runtime_position=source))
        axes = [x.axes[0], Axis("feat", out), *position_axes]
        return Value(y, axes, physical_axes=[axis.role for axis in axes])

    def group_norm_module(self, n, x: Value, mod, path: str) -> Value:
        """`nn.GroupNorm`."""
        builds = [modules[path] for modules in self.modules]
        parameters = [Value(None, [], "param", param=f"{path}.{name}") if getattr(mod, name) is not None
                      else None for name in ("weight", "bias")]
        return self.group_norm(n, x, tuple(m.num_groups for m in builds), *parameters,
                               tuple(m.eps for m in builds))

    def feature_norm_module(self, n, x: Value, mod, path: str) -> Value:
        """`nn.LayerNorm`, `nn.RMSNorm` and batch norms (batch or running statistics)."""
        # the rules read one epsilon (the probes', held to the target builds by `compare`), not a law of it
        epsilons = [m[path].eps for m in self.modules]
        if len(set(epsilons[:self.probe_count])) != 1:
            raise FrontendError(f"{path}: normalization epsilon varies between builds")
        self.compare(f"{path}.eps", epsilons)
        batch_norm = isinstance(mod, _BatchNorm)
        if batch_norm:
            # each channel normalised over the batch and the positions (a `Reduction`), with a feature norm's scale
            # rules, when torch uses batch statistics (torch/nn/modules/batchnorm.py, `bn_training`)
            batch_statistics = {m[path].training or (m[path].running_mean is None and m[path].running_var is None)
                                for m in self.modules}
            if len(batch_statistics) != 1:
                raise FrontendError(f"{path}: {type(mod).__name__} uses batch statistics in some builds only")
            uses_batch_statistics = batch_statistics.pop()
            self.traced.held_modes[path] = uses_batch_statistics
            if x.axes[1].role != "feat" or [a.role for a in x.axes].count("feat") != 1:
                raise FrontendError(f"{path}: {type(mod).__name__} over an input whose channel axis is not its "
                                    "one feature axis")
            gain_dims, affine = (x.axes[1].dim,), mod.affine
            channel = (x.physical_axes or x.storage_axes).index("feat")    # in executor order
            # every axis but the channel: pairing equal roles in order leaves the reduced set unchanged
            reduced = [k for k, axis in enumerate(x.axes) if axis.role != "feat"]
            over = Reduction.of(self.g, tuple(self.count(n, x, k) for k in reduced), path,
                                (tuple(self.executed_axes(n, x)[k] for k in reduced), len(x.axes))) \
                if uses_batch_statistics else None
        else:
            count = len(mod.normalized_shape)
            if any(len(modules[path].normalized_shape) != count for modules in self.modules):
                raise FrontendError(f"{path}: normalized trailing axis count differs between builds")
            if count > len(x.axes) or any(axis.role != "feat" for axis in x.axes[-count:]):
                raise FrontendError(f"{path}: normalized trailing axes must all be feature axes")
            gain_dims = self.feat_dims(x.axes)[-count:]
            over = Reduction.of(self.g, gain_dims, path, rank=self.stored_rank(x))
            affine = mod.elementwise_affine
        if batch_norm and not uses_batch_statistics:
            axis, rms = self.sampling_drift([(m[path].running_var + mod.eps).rsqrt() for m in self.modules])
            if axis is not None:
                raise FrontendError(f"{path}: the running variance's inverse deviation has RMS {rms} that changes "
                                    f"with {axis}; its entries are stated Θ(1) (`LOADED_TABLE_ENTRIES`)")
            rank = len(x.physical_axes or x.storage_axes)
            mean_name, variance_name = f"{path}.running_mean", f"{path}.running_var"
            shifted = self.g.offset(x.tensor, n.name + "_running_mean", table=mean_name)
            shifted.producer.attrs.update(buffer=mean_name, buffer_axis=channel,
                                          physical_rank=rank, buffer_negate=True)
            self.attach_family(shifted.producer, x, n.args[0], mean_name)
            scaled = self.g.scale(shifted, Mono(), n.name + "_running_var")
            scaled.producer.attrs.update(buffer=variance_name, buffer_axis=channel,
                                         physical_rank=rank, buffer_rsqrt_shift=mod.eps)
            self.attach_family(scaled.producer, x, n.args[0], variance_name)
            x = replace(x, tensor=scaled)

        name = self.parameter_owner(f"{path}.weight", mod.weight) if affine else n.name
        if affine:
            self.record_param(name, mod.weight)
            self.refuse_zero_gain(n.name, name)
        kind = "layer" if isinstance(mod, nn.LayerNorm) or batch_norm else "rms"     # BatchNorm centres
        eps = mod.eps
        default_eps = eps is None
        if default_eps:
            eps = torch.finfo(self.records[0][n.name].dtype).eps
        if batch_norm and not uses_batch_statistics:
            y = self.g.gain(x.tensor, n.name + "_gain", gain_dims, param_name=name, channel_axis=channel) if affine else x.tensor
        else:
            y = self.g.norm(x.tensor, self.use_name(name, n.name), gain=affine, over=over,
                            gain_dims=gain_dims if affine else None, kind=kind, eps=eps, default_eps=default_eps,
                            param_name=name if affine else None, channel_axis=channel if batch_norm else None)
        feature_axes = tuple(i for i, axis in enumerate(x.axes) if axis.role == "feat")
        if affine:
            y.producer.attrs["uses"] = (y.producer.attrs.get("uses", ONE)
                                        + self.parameter_uses(n.name, feature_axis=feature_axes))
        if getattr(mod, "bias", None) is not None:
            y = self.param_bias(n, y, f"{path}.bias", mod.bias, n.name, feature_axes, dims=gain_dims,
                                channel_axis=channel if batch_norm else None)
        return replace(x, tensor=y)

    def activation_module(self, n, x: Value, mod, path: str) -> Value:
        """An activation module at its non-default options."""
        kind = kind_of(mod)
        default = kind()
        fn, params = self.activation(n, ACTIVATION_MODULES[kind], [
            tuple(sorted((key, getattr(module, key)) for key in vars(module) if not key.startswith("_")
                         and key not in ("training", "inplace") and getattr(module, key) != getattr(default, key)))
            for module in (modules[path] for modules in self.modules)])
        return replace(x, tensor=self.g.act(x.tensor, fn, n.name, **params))

    def activation(self, n, names: Mapping[tuple, str], options: list) -> tuple[str, dict]:
        """The registry activation and parameters (`_activation`) the base build's ``options`` select, each build's
        selecting the same member (a value at a family's endpoint selects another function) with its parameters on
        the probes' laws (`compare`; the graph holds the base build's)."""
        selected = [_activation(n, names, build) for build in options]
        self.compare(f"{n.name} activation", [(fn, tuple(sorted(params))) for fn, params in selected])
        for option in selected[0][1]:
            self.compare(f"{n.name} {option}", [params[option] for _, params in selected], [n])
        self.current_node = n.name
        return selected[0]

    def bind_dropout(self, node, x, rates, training, per: str, name: str | None = None):
        """``x`` through the dropout the call (or module) is in each build: ``rates`` and ``training`` per build, base
        first (the op is named ``name``, default the node's). Identity when no build drops."""
        if len(set(training)) != 1:
            raise FrontendError(f"{node.name}: the training flag differs between builds")
        if not training[0] or all(p == 0 for p in rates):
            return x
        if any(not 0 < p < 1 for p in rates):
            raise FrontendError(f"{node.name}: dropout rates {rates} must all be in (0, 1) (or all 0)")
        ratio = self.factor(*(math.sqrt(p / (1 - p)) for p in rates))
        return replace(x, tensor=self.g.dropout(x.tensor, float(rates[0]), name=name or node.name, ratio=ratio,
                                                per=per))       # an entrywise mask keeps the layout

    def dropout_module(self, n, x: Value, mod, path: str) -> Value:
        """`nn.Dropout` at each build's rate and mode."""
        rates = [m[path].p for m in self.modules]
        return self.bind_dropout(n, x, rates, [m[path].training for m in self.modules], "coordinate")

    def masks_scores(self, n, fills: tuple) -> bool:
        """Whether a fill is a score mask (`score_mask`, which refuses what it cannot model): some build fills with a
        non-finite value or the dtype's lowest, or a softmax or exp reads the result."""
        dtype = self.records[0][n.name].dtype
        lowest = torch.finfo(dtype).min if dtype.is_floating_point else None
        return any(not math.isfinite(fill) or fill == lowest for fill in fills) \
            or any(op_key(user) in ("softmax", "exp") for user in n.users)

    def score_mask(self, n, x: Value, mask, fills: tuple, true_means_visible: bool) -> Value:
        """``x.masked_fill(mask, -inf)`` or ``torch.where(mask, x, -inf)`` at a fixed ``mask`` (the fill may be the
        dtype's lowest value: exp underflows to 0 as at -inf in a row keeping a key, and `attention_mask` refuses a row
        keeping none), read only by softmaxes over the last (key) axis: their attention mask (`softmax`), so ``x``
        passes through unchanged to them. Contract limit: a visible score exactly equal to the lowest value ties
        with the finite fill in native softmax, which the engine's zero mass for hidden keys does not follow."""
        lowest = torch.finfo(self.records[0][n.name].dtype).min
        readers = [user.name for user in n.users if op_key(user) != "softmax"
                   or not isinstance(dim := node_argument(user, "dim", 1), int) or dim % len(x.axes) != len(x.axes) - 1]
        fills = {float(fill) for fill in fills}
        if x.kind != "float" or fills - {float("-inf"), lowest} or readers or self.val(mask).kind != "const" \
                or not self.fixed_reads(mask):
            if any(op_key(user) == "exp" for user in n.users):
                reason = f"{n.name}: unnormalized masked exp is unsupported (fills {sorted(fills)})"
                if fills == {float("-inf")}:
                    reason += f"; {MASK_HINT}"
            else:
                reason = (f"{n.name}: {op_key(n)} on scores requires a fixed table filling them with -inf or the "
                          "dtype's lowest value, read only by softmaxes over their last (key) axis "
                          f"(fills {sorted(fills)}, other readers {readers})")
            raise FrontendError(reason)
        self.score_masks[n.name] = mask, true_means_visible
        return x

    def softmax(self, n1, x: Value, dim) -> Value:
        """softmax over axis ``dim`` of ``x`` (`F.softmax`, `Tensor.softmax`): over features, or over the
        keys of a query/key position layout."""
        if dim is None:
            raise FrontendError(f"{n1.name}: softmax without an explicit dim (torch picks the axis from the rank) "
                                "is not supported")
        if x.axes[dim].merged is not None:
            raise FrontendError(f"{n1.name}: softmax over flattened batch and position axes is not supported")
        table = self.added_table(x.tensor)
        if table is not None:
            raise FrontendError(f"{n1.name}: softmax of scores with a fixed table {table!r} added (an additive "
                                "mask or position bias) is not modelled")
        if x.axes[dim].role == "feat":
            if n1.args[0].name in self.score_masks:
                raise FrontendError(f"{n1.name}: a softmax over features of a masked tensor has no rule; a fixed mask "
                                    "is modelled on scores, a softmax over their keys")
            return self.feature_softmax(n1, x, dim)
        if x.axes[dim].role != "pos":
            raise FrontendError(f"{n1.name}: softmax over the batch axis is not supported")
        positions = [k for k, axis in enumerate(x.axes) if axis.role == "pos"]
        if (len(positions) != 2 or dim % len(x.axes) != positions[-1]
                or any(size == 1 for size in self.sizes(n1.args[0], positions[0]))):
            raise FrontendError(f"{n1.name}: softmax requires an executable query/key position layout")
        # masking is expressible by a fixed masked_fill (`score_mask`); an added fixed table is refused above
        query_sizes, key_sizes = self.sizes(n1.args[0], positions[0]), self.sizes(n1.args[0], positions[-1])
        shown = self.traced_pair_counts(visible_counts(x.tensor, MASKED), query_sizes, key_sizes)
        x = self.canonical_operand(n1, x, "_softmax_canonical", positions=2)
        query_axis, key_axis = [axis for axis in x.axes if axis.role == "pos"][-2:]
        count = checked_key_count(n1, query_axis, key_axis, query_sizes, key_sizes, None)
        masked = self.score_masks.get(n1.args[0].name)
        mask, mask_count, attending = ("none", None, None) if masked is None else self.attention_mask(
            n1, masked[0], query_sizes, key_sizes, true_means_visible=masked[1], is_causal=False)
        if mask == "none":
            return Value(self.g.softmax(x.tensor, n1.name, mask="none", keys=shown.keys, queries=shown.queries,
                                        key_count=count), x.axes)
        scores, keys = x.tensor, self.factor(*key_sizes)
        if mask == "window":            # as `attention` masks a window
            scores = self.g.keymask(scores, n1.name + "_mask", "window", count=mask_count, queries=attending,
                                    keys=mask_count.size if isinstance(mask_count, Dim) else ONE)
            mask, keys = "none", None
        return Value(self.g.softmax(scores, n1.name, mask=mask, keys=keys, queries=attending, key_count=count), x.axes)

    def group_norm(self, n, x: Value, groups: tuple, weight, bias, epses: tuple) -> Value:
        """GroupNorm: each of a fixed number of channel groups centred and normalised over its channels and the
        positions (a grouped `Reduction`), then a per-channel gain and bias."""
        if len(set(groups)) != 1 or len(set(epses)) != 1:
            raise FrontendError(f"{n.name}: group_norm groups or eps differ between builds: {groups}, {epses}")
        roles = [axis.role for axis in x.axes]
        if roles.count("feat") != 1 or roles[:2] != ["batch", "feat"]:
            raise FrontendError(f"{n.name}: group_norm requires batch, one channel axis, then positions")
        for value in (weight, bias):
            if value is not None and value.kind != "param":
                raise FrontendError(f"{n.name}: a fixed group_norm gain or bias is not supported")
        channels = (x.axes[1].dim,)
        reduced = range(1, len(x.axes))         # the channels, then the positions
        executed = self.executed_axes(n, x)
        over = Reduction.of(self.g, (channels[0], *(self.count(n, x, k) for k in reduced[1:])), n.name,
                            (tuple(executed[k] for k in reduced), len(x.axes)), groups=groups[0])
        name = self.parameter_owner(weight.param, self.params[0][weight.param]) if weight is not None else n.name
        if weight is not None:
            self.record_param(name, self.params[0][name])
            self.refuse_zero_gain(n.name, name, node_argument(n, "weight", 2) if n.op == "call_function" else None)
        y = self.g.norm(x.tensor, self.use_name(name, n.name), gain=weight is not None, over=over,
                        gain_dims=channels if weight else None, kind="layer", eps=float(epses[0]),
                        param_name=name if weight is not None else None, channel_axis=executed[1])
        channel = executed[1]
        if weight is not None:
            y.producer.attrs["uses"] = y.producer.attrs.get("uses", ONE) + self.parameter_uses(n.name, feature_axis=1)
            self.parameter_use(y, weight)
        if bias is not None:
            y = self.parameter_bias(n, y, bias, n.name, 1, dims=channels, channel_axis=channel)
        return replace(x, tensor=y)

    def attention(self, n, q, k, v, over, axes, scales, *, mask, mask_count, attending, keys, dropout, training,
                  prefix, output_name, attention_layout, query_axis, key_axis, query_sizes, key_sizes, bias=None,
                  roles: dict[str, str] | None = None, obstacle: str | None = None):
        """Compose attention once for module and functional frontends. A key position extent that differs from
        the query's (cross-attention, appended positions) is the finite key count; ``attending``: the traced queries
        that see a key (`attention_mask`). ``bias``: adds a learned score bias to the (masked) scores (`score_bias`).
        Its intermediates of the ``roles`` (engine op kind -> role) the caller's reference path returns are measured
        there; the others are hidden (``obstacle``: why the reference cannot return them)."""
        count = checked_key_count(n, query_axis, key_axis, query_sizes, key_sizes,
                                  self.same_inputs(n.args[0], n.args[1]))
        first_op = len(self.g.ops)
        scale = self.factor(*scales)
        scores = self.g.contract(q, k, over=over, name=prefix + "_scores", scale=scale, keys=keys,
                                 queries=attending, key_count=count)
        if count is not None and mask == "window":
            if keys == ONE:
                raise FrontendError(f"{n.name}: a sliding-window mask over a fixed key extent different from the "
                                    "query extent has no visible-count rule")
            # The physical key count remains distinct from the number visible in each row.
        scores.producer.attrs["base_factor"] = float(scales[0])
        self.traced.probe_literals[scores.name] = [(tuple(scales), scale)]
        if mask == "window":
            # the traced window's counts (each build's mask), as every traced extent
            scores = self.g.keymask(scores, prefix + "_mask", "window", count=mask_count, queries=attending,
                                    keys=mask_count.size if isinstance(mask_count, Dim) else ONE)
            mask = "none"
            keys = None
        if bias is not None:
            scores = bias(scores, prefix + "_bias")
        probs = self.g.softmax(scores, prefix + "_probs", mask=mask, keys=keys, queries=attending, key_count=count)
        probs = self.bind_dropout(
            n, Value(probs, []), dropout, training, "coordinate", prefix + "_probs_drop").tensor
        if attention_layout and any(rate != 0 for rate in dropout):
            probs.producer.attrs["attention_layout"] = True
        reason = f"internal to the fused attention {n.name}" + (f", whose {obstacle}" if obstacle else "")
        roles = roles or {}
        for op in self.g.ops[first_op:]:
            if op.kind in roles:
                self.traced.internal_nodes[op.output.name] = (n.name, roles[op.kind])
            else:
                self.hide(op.output.name, reason)
        return Value(self.g.attend(probs, v, output_name, key_count=count), axes), probs

    def attention_mask(self, n, value, query_sizes, key_sizes, *, true_means_visible, is_causal):
        """Classify a fixed attention mask by its executed values in every build (a tuple: one table per build): its
        mode and window count, with the queries that see a key (the largest column count of the executed visibility
        over builds, a `Mono`); causal needs at least one key."""
        if is_causal:
            self.require_supported_causal_rows(n, query_sizes, key_sizes)
        if value is None:
            return "none", None, self.factor(*query_sizes)       # the query extent: every query sees the first key
        if isinstance(value, fx.Node) and self.val(value).kind != "const":
            raise FrontendError(f"{n.name}: an attention mask computed from activations is data-dependent: it needs "
                                "a visible-count law or a score-bias rule, and an exact broadcast-gradient rule")
        masks = list(value) if isinstance(value, tuple) else [
            record[value.name] if isinstance(value, fx.Node) else value for record in self.records]
        modes, counts, attending = [], [], []
        for mask, queries, keys in zip(masks, query_sizes, key_sizes):
            if not isinstance(mask, torch.Tensor) or mask.ndim not in (2, 3, 4):
                raise FrontendError(f"{n.name}: attention mask must be a fixed 2-D, 3-D, or 4-D tensor")
            if not (mask.shape[-2] in (1, queries) and mask.shape[-1] in (1, keys)):
                raise FrontendError(f"{n.name}: attention mask shape {tuple(mask.shape)} is not broadcastable to "
                                    f"({queries}, {keys})")
            if mask.dtype == torch.bool:
                visible = mask if true_means_visible else ~mask
            elif mask.is_floating_point():
                if torch.all((mask == 0) | (mask == float("-inf"))):
                    visible = mask == 0
                elif torch.isfinite(mask).all():
                    raise FrontendError(f"{n.name}: finite additive attention bias needs a fixed-table score rule")
                else:
                    raise FrontendError(f"{n.name}: additive attention mask must contain only 0 and -inf")
            else:
                raise FrontendError(f"{n.name}: attention mask must be boolean or floating point")
            visible = visible.expand(*visible.shape[:-2], queries, keys)
            flat = visible.reshape(-1, queries, keys)
            if not torch.all(flat == flat[0]):
                raise FrontendError(f"{n.name}: attention mask visibility varies across broadcast batches or heads; "
                                    "its visible-key scaling law is not derivable")
            visible = flat[0]
            attending.append(int(visible.sum(dim=0).max()))
            empty = (~visible.any(dim=1)).nonzero(as_tuple=False)
            if empty.numel():
                row = int(empty[0, 0])
                raise FrontendError(f"{n.name}: attention mask leaves query row {row} with no visible source key")
            if visible.all():
                modes.append("none")
                counts.append(None)
                continue
            causal = torch.ones(queries, keys, dtype=torch.bool, device=visible.device).tril()
            if torch.equal(visible, causal):
                modes.append("causal")
                counts.append(None)
                continue
            window = next((width for width in range(1, keys + 1)
                           if torch.equal(visible, causal & (torch.arange(queries, device=visible.device)[:, None]
                                                            - torch.arange(keys, device=visible.device)[None, :]
                                                            < width))), None)
            if window is None:
                raise FrontendError(f"{n.name}: fixed attention mask has no derivable visible-key scaling law")
            modes.append("window")
            counts.append(window)
        if len(set(modes)) != 1:
            raise FrontendError(f"{n.name}: attention mask kind differs between builds: {modes}")
        if modes[0] == "causal":
            self.require_supported_causal_rows(n, query_sizes, key_sizes)
        if modes[0] != "window":
            return modes[0], None, self.factor(*attending)
        return "window", counts[0] if len(set(counts)) == 1 else self.dim(*counts), self.factor(*attending)

    def reject_runtime_masks(self, nodes) -> None:
        """Reject, before the construction is visited, an attention mask or score bias whose values depend on runtime
        inputs: a mask argument, or an operand off the score path between a score contraction and its softmax
        (`_score_path`; any softmax over a contraction counts as attention). Values reaching it only through the
        scores, the attention's parameter-dependent operands or a raw runtime key it multiplies are not its own."""
        modules = self.modules[0]
        layers = {n for n in nodes if n.op == "call_module" and next(modules[n.target].parameters(), None) is not None}
        depends, runtime = {}, {}               # node -> whether a parameter's / runtime input's value reaches it
        for n in nodes:                         # (nodes are in order)
            depends[n] = n.op == "get_attr" and n.target in self.params[0] or n in layers or any(
                depends[i] for i in _value_inputs(n))
            runtime[n] = n.op == "placeholder" or any(runtime[i] for i in _value_inputs(n))
        for n in nodes:
            if n.target is F.scaled_dot_product_attention or n.op == "call_module" and isinstance(
                    modules[n.target], nn.MultiheadAttention):
                masks = [(n, [node_argument(n, "attn_mask", 3)] if n.op == "call_function" else
                          [node_argument(n, "key_padding_mask", 3), node_argument(n, "attn_mask", 5)])]
                scored = [(n, [node_argument(n, "query", 0), node_argument(n, "key", 1)])]
                operands, own = [node_argument(n, name, k) for k, name in enumerate(("query", "key", "value"))], set()
            elif op_key(n) == "softmax":
                path, contractions = _score_path(node_argument(n, "input", 0), layers)
                masks = [(p, [i for i in _value_inputs(p) if i not in path and i not in contractions]) for p in path]
                masks += [(c, [node_argument(c, "input", 0)]) for c in contractions if op_key(c) == "baddbmm"]
                scored = [(c, _multiplied(c)) for c in contractions]
                operands, own = [i for _, values in scored for i in values], {*path, *contractions}
            else:
                continue
            operands = [o for o in operands if isinstance(o, fx.Node)]
            own |= {a for a in _ancestors(operands) if depends[a]}
            # a raw multiplied input: reached through maps of one runtime-valued input and no parameter
            own |= {a for a in _ancestors(operands, lambda a: a.op == "placeholder" or not depends[a] and sum(
                runtime[i] for i in _value_inputs(a)) == 1, _value_inputs) if a.op == "placeholder"}
            for applied, values in masks + scored:
                inputs = _runtime_sources([v for v in values if isinstance(v, fx.Node)], own)
                if inputs:
                    raise FrontendError(f"{applied.name}: {runtime_mask_reason(inputs)}")

    def require_supported_causal_rows(self, n, query_sizes, key_sizes):
        """Validate that every causal query row has at least one key."""
        if any(k < 1 for k in key_sizes):
            raise FrontendError(f"{n.name}: causal attention needs at least one key in every build")

    def multihead_attention(self, n, mod):
        """Packed attention as projections, shared attention primitives, and an output projection."""
        if len(n.args) < 3:
            raise FrontendError(f"{n.target}: nn.MultiheadAttention requires query, key, and value inputs")

        need_weights = bool(node_argument(n, "need_weights", 4, True))
        average_weights = bool(node_argument(n, "average_attn_weights", 6, True))
        if need_weights and average_weights:
            raise FrontendError(f"{n.target}: averaged nn.MultiheadAttention weights require a "
                                "feature-reduction output rule")
        if node_argument(n, "key_padding_mask", 3) is not None:
            raise FrontendError(f"{n.target}: nn.MultiheadAttention key_padding_mask sets each sequence's own "
                                "visible keys; their scaling law is not represented")
        attn_mask = node_argument(n, "attn_mask", 5)
        causal = bool(node_argument(n, "is_causal", 7, False))
        appended = mod.bias_k is not None or mod.bias_v is not None or mod.add_zero_attn
        if (mod.bias_k is None) != (mod.bias_v is None):
            raise FrontendError(f"{n.target}: nn.MultiheadAttention requires bias_k and bias_v together")
        if appended and (attn_mask is not None or causal):
            raise FrontendError(f"{n.target}: nn.MultiheadAttention attn_mask or is_causal with appended key/value "
                                "positions requires rectangular mask semantics")
        inputs = [self.val(node) for node in n.args[:3]]
        trace_nodes = [node.name for node in n.args[:3]]
        expected = ["batch", "pos", "feat"] if mod.batch_first else ["pos", "batch", "feat"]
        if any([axis.role for axis in value.axes] != expected for value in inputs):
            raise FrontendError(f"{n.name}: MultiheadAttention input layouts do not match batch_first")
        if not mod.batch_first:
            inputs = [Value(self.g.reshape(value.tensor, self.feat_dims(value.axes),
                                           f"{n.name}_{label}_batch_first", order=(1, 0, 2)),
                            [value.axes[1], value.axes[0], *value.axes[2:]])
                      for value, label in zip(inputs, "qkv")]
        x, key, value = inputs
        query_sizes = self.sizes(n.args[0], 1 if mod.batch_first else 0)
        key_sizes = self.sizes(n.args[1], 1 if mod.batch_first else 0)
        mask, mask_count, attending = self.attention_mask(n, attn_mask, query_sizes, key_sizes,
                                                          true_means_visible=False, is_causal=causal)
        if causal:
            if mask not in ("none", "causal"):
                raise FrontendError(f"{n.target}: is_causal cannot be combined with this explicit attention mask")
            mask = "causal"
        keys = self.factor(*key_sizes)
        model_dim = x.axes[-1].dim
        separate = mod.in_proj_weight is None
        if not separate and (key.axes[-1].dim != model_dim or value.axes[-1].dim != model_dim):
            raise FrontendError(f"{n.target}: packed MultiheadAttention requires equal query/key/value feature sizes")
        packed = self.dim(*(3 * m[n.target].embed_dim for m in self.modules))
        heads = self.dim(*(m[n.target].num_heads for m in self.modules))
        head_dim = self.dim(*(m[n.target].head_dim for m in self.modules))
        projected = []
        projection_weights = ((mod.in_proj_weight,) * 3 if not separate else
                              (mod.q_proj_weight, mod.k_proj_weight, mod.v_proj_weight))
        for i, (source, label, weight) in enumerate(zip(inputs, "qkv", projection_weights)):
            output_dim = packed if not separate else model_dim
            weight_name = (f"{n.target}.in_proj_weight" if not separate else
                           f"{n.target}.{label}_proj_weight")
            y = self.param_linear(source.tensor, output_dim, weight_name, weight,
                                  f"{n.name}_{label}_in_proj", trace_node=trace_nodes[i])
            if mod.in_proj_bias is not None:
                bias_name = self.parameter_owner(f"{n.target}.in_proj_bias", mod.in_proj_bias)
                self.record_param(bias_name, mod.in_proj_bias)
                if not self.dropped(bias_name):
                    y = self.g.bias(y, f"{n.name}_{label}_in_proj_bias", zero_init=self.is_zero(bias_name),
                                    param_name=bias_name, uses=self.parameter_uses(trace_nodes[i], -1),
                                    param_slice=(Fraction(i, 3), Fraction(i + 1, 3)) if separate else None,
                                    param_dims=(packed,) if separate else None)
            part = (self.g.slice(y, (model_dim,), f"{n.name}_{label}_slice",
                                 {0: (Fraction(i, 3), Fraction(i + 1, 3))})
                    if not separate else y)
            projected.append(part)
        q, k, v = [self.g.reshape(part, (heads, head_dim), f"{n.name}_{label}_heads")
                   for part, label in zip(projected, "qkv")]

        key_axis = key.axes[1]

        def append_position(source, flat, axis, label, parameter=None):
            token = self.g.slice(flat, (model_dim,), f"{n.name}_{label}_token_source",
                                 position_index=(1, slice(0, 1)))
            token = self.g.zero(token, f"{n.name}_{label}_zero")
            if parameter is not None:
                parameter_name = self.parameter_owner(f"{n.target}.bias_{label}", parameter)
                self.record_param(parameter_name, parameter)
                self.traced.parameter_layouts[parameter_name] = "broadcast"
                batch_counts = tuple(shape[0 if mod.batch_first else 1] for shape in self.shapes(n.args[0]))
                token = self.g.bias(token, self.use_name(parameter_name, f"{n.name}_{label}_bias"), dims=(model_dim,),
                                    zero_init=self.is_zero(parameter_name), param_name=parameter_name,
                                    uses=self.factor(*batch_counts))
            token = self.g.reshape(token, (heads, head_dim), f"{n.name}_{label}_token_heads")
            extent = None if axis.runtime_position is None else ("add", axis.runtime_position, 1)
            output = self.g.concat([source, token], (heads, head_dim), f"{n.name}_{label}_append",
                                   along="positions")
            return output, replace(axis, runtime_position=extent, source_extent=extent)

        if mod.bias_k is not None:
            k, key_axis = append_position(k, projected[1], key_axis, "k", mod.bias_k)
            v, _ = append_position(v, projected[2], key.axes[1], "v", mod.bias_v)
        if mod.add_zero_attn:
            previous = key_axis
            k, key_axis = append_position(k, projected[1], previous, "k_zero")
            v, _ = append_position(v, projected[2], previous, "v_zero")
        scales = tuple(1 / math.sqrt(m[n.target].head_dim) for m in self.modules)
        attended, probs = self.attention(
            n, q, k, v, head_dim, x.axes[:-1] + [Axis("feat", heads), Axis("feat", head_dim)], scales,
            mask=mask, mask_count=mask_count, attending=attending, keys=keys,
            dropout=[m[n.target].dropout for m in self.modules],
            training=[m[n.target].training for m in self.modules], prefix=n.name,
            output_name=n.name + "_attended", attention_layout=True, query_axis=x.axes[1], key_axis=key_axis,
            query_sizes=query_sizes, key_sizes=key_sizes)
        merged = self.g.reshape(attended.tensor, (model_dim,), n.name + "_merge")
        out = self.param_linear(merged, model_dim, f"{n.target}.out_proj.weight", mod.out_proj.weight,
                                n.name + "_out_proj", trace_node=trace_nodes[0])
        if mod.out_proj.bias is not None:
            out = self.param_bias(n, out, f"{n.target}.out_proj.bias", mod.out_proj.bias, trace_nodes[0], -1)
        axes = list(x.axes)
        result = Value(out, axes)
        if not mod.batch_first:
            result = Value(self.g.reshape(out, self.feat_dims(axes), n.name + "_sequence_first", order=(1, 0, 2)),
                           [axes[1], axes[0], *axes[2:]], physical_axes=["pos", "batch", "feat"])
        weights = None
        if need_weights:
            weights_tensor = self.g.reshape(probs, (heads,), n.name + "_weights", order=(0, 3, 1, 2))
            weights = Value(weights_tensor,
                            [x.axes[0], Axis("feat", heads), x.axes[1], key_axis],
                            physical_axes=["batch", "feat", "pos", "pos"])
        return (result, weights)

    def param_linear(self, x: Tensor, out: Dim, name: str, weight: torch.Tensor, node: str,
                     use_module: str | None = None, over: tuple[Dim, ...] | None = None, trace_node: str | None = None,
                     feature_axes: tuple[int, ...] | None = None,
                     parameter_map: ParameterMap | None = None) -> Tensor:
        out_dims = (out,) if isinstance(out, Dim) else out
        if feature_axes is None:
            feature_axes = tuple(range(-len(out_dims), 0))
        counts = self.use_counts(trace_node or node, feature_axis=feature_axes)
        uses, base_uses = self.factor(*counts), counts[0]
        self.read_log.parameter(name, "tied")
        owner = self.param_owner.get(parameter_identity(weight))
        if owner is not None and owner not in self.g.params:      # read directly before any op: it names the parameter
            name, owner = self.parameter_owner(name, weight), None
        orientation = self.parameter_orientation(name, parameter_map)
        module = use_module or name.rsplit(".", 1)[0]
        free = self.free.get(module)
        if owner is None:
            if free is not None:
                raise FrontendError(f"{module}: a derived multiplier only makes sense on a tied (shared) weight; "
                                    "otherwise it duplicates the weight's own scale")
            self.param_owner[parameter_identity(weight)] = name
            # Map the owner's semantic axes to raw storage once.
            self.param_orientation[name] = orientation
            if orientation == (1, 0):
                self.traced.transposed.add(name)
            self.record_param(name, weight)
            y = self.g.linear(x, out, name, zero_init=self.is_zero(name), uses=uses, base_uses=base_uses, over=over)
            self.traced.use_names[y.name] = name
            if any(op.attrs.get("raw_parameter_view") for op in self.g.ops if op.param is y.producer.param):
                self.use_raw_parameter_storage(name)
            return y
        # tied weight: the same tensor used again (e.g. output head = input embedding)
        alias = f"{module}.{name.rsplit('.', 1)[-1]}" if use_module is not None else name
        self.traced.aliases[alias] = owner
        if free is not None:
            self.traced.free_modules.append(module)
        stored_orientation = self.param_orientation[owner]
        if orientation == stored_orientation:
            parameter_transpose = False
        elif orientation == tuple(reversed(stored_orientation)):
            parameter_transpose = True
        else:
            raise FrontendError(f"{node}: parameter view of {owner!r} does not preserve its matrix axes")
        y = self.g.linear(x, out, node, shared=owner, scale=None if free is not None else ONE,
                          free_axes=free, uses=uses, base_uses=base_uses, over=over,
                          parameter_transpose=parameter_transpose)
        self.traced.use_names[y.name] = alias
        if any(op.attrs.get("raw_parameter_view") for op in self.g.ops if op.param is y.producer.param):
            self.use_raw_parameter_storage(owner)
        return y

    def parameter_orientation(self, name: str, parameter_map: ParameterMap | None) -> tuple[int, ...]:
        parameter = self.params[0][name]
        if parameter.ndim != 2:
            if parameter_map is not None:
                raise FrontendError(f"viewed linear parameter {name!r} must have rank two storage")
            return tuple(range(parameter.ndim))
        if parameter_map is None:
            return (0, 1)
        mapped_shape = parameter_map.apply(parameter).shape
        if len(mapped_shape) != 2:
            raise FrontendError(f"parameter view of {name!r} must be a matrix, got shape {tuple(mapped_shape)}")
        orientation = parameter_map.axes
        if len(orientation) != 2 or any(axis is None for axis in orientation):
            raise FrontendError(f"parameter view of {name!r} does not preserve its matrix axes")
        if len(set(orientation)) != len(orientation):
            raise FrontendError(f"parameter view of {name!r} reuses a matrix axis")
        return orientation

    def limit_lookup_rows(self, y: Tensor, max_norm: float | None, norm_type: float) -> None:
        """torch's ``max_norm``: the looked-up rows (the graph's columns) are renormalised in place into the norm ball
        before the lookup. Every lookup of a table carries the same ball, since the renormalisation edits the table."""
        ball = None if max_norm is None else NormBall(float(max_norm), float(norm_type))
        try:
            if ball is not None:
                self.g.limit_columns(y, ball)
        except ValueError as error:
            raise FrontendError(str(error)) from error
        name = y.producer.param.name
        balls = self.lookup_balls.setdefault(name, set())
        balls.add(ball)
        if len(balls) > 1:
            raise FrontendError(f"parameter {name!r} is looked up both with and without max_norm; the in-place "
                                "renormalisation would change the plain lookup too, so every lookup of a table "
                                "must use the same max_norm and norm_type")

    def parameter_uses(self, node: str, feature_axis: int | tuple[int, ...] = -1) -> Mono:
        """Hard batch-times-position count for a traced parameter use."""
        return self.factor(*self.use_counts(node, feature_axis))

    def use_counts(self, node: str, feature_axis: int | tuple[int, ...] = -1) -> list[int]:
        """`parameter_uses`' count in each build (the first is the base build's)."""
        feature_axes = (feature_axis,) if isinstance(feature_axis, int) else feature_axis
        return [math.prod(shape) // math.prod(shape[axis] for axis in feature_axes)
                for shape in self.shapes(self.groups[node][0])]

    def parameter_embedding(self, n, ids: Value, ids_node, weight: Value) -> Value:
        tables = [parameters[weight.param] if weight.parameter_map is None
                  else weight.parameter_map.apply(parameters[weight.param]) for parameters in self.params]
        shapes = [table.shape for table in tables]
        if any(len(shape) != 2 for shape in shapes):
            raise FrontendError(f"{n.name}: tensor indexing of parameter {weight.param!r} requires a rank-two table")
        vocab = self.dim(*(shape[0] for shape in shapes))
        encoded = self.g.input(n.name + "_ids", vocab, encoding=ids.encoding)
        self.window_lookup(n, ids, ids_node, encoded, tuple(shape[0] for shape in shapes))
        self.traced.integer_inputs[encoded.name] = self.ids_source(ids_node, ids)
        axes = self.rebase_position_lineage(ids.axes, encoded, ids_node)
        encoded.layout = self.input_layout(encoded, axes + [Axis("feat", vocab)])
        out = self.dim(*(shape[1] for shape in shapes))
        parameter_map = weight.parameter_map or ParameterMap(
            0.0, 1.0, _identity, (), False, self.parameter_storage_shape(weight.param), (0, 1))
        weight = replace(weight, parameter_map=replace(
            parameter_map, apply=_Composed(parameter_map.apply, torch.t),
            axes=tuple(reversed(parameter_map.axes))))
        y = self.param_linear(encoded, out, weight.param, self.params[0][weight.param], n.name,
                              parameter_map=weight.parameter_map)
        self.parameter_use(y, weight)
        y.producer.attrs["execution_transpose"] = False
        return Value(y, axes + [Axis("feat", out)])

    def parameter_owner(self, name: str, p: torch.Tensor) -> str:
        """The engine name of tensor ``p`` read as ``name``: its first reader's (a tied tensor is one parameter)."""
        self.read_log.parameter(name, "tied")
        owner = self.param_owner.setdefault(parameter_identity(p), name)
        if owner != name:
            self.traced.aliases[name] = owner
        return owner

    def use_name(self, param: str, node: str) -> str:
        """A parameter use's op name: the parameter's at its first use, ``node`` at a reuse."""
        return node if param in self.g.params else param

    def param_bias(self, n, y: Tensor, name: str, bias: torch.Tensor, node: str, feature_axis: int | tuple[int, ...],
                   dims: tuple[Dim, ...] | None = None, channel_axis: int | None = None) -> Tensor:
        """``y`` plus the bias ``name`` node ``n`` fuses, used once per entry of the traced ``node`` outside its feature
        axes (times its broadcast); ``y`` is measured on ``n``'s reference path if it has one."""
        name = self.parameter_owner(name, bias)
        self.record_param(name, bias)
        if self.dropped(name):
            return y                                    # identically zero: adds nothing
        output = self.g.bias(y, self.use_name(name, f"{y.name}_bias"), dims=dims, zero_init=self.is_zero(name),
                             param_name=name, uses=self.parameter_uses(node, feature_axis), channel_axis=channel_axis)
        if role := op_roles(n, usable_roles(n)[0]).get(y.producer.kind):
            self.traced.internal_nodes[y.name] = (n.name, role)
        return output

    def parameter_bias(self, n, y: Tensor, value: Value, node: str, feature_axis: int | tuple[int, ...],
                       dims: tuple[Dim, ...] | None = None, channel_axis: int | None = None) -> Tensor:
        """Validate one functional bias use before an identically-zero bias can be erased."""
        if value.parameter_map is not None:
            raise FrontendError(f"{y.name}: parameter map on {value.param!r} is unsupported for bias")
        output = self.param_bias(n, y, value.param, self.params[0][value.param], node, feature_axis, dims, channel_axis)
        return self.parameter_use(output, value) if output is not y else output

    # ----- functions and methods ----------------------------------------------------------------
    def call_function(self, n1) -> Value:
        t = n1.target
        args = [self.val(a) for a in n1.args]
        if not args and "input" in n1.kwargs:        # torch's first tensor passed by keyword
            args = [self.val(n1.kwargs["input"])]
        if t is multiplier:
            bound = inspect.signature(multiplier).bind(*n1.args, **n1.kwargs).arguments
            x, name = self.val(bound["x"]), bound["name"]
            self.traced.multiplier_names.append(name)
            # free along every traced axis: the width-like builds' and the stacks' depth axes
            free_axes = (*self.axes, *dict.fromkeys(self.stacks.values()))
            return replace(x, tensor=self.g.scale(x.tensor, None, name=name, free_axes=free_axes))
        primitive = _leaf_functions().get(t) if n1.op == "call_function" else None
        if primitive is not None:                   # a function a primitive traces (`Primitive.traced`)
            return primitive.trace(self, n1, args)
        if t in ACTIVATION_FUNCTIONS:
            signature = inspect.signature(_testing_overrides().get(t, t))   # operator.abs: its own
            first = next(iter(signature.parameters))
            bound = [signature.bind(*node.args, **node.kwargs).arguments for node in self.groups[n1.name]]
            fn, params = self.activation(n1, ACTIVATION_FUNCTIONS[t], [
                tuple(sorted((key, value) for key, value in arguments.items() if key not in (first, "inplace", "out")
                             and value != signature.parameters[key].default)) for arguments in bound])
            x = self.val(bound[0][first])
            return replace(x, tensor=self.g.act(x.tensor, fn, n1.name, **params))
        if n1.op == "call_method" and t in ACTIVATION_METHODS:
            return replace(args[0], tensor=self.g.act(args[0].tensor, ACTIVATION_METHODS[t], n1.name))
        if n1.op == "call_method" and t in IDENTITY_METHODS:
            dtype = self.records[0][n1.name].dtype
            if args[0].kind == "float" and not dtype.is_floating_point:
                raise FrontendError(f"{n1.name}: {t} casts a float tensor to {dtype}, which is not an identity")
            return args[0]
        if t in POOL_FUNCTIONS:
            return self.pooling(n1, args[0], n1.name)
        if t is F.unfold:
            names = ("kernel_size", "dilation", "padding", "stride")
            defaults = (None, 1, 0, 1)
            values = [self.literal(n1, k + 1, name, default) for k, (name, default)
                      in enumerate(zip(names, defaults))]
            configs = []
            for build in range(len(self.records)):
                config = {}
                for name, entries in zip(names, values):
                    value = entries[build]
                    pair = tuple(value) if isinstance(value, (tuple, list)) else (value, value)
                    config[name] = pair
                configs.append(config)
            if any(config != configs[0] for config in configs[1:]):
                raise FrontendError(f"{n1.name}: F.unfold configuration differs between builds")
            return self.spatial_unfold(n1, args[0], configs[0], n1.name)
        if (n1.op == "call_method" and t == "detach") or t is torch.detach:
            return replace(args[0], tensor=self.g.stop_gradient(args[0].tensor, n1.name))   # no gradient through it
        shifted = SHIFTED_FUNCTIONS.get(t) if n1.op == "call_function" else SHIFTED_METHODS.get(t)
        if shifted is not None:      # exactly an activation of a shifted input, e.g. cos(x) = sin(x + pi/2)
            x = self.g.offset(args[0].tensor, n1.name + "_shift", value=shifted.shift)
            return replace(args[0], tensor=self.g.act(x, shifted.activation, n1.name))
        if t in (operator.neg, torch.neg, "neg"):
            output = self.g.scale(args[0].tensor, Mono(), n1.name, base_factor=-1.0)
            return replace(args[0], tensor=output)
        if t in (torch.pow, operator.pow, torch.square) or t in ("pow", "square"):
            return self.power(n1, args)
        if t is torch.lerp:
            return self.lerp(n1, args)
        if t is F.group_norm:
            weight, bias = (self.val(node_argument(n1, key, k))
                            for k, key in ((2, "weight"), (3, "bias")))
            return self.group_norm(n1, args[0], self.literal(n1, 1, "num_groups"), weight, bias,
                                   self.literal(n1, 4, "eps", 1e-5))
        if t in (F.rms_norm, F.layer_norm):
            is_layer_norm = t is F.layer_norm
            x = args[0]
            # a shape as written, read off a traced shape (``x.shape[-k:]``) or one int
            counts = [1 if isinstance(shape, int) else len(shape)
                      for shape in self.literal(n1, 1, "normalized_shape")]
            count = counts[0]
            if any(value != count for value in counts[1:]):
                raise FrontendError(f"{n1.name}: normalized trailing axis count differs between builds")
            if count > len(x.axes) or any(axis.role != "feat" for axis in x.axes[-count:]):
                raise FrontendError(f"{n1.name}: normalized trailing axes must all be feature axes")
            weight_node = node_argument(n1, "weight", 2)
            weight = self.val(weight_node) if isinstance(weight_node, fx.Node) else None
            label = "layer_norm" if is_layer_norm else "rms_norm"
            if isinstance(weight, Value) and weight.kind not in ("param", "const"):
                raise FrontendError(f"{n1.name}: a computed {label} gain (a {weight.kind} value, not a parameter or a "
                                    "fixed table) is not supported")
            gain = isinstance(weight, Value) and weight.kind == "param"
            name = self.parameter_owner(weight.param, self.params[0][weight.param]) if gain else n1.name
            if gain:
                self.record_param(name, self.params[0][name])
                self.refuse_zero_gain(n1.name, name, weight_node)
            eps_index, eps_default = (4, 1e-5) if is_layer_norm else (3, None)     # torch's defaults
            eps_values = self.literal(n1, eps_index, "eps", eps_default)     # certified free of the extents
            if any(value != eps_values[0] for value in eps_values[1:]):
                raise FrontendError(f"{n1.name}: normalization epsilon varies between builds")
            eps = eps_values[0]
            default_eps = eps is None
            input_node = n1.args[0]
            eps = torch.finfo(self.records[0][input_node.name].dtype).eps if default_eps else float(eps)
            constant_gain = 1.0
            if isinstance(weight, Value) and weight.kind == "const":
                gains = [record[weight_node.name] for record in self.records]
                if any(not torch.all(value == value.reshape(-1)[0]) for value in gains):
                    raise FrontendError(f"{n1.name}: a fixed {label} gain must be constant")
                constants = [float(value.reshape(-1)[0]) for value in gains]
                if any(value != constants[0] for value in constants[1:]):
                    raise FrontendError(f"{n1.name}: a fixed {label} gain varies with a scaling axis")
                constant_gain = constants[0]
            over = self.feat_dims(x.axes)[-count:]
            output = self.g.norm(x.tensor, self.use_name(name, n1.name), gain=gain,
                                 over=Reduction.of(self.g, over, n1.name, rank=self.stored_rank(x)),
                                 gain_dims=over if gain else None, eps=eps, constant_gain=constant_gain,
                                 default_eps=default_eps, kind="layer" if is_layer_norm else "rms",
                                 param_name=name if gain else None)
            if gain:
                feature_axes = tuple(i for i, axis in enumerate(x.axes) if axis.role == "feat")
                output.producer.attrs["uses"] = (output.producer.attrs.get("uses", ONE)
                                                 + self.parameter_uses(n1.name, feature_axis=feature_axes))
                self.parameter_use(output, weight)
            bias_node = node_argument(n1, "bias", 3) if is_layer_norm else n1.kwargs.get("bias")
            bias = self.val(bias_node) if isinstance(bias_node, fx.Node) else None
            if bias is not None:
                if bias.kind != "param":
                    raise FrontendError(f"{n1.name}: a fixed layer_norm bias is not supported")
                output = self.parameter_bias(n1, output, bias, n1.name, tuple(i for i, axis in enumerate(x.axes)
                                                                               if axis.role == "feat"), dims=over)
            return replace(x, tensor=output)
        if t is F.embedding:
            ids, weight = args[:2]
            if not isinstance(weight, Value) or weight.kind != "param":
                raise FrontendError(f"{n1.name}: F.embedding weight must be a parameter")
            padding_idx, max_norm, norm_type, scale_by_freq, sparse = (
                self.literal(n1, 2, "padding_idx"), self.literal(n1, 3, "max_norm"),
                self.literal(n1, 4, "norm_type", 2.0), self.literal(n1, 5, "scale_grad_by_freq", False),
                self.literal(n1, 6, "sparse", False))
            if (len(set(padding_idx)) != 1 or len(set(scale_by_freq)) != 1 or len(set(sparse)) != 1
                    or len(set(max_norm)) != 1 or len(set(norm_type)) != 1):
                raise FrontendError(f"{n1.name}: F.embedding options must not vary with a scaling axis")
            if scale_by_freq[0]:
                raise FrontendError(f"{n1.name}: F.embedding {UNMODELLED_FLAG.format('scale_grad_by_freq')} (it "
                                    "divides each row's gradient by its id's count in the batch)")
            if weight.parameter_map is not None and max_norm[0] is not None:
                raise FrontendError(f"{n1.name}: F.embedding max_norm renormalises the stored weight in place; "
                                    "a parameter map makes it a temporary")
            result = self.parameter_embedding(n1, ids, n1.args[0], weight)
            embedding = {}
            if padding_idx[0] is not None:
                embedding["padding_idx"] = padding_idx[0]
            if embedding:
                result.tensor.producer.attrs["embedding"] = embedding
            self.limit_lookup_rows(result.tensor, max_norm[0], norm_type[0])
            return result
        if t is F.linear:
            x, weight = args[:2]
            if x.kind == "feature_map":
                x = self.feature_input(n1.args[0])
            if not isinstance(weight, Value) or weight.kind != "param":
                raise FrontendError(f"{n1.name}: F.linear weight must be a parameter")
            if x.axes and x.axes[-1].role == "pos":
                raise FrontendError(TOKEN_MIXING.format(f"{n1.name}: F.linear over a position axis"))
            if not x.axes or x.axes[-1].role != "feat":
                raise FrontendError(f"{n1.name}: F.linear requires a trailing feature axis")
            out = self.dim(*self.sizes(n1, -1))
            use_module = next((path for path in module_paths(n1) if path in self.free), None)
            y = self.param_linear(x.tensor, out, weight.param, self.params[0][weight.param], n1.name,
                                  use_module=use_module, over=(x.axes[-1].dim,),
                                  feature_axes=tuple(i for i, axis in enumerate(x.axes) if axis.role == "feat"),
                                  parameter_map=weight.parameter_map)
            self.parameter_use(y, weight)
            bias_node = node_argument(n1, "bias", 2)
            bias = self.val(bias_node) if isinstance(bias_node, fx.Node) else None
            if bias is not None:
                if bias.kind != "param":
                    raise FrontendError(f"{n1.name}: F.linear bias must be a parameter")
                y = self.parameter_bias(n1, y, bias, n1.name, tuple(i for i, axis in enumerate(x.axes)
                                                                    if axis.role == "feat"), dims=(out,))
            return replace(x, tensor=y, axes=x.axes[:-1] + [Axis("feat", out)])
        if t is F.normalize:
            x = args[0]
            p = node_argument(n1, "p", 1, 2.0)
            if p != 2:
                raise FrontendError(f"{n1.name}: F.normalize supports only p=2, not p={p!r}")
            dim = node_argument(n1, "dim", 2, 1) % len(x.axes)
            epses = self.literal(n1, 3, "eps", 1e-12)
            if len(set(epses)) != 1:
                raise FrontendError(f"{n1.name}: F.normalize epsilon differs between builds")
            x, over = self.normalize_over(n1, x, dim)
            return replace(x, tensor=self.g.norm(x.tensor, n1.name, gain=False, over=over, kind="l2",
                                                 eps=float(epses[0]), clamp=True))
        if _is_pad_target(t):
            return self.spatial_pad(n1, args[0])
        if _is_interpolate_target(t):
            return self.spatial_interpolate(n1, args[0])
        if t in (torch.roll, "roll"):
            return self.roll(n1, args[0])
        if t in (torch.cumsum, torch.cumprod, "cumsum", "cumprod"):
            return self.scan(n1, args[0], getattr(t, "__name__", t)[3:])
        if n1.op == "call_method" and t == "movedim" or t is torch.movedim:
            return self.movedim(n1, args)
        if t is torch.cat:
            return self.concat(n1, node_argument(n1, "tensors", 0))
        if t in ("repeat_interleave", torch.repeat_interleave):
            return self.repeat(n1, args[0])
        if t in (operator.add, torch.add, operator.iadd) or t == "add":
            return self.add(n1, args)
        if op_key(n1) in SUBTRACTIONS:
            return self.subtract(n1, args)
        if t in (operator.mul, torch.mul, operator.truediv, torch.div) or t in ("mul", "div"):
            return self.multiply(n1, args, divide=t in (operator.truediv, torch.div) or t == "div")
        if t in (operator.matmul, torch.matmul) or t == "matmul":
            return self.matmul(n1, args)
        if op_key(n1) in SEGMENT_SUMS:
            return self.segment_sum(n1)
        if t is F.scaled_dot_product_attention:
            return self.sdpa(n1, args)
        if t in (F.softmax, torch.softmax) or t == "softmax":
            return self.softmax(n1, args[0], node_argument(n1, "dim", 1))
        if n1.op == "call_method" and t in ("view", "reshape", "unflatten") or t in (torch.reshape, torch.unflatten):
            return self.reshape(n1, args[0])
        if n1.op == "call_method" and t in ("transpose", "permute", "t") \
                or t in (torch.transpose, torch.permute, torch.t) or t is getattr and n1.args[1] in ("T", "mT"):
            return self.permute(n1, args)
        if n1.op == "call_method" and t == "flatten" or t is torch.flatten:
            start, end = self.literal(n1, 1, "start_dim", 0)[0], self.literal(n1, 2, "end_dim", -1)[0]
            return self.flatten(n1, args[0], start, end)
        if n1.op == "call_method" and t == "unfold":
            return self.tensor_unfold(n1, args[0])
        if n1.op == "call_method" and t in ("mean", "sum") or t in (torch.mean, torch.sum):
            return self.reduction(n1, args, getattr(t, "__name__", t))
        if t is operator.getitem:
            return self.getitem(n1, args)
        if op_key(n1) == "index_select":                  # x[:, ..., index] at axis dim
            dims = {d % len(args[0].axes) for d in self.literal(n1, 1, "dim")}
            index = node_argument(n1, "index", 2)
            if len(dims) != 1:
                raise FrontendError(f"{n1.name}: index_select dimension varies across builds: {sorted(dims)}")
            return self.gather(n1, args[0], [index], [slice(None)] * dims.pop() + [index])
        if n1.op == "call_method" and t == "unsqueeze" or t is torch.unsqueeze:
            dim = node_argument(n1, "dim", 1)
            axes = list(args[0].axes)
            axes.insert(dim % (len(axes) + 1), Axis("pos", inserted=True))       # as indexing with None
            x = args[0]
            if x.kind != "float":
                return replace(x, axes=axes)
            if tuple(axis.role for axis in x.axes) != x.storage_axes:
                x = self.materialize_layout(n1, x, n1.args[0], force=True, suffix="_source")
                return self.regroup(n1, x, axes)
            if not any(axis.role == "pos" for axis in x.axes):
                return self.regroup(n1, x, axes)
            positions = [k for k, axis in enumerate(x.axes) if axis.role == "pos"]
            if all(all(size == 1 for size in self.sizes(n1.args[0], k)) for k in positions):
                return self.regroup(n1, x, axes)
            return replace(x, axes=axes)
        if n1.op == "call_method" and t == "expand_as" and args[0].kind == "float":
            if self.implicit_broadcast(n1):
                return self.broadcast_copy(n1, args[0])
            raise FrontendError(f"{n1.name}: expand_as is traced as the broadcast it is where every use is an "
                                "elementwise op with an operand of its shape; elsewhere write expand with its sizes")
        if n1.op == "call_method" and t in ("expand", "repeat") and args[0].kind == "float":
            return self.copies(n1, args[0])
        if n1.op == "call_method" and t in ("expand", "repeat") and args[0].kind == "ids":
            # ids repeated along new leading axes or size-1 axes: still the same ids per position; a grown axis has
            # the role of the extent its size follows (`copy_extents`)
            rank = len(self.shapes(n1)[0])
            new = rank - len(args[0].axes)
            if t == "repeat" and not all(
                    out == source or source == 1 for k in range(len(args[0].axes))
                    for out, source in zip(self.sizes(n1, k + new), self.sizes(n1.args[0], k))):
                raise FrontendError(f"{n1.name}: repeat tiles a non-singleton axis of ids")
            axes = []
            for k in range(rank):
                source = args[0].axes[k - new] if k >= new else None
                role = self.copy_roles[n1.name].get(k - rank)
                grown = self.sizes(n1, k) != (self.sizes(n1.args[0], k - new) if source is not None
                                              else (1,) * len(self.records))
                # before `grown`: with batch 1 a batch axis does not grow, but its replay at another batch does
                if role == "batch":
                    axes.append(Axis("batch"))
                elif role == "pos":
                    axes.append(source or Axis("pos"))
                elif not grown:
                    axes.append(source or Axis("batch"))
                else:
                    raise FrontendError(f"{n1.name}: {t} grows axis {k} of ids by a fixed count, not to the batch or "
                                        "a position extent")
            if sum(axis.role == "batch" for axis in axes) > 1:
                raise FrontendError(f"{n1.name}: {t} copies ids by the runtime batch extent onto an axis other than the "
                                    "batch: its traced value would be baked in as Θ(1)")
            return replace(args[0], axes=axes)
        if t is torch.arange:
            return Value(None, [Axis("pos", runtime_position=self.arange_extent(n1))], "ids", encoding=POSITION_INDEX)
        # a score mask (`masks_scores`) goes to `score_mask`; any other fill is a selection the lowering reads
        if op_key(n1) == "masked_fill" and self.masks_scores(n1, fills := self.literal(n1, 2, "value")):
            return self.score_mask(n1, args[0], node_argument(n1, "mask", 1), fills, False)
        if t is torch.where and len(n1.args) == 3 and any(isinstance(arg, numbers.Real) for arg in n1.args[1:]):
            k = 1 if isinstance(n1.args[2], numbers.Real) else 2       # the scores' argument position
            if self.masks_scores(n1, fills := self.literal(n1, 3 - k)):
                return self.score_mask(n1, args[k], n1.args[0], fills, k == 1)
        if t is torch.einsum:           # the others are matmuls (`einsums_as_matmul`)
            raise FrontendError(f"{n1.name}: an einsum with no contracted label (an outer product) is modelled only as "
                                "rope's angle table")
        return self.lowered(n1)

    def lowered(self, n) -> Value:
        """A call no arm reads, lowered to Core ATen on each build's recorded operands and bound as the one term the
        base build's lowering reads (`aten_lowering`); every build must lower to the same graph up to extents."""
        hint = f"; {MASK_HINT}" if n.target in (torch.where, "masked_fill") else ""
        where = _unsupported(n.target, n)
        operands = [[m for m in node.all_input_nodes if isinstance(record[m.name], torch.Tensor)]
                    for node, record in zip(self.groups[n.name], self.records)]
        for m in n.all_input_nodes:
            if m not in operands[0]:    # baked in from the record
                self.extent_free(m, where)
        try:
            graphs = [aten_lowering.lower(functools.partial(_recorded_call, node, record, tensors),
                                          [record[m.name].detach().clone() for m in tensors])
                      for node, record, tensors in zip(self.groups[n.name], self.records, operands)]
        except Exception as error:      # noqa: BLE001 - torch's reason, named
            raise FrontendError(f"{where} does not lower to Core ATen ({type(error).__name__}: {error}){hint}") \
                from error
        if len({aten_lowering.signature(gm) for gm in graphs}) != 1:
            raise FrontendError(f"{where} lowers to different Core ATen graphs in different builds")
        read = []
        for m in operands[0]:       # graph inputs numbered in operand order
            read.append(self.lowered_operand(n, m, sum(value is not None for _, value in read)))
        values = [value for _, value in read if value is not None]
        labels = next((operand.labels for operand, value in read if value is not None), [])
        try:
            out = aten_lowering.to_term(graphs, [operand for operand, _ in read])
            axes = [values[0].axes[k] if lab is not None else Axis("pos", inserted=True)
                    for k, lab in aten_lowering.result_axes(out, labels)]
            y = out.term if isinstance(out.term, term.Input) else self.g.define(
                term.Defn(out.term), [value.tensor for value in values], self.definition_name(n))
        except (FrontendError, DerivationError) as error:
            raise FrontendError(f"{where} lowered to Core ATen: {error}{hint}") from None
        self.g.stated.extend(premise for premise in out.stated if premise not in self.g.stated)
        if isinstance(y, term.Input):
            return replace(values[y.index], axes=axes)
        if axes == values[0].axes:
            return replace(values[0], tensor=y)
        return Value(y, axes, physical_axes=[axis.role for axis in axes])

    def definition_name(self, n) -> str:
        """``n``'s name, suffixed until neither it nor its definition's intermediates (``name_k``) name another traced
        node or a graph tensor."""
        taken = {m.name for m in n.graph.nodes} - {n.name} | set(self.g.tensors)
        name = n.name
        while any(t == name or re.fullmatch(re.escape(name) + r"_\d+", t) for t in taken):
            name += "_lowered"
        return name

    def lowered_operand(self, n, m, index: int) -> tuple[aten_lowering.Lowered, Value | None]:
        """Tensor operand ``m`` of a lowered call: a computed float as its graph input (labelled in torch axis order),
        a fixed table holding one finite literal in every build and at other extents (`extent_free`) as that
        literal."""
        x = self.val(m)
        tables = [*(record[m.name] for record in self.records), *self.extent_free(m, _unsupported(n.target, n))] \
            if x.kind == "const" else []
        entries = {v for table in tables for v in table.reshape(-1).tolist()}
        if x.kind == "float" and tuple(axis.role for axis in x.axes) != x.storage_axes:
            x = self.materialize_layout(n, x, m, force=True, suffix=f"_{m.name}")
        if x.kind == "float":       # the term's axes are torch's: its tensor laid out as traced, no inserted position
            x = self.traced_layout(n, x, m, _unsupported(n.target, n))
        labels = term.laid_out(x.tensor, term.features(x.tensor.dims)) if x.kind == "float" else ()
        finite = x.kind == "const" and len(entries) == 1 and math.isfinite(next(iter(entries)))
        reason = ("" if x.kind == "float" and len(labels) == len(x.axes) or finite
                  else "a fixed table whose entries are not one finite literal in every build" if x.kind == "const"
                  else "a value whose stored axes do not place its torch axes" if x.kind == "float"
                  else f"a {x.kind!r} value: a lowered call reads computed floats and fixed literals")
        if reason:
            raise FrontendError(f"{_unsupported(n.target, n)} lowered to Core ATen reads {m.name}, {reason}")
        if x.kind == "const":
            return aten_lowering.Lowered(aten_lowering.literal(entries.pop()), []), None
        return aten_lowering.Lowered(term.Input(labels, index), list(labels)), x

    def extent_free(self, m, what: str) -> list:
        """Certificate that fx node ``m``'s value, baked in as a constant, is the same at every input: it reads no
        model input's values (only metadata, `_certificate_inputs`), draws no random number it reads, and in each build
        its computation replayed (`replays`) on clones of the recorded inputs reproduces the record exactly. Unless
        it reads no model input at all (`input_free`), it is also replayed with the inputs' batch axes grown from n to
        2n + 1 entries (rows repeated in turn) and cut to n - 1 (not for n = 1, where no smaller batch runs), where it is
        the record resized the same way along every axis whose length changed (a batch-shaped table passes, one
        depending on the batch index or extent does not), and with their
        position axes cut to n // 2 (2 for n = 1) and grown to n + 1, where it holds the record on the index range both cover (a number:
        equals it). Returns the tensor values; refuses naming the input or extent otherwise, or when a replay fails
        (state or an in-place write the record does not show fails the first replay). A finite check: a value equal at
        those extents and not at others (``min(B, c)``, c < n) passes (`docs/todo.md`)."""
        if m.name in self.certified:
            return self.certified[m.name]
        input_free = self.input_free(m)
        if not input_free:
            self.value_free([m], what)
        replays = []
        for k, (extent, resize), (value,) in self.replays([m], [m], what, input_free):
            if not _replayed_equal(value, self.records[k][self.groups[m.name][k].name], resize):
                raise FrontendError(
                    f"{what}: {m.name} is not replayed exactly from the recorded inputs, so it is not certified "
                    "free of the batch and position extents" if not extent else
                    f"{what}: {m.name} is computed from the runtime {extent} extent: its traced value would be "
                    "baked in as Θ(1)")
            replays.append(value)
        self.certified[m.name] = [value for value in replays if isinstance(value, torch.Tensor)]
        return self.certified[m.name]

    def value_free(self, nodes, what: str) -> None:
        """Refuse fx ``nodes``, whose traced values would be baked in, if they are computed from a model input's values
        (not only its metadata, `_certificate_inputs`)."""
        read = next((m for m in nodes
                     if any(a.op == "placeholder" for a in _ancestors([m], inputs=_certificate_inputs))), None)
        if read is not None:
            raise FrontendError(f"{what}: {read.name} is computed from a model input's values: its traced value would "
                                "be baked in as a constant")

    def extent_steps(self) -> list:
        """The (extent, role, size, `_replayed_equal` resize) points `replays` moves the inputs' axes of a role to (each
        axis of length n to size(n))."""
        present = {LAYOUT_ROLES.get(c) for c in "".join(self.layouts.values())}
        batched = max((self.records[0][p.name].shape[j] for p in self.gms[0].graph.nodes if p.op == "placeholder"
                       for j, c in enumerate(self.layouts.get(p.name, "")) if LAYOUT_ROLES.get(c) == "batch"), default=0)
        return [step for step in (
            ("batch", "batch", lambda n: 2 * n + 1, "repeat"),
            # a second batch point: a value saturating at the traced n is unchanged by growth; n = 1 has no smaller run
            *([("batch", "batch", lambda n: n - 1 if n > 1 else n, "repeat")] if batched > 1 else []),
            ("position", "pos", lambda n: n // 2 if n > 1 else 2, "prefix"),
            # a second position point: n + 1 is coprime to n, so no period of a function of T (T % 8) passes both
            ("position", "pos", lambda n: n + 1, "prefix")) if step[1] in present]

    def dynamo_guards(self) -> None:
        """Refuse a Dynamo graph (`_dynamo_extents`) that holds at the traced extents only: a batch or position axis
        specialised to a literal, or shape guards (`shape_guards`) leaving an extent where the graph is not the model's
        (control flow on an extent: ``T == 16`` from an unrolled ``range(T)``, ``T <= 64`` or ``9 <= T`` from a
        branch, ``2 <= T`` beside every dynamic extent); `solve_guards` solves them. Every batch axis is the one batch
        extent (stated where there are several)."""
        for k, gm in enumerate(self.gms):
            inputs = [p for p in gm.graph.nodes if p.op == "placeholder" and DYNAMO_EXTENTS in p.meta]
            for p in inputs:
                for j, size in p.meta[DYNAMO_EXTENTS][0].items():
                    role = LAYOUT_ROLES.get(self.layouts.get(p.name, "")[j:j + 1])
                    if role in ("batch", "pos"):
                        raise FrontendError(
                            f"input {p.name!r}: the Dynamo trace fixes its {role} extent (axis {j}): Dynamo specialised "
                            f"it to the literal {size}" + (" (it specialises every extent of 0 or 1: use an example "
                                                           "with extent >= 2)" if size <= 1 else ""))
            records = {p.name: self.records[k][p.name] for p in inputs}
            roles = {(name, j): role for name, x in records.items() if isinstance(x, torch.Tensor)
                     for j in range(x.dim()) if (role := LAYOUT_ROLES.get(self.layouts.get(name, "")[j:j + 1]))
                     in ("batch", "pos")}
            batch = {(name, j): records[name].shape[j] for (name, j), role in roles.items() if role == "batch"}
            if len(set(batch.values())) > 1:
                raise FrontendError(f"the inputs' batch axes are traced at different extents ({batch}): every batch "
                                    "axis is one extent")
            if len(batch) > 1 and ONE_BATCH not in self.g.stated:
                self.g.stated.append(ONE_BATCH)
            self.solve_guards(k, inputs, roles)

    def solve_guards(self, k: int, inputs: list, roles: Mapping) -> None:
        """Solve build k's shape guards over its inputs' batch and position extents (``roles``; the inputs' position
        axes move together, or one alone where only that falsifies a guard). Each conjunct is tested at its nearest
        false extents on each side of the traced ones (`shape_guards.false_points`); one the solver cannot read is
        refused. At each such extent the model is run: where it raises (a position table of block_size rows), or the
        inputs there outgrow `RUN_GROWTH` (torch's 32-bit indexing bound), the guard bounds the domain the derivation
        covers, stated; elsewhere the graph must compute the model's outputs there, else it is refused. Below the
        traced extents a graph computing the model is stated (Dynamo's guard bounds the domain: every dynamic extent's
        ``2 <= size`` does, and a branch on an extent of 1 is refused). Above them (where
        scaling goes) Dynamo, re-tracing the model there, must give the same graph, extent arithmetic included
        (`_same_graph`), else it is refused; the re-trace's guards then also cover the traced graph. That is a
        work-list: the traced and re-traced guards' disjunction is falsified above the traced extents and re-traced at
        each false extent that bounds no stated domain, until none is left and the verified core proves it at every
        extents at least the traced ones jointly (`shape_guards.orthant`; not needed past a bound), or `RETRACES`
        rounds are spent (refused). Where the core does not prove the disjunction at every extent >= 2 and not every
        guard bounds a stated domain, the disjunction is stated as the domain. Guards read in floating point (roots, float constants) are stated as read exactly
        (`FLOAT_GUARDS`)."""
        records = [self.records[k][p.name] for p in inputs]
        symbols = {key: sympy.Symbol("batch" if role == "batch" else f"{key[0]}_{key[1]}", integer=True)
                   for key, role in roles.items()}
        traced = {symbols[name, j]: records[[p.name for p in inputs].index(name)].shape[j] for name, j in roles}
        role_of = {symbols[key]: role for key, role in roles.items()}
        model = self.raw_modules[k][""]     # the module itself: Dynamo does not trace a read-logging view
        structure = None
        outside: dict[str, list[str]] = {}      # a stated domain's guards: why the derivation stops where they fail
        bounded = set()     # the extents above the traced ones that bound the stated domain

        def moves(s):     # its role's axes together, then it alone
            return list(dict.fromkeys([frozenset(t for t in role_of if role_of[t] == role_of[s]), frozenset([s])]))

        def read(guards, at) -> dict:
            scope = {"L": {**{p.name: _Sizes(x.shape) if isinstance(x, torch.Tensor) else x
                              for p, x in zip(inputs, at)}, "self": self.models[k]}}
            return {guard: shape_guards.formula(guard, symbols, lambda source: eval(source, GUARD_NAMES, scope))  # noqa: S307
                    for guard in guards}      # Dynamo's own guard source

        def visit(point, label, domain):
            """Check the graph at ``point``, where ``label``'s guards are false; a re-trace's guards, or None."""
            nonlocal structure
            moved = {key: point[s] for key, s in symbols.items() if point[s] != traced[s]}
            extent = " and ".join(sorted({"position" if roles[key] == "pos" else "batch" for key in moved}))
            where = ", ".join(f"{name}'s axis {j} = {size}" for (name, j), size in moved.items())
            above = not all(size <= traced[s] for s, size in point.items())
            sizes = {p.name: [moved.get((p.name, j), n) for j, n in enumerate(x.shape)]
                     for p, x in zip(inputs, records) if isinstance(x, torch.Tensor)}
            resized = [_resized(x, dict(enumerate(sizes[p.name]))) if p.name in sizes else x
                       for p, x in zip(inputs, records)]
            if sum(map(math.prod, sizes.values())) > RUN_GROWTH * sum(x.numel() for x in records
                                                                     if isinstance(x, torch.Tensor)):
                verdict, reason = None, f"the engine does not run the model at {where} (inputs over {RUN_GROWTH} " \
                    "times the traced ones)"
            else:
                verdict, reason = self.graph_is_model(k, resized), f"the model raises at {where}"
            refusal = f"Dynamo's graph holds only under {label}, false at another {extent} extent, where "
            if verdict is False:
                raise FrontendError(refusal + f"the graph does not compute the model ({where}): Python control flow on "
                                    "a runtime extent would bake the traced extent in")
            if verdict is None or not above:
                outside.setdefault(domain, []).append(reason if verdict is None else
                                                      f"Dynamo's graph is not certified at {where}")
                if above:
                    bounded.add(tuple(sorted(point.items(), key=str)))
                return None
            if structure is None:
                structure = _dynamo_structure(model, records)[0]
            try:
                retraced, guards, axes = _dynamo_structure(model, resized)
            except Exception as error:     # noqa: BLE001 - torch's reason, named
                raise FrontendError(refusal + f"Dynamo does not re-trace the model ({where}; {type(error).__name__}: "
                                    f"{error}), so the graph is not certified there") from None
            if not _same_graph(structure, retraced, axes):
                raise FrontendError(refusal + f"Dynamo traces the model to another graph ({where}): the graph computes "
                                    "the model there for these inputs only, a branch on the runtime extent")
            held = shape_guards.holding(sympy.And(*read(guards, resized).values()), point)
            floats.update(filter(shape_guards.floating, guards))
            return held

        guards = sorted({guard for p in inputs for guard in p.meta[DYNAMO_EXTENTS][1]}, key=lambda g: (len(g), g))
        try:
            formulas = read(guards, records)
            guards = [g for g in guards if shape_guards.holding(formulas[g], traced).free_symbols]   # the extents'
            floats = set(filter(shape_guards.floating, guards))
            whole = " and ".join(guards)
            covers = [sympy.And(*map(formulas.get, guards))]    # the traced graph is the model's wherever one of these holds
            for guard in guards:        # the simplest refusal first
                for conjunct in shape_guards.conjuncts(formulas[guard]):
                    for point in shape_guards.false_points(conjunct, traced, moves):
                        if not shape_guards.decided(sympy.Or(*covers), point) \
                                and (held := visit(point, f"its shape guard {guard!r}", guard)) is not None:
                            covers.append(held)
            for _ in range(RETRACES):
                covered = sympy.Or(*covers)
                points = [point for point in shape_guards.false_points(covered, traced, moves)
                          if any(point[s] > n for s, n in traced.items())
                          and tuple(sorted(point.items(), key=str)) not in bounded]      # past one: stated
                if not points:
                    if bounded or shape_guards.always(shape_guards.orthant(covered, traced)):
                        break
                    raise FrontendError(f"Dynamo's graph holds only under its shape guards {guards} and its re-traces', "
                                        "which the engine cannot solve over the runtime extents (no extent above the "
                                        f"traced ones falsifies {covered} and the verified core does not prove it there)")
                covers.extend(filter(None, (visit(point, "its shape guards and its re-traces'", whole)
                                            for point in points)))
            else:
                raise FrontendError(f"Dynamo's graph holds only under its shape guards and its re-traces' "
                                    f"({sympy.Or(*covers)}): still false above the traced extents after {RETRACES} "
                                    "rounds of re-traces, so the engine does not certify it there")
        except shape_guards.Unsolved as error:
            raise FrontendError(f"Dynamo's graph holds only under its shape guards {guards} and its re-traces', which "
                                f"the engine cannot solve over the runtime extents ({error})") from None
        if not set(guards) <= outside.keys() and not shape_guards.always(sympy.Or(*covers)):
            outside.setdefault(whole, []).append(f"Dynamo's graph is certified only where its or a same-graph "
                                                 f"re-trace's guards hold ({sympy.Or(*covers)})")
        for domain, reasons in outside.items():
            stated = Stated(f"extent domain {domain}", f"{'; '.join(reasons)}, where Dynamo's shape guard {domain!r} "
                            "is false: the traced graph, and the derivation, cover only the extents where it holds")
            if stated not in self.g.stated:
                self.g.stated.append(stated)
        if floats:
            stated = Stated(FLOAT_GUARDS.name, f"{FLOAT_GUARDS.statement}: {sorted(floats)}")
            if stated not in self.g.stated:
                self.g.stated.append(stated)

    def graph_is_model(self, k: int, inputs: list) -> bool | None:
        """Whether build k's graph computes its model's outputs on ``inputs`` (`_same_outputs`), both run in float64 as
        the graph check runs them: on copies made once (of the module itself, whose forward's reads there are not the
        traced graph's) under `_Float64`, with the same draws and their state restored; None where the model raises
        (outside its domain)."""
        if k not in self.float64:
            self.float64[k] = tuple(copy.deepcopy(m).double() for m in (self.raw_modules[k][""], self.gms[k]))
        inputs = [x.double() if isinstance(x, torch.Tensor) and x.is_floating_point() else x for x in inputs]
        states = generator_states()

        def outputs(run):
            restore_generators(states)
            with _state_restored(run), torch.no_grad(), _Float64():
                return torch.utils._pytree.tree_leaves(run(*inputs))
        model, graph = self.float64[k]
        try:
            expected = outputs(model)
        except Exception:     # noqa: BLE001 - the model does not run there
            restore_generators(states)
            return None
        try:
            computed = outputs(graph)
        except Exception:     # noqa: BLE001 - the graph does not run where the model does
            return False
        finally:
            restore_generators(states)
        return _same_outputs(expected, computed)

    def replays(self, read, outs, what: str, fixed: bool = False, shaped=()):
        """`extent_free`'s replays: for each build k and step (``extent``: "" for the recorded inputs, "batch" for their
        batch axes grown from n to 2n + 1 entries and then, if one has n >= 2, cut to n - 1, "position" for their
        position axes cut to n // 2 (2 for n = 1) and then grown to n + 1; only the first with ``fixed``), yields (k, (extent,
        `_replayed_equal`'s resize), the replayed values of fx nodes ``outs``, then those of ``shaped``). It replays
        the nodes whose values reach ``outs`` (`_certificate_inputs`); a tensor they read only the metadata of, and each
        of ``shaped`` (read for its sizes), is its record sized at the step (`stand_in`), or replayed where its traced
        value does not give every axis's extent. Refuses when a replay fails or draws a random number a node of
        ``read`` reads."""
        steps = [("", None, None, None), *(() if fixed else self.extent_steps())]
        for k, record in enumerate(self.records):
            bases = {nodes[k].name: name for name, nodes in self.groups.items()}
            nodes = [self.groups[m.name][k] for m in outs]
            given = [self.groups[m.name][k] for m in shaped]
            reads = {n.name for n in _ancestors([self.groups[m.name][k] for m in read], inputs=_certificate_inputs)}
            valued = _ancestors(nodes, through=lambda n: n not in given, inputs=_certificate_inputs)
            frontier = {*given, *(m for n in valued for m in n.all_input_nodes if m not in valued)}
            for extent, role, size, resize in steps:
                stand_ins = {m.name: x for m in frontier if (x := self.stand_in(k, m, role, size, bases)) is not None}
                replayed = valued | _ancestors([m for m in frontier if m.name not in stand_ins])
                stand_ins.update((m.name, self.stand_in(k, m, role, size, bases)) for m in replayed
                                 if m.op == "placeholder" and m.name not in stand_ins)
                drew = set()
                try:
                    values = _replay(self.gms[k], replayed, [*nodes, *given], record, stand_ins, drew)
                except Exception as error:     # noqa: BLE001 - torch's reason, named
                    raise FrontendError(f"{what}: {outs[0].name if outs else shaped[0].name} could not be replayed at "
                                        f"other batch and position extents ({type(error).__name__}: {error}), so it "
                                        "is not certified free of them") from None
                if drew & reads:
                    raise FrontendError(f"{what}: {outs[0].name} is computed from a random draw: one sample of it "
                                        "would be baked in as a constant")
                yield k, (extent, resize), values

    def stand_in(self, k: int, m, role: str | None, size, bases: Mapping):
        """Build k's record of tensor ``m`` (``bases``: build k's node names to the base build's) at a replay step: each
        axis of ``role`` resized by ``size`` (a model input: those its layout names; another: the batch axes of its
        traced value at the inputs' batch extent, and its position axes at their runtime extent expression evaluated
        at the inputs' resized extents; only batch and position axes are resized); None where the traced value does not
        give each axis's recorded extent (a position axis with no runtime lineage included) or another axis carries a
        runtime extent lineage."""
        x = self.records[k][m.name]
        if not isinstance(x, torch.Tensor):
            return None
        inputs = {p.name: q for p, q in zip(self.gms[0].graph.nodes, self.gms[k].graph.nodes) if p.op == "placeholder"}
        if m.op == "placeholder":
            base = next(name for name, node in inputs.items() if node is m)
            return _resized(x.detach().clone(), {j: size(x.shape[j]) for j, c in enumerate(self.layouts.get(base, ""))
                                                 if LAYOUT_ROLES.get(c) == role})
        value = self.values.get(bases.get(m.name))
        if not isinstance(value, Value) or len(value.axes) != x.dim():
            return None
        batch = {self.records[k][node.name].shape[j] for name, node in inputs.items()
                 for j, c in enumerate(self.layouts.get(name, "")) if LAYOUT_ROLES.get(c) == "batch"}

        def extent(expression, resized: bool) -> int:
            def leaf(e):
                if not (isinstance(e, tuple) and e[0] == "input"):
                    raise ValueError(e)
                name = self.traced.integer_inputs.get(e[1], e[1])
                n = self.records[k][inputs[name].name].shape[e[2]]
                return size(n) if resized and LAYOUT_ROLES.get(self.layouts[name][e[2]]) == role else n
            return count_value(expression, leaf)

        sizes = {}
        for j, axis in enumerate(value.axes):
            try:
                if axis.role not in ("batch", "pos") and lineage(axis.runtime_position) == RUNTIME:
                    return None
                if axis.role == "batch" and (axis.merged is not None or batch != {x.shape[j]}) \
                        or axis.role == "pos" and (axis.runtime_position is None
                                                   or extent(axis.runtime_position, False) != x.shape[j]):
                    return None
                if role is not None and axis.role == role:
                    sizes[j] = size(x.shape[j]) if role == "batch" else extent(axis.runtime_position, True)
            except (KeyError, ValueError, TypeError):      # a leaf other than a model input's axis
                return None
        return _resized(x.detach().clone(), sizes)

    def spatial_pad(self, n, x: Value) -> Value:
        """Constant padding of physical position axes (a zero pad of any other axis is the identity); amounts computed
        from runtime position extents are replayed at the runtime extents (`extent_expression`)."""
        modes = self.literal(n, 2, "mode", "constant")
        values = self.literal(n, 3, "value", None)
        if len(set(zip(modes, values))) != 1:
            raise FrontendError(f"{n.name}: padding literals differ between builds")
        mode, value = modes[0], values[0]
        if mode != "constant":
            raise FrontendError(f"{n.name}: F.pad supports only constant mode, not {mode!r}")
        amounts = node_argument(n, "pad", 1)
        literal = not isinstance(amounts, (tuple, list))         # one traced tuple
        if literal:
            traced = [tuple(pad) for pad in self.literal(n, 1, "pad")]
        else:
            builds = [tuple(node_argument(node, "pad", 1)) for node in self.groups[n.name]]
            traced = [tuple(record[amount.name] if isinstance(amount, fx.Node) else amount for amount in build)
                      for build, record in zip(builds, self.records)]
        if x.kind == "ids" and ops.ENCODINGS[x.encoding].from_ids:
            if len(set(traced)) != 1 or not literal and any(isinstance(amount, fx.Node) for amount in amounts):
                raise FrontendError(f"{n.name}: a pad of token ids by amounts computed from runtime extents or "
                                    "differing between builds reads a window that moves with them; only a fixed "
                                    "shift is modelled")
            return self.shift_ids(n, x, traced[0], value)
        rank = len(x.axes)
        if any(j < 2 * rank and x.axes[rank - 1 - j // 2].role == "feat" and amount
               for build in traced for j, amount in enumerate(build)):
            return self.feature_pad(n, x, traced, value)
        if literal:
            if len(set(traced)) != 1:
                raise FrontendError(f"{n.name}: padding literals differ between builds")
            return self.pad_positions(n, x, traced, traced[0], value)
        if any(len(build) != len(amounts) or any(not isinstance(amount, fx.Node) and other != amount
                                                 for amount, other in zip(amounts, build)) for build in builds):
            raise FrontendError(f"{n.name}: padding literals differ between builds")
        expressions = tuple(self.extent_expression(n, amount, "padding") for amount in amounts)
        return self.pad_positions(n, x, traced, expressions, value)

    def feature_pad(self, n, x: Value, pads: list[tuple], value) -> Value:
        """F.pad of the trailing feature axis by zeros, a fixed fraction c of it in every build (e.g. ``(0,
        x.shape[-1])``): the concatenation with a zero block of c times its features (`concat`, `zero`)."""
        k = len(x.axes) - 1
        if value not in (None, 0):
            raise FrontendError(f"{n.name}: F.pad of a feature axis by the nonzero value {value} appends constant "
                                "features, which no rule models; only zero features are")
        roles = [axis.role for axis in x.axes]
        if any(amount for build in pads for amount in build[2:]) or "feat" not in roles \
                or set(roles[roles.index("feat"):]) != {"feat"} or x.physical_axes not in (None, roles):
            raise FrontendError(f"{n.name}: F.pad of features is modelled on the trailing, executed-last feature "
                                "axis only, every other axis unpadded")
        sizes = self.sizes(n.args[0], k)
        parts, executor_axis = [], len(self.feat_dims(x.axes)) - 1
        for side in (0, 1):
            fractions = {Fraction(build[side], size) for build, size in zip(pads, sizes)}
            if len(fractions) != 1:
                raise FrontendError(f"{n.name}: F.pad of a feature axis by {[build[side] for build in pads]} while it "
                                    f"has {sizes} features: a pad that is not a fixed fraction of the axis makes an "
                                    "extent (width + pad) that is no power law; pad a fixed fraction of the width")
            c = fractions.pop()
            if c < 0:
                raise FrontendError(f"{n.name}: F.pad cropping a feature axis is not modelled")
            zeros = [self.g.zero(x.tensor, f"{n.name}_zeros{side}_{j}") for j in range(math.floor(c))]
            if c % 1:
                part = self.g.zero(x.tensor, f"{n.name}_zeros{side}_rest")
                kept = self.dim(*(int(size * (c % 1)) for size in sizes))
                dims = self.feat_dims(x.axes)[:-1] + (kept,)
                zeros.append(self.g.slice(part, dims, f"{n.name}_zeros{side}", {executor_axis: (Fraction(0), c % 1)}))
            parts.append(zeros)
        axes = x.axes[:k] + [Axis("feat", self.dim(*self.sizes(n, k)))]
        output = self.g.concat(parts[0] + [x.tensor] + parts[1], self.feat_dims(axes), n.name)
        return replace(x, tensor=output, axes=axes)

    def pad_positions(self, n, x: Value, pads: list[tuple], expressions: tuple, value) -> Value:
        """F.pad of ``x`` by ``pads`` (each build's amounts; ``expressions``: as the executor computes each amount)."""
        pad = pads[0]
        if len(pad) % 2 or len(pad) > 2 * len(x.axes):
            raise FrontendError(f"{n.name}: invalid padding tuple {pad!r}")
        if any(type(amount) is not int for build in pads for amount in build):
            raise FrontendError(f"{n.name}: F.pad requires integer padding")
        if value not in (None, 0) and expressions != pad:
            raise FrontendError(f"{n.name}: padding by amounts computed from runtime extents with a nonzero value "
                                "(whether a constant is inserted would depend on the runtime extents)")
        rank = len(x.axes)
        padded = range(rank - len(pad) // 2, rank)

        def at(k, amounts):
            return amounts[2 * (rank - 1 - k):2 * (rank - k)]
        amounts = {k: at(k, pad) for k in padded}
        replayed = {k: at(k, expressions) for k in padded}
        if any(x.axes[k].role == "batch" and amount != (0, 0) for k, amount in replayed.items()):
            raise FrontendError(f"{n.name}: F.pad of the batch axis is not modelled")
        # zero pads of other axes, and of a position axis by zero amounts, are the identity
        affected = [k for k in amounts if x.axes[k].role == "pos" and replayed[k] != (0, 0)]
        if not affected:
            return x
        if any(size <= 0 for shape in self.shapes(n) for size in shape[-len(amounts):]):
            raise FrontendError(f"{n.name}: F.pad requires positive output spatial extents in every build")
        for k in affected:
            if any(shape[k] + min(at(k, build)[0], 0) + min(at(k, build)[1], 0) <= 0
                   for shape, build in zip(self.shapes(n.args[0]), pads)):
                raise FrontendError(
                    f"{n.name}: F.pad cropping removes every source entry on spatial axis {k} in a build")
            if x.axes[k].runtime_position is None and replayed[k] != amounts[k]:
                raise FrontendError(f"{n.name}: padding position axis {k} by amounts computed from runtime extents, "
                                    "but the axis has no runtime extent, so its padded extent would be frozen at the "
                                    "traced one")
        if x.physical_axes is None:
            x = self.materialize_layout(n, x, n.args[0], force=True, suffix="_source")
        axes = list(x.axes)
        for k in affected:
            source, (before, after) = axes[k].runtime_position, replayed[k]
            extent = None if source is None else ("add", source, before + after) \
                if (before, after) == amounts[k] else padded_extent(source, before, after)
            axes[k] = Axis("pos", runtime_position=extent)
        output = self.g.spatial_transform(x.tensor, n.name, ("pad", expressions, value),
                                          input_shape=self.position_shape(n.args[0], x.axes),
                                          input_sizes=self.shapes(n.args[0])[0])
        output.producer.attrs.update(physical_shape=tuple(self.physical_shape(n, axes)),
                                     source_batch_axis=x.physical_axes.index("batch"))
        return Value(output, axes, physical_axes=list(x.physical_axes))

    def spatial_interpolate(self, n, x: Value) -> Value:
        """Nearest-neighbour interpolation by a fixed integer factor on every spatial axis."""
        sizes = self.literal(n, 1, "size", None)
        scales = self.literal(n, 2, "scale_factor", None)
        modes = self.literal(n, 3, "mode", "nearest")
        aligns = self.literal(n, 4, "align_corners", None)
        recomputes = self.literal(n, 5, "recompute_scale_factor", None)
        antialiases = self.literal(n, 6, "antialias", False)
        options = list(zip(sizes, scales, modes, aligns, recomputes, antialiases))
        if any(option != options[0] for option in options[1:]):
            raise FrontendError(f"{n.name}: interpolation literals differ between builds")
        size, scale, mode, align, recompute, antialias = options[0]
        if size is not None:
            raise FrontendError(f"{n.name}: F.interpolate requires a fixed integer scale_factor, not size")
        if mode != "nearest" or align is not None or recompute not in (None, False) or antialias:
            raise FrontendError(f"{n.name}: F.interpolate supports only nearest mode with default options")
        roles = [axis.role for axis in x.axes]
        if roles[:2] != ["batch", "feat"] or any(role != "pos" for role in roles[2:]):
            raise FrontendError(f"{n.name}: F.interpolate requires (batch, feature, spatial...) layout")
        factors = tuple(scale) if isinstance(scale, (tuple, list)) else (scale,) * (len(x.axes) - 2)
        if len(factors) != len(x.axes) - 2 or any(type(factor) not in (int, float) or factor <= 0
                                                  or not float(factor).is_integer() for factor in factors):
            raise FrontendError(f"{n.name}: F.interpolate scale_factor must be a fixed positive integer per spatial axis")
        factors = tuple(int(factor) for factor in factors)       # 2.0 scales exactly as 2
        if x.physical_axes is None:
            x = self.materialize_layout(n, x, n.args[0], force=True, suffix="_source")
        axes = list(x.axes)
        for k, factor in enumerate(factors, 2):
            source = axes[k].runtime_position
            axes[k] = Axis("pos", runtime_position=None if source is None else ("mul", source, factor))
        input_shape = tuple("batch" if axis.role == "batch" else
                            self.dim(*self.sizes(n.args[0], k)).size if axis.role == "pos" else
                            self.dim(*self.sizes(n.args[0], k)) for k, axis in enumerate(x.axes))
        output = self.g.spatial_transform(x.tensor, n.name, ("interpolate", factors), input_shape=input_shape,
                                          input_sizes=self.shapes(n.args[0])[0])
        output.producer.attrs.update(physical_shape=tuple(self.physical_shape(n, axes)),
                                     source_batch_axis=x.physical_axes.index("batch"))
        return Value(output, axes, physical_axes=list(x.physical_axes))

    def roll(self, n, x: Value) -> Value:
        """torch.roll: a fixed cyclic permutation of entries along position or feature axes."""
        options = list(zip(self.literal(n, 1, "shifts"), self.literal(n, 2, "dims", None)))
        if any(option != options[0] for option in options[1:]):
            raise FrontendError(f"{n.name}: roll shifts or dims differ between builds")
        shifts, dims = (value if value is None or isinstance(value, (tuple, list)) else (value,)
                        for value in options[0])
        if dims is None:
            raise FrontendError(f"{n.name}: roll without dims rolls the flattened tensor across its axes; pass dims")
        shifts, dims = tuple(shifts), tuple(dims)
        if len(shifts) != len(dims) or not all(isinstance(v, int) for v in shifts + dims):
            raise FrontendError(f"{n.name}: roll needs one integer shift per rolled dim")
        dims = tuple(self.along(n, x, dim, "roll") for dim in dims)
        if x.kind == "ids" and ops.ENCODINGS[x.encoding].from_ids:
            source, rolls = x.rolled or (n.args[0].name, ())
            return replace(x, rolled=(source, rolls + ((shifts, dims),)))       # executed on the lookup's rows
        if x.kind != "float":
            raise FrontendError(f"{n.name}: roll of a {x.kind} value ({x.encoding} encoding for ids) is not "
                                "supported")
        return self.rolled_entries(n, n.args[0], x, shifts, dims, n.name)

    def rolled_entries(self, n, source, x: Value, shifts: tuple, dims: tuple, name: str) -> Value:
        """``x`` (the value of FX node ``source``) rolled by ``shifts`` along its axes ``dims``."""
        if x.physical_axes is None:
            x = self.materialize_layout(n, x, source, force=True, suffix="_source")
        if "batch" not in x.physical_axes:
            raise FrontendError(f"{n.name}: a roll of a value with no batch axis (axes {x.physical_axes}) is not "
                                "supported")
        input_shape = tuple(self.physical_shape(source, x.axes))
        output = self.g.spatial_transform(x.tensor, name, ("roll", shifts, dims), input_shape=input_shape,
                                          input_sizes=self.shapes(source)[0])
        output.producer.attrs.update(physical_shape=input_shape, source_batch_axis=x.physical_axes.index("batch"))
        return replace(x, tensor=output)

    def rolled_lookup(self, n, value, rolled: tuple[str, tuple]):
        """``n`` read rolled ids: as their lookup (of the unrolled ids, `ids_source`), its rows rolled; any other
        reader is refused, since a roll executed only on lookups would leave it reading the unrolled ids."""
        source, rolls = rolled
        if op_key(n) == "roll" or not isinstance(value, Value):
            return value                # a further roll (composed), or a shape read
        lookup = value.tensor.producer if value.kind == "float" and value.tensor is not None else None
        ids = lookup.inputs[0].name if lookup is not None and lookup.inputs else None
        if self.traced.integer_inputs.get(ids) != source:
            raise FrontendError(f"{n.name}: rolled token ids are read only by an embedding lookup (its rows rolled), "
                                f"not by {op_key(n) or n.target}")
        for k, (shifts, dims) in enumerate(rolls):
            value = self.rolled_entries(n, n, value, shifts, dims, f"{n.name}_roll{k}")
        return value

    @staticmethod
    def ids_source(node, ids: Value) -> str:
        """The FX node a lookup of ``ids`` (the value of ``node``) reads: the unrolled ids for rolled ones."""
        return ids.rolled[0] if ids.rolled else node.name

    def operand_window(self, nodes) -> frozenset[tuple[str, int]]:
        """The token positions values of ``nodes`` read: token ids' windows (`window_of`), feature maps' own."""
        values = [(node, self.values.get(node.name)) for node in nodes if isinstance(node, fx.Node)]
        return frozenset().union(*(self.window_of(node, v) if v.kind == "ids" else v.window or frozenset()
                                   for node, v in values if isinstance(v, Value) and v.kind in ("ids", "feature_map")
                                   and (v.kind == "feature_map" or ops.ENCODINGS[v.encoding].from_ids)))

    @staticmethod
    def window_of(node, ids: Value) -> frozenset[tuple[str, int]]:
        """`Value.window` of ``ids`` (the value of ``node``), token ids' own as reading themselves."""
        return frozenset({(node.name, 0)}) if ids.window is None else ids.window

    @staticmethod
    def position_axis_of(n, ids: Value) -> int:
        """The one position axis along which ``ids`` are shifted or sliced."""
        positions = [k for k, axis in enumerate(ids.axes) if axis.role == "pos"]
        if len(positions) != 1:
            raise FrontendError(f"{n.name}: a shift or slice of token ids with {len(positions)} position axes; one "
                                "sequence axis is modelled")
        return positions[0]

    def window_ids(self, n, operands: list) -> Value:
        """Integer arithmetic of token ids and fixed integers (e.g. an n-gram's hash): ids reading the union of the
        operands' windows. A fixed table must not vary along the batch or position axes: ids depending on the example
        or on the absolute position are not a function of a window of tokens."""
        ids = [node for node in operands if self.val(node).kind == "ids"]
        values = [self.val(node) for node in ids]
        if any(not ops.ENCODINGS[v.encoding].from_ids or v.encoding != values[0].encoding for v in values):
            raise FrontendError(f"{n.name}: integer arithmetic of token ids with position indices: ids depending on "
                                "the absolute position are not a function of a window of tokens")
        if any(self.shapes(node) != self.shapes(n) for node in ids):
            raise FrontendError(f"{n.name}: integer arithmetic broadcasts token ids to a new shape; ids computed from "
                                "a window of tokens keep one id per position")
        for node in operands:
            value = self.val(node)
            if value.kind == "ids":
                continue
            if value.kind != "const" or value.selection is not None:
                raise FrontendError(f"{n.name}: integer arithmetic of token ids with a {value.kind} value; only "
                                    "fixed integers and token ids combine into ids")
            # the output has the ids' shape, so a table entry other than a broadcast one varies along their axes
            if any(size != 1 for shape in self.shapes(node) for size in shape):
                raise FrontendError(f"{n.name}: integer arithmetic of token ids with a fixed table varying along "
                                    "the batch or positions; only a fixed integer combines with every id")
        window = frozenset().union(*(self.window_of(node, value) for node, value in zip(ids, values)))
        return replace(values[0], window=window)

    def shift_ids(self, n, ids: Value, pad: tuple, value) -> Value:
        """F.pad of token ids by fixed amounts along their position axis: entry i reads what entry i - before did."""
        k = self.position_axis_of(n, ids)
        rank = len(ids.axes)
        if len(pad) % 2 or len(pad) > 2 * rank or value is not None and not isinstance(value, int):
            raise FrontendError(f"{n.name}: a pad of token ids needs an integer pad value and pairs of amounts")
        amounts = {rank - 1 - j: tuple(pad[2 * j:2 * j + 2]) for j in range(len(pad) // 2)}
        if any(amount != (0, 0) for axis, amount in amounts.items() if axis != k):
            raise FrontendError(f"{n.name}: a pad of token ids along an axis other than their positions")
        before = amounts.get(k, (0, 0))[0]
        return replace(ids, window=frozenset((source, d + before) for source, d in self.window_of(n.args[0], ids)))

    def slice_ids(self, n, ids: Value) -> Value:
        """A slice of window ids (`Value.window`) along their position axis: entry i reads what entry i + start did.
        Its start must be a fixed offset from the sequence's start and its stop from its end (literals, a start
        nonnegative, a stop negative or open): the ids then keep the tokens' extent up to a constant at every length."""
        k = self.position_axis_of(n, ids)
        if len(set(self.literal(n, 1))) != 1 or self.depends_on_runtime_extent(n.args[1], batch=True):
            raise FrontendError(f"{n.name}: a slice of window ids by bounds computed from runtime extents or "
                                "differing between builds; only fixed offsets from the sequence's ends are modelled")
        items = _index_items(n.args[1], len(ids.axes))
        if len(items) > len(ids.axes) or any(item != slice(None) for axis, item in enumerate(items) if axis != k):
            raise FrontendError(f"{n.name}: window ids are sliced along their position axis only")
        item = items[k] if k < len(items) else slice(None)
        if not (isinstance(item, slice) and item.step in (None, 1) and isinstance(item.start or 0, int)
                and (item.start or 0) >= 0 and (item.stop is None or isinstance(item.stop, int) and item.stop < 0)):
            raise FrontendError(f"{n.name}: a slice of window ids other than [start:stop] with a nonnegative start and "
                                "a negative or open stop reads positions that move with the sequence extent")
        return replace(ids, window=frozenset((source, d - (item.start or 0)) for source, d in ids.window))

    def window_lookup(self, n, ids: Value, node, encoded: Tensor, rows: tuple[int, ...]) -> None:
        """Note the lookup ``encoded`` (a table of ``rows`` rows in each build) at ids ``ids``, the value of ``node``:
        token ids, or computed ids (`Value.window`) reading one id per token position (each source's extents), whose
        rows `reach_rows` reads once every lookup is traced."""
        if ids.window is None:
            if not ids.rolled:
                self.token_tables.setdefault(_token_root(node).name, []).append((rows, encoded.dims[0]))
            return
        if any([tuple(r[source].shape) for r in self.records] != self.shapes(node) for source, _ in ids.window):
            raise FrontendError(f"{n.name}: a lookup of ids computed from a window of tokens reads one id per token "
                                "position; these ids' extents differ from the tokens'")
        self.computed_lookups.append((n.name, node.name, ids.window, encoded, rows))

    def token_domain(self, source: str) -> tuple[tuple[int, ...], Dim] | None:
        """The token ids ``source`` holds, through id-preserving ops (`_keeps_entries`): below the rows of the least
        table reading them directly in every build (its rows, its dim); None where no table reads them."""
        tables = self.token_tables.get(_token_root(self.by_name[0][source]).name, [])
        sizes = [rows for rows, _ in tables]
        least = [(rows, dim) for rows, dim in tables if all(r <= min(o) for r, *o in zip(rows, *sizes))]
        return least[0] if least else None

    def reach_rows(self) -> None:
        """The rows each lookup of computed ids reaches (`WINDOW_IDS`). A map of one position's id and fixed scalars,
        its tokens below a table reading them directly, is replayed per build on every token id: its distinct values
        are the rows (`graph.IdMap`), one value at every build refused, as are rows outside the table. Other ids rest
        on `SPREAD_IDS`, refused where a map of the tokens alone visibly reaches rows growing slower than its table."""
        for name, node, window, encoded, rows in self.computed_lookups:
            self.current_node = name
            domains = [self.token_domain(source) for source, _ in window]
            source, offsets = next(iter(window))[0], sorted(d for _, d in window)
            maps = None if None in domains or len({s for s, _ in window}) > 1 else self.id_maps(node, source)
            if maps is None or len(window) > 1:
                if maps is not None:
                    span = max(offsets[-1], 0) - min(offsets[0], 0) + 1
                    enumerable = max(domains[0][0]) ** span * span <= 2 ** 24
                    reach = ([len(r) for r in self.reached(maps, source, domains[0][0], offsets)] if enumerable else
                             [domain ** len(window) for domain in domains[0][0]])     # D^k: an upper bound
                    if not self.grows_as(reach, rows, bound=not enumerable):
                        raise FrontendError(f"{name}: ids of {len(window)} positions reach {reach} rows, growing "
                                            f"slower than the table's {list(rows)}: their spread does not hold")
                self.state(SPREAD_IDS, WINDOW_IDS)
                continue
            reached = self.reached(maps, source, domains[0][0])
            if all(len(f) == 1 for f in reached):
                raise FrontendError(f"{name}: ids computed from token ids take one value: a lookup at a fixed index, "
                                    "a fixed-index table read rather than a token lookup")
            if any(f[0] < 0 or f[-1] >= size for f, size in zip(reached, rows)):
                raise FrontendError(f"{name}: ids computed from the token ids below {list(domains[0][0])} reach rows "
                                    f"outside the table's {list(rows)}")
            keys = list(zip(domains[0][0], rows))            # a key two builds' differing maps share is none's
            keyed = ((None, maps[0]),) if all(_same_map(m, maps[0]) for m in maps) else tuple(
                (key, m) for key, m in zip(keys, maps) if all(_same_map(m, o) for k, o in zip(keys, maps) if k == key))
            first = self.time_first(source)
            encoded.ids = IdMap(domains[0][1], *self.exact_count([len(f) for f in reached]), len(reached[0]),
                                self.records[0][source].shape[0 if first else 1], first,
                                self.records[0][source].dtype, tuple(keys), keyed)
            self.state(WINDOW_IDS)

    def state(self, *premises: Stated) -> None:
        self.g.stated.extend(p for p in premises if p not in self.g.stated)

    def grows_as(self, counts, rows, bound: bool = False) -> bool:
        """Whether ``counts`` grow as the table's ``rows`` (Theta(table); an upper ``bound``: at least as fast along every
        axis): both exact laws `count_law` at every build, probes and targets, with equal growth."""
        grow, table = self.count_law(counts), self.count_law(rows)
        if grow is None or table is None:
            return False
        axes = {a for a, _ in (*grow[0].powers, *table[0].powers)}
        return all(grow[0].get(a) >= table[0].get(a) if bound else grow[0].get(a) == table[0].get(a) for a in axes)

    def exact_count(self, counts: list[int]) -> tuple[Mono, int]:
        """`count_law`, refused where none holds."""
        if (law := self.count_law(counts)) is None:
            raise FrontendError(f"{self.current_node}: reached row counts {counts} are no b + a N^e exact at every "
                                "traced build")
        return law

    def count_law(self, counts: list[int]) -> tuple[Mono, int] | None:
        """(the growth of the whole count, b) of integer ``counts`` (one per build) of the law b + a prod (x / x0)^e
        with b an integer, exact in rational arithmetic at every traced build (probes and targets) at its actual sizes;
        a term decaying above b > 0 is Theta(1), anything else None. An offset b != 0 is searched with |e| <= 4. True at
        the traced builds only."""
        points = [*self.probe_points, *(point for _, point in self.targets)]
        axes = list(self.axes)        # a target's point names its stack axes too, which no probe varies
        ratios = [{axis: Fraction(point[axis]) / Fraction(points[0][axis]) for axis in axes} for point in points]

        def exponent(k, b):
            """The exponent along axis ``k`` taking its pair from c0 - b to c1 - b; 0 along a stationary axis."""
            r, change = ratios[1 + k][axes[k]], Fraction(counts[1 + k] - b, counts[0] - b)
            if r == 1 or change == 1:
                return Fraction(0)
            if change <= 0:
                return None
            e = Fraction(_log(change) / _log(r)).limit_denominator(EXPONENT_DENOMINATOR)    # a candidate, checked exactly
            return e if _power(r, e) == change else None
        offsets = {0}
        for k, axis in enumerate(axes):             # b from an axis's base, pair and third: a (s - 1) = c1 - c0
            third = self.third_builds[axis]
            for e in _RATIONALS if ratios[third][axis] != ratios[1 + k][axis] else ():
                s1, s2 = _power(ratios[1 + k][axis], e), _power(ratios[third][axis], e)
                if s1 is not None and s2 is not None and s1 != 1:
                    a = Fraction(counts[1 + k] - counts[0]) / (s1 - 1)
                    if counts[0] - a + a * s2 == counts[third] and (counts[0] - a).denominator == 1:
                        offsets.add(int(counts[0] - a))
        for b in sorted(offsets, key=abs):
            if counts[0] - b <= 0:
                continue
            exps = [exponent(k, b) for k in range(len(axes))]
            if None in exps or any(e < 0 for e in exps) and b <= 0:
                continue                                    # no exact law, or a count decaying to nothing
            powers = [_monomial([(r[a], e) for a, e in zip(axes, exps)]) for r in ratios]
            if all(p is not None and b + (counts[0] - b) * p == c for p, c in zip(powers, counts)):
                return Mono.from_dict({a: e for a, e in zip(axes, exps) if e > 0}), b
        return None

    def id_maps(self, node: str, source: str) -> list[fx.GraphModule] | None:
        """Per build, the map from ``source`` to ``node`` (`_extracted`); None where ``source`` has axes other than a
        batch and a position, or ``node`` reads a value other than ``source``, its shape and fixed scalars (one entry,
        any shape), or a fresh draw or a module."""
        if sorted(axis.role for axis in self.values[source].axes) != ["batch", "pos"]:
            return None
        maps = []
        for k in range(len(self.records)):
            graph, record = self.by_name[k], self.records[k]
            dependent, pending = {source}, [graph[source]]
            while pending:
                for user in pending.pop().users:
                    if user.name not in dependent and not size_read(user):      # a shape read: a leaf
                        dependent.add(user.name)
                        pending.append(user)
            used, leaves, pending = set(), {}, [graph[node]]
            while pending:
                m = pending.pop()
                if m.name in used or m.name in leaves or m.name == source:
                    continue
                if m.name in dependent:
                    if op_key(m) in RANDOM_DRAWS or m.op == "call_module":
                        return None                         # a fresh draw or a module: not a map of the id
                    used.add(m.name)
                    pending.extend(m.all_input_nodes)
                    continue
                fixed, value = record[m.name], self.values.get(m.name)
                if isinstance(fixed, torch.Tensor) and (not isinstance(value, Value) or value.kind != "const"
                                                        or fixed.numel() != 1):
                    return None                             # not a map of one position's id and fixed scalars
                leaves[m.name] = fixed
            maps.append(_extracted(self.gms[k].graph, node, source, used, leaves))
        return maps

    def reached(self, maps: list, source: str, domain: tuple[int, ...], offsets=None) -> list[tuple[int, ...]]:
        """Per build, the sorted distinct values of its map over every token id below ``domain`` (`token_grid`): each id
        at every position of the source's traced length, or for ids reading the tokens ``offsets`` back, every tuple
        over their span, at the position reading them all."""
        found, first = [], self.time_first(source)
        for m, size, record in zip(maps, domain, self.records):
            low, high = (0, 0) if offsets is None else (min(offsets[0], 0), max(offsets[-1], 0))
            values = set()
            for tokens in ops.token_grid(size, record[source].shape[0 if first else 1], record[source].dtype,
                                         high - low + 1 if offsets else 0, first):
                try:
                    out = ops.replayed(m, tokens, first)
                except Exception as exc:
                    raise FrontendError(f"{self.current_node}: the map from token ids {source} to the looked-up ids "
                                        f"does not run on the token range: {exc}") from exc
                values.update((out if offsets is None else out[:, high]).unique().tolist())
            found.append(tuple(sorted(values)))
        return found

    def time_first(self, source: str) -> bool:
        """Whether token ids ``source`` (batch and position axes) hold their positions first."""
        return [axis.role for axis in self.values[source].axes] == ["pos", "batch"]

    @staticmethod
    def along(n, x: Value, dim: int, what: str) -> int:
        """Torch dim ``dim`` of ``x`` (normalised) as an axis ``what`` permutes or scans entries along: a position or
        feature axis of its own."""
        dim %= len(x.axes)
        axis = x.axes[dim]
        if axis.role == "batch" or axis.merged or axis.keys:
            reason = ("the batch axis, mixing examples, is not modelled" if axis.role == "batch" else
                      "an axis holding several flattened axes is not supported: the executor's layout has no single "
                      "physical axis to scan or permute along" if axis.merged else
                      "the key axis of pairwise scores is not modelled")
            raise FrontendError(f"{n.name}: {what} along {reason}")
        return dim

    def scan(self, n, x: Value, fn: str) -> Value:
        """torch.cumsum / cumprod: a causal prefix sum or product along one position or feature axis."""
        what = "cum" + fn
        options = list(zip(self.literal(n, 1, "dim"), self.literal(n, None, "dtype")))
        if any(option != options[0] for option in options[1:]):
            raise FrontendError(f"{n.name}: {what} dim or dtype differs between builds")
        dim, dtype = options[0]
        if dtype is not None and dtype != self.records[0][n.args[0].name].dtype:
            raise FrontendError(f"{n.name}: {what} dtype must equal the input dtype")
        if x.kind != "float":
            raise FrontendError(f"{n.name}: {what} of a {x.kind} value is not supported")
        dim = self.along(n, x, dim, what)
        x = self.traced_layout(n, x, n.args[0], what)
        try:
            output = self.g.scan(x.tensor, n.name, fn, dim)
        except (ValueError, DerivationError) as exc:
            raise FrontendError(str(exc)) from exc
        return replace(x, tensor=output)

    def refuse_ids_as_data(self, n, *values) -> None:
        """Ids (token ids, position numbers, also once cast to float) have no activation to combine with."""
        if any(isinstance(v, Value) and v.kind == "ids" for v in values):
            raise FrontendError(f"{n.name}: ids (token ids or position numbers, also cast to float) used as data by "
                                f"{op_key(n)}; embed them (nn.Embedding, a table) or build a fixed table of them")

    def add(self, n, args) -> Value:
        self.positional_operands(n)
        if all(node.kwargs.get("alpha", 1) == 1 for node in self.groups[n.name]):
            return self.addition(n, *args)
        return self.combination(n, args, 1)

    def subtract(self, n, args) -> Value:
        self.positional_operands(n)
        return self.combination(n, args, -1)

    @staticmethod
    def positional_operands(n) -> None:
        if n.kwargs.keys() - {"alpha"} or len(n.args) != 2:
            raise FrontendError(f"{n.name}: the operands of {op_key(n)} are read passed positionally")

    def combination(self, n, args, sign: int) -> Value:
        """a + sign * alpha * b (``torch.add`` / ``-`` / ``torch.sub`` / ``.sub`` / ``torch.rsub`` with ``alpha``) as
        the `addition` a + c b, or c * (a / c + b) when `addition` reads b from its node (a fixed table, a parameter,
        a score table). Lowered here, not rewritten in FX, so validation's trace of the module has the same nodes. Ids
        shifted by a number stay ids."""
        alphas = {node.kwargs.get("alpha", 1) for node in self.groups[n.name]}
        alpha = alphas.pop()
        if alphas or not isinstance(alpha, numbers.Real) or isinstance(alpha, bool) or alpha == 0:
            raise FrontendError(f"{n.name}: alpha must be one nonzero python number in every build")
        coefficient = sign * alpha
        k = 0 if op_key(n) == "rsub" else 1                 # the scaled operand's argument position
        a, b = args[1 - k], args[k]
        output = self.records[0][n.name]
        if not (isinstance(output, torch.Tensor) and output.is_floating_point()):
            if isinstance(a, Value) and a.kind == "ids" and not isinstance(b, Value):
                return a                    # shifted ids stay ids (`add_constant`)
            raise FrontendError(f"{n.name}: an integer {op_key(n)} other than ids shifted by a number is not supported")
        if not isinstance(b, Value):
            return self.add_constant(n, a, tuple(coefficient * c for c in self.literal(n, k)))
        self.refuse_ids_as_data(n, a, b)
        operands = list(args)
        if b.kind in ("const", "param", "gathered"):
            operands[1 - k] = self.scaled(n, a, 1 / coefficient, "_minuend")
            return self.scaled(n, self.addition(n, *operands), coefficient, "_combined")
        operands[k] = self.scaled(n, b, coefficient, "_scaled")
        if role := operand_role(n, k, usable_roles(n)[0]):          # measured on the combination's reference path
            self.traced.internal_nodes[operands[k].tensor.name] = (n.name, role)
        return self.addition(n, *operands)

    def scaled(self, n, x: Value, factor: float, suffix: str) -> Value:
        """``factor * x`` for a python number ``factor``."""
        return replace(x, tensor=self.g.scale(x.tensor, Mono(), n.name + suffix, base_factor=factor))

    def addition(self, n, a, b) -> Value:
        for k, x, c in ((1, a, b), (0, b, a)):          # k: the constant's argument position
            if isinstance(x, Value) and isinstance(c, Value) and c.kind == "gathered":
                return self.add_score_bias(n, x, n.args[1 - k], c)
            if isinstance(x, Value) and not isinstance(c, Value):
                return self.add_constant(n, x, self.literal(n, k))
            if isinstance(x, Value) and x.kind != "const" and isinstance(c, Value) and c.kind == "const":
                return self.add_table(n, x, n.args[1 - k], n.args[k])
            if isinstance(x, Value) and x.kind == "float" and isinstance(c, Value) and c.kind == "param":
                return self.add_param(n, x, c, n.args[k])
        self.refuse_ids_as_data(n, a, b)
        prefix = self.current_stack
        if prefix is not None and n.name in self.carried[prefix]:
            for skip, branch in ((a, b), (b, a)):
                if self.is_stream(skip, prefix) and not self.is_stream(branch, prefix):
                    return replace(skip, tensor=self.g.residual(skip.tensor, branch.tensor, n.name, scale=ONE))
        a, b = self.materialize_virtual_broadcast(n, a, b)
        if self.feat_dims(a.axes) != self.feat_dims(b.axes):     # size-1 axes broadcast as copies (an outer sum)
            a, b = (self.broadcast(n, a, n.args[0], "_operand0", against=b),
                    self.broadcast(n, b, n.args[1], "_operand1", against=a))
        if self.feat_dims(a.axes) != self.feat_dims(b.axes):
            raise FrontendError(f"{n.name}: adding tensors with different features")
        return replace(a, tensor=self.g.add(a.tensor, b.tensor, n.name), axes=self.broadcast_result(n, a, b))

    def broadcast_result(self, n, a: Value, b: Value) -> list[Axis]:
        """The axes of an elementwise ``n`` of ``a`` and ``b`` (its first two arguments), aligned from the right: at
        each, the operand's torch does not broadcast there (its extent's lineage), else the longer's."""
        (longer, i), (shorter, j) = sorted(((a, 0), (b, 1)), key=lambda vi: -len(vi[0].axes))
        axes, out = list(longer.axes), self.shapes(n)
        shapes = [self.shapes(n.args[k]) for k in (i, j)]
        if not out or any(len(s) != len(x.axes) for x, records in zip((longer, shorter), shapes) for s in records):
            return axes             # no records (or metadata-only axes): which operand broadcasts is unknown
        for k in range(1, len(shorter.axes) + 1):
            if all(s[-k] == 1 != o[-k] for s, o in zip(shapes[0], out)) and all(
                    s[-k] == o[-k] for s, o in zip(shapes[1], out)):
                axes[-k] = shorter.axes[-k]
        return axes

    def materialize_virtual_broadcast(self, n, a: Value, b: Value) -> tuple[Value, Value]:
        """Expose differently aligned metadata-only axes before torch broadcasts two graph tensors."""
        sources = n.args[:2]
        shapes = [self.shapes(source) for source in sources]
        batches = {len(value.axes) - k for value in (a, b) for k, axis in enumerate(value.axes) if axis.role == "batch"}
        if len(batches) > 1:            # by role, however the size-1 axes were spelled
            raise FrontendError(f"{n.name}: the operands' batch axes do not align (the broadcast pairs one's samples "
                                "with another axis of the other)")
        if any(len(left) != len(right) for left, right in zip(*shapes)):
            shorter, longer = sorted((a, b), key=lambda value: len(value.axes))
            if (all(axis.role != "batch" for axis in shorter.axes)
                    and shorter.axes == longer.axes[-len(shorter.axes):]):
                return a, b
            raise FrontendError(f"{n.name}: unequal-rank virtual broadcasts are not supported")
        values = [a, b]
        layouts = [value.physical_axes if value.physical_axes is not None else
                   ["batch", "pos"] + ["feat"] * len(value.tensor.dims) for value in values]
        native_layouts = [[axis.role for axis in value.axes] for value in values]
        if layouts[0] != layouts[1] or native_layouts[0] != native_layouts[1]:
            for k, value in enumerate(values):
                if value.physical_axes is None or len(layouts[k]) != len(value.axes):   # or an axis not yet stored
                    values[k] = self.materialize_layout(n, value, sources[k], force=True, suffix=f"_operand{k}")
            a, b = values
        if shapes[0] == shapes[1]:
            return a, b
        values = [a, b]
        for k, value in enumerate(values):
            other = values[1 - k]
            if value.physical_axes is None and self.feat_dims(value.axes) == self.feat_dims(other.axes):
                values[k] = self.materialize_layout(n, value, sources[k], force=True, suffix=f"_operand{k}")
        return values[0], values[1]

    def param_variation(self, n, p: Value, p_node, like: Value) -> list[tuple[Axis, bool]]:
        """The axes of ``like`` a directly used parameter is aligned with (from the right, as torch broadcasts),
        each with whether the parameter varies along it: its own size there, not 1 and not a broadcast (an
        expanded axis has stride 0). It must vary along every feature axis of ``like`` that it covers and along
        no batch axis."""
        used = self.records[0][p_node.name]
        if used.dim() > len(like.axes):
            raise FrontendError(f"{n.name}: parameter {p.param} has more axes than the tensor it is used with")
        axes = like.axes[len(like.axes) - used.dim():]
        varies = [size != 1 and stride != 0 for size, stride in zip(used.shape, used.stride())]
        for axis, v in zip(axes, varies):
            if axis.role == "batch" and v:
                raise FrontendError(f"{n.name}: parameter {p.param} varies along the batch axis")
        varied = math.prod(s for s, v in zip(used.shape, varies) if v)
        if varied > self.params[0][p.param].numel():
            raise FrontendError(f"{n.name}: parameter {p.param} is used through an op that materialises a "
                                "broadcast; use it directly or through expand")
        return list(zip(axes, varies))

    def param_tensor(self, n, p: Value, p_node, like: Value) -> Value:
        """A parameter used directly as an activation shaped like ``like`` (e.g. ViT's (1, N, D) position table,
        a CLS token): exactly an embedding of the ids that index it. The position axes it varies along are a
        table of position ids (position_index); varying along none it is one constant id (a one-hot over a single
        id, as a token from a vocabulary of one). It must vary along every feature axis of ``like``. Stored with
        its ids before its features, like nn.Embedding (transposed)."""
        variation = self.param_variation(n, p, p_node, like)
        if self.feat_dims([a for a, _ in variation]) != self.feat_dims(like.axes) \
                or any(a.role == "feat" and not v for a, v in variation):
            raise FrontendError(f"{n.name}: parameter {p.param} broadcast along a feature axis is not an embedding")
        offset = len(like.axes) - len(variation)
        positions = [offset + k for k, (a, v) in enumerate(variation) if v and a.role == "pos"]
        tables = tuple(math.prod(s[k - offset] for k in positions) for s in self.shapes(p_node))
        ids = self.g.input(f"{n.name}_{p.param}_ids", self.dim(*tables),
                           encoding=POSITION_INDEX if positions else ONE_HOT)
        source = next((arg for arg in n.args if isinstance(arg, fx.Node)
                       and isinstance(self.values.get(arg.name), Value)
                       and self.values[arg.name].tensor is like.tensor), n)
        if getattr(n.target, "__name__", str(n.target)) == "cat":
            source = p_node
        dimensions = tuple(k for k, axis in enumerate(like.axes) if axis.role in ("batch", "pos"))
        self.traced.generated_inputs[ids.name] = (source.name, dimensions)
        # the table's position count, as every other input records its own (a hand-built graph's default is a guess);
        # one read off the parameter itself (a concatenated token) is fixed: no run changes it
        extents = tuple(math.prod(s[k] for k in dimensions if like.axes[k].role == "pos") for s in self.shapes(source))
        self.record_extent((ids.name, 1), extents)
        fixed = source is p_node and len(set(extents)) == 1
        ids.layout = ("batch", extents[0] if fixed else self.extent_entry(ids.name, 1), *ids.dims)
        feats = self.feat_dims(like.axes)
        feature_axes = tuple(i for i, axis in enumerate(like.axes) if axis.role == "feat")
        counts = self.use_counts(n.name, feature_axis=feature_axes)
        uses, base_uses = self.factor(*counts), counts[0]
        raw_feature_axes = [k for k, (axis, varies) in enumerate(variation)
                            if axis.role == "feat" and varies]
        raw_position_axes = [k for k, (axis, varies) in enumerate(variation)
                             if axis.role == "pos" and varies]
        kept = raw_feature_axes + raw_position_axes
        dropped = [k for k in range(self.params[0][p.param].ndim) if k not in kept]

        def table_storage(value, kept=kept, dropped=dropped, position_axes=raw_position_axes):
            ordered = value.permute(*(kept + dropped))
            feature_shape = tuple(value.shape[axis] for axis in raw_feature_axes)
            table_size = math.prod(value.shape[axis] for axis in position_axes) if position_axes else 1
            return ordered.reshape(*feature_shape, table_size)

        parameter_map = ParameterMap(
            0.0, 1.0, table_storage, tuple(self.params[0][p.param].shape), False,
            self.parameter_storage_shape(p.param), tuple(raw_feature_axes) +
            ((raw_position_axes[0],) if len(raw_position_axes) == 1 else (None,)))
        p = replace(p, parameter_map=parameter_map)
        if p.param in self.g.params:
            output = self.g.linear(ids, feats, f"{n.name}_{p.param}", shared=p.param, uses=uses, base_uses=base_uses)
            return Value(self.parameter_use(output, p), list(like.axes))
        self.record_param(p.param, self.params[0][p.param])
        self.traced.transposed.add(p.param)
        output = self.g.linear(ids, feats, p.param, zero_init=self.is_zero(p.param), uses=uses, base_uses=base_uses)
        return Value(self.parameter_use(output, p), list(like.axes))

    def add_param(self, n, x: Value, p: Value, p_node) -> Value:
        """x + P for a parameter used directly. Constant along every position it is a bias over the feature
        axes it varies along; varying along positions it is a position table: an embedding of the position ids
        (`param_tensor`) added to x."""
        variation = self.param_variation(n, p, p_node, x)
        if sum(1 for a, v in variation if v and a.role == "pos") > 1:    # a score bias read at the identity table
            read = _identity if p.parameter_map is None else p.parameter_map.apply
            x_node = n.args[0] if n.args[1] is p_node else n.args[1]
            return self.add_score_bias(n, x, x_node, Value(None, [], "gathered", param=p.param,
                                                           reads=(read,) * len(self.records)))
        if any(v and a.role == "pos" for a, v in variation):
            return Value(self.g.add(x.tensor, self.param_tensor(n, p, p_node, x).tensor, n.name), x.axes)
        feature_axes = tuple(i for i, axis in enumerate(x.axes) if axis.role == "feat")
        varied = tuple(i for i, (a, v) in enumerate(variation, len(x.axes) - len(variation)) if v and a.role == "feat")
        if not varied or feature_axes[-len(varied):] != varied:
            raise FrontendError(f"{n.name}: parameter {p.param} added as a bias must vary along trailing features")
        self.record_param(p.param, self.params[0][p.param])
        if self.dropped(p.param):
            return x                                    # identically zero: adds nothing
        dims = tuple(x.axes[i].dim for i in varied)
        channel = self.executed_axes(n, x)[varied[0]] if x.physical_axes is not None and len(varied) == 1 else None
        output = self.g.bias(x.tensor, self.use_name(p.param, n.name), dims, zero_init=self.is_zero(p.param),
                             param_name=p.param, uses=self.parameter_uses(n.name, feature_axis=feature_axes),
                             channel_axis=channel)
        return replace(x, tensor=self.parameter_use(output, p))

    def gathered_lookup(self, n, ids_node, name: str, padding_idx, max_norm, scale_grad_by_freq) -> Value:
        """A parameter table looked up at a fixed index table (e.g. relative-position buckets): its rows copied to
        fixed places (`GATHERED_USE`)."""
        if padding_idx is not None or max_norm is not None or scale_grad_by_freq:
            raise FrontendError(f"{n.name}: a table looked up at a fixed index table with padding_idx, max_norm or "
                                "scale_grad_by_freq (a frozen, renormalised or rescaled row) is not modelled")
        self.record_param(name, self.params[0][name])
        reads = tuple(lambda value, ids=record[ids_node.name]: value[ids] for record in self.records)
        return Value(None, [], "gathered", param=name, reads=reads)

    def gathered_view(self, n, operand_nodes) -> Value:
        """An op on a gathered table and fixed tables: the read composed with the op, which must copy entries or
        fill fixed values (`gathered_entries`)."""
        sources = [node for node in operand_nodes
                   if isinstance(self.val(node), Value) and self.val(node).kind == "gathered"]
        if len(sources) != 1:
            raise FrontendError(f"{n.name}: arithmetic between gathered parameter tables is not modelled")
        source, gathered = sources[0], self.val(sources[0])
        reads = tuple(lambda value, node=node, record=record, modules=modules, read=read: _apply_parameter_operation(
            node, record, source, modules, read(value), gathered.param)
            for node, record, modules, read in zip(self.groups[n.name], self.records, self.modules, gathered.reads))
        gathered = replace(gathered, reads=reads)
        self.gathered_entries(n, gathered)
        return gathered

    def gathered_entries(self, n, gathered: Value) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Per build, the flat parameter entry each entry of a gathered tensor copies (-1: a fixed fill) and the fill
        values. Probes p, -2 p and p^2 of the parameter, p a random permutation of 1..N (exact in float64): a copied
        entry maps each to its own entry, a fixed one to one value; a value map or sum of entries does neither."""
        entries = []
        for read, parameters in zip(gathered.reads, self.params):
            shape = parameters[gathered.param].shape
            order = torch.randperm(math.prod(shape), generator=torch.Generator().manual_seed(0))
            ids = (order + 1).to(torch.float64).reshape(shape)
            first, second, third = (read(probe) for probe in (ids, -2 * ids, ids * ids))
            if not all(isinstance(t, torch.Tensor) and t.is_floating_point() and t.shape == first.shape
                       for t in (first, second, third)):
                raise FrontendError(f"{n.name}: {GATHERED_MAP}")
            copied = (second == -2 * first) & (third == first * first) & (first == first.round()) \
                & (first >= 1) & (first <= ids.numel())
            fixed = (first == second) & (second == third)
            if not torch.all(copied | fixed):
                raise FrontendError(f"{n.name}: {GATHERED_MAP}")
            position = torch.argsort(order)                  # the flat entry holding each probe value
            entries.append((torch.where(copied, position[(first.clamp(min=1) - 1).long()], -1), first[~copied]))
        return entries

    def score_bias(self, n, gathered: Value, axes: list[Axis], shapes: list[tuple]):
        """A gathered table added to attention scores (torch ``axes``, ``shapes`` per build): a learned score bias
        (`Graph.score_bias`) when every entry (b, ..., q, k) copies the table row of its (query, key)
        pair alone at its own coordinates of the table's trailing feature axes. Returns the function adding it to
        the scores and, per build, the (query, key) entries that read it and the fixed fills of the others."""
        positions = [k for k, axis in enumerate(axes) if axis.role == "pos"]
        features = [k for k, axis in enumerate(axes) if axis.role == "feat"]
        if len(positions) != 2 or any(axis.merged is not None and axis.keys is None for axis in axes):
            raise FrontendError(f"{n.name}: {GATHERED_USE}; it is added to a tensor without (query, key) axes")
        layouts, visible, fills, counts = [], [], [], []
        for (index, fill), shape, parameters in zip(self.gathered_entries(n, gathered), shapes, self.params):
            storage = tuple(parameters[gathered.param].shape)
            try:
                index = torch.broadcast_to(index, shape)
            except RuntimeError as error:
                raise FrontendError(f"{n.name}: a gathered table that does not broadcast to the scores it is added "
                                    "to") from error
            read = index >= 0
            coords = torch.unravel_index(index.clamp(min=0), storage)
            grid = [torch.arange(size).reshape([size if j == k else 1 for j in range(len(shape))]).expand(shape)
                    for k, size in enumerate(shape)]
            matched, limit = [], len(features)
            for axis in reversed(range(len(storage))):           # trailing storage axes: the scores' own features
                own = [k for k in features[:limit] if storage[axis] == shape[k]
                       and torch.equal(coords[axis][read], grid[k][read])]
                if not own:
                    break
                limit = features.index(own[-1])
                matched.insert(0, own[-1])
            rows = storage[:len(storage) - len(matched)]
            row = torch.zeros(shape, dtype=torch.long)
            for axis, size in enumerate(rows):
                row = row * size + coords[axis]
            row = torch.where(read, row, -1)
            pair = row[tuple(slice(None) if k in positions else slice(0, 1) for k in range(len(shape)))]
            if not torch.equal(row, pair.expand(shape)):
                raise FrontendError(f"{n.name}: a gathered table whose entries vary along batch or feature axes "
                                    "other than its own is not a score bias")
            table = pair.reshape(shape[positions[0]], shape[positions[1]])
            layouts.append((tuple(matched), len(rows), math.prod(rows), table))
            visible.append(table >= 0)
            fills.append(fill)
            # the batch reading every row (its (query, key) pairs are constants: the index table is fixed)
            counts.append(math.prod(size for size, axis in zip(shape, axes) if axis.role == "batch"))
        if any(layout[2] != layouts[0][2] for layout in layouts[1:]):
            raise FrontendError(f"{n.name}: the rows of a gathered score bias must be a fixed count, not scale")
        if any(layout[:2] != layouts[0][:2] or not torch.equal(layout[3], layouts[0][3]) for layout in layouts[1:]):
            raise FrontendError(f"{n.name}: the index table of a gathered score bias differs between builds; a table "
                                "over a growing position axis needs its row-exposure law")
        matched, row_axes, _, table = layouts[0]
        dims = tuple(axes[k].dim for k in matched)
        rows = self.dim(*(layout[2] for layout in layouts))
        uses = self.factor(*counts)

        def add(scores: Tensor, name: str) -> Tensor:
            self.record_param(gathered.param, self.params[0][gathered.param])
            if self.dropped(gathered.param):
                return scores                            # identically zero: adds nothing
            if row_axes != 1:
                self.traced.parameter_layouts[gathered.param] = "broadcast"     # rows flattened into one
            output = self.g.score_bias(scores, name, rows, table.tolist(), dims,
                                       zero_init=self.is_zero(gathered.param), param_name=gathered.param)
            output.producer.attrs["uses"] = output.producer.attrs.get("uses", ONE) + uses
            return output
        return add, visible, fills

    def add_score_bias(self, n, x: Value, x_node, gathered: Value) -> Value:
        """Scores plus a gathered table (`score_bias`)."""
        if x.kind != "float" or x.physical_axes is not None or self.shapes(x_node) != self.shapes(n):
            raise FrontendError(f"{n.name}: {GATHERED_USE}")
        bias, visible, _ = self.score_bias(n, gathered, x.axes, self.shapes(n))
        if not all(v.all() for v in visible):
            raise FrontendError(f"{n.name}: a score bias with masked (fixed-fill) entries is a mask: pass it as the "
                                "attention's mask")
        return replace(x, tensor=bias(x.tensor, n.name))

    def add_constant(self, n, x: Value, constants: tuple) -> Value:
        """x + c for a python number c (as each build traced it). Zero is an exact no-op; any other fixed
        value is an offset (`Graph.offset`: O(1) at the exponent level whatever its magnitude, e.g. AdaNorm's
        1 or an eps). Shifted ids stay ids."""
        cs = tuple(float(c) for c in constants)
        if x.kind == "ids":
            return x
        if all(c == 0 for c in cs):
            return x
        if len(set(cs)) > 1:
            raise FrontendError(f"{n.name}: adding a constant that differs between builds {cs} is not supported")
        return replace(x, tensor=self.g.offset(x.tensor, n.name, value=cs[0]))

    @staticmethod
    def added_table(t: Tensor) -> str | None:
        """The fixed table added (`Primitive.added_table`) on the way to ``t`` through ops that keep each entry where
        it is (`Primitive.keeps_entries`: scales, reshapes, offsets), if any; an op not declaring whether it keeps them
        may carry one."""
        op = t.producer
        while op is not None and (keeps := of(op).keeps_entries(op)) is not False:
            if keeps is None:
                return f"any {op.kind} {op.output.name!r} may carry (its `keeps_entries` undeclared)"
            if of(op).added_table(op) is not None:
                return of(op).added_table(op)
            op = op.inputs[0].producer
        return None

    def fixed_table_values(self, n, table_node):
        """Fixed table ``table_node``'s float64 values, one in every build and free of the extents (`extent_free`)."""
        self.extent_free(table_node, n.name)
        tables = [record[table_node.name].detach().cpu() for record in self.exact_records]
        shapes = [tuple(table.shape) for table in tables]
        if len(set(shapes)) != 1:
            raise FrontendError(f"{n.name}: fixed table shape differs between builds {shapes}; a multiplied table "
                                "that grows with a scaling axis has no entry-scale rule (rotary tables are rope only "
                                "in x * cos + rotate_half(x) * sin)")
        if any(table.dtype != tables[0].dtype or not torch.equal(table, tables[0]) for table in tables[1:]):
            raise FrontendError(f"{n.name}: fixed table values differ between builds")
        return tables

    def fixed_reads(self, node, zero: bool = False) -> bool:
        """Whether ``node`` is computed from buffers, literals and feature sizes only, never an input's values or a
        runtime position extent, so it is the same at every runtime extent (``zero``: or a table of zeros of any
        shape, for a table read only as zero)."""
        scalars = []

        def through(m):
            if zero and op_key(m) in ZERO_FACTORIES:
                return False
            if isinstance(self.records[0].get(m.name), torch.Tensor):
                return True
            scalars.append(m)
            return False
        tensors = _ancestors([node], through)
        return not any(m.op == "placeholder" for m in tensors) and not any(
            self.depends_on_runtime_extent(m, batch=True) for m in scalars)

    def traced_zero(self, table_node) -> bool:
        """Whether fixed table ``table_node`` is all zeros in every traced build."""
        return not any(torch.count_nonzero(record[self.table_source(table_node).name]) for record in self.exact_records)

    def same_inputs(self, a, b) -> bool:
        """Whether fx nodes ``a`` and ``b`` are computed from the same model inputs."""
        def inputs(node):
            return {m.name for m in _ancestors([node]) if m.op == "placeholder"}
        return inputs(a) == inputs(b)

    def input_free(self, node) -> bool:
        """Whether ``node`` reads no model input, so not its runtime extents either (buffers and literals only)."""
        return all(current.op != "placeholder" for current in _ancestors([node]))

    def table_source(self, table_node):
        """The node whose recorded table holds every entry ``table_node`` reads at any runtime extent: the fixed
        source of a runtime selection."""
        selection = self.val(table_node).selection
        return table_node if selection is None else self.groups[selection[0]][0]

    def executor_table(self, n, x: Value, table_node, table: torch.Tensor | None) -> dict:
        """The executor attributes of fixed table ``table`` (``table_node``'s source) used with ``x``: the table in x's
        executed layout, or a runtime selection's source and the steps (`offset.selected_table`) that select it and
        lay it out."""
        rank = self.records[0][table_node.name].ndim
        if rank > len(x.axes):
            raise FrontendError(f"{n.name}: fixed table adds physical axes")
        lead = (("unsqueeze", (0,)),) * (len(x.axes) - rank)
        steps = lead if x.physical_axes is not None else lead + (("permute", tuple(
            k for role in ("batch", "pos", "feat") for k, axis in enumerate(x.axes) if axis.role == role)),)
        selection = self.val(table_node).selection
        if selection is not None:
            attrs = {"table_selection": selection[1] + steps}
            if table is not None:           # a loaded buffer (`add_loaded_table`) records no values
                attrs["table_value"] = table.tolist()
            shapes = [tuple(record[selection[0]].shape) for record in self.records]
            return attrs | self.table_rows(x, shapes, selection[1] + lead, table)
        if table.numel() == 1:
            return {"table_value": table.reshape(()).tolist()}
        return {"table_value": selected_table(table, steps, None).tolist()}

    @staticmethod
    def table_rows(x: Value, shapes, steps, values: torch.Tensor | None = None) -> dict:
        """``table_rows`` of a fixed table (each build's source shape, its ``values`` when recorded) laid out over x's
        axes by ``steps``: its rows over x's slot axes (`offset.slot_rows`); none where a step regroups its entries or
        the count differs between builds."""
        axes = table_axes(len(shapes[0]), steps)
        if axes is None or len(axes) != len(x.axes):
            return {}
        features = sorted({source for source, axis in zip(axes, x.axes) if axis.role == "feat"} - {None})
        rows = {slot_rows(shape, features, values) for shape in shapes}
        return {"table_rows": rows.pop()} if len(rows) == 1 else {}

    def physical_token_order(self, n, x: Value, positions: int | None = 1) -> list[int]:
        """The axis order putting batch, then positions, then features first to last; ``positions``: the position
        axes required (None: any, for an order a caller restores after a feature-wise op)."""
        roles = [axis.role for axis in x.axes]
        if roles.count("batch") != 1 or positions is not None and roles.count("pos") != positions:
            raise FrontendError(f"{n.name}: physical layout requires one batch and {positions} position axes")
        return [k for role in ("batch", "pos", "feat") for k, axis in enumerate(x.axes) if axis.role == role]

    def broadcast(self, n, x: Value, source, suffix: str = "", against: Value | None = None) -> Value:
        """Materialise feature-axis broadcasting as an expand op in the engine graph, named ``n.name + suffix``. A size-1
        axis broadcast against an axis of the other operand ``against`` takes that axis's role: copies of features
        against a feature axis, a position broadcast (implicit) against a position axis."""
        source_shapes = self.shapes(source)
        output_shapes = self.shapes(n)
        if source_shapes == output_shapes:
            return x
        if any(len(before) != len(after) for before, after in zip(source_shapes, output_shapes)):
            raise FrontendError(f"{n.name}: broadcast expansion that adds axes is not supported")
        axes = list(x.axes)
        for k, axis in enumerate(axes):
            before = tuple(shape[k] for shape in source_shapes)
            after = tuple(shape[k] for shape in output_shapes)
            if before == after:
                continue
            if any(a != 1 for a in before):
                raise FrontendError(f"{n.name}: broadcast expansion from {source_shapes} to {output_shapes} is invalid")
            if axis.role != "feat" and against is not None:
                j = k - len(x.axes) + len(against.axes)
                consumer = against.axes[j].role if j >= 0 else None
                if consumer == "pos":
                    continue
                if consumer != "feat" or not (axis.inserted or trailing_copies(x.axes, k)):
                    raise FrontendError(f"{n.name}: broadcast of size-1 {axis.role} axis {k} against "
                                        f"{'a ' + consumer if consumer else 'no'} axis of the other operand is not "
                                        "modelled: only an inserted axis (None, unsqueeze) broadcasts as feature copies")
            elif axis.role != "feat" and not trailing_copies(x.axes, k):
                raise FrontendError(f"{n.name}: broadcast expansion along {axis.role} axis {k} is not modelled")
            axes[k] = Axis("feat", self.dim(*after))
        if any(a.role != b.role for a, b in zip(x.axes, axes)):     # e.g. a score per position copied over features
            return self.expand_copies(n, x, axes, source, suffix + "_expand")
        name = n.name + suffix + "_expand"
        tensor = x.tensor
        order = None
        if x.physical_axes is not None:
            order = self.physical_token_order(n, x, positions=None)
            tensor = self.g.reshape(tensor, self.feat_dims(x.axes), name + "_canonical", order=order)
        tensor = self.g.expand(tensor, self.feat_dims(axes), name, new=())     # broadcast in place
        if order is not None:
            tensor = self.g.reshape(tensor, self.feat_dims(axes), name + "_restore",
                                    order=[order.index(k) for k in range(len(order))])
        return replace(x, tensor=tensor, axes=axes)

    @staticmethod
    def stored_rank(x: Value) -> int | None:
        """The executed rank of ``x``'s tensor, its stored axes' (a metadata-only view, e.g. tokens flattened into the
        batch, keeps its source's); None where nothing is stored."""
        stored = x.physical_axes or x.storage_axes
        return None if stored is None else len(stored)

    def normalize_over(self, n, x: Value, dim: int) -> tuple[Value, Reduction]:
        """``x`` as executed and what an l2 norm over its axis ``dim`` reduces: the trailing feature dim in place, else
        that axis where it is executed (materialising a metadata-only layout first)."""
        roles = [axis.role for axis in x.axes]
        axis = x.axes[dim]
        if axis.role == "feat" and dim == len(roles) - 1 and x.physical_axes in (None, roles):
            return x, Reduction.of(self.g, (axis.dim,), n.name, rank=self.stored_rank(x))
        if x.physical_axes is None and tuple(roles) != x.storage_axes:
            x = self.materialize_layout(n, x, n.args[0], force=True, suffix="_source")
        extent = axis.dim if axis.role == "feat" else self.count(n, x, dim)
        return x, Reduction.of(self.g, (extent,), n.name, ((self.executed_axes(n, x)[dim],), len(roles)))

    def feature_softmax(self, n, x: Value, dim: int) -> Value:
        """A softmax over feature axis ``dim`` (`Graph.feature_softmax`), which must be executed last."""
        in_order = x.physical_axes is None and x.part_roles() == x.storage_axes     # e.g. flattened token rows
        last = dim % len(x.axes) == len(x.axes) - 1 if in_order else self.executed_axes(n, x)[dim] == len(x.axes) - 1
        if not last:
            raise FrontendError(f"{n.name}: softmax over a feature axis that is not executed last is not supported")
        try:
            return replace(x, tensor=self.g.feature_softmax(x.tensor, x.axes[dim].dim, n.name))
        except (ValueError, DerivationError) as error:
            raise FrontendError(f"{n.name} (over axis {dim % len(x.axes)}): {error}") from None

    def count(self, n, x: Value, k: int) -> Count:
        """The count of batch or position axis ``k`` of ``x`` (the input of the reducing FX node ``n``)."""
        source = node_argument(n, "input", 0)
        axis, sizes = x.axes[k], self.sizes(source, k)
        if axis.role == "batch":
            return Count(B, "batch")        # the engine's batch axis (`sde.B`), whatever the traced batch sizes
        if not axis.inserted and axis.runtime_position is None:
            raise FrontendError(f"{n.name}: a reduction over a position axis of unknown count")
        return Count(self.factor(*sizes), 1 if axis.inserted else axis.runtime_position)

    def record_layout(self, x: Value) -> None:
        """`Traced.executed_layouts` and `Traced.axis_dims` of ``x``'s tensor, where each torch axis is one executed
        axis."""
        roles = [axis.role for axis in x.axes]
        if list(x.part_roles()) == roles and sorted(x.physical_axes or x.storage_axes) == sorted(roles):
            self.traced.executed_layouts[x.tensor.name] = tuple(self.executed_axes(None, x))
            self.traced.axis_dims[x.tensor.name] = tuple(axis.dim if axis.role == "feat" else None for axis in x.axes)
            # A permutation needs only where the features sit: each position axis is its own identity, never a length
            if roles == ["batch"] + ["feat"] * len(x.tensor.dims) and x.tensor.dims == self.feat_dims(x.axes):
                x.tensor.placement = ("batch", *x.tensor.dims)
            elif (x.physical_axes == roles and x.tensor.dims == self.feat_dims(x.axes) and
                  (x.tensor.physical_layout is None or len(x.tensor.physical_layout) != len(roles))):
                x.tensor.placement = tuple(a.dim if a.role == "feat" else "batch" if a.role == "batch"
                                           else ("position", x.tensor.name, k) for k, a in enumerate(x.axes))
                # A position count needs its runtime lineage, never the size seen on a probe.
                if x.tensor.physical_layout is None and roles[:1] == ["batch"] and all(
                        a.role != "pos" or a.keys is False and a.runtime_position is not None for a in x.axes):
                    x.tensor.layout = tuple(a.runtime_position if a.role == "pos" else entry
                                            for a, entry in zip(x.axes, x.tensor.placement))

    @staticmethod
    def executed_axes(n, x: Value) -> list[int]:
        """Where each of ``x``'s axes is executed, pairing equal roles in order (a layout keeps the axes of one role in
        order: permuting them executes the permutation)."""
        stored, roles = list(x.physical_axes or x.storage_axes), [axis.role for axis in x.axes]
        if sorted(stored) != sorted(roles):
            raise FrontendError(f"{n.name}: the executed layout {stored} does not hold the axes {roles}")
        return [[i for i, r in enumerate(stored) if r == role][roles[:k].count(role)] for k, role in enumerate(roles)]

    def materialize_layout(self, n, x: Value, source, *, force: bool = False, suffix: str = "") -> Value:
        """Materialize metadata-only axes and permutations."""
        if x.tensor is None:
            raise FrontendError(f"{n.name}: integer ids have no tensor to lay out; they enter the network only "
                                "through an embedding")
        roles = [axis.role for axis in x.axes]
        if not force and (x.physical_axes is not None or len(x.axes) == len(x.tensor.dims) + 2
                or roles == ["batch"] + ["feat"] * len(x.tensor.dims)):
            return x
        order = [k for role in ("batch", "pos", "feat") for k, axis in enumerate(x.axes) if axis.role == role]
        shape = self.physical_shape(source, x.axes)
        stored = tuple(shape[k] for k in order)
        if x.tensor.physical_layout is None and x.storage_axes == tuple(x.axes[k].role for k in order):
            x.tensor.layout = stored    # stored in canonical order (`Value.storage_axes`): the layout this view reads
        output = self.g.reshape(x.tensor, self.feat_dims(x.axes), n.name + suffix + "_layout")
        output.producer.attrs["source_batch_axis"] = 0
        output.producer.attrs["physical_shape"] = stored
        if order != list(range(len(order))):
            output = self.g.reshape(output, self.feat_dims(x.axes), n.name + suffix + "_layout_permute",
                                    order=tuple(order.index(k) for k in range(len(order))))
        return replace(x, tensor=output,
                       physical_axes=[axis.role for axis in x.axes],
                       storage_axes=tuple(axis.role for axis in x.axes))

    def physical_shape(self, node, axes, indices=None):
        """Physical shape with input position extents read from their runtime source axes."""
        indices = range(len(axes)) if indices is None else indices
        shape = ["batch" if axes[k].role == "batch" else axes[k].dim if axes[k].role == "feat"
                 else self.sizes(node, k)[0] for k in indices]
        for j, k in enumerate(indices):
            if axes[k].runtime_position is not None:
                shape[j] = axes[k].runtime_position
        return shape

    def add_table(self, n, x: Value, x_node, table_node) -> Value:
        """x + T for a fixed table T of O(1) entries (a buffer, or computed from buffers only): an offset like
        a constant (an all-zero table is a no-op)."""
        if x.kind != "float":
            raise FrontendError(f"{n.name}: adding a fixed table to {x.kind} is not supported")
        if not isinstance(x_node, fx.Node) or self.shapes(x_node) != self.shapes(n):
            raise FrontendError(f"{n.name}: a fixed table broadcast to more axes than the tensor it is added to")
        source = self.table_source(table_node)
        if not all(torch.isfinite(r[source.name]).all() for r in self.records):
            raise FrontendError(f"{n.name}: adding a fixed table with non-finite entries (e.g. an additive -inf mask); "
                                f"{MASK_HINT}")
        if all(not torch.any(r[source.name] != 0) for r in self.records):
            return x
        traced_tables = [record[table_node.name] for record in self.records]
        lead = len(x.axes) - traced_tables[0].dim()
        if any(x.axes[lead + k].role == "batch" and not torch.equal(table, table.narrow(k, 0, 1).expand_as(table))
               for table in traced_tables for k in range(table.dim())):
            raise FrontendError(f"{n.name}: a fixed table that varies along a batch axis gives each traced row its own "
                                "entries (e.g. a shifted-window attention mask over windows split back out of the "
                                "batch, which the layout no longer reads as positions); added to scores before a "
                                "softmax "
                                "it is also a fixed additive score table, which the softmax has no rule for on any "
                                "layout (its init-moment law reads i.i.d. score rows)")
        shapes = [tuple(r[source.name].shape) for r in self.records]
        if len(set(shapes)) != 1:
            return self.add_loaded_table(n, x, x_node, table_node, shapes)
        tables = self.fixed_table_values(n, source)
        output = self.g.offset(x.tensor, n.name, table=table_node.name)
        output.producer.attrs.update(self.executor_table(n, x, table_node, tables[0]))
        output.producer.attrs["table_dtype"] = str(self.records[0][table_node.name].dtype).removeprefix("torch.")
        return replace(x, tensor=output)

    def add_loaded_table(self, n, x: Value, x_node, table_node, source_shapes) -> Value:
        """x + T for a module buffer T (read through casts and leading broadcast axes) whose shape grows with a
        scaling axis along features: the graph loads the buffer at each scale instead of recording one
        (`LOADED_TABLE_ENTRIES`)."""
        selection = self.val(table_node).selection
        buffer, views = (self.groups[selection[0]][0], []) if selection is not None else \
            _chain(table_node, _keeps_entries)
        if not module_buffer(self.models[0], buffer):
            raise FrontendError(f"{n.name}: an added table that grows with a scaling axis {source_shapes} is not "
                                "read from a module buffer, so the graph has no values for it at other scales (it is "
                                "computed in forward, a plain tensor attribute, or a constant FX folded from a buffer "
                                "view, which use_export=True keeps)")
        table_shapes = [tuple(record[table_node.name].shape) for record in self.records]
        if selection is None:
            for view in views:
                if op_key(view) in ("transpose", "permute"):
                    raise FrontendError(f"{n.name}: the growing buffer {buffer.target!r} is added through a "
                                        f"{op_key(view)}, which reorders its axes; only casts, unsqueeze / "
                                        "None-indexing and leading expand are read")
            for shape, record in zip(table_shapes, self.records):
                own = tuple(record[buffer.name].shape)
                leading = shape[:len(shape) - len(own)]
                if shape[len(leading):] != own or set(leading) - {1}:
                    raise FrontendError(f"{n.name}: the growing buffer {buffer.target!r} is added through a view other "
                                        "than leading broadcast axes")
        axis, rms = self.sampling_drift([record[buffer.name] for record in self.exact_records])
        if axis is not None:
            raise FrontendError(f"{n.name}: the growing buffer {buffer.target!r} has RMS {rms} that changes with "
                                f"{axis}; its entries are stated Θ(1) (`LOADED_TABLE_ENTRIES`)")
        rank = len(x.axes)
        for j, sizes in enumerate(zip(*table_shapes)):
            k = rank - len(table_shapes[0]) + j
            if len(set(sizes)) != 1 and (x.axes[k].role != "feat" or sizes != self.sizes(x_node, k)):
                raise FrontendError(f"{n.name}: an added table grows along axis {k} ({x.axes[k].role}), not as a "
                                    "feature axis of the tensor it is added to")
        output = self.g.offset(x.tensor, n.name, table=buffer.target)
        if selection is not None:           # replayed on the buffer loaded per scale
            output.producer.attrs.update(buffer=buffer.target, **self.executor_table(n, x, table_node, None))
            self.attach_family(output.producer, x, x_node, buffer.target)
            return replace(x, tensor=output)
        order = list(range(rank)) if x.physical_axes is not None else \
            [k for role in ("batch", "pos", "feat") for k, axis in enumerate(x.axes) if axis.role == role]
        output.producer.attrs.update(buffer=buffer.target, physical_rank=rank, buffer_order=order)
        own = [tuple(record[buffer.name].shape) for record in self.records]
        output.producer.attrs.update(self.table_rows(x, own, (("unsqueeze", (0,)),) * (rank - len(own[0]))))
        self.attach_family(output.producer, x, x_node, buffer.target)
        return replace(x, tensor=output)

    def multiply(self, n, args, divide: bool) -> Value:
        if n.kwargs.get("rounding_mode") is not None:
            return self.lowered(n)          # a rounded quotient: a step leaf of a / b
        a, b = args
        # a one-element table of buffers and literals is a scalar constant (e.g. a sqrt(width) embedding scale)
        a, b = (tuple(float(record[node.name]) for record in self.exact_records)
                if isinstance(v, Value) and v.kind == "const" and isinstance(node, fx.Node) and self.input_free(node)
                and all(record[node.name].numel() == 1 for record in self.records) else v
                for node, v in zip(n.args, (a, b)))
        for x, c in ((a, b), (b, a)):
            if isinstance(x, Value) and x.kind == "float" and isinstance(c, Value) and c.kind == "const":
                table_node = next(node for node in n.args if isinstance(node, fx.Node) and self.val(node) is c)
                source = next(node for node in n.args if isinstance(node, fx.Node) and self.val(node) is x)
                if not divide and self.traced_zero(table_node):
                    if not self.fixed_reads(self.table_source(table_node), zero=True):
                        raise FrontendError(f"{n.name}: a table multiplier, zero as traced, is computed from the "
                                            "input's values or runtime position extents, so it may be nonzero at "
                                            "other inputs or extents; no rule reads it")
                    if self.shapes(n) != self.shapes(source):
                        raise FrontendError(f"{n.name}: a product with an identically zero fixed table that "
                                            "broadcasts the tensor is not supported")
                    return replace(x, tensor=self.g.zero(x.tensor, n.name))     # e.g. a zeros_like initial state
                # a runtime-selected table: the zero and finiteness checks read its whole source, not the selection
                tables = self.fixed_table_values(n, self.table_source(table_node))
                if divide and c is a:
                    raise FrontendError(f"{n.name}: fixed-table division by a tensor is not supported")
                if any(tuple(table.shape) != tuple(tables[0].shape) for table in tables[1:]):
                    raise FrontendError(f"{n.name}: fixed table shape differs between builds")
                table = tables[0]
                if divide and torch.any(table == 0):
                    raise FrontendError(f"{n.name}: division by a fixed table containing zero is not supported")
                if not torch.isfinite(table).all():
                    raise FrontendError(f"{n.name}: fixed table multiplier has non-finite entries")
                if self.records[0][table_node.name].ndim > len(x.axes):
                    raise FrontendError(f"{n.name}: fixed table multiplier adds physical axes")
                if table.numel() != 1 or c.selection is not None:
                    x = self.materialize_layout(n, x, source)
                x = self.broadcast(n, x, source)
                output = self.g.scale(x.tensor, Mono(), n.name)
                output.producer.attrs.update(self.executor_table(n, x, table_node, table))
                output.producer.attrs["table_dtype"] = str(self.records[0][table_node.name].dtype).removeprefix(
                    "torch.")
                if divide:
                    output.producer.attrs["table_divide"] = True
                return replace(x, tensor=output)
            if isinstance(x, Value) and x.kind == "float" and isinstance(c, Value) and c.kind == "param":
                if divide:
                    raise FrontendError(f"{n.name}: division involving a parameter is not supported")
                source = next(node for node in n.args if isinstance(node, fx.Node) and self.val(node) is x)
                x = self.broadcast(n, x, source)
                varied = self.varied_axes(n, x, c)
                dims = tuple(x.axes[k].dim for k in varied)
                self.traced.parameter_layouts[c.param] = "broadcast"
                tensor = x.tensor
                order = None
                if x.physical_axes is not None and len(dims) > 1:
                    if c.parameter_map is not None:
                        raise FrontendError(f"{n.name}: a view of parameter {c.param!r} varying along several feature "
                                            "axes of a recorded physical layout is not supported")
                    order = self.physical_token_order(n, x, positions=None)
                    tensor = self.g.reshape(tensor, self.feat_dims(x.axes), n.name + "_gain_canonical", order=order)
                self.refuse_zero_gain(n.name, c.param, next(node for node in n.args
                                                            if isinstance(node, fx.Node) and self.val(node) is c))
                channel = varied[0] if x.physical_axes is not None and len(dims) == 1 else None
                output = self.parameter_use(self.g.gain(tensor, n.name, dims, param_name=c.param, channel_axis=channel), c)
                if not dims:
                    self.preserve_scalar_storage(output.producer, c.param)
                feature_axes = tuple(i for i, axis in enumerate(x.axes) if axis.role == "feat")
                output.producer.attrs["uses"] = (output.producer.attrs.get("uses", ONE)
                                                 + self.parameter_uses(n.name, feature_axis=feature_axes))
                if order is not None:
                    output = self.g.reshape(output, self.feat_dims(x.axes), n.name + "_gain_restore",
                                            order=[order.index(k) for k in range(len(order))])
                return replace(x, tensor=output)
        if isinstance(a, Value) and isinstance(b, Value):
            if divide:
                raise FrontendError(f"{n.name}: division of two tensors is not supported")
            self.refuse_ids_as_data(n, a, b)
            a, b = self.materialize_virtual_broadcast(n, a, b)
            if self.feat_dims(a.axes) != self.feat_dims(b.axes):
                # a size-1 feature axis broadcasts as copies (e.g. a per-token gate); the backward sums over them
                a, b = (self.broadcast(n, a, n.args[0], "_operand0", against=b),
                        self.broadcast(n, b, n.args[1], "_operand1", against=a))
            return replace(a, tensor=self.g.mul(a.tensor, b.tensor, n.name),
                           axes=self.broadcast_result(n, a, b))
        k = 1 if isinstance(a, Value) else 0           # the constant's argument position
        x, c = (a, b) if k == 1 else (b, a)
        if divide and k == 0:
            raise FrontendError(f"{n.name}: dividing a constant by a tensor (a reciprocal) is not supported")
        self.reject_runtime_literal(n.args[k], n.name)
        cs = c if isinstance(c, tuple) else self.literal(n, k)    # as each build traced it
        if divide:
            cs = tuple(1 / v for v in cs)
        if all(v == 1 for v in cs):
            return x        # an exact no-op, as adding zero (`add_constant`)
        factor = self.factor(*(float(v) for v in cs))
        producer = x.tensor.producer
        if producer is not None and producer.stream_role is not None:
            raise FrontendError(f"{n.name}: a constant times the residual stream (e.g. (x + f(x)) * c) rescales the "
                                "stream at every block, a depth-dependent scale the engine does not model")
        # Fuse a constant into the op that just produced x when that op's multiplier scales its whole output
        # (`Primitive.output_factor`: a scaled matmul or linear), as fused kernels do; otherwise add a scale op
        # (a residual's factor scales only its branch).
        source_node = n.args[1 - k]
        # Transparent views and already-fused scalar nodes are aliases of one engine
        # tensor.  Fusion is safe exactly when the whole alias closure has this use.
        aliases = {node for node in self.gms[0].graph.nodes
                   if isinstance(self.values.get(node.name), Value)
                   and self.values[node.name].tensor is x.tensor}
        external_users = {user for alias in aliases for user in alias.users if user not in aliases}
        single_use = source_node in aliases and external_users == {n}
        if producer is not None and producer.has_factor and of(producer).output_factor(producer) \
                and producer.factor is not None and single_use:
            producer.attrs["factor"] = producer.factor + factor
            producer.attrs["base_factor"] = producer.attrs.get("base_factor", 1.0) * float(cs[0])
            self.traced.probe_literals.setdefault(producer.output.name, []).append((tuple(cs), factor))
            return x
        output = self.g.scale(x.tensor, factor, name=n.name, base_factor=float(cs[0]))
        self.traced.probe_literals[output.name] = [(tuple(cs), factor)]
        return replace(x, tensor=output)

    def varied_axes(self, n, x: Value, p: Value) -> list[int]:
        """The feature axes of x a broadcast parameter varies along (torch broadcasting, from the right)."""
        p_node = next(a for a in n.args if isinstance(a, fx.Node) and self.values.get(a.name) is p)
        p_shape = tuple(self.records[0][p_node.name].shape)
        varied = [len(x.axes) - len(p_shape) + k for k, size in enumerate(p_shape) if size != 1]
        if any(x.axes[k].role != "feat" for k in varied):
            raise FrontendError(f"{n.name}: parameter varies along a position axis")
        return varied

    def power(self, n, args) -> Value:
        """``x ** k`` (``pow``, ``square``) for a literal integer k >= 1: exactly the product of k copies of x, traced
        as that chain of `mul` ops, whose rules read the correlated operands (no rule of its own); other powers are
        lowered (`lowered`)."""
        x, exponent = args[0], self.val(node_argument(n, "exponent", 1))
        if not isinstance(x, Value) or isinstance(exponent, Value):
            return self.lowered(n)          # c ** x, x ** y
        if x.kind != "float":
            raise FrontendError(f"{n.name}: a power of a value of kind {x.kind!r} (not a computed activation) has no "
                                "traced rule: integer powers trace as products of computed activations only")
        ks = (2,) * len(self.records) if op_key(n) == "square" else self.literal(n, 1, "exponent")
        if len(set(ks)) != 1:
            raise FrontendError(f"{n.name}: the exponent of pow varies with a scaling axis (read from a shape or the "
                                f"configuration): {ks}")
        k = ks[0]
        if isinstance(k, bool) or not isinstance(k, numbers.Real) or k != int(k) or k < 1:
            return self.lowered(n)          # the scalar chart's power law
        y = x.tensor
        for i in range(2, int(k) + 1):
            y = self.g.mul(y, x.tensor, n.name if i == k else f"{n.name}_power{i}")
        return replace(x, tensor=y)

    def lerp(self, n, args) -> Value:
        a, b, w = args[:3]
        if not (isinstance(w, Value) and w.kind == "param"):
            raise FrontendError(f"{n.name}: lerp weight must be a parameter")
        a, b = self.materialize_virtual_broadcast(n, a, b)
        self.traced.parameter_layouts[w.param] = "broadcast"
        output = self.g.lerp(a.tensor, b.tensor, n.name, w.param)
        self.preserve_scalar_storage(output.producer, w.param)
        feature_axes = tuple(i for i, axis in enumerate(a.axes) if axis.role == "feat")
        output.producer.attrs["uses"] = (output.producer.attrs.get("uses", ONE)
                                         + self.parameter_uses(n.name, feature_axis=feature_axes))
        return replace(a, tensor=self.parameter_use(output, w))

    def movedim(self, n, args) -> Value:
        return self.permute(n, args)

    def uses(self, t: Tensor) -> int:
        return sum(t in op.inputs for op in self.g.ops)

    def traced_pair_counts(self, counts: PairCounts | None, query_sizes, key_sizes) -> PairCounts:
        """A traced pairwise tensor's ``counts`` (`base.visible_counts` of its masked scores or zero weights), else every
        query sees every key (the traced extents): no restriction reaches it."""
        return counts or PairCounts(self.factor(*key_sizes), self.factor(*query_sizes))

    def canonical_operand(self, n, x: Value, suffix: str, positions: int = 1) -> Value:
        if sum(axis.role == "pos" for axis in x.axes) != positions:
            raise FrontendError(f"{n.name}: contraction requires {positions} position axes")
        if x.physical_axes is None:
            roles = tuple(axis.role for axis in x.axes)
            if roles != x.storage_axes:
                return x
            order = self.physical_token_order(n, x, positions)
            if order == list(range(len(order))):
                return x
            tensor = self.g.reshape(x.tensor, self.feat_dims(x.axes), n.name + suffix, order=order)
            return replace(x, tensor=tensor, storage_axes=tuple(x.axes[k].role for k in order))
        order = self.physical_token_order(n, x, positions)
        tensor = self.g.reshape(x.tensor, self.feat_dims(x.axes), n.name + suffix, order=order)
        return replace(x, tensor=tensor, physical_axes=None,
                       storage_axes=tuple(x.axes[k].role for k in order))

    def without_singletons(self, n, x: Value, source, singletons: list[int], suffix: str) -> Value:
        """``x`` executed without its size-1 axes ``singletons`` (sizes read at ``source``), named ``n.name + suffix``."""
        kept = [k for k in range(len(x.axes)) if k not in singletons]
        tensor = self.g.reshape(x.tensor, self.feat_dims([x.axes[k] for k in kept]), n.name + suffix)
        tensor.producer.attrs["physical_shape"] = tuple(self.physical_shape(source, x.axes, kept))
        if "batch" in x.storage_axes:
            tensor.producer.attrs["source_batch_axis"] = x.storage_axes.index("batch")
        return Value(tensor, [x.axes[k] for k in kept], physical_axes=[x.axes[k].role for k in kept])

    def attention_operand(self, n, x: Value, source, suffix: str, *, positions: int,
                          singleton_indices=(), target_features: list[Axis] | None = None,
                          grouped: bool = False, shared_role: str | None = None) -> Value:
        """Canonicalize an attention key/value, removing physical singleton axes and sharing grouped features
        (``shared_role``: the role its copies have on the fused op's reference path, if it has one)."""
        singletons = [k for k in singleton_indices if x.axes[k].role == "pos"]
        if singletons:
            if any(size != 1 for k in singletons for size in self.sizes(source, k)):
                raise FrontendError(f"{n.name}: attention shared feature axes must be physical singletons")
            x = self.without_singletons(n, x, source, singletons, suffix + "_singletons")
        if grouped and not any(axis.role == "batch" for axis in x.axes):
            tensor = self.g.reshape(x.tensor, self.feat_dims(x.axes), n.name + suffix + "_batch")
            tensor.producer.attrs["physical_shape"] = (1,) + tuple(self.physical_shape(source, x.axes))
            x = Value(tensor, [Axis("batch")] + x.axes,
                      physical_axes=["batch"] + [axis.role for axis in x.axes])
        x = self.canonical_operand(n, x, suffix + "_canonical", positions=positions)
        if target_features is not None and self.feat_dims(x.axes) != self.feat_dims(target_features):
            source_dims = self.feat_dims(x.axes)
            target_dims = self.feat_dims(target_features)
            suffix_matches = bool(source_dims) and target_dims[-len(source_dims):] == source_dims
            grouped_matches = grouped and len(source_dims) == len(target_dims) and source_dims[-1] == target_dims[-1]
            if not (suffix_matches or grouped_matches):
                raise FrontendError(f"{n.name}: attention operands have different features")
            if len(source_dims) == len(target_features):
                replacements = iter(target_features)
                axes = [next(replacements) if axis.role == "feat" else axis for axis in x.axes]
            else:
                axes, inserted = [], False
                for axis in x.axes:
                    if axis.role != "feat":
                        axes.append(axis)
                    elif not inserted:
                        axes.extend(target_features)
                        inserted = True
            new = tuple(range(len(target_dims) - len(source_dims)))     # target features ahead of the source's
            x = replace(x, tensor=self.g.expand(x.tensor, self.feat_dims(axes), n.name + suffix + "_shared", new=new),
                        axes=axes)
            if shared_role is not None:
                self.traced.internal_nodes[x.tensor.name] = (n.name, shared_role)
        return x

    def matmul(self, n, args) -> Value:
        a, b = args
        self.refuse_ids_as_data(n, a, b)
        roles = usable_roles(n)[0]
        if any(isinstance(v, Value) and v.kind == "param" for v in (a, b)):
            other, at = (b, -2) if isinstance(a, Value) and a.kind == "param" else (a, -1)
            if isinstance(other, Value) and len(other.axes) >= 2 and other.axes[at].role == "pos":
                raise FrontendError(TOKEN_MIXING.format(f"{n.name}: matmul of a parameter over a position axis"))
            raise FrontendError(f"{n.name}: matmul with a parameter used directly is not traced; a feature map "
                                "should be an nn.Linear or F.linear")
        if isinstance(a, Value) and a.kind == "const":
            table = self.fixed_index_table(n, n.args[0], "matmul's fixed left operand")
            if not (isinstance(b, Value) and b.kind == "float" and table.dim() == 2 and len(b.axes) >= 2):
                raise FrontendError(f"{n.name}: matmul with a fixed left operand is modelled only as a fixed 2-D table "
                                    "over the right operand's rows (a dense adjacency A @ h); a fixed projection of "
                                    "features is x @ B")
            return self.position_table(n, b, n.args[1], len(b.axes) - 2, table, "a fixed table (A @ h)")
        if isinstance(b, Value) and b.kind == "const":
            # a fixed (e.g. random Fourier) projection of an input: a new O(1) input-like tensor
            derived = next((op.param.name if op.param is not None else op.output.name
                            for op in Graph.upstream_ops((a.tensor,) if a.tensor is not None else ())
                            if op.param is not None or op.is_free_scale), None)
            if derived is not None:
                raise FrontendError(f"{n.name}: a fixed projection of a value computed from {derived!r} would become a "
                                    f"new input of assumed O(1) scale, dropping the scale the engine derives for "
                                    f"{derived!r} (and its gradient, if trained)")
            out = self.dim(*self.sizes(n, -1))
            return Value(self.g.input(n.name, (out,), encoding=DENSE, origin="fixed_map"),
                         a.axes[:-1] + [Axis("feat", out)])
        if [axis.role for axis in a.axes] == ["batch", "feat"] and [axis.role for axis in b.axes] == ["feat", "batch"]:
            return self.batch_scores(n, a, b)
        # q @ k^T: contracts a's last (feature) axis with b's second-to-last (feature) axis,
        # producing scores over (query position, key position).
        if a.axes[-1].role == "feat" and b.axes[-2].role == "feat" and b.axes[-1].role == "pos":
            query_sizes = self.sizes(n.args[0], max(k for k, axis in enumerate(a.axes) if axis.role == "pos"))
            key_sizes = self.sizes(n.args[1], -1)
            a = self.canonical_operand(n, a, "_query_canonical")
            b = self.attention_operand(n, b, n.args[1], "_key", positions=1,
                                       singleton_indices=range(len(b.axes) - 1),
                                       target_features=[axis for axis in a.axes if axis.role == "feat"],
                                       shared_role=operand_role(n, 1, roles))
            y = self.g.contract(a.tensor, b.tensor, over=a.axes[-1].dim, name=n.name,
                                keys=self.factor(*key_sizes), queries=self.factor(*query_sizes),
                                key_count=checked_key_count(n, position_axis(n, a), b.axes[-1],
                                                            query_sizes, key_sizes,
                                                            self.same_inputs(n.args[0], n.args[1])))
            return Value(y, a.axes[:-1] + [Axis("pos", runtime_position=b.axes[-1].runtime_position, keys=True)])
        # probs @ v: sums over key positions
        if a.axes[-1].role == "pos" and b.axes[-2].role == "pos" and b.axes[-1].role == "feat":
            shown = self.traced_pair_counts(visible_counts(a.tensor, ZERO), self.sizes(n.args[0], -2),
                                            self.sizes(n.args[0], -1))
            probs = self.canonical_operand(n, a, "_scores_canonical", positions=2)
            value_features = [axis for axis in b.axes if axis.role == "feat"]
            v = self.attention_operand(n, b, n.args[1], "_value", positions=1,
                                       singleton_indices=range(len(b.axes) - 2),
                                       target_features=[axis for axis in probs.axes if axis.role == "feat"]
                                       + value_features[-1:], shared_role=operand_role(n, 1, roles))
            query_axis, key_axis = [axis for axis in probs.axes if axis.role == "pos"][-2:]
            count = checked_key_count(n, query_axis, key_axis, self.sizes(n.args[0], -2), self.sizes(n.args[0], -1),
                                      None)
            # the output has the queries' positions, not the values'
            return Value(self.g.attend(probs.tensor, v.tensor, n.name, keys=shown.keys, queries=shown.queries,
                                       key_count=count), probs.axes[:-1] + [v.axes[-1]])
        raise FrontendError(f"{n.name}: unsupported matmul pattern for a non-token physical layout")

    def batch_scores(self, n, a: Value, b: Value) -> Value:
        """``a @ b`` for per-example vectors a (batch, F) and b (F, batch), e.g. CLIP's in-batch logits: each example's
        scores against every example of the batch, read as the scores of one sequence whose positions are the batch's
        examples at its traced size (`IN_BATCH_SCORES`)."""
        if a.axes[1].dim != b.axes[0].dim:
            raise FrontendError(f"{n.name}: in-batch scores contract different features")
        batch = self.sizes(n.args[0], 0)
        if len(set(batch)) != 1:
            raise FrontendError(f"{n.name}: in-batch scores need one traced batch size, not {batch}")
        if b.physical_axes is not None:              # the executed transpose, undone
            b = Value(self.g.reshape(b.tensor, b.tensor.dims, n.name + "_keys_rows", order=(1, 0)), b.axes[::-1])
        sequences = []
        for value, role in ((a, "queries"), (b, "keys")):
            folded = self.g.reshape(value.tensor, value.tensor.dims, f"{n.name}_{role}_examples")
            folded.producer.attrs.update(physical_shape=(1, "infer", *value.tensor.dims), source_batch_axis=0)
            sequences.append(folded)
        scores = self.g.contract(*sequences, over=a.axes[1].dim, name=n.name, keys=ONE, queries=ONE)
        if IN_BATCH_SCORES not in self.g.stated:
            self.g.stated.append(IN_BATCH_SCORES)
        rows = self.g.reshape(scores, (), n.name + "_rows")
        rows.producer.attrs.update(physical_shape=("batch", "infer"), source_batch_axis=1)
        self.traced.layout_nodes[scores.name] = n.name          # the node's entries, before the rows' reshape
        return Value(rows, [Axis("batch"), Axis("pos", keys=True)])

    def broadcast_heads(self, n, args, i: int) -> tuple[int, ...]:
        """The size-1 position axes of attention operand ``i`` ahead of its (position, feature) pair that broadcast
        against a query feature axis (numpy broadcasting: they take the query's axis, so they are copies of it)."""
        x, offset = args[i], len(args[0].axes) - len(args[i].axes)
        return tuple(k for k in range(len(x.axes) - 2)
                     if x.axes[k].role == "pos" and set(self.sizes(n.args[i], k)) == {1} and 0 <= k + offset
                     and args[0].axes[k + offset].role == "feat" and set(self.sizes(n.args[0], k + offset)) != {1})

    def sdpa(self, n, args) -> Value:
        """Lower scaled dot-product attention to a contraction, masked softmax, and attend."""
        if len(n.args) < 3:
            raise FrontendError(f"{n.name}: scaled_dot_product_attention's query, key and value passed by keyword are "
                                "not supported")
        enable_gqa = self.literal(n, 7, "enable_gqa", False)
        if len(set(enable_gqa)) != 1 or not all(type(value) is bool for value in enable_gqa):
            raise FrontendError(f"{n.name}: scaled_dot_product_attention enable_gqa must be one fixed boolean")

        # an axis every operand gained as an inserted size 1 ahead of its (position, feature) pair is one head: the
        # attention runs without it, as attention with no head axis
        single = [j for j in range(-len(args[0].axes), -2)
                  if all(len(x.axes) >= -j and x.axes[j].role == "pos" and x.axes[j].inserted for x in args[:3])]
        q = self.attention_operand(n, args[0], n.args[0], "_operand0", positions=1,
                                   singleton_indices=[len(args[0].axes) + j for j in single])
        if enable_gqa[0]:
            q_heads = self.sizes(n.args[0], -3)
            k_heads = self.sizes(n.args[1], -3)
            v_heads = self.sizes(n.args[2], -3)
            for heads in zip(q_heads, k_heads, v_heads):
                _validate_gqa_heads(n.name, *heads)
        key_singleton_heads = ((len(args[1].axes) - 3,) if enable_gqa[0] else self.broadcast_heads(n, args, 1))
        value_singleton_heads = ((len(args[2].axes) - 3,) if enable_gqa[0] else self.broadcast_heads(n, args, 2))
        key_singles, value_singles = ([len(args[i].axes) + j for j in single] for i in (1, 2))
        query_features = [axis for axis in q.axes if axis.role == "feat"]
        k_features = [axis for axis in args[1].axes if axis.role == "feat"]
        v_features = [axis for axis in args[2].axes if axis.role == "feat"]
        rates = self.literal(n, 4, "dropout_p", 0.0)         # SDPA always applies dropout when nonzero
        roles, obstacle = usable_roles(n, dropout_p=rates)
        k = self.attention_operand(n, args[1], n.args[1], "_key", positions=1,
                                   singleton_indices=(*key_singleton_heads, *key_singles),
                                   target_features=query_features[:-1] + k_features[-1:]
                                   if enable_gqa[0] or key_singleton_heads else None,
                                   grouped=enable_gqa[0], shared_role=operand_role(n, 1, roles))
        v = self.attention_operand(n, args[2], n.args[2], "_value", positions=1,
                                   singleton_indices=(*value_singleton_heads, *value_singles),
                                   target_features=query_features[:-1] + v_features[-1:]
                                   if enable_gqa[0] or value_singleton_heads else None,
                                   grouped=enable_gqa[0], shared_role=operand_role(n, 2, roles))
        query_sizes = self.sizes(n.args[0], -2)
        key_sizes = self.sizes(n.args[1], -2)
        causal = bool(node_argument(n, "is_causal", 5, False))
        attn_mask, bias = node_argument(n, "attn_mask", 3), None
        if isinstance(attn_mask, fx.Node) and self.val(attn_mask).kind == "gathered":
            # a learned score bias, its masked entries filled with -inf or the dtype's lowest value: exp underflows to
            # exactly 0 there for any finite score, as at -inf
            lowest = torch.finfo(self.records[0][attn_mask.name].dtype).min
            bias, attn_mask, fills = self.score_bias(n, self.val(attn_mask), args[0].axes[:-1] + [Axis("pos")],
                                                     [shape[:-1] + (keys,) for shape, keys
                                                      in zip(self.shapes(n.args[0]), key_sizes)])
            if any(torch.any((fill != float("-inf")) & (fill != lowest)) for fill in fills):
                raise FrontendError(f"{n.name}: a score bias with finite fixed entries (a finite additive bias) needs "
                                    "a fixed-table score rule")
            attn_mask = tuple(attn_mask)
        mask, mask_count, attending = self.attention_mask(n, attn_mask, query_sizes, key_sizes,
                                                          true_means_visible=True, is_causal=causal)
        if causal:
            if mask != "none":
                raise FrontendError(f"{n.name}: is_causal cannot be combined with an explicit attention mask")
            mask = "causal"
        heads = self.sizes(n.args[0], -1)
        scales = self.literal(n, 6, "scale")              # as each build traced it
        cs = tuple(1 / math.sqrt(h) if s is None else s for s, h in zip(scales, heads))
        attended, _ = self.attention(n, q.tensor, k.tensor, v.tensor, q.axes[-1].dim,
                                     q.axes[:-1] + [v.axes[-1]], tuple(float(value) for value in cs),
                                     mask=mask, mask_count=mask_count, attending=attending,
                                     keys=self.factor(*key_sizes), dropout=rates,
                                     training=[True] * len(rates), prefix=n.name, output_name=n.name,
                                     attention_layout=False, query_axis=position_axis(n, q),
                                     key_axis=position_axis(n, k), query_sizes=query_sizes, key_sizes=key_sizes,
                                     bias=bias, roles=op_roles(n, roles), obstacle=obstacle)
        return self.reinserted(n, attended, [len(args[0].axes) + j for j in single], args[0].axes)

    def reinserted(self, n, x: Value, ks: list[int], like: list[Axis]) -> Value:
        """``x`` with the inserted size-1 axes ``ks`` of ``like`` put back, as executed at ``n``."""
        if not ks:
            return x
        axes = list(x.axes)
        for k in ks:
            axes.insert(k, like[k])
        stored = x.physical_axes if x.physical_axes is not None else list(x.storage_axes)
        if stored != [axis.role for axis in x.axes]:
            raise FrontendError(f"{n.name}: an output stored as {stored} cannot take back its inserted size-1 axes")
        output = self.g.reshape(x.tensor, x.tensor.dims, n.name + "_inserted")
        output.producer.attrs["source_batch_axis"] = stored.index("batch")
        output.producer.attrs["physical_shape"] = tuple(self.physical_shape(n, axes))
        return Value(output, axes, physical_axes=[axis.role for axis in axes])

    def runtime_expression(self, value):
        """A reshape size ``value``'s runtime extent (`runtime_extent`), or an integer expression of such extents and
        literals (`SELECTOR_OPERATIONS`, negation) as a count expression; None otherwise."""
        direct = self.runtime_extent(value)
        if direct is not None:
            return direct
        if not isinstance(value, fx.Node) or not value.args:
            return None
        operation = ("neg" if value.target is operator.neg and len(value.args) == 1
                     else SELECTOR_OPERATIONS.get(value.target) if len(value.args) == 2 else None)
        if operation is None:
            return None
        operands = [self.runtime_expression(arg) if isinstance(arg, fx.Node) else arg for arg in value.args]
        if any(operand is None for operand in operands):
            return None
        if operation == "neg":
            return ("mul", operands[0], -1)
        if operation == "sub":
            return ("add", operands[0], ("mul", operands[1], -1))
        return (operation, *operands)

    def reshape(self, n, x: Value) -> Value:
        """Regroup axes. Input and output axes are matched into groups with equal size products
        (at both widths); each group's output axes take the role of the group's largest input
        axis. So splitting heads keeps features, token merge (2x2 positions folded with the
        channels) gives features, and token split (features unfolded next to positions) gives
        positions again; ``x.unflatten(dim, sizes)`` keeps the other axes."""
        if self.shapes(n) == self.shapes(n.args[0]) and x.physical_axes is None \
                and x.part_roles() == x.storage_axes:
            return x                            # the identity, e.g. flattened token rows flattened again
        shape_args = n.args[1:] or tuple(n.kwargs[k] for k in ("shape", "size") if k in n.kwargs)   # x.reshape(shape=)
        if len(shape_args) == 1 and isinstance(shape_args[0], fx.Node) and shape_args[0].target is torch.Size:
            shape_args = shape_args[0].args     # a torch.Size built from sizes, e.g. x.size()[:-1] + (n,)
        if len(shape_args) == 1 and isinstance(shape_args[0], (tuple, list)):
            shape_args = shape_args[0]

        ins = list(zip(*self.shapes(n.args[0])))
        outs = list(zip(*self.shapes(n)))
        whole_shape = shape_args[0] if len(shape_args) == 1 and isinstance(shape_args[0], fx.Node) else None
        whole_source = None
        if (whole_shape is not None and whole_shape.target is getattr
                and len(whole_shape.args) == 2 and whole_shape.args[1] == "shape"):
            whole_source = whole_shape.args[0]
        elif (whole_shape is not None and whole_shape.op == "call_method"
              and whole_shape.target == "size" and len(whole_shape.args) == 1):
            whole_source = whole_shape.args[0]
        shaped = self.values.get(whole_source.name) if isinstance(whole_source, fx.Node) else None
        if op_key(n) == "unflatten":            # x.unflatten(dim, sizes): the other axes kept as they are
            dim, sizes = node_argument(n, "dim", 1) % len(ins), node_argument(n, "sizes", 2)
            if isinstance(sizes, fx.Node):      # off a traced shape (``y.shape[-2:]``): features have no runtime extent
                if x.axes[dim].role != "feat":
                    raise FrontendError(f"{n.name}: unflatten sizes read off a traced shape split a {x.axes[dim].role} "
                                        "axis; give them as ints")
                sizes = (None,) * (len(outs) - len(ins) + 1)
            sizes = tuple(sizes)
            shape_args = (None,) * dim + sizes + (None,) * (len(ins) - dim - 1)
            runtime_shape = [axis.runtime_position for axis in x.axes[:dim]] + [
                None if size is None else self.runtime_expression(size) for size in sizes] + [
                axis.runtime_position for axis in x.axes[dim + 1:]]
        elif isinstance(shaped, Value) and len(shaped.axes) == len(outs):
            shape_args = (None,) * len(outs)
            runtime_shape = [axis.runtime_position for axis in shaped.axes]
        else:
            runtime_shape = [self.runtime_expression(size) for size in shape_args]
        one = tuple([1] * len(self.records))
        mul = lambda p, q: [x * y for x, y in zip(p, q)]  # noqa: E731
        order = lambda p: tuple(reversed(p))              # noqa: E731
        axes, i, j, flattened, folded = [], 0, 0, False, []
        while i < len(ins) or j < len(outs):
            if i < len(ins) and ins[i] == one and (j >= len(outs) or outs[j] != one):
                if x.axes[i].role == "pos" and not fixed_extent(x.axes[i]):
                    raise FrontendError(f"{n.name}: a position axis of traced extent 1 whose extent is not fixed "
                                        f"({lineage(x.axes[i].runtime_position)} lineage: e.g. one window at the "
                                        "traced size) is merged away; trace at an input size where it exceeds 1")
                i += 1
                continue
            # a traced size-1 output is a new axis unless its extent reads a runtime extent (a split, e.g. one window)
            if j < len(outs) and outs[j] == one and (i >= len(ins) or ins[i] != one) and (
                    i >= len(ins) or j >= len(runtime_shape) or runtime_shape[j] is None):
                axes.append(Axis("pos", inserted=True))
                j += 1
                continue
            group_in, group_out = [i], [j]
            p_in, p_out = list(ins[i]), list(outs[j])
            while p_in != p_out:
                if order(p_in) < order(p_out):
                    i += 1
                    group_in.append(i)
                    p_in = mul(p_in, ins[i])
                else:
                    j += 1
                    group_out.append(j)
                    p_out = mul(p_out, outs[j])
            parts = [x.axes[k] for k in group_in]
            if (x.kind == "float" and len(group_out) == 1 and len(parts) > 1 and parts[0].role == "batch"
                    and parts[0].merged is None
                    and all(axis.role == "pos" and axis.merged is None for axis in parts[1:])):
                # keys flattened into the batch axis have no loss role
                keys = None if any(axis.keys and ins[k] != one for axis, k in zip(parts, group_in)) else False
                axes.append(Axis("batch", merged=tuple((axis, ins[k]) for axis, k in zip(parts, group_in)), keys=keys))
                flattened = True
                i, j = i + 1, j + 1
                continue
            if (len(group_in) == 1 and parts[0].merged is not None
                    and [outs[k] for k in group_out] == [size for _, size in parts[0].merged]):
                axes += [axis for axis, _ in parts[0].merged]
                flattened = True
                i, j = i + 1, j + 1
                continue
            # the role of the parts that grow between builds; among fixed parts only, the largest's
            grown = {x.axes[k].role for k in group_in if len(set(ins[k])) > 1}
            role = grown.pop() if len(grown) == 1 else x.axes[max(group_in, key=lambda k: order(ins[k]))].role
            # every part a feature or a fixed position: the group's extents are fixed
            fixed = all(axis.role == "feat" or axis.role == "pos" and fixed_extent(axis) for axis in parts)
            if role not in ("batch", "pos") and not fixed:
                raise FrontendError(f"{n.name}: flattening into features a batch axis or a position axis whose extent "
                                    "is not fixed (read at runtime, or of unknown lineage) is not modelled (only a "
                                    "fixed block of positions folds): it regroups the axes "
                                    f"{[f'{x.axes[k].role} {ins[k][0]}' for k in group_in]} into axes of sizes "
                                    f"{[outs[k][0] for k in group_out]}")
            positions = [k for k in group_in if x.axes[k].role == "pos" and ins[k] != one]
            if role == "feat" and positions:
                folded += group_in      # fixed positions folded into features, as `flatten` folds them
            runtime_inputs = [k for k in group_in if lineage(x.axes[k].runtime_position) == RUNTIME]
            unknown = any(axis.role == "pos" and not axis.inserted and lineage(axis.runtime_position) == UNKNOWN
                          for axis in parts)
            runtime_outputs = {k: runtime_shape[k] for k in group_out
                               if runtime_inputs and runtime_shape[k] is not None}
            inferred_outputs = [k for k in group_out
                                if isinstance(shape_args[k], int) and shape_args[k] == -1]
            if runtime_inputs and not runtime_outputs and len(inferred_outputs) == 1 and not unknown:
                # the inferred extent: the merged inputs' over the other outputs'
                fixed_sizes = [ins[k] for k in group_in if k not in runtime_inputs]
                divisors = [outs[k] for k in group_out if k != inferred_outputs[0]]
                if len({Fraction(math.prod(sizes[b] for sizes in fixed_sizes),
                                 math.prod(sizes[b] for sizes in divisors))
                        for b in range(len(self.records))}) != 1:
                    raise FrontendError(f"{n.name}: reshape infers an extent merged with a runtime position axis, "
                                        "times the merged fixed axes over the other outputs, a ratio that differs "
                                        "between the traced builds, so no one runtime expression gives it")
                extents = [x.axes[k].runtime_position if k in runtime_inputs else ins[k][0] for k in group_in]
                extent = extents[0] if len(extents) == 1 else ("mul", *extents)
                others = math.prod(outs[k][0] for k in group_out if k != inferred_outputs[0])
                runtime_outputs = {inferred_outputs[0]: extent if others == 1 else ("floordiv", extent, others)}
            elif x.kind == "ids":
                runtime_outputs = {}
            elif (runtime_inputs and not runtime_outputs
                  and (len(group_out) > 1 or any(x.axes[k].role != "pos" for k in group_in))):
                raise FrontendError(
                    f"{n.name}: reshape regroups a runtime position axis (traced sizes "
                    f"{[ins[k][0] for k in group_in]} into {[outs[k][0] for k in group_out]}) into extents it does not "
                    "read from the runtime extents (literal sizes, or an expression other than products and floor "
                    "quotients of tensor sizes, e.g. int(T ** 0.5)); write each from the input's sizes (e.g. an "
                    "unpatchify's grid as x.shape[-2] // patch)")
            if role == "pos" and positions and fixed:      # a literal only where every part is fixed
                runtime_outputs = {k: outs[k][0] for k in group_out if len(set(outs[k])) == 1}
            elif role == "pos" and runtime_outputs and not unknown:     # a literal beside the runtime outputs
                runtime_outputs |= {k: shape_args[k] for k in group_out if k not in runtime_outputs
                                    and type(shape_args[k]) is int and shape_args[k] > 0 and len(set(outs[k])) == 1}
            kept = x.axes[group_in[0]].merged if len(group_in) == len(group_out) == 1 else None   # rows kept whole
            axes += [Axis(role, self.dim(*outs[k]) if role == "feat" else None,
                         runtime_position=runtime_outputs.get(k), merged=kept) for k in group_out]
            i, j = i + 1, j + 1
        if flattened and any(axis.merged and any(other.role == "pos" for other in value)
                             for value in (axes, x.axes) for axis in value):
            return self.regroup_rows(n, x, axes)
        if flattened:
            # tokens flattened into rows (or restored) for row-wise maps: the executor keeps its layout
            tokens = max(axes, x.axes, key=len)
            roles = tuple(axis.role for role in ("batch", "pos", "feat") for axis in tokens if axis.role == role)
            if self.feat_dims(axes) != self.feat_dims(x.axes) or x.storage_axes != roles \
                    or x.physical_axes not in (None, list(roles)):
                raise FrontendError(f"{n.name}: flattening batch and positions needs a canonical token layout "
                                    "with unchanged features")
            return replace(x, axes=axes)
        if folded:
            return self.fold_positions(n, x, folded, axes)
        return self.regroup(n, x, axes)

    def regroup_rows(self, n, x: Value, axes: list[Axis]) -> Value:
        """Positions merged into the batch beside positions kept (or split back out of it), e.g. Swin's window
        partition (windows join the batch, in-window positions stay positions): the position-reading ops after it read
        the executed rows, so the regroup is executed, the batch's extent inferred."""
        if self.feat_dims(axes) != self.feat_dims(x.axes):
            raise FrontendError(f"{n.name}: merging positions into the batch while changing features is not supported")
        x = self.position_layout(n, x, n.args[0])
        output = self.g.reshape(x.tensor, x.tensor.dims, n.name)
        output.producer.attrs["physical_shape"] = tuple("infer" if axis.role == "batch" else extent
                                                        for axis, extent in zip(axes, self.physical_shape(n, axes)))
        roles = [axis.role for axis in axes]
        result = Value(output, axes, storage_axes=tuple(roles))       # executed as is: the merged rows are one axis
        if not self.standard_layout(result):
            result.physical_axes = roles
        return result

    def regroup(self, n, x: Value, axes: list[Axis], select: dict | None = None) -> Value:
        if x.kind == "ids":
            roles = [axis.role for axis in axes]
            canonical = roles == ["batch", "pos"] or (x.encoding == POSITION_INDEX
                and all(role == "pos" for role in roles)
                and sum(any(size != 1 for size in self.sizes(n, k)) for k in range(len(axes))) == 1)
            if select is not None or not canonical:
                return Value(None, [], "feature_map")    # no longer ids an embedding can read
            return replace(x, axes=axes)
        batch_axis = next((k for k, axis in enumerate(axes) if axis.role == "batch"), None)
        if (x.tensor is not None and x.physical_axes is None and select is None and axes != x.axes
                and batch_axis not in (None, 0)):
            x = self.materialize_layout(n, x, n.args[0])
        new = self.feat_dims(axes)
        positions = sum(axis.role == "pos" for axis in axes)
        source_positions = sum(axis.role == "pos" for axis in x.axes)
        split_positions = ((self.standard_layout(x) or positions > source_positions) and positions > 1
                           and sum(self.sizes(n, k)[0] > 1 for k, axis in enumerate(axes) if axis.role == "pos") > 1)
        physical = x.physical_axes is not None or source_positions == 0 or split_positions
        spatial = (x.tensor is not None and select is None and physical and positions
                   and (source_positions != 1 or positions > 1))
        same_features = new == self.feat_dims(x.axes)
        physical_change = (x.tensor is not None and same_features and (len(axes) != len(x.storage_axes)
                           or x.physical_axes is not None
                           and tuple(self.shapes(n)[0]) != tuple(self.shapes(n.args[0])[0])))
        if spatial or physical_change:
            x = self.position_layout(n, x, n.args[0])
            self.fixed_count(n, [k for k, axis in enumerate(axes) if axis.role == "pos"], n.name)
            output = self.g.reshape(x.tensor, new, n.name)
            if x.physical_axes is not None:     # the executed layout this regroup reads (a conv output's is unrecorded)
                output.producer.attrs["source_shape"] = tuple(self.physical_shape(n.args[0], x.axes))
            output.producer.attrs["source_batch_axis"] = (x.physical_axes.index("batch")
                if x.physical_axes is not None else 0)
            shape = self.physical_shape(n, axes)
            output.producer.attrs["physical_shape"] = tuple(shape)
            result = Value(output, axes)
            if not self.standard_layout(result):
                result.physical_axes = [axis.role for axis in axes]
            return result
        if same_features:
            return replace(x, axes=axes)
        if x.physical_axes is not None:
            return self.regroup_features(n, x, axes)
        if select is None and sum((d.size for d in new), ONE) == x.tensor.size:
            return Value(self.g.reshape(x.tensor, new, n.name), axes)
        return Value(self.g.slice(x.tensor, new, n.name, select), axes)   # e.g. positions folded into features

    def regroup_features(self, n, x: Value, axes: list[Axis]) -> Value:
        """A reshape of a tensor in a recorded executed layout that changes its features (e.g. a head split, in token or
        conv layout): where each contiguous run of feature axes regroups within itself, the canonical (batch,
        positions, features) order's feature regroup; refused where it mixes features with the batch or positions."""
        def runs(node, value_axes):
            items = []
            for k, axis in enumerate(value_axes):
                sizes = self.sizes(node, k)
                if axis.role == "feat" and items and items[-1][0] == "feat":
                    items[-1] = ("feat", tuple(a * b for a, b in zip(items[-1][1], sizes)))
                else:
                    items.append((axis.role, sizes))
            return items
        before, after = runs(n.args[0], x.axes), runs(n, axes)
        if before != after:
            ins, outs = self.shapes(n.args[0])[0], self.shapes(n)[0]
            i = j = 0
            while i < len(ins) and j < len(outs):       # the reshape's groups of axes with equal size products
                group_in, group_out = [i], [j]
                while math.prod(ins[k] for k in group_in) != math.prod(outs[k] for k in group_out):
                    if math.prod(ins[k] for k in group_in) < math.prod(outs[k] for k in group_out):
                        group_in.append(group_in[-1] + 1)
                    else:
                        group_out.append(group_out[-1] + 1)
                roles = {x.axes[k].role for k in group_in if ins[k] != 1}
                if len(roles) > 1:
                    raise FrontendError(
                        f"{n.name}: reshape regroups the axes {[f'{x.axes[k].role} {ins[k]}' for k in group_in]} of a "
                        f"recorded physical layout {x.physical_axes} into axes of sizes "
                        f"{[outs[k] for k in group_out]}: {' with '.join(sorted(roles))} mix (a redistribution of "
                        "entries the frontend does not model)")
                i, j = group_in[-1] + 1, group_out[-1] + 1
            raise FrontendError(f"{n.name}: reshape turns the axes {[axis.role for axis in x.axes]} of a recorded "
                                f"physical layout into {[axis.role for axis in axes]}, not a regroup of features only")
        order = [k for role in ("batch", "pos", "feat") for k, stored in enumerate(x.physical_axes) if stored == role]
        tensor = x.tensor
        if order != list(range(len(order))):      # executed as the canonical (batch, positions, features) first
            tensor = self.g.reshape(tensor, tensor.dims, n.name + "_tokens", order=order)
        return Value(self.g.reshape(tensor, self.feat_dims(axes), n.name), axes)

    def kept_fraction(self, n, src, k: int, dim: Dim, starts: tuple, stops: tuple) -> tuple[Fraction, Fraction]:
        """Require identical fractional slice bounds across builds."""
        sizes = self.sizes(src, k)
        fractions = {(Fraction(a, s), Fraction(b, s)) for a, b, s in zip(starts, stops, sizes)}
        if len(fractions) != 1:
            raise FrontendError(f"{n.name}: the slice keeps a different part of its axis in different builds "
                                f"({sorted(fractions)}); only a fixed fraction of the axis is supported")
        lo, hi = fractions.pop()
        if dim is not None and dim.size.powers:
            units = self.g.counts.multiples
            units[dim.name] = math.lcm(units.get(dim.name, 1), lo.denominator, hi.denominator)
        return lo, hi

    def standard_layout(self, x: Value) -> bool:
        """Whether x is laid out as the executor's arrays: (batch, positions, *features)."""
        return [a.role for a in x.axes[:2]] == ["batch", "pos"] and all(a.role == "feat" for a in x.axes[2:])

    def permute(self, n, args) -> Value:
        x = args[0]
        order = _permutation_order(n, len(x.axes))
        axes = [x.axes[k] for k in order]
        new = self.feat_dims(axes)
        if x.physical_axes is None:
            feature_order = [k for k in order if x.axes[k].role == "feat"]
            original_features = [k for k, axis in enumerate(x.axes) if axis.role == "feat"]
            position_order = [k for k in order if x.axes[k].role == "pos"]
            original_positions = [k for k, axis in enumerate(x.axes) if axis.role == "pos"]
            if position_order != original_positions:
                raise FrontendError(f"{n.name}: position permutation requires a recorded physical layout")
            if feature_order != original_features:
                raise FrontendError(f"{n.name}: permutation reorders feature axes; physical execution is unsupported")
            if new == self.feat_dims(x.axes):
                return replace(x, axes=axes)
            return Value(self.g.reshape(x.tensor, new, n.name), axes)
        if order == list(range(len(order))):
            return x
        physical_axes = [x.physical_axes[k] for k in order]
        canonical = physical_axes[:2] == ["batch", "pos"] and all(role == "feat" for role in physical_axes[2:])
        return Value(self.g.reshape(x.tensor, new, n.name, order=order), axes,
                     physical_axes=None if canonical else physical_axes)

    def flatten(self, n, x: Value, start: int, end: int = -1) -> Value:
        """Merge axes start..end into one: positions only give one position axis (e.g. ViT's (B, C, H, W) ->
        (B, C, H * W)); features (with size-1 positions, e.g. after a global pool) give one feature axis."""
        start, end = start % len(x.axes), end % len(x.axes)
        group = x.axes[start:end + 1]
        after = x.axes[end + 1:]
        if all(a.role == "pos" for a in group):
            # an inserted singleton counts 1; any part of unknown lineage leaves the product unknown
            sources = [1 if a.inserted else a.runtime_position for a in group]
            runtime_position = None if None in sources else canonical_extent(("mul", *sources))
            # the keys alone stay keys; merged with other positions the axis is (query, key) pairs: no loss role
            spread = [k for k, a in enumerate(group) if any(size != 1 for size in self.sizes(n.args[0], start + k))]
            keys = (all(group[k].keys for k in spread) or None) if any(a.keys for a in group) else False
            return self.regroup(n, x, x.axes[:start]
                                + [Axis("pos", runtime_position=runtime_position, keys=keys)]
                                + after)
        sizes_in = self.shapes(n.args[0])[0]
        axes = x.axes[:start] + [Axis("feat", self.dim(*self.sizes(n, start)))] + after
        if any(a.role != "feat" and sizes_in[start + k] != 1 for k, a in enumerate(group)):
            return self.fold_positions(n, x, range(start, end + 1), axes)
        return self.regroup(n, x, axes)

    def fold_positions(self, n, x: Value, group, axes: list[Axis]) -> Value:
        """Position axes of fixed extent flattened with features (``group``: the flattened axes; a space-to-depth, e.g.
        Swin's patch merging): an executed regrouping, each output entry one input entry; the positions shrink by a
        fixed factor."""
        if any(x.axes[k].role != "feat" and (x.axes[k].role != "pos" or not fixed_extent(x.axes[k])
                                             or len(set(self.sizes(n.args[0], k))) != 1) for k in group):
            raise FrontendError(f"{n.name}: flattening into features a batch axis or a position axis whose extent "
                                "grows or is not fixed (read at runtime, or of unknown lineage) is not modelled (only "
                                "a fixed block of positions folds)")
        x = self.position_layout(n, x, n.args[0])
        if x.physical_axes is None:
            x = self.materialize_layout(n, x, n.args[0], force=True, suffix="_source")
        output = self.g.reshape(x.tensor, self.feat_dims(axes), n.name)
        output.producer.attrs.update(source_batch_axis=x.physical_axes.index("batch"),
                                     physical_shape=tuple(self.physical_shape(n, axes)))
        result = Value(output, axes)
        if not self.standard_layout(result):
            result.physical_axes = [axis.role for axis in axes]
        return result

    def objective_reduction(self, n, x: Value, dims, keep: bool, operation: str) -> Value:
        """A mean or sum over every axis of ``x``, the batch's included: the module's traced objective, folded into the
        loss boundary ``x`` as its value's reductions (`Graph.loss`); the module returns it and nothing reads it."""
        if keep or operation not in REDUCTIONS or set(dims) != set(range(len(x.axes))):
            raise FrontendError(f"{n.name}: a reduction over the batch axis is the module's objective: a mean or sum "
                                "over every axis, returned")
        roles = {axis.role for axis in x.axes}
        return replace(x, kind="objective", objective=Objective(
            "value", operation if "feat" in roles else None, operation if "pos" in roles else None, operation))

    def boundary_objective(self, value: Value) -> Objective:
        """The returned loss boundary's objective: `trace`'s, with what the module traces of it (a reduction over every
        axis, the batch's included: its loss and reductions) filled in; a disagreement raises."""
        traced = value.objective if value.kind == "objective" else Objective()
        declared, merged = self.objective or Objective(), {}
        for item in fields(Objective):
            mine, theirs = getattr(declared, item.name), getattr(traced, item.name)
            if None not in (mine, theirs) and mine != theirs:
                raise FrontendError(f"output: the objective declares {item.name} {mine!r}, the module traces "
                                    f"{theirs!r}")
            merged[item.name] = theirs if theirs is not None else mine
        return Objective(**merged)

    def reduction(self, n, args, operation: str) -> Value:
        x = self.position_layout(n, args[0], n.args[0])
        dimensions = self.literal(n, 1, "dim")
        keeps = self.literal(n, 2, "keepdim", False)
        dtypes = self.literal(n, None, "dtype")
        input_dtypes = [record[n.args[0].name].dtype for record in self.records]
        if any(dtype != dtypes[0] for dtype in dtypes[1:]):
            raise FrontendError(f"{n.name}: {operation} dtype differs between builds")
        if any(dtype is not None and dtype != input_dtype for dtype, input_dtype in zip(dtypes, input_dtypes)):
            raise FrontendError(f"{n.name}: {operation} dtype must equal the input dtype")
        normalized = [tuple(range(len(x.axes))) if dim is None or dim == () or dim == []
                      else (dim,) if isinstance(dim, int) else tuple(dim) for dim in dimensions]
        normalized = [tuple(d % len(x.axes) for d in dims) for dims in normalized]
        if any(dims != normalized[0] for dims in normalized[1:]) or any(keep != keeps[0] for keep in keeps[1:]):
            raise FrontendError(f"{n.name}: {operation} configuration differs between builds")
        dims = normalized[0]
        if len(set(dims)) != len(dims):
            raise FrontendError(f"{n.name}: {operation} has duplicate reduction axes {dims}")
        if any(x.axes[d].role == "batch" for d in dims):
            return self.objective_reduction(n, x, dims, keeps[0], operation)
        roles = {x.axes[d].role for d in dims}
        if len(roles) != 1:
            raise FrontendError(f"{n.name}: mixed position and feature {operation} needs a joint reduction rule")
        keep = keeps[0]
        axes = [Axis(x.axes[k].role, self.dim(*(1 for _ in self.records)) if x.axes[k].role == "feat" else None)
                if keep and k in dims else a
                for k, a in enumerate(x.axes) if keep or k not in dims]
        input_shape = tuple("batch" if axis.role == "batch" else
                            self.dim(*self.sizes(n.args[0], k)).size if axis.role == "pos" else
                            self.dim(*self.sizes(n.args[0], k)) for k, axis in enumerate(x.axes))
        x.tensor.layout = input_shape
        if roles == {"pos"}:
            try:
                output = self.g.position_reduce(x.tensor, n.name, dims, keepdim=keep, input_shape=input_shape,
                                              operation=operation)
            except (ValueError, DerivationError) as exc:
                raise FrontendError(str(exc)) from exc
        else:
            reduced = tuple(x.axes[d].dim for d in dims)
            output = self.g.feature_reduce(x.tensor, reduced, self.feat_dims(axes), n.name,
                                           operation, dims, keep)
        output.layout = tuple("batch" if axis.role == "batch" else
                              self.dim(*self.sizes(n, k)).size if axis.role == "pos" else axis.dim
                              for k, axis in enumerate(axes))
        return Value(output, axes, physical_axes=[axis.role for axis in axes])

    def fixed_count(self, node, axes, what: str) -> None:
        """Reject pooled counts that vary across builds."""
        sizes = {tuple(shape[k] for k in axes) for shape in self.shapes(node)}
        if len(sizes) > 1:
            raise FrontendError(f"{what}: pools over positions whose number differs between builds {sorted(sizes)}; "
                                "a pooled count that grows with a scaling axis is not modelled")

    def spatial_unfold(self, node, x: Value, config: dict, what: str) -> Value:
        """Represent PyTorch's two-dimensional im2col gather without freezing spatial extents."""
        if [axis.role for axis in x.axes] != ["batch", "feat", "pos", "pos"]:
            raise FrontendError(f"{what}: unfold requires (batch, channel, height, width) axis roles")
        if any(value <= 0 for name in ("kernel_size", "dilation", "stride") for value in config[name]):
            raise FrontendError(f"{what}: unfold kernel size, dilation, and stride must be positive")
        if any(value < 0 for value in config["padding"]):
            raise FrontendError(f"{what}: unfold padding must be nonnegative")
        kernel = config["kernel_size"]

        def extent(source, axis):
            return ("conv", source, kernel[axis], config["stride"][axis], config["padding"][axis],
                    config["dilation"][axis])
        for shape in self.shapes(node.args[0]):
            for axis in range(2):
                if count_value(extent(shape[axis + 2], axis), None) <= 0:
                    raise FrontendError(f"{what}: unfold produces a nonpositive spatial extent")
        if x.physical_axes is None:
            x = self.materialize_layout(node, x, node.args[0], force=True)
        elif x.tensor.physical_layout is None:
            x.tensor.layout = tuple(self.physical_shape(node.args[0], x.axes))
        taps = self.dim(*([math.prod(kernel)] * len(self.records)))
        output_feature = self.dim(*self.sizes(node, 1))
        sources = [x.axes[k].runtime_position for k in (2, 3)]
        position = None if None in sources else ("mul", *[extent(source, axis) for axis, source in enumerate(sources)])
        gathered = self.g.unfold(x.tensor, x.tensor.dims + (taps,), node.name + "_gather",
                                 {"kind": "spatial", **config})
        output = self.g.reshape(gathered, (output_feature,), node.name)
        output.producer.attrs["physical_identity"] = True
        if gathered.physical_layout is not None:
            output.layout = ("batch", output_feature, gathered.physical_layout[-1])
        self.traced.tensor_nodes[gathered.name] = node.name
        return Value(output, [Axis("batch"), Axis("feat", output_feature),
                              Axis("pos", runtime_position=position)],
                     physical_axes=["batch", "feat", "pos"])

    def tensor_unfold(self, node, x: Value) -> Value:
        """Represent a sliding-window view along one physical position dimension."""
        dimensions = self.literal(node, 1, "dimension")
        sizes = self.literal(node, 2, "size")
        steps = self.literal(node, 3, "step")
        ranks = [len(record[node.args[0].name].shape) for record in self.records]
        normalized = tuple(dimension % rank for dimension, rank in zip(dimensions, ranks))
        if len(set(zip(normalized, sizes, steps))) != 1:
            raise FrontendError(f"{node.name}: Tensor.unfold configuration differs between builds")
        dimension, size, step = normalized[0], sizes[0], steps[0]
        if x.axes[dimension].role != "pos":
            raise FrontendError(
                f"{node.name}: Tensor.unfold has no scaling rule for a {x.axes[dimension].role} axis")
        if size <= 0 or step <= 0:
            raise FrontendError(f"{node.name}: Tensor.unfold size and step must be positive")
        if x.physical_axes is None:
            x = self.materialize_layout(node, x, node.args[0], force=True)
        axes = list(x.axes)
        source = axes[dimension].runtime_position
        extent = None if source is None else ("add", ("floordiv", ("add", source, -size), step), 1)
        axes[dimension] = Axis("pos", runtime_position=extent)
        taps = self.dim(*([size] * len(self.records)))
        axes.append(Axis("feat", taps))
        output = self.g.unfold(x.tensor, x.tensor.dims + (taps,), node.name,
                               {"kind": "tensor", "dimension": dimension, "size": size, "step": step})
        return Value(output, axes, physical_axes=[axis.role for axis in axes])

    def pooling(self, node, x: Value, what: str) -> Value:
        """Validate and represent a module or functional spatial pool."""
        if [a.role for a in x.axes[1:]].count("feat") != 1 or x.axes[1].role != "feat":
            raise FrontendError(f"{what}: pooling an input whose channel axis is not its one feature axis")
        spatial = range(2, len(self.shapes(node)[0]))
        self.fixed_count(node.args[0], spatial, what)
        self.fixed_count(node, spatial, what)
        if node.op == "call_module":
            modules = [module[node.target] for module in self.modules]
            configs = [self.pool_config(module) for module in modules]
        else:
            configs = []
            for build, record in zip(self.groups[node.name], self.records):
                fx.map_arg((build.args[1:], build.kwargs),
                           lambda arg: self.reject_runtime_literal(arg, what))
                resolve = lambda arg: record[arg.name] if isinstance(arg, fx.Node) else arg
                args = fx.node.map_arg(build.args[1:], resolve)
                kwargs = fx.node.map_arg(build.kwargs, resolve)
                configs.append(self.pool_config(build.target, args, kwargs))
        if any(config != configs[0] for config in configs[1:]):
            raise FrontendError(f"{what}: pooling configuration differs between builds")
        if x.physical_axes is None:
            x = self.materialize_layout(node, x, node.args[0], force=True)
        output = self.g.spatial_pool(x.tensor, node.name, configs[0],
                                     input_shape=tuple("batch" if axis.role == "batch" else
                                                       self.dim(*self.sizes(node.args[0], k)).size
                                                       if axis.role == "pos" else
                                                       self.dim(*self.sizes(node.args[0], k))
                                                       for k, axis in enumerate(x.axes)),
                                     input_sizes=self.shapes(node.args[0])[0])
        physical_axes = None if x.physical_axes is None else list(x.physical_axes)
        config = configs[0]
        extents = []
        for axis, k in enumerate(spatial):
            source = x.axes[k].runtime_position
            if config["kind"].startswith("adaptive"):
                size = config["output_size"]
                size = size[axis] if isinstance(size, (tuple, list)) else size
                extent = source if size is None else size
            else:
                def component(name, default=None):
                    value = config.get(name, default)
                    return value[axis] if isinstance(value, (tuple, list)) else value

                extent = source
                if source is not None:
                    extent = ("pool", source, component("kernel_size"), component("stride"),
                              component("padding", 0), component("dilation", 1),
                              component("ceil_mode", False))
            extents.append(Axis("pos", runtime_position=extent))
        return Value(output, x.axes[:2]
                     + extents,
                     physical_axes=physical_axes)

    @staticmethod
    def pool_config(pool, args=(), kwargs=None) -> dict:
        """Return the arguments needed to execute a supported spatial pool."""
        kwargs = dict(kwargs or {})
        if isinstance(pool, nn.AdaptiveAvgPool2d) or pool is F.adaptive_avg_pool2d:
            output_size = pool.output_size if isinstance(pool, nn.Module) else (
                args[0] if args else kwargs.get("output_size"))
            return {"kind": "adaptive_avg", "output_size": output_size}
        if isinstance(pool, nn.AdaptiveMaxPool2d) or pool is F.adaptive_max_pool2d:
            indices = pool.return_indices if isinstance(pool, nn.Module) else (
                args[1] if len(args) > 1 else kwargs.get("return_indices", False))
            if indices:
                raise FrontendError("adaptive_max_pool2d returning indices is not supported")
            output_size = pool.output_size if isinstance(pool, nn.Module) else (
                args[0] if args else kwargs.get("output_size"))
            return {"kind": "adaptive_max", "output_size": output_size}
        names = ("kernel_size", "stride", "padding", "dilation", "ceil_mode")
        if isinstance(pool, nn.MaxPool2d):
            values = {name: getattr(pool, name) for name in names}
            if pool.return_indices:
                raise FrontendError("MaxPool2d returning indices is not supported")
            return {"kind": "max", **values}
        if pool is F.max_pool2d:
            defaults = (None, 0, 1, False)
            values = {name: (args[k] if k < len(args) else kwargs.get(name, defaults[k - 1]))
                      for k, name in enumerate(names)}
            values["stride"] = values["stride"] or values["kernel_size"]
            if (args[5] if len(args) > 5 else kwargs.get("return_indices", False)):
                raise FrontendError("max_pool2d returning indices is not supported")
            return {"kind": "max", **values}
        names = ("kernel_size", "stride", "padding", "ceil_mode", "count_include_pad", "divisor_override")
        if isinstance(pool, nn.AvgPool2d):
            return {"kind": "avg", **{name: getattr(pool, name) for name in names}}
        defaults = (None, 0, False, True, None)
        values = {name: (args[k] if k < len(args) else kwargs.get(name, defaults[k - 1]))
                  for k, name in enumerate(names)}
        values["stride"] = values["stride"] or values["kernel_size"]
        return {"kind": "avg", **values}

    def concat(self, n, nodes) -> Value | tuple:
        """Lower `torch.cat` over a feature or recorded physical axis. An operand empty in every build (e.g. an
        empty key/value cache) contributes nothing."""
        nodes = [node for node in nodes if not (isinstance(node, fx.Node) and all(
            isinstance(record[node.name], torch.Tensor) and record[node.name].numel() == 0
            for record in self.records))]
        if len(nodes) == 1:
            return self.val(nodes[0])
        pairs = [(node, self.val(node)) for node in nodes]
        pairs = [(node, v) for node, v in pairs if isinstance(v, Value)]
        floats = [v for _, v in pairs if v.kind == "float"]
        if not floats:
            raise FrontendError(f"{n.name}: concatenation without a computed tensor is not supported")
        x = floats[0]
        dimensions = self.literal(n, 1, "dim", 0)
        ranks = tuple(len(record[node.name].shape)
                      for node, record in zip(self.groups[n.name], self.records))
        if any(not isinstance(dim, int) or not -rank <= dim < rank
               for dim, rank in zip(dimensions, ranks)):
            raise FrontendError(f"{n.name}: concatenation dimension is invalid for ranks {ranks}: {dimensions}")
        if len(set(dimensions)) != 1:
            raise FrontendError(f"{n.name}: concatenation dimension differs between builds: {dimensions}")
        dimensions = tuple(dim % rank for dim, rank in zip(dimensions, ranks))
        dim = dimensions[0]
        if x.axes[dim].role in ("batch", "pos"):
            # unlaid parts store the batch at axis 0 and one position axis, which the executor joins by default
            # (`_joined_axis`); any other axis is laid out
            unlaid = all(v.physical_axes is None for v in floats)
            batch = unlaid and x.axes[dim].role == "batch"
            joined = unlaid and x.axes[dim].role == "pos" and all(axis.role != "pos" for axis in x.axes[dim + 1:]) \
                and not any(v.axes[dim].inserted for v in floats)
            parts = [self.param_tensor(n, v, node, x) if v.kind == "param" else
                     self.position_layout(n, v, node, f"_part{k}") if v.kind == "float" and not (joined or batch) else v
                     for k, (node, v) in enumerate(pairs)]
            x = next(v for (_, original), v in zip(pairs, parts) if original.kind == "float")
            if any(v.kind != "float" or self.feat_dims(v.axes) != self.feat_dims(x.axes) for v in parts):
                raise FrontendError(f"{n.name}: concatenating along a physical axis tensors with different features")
            if any(len(v.axes) != len(x.axes) or any(a.role != b.role for a, b in zip(v.axes, x.axes))
                   for v in parts):
                raise FrontendError(f"{n.name}: concatenating tensors with different physical layouts")
            first_node = pairs[0][0]
            for axis in range(len(x.axes)):
                if axis != dim and any(self.sizes(node, axis) != self.sizes(first_node, axis)
                                       for node, _ in pairs[1:]):
                    raise FrontendError(f"{n.name}: non-concatenated physical axis {axis} differs between inputs")
            axes = list(x.axes)
            extents = []
            for (node, original), value in zip(pairs, parts):
                sizes = self.sizes(node, dim)
                # a parameter (e.g. a CLS token) has its own fixed extent, not the axes it was broadcast like
                if original.kind == "param":
                    extent = sizes[0] if len(set(sizes)) == 1 else None
                else:
                    extent = value.axes[dim].source_extent or value.axes[dim].runtime_position
                if extent is None and len(set(sizes)) != 1:
                    raise FrontendError(f"{n.name}: concatenated physical axis {dim} has no runtime source and "
                                        f"differs between builds {sizes}")
                extents.append(extent)
            total = None if None in extents else ("add", *extents)     # a part of unknown lineage: unknown
            axes[dim] = Axis(x.axes[dim].role, runtime_position=total if x.axes[dim].role == "pos" else None,
                             source_extent=total)
            execution_axis = None if joined else 0 if batch else dim
            tensor = self.g.concat([v.tensor for v in parts], x.tensor.dims, n.name, along="positions",
                                   physical_axis=execution_axis)
            physical_axes = list(x.physical_axes) if x.physical_axes is not None else None
            return Value(tensor, axes, physical_axes=physical_axes)
        pieces = self.concat_pieces(n, dim)
        if pieces is not None:
            return (PIECES, pieces)
        parts = [v for _, v in pairs]
        if any(v.kind != "float" for v in parts):
            raise FrontendError(f"{n.name}: concatenating a parameter or table along features is not supported")
        x = max(parts, key=lambda v: sum(axis.role == "pos" and not axis.inserted for axis in v.axes))
        roles = [axis.role for axis in x.axes]
        parts = [self.position_copies(n, node, v, roles, f"_part{k}") for k, (node, v) in enumerate(pairs)]
        if any([axis.role for axis in v.axes] != roles for v in parts):
            raise FrontendError(f"{n.name}: concatenating features of tensors whose axes differ in role "
                                f"({[[axis.role for axis in v.axes] for v in parts]})")
        physical = any(v.physical_axes is not None for v in parts)
        if physical:      # the executor joins features in token order
            positions = roles.count("pos")
            parts = [self.canonical_operand(n, v, f"_part{k}_canonical", positions=positions)
                     for k, v in enumerate(parts)]
        axes = list(x.axes)
        axes[dim] = Axis("feat", self.dim(*self.sizes(n, dim)))
        joined = Value(self.g.concat([p.tensor for p in parts], self.feat_dims(axes), n.name), axes)
        return self.materialize_layout(n, joined, n, force=True) if physical else joined

    def position_copies(self, n, node, v: Value, roles: list[str], suffix: str) -> Value:
        """A part ``v`` of a feature concatenation, as broadcast along the positions ``roles`` puts it on: an expand /
        repeat of inserted size-1 axes where the other parts have positions copies it along those positions (e.g. a
        node's features onto a pairwise grid), so it is its source executed with them as size-1 positions."""
        if op_key(node) not in ("expand", "repeat"):
            return v
        source = node.args[0]
        u = self.val(source)
        copied = [k for k in range(len(roles)) if self.sizes(source, k) != self.sizes(node, k)]
        if not (copied and isinstance(u, Value) and len(u.axes) == len(roles) and all(
                u.axes[k].inserted and u.axes[k].role == roles[k] == "pos" if k in copied else u.axes[k] == v.axes[k]
                for k in range(len(roles)))):
            return v
        return u if u.physical_axes is not None else self.materialize_layout(n, u, source, force=True, suffix=suffix)

    def copy_extents(self, n) -> dict[int, str]:
        """Certificate for the sizes of copy / broadcast ``n`` (`COPIES`), whatever their spelling: they read no model
        input's values (`value_free`), and with them replayed and its source sized at each step (`replays`; a source
        the replayed sizes do not fit, e.g. literal ones, as recorded) each output axis keeps its recorded extent,
        carries that of the source axis it aligns with (from the end), or follows the inputs' batch extent exactly
        (n -> 2n + 1 and n - 1) or their position extents alone. Returns the latter axes (from the end) with their
        role, "batch" or "pos", which the traced value must give them (`check_copy_roles`); refuses naming the axis
        otherwise."""
        if op_key(n) == "repeat_interleave" and "repeats" not in n.kwargs and len(n.args) < 2:
            raise FrontendError(f"{n.name}: repeat_interleave of counts alone has the sum of their values as its "
                                "length, which is not certified; write repeat_interleave(x, repeats, dim)")
        source, what = node_argument(n, "input", 0), f"{n.name}: the sizes of {op_key(n)}"
        counts = [m for m in _value_inputs(n) if m is not source]
        self.value_free(counts, what)
        if self.input_free(n):
            return {}
        inputs = [m for m in n.all_input_nodes if m is not source]
        shapes: dict[int, dict] = {}        # build -> extent -> (output shape, source shape) at each replay
        for k, (extent, _), values in self.replays(counts, inputs, what, shaped=[source]):
            node, record = self.groups[n.name][k], self.records[k]
            replayed = {**record, **{self.groups[m.name][k].name: value for m, value in zip(inputs, values)}}
            operand = self.groups[source.name][k]
            for x in (values[-1], record[operand.name]):
                try:
                    shape = _recorded_call(node, replayed, [operand], x).shape
                    shapes.setdefault(k, {}).setdefault(extent, []).append((shape, x.shape))
                    break
                except Exception:      # noqa: BLE001 - the next source, or the refusal below
                    continue
            else:
                raise FrontendError(f"{what}: {n.name} could not be replayed at other batch and position extents, so "
                                    "its sizes are not certified free of them")
        roles = {}
        for steps in shapes.values():
            [(out, src)] = steps[""]
            for j in range(-len(out), 0):
                changed = {extent for extent, points in steps.items() if extent and any(
                    o[j] != out[j] and not (len(src) >= -j and o[j] == s[j] and out[j] == src[j]) for o, s in points)}
                batch = [o[j] for o, _ in steps.get("batch", [])]
                role = ("batch" if changed == {"batch"} and batch == [2 * out[j] + 1, out[j] - 1][:len(batch)]
                        else "pos" if changed == {"position"} else None)
                if changed and (role is None or roles.setdefault(j, role) != role):
                    raise FrontendError(f"{what}: output axis {len(out) + j} is not the source's, a fixed count, the "
                                        f"batch axis or a position axis: it changes with the runtime "
                                        f"{' and '.join(sorted(changed))} extent, so its traced count would be baked "
                                        "in as Θ(1)")
        return roles

    def check_copy_roles(self, n) -> None:
        """The traced value of copy ``n`` gives each axis its certificate sized by an extent (`copy_extents`) that
        role; a value with no axes of its own (a parameter's or fixed table's copy) defers a batch axis to its uses
        (`check_batch_copies`) and refuses a position one, except a fixed table's: that is read at the runtime extents
        by its readers, like the position indices it is computed from (a mask's visibility law, `extent_free` for baked
        entries)."""
        value, rank = self.values[n.name], len(self.shapes(n)[0])
        for j, role in self.copy_roles[n.name].items():
            if isinstance(value, Value) and len(value.axes) == rank:
                if value.axes[j].role != role:
                    raise FrontendError(f"{n.name}: {op_key(n)} sizes output axis {rank + j} by the runtime "
                                        f"{'batch' if role == 'batch' else 'position'} extent, but it is traced as a "
                                        f"{value.axes[j].role} axis: its traced count would be baked in as Θ(1)")
            elif role == "batch":
                self.batch_copies.add((n, j))
            elif getattr(value, "kind", None) != "const":
                raise FrontendError(f"{n.name}: resolving a runtime position extent to its traced value is not "
                                    "supported")

    def batch_axes(self, n) -> list[int]:
        """The positions of ``n``'s traced value's batch axes (merged ones aside)."""
        value = self.values.get(n.name)
        if not isinstance(value, Value) or not all(isinstance(r[n.name], torch.Tensor) for r in self.records) or any(
                len(shape) != len(value.axes) for shape in self.shapes(n)):
            return []
        return [k for k, axis in enumerate(value.axes) if axis.role == "batch" and axis.merged is None]

    def batch_rows(self, n) -> list[tuple[int, ...]]:
        """Each batch axis' extent in every build, for each batch axis of ``n``'s traced value (merged ones aside)."""
        return [tuple(self.sizes(n, k)) for k in self.batch_axes(n)]

    def check_batch_rows(self, n) -> None:
        """Each batch axis of ``n``'s value holds, in every build, the rows of an operand's batch axis, or (a cat) the
        rows of operands holding disjoint inputs end to end: the batch rules read the rows as the step's independent
        examples, which a slice, a narrow, a step or a cat of a value with itself selects, drops or duplicates (the
        batch axes of one operand flattened together, every entry kept, hold their product). A
        contiguous slice of a batch is a part of it (`_Part`), carried through ops keeping its rows, which a cat
        rejoins: one whole's parts in order, end to end; a part used otherwise is refused. A cat of operands sharing
        examples is a stack of them, read only through a view of one operand's block (`unstack`). Records the
        inputs whose rows ``n`` holds (`batch_sources`)."""
        operands = []
        fx.map_arg((n.args, n.kwargs), operands.append)
        operands = [m for m in operands if m.name in self.batch_sources and isinstance(self.values[m.name], Value)]
        if n.op == "placeholder":
            self.batch_sources[n.name] = frozenset({n.name})
            return
        self.batch_sources[n.name] = frozenset().union(*(self.batch_sources[m.name] for m in operands))
        held = {rows for m in operands for rows in self.batch_rows(m)}
        if any(m.name in self.batch_stacks for m in operands):
            self.unstack(n, operands, held)
            return
        parts = [self.batch_parts.get(m.name) for m in operands if self.batch_rows(m)]
        if any(parts):
            self.join_parts(n, parts, held)
            return
        if not held:     # a fresh batch axis: a copy, certified by `check_batch_copies`
            return
        joined = [rows for m in operands for rows in self.batch_rows(m)[:1]]
        disjoint = sum(len(self.batch_sources[m.name]) for m in operands) == len(self.batch_sources[n.name])
        for rows in self.batch_rows(n):
            joins = op_key(n) in ("cat", "concat") and rows == tuple(map(sum, zip(*joined)))
            if joins and not disjoint and len(joined) == len(operands):
                starts = [tuple(map(sum, zip(*joined[:i]))) or (0,) * len(rows) for i in range(len(joined))]
                self.batch_stacks[n.name] = [(m.name, tuple(zip(start, map(sum, zip(start, block)))))
                                             for m, start, block in zip(operands, starts, joined)]
                continue
            if rows not in held and not (joins and disjoint) and not self.merged_rows(n, operands, rows):
                part = self.sliced(n, operands)
                if part is None:
                    raise self.rows_error(n, rows, held)
                self.batch_parts[n.name] = part

    def unstack(self, n, operands, held) -> None:
        """``n`` reading a batch cat of operands sharing examples (`batch_stacks`), whose rows repeat them: only a view
        of exactly one operand's block holds independent examples, that operand's."""
        part = self.sliced(n, operands)
        blocks = self.batch_stacks.get(operands[0].name, ()) if part is not None else ()
        source = next((m for m, ranges in blocks if ranges == part.ranges), None)
        if source is None:
            rows = (self.batch_rows(n) or [r for m in operands for r in self.batch_rows(m)])[0]
            raise self.rows_error(n, rows, held)
        self.batch_sources[n.name] = self.batch_sources[source]

    def merged_rows(self, n, operands, rows) -> bool:
        """Whether ``n`` flattens its one operand's batch axes into one of ``rows`` rows, their product, every entry
        kept: each row a tuple of their rows."""
        return (len(operands) == 1 and rows == tuple(map(math.prod, zip(*self.batch_rows(operands[0]))))
                and all(record[n.name].numel() == record[operands[0].name].numel() for record in self.records))

    @staticmethod
    def rows_error(n, rows, held) -> FrontendError:
        return FrontendError(f"{n.name}: {op_key(n) or n.target} leaves a batch axis with {rows} rows (one entry per "
                             f"build), where its operands hold {sorted(held)}: rows selected, dropped or duplicated "
                             "are not the step's independent examples the batch rules read")

    def sliced(self, n, operands) -> _Part | None:
        """``n``'s value as a part of its one batch operand's (`_Part`): a view of it in every build, holding a
        contiguous run of its rows on its one batch axis and all of every other axis; None otherwise."""
        if len(operands) != 1 or len(self.batch_axes(n)) != 1 or len(self.batch_axes(operands[0])) != 1:
            return None
        (m,), (k,), (j,) = operands, self.batch_axes(n), self.batch_axes(operands[0])
        ranges = []
        for record in self.records:
            part, whole = record[n.name], record[m.name]
            stride = whole.stride(j)
            offset = part.storage_offset() - whole.storage_offset()
            others = [(size, step) for i, (size, step) in enumerate(zip(part.shape, part.stride())) if i != k]
            if (part.untyped_storage().data_ptr() != whole.untyped_storage().data_ptr() or part.stride(k) != stride
                    or not stride or offset % stride or others != [(size, step) for i, (size, step)
                                                                   in enumerate(zip(whole.shape, whole.stride())) if i != j]):
                return None
            ranges.append((offset // stride, offset // stride + part.shape[k]))
        return _Part(m.name, tuple(ranges), tuple(self.sizes(m, j)))

    def join_parts(self, n, parts: list, held) -> None:
        """``n`` reading a batch part (`check_batch_rows`): a part too, holding the same rows as each batch operand
        (one part), or the whole a cat of one whole's parts end to end makes; refused otherwise (the output too: the
        loss reads wholes)."""
        rows, whole = (self.batch_rows(n) or [None])[0], parts[0]
        if None not in parts and len(set(parts)) == 1 and rows == tuple(b - a for a, b in whole.ranges):
            self.batch_parts[n.name] = whole
            return
        ends = [[end for _, end in part.ranges] for part in parts[:-1]] if None not in parts else None
        starts = [[start for start, _ in part.ranges] for part in parts[1:]] if None not in parts else None
        if (op_key(n) in ("cat", "concat") and ends is not None and len({part.whole for part in parts}) == 1
                and all(start == 0 for start, _ in parts[0].ranges) and ends == starts
                and [end for _, end in parts[-1].ranges] == list(whole.rows) and rows == whole.rows):
            self.batch_sources[n.name] = self.batch_sources[whole.whole]
            return
        raise self.rows_error(n, rows or tuple(b - a for a, b in next(filter(None, parts)).ranges), held)

    def check_batch_copies(self) -> None:
        """Each copy's axis deferred to its uses (`check_copy_roles`, `copy_axis`) is the batch axis of every use; a use
        that is itself a fixed or gathered table (no axes of its own, e.g. T5's mask merged into its position bias) is
        certified by its readers, as a fixed table's position copies are."""
        for n, k in self.batch_copies:
            for user in n.users:
                value = self.values.get(user.name)
                if size_read(user) or isinstance(value, Value) and value.kind in ("const", "gathered") \
                        and not value.axes:
                    continue
                if not (isinstance(value, Value) and len(value.axes) == len(self.shapes(user)[0]) >= -k
                        and value.axes[k].role == "batch"):
                    raise FrontendError(f"{n.name}: {op_key(n)} copies by the runtime batch extent along an axis "
                                        f"that {user.name} does not read as the batch: the traced count would be baked "
                                        "in as Θ(1)")

    def repeat(self, n, x: Value) -> Value:
        """repeat_interleave: repeated features keep their axis (a larger feature dim, e.g. grouped-query attention's
        key / value heads); a size-1 axis repeated is a new axis of copies (`copy_axis`)."""
        repeats = n.kwargs.get("repeats", n.args[1] if len(n.args) > 1 else None)
        self.carry(n, *(("kwargs", "repeats") if "repeats" in n.kwargs else ("args", 1)))   # the copies' sizes
        counts = self.records[0][repeats.name] if isinstance(repeats, fx.Node) else repeats
        dim = node_argument(n, "dim", 2)
        if isinstance(counts, torch.Tensor) and counts.numel() != 1:
            raise FrontendError(f"{n.name}: repeat_interleave with a tensor of repeats (each entry its own count) is "
                                "not supported")
        if dim is None and len(x.axes) != 1:
            raise FrontendError(f"{n.name}: repeat_interleave without dim flattens its input; flatten it first")
        axes = [Axis("feat", self.dim(*self.sizes(n, k))) if a.role == "feat"
                else self.copy_axis(n, x, k) if self.sizes(n.args[0], k) != self.sizes(n, k) else a
                for k, a in enumerate(x.axes)]
        return self.expand_copies(n, x, axes, n.args[0])

    def copies(self, n, x: Value) -> Value:
        """Tensor.expand / Tensor.repeat of a float tensor: size-1 axes (from unsqueeze or None indexing) copied to
        more entries become new feature axes of copies (`Graph.expand`), e.g. a residual stream copied into n
        streams, or one key per position shared by every head; other axes must keep their sizes."""
        if len(self.shapes(n.args[0])[0]) != len(self.shapes(n)[0]):
            raise FrontendError(f"{n.name}: expand / repeat that adds leading axes to a float tensor is not supported")
        axes = list(x.axes)
        if self.copy_roles[n.name] and self.implicit_broadcast(n):
            return self.broadcast_copy(n, x)        # copied to runtime extents only to be broadcast against them
        for k, a in enumerate(x.axes):
            if self.sizes(n.args[0], k) != self.sizes(n, k):
                if a.role == "feat" and any(size != 1 for size in self.sizes(n.args[0], k)):
                    raise FrontendError(f"{n.name}: Tensor.repeat tiles a feature axis (not each feature's copies); "
                                        "use repeat_interleave")
                # a size-1 feature axis: its one feature's copies (numpy broadcasting)
                axes[k] = Axis("feat", self.dim(*self.sizes(n, k))) if a.role == "feat" else self.copy_axis(n, x, k)
        new = self.feat_dims(axes)
        if new == self.feat_dims(x.axes):
            return replace(x, axes=axes)
        return self.expand_copies(n, x, axes, n.args[0])

    def expand_copies(self, n, x: Value, axes: list[Axis], source, suffix: str = "") -> Value:
        """Remove physical singleton positions (sizes read at ``source``) before expanding them into feature copies; the
        new axes of copies are the axes that become features (axis provenance, never their sizes); named ``n.name +
        suffix``."""
        name = n.name + suffix
        features = [k for k, axis in enumerate(axes) if axis.role == "feat"]
        new = tuple(j for j, k in enumerate(features) if x.axes[k].role != "feat")
        copied = [k for k, (before, after) in enumerate(zip(x.axes, axes))
                  if before.role == "pos" and after.role == "feat"]
        # executed as laid out: a recorded order, or (batch, its one position axis, features)
        if x.physical_axes is not None or copied and self.standard_layout(x):
            if not copied:
                return Value(self.g.expand(x.tensor, self.feat_dims(axes), name, new=new), axes,
                             physical_axes=list(x.physical_axes))
            if any(self.sizes(source, k)[0] != 1 for k in copied):
                raise FrontendError(f"{n.name}: copies require singleton position axes")
            kept = [k for k in range(len(x.axes)) if k not in copied]
            remaining = [x.axes[k].role for k in kept]
            tensor = self.g.reshape(x.tensor, self.feat_dims(x.axes), name + "_copies_source")
            tensor.producer.attrs["source_batch_axis"] = 0
            tensor.producer.attrs["physical_shape"] = tuple(
                "batch" if axis.role == "batch" else axis.dim if axis.role == "feat"
                else self.sizes(source, k)[0]
                for k, axis in enumerate(x.axes) if k not in copied)
            x = replace(x, tensor=tensor)
            if remaining != sorted(remaining, key=("batch", "pos", "feat").index):
                if remaining.count("batch") != 1 or remaining[0] != "batch":
                    raise FrontendError(f"{n.name}: copies require a leading batch axis")
                kept_value = Value(tensor, [x.axes[k] for k in kept], physical_axes=remaining)
                x = self.canonical_operand(n, kept_value, suffix + "_copies_canonical",
                                           positions=remaining.count("pos"))
        return Value(self.g.expand(x.tensor, self.feat_dims(axes), name, new=new), axes)

    # Known conservative refusals: a position-role broadcast's inserted axis, and uses that shift the axis (.unsqueeze(-1)).
    def broadcast_copy(self, n, x: Value) -> Value:
        """Copy ``n`` of ``x`` read as a broadcast (`implicit_broadcast`): ``x``, an axis copied to the batch extent
        its batch axis (`copy_axis`)."""
        if x.physical_axes is not None and len(x.physical_axes) != len(x.axes):     # an inserted axis not yet stored
            x = self.materialize_layout(n, x, n.args[0], force=True, suffix="_source")
        roles = self.copy_roles[n.name]
        return replace(x, axes=[self.copy_axis(n, x, k) if roles.get(k - len(x.axes)) == "batch" else axis
                                for k, axis in enumerate(x.axes)])

    def implicit_broadcast(self, n) -> bool:
        """Whether ``n`` (an expand of a value) only grows size-1 axes, and every use is an elementwise arithmetic op
        with another operand of that op's shape in every build: there the unexpanded value broadcasts to the same
        result."""
        def tensor(a):
            return isinstance(a, fx.Node) and isinstance(self.records[0].get(a.name), torch.Tensor)

        def full(user):
            return (op_key(user) in ARITHMETIC and not user.kwargs and list(user.args).count(n) == 1
                    and any(tensor(a) and a is not n and self.shapes(a) == self.shapes(user) for a in user.args))

        grown = all(len(source) == len(out) and all(s in (1, o) for s, o in zip(source, out))
                    for source, out in zip(self.shapes(n.args[0]), self.shapes(n)))
        return grown and bool(n.users) and all(map(full, n.users))

    def copy_axis(self, n, x: Value, k: int) -> Axis:
        """The axis that a size-1 axis ``k`` of ``x`` copied to more entries becomes. Copies to the batch extent
        (`copy_extents`) of an inserted axis of a value with none, broadcast by its uses (`implicit_broadcast`), are its
        batch axis, which every use must read as the batch (`check_batch_copies`); to a runtime position extent,
        positions (a broadcast over tokens, which is implicit). Else a copy is a feature axis when the layout places it
        among features: a position axis precedes it and only feature axes follow (`trailing_copies`), or the model
        inserted it (`Axis.inserted`, never a selected or reduced position) into a value with position axes of its own
        (any it did not insert, a reduced size-1 one included; e.g. one key head per query head)."""
        if any(s != 1 for s in self.sizes(n.args[0], k)):
            raise FrontendError(f"{n.name}: only size-1 axes can be copied into new axes")
        role = self.copy_roles[n.name].get(k - len(x.axes))
        if role == "batch":
            batched = any(axis.role == "batch" for axis in x.axes)
            if not x.axes[k].inserted or batched or not self.implicit_broadcast(n):
                raise FrontendError(f"{n.name}: copies along axis {k} by the batch extent are the batch axis only for "
                                    "an inserted size-1 axis (None, unsqueeze) of a value with no batch axis, "
                                    "broadcast by elementwise uses")
            self.batch_copies.add((n, k - len(x.axes)))
            return Axis("batch")
        if role == "pos":
            if x.axes[k].inserted and n.users and all(op_key(user) == "cat" for user in n.users):
                return x.axes[k]        # copied along positions where the concatenation reads it (`position_copies`)
            raise FrontendError(f"{n.name}: copies along axis {k} are ambiguous (positions or features?): their count "
                                "reads a runtime position extent; broadcast over positions implicitly")
        if trailing_copies(x.axes, k):
            return Axis("feat", self.dim(*self.sizes(n, k)))
        if not x.axes[k].inserted:
            raise FrontendError(f"{n.name}: copies along axis {k} are ambiguous (positions or features?): it is a "
                                "selected or reduced position axis copied back; copy along an inserted size-1 axis "
                                "(None, unsqueeze) or broadcast it over positions implicitly")
        positions = any(a.role == "pos" and not a.inserted for j, a in enumerate(x.axes) if j != k)
        if not positions:
            raise FrontendError(f"{n.name}: copies along axis {k} are ambiguous (positions or features?): the value "
                                "has no position axis, so a fixed count of copies could be its positions; broadcast "
                                "over positions implicitly")
        return Axis("feat", self.dim(*self.sizes(n, k)))

    def index(self, n, x: Value, index) -> Value:
        """Tensor indexing: None inserts a (size-1, position) axis, an int drops a position axis,
        a slice keeps an axis (a sliced feature axis becomes a smaller feature; in the executor's layout the part it keeps
        is recorded, `Reshape.slice`)."""
        if x.kind == "const":     # a fixed table indexed by literals stays one (`visit_materialized`)
            return self.select_table(n, x, "getitem")
        rank = len(x.axes)

        def resolve(value, record):
            if isinstance(value, fx.Node):
                return record[value.name]
            if isinstance(value, slice):
                return slice(resolve(value.start, record), resolve(value.stop, record), resolve(value.step, record))
            if isinstance(value, tuple):
                return tuple(resolve(item, record) for item in value)
            return value

        tensor_indices = []
        fx.map_arg(n.args[1], lambda node: tensor_indices.append(node)
                   if isinstance(self.records[0][node.name], torch.Tensor) else None)
        if tensor_indices:
            return self.gather(n, x, tensor_indices, _index_items(n.args[1], rank))
        per_build = [_index_items(resolve(node.args[1], record), rank)
                     for node, record in zip(self.groups[n.name], self.records)]
        raw_items = _index_items(n.args[1], rank)
        # position axes sliced, the rest whole: a crop where the bounds read runtime extents, several axes are cut or
        # the axis is not a token layout's (the selection below needs one)
        cut = [j for j, item in enumerate(raw_items) if item != slice(None)]
        runtime = any(isinstance(item, slice) and self.depends_on_runtime_extent(item, batch=False) for item in raw_items)
        if cut and len(raw_items) <= rank and all(isinstance(raw_items[j], slice) and x.axes[j].role == "pos"
                                                  for j in cut) \
                and (runtime or cut != [1] or not self.standard_layout(x)):
            return self.position_crop(n, x, {j: (raw_items[j], [build[j] for build in per_build]) for j in cut})
        if runtime:
            raise FrontendError(f"{n.name}: a slice by runtime position extents is modelled on position axes, "
                                "every other axis taken whole")
        items = per_build[0]
        axes, i, select, position_index = [], 0, {}, None
        noncanonical_feature_selection = False
        for j, it in enumerate(items):
            if it is not None and i < rank and x.axes[i].role != "feat":
                if it != slice(None):
                    self.reject_runtime_literal(raw_items[j], n.name)
                selectors = [build[j] for build in per_build]
                if any(value != selectors[0] for value in selectors[1:]):
                    role = "position" if x.axes[i].role == "pos" else "batch"
                    raise FrontendError(f"{n.name}: {role} selector differs between builds")
            if it is not None and i < rank and x.axes[i].role == "pos" and it != slice(None):
                if len(set(self.sizes(n.args[0], i))) != 1:
                    raise FrontendError(f"{n.name}: indexing selection from a growing position axis is not supported")
            if it is None:
                axes.append(Axis("pos", inserted=True))
            elif isinstance(it, slice):
                axis = x.axes[i]
                if axis.role != "feat" and it != slice(None):
                    runtime_position = axis.runtime_position
                    source_extent = axis.source_extent
                    if runtime_position is not None:
                        runtime_position = ("slice", runtime_position, it.start, it.stop, it.step)
                    if source_extent is not None:
                        source_extent = ("slice", source_extent, it.start, it.stop, it.step)
                    axis = replace(axis, runtime_position=runtime_position, source_extent=source_extent)
                axes.append(axis)
                if x.axes[i].role == "pos" and it != slice(None):
                    if position_index is not None or i != 1:
                        raise FrontendError(f"{n.name}: selection on multiple or nonstandard position axes")
                    position_index = (i, it)
                if x.axes[i].role == "batch" and it != slice(None):
                    if position_index is not None:
                        raise FrontendError(f"{n.name}: selection on multiple physical axes")
                    position_index = (i, it)
                if x.axes[i].role == "feat" and it != slice(None):
                    noncanonical_feature_selection |= x.physical_axes is not None and i != len(x.axes) - 1
                    bounds = [b[j].indices(size) for b, size in zip(per_build, self.sizes(n.args[0], i))]
                    if any(step != 1 for _, _, step in bounds):
                        raise FrontendError(f"{n.name}: a strided slice of a feature axis is not supported")
                    executor_axis = sum(axis.role == "feat" for axis in x.axes[:i])
                    select[executor_axis] = self.kept_fraction(
                        n, n.args[0], i, x.axes[i].dim, tuple(a for a, _, _ in bounds), tuple(b for _, b, _ in bounds))
                i += 1
            else:
                if x.axes[i].role == "feat":
                    raise FrontendError(f"{n.name}: integer indexing of a feature axis is not supported")
                if x.axes[i].role == "pos":
                    if position_index is not None or i != 1:
                        raise FrontendError(f"{n.name}: selection on multiple or nonstandard position axes")
                    if isinstance(it, torch.Tensor):
                        it = it.detach().cpu().tolist()
                    if isinstance(it, bool) or not isinstance(it, (int, list, tuple)):
                        raise FrontendError(f"{n.name}: unsupported position index {it!r}")
                    if not isinstance(it, int) and it and all(isinstance(k, bool) for k in it):
                        it = _mask_positions(n.name, it, self.sizes(n.args[0], i))
                    position_index = (i, it)
                    if not isinstance(it, int):
                        axes.append(Axis("pos", runtime_position=len(it)))
                i += 1
        axes += x.axes[i:]
        # size-1 axes inserted after the selected position: selected without them, then put back
        singletons = [k for k, axis in enumerate(x.axes) if axis.inserted and axis.role == "pos"]
        kept = [x.axes[k].role for k in range(len(x.axes)) if k not in singletons]
        inserted = (position_index is not None and bool(singletons) and min(singletons) > position_index[0]
                    and (x.physical_axes or list(x.storage_axes)) in (kept, [axis.role for axis in x.axes]))
        if inserted:
            x = self.without_singletons(n, x, n.args[0], singletons, "_uninserted")
        if position_index is not None and (not self.standard_layout(x)
                                           or x.storage_axes != tuple(axis.role for axis in x.axes)):
            raise FrontendError(f"{n.name}: position selection requires a canonical token layout")
        if noncanonical_feature_selection:
            raise FrontendError(f"{n.name}: feature selection requires a canonical token layout")
        for k, a in enumerate(axes):
            if a.role == "feat" and self.dims.get(self.sizes(n, k)) is not a.dim:
                axes[k] = Axis("feat", self.dim(*self.sizes(n, k)))
        inserted_axes = inserted or any(item is None for item in items)
        users = list(n.users)
        metadata_only_insert = (len(users) == 1
                                and getattr(users[0].target, "__name__", str(users[0].target)) in {"reshape", "view"})
        if inserted_axes and position_index is None and not select and metadata_only_insert:
            return replace(x, axes=axes)
        if position_index is not None or (select and inserted_axes):
            output = self.g.slice(x.tensor, self.feat_dims(axes), n.name, select or None,
                                  position_index=position_index)
            storage_axes = list(x.storage_axes)
            if position_index is not None and isinstance(position_index[1], int):
                storage_axes.pop(position_index[0])
            if output.layout is None and storage_axes == ["batch"] + ["feat"] * len(output.dims):
                output.layout = ("batch", *output.dims)         # one position selected from tokens
            if inserted_axes:
                output = self.g.reshape(output, self.feat_dims(axes), n.name + "_insert_axes")
                output.producer.attrs["source_batch_axis"] = storage_axes.index("batch")
                output.producer.attrs["physical_shape"] = tuple(self.physical_shape(n, axes))
                storage_axes = [axis.role for axis in axes]
            return Value(output, axes, physical_axes=storage_axes)
        if select:
            if x.physical_axes is not None:
                x = self.canonical_operand(
                    n, x, "_slice_canonical", positions=sum(axis.role == "pos" for axis in x.axes))
            output = self.g.slice(x.tensor, self.feat_dims(axes), n.name, select)
            return replace(x, tensor=output, axes=axes)
        return self.regroup(n, x, axes, select or None)

    def feature_index(self, n, src: Value, source, dim: int, indices: tuple) -> Value:
        """One entry of feature axis ``dim`` (``x.unbind(dim)[k]``, or ``x[..., k]`` with every earlier axis whole), the
        same entry in every build, of an axis whose extent is the same in every build."""
        selectors = tuple((i[-1] if isinstance(i, tuple) else i) % size
                          for i, size in zip(indices, self.sizes(source, dim)))
        if len(set(selectors)) != 1:
            raise FrontendError(f"{n.name}: unbind selector varies across builds: {selectors}")
        if len(set(self.sizes(source, dim))) != 1:
            raise FrontendError(f"{n.name}: one entry of axis {dim}, whose extent scales with a scaling axis "
                                f"({sorted(set(self.sizes(source, dim)))} across builds): selecting 1 of n "
                                "width-scaling coordinates has no rule (the map before it gets a gradient in one of "
                                "its n rows, which no optimizer rule reads); a fixed fraction (a slice or split) does")
        if src.physical_axes is None and not self.standard_layout(src):
            src = self.materialize_layout(n, src, source, force=True)
        if src.axes[dim].role != "feat":
            raise FrontendError(f"{n.name}: splitting along positions is not supported")
        axes = src.axes[:dim] + src.axes[dim + 1:]
        output = self.g.slice(src.tensor, self.feat_dims(axes), n.name)
        output.producer.attrs["physical_index"] = (dim, selectors[0])
        result = replace(src, tensor=output, axes=axes, storage_axes=tuple(axis.role for axis in axes))
        if result.physical_axes is not None:
            result.physical_axes = result.physical_axes[:dim] + result.physical_axes[dim + 1:]
        return result

    def position_crop(self, n, x: Value, cuts: dict) -> Value:
        """``x[..., start:stop, ...]`` on position axes (``cuts``: axis -> its slice and each build's): a crop, F.pad by
        minus the cut amounts, bounds computed from runtime extents replayed at the runtime extents
        (`pad_positions`)."""
        def difference(a, b):
            return a - b if type(a) is type(b) is int else ("add", a, ("mul", b, -1))

        rank, last = len(x.axes), min(cuts)
        builds, expressions = [()] * len(self.records), ()
        for k in range(rank - 1, last - 1, -1):          # F.pad's order: the last axis first
            if k not in cuts:
                builds = [build + (0, 0) for build in builds]
                expressions += (0, 0)
                continue
            bounds, traced = cuts[k]
            sizes = self.sizes(n.args[0], k)
            if bounds.step not in (None, 1):
                raise FrontendError(f"{n.name}: a strided slice of a position axis outside a token layout is not "
                                    "modelled")
            if any(not 0 <= (cut.start or 0) <= (size if cut.stop is None else cut.stop) <= size
                   for cut, size in zip(traced, sizes)):
                raise FrontendError(f"{n.name}: a position slice whose bounds leave the axis (negative, or clamped by "
                                    "Python) in a build is not modelled as a crop")
            extent = 1 if x.axes[k].inserted else x.axes[k].runtime_position
            if extent is None:
                raise FrontendError(f"{n.name}: a position slice of an axis of unknown extent lineage: its crop "
                                    "amounts would be read off the traced extent")
            start = 0 if bounds.start is None else self.extent_expression(n, bounds.start, "slice")
            stop = extent if bounds.stop is None else self.extent_expression(n, bounds.stop, "slice")
            builds = [build + (-(cut.start or 0), (size if cut.stop is None else cut.stop) - size)
                      for build, cut, size in zip(builds, traced, sizes)]
            expressions += (difference(0, start), difference(stop, extent))
        output = self.pad_positions(n, x, builds, expressions, None)
        if output is not x:     # a crop by zero amounts is the identity
            output.tensor.producer.attrs["crop"] = True
        return output

    def fixed_index_table(self, n, node, what: str, along: int | None = None) -> torch.Tensor:
        """The recorded value of fixed table ``node``, equal in every build: read from buffers, literals and feature
        sizes, never input values or a runtime position extent. ``along``: a table of copies along every other axis
        (scatter_add's index broadcast over features), read as its 1-D slice along that axis."""
        if getattr(self.val(node), "kind", None) != "const" or not self.fixed_reads(node):
            raise FrontendError(f"{n.name}: {what} is computed from the input's values or runtime position extents (a "
                                "data-dependent gather or map is not modelled); only a fixed table is")
        tables = [record[node.name].detach().cpu() for record in self.records]
        if along is not None:
            slices = [table[tuple(slice(None) if j == along else slice(0, 1) for j in range(table.dim()))]
                      for table in tables]
            if any(not torch.equal(table, first.expand_as(table)) for table, first in zip(tables, slices)):
                raise FrontendError(f"{n.name}: {what} differs along an axis besides {along}; only whole positions "
                                    "are modelled")
            tables = [first.reshape(-1) for first in slices]
        if any(table.shape != tables[0].shape for table in tables[1:]):
            raise FrontendError(f"{n.name}: {what} grows with a scaling axis; its row counts' (degrees') law would "
                                "set the exponent, and no rule reads it")
        if any(not torch.equal(table, tables[0]) for table in tables[1:]):
            raise FrontendError(f"{n.name}: {what} differs between builds (e.g. drawn afresh); only a fixed table is "
                                "modelled")
        return tables[0]

    def gather(self, n, x: Value, index_nodes, items: list) -> Value:
        """``x[..., idx, ...]`` (index ``items``) at a fixed integer table ``idx`` over a position axis: a selection of
        positions (repeats allowed, `assumptions.REPEATED_SELECTION`), as a literal list selects them
        (`Reshape.slice`)."""
        if len(index_nodes) != 1 or index_nodes[0] not in items:
            raise FrontendError(f"{n.name}: a gather is modelled at one fixed index table")
        index = self.fixed_index_table(n, index_nodes[0], "the index table")
        k = items.index(index_nodes[0])
        if index.dim() != 1 or index.dtype not in (torch.int64, torch.int32) or k >= len(x.axes) or any(
                item is not index_nodes[0] and item != slice(None) for item in items):
            raise FrontendError(f"{n.name}: a gather is modelled at one 1-D integer index table, the other axes taken "
                                "whole")
        if x.axes[k].role != "pos":
            raise FrontendError(BATCH_COUPLING.format(f"{n.name}: a gather") if x.axes[k].role == "batch" else
                                f"{n.name}: a gather of features at a fixed index table is not modelled")
        if len(set(self.sizes(n.args[0], k))) != 1:
            raise FrontendError(f"{n.name}: a gather from a position axis whose extent differs between builds")
        x = self.position_layout(n, x, n.args[0])
        axes = list(x.axes)
        axes[k] = Axis("pos", runtime_position=len(index))      # fixed: the index table's length
        output = self.g.slice(x.tensor, self.feat_dims(axes), n.name, position_index=(k, index.tolist()))
        output.layout = self.position_shape(n, axes)
        return Value(output, axes, physical_axes=[axis.role for axis in axes])

    def segment_base(self, n, base, source, k: int, method: str) -> None:
        """Refuses a segment sum's ``base`` unless it is fresh zeros (`fresh_zeros`) of ``source``'s shape off axis
        ``k`` in every build."""
        self.fresh_zeros(n, base, method)
        if any(record[base.name].dim() != record[source.name].dim() or any(
                record[base.name].shape[j] != record[source.name].shape[j]
                for j in range(record[source.name].dim()) if j != k) for record in self.records):
            raise FrontendError(f"{n.name}: {method} into zeros whose shape off axis {k} is not its source's in a "
                                "build (entries the source never reaches stay zero); only a segment sum along axis "
                                f"{k}, every other axis the source's, is modelled")

    def fresh_zeros(self, n, base, method: str) -> None:
        """Refuses a segment sum's ``base`` unless it is zeros made at each call (and used once by an in-place sum)."""
        if base.op == "get_attr" and not module_buffer(self.models[0], base):
            raise FrontendError(f"{n.name}: {method} accumulates into a tensor the tracer stored as a constant (made "
                                "in forward from literals only, e.g. torch.zeros(6), or a global tensor): one object "
                                "every call of the traced graph shares and the write changes; size the zeros from the "
                                "input (h.new_zeros(h.shape[0]), torch.zeros_like(h)) so each call makes them afresh")
        if op_key(base) not in ZERO_FACTORIES or method.endswith("_") and len(base.users) != 1:
            raise FrontendError(f"{n.name}: {method} accumulates into a tensor that is not a fresh table of zeros used "
                                f"once; only a segment sum into zeros (torch.zeros_like(h).{method}(...)) is modelled")

    def group_softmax(self, n) -> Value:
        """``exp(s) / segment_sum(exp(s))[idx]`` at one fixed index table (`_grouped_softmaxes`): each exp(s_e)
        normalised over the entries of its group idx[e], a softmax over a fixed grouping (`Graph.group_softmax`)."""
        numerator, segment, gathered = self.grouped[n.name]
        logits, base, method = numerator.args[0], segment.args[0], op_key(segment)
        s = self.val(logits)
        if not isinstance(s, Value) or s.kind != "float":
            raise FrontendError(f"{n.name}: a grouped softmax of a non-activation is not modelled")
        dims = self.literal(segment, 1, "dim")
        k = dims[0] % len(s.axes)
        if len(set(dims)) != 1 or s.axes[k].role != "pos":
            raise FrontendError(BATCH_COUPLING.format(f"{n.name}: a grouped softmax") if s.axes[k].role == "batch"
                                else f"{n.name}: a grouped softmax is modelled over one position axis")
        indexed = method.startswith("index")
        if indexed and set(self.literal(segment, 4, "alpha", 1)) != {1}:
            raise FrontendError(f"{n.name}: an exp normalised by a segment sum is a softmax only for a sum (alpha 1)")
        self.segment_base(n, base, logits, k, method)
        index = self.fixed_index_table(segment, node_argument(segment, "index", 2), "the index table",
                                       along=None if indexed else k)
        items = _index_items(gathered.args[1], len(s.axes))
        if len(items) <= k or not isinstance(items[k], fx.Node) or any(
                item != slice(None) for j, item in enumerate(items) if j != k):
            raise FrontendError(f"{n.name}: a grouped softmax's denominator is gathered at one index table along "
                                f"axis {k}, the other axes taken whole")
        if not torch.equal(index, self.fixed_index_table(gathered, items[k], "the gather's index table")):
            raise FrontendError(f"{n.name}: each entry is divided by the sum of another group (the gather's index "
                                "table is not the segment sum's), which is no softmax and no rule bounds")
        x = self.position_layout(n, s, logits)
        return replace(x, tensor=self.g.group_softmax(x.tensor, k, tuple(index.tolist()), n.name))

    def segment_sum(self, n) -> Value:
        """``zeros.index_add_(dim, idx, src)`` / ``zeros.scatter_add(dim, idx, src)`` at a fixed index table: output
        position i sums the source positions e with idx[e] = i, the transpose of the gather at idx."""
        method = op_key(n)
        indexed = method.startswith("index")
        base, source = n.args[0], node_argument(n, "source" if indexed else "src", 3)
        x = self.val(source)
        if not isinstance(x, Value) or x.kind != "float":
            raise FrontendError(f"{n.name}: {method} of a {getattr(x, 'kind', 'non-tensor')} source is not modelled")
        dims = self.literal(n, 1, "dim")
        alphas = self.literal(n, 4, "alpha", 1) if indexed else (1,) * len(dims)
        if len(set(dims)) != 1 or len(set(alphas)) != 1:
            raise FrontendError(f"{n.name}: {method} dim or alpha differs between builds")
        k = dims[0] % len(x.axes)
        self.segment_base(n, base, source, k, method)
        if len({record[base.name].shape[k] for record in self.records}) != 1:
            raise FrontendError(f"{n.name}: {method} accumulates into zeros whose extent along axis {k} differs "
                                "between "
                                "builds, while the fixed table's rows are one count")
        index_node = node_argument(n, "index", 2)
        if not indexed and any(record[index_node.name].shape != record[source.name].shape for record in self.records):
            raise FrontendError(f"{n.name}: scatter_add's index has not its source's shape")
        # scatter_add's per-entry index: one index per source position, the same along its other axes
        index = self.fixed_index_table(n, index_node, "the index table", along=None if indexed else k)
        if index.dim() != 1 or index.dtype not in (torch.int64, torch.int32):
            raise FrontendError(f"{n.name}: {method} is modelled at one 1-D integer index table")
        table = torch.zeros(self.records[0][base.name].shape[k], len(index), dtype=torch.float64)
        table.index_put_((index, torch.arange(len(index))), torch.tensor(float(alphas[0]), dtype=torch.float64))
        output = self.position_table(n, x, source, k, table, f"a segment sum ({method})")
        rows = self.base_extent(n, base, k)
        if rows is not None:        # zeros sized by a runtime extent: the executor checks it is the table's row count
            output.tensor.producer.attrs["rows_extent"] = rows
        return output

    def base_extent(self, n, base, k: int):
        """The count expression of zeros factory ``base``'s extent along axis ``k`` when it reads a runtime position
        extent (None: a literal)."""
        if op_key(base) == "zeros_like":
            axes = self.axes_of(base.args[0])
            return None if axes is None else axes[k].runtime_position
        sizes = base.kwargs.get("size", base.args[1:] if base.op == "call_method" else base.args)
        if len(sizes) == 1 and isinstance(sizes[0], (tuple, list, fx.Node)):     # one size tuple or shape value
            sizes = sizes[0]
        if isinstance(sizes, (tuple, list)):
            size = sizes[k]
            return (self.extent_expression(n, size, "the zeros' extent")
                    if self.depends_on_runtime_extent(size, batch=False) else None)
        axes = self.shape_axes(sizes)
        if axes is None and self.depends_on_runtime_extent(sizes, batch=False):
            raise FrontendError(f"{n.name}: the zeros' shape {_expression(sizes)} reads a runtime position extent "
                                "through an expression whose entries are not read one by one")
        return None if axes is None else axes[k].runtime_position

    def position_table(self, n, x: Value, source, k: int, table: torch.Tensor, what: str) -> Value:
        """Fixed table ``table`` (rows by positions) over position axis ``k`` of ``x`` (`PositionReduce`, "table")."""
        if x.axes[k].role != "pos":
            raise FrontendError(BATCH_COUPLING.format(f"{n.name}: {what}") if x.axes[k].role == "batch" else
                                f"{n.name}: {what} over a feature axis is not modelled")
        if set(self.sizes(source, k)) != {table.shape[1]}:
            raise FrontendError(f"{n.name}: {what} has {table.shape[1]} columns, but the positions it maps number "
                                f"{sorted(set(self.sizes(source, k)))}; a table over a position axis that grows with "
                                "a scaling axis would need its row counts' (degrees') law, which no rule reads")
        x = self.traced_layout(n, x, source, what)
        try:
            output = self.g.position_reduce(x.tensor, n.name, (k,), input_shape=x.tensor.layout, operation="table",
                                            table=table.tolist())
        except (ValueError, DerivationError) as exc:
            raise FrontendError(str(exc)) from exc
        axes = list(x.axes)
        axes[k] = Axis("pos", runtime_position=table.shape[0])     # fixed: the table's rows
        output.layout = self.position_shape(n, axes)
        return Value(output, axes, physical_axes=[axis.role for axis in axes])

    def position_layout(self, n, x: Value, source, suffix: str = "_source") -> Value:
        """``x`` executed in its axes' order (a pending permutation materialized)."""
        if x.physical_axes is None and tuple(axis.role for axis in x.axes) != x.storage_axes:
            return self.materialize_layout(n, x, source, force=True, suffix=suffix)
        return x

    def traced_layout(self, n, x: Value, source, what: str) -> Value:
        """``x`` (the value of ``source``) in its axes' order (`position_layout`), its tensor's layout (the physical
        axes a position-reading graph op verifies) set to ``source``'s traced extents: an earlier layout is a default
        or a runtime extent, which an op over a fixed position count pins to that count. Refused where the tensor's
        producer executes another shape (its ``physical_shape``)."""
        x = self.position_layout(n, x, source)
        shape, previous = self.position_shape(source, x.axes), x.tensor.layout
        x.tensor.layout = shape
        if x.tensor.producer is not None and "physical_shape" in x.tensor.producer.attrs \
                and x.tensor.physical_layout != shape:
            executed, x.tensor.layout = x.tensor.physical_layout, previous
            raise FrontendError(f"{n.name}: {what}'s input is executed as {executed}, not its traced extents {shape}")
        return x

    def position_shape(self, node, axes) -> tuple:
        """The executed shape of ``node`` laid out as ``axes``: the batch, fixed position counts, feature dims."""
        return tuple("batch" if axis.role == "batch" else self.dim(*self.sizes(node, k)).size if axis.role == "pos"
                     else axis.dim for k, axis in enumerate(axes))

    def tuple_value(self, n):
        target = getattr(n.target, "__name__", str(n.target))
        if target not in {"split", "chunk", "tensor_split", "unbind"}:
            raise FrontendError(f"{n.name}: tuple output from {target} is not supported")
        return (target, n)

    def concat_pieces(self, n, dim: int) -> dict[str, fx.Node] | None:
        """{reader: operand} when every reader of the feature concat ``n`` is a piece of it that is exactly one operand
        in every build (`_piece_range`; a feature extent is fixed by the build, not by the input); a 1-D empty
        operand, which torch skips, adds nothing. None: lower the concat. In-place writes (`run`), casts and table
        operands (`concat`) are refused before, so a piece is its operand's storage and dtype."""
        readers, splits = [], []
        for user in n.users:
            if op_key(user) in ("split", "chunk", "tensor_split") and all(op_key(g) == "getitem" for g in user.users):
                splits.append(user)
                readers += list(user.users)
            elif op_key(user) == "getitem":
                readers.append(user)
            else:
                return None
        operands, found = node_argument(n, "tensors", 0), {}
        for reader in readers:
            picks = set()
            for build, record in zip(self.by_name, self.records):
                piece = _piece_range(build[reader.name], record)
                if piece is None:
                    return None
                cat, start, stop = piece
                if start == stop:
                    return None
                offset, pick = 0, None
                for j, x in enumerate(node_argument(cat, "tensors", 0)):
                    value = record[x.name] if isinstance(x, fx.Node) else None
                    if isinstance(value, torch.Tensor) and value.shape == (0,):
                        continue                # torch.cat skips a 1-D empty operand
                    if not isinstance(value, torch.Tensor) or value.ndim != record[cat.name].ndim:
                        return None
                    if (offset, offset + value.shape[dim]) == (start, stop):
                        pick = j
                    offset += value.shape[dim]
                picks.add(pick)
            if len(picks) != 1 or None in picks:
                return None
            found[reader.name] = operands[picks.pop()]
        return found

    def getitem(self, n, args):
        container, index = args
        if isinstance(container, tuple) and container[:1] == (PIECES,):
            return self.val(container[1][n.name])
        if isinstance(container, Value) and container.kind == "param":
            if not isinstance(index, Value) or index.kind != "ids":
                return self.index(n, container, index)
            return self.parameter_embedding(n, index, n.args[1], container)
        if isinstance(container, tuple) and container and isinstance(container[0], str) \
                and container[0] in {"split", "chunk", "tensor_split", "unbind"}:
            split_node = container[1]
            source = node_argument(split_node, "input", 0)
            if source is None:
                raise FrontendError(f"{split_node.name}: {container[0]} requires an input tensor")
            src = self.val(source)
            if isinstance(src, tuple) and src[:1] == (PIECES,):
                return self.val(src[1][n.name])
            if src.kind == "param":
                raise FrontendError(f"{n.name}: {container[0]} of parameter {src.param!r} is not supported: a "
                                    "parameter view is selected by indexing")
            dimensions = tuple(d % len(src.axes) for d in self.literal(
                split_node, 1 if container[0] == "unbind" else 2, "dim", 0))
            if len(set(dimensions)) != 1:
                raise FrontendError(f"{n.name}: {container[0]} dimension varies across builds: {dimensions}")
            dim = dimensions[0]
            indices = self.literal(n, 1)
            if len(set(indices)) != 1:
                raise FrontendError(f"{n.name}: {container[0]} selector varies across builds: {indices}")
            if container[0] == "unbind":
                return self.feature_index(n, src, source, dim, indices)
            if src.axes[dim].role != "feat":
                raise FrontendError(f"{n.name}: splitting along positions is not supported")
            axes = list(src.axes)
            axes[dim] = Axis("feat", self.dim(*self.sizes(n, dim)))
            select = None
            parts = [r[split_node.name] for r in self.records]            # each build's tuple of pieces
            starts = tuple(sum(o.shape[dim] for o in outs[:index]) for outs in parts)
            stops = tuple(start + outs[index].shape[dim] for start, outs in zip(starts, parts))
            executor_axis = sum(axis.role == "feat" for axis in src.axes[:dim])
            nonsingleton_positions = sum(
                axis.role == "pos" and any(size != 1 for size in self.sizes(source, k))
                for k, axis in enumerate(src.axes))
            kept = {executor_axis: self.kept_fraction(n, source, dim, src.axes[dim].dim, starts, stops)}
            if nonsingleton_positions <= 1:
                select = kept
            elif src.physical_axes is not None and src.physical_axes[-1] != "feat":
                raise FrontendError(f"{n.name}: {container[0]} of the features of a tensor with {nonsingleton_positions} "
                                    f"position axes in a recorded physical layout {src.physical_axes} is not executed: "
                                    "a feature selection is recorded with one position axis")
            if select is not None and src.physical_axes is not None:
                src = self.canonical_operand(
                    n, src, "_split_canonical", positions=sum(axis.role == "pos" for axis in src.axes))
            output = self.g.slice(src.tensor, self.feat_dims(axes), n.name, select)
            if select is None:            # positions split over axes: kept per feature axis, not executable
                output.producer.attrs["feature_select"] = kept
            return replace(src, tensor=output, axes=axes)     # a feature slice keeps the storage order
        if isinstance(container, Value):
            items = _index_items(index, len(container.axes))
            if container.kind == "float" and items and isinstance(items[-1], int) \
                    and all(item == slice(None) for item in items[:-1]) and len(items) <= len(container.axes) \
                    and container.axes[len(items) - 1].role == "feat":
                return self.feature_index(n, container, n.args[0], len(items) - 1, self.literal(n, 1))
            if container.window is not None:
                return self.slice_ids(n, container)
            return self.index(n, container, index)
        if isinstance(container, tuple):
            if isinstance(index, int) and -len(container) <= index < len(container):
                value = container[index]
                if value is not None:
                    return value
            raise FrontendError(f"{n.name}: unsupported tuple output index {index!r}")
        raise FrontendError(f"{n.name}: unsupported indexing")


_MODULE_RULES = (
    (nn.MultiheadAttention, lambda builder, n, x, mod, path: builder.multihead_attention(n, mod)),
    (nn.Embedding, _Builder.embedding_module),
    (nn.Linear, _Builder.linear_module),
    (nn.Unfold, _Builder.unfold_module),
    (CONVOLUTION_MODULES, _Builder.convolution_module),
    (nn.GroupNorm, _Builder.group_norm_module),
    ((nn.LayerNorm, nn.RMSNorm, _BatchNorm), _Builder.feature_norm_module),
    (nn.Dropout, _Builder.dropout_module),
    (POOL_MODULES, lambda builder, n, x, mod, path: builder.pooling(n, x, path)),
    (nn.Flatten, lambda builder, n, x, mod, path: builder.flatten(n, x, mod.start_dim, mod.end_dim)),
)


UNMODELLED_FLAG = "{} other than torch's default is a setting no rule reads"
# per module rule's class: the constructor settings its rule reads or that provably change no coefficient (sizes,
# required, are read off the tensors); any other at a value but torch's default is refused (`_check_module_flags`)
MODULE_FLAGS = {
    nn.MultiheadAttention: ("dropout", "bias", "add_bias_kv", "add_zero_attn", "kdim", "vdim", "batch_first"),
    nn.Embedding: ("padding_idx", "max_norm", "norm_type", "sparse", "_weight", "_freeze"),
    nn.Linear: ("bias",),
    nn.Unfold: ("dilation", "padding", "stride"),
    **dict.fromkeys(CONVOLUTION_MODULES, ("stride", "padding", "dilation", "groups", "bias", "padding_mode")),
    nn.GroupNorm: ("eps", "affine", "bias"),
    nn.LayerNorm: ("eps", "elementwise_affine", "bias"),
    nn.RMSNorm: ("eps", "elementwise_affine"),
    _BatchNorm: ("eps", "momentum", "affine", "track_running_stats", "bias"),    # momentum: the statistics' update
    nn.Dropout: ("p", "inplace"),
    nn.AvgPool2d: ("stride", "padding", "ceil_mode", "count_include_pad", "divisor_override"),
    nn.MaxPool2d: ("stride", "padding", "dilation", "return_indices", "ceil_mode"),
    nn.AdaptiveMaxPool2d: ("return_indices",),
    nn.AdaptiveAvgPool2d: (),
    nn.Flatten: ("start_dim", "end_dim"),
}


def _check_module_flags(path: str, builds: list[nn.Module]) -> None:
    """Refuse a leaf module holding a constructor setting off torch's default that its rule neither reads nor has proved
    inert (`MODULE_FLAGS`, by the most derived listed class)."""
    kind = kind_of(builds[0])
    listed = next((MODULE_FLAGS[cls] for cls in kind.__mro__ if cls in MODULE_FLAGS), None)
    if listed is None:      # an activation: its options are its function (`activation_module`)
        return
    for name, parameter in inspect.signature(kind.__init__).parameters.items():
        if parameter.default is inspect.Parameter.empty or name in listed or name in ("device", "dtype"):
            continue
        if any(getattr(module, name, parameter.default) != parameter.default for module in builds):
            raise FrontendError(f"{path}: {kind.__name__} {UNMODELLED_FLAG.format(name)}")


def _module_rule(module: nn.Module) -> Callable | None:
    """The `_Builder` rule tracing ``module`` as one op (None: the trace goes through its forward). An activation
    matches its exact class: a subclass (nn.ReLU6 of nn.Hardtanh) is its own function. Only a module running its
    rule's class's own forward has the rule: a subclass's forward (a QAT Linear's fake quantisation) or one set on the
    instance is traced through."""
    kind = kind_of(module)
    if "forward" in vars(module):
        return None
    if kind in ACTIVATION_MODULES:
        return _Builder.activation_module
    for kinds, rule in _MODULE_RULES:
        ruled = next((cls for cls in kind.__mro__ if cls in (kinds if isinstance(kinds, tuple) else (kinds,))), None)
        if ruled is not None:
            return rule if kind.forward is ruled.forward else None
    return None
