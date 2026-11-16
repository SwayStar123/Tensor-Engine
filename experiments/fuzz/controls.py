"""Negative controls of the under-statement fuzzer: engine under-statements found by hand, as bugs it must find.

Each `Control` names the commits fixing it and a `plant` re-introducing it on the current engine (the pre-fix code of
the one function, restored on exit, as `mutants.planted`); ``plant`` None: the bug is live on master, which is then
the control. ``witness`` is a minimal recipe showing it, for checking the plant only: the fuzzer must find the bug from
random generation, never from it. ``shows`` is the (quantity, name) whose executed slope along ``axis`` exceeds the
derivation's on the witness (`understate.screen` fires ``under``); ``pattern`` is the structure random generation
must reach, a predicate on the built graph.
A planted hunt's detections are the confirmed flags its plant adds (`detected`): a witness may fire on master too.
"""
from __future__ import annotations

import random
from collections.abc import Callable
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass

from tensor_engine import lineage, provenance
from tensor_engine.primitives import bias, norm
from tensor_engine.primitives.base import Primitive

from .graphs import Recipe, Writer


@dataclass(frozen=True)
class Control:
    name: str
    fixed_by: tuple[str, ...]
    plant: Callable[[], AbstractContextManager] | None
    witness: Recipe
    optimizer: str
    axis: str
    shows: tuple[str, str]
    pattern: Callable    # the bug's structure, on a built graph


@contextmanager
def _replaced(owner, attr: str, value):
    original = getattr(owner, attr)
    setattr(owner, attr, value)
    try:
        yield
    finally:
        setattr(owner, attr, original)


def _recipe(write) -> Recipe:
    w = Writer(random.Random(0))
    write(w)
    return Recipe(tuple(w.dims), tuple(w.steps), batch=4, seq_len=2)


def _embedded(w, vocab):
    return w("linear", w("input", "tokens", (vocab,), "one_hot"), w.dim("d", 8), "embed")


# ----- a copy axis read as a CLT sum (#230, #239) --------------------------------------------------------------------

def _no_copy_axes():
    """Pre-#230 `Linear.lineage`: one weight applied along an axis of its input reads distinct entries along it."""
    return _replaced(provenance, "correlated_along", lambda t, axis, out: False)


def _copy_axis(w):
    """summed[b] = sum_c W u_c, u_c = W_in embed copied along c: C W u, coherent."""
    vocab = w.dim("vocab", 16)
    a, b, c = (w.dim(n, 8, width=1) for n in "abc")
    u = w("expand", w("linear", _embedded(w, vocab), a, "W_in"), (c, a), "u", new=(0,))
    rows = w("linear", u, b, "W", over=(a,))
    w("loss", w("linear", w("feature_reduce", rows, (c,), (b,), "summed", "sum", (2,), False), vocab, "head"))


def _bias_lineage_reread_only(self, op, ins, sweep):
    """Pre-#239 `Bias.lineage`: a drawn bias is a source only where another read sees its entries."""
    read = Primitive.lineage(self, op, ins, sweep)
    if not bias._reread_draw(op, sweep):
        return read
    return lineage.merged([read, lineage.source(op.param.name, op.output.dims)])


def _no_broadcast_bias_copies():
    return _replaced(bias.Bias, "lineage", _bias_lineage_reread_only)


def _broadcast_bias(w):
    """summed[b] = sum_c (z[c, b] + B[b]) = sum_c z[c, b] + C B[b]: one random bias along c, coherent."""
    vocab, b, c = w.dim("vocab", 16), w.dim("b", 8, width=1), w.dim("c", 8, width=1)
    y = w("bias", w("linear", _embedded(w, vocab), (c, b), "W_in"), "B", dims=(b,), zero_init=False)
    w("loss", w("linear", w("feature_reduce", y, (c,), (b,), "summed", "sum", (2,), False), vocab, "head"))


_NORM_LINEAGE = norm.Norm.lineage


def _norm_lineage_hiding(self, op, ins, sweep):
    """Pre-#239 `Norm.lineage`: a fixed-group rms norm's coupling hides a spread piece's repetition, as a read only
    through a norm does (faithful for spread pieces, where the bug was; an own piece is also read as normed here)."""
    if norm._feature_group(op) == "fixed" and op.attrs.get("norm_kind", "rms") != "layer":
        return lineage.coupled(ins[0], lineage.Coupling.NORMED)
    return _NORM_LINEAGE(self, op, ins, sweep)


def _fixed_norm_hides_copies():
    return _replaced(norm.Norm, "lineage", _norm_lineage_hiding)


def _rotated_normed_copies(w):
    """Copies along c of a map to a fixed head h, rotated and rms-normed over h, one W along c, summed over c."""
    vocab, h, b, c = w.dim("vocab", 16), w.dim("h", 4), w.dim("b", 8, width=1), w.dim("c", 8, width=1)
    u = w("expand", w("linear", _embedded(w, vocab), h, "W_u"), (c, h), "u", new=(0,))
    normed = w("norm", w("rope", u, "ru", over=h), "n", gain=False, over=(h,))
    rows = w("linear", normed, b, "W", over=(h,))
    w("loss", w("linear", w("feature_reduce", rows, (c,), (b,), "summed", "sum", (2,), False), vocab, "head"))


def _no_contract_copies():
    """Pre-#239 `Contract.init_parity`: no source is dropped as copied along the contracted dim."""
    return _replaced(provenance, "copies_along", lambda operands, dims, out: frozenset())


def _contracted_copies(w):
    """summed[a] = sum_c u[a] v[a] = C u[a] v[a]: u, v maps of the embedding copied along c, contracted over c."""
    vocab, a, c = w.dim("vocab", 16), w.dim("a", 8, width=1), w.dim("c", 8, width=1)
    x = _embedded(w, vocab)
    u, v = (w("expand", w("linear", x, a, f"W_{m}"), (a, c), m, new=(1,)) for m in "uv")
    w("loss", w("linear", w("contract", u, v, c, "summed"), vocab, "head"))


# ----- a summed axis read as the first axis holding its dim (465006fc2, fdad9b5d2) --------------------------------

def _second_axis_copies(w):
    """s[i] = mean_j h[i, j], h[i, j] = (W x)_i copied along j: coherent; read along i (the first n), a CLT mean."""
    n = w.dim("n", 8, width=1)
    h = w("expand", w("linear", w("input", "x", (w.dim("in", 8, exact=True),), "dense"), n, "W"), (n, n), "h",
          new=(1,))
    w("loss", w("feature_reduce", h, (n,), (n,), "s", "mean", (3,), False))


# ----- a data mean of a non-odd map read as a CLT sum (#242) ------------------------------------------------------

def _data_means_odd(t, out):
    """Pre-#242 `provenance.mean_sources`: a graph input's entries never share a mean."""
    read = sorted(out.lineage[t.name].keys() - out.inputs)
    return read if read and not provenance.zero_mean(t.name, out) else []


def _no_data_means():
    return _replaced(provenance, "mean_sources", _data_means_odd)


def _relu_data_mean(w):
    """summed[b] = mean_c relu(x[c, b]) of dense data: E relu(x), Theta(1)."""
    b, c = w.dim("b", 4), w.dim("c", 8, width=1)
    y = w("act", w("input", "x", (c, b), "dense"), "relu", "y")
    w("loss", w("linear", w("feature_reduce", y, (c,), (b,), "summed", "mean", (2,), False), w.dim("o", 4), "head"))


# ----- structural patterns: what random generation must reach for each bug (op kinds, edges, dim growth, never names)

def grows(dim) -> bool:
    return bool(dim.size.powers)


def downstream(graph, t) -> list:
    """The ops reading ``t`` or a tensor computed from it, in graph order."""
    reached, out = {id(t)}, []
    for op in graph.ops:
        if any(id(x) in reached for x in op.inputs):
            reached.add(id(op.output))
            out.append(op)
    return out


def summed_axes(op, i: int) -> set[int]:
    """The axes of input ``i`` that a feature reduction, mix or contraction sums over."""
    rank = len(op.inputs[i].dims)
    if op.kind == "feature_reduce":
        return {axis % (rank + 2) - 2 for axis in op.attrs["reduce_axes"]} if i == 0 else set()
    if op.kind == "mix":
        return set(range(len(op.attrs["over"])))
    if op.kind == "contract":
        return set(range(rank - len(op.attrs["over"]), rank))
    return set()


def sums_over(graph, t, dim) -> bool:
    """Whether a reduction, mix or contraction downstream of ``t`` (or of ``t`` itself) sums over an axis holding
    ``dim``."""
    ops = [op for op in graph.ops if t in op.inputs] + downstream(graph, t)
    return any(x.dims[axis] is dim for op in ops for i, x in enumerate(op.inputs) for axis in summed_axes(op, i))


def new_copy_axes(graph):
    """(expand output, growing dim of a new axis of it) of every expand."""
    return [(op.output, d) for op in graph.ops if op.kind == "expand"
            for src, d in zip(op.attrs["sources"], op.output.dims) if src is None and grows(d)]


def weight_along_copies(graph) -> bool:
    """A linear applied along a growing copy axis (its input holds it, its weight does not), its output summed over
    it downstream."""
    return any(op.kind == "linear" and c in op.inputs[0].dims and c not in op.param.in_dims and c in op.output.dims
               and sums_over(graph, op.output, c)
               for t, c in new_copy_axes(graph) for op in downstream(graph, t))


def bias_broadcast_summed(graph) -> bool:
    """A random bias broadcast along a growing axis of its input, the output summed over that axis downstream."""
    return any(op.kind == "bias" and not op.param.zero_init and grows(d) and d not in op.param.out_dims
               and sums_over(graph, op.output, d) for op in graph.ops for d in op.inputs[0].dims)


def fixed_norm_of_copies(graph) -> bool:
    """A norm over fixed-size dims of a tensor holding a growing copy axis, summed over the copies downstream."""
    return any(op.kind == "norm" and c in op.inputs[0].dims and not any(map(grows, op.attrs["over"].extents))
               and sums_over(graph, op.output, c)
               for t, c in new_copy_axes(graph) for op in downstream(graph, t))


def contract_of_copies(graph) -> bool:
    """A contraction over a growing dim both operands hold as copies (each an expand adding it, or computed from
    one)."""
    def from_copies(x, t) -> bool:
        return x is t or x.producer in downstream(graph, t)
    copies = new_copy_axes(graph)
    return any(all(any(d is c and from_copies(x, t) for t, d in copies) for x in op.inputs)
               for op in graph.ops if op.kind == "contract" for c in op.attrs["over"])


def repeated_dim_summed(graph) -> bool:
    """A sum over the second occurrence of a growing dim a tensor holds twice."""
    return any(grows(x.dims[axis]) and x.dims[axis] in x.dims[:axis]
               for op in graph.ops for i, x in enumerate(op.inputs) for axis in summed_axes(op, i))


def data_map_summed(graph) -> bool:
    """An activation of dense data with a growing feature axis, summed over that axis downstream."""
    return any(op.kind == "act" and d in op.inputs[0].dims and sums_over(graph, op.output, d)
               for t in graph.tensors.values() if t.producer is None and t.encoding == "dense"
               for d in t.dims if grows(d) for op in downstream(graph, t))


CONTROLS = (
    Control("copy_axis_clt", ("eed5e3a (#230)",), _no_copy_axes, _recipe(_copy_axis), "adam", "width",
            ("forward", "summed"), weight_along_copies),
    Control("broadcast_bias", ("e6fe6f7 (#239)",), _no_broadcast_bias_copies, _recipe(_broadcast_bias), "adam",
            "width", ("forward", "summed"), bias_broadcast_summed),
    Control("fixed_norm_of_copies", ("e6fe6f7 (#239)",), _fixed_norm_hides_copies, _recipe(_rotated_normed_copies),
            "adam", "width", ("forward", "summed"), fixed_norm_of_copies),
    Control("contract_of_copies", ("e6fe6f7 (#239)",), _no_contract_copies, _recipe(_contracted_copies), "adam",
            "width", ("forward", "summed"), contract_of_copies),
    # found building these: dW = sum_c g_c u_c^T = C g u^T, rows' gradient and u both copies along c
    Control("copy_axis_gradient", (), None, _recipe(_copy_axis), "adam", "width", ("param", "W"),
            weight_along_copies),
    Control("first_matching_axis", ("465006fc2", "fdad9b5d2 (unmerged: origin/cl-114a-p39)"), None,
            _recipe(_second_axis_copies), "adam", "width", ("forward", "s"), repeated_dim_summed),
    # the position-axis mean of relu(data) is live on master too, but no measurable graph reaches it (a growing
    # position_reduce refuses any trainable parameter near it)
    Control("data_mean_clt", ("47efec7 (#242)",), _no_data_means, _recipe(_relu_data_mean), "adam", "width",
            ("forward", "summed"), data_map_summed),
)


# ----- detection in a planted hunt --------------------------------------------------------------------------------

def detected(planted: tuple, unplanted: tuple) -> set[tuple]:
    """A planted hunt's detections: its confirmed groups (`understate.confirmed` of (records, confirmations)) on seeds
    the unplanted hunt also screened, where that hunt did not confirm them."""
    from . import understate  # imported on use: understate imports this module
    screened = {r["seed"] for r in unplanted[0]}
    return {g for g in understate.confirmed(*planted) - understate.confirmed(*unplanted) if g[0] in screened}
