"""Negative controls of the under-statement fuzzer: engine under-statements found by hand, as bugs it must find.

Each `Control` names the commits fixing it and a `plant` re-introducing it on the current engine (the pre-fix code of
the one function, restored on exit, as `mutants.planted`); ``plant`` None: the bug is live on master, which is then
the control. ``witness`` is a minimal recipe showing it, for checking the plant only: the fuzzer must find the bug from
random generation, never from it. ``shows`` is the (quantity, name) whose executed slope along ``axis`` exceeds the
derivation's on the witness (`understate.screen` fires ``under``); ``pattern`` is where the bug fires: the names of a
built graph whose quantities its structure can move (empty if the graph lacks it).
A planted hunt's detections are the confirmed flags its plant adds (`detected`): a witness may fire on master too.
"""
from __future__ import annotations

import argparse
import random
import sys
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this checkout, not the editable install

from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine import lineage, provenance, rules
from tensor_engine.checks import Fired, Record
from tensor_engine.primitives import bias, feature_reduce, norm
from tensor_engine.primitives.base import Primitive

from .graphs import OPTIMIZERS, REFUSALS, Recipe, Value, Writer, build, measure_kwargs


@dataclass(frozen=True)
class Control:
    name: str
    fixed_by: tuple[str, ...]
    plant: Callable[[], AbstractContextManager] | None
    witness: Recipe
    optimizer: str
    axis: str
    shows: tuple[str, str]
    pattern: Callable    # where the bug fires, on a built graph: a set of tensor and parameter names


@contextmanager
def _replaced(owner, attr: str, value) -> Iterator[None]:
    """``owner.attr`` replaced while entered; restored as it was (removed again where ``owner`` inherited it)."""
    own, original = attr in vars(owner), getattr(owner, attr)
    setattr(owner, attr, value)
    try:
        yield
    finally:
        if own:
            setattr(owner, attr, original)
        else:
            delattr(owner, attr)


def _recipe(write) -> Recipe:
    w = Writer(random.Random(0))
    write(w)
    return Recipe(tuple(w.dims), tuple(w.steps), batch=4, seq_len=2)


def _embedded(w, vocab) -> Value:
    return w("linear", w("input", "tokens", (vocab,), "one_hot"), w.dim("d", 8), "embed")


# ----- a copy axis read as a CLT sum (#230, #239) --------------------------------------------------------------------

def _no_copy_axes() -> AbstractContextManager:
    """Pre-#230 `Linear.lineage`: one weight applied along an axis of its input reads distinct entries along it
    (`provenance.correlated` always False)."""
    return _replaced(provenance, "correlated", lambda t, parity, shared, out: False)


def _no_prefix_mean() -> AbstractContextManager:
    """Pre-#641 `Linear`: a matrix use's gradient sum over its prefix read CLT (its broadcast mean absent)."""
    mean = rules.broadcast_mean
    return _replaced(rules, "broadcast_mean", lambda a, op: None if op.kind == "linear" else mean(a, op))


def _copy_axis(w) -> None:
    """summed[b] = sum_c W u_c, u_c = W_in embed copied along c: C W u, coherent."""
    vocab = w.dim("vocab", 16)
    a, b, c = (w.dim(n, 8, width=1) for n in "abc")
    u = w("expand", w("linear", _embedded(w, vocab), a, "W_in"), (c, a), "u", new=(0,))
    rows = w("linear", u, b, "W", over=(a,))
    w("loss", w("linear", w("feature_reduce", rows, (c,), (b,), "summed", "sum", (2,), False), vocab, "head"),
      CROSS_ENTROPY)


def _bias_lineage_reread_only(self, op, ins, sweep) -> dict:
    """Pre-#239 `Bias.lineage`: a drawn bias is a source only where another read sees its entries."""
    read = Primitive.lineage(self, op, ins, sweep)
    if not bias._reread_draw(op, sweep):
        return read
    return lineage.merged([read, lineage.source(op.param.name, op.output.dims)])


def _no_broadcast_bias_copies() -> AbstractContextManager:
    return _replaced(bias.Bias, "lineage", _bias_lineage_reread_only)


def _broadcast_bias(w) -> None:
    """summed[b] = sum_c (z[c, b] + B[b]) = sum_c z[c, b] + C B[b]: one random bias along c, coherent."""
    vocab, b, c = w.dim("vocab", 16), w.dim("b", 8, width=1), w.dim("c", 8, width=1)
    y = w("bias", w("linear", _embedded(w, vocab), (c, b), "W_in"), "B", dims=(b,), zero_init=False)
    w("loss", w("linear", w("feature_reduce", y, (c,), (b,), "summed", "sum", (2,), False), vocab, "head"),
      CROSS_ENTROPY)


_NORM_LINEAGE = norm.Norm.lineage


def _norm_lineage_hiding(self, op, ins, sweep) -> dict:
    """Pre-#239 `Norm.lineage`: a fixed-group rms norm's output reads a spread input only through its norm, which hides
    the input's repetition (faithful for spread pieces, where the bug was; rope's paired pieces are spread here too)."""
    if norm._feature_group(op) == "fixed" and op.attrs.get("norm_kind", "rms") != "layer":
        return lineage.normed(ins[0], op.output.dims)
    return _NORM_LINEAGE(self, op, ins, sweep)


def _fixed_norm_hides_copies() -> AbstractContextManager:
    return _replaced(norm.Norm, "lineage", _norm_lineage_hiding)


def _rotated_normed_copies(w) -> None:
    """Copies along c of a map to a fixed head h, rotated and rms-normed over h, one W along c, summed over c."""
    vocab, h, b, c = w.dim("vocab", 16), w.dim("h", 4), w.dim("b", 8, width=1), w.dim("c", 8, width=1)
    u = w("expand", w("linear", _embedded(w, vocab), h, "W_u"), (c, h), "u", new=(0,))
    normed = w("norm", w("rope", u, "ru", over=h), "n", gain=False, over=(h,))
    rows = w("linear", normed, b, "W", over=(h,))
    w("loss", w("linear", w("feature_reduce", rows, (c,), (b,), "summed", "sum", (2,), False), vocab, "head"),
      CROSS_ENTROPY)


def _no_contract_copies() -> AbstractContextManager:
    """Pre-#239 `Contract.init_parity`: no source is dropped as repeated along a product's summed dim (now in
    `provenance.product_coherence`, which a mix's parity reads too)."""
    coherence = provenance.product_coherence

    def blind(*args, **kwargs) -> tuple:
        with _replaced(lineage, "repeated_along", lambda *a, **k: frozenset()):
            return coherence(*args, **kwargs)
    return _replaced(provenance, "product_coherence", blind)


def _contracted_copies(w) -> None:
    """summed[a] = sum_c u[a] v[a] = C u[a] v[a]: u, v maps of the embedding copied along c, contracted over c."""
    vocab, a, c = w.dim("vocab", 16), w.dim("a", 8, width=1), w.dim("c", 8, width=1)
    x = _embedded(w, vocab)
    u, v = (w("expand", w("linear", x, a, f"W_{m}"), (a, c), m, new=(1,)) for m in "uv")
    w("loss", w("linear", w("contract", u, v, c, "summed"), vocab, "head"), CROSS_ENTROPY)


# ----- a summed axis read as the first axis holding its dim (465006fc2, fdad9b5d2) --------------------------------

def _first_matching_axes(prim, op, i, key) -> tuple[int, ...]:
    """Pre-465006fc2 axes of ``key``'s dims: the first axis of input ``i`` holding each dim."""
    return tuple(op.inputs[i].dims.index(dim) for dim in op.attrs[key])


def _first_matching_grown(prim, op, i, key) -> tuple[int, ...]:
    return tuple(k for k in _first_matching_axes(prim, op, i, key) if provenance.grows((op.inputs[i].dims[k],)))


@contextmanager
def _first_matching_axis() -> Iterator[None]:
    """`feature_reduce` reads its summed axes as the first axis holding each dim, not from `axis_links`."""
    with _replaced(feature_reduce, "attr_axes", _first_matching_axes), \
            _replaced(feature_reduce, "grown_attr_axes", _first_matching_grown):
        yield


def _second_axis_copies(w) -> None:
    """s[i] = mean_j h[i, j], h[i, j] = (W x)_i copied along j: coherent; read along i (the first n), a CLT mean."""
    n = w.dim("n", 8, width=1)
    h = w("expand", w("linear", w("input", "x", (w.dim("in", 8, exact=True),), "dense"), n, "W"), (n, n), "h",
          new=(1,))
    w("loss", w("feature_reduce", h, (n,), (n,), "s", "mean", (3,), False), CROSS_ENTROPY)


# ----- a data mean of a non-odd map read as a CLT sum (#242) ------------------------------------------------------

def _data_means_odd(t, out) -> tuple[str, list[str]]:
    """Pre-#242 `provenance.feature_mean`: a graph input's entries never share a mean."""
    read = sorted(out.lineage[t.name].keys() - out.inputs)
    return (provenance.UNDECIDED, read) if read and not provenance.zero_mean(t.name, out) else (provenance.ZERO, [])


def _no_data_means() -> AbstractContextManager:
    return _replaced(provenance, "feature_mean", _data_means_odd)


def _relu_data_mean(w) -> None:
    """summed[b] = mean_c relu(x[c, b]) of dense data: E relu(x), Theta(1)."""
    b, c = w.dim("b", 4), w.dim("c", 8, width=1)
    y = w("act", w("input", "x", (c, b), "dense"), "relu", "y")
    w("loss", w("linear", w("feature_reduce", y, (c,), (b,), "summed", "mean", (2,), False), w.dim("o", 4), "head"),
      CROSS_ENTROPY)


# ----- where each bug fires: positional patterns on a built graph (op kinds, edges, axis positions, dim growth, never
# names). Positions are feature axes, after batch and positions; a pattern returns the tensor and parameter names whose
# quantities the bug can move.

ELEMENTWISE = {"act", "bias", "norm", "gain", "scale", "stop_gradient", "softmax", "feature_softmax", "rope", "mul",
               "add", "position_reduce", "dropout", "stream", "residual"}


def grows(dim) -> bool:
    return bool(dim.size.powers)


def summed_axes(op, i: int) -> set[int]:
    """The positions of input ``i`` that a feature reduction, mix or contraction sums over."""
    rank = len(op.inputs[i].dims)
    if op.kind == "feature_reduce":
        return {axis % (rank + 2) - 2 for axis in op.attrs["reduce_axes"]} if i == 0 else set()
    if op.kind == "mix":
        return set(range(len(op.attrs["over"])))
    if op.kind == "contract":
        return set(range(rank - len(op.attrs["over"]), rank))
    return set()


def fan_in(op) -> set[int]:
    """The positions of a linear's input its weight contracts."""
    rank = len(op.inputs[0].dims)
    return set(range(rank - len(op.param.in_dims), rank))


def axis_map(op, i: int) -> dict[int, int]:
    """{position of input ``i``'s axis: its position in the output} for the axes the op carries through unchanged;
    none where the op mixes or merges them."""
    x, out = op.inputs[i], op.output
    if op.kind == "expand":
        return {src: j for j, src in enumerate(op.attrs["sources"]) if src is not None}
    if op.kind == "reshape" and op.attrs.get("order") is not None:
        return {o - 2: j for j, o in enumerate(op.attrs["order"][2:])}
    if op.kind == "feature_reduce":
        kept = [k for k in range(len(x.dims)) if k not in summed_axes(op, 0)]
        return {k: k for k in kept} if op.attrs["keepdim"] else {k: j for j, k in enumerate(kept)}
    if op.kind in ("linear", "contract") and not op.attrs.get("transpose"):
        lead = len(x.dims) - (len(fan_in(op)) if op.kind == "linear" else len(op.attrs["over"]))
        return {k: k for k in range(lead)} if out.dims[:lead] == x.dims[:lead] else {}
    return {k: k for k in range(len(x.dims))} if op.kind in ELEMENTWISE and out.dims == x.dims else {}


def copy_axes(graph) -> dict[str, frozenset[int]]:
    """{tensor name: the positions of its growing axes along which it holds a component constant at init}: an
    expand's new axes, carried by a sum if any summand carries them (a random bias adds an independent part) and by
    any other op if all its inputs do."""
    out: dict[str, frozenset[int]] = {}
    for op in graph.ops:
        carried = [{m[p] for p in out.get(x.name, ()) if p in m}
                   for x, m in ((x, axis_map(op, i)) for i, x in enumerate(op.inputs))]
        kept = (set().union(*carried) if op.kind in ("add", "residual") else
                set.intersection(*carried) if carried else set())
        if op.kind == "expand":
            kept |= {j for j, (src, d) in enumerate(zip(op.attrs["sources"], op.output.dims))
                     if src is None and grows(d)}
        out[op.output.name] = frozenset(kept)
    return out


def follow(graph, t, positions) -> list[tuple]:
    """(op, input index, the followed positions in that input) of every op reading ``t``'s axes at ``positions`` or
    their images downstream (`axis_map`)."""
    tracked, reads = {t.name: set(positions)}, []
    for op in graph.ops:
        for i, x in enumerate(op.inputs):
            if tracked.get(x.name):
                reads.append((op, i, tracked[x.name]))
                m = axis_map(op, i)
                tracked.setdefault(op.output.name, set()).update(m[p] for p in tracked[x.name] if p in m)
    return reads


def reach(graph, t) -> set[str]:
    """``t``'s name, every tensor computed from it and the parameters of the ops computing them."""
    names = {t.name}
    for op in graph.ops:
        if any(x.name in names for x in op.inputs):
            names |= {op.output.name} | ({op.param.name} if op.param is not None else set())
    return names


def ancestry(graph, t) -> set[str]:
    """``t``'s name, every tensor it is computed from and the parameters of the ops computing them."""
    names = {t.name}
    for op in reversed(graph.ops):
        if op.output.name in names:
            names |= {x.name for x in op.inputs} | ({op.param.name} if op.param is not None else set())
    return names


def summed_downstream(graph, t, positions) -> set[str]:
    """`reach` of every reduction, mix or contraction summing over ``t``'s axes at ``positions`` downstream."""
    return set().union(*(reach(graph, op.output) for op, i, ps in follow(graph, t, positions)
                         if ps & summed_axes(op, i)))


def weight_along_copies(graph) -> set[str]:
    """A linear applied along a growing copy axis (a position of its input outside its fan-in): its weight, output and
    what they reach."""
    copies = copy_axes(graph)
    return set().union(*(reach(graph, op.output) | {op.param.name} for op in graph.ops
                         if op.kind == "linear" and copies.get(op.inputs[0].name, frozenset()) - fan_in(op)))


def weight_over_copies(graph) -> set[str]:
    """A linear whose fan-in holds a growing copy axis: its weight, output and what they reach."""
    copies = copy_axes(graph)
    return set().union(*(reach(graph, op.output) | {op.param.name} for op in graph.ops
                         if op.kind == "linear" and copies.get(op.inputs[0].name, frozenset()) & fan_in(op)))


def copies_read_alike(graph) -> set[str]:
    """An expand's growing new axis whose copies are read alike downstream (summed while still copies, or a weight
    applied along them), so their cotangents are equal at init: what the expand's input is computed from."""
    copies = copy_axes(graph)

    def alike(op, i, ps) -> bool:
        held = ps & copies.get(op.inputs[i].name, frozenset())
        return bool(held & summed_axes(op, i) or op.kind == "linear" and held - fan_in(op))
    return set().union(*(ancestry(graph, op.inputs[0]) for op in graph.ops if op.kind == "expand"
                         if any(alike(*read) for read in follow(graph, op.output, copies[op.output.name]))))


def bias_broadcast_summed(graph) -> set[str]:
    """A random bias broadcast along a growing position of its input, summed over it downstream."""
    return set().union(*(summed_downstream(graph, op.output, {p}) for op in graph.ops
                         if op.kind == "bias" and not op.param.zero_init
                         for p in range(len(op.output.dims) - len(op.param.out_dims)) if grows(op.output.dims[p])))


def fixed_norm_of_copies(graph) -> set[str]:
    """A norm over fixed-size dims of a tensor holding a growing copy axis, summed over the copies downstream."""
    copies = copy_axes(graph)
    return set().union(*(summed_downstream(graph, op.output, copies.get(op.inputs[0].name, frozenset()))
                         for op in graph.ops if op.kind == "norm" and not any(map(grows, op.attrs["over"].extents))))


def contract_of_copies(graph) -> set[str]:
    """A contraction over a growing position both operands hold as copies."""
    copies = copy_axes(graph)
    return set().union(*(reach(graph, op.output) for op in graph.ops if op.kind == "contract"
                         if set.intersection(*(summed_axes(op, i) & copies.get(x.name, frozenset())
                                               for i, x in enumerate(op.inputs)))))


def repeated_dim_summed(graph) -> set[str]:
    """A sum over a growing copy axis whose dim an earlier, non-copy position of the same tensor also holds."""
    copies = copy_axes(graph)

    def hit(x, p) -> bool:
        held = copies.get(x.name, frozenset())
        return p in held and any(x.dims[q] is x.dims[p] and q not in held for q in range(p))
    return set().union(*(reach(graph, op.output) for op in graph.ops for i, x in enumerate(op.inputs)
                         if any(hit(x, p) for p in summed_axes(op, i))))


def data_map_summed(graph) -> set[str]:
    """An activation of dense data's growing axes, summed over one of them downstream."""
    return set().union(*(summed_downstream(graph, op.output, ps)
                         for t in graph.tensors.values() if t.producer is None and t.encoding == "dense"
                         for op, _, ps in follow(graph, t, {p for p, d in enumerate(t.dims) if grows(d)})
                         if op.kind == "act"))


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
    Control("copy_axis_gradient", ("#641",), _no_prefix_mean, _recipe(_copy_axis), "adam", "width", ("param", "W"),
            weight_along_copies),
    Control("first_matching_axis", ("465006fc2", "fdad9b5d2"), _first_matching_axis,
            _recipe(_second_axis_copies), "adam", "width", ("forward", "s"), repeated_dim_summed),
    # the position-axis mean of relu(data) is live on master too, but no measurable graph reaches it (a growing
    # position_reduce refuses any trainable parameter near it)
    Control("data_mean_clt", ("47efec7 (#242)",), _no_data_means, _recipe(_relu_data_mean), "adam", "width",
            ("forward", "summed"), data_map_summed),
)


# ----- detection in a planted hunt --------------------------------------------------------------------------------

def detected(planted: tuple, unplanted: tuple) -> Record:
    """A planted hunt's detections: its confirmed groups (`understate.confirmed` of (records, confirmations)) on seeds
    the unplanted hunt also screened, where that hunt did not confirm them."""
    from . import understate  # imported on use: understate imports this module
    screened = {r["seed"] for r in unplanted[0]}
    return {g for g in understate.confirmed(*planted) - understate.confirmed(*unplanted) if g[0] in screened}


# ----- reach and detection rate of a planted control ------------------------------------------------------------

def predictions(recipe: Recipe, optimizer) -> dict | str:
    """The derivation's predictions and rendered rules at the measurement's counts (`mutants._predictions`), or the
    refusal's type."""
    from . import gate, mutants
    kwargs = measure_kwargs(recipe)
    try:
        _, d = gate.judged(build(recipe), optimizer, kwargs.pop("base"), kwargs.pop("base_depth"), **kwargs)
        return mutants._predictions(d, optimizer)
    except REFUSALS as e:
        return type(e).__name__


def changed(name: str, recipe: Recipe, optimizer) -> Fired:
    """Whether the plant of control ``name`` changes the recipe's derivation (a refusal on one side counts)."""
    from . import understate
    before = predictions(recipe, optimizer)
    with understate.planted(name):
        return predictions(recipe, optimizer) != before


def main(argv=None) -> None:
    """The seeds whose derivation a plant changes, then its detection on them: a planted and an unplanted hunt (no
    shrinking) and the seeds where `detected` is non-empty."""
    from . import understate
    parser = argparse.ArgumentParser(description=main.__doc__.splitlines()[0])
    parser.add_argument("--plant", required=True, choices=[c.name for c in CONTROLS if c.plant is not None])
    parser.add_argument("--seeds", required=True, help="lo:hi")
    parser.add_argument("--generator", default="ops")
    parser.add_argument("--optimizer", default="adam")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    lo, hi = map(int, args.seeds.split(":"))
    optimizer = OPTIMIZERS[args.optimizer]
    recipes, unbuilt = {}, []
    for seed in range(lo, hi):
        try:
            recipes[seed] = understate.GENERATORS[args.generator](random.Random(seed))
        except REFUSALS:
            unbuilt.append(seed)
    seeds = [seed for seed, recipe in recipes.items() if changed(args.plant, recipe, optimizer)]
    print(f"{args.plant}: the derivation changes on {len(seeds)} of {hi - lo} seeds ({len(unbuilt)} unbuilt "
          f"{unbuilt}): {seeds}")
    hunts = {}
    for plant in (None, args.plant):
        out = Path(args.out) / str(plant)
        understate.hunt(seeds, out, generators=(args.generator,), optimizers=(optimizer,), workers=args.workers,
                        budget=0, plant=plant)
        hunts[plant] = tuple(understate.read_lines(out / f) for f in (understate.SEEDS_FILE, understate.CONFIRMS_FILE))
    found = sorted({g[0] for g in detected(hunts[args.plant], hunts[None])})
    print(f"detected on {len(found)} of {len(seeds)}: {found}")


if __name__ == "__main__":
    main()
