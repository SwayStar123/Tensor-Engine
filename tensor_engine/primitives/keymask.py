"""keymask: restrict which keys each query sees, passing the visible scores through and setting the others to -inf, so
that a following ``softmax(mask="none")`` (or `sink_softmax`) and `attend` normalise over the visible keys only.


Modes (the key restriction of sliding-window, block-sparse and selected-key attention):

* "window": key s is visible to query t iff s <= t < s + w (a causal window of w keys: Longformer / Mistral / Gemma
  local layers, DeepSeek-V4's uncompressed branch);
* "blocks": compressed entry i is visible to query t iff floor(t / r) > i (block causality over T // r entries of
  complete earlier blocks: DeepSeek-V4's compressed keys, any causal pooled / chunked memory);
* "topk": the top k keys of a separate *selector* score tensor (the lightning indexer of DeepSeek-V3.2 / V4, any
  routed or retrieval attention), among its finite entries (so a selector masked first restricts the choice). The
  selection is piecewise constant: the selector gets NO gradient through it (it is trained by an objective of its
  own, `objective`), and its discrete change over a step is a stated assumption.

Theory (claims.KEYMASK_RESTRICTION): the identity on the visible scores (forward x, change dx, gradient g to the
scores, nothing to the selector); where it first hides a self-contraction's diagonal, x + P^1/2
(claims.KEYMASK_HIDDEN_DIAGONAL, `hidden_diagonal`). The visible counts, the keys each query sees
(claims.KEYMASK_VISIBLE_COUNTS for block causality: seq - ratio) and the queries that see each key
(claims.KEYMASK_ATTENDING_COUNTS), are what the downstream softmax / attend rules read (their ``keys`` / ``queries``,
`base.visible_counts`), and what the contraction behind the mask sums its backward over when the mask's output is
read (the masked entries' score gradient is zero; `base.read_pairs`). A joint softmax over two key sets (a window of
raw keys and selected compressed keys) is a concatenation of the masked scores along keys (`Graph.concat(...,
along="positions")`, executed for pairwise tensors along their keys), whose visible count is the parts' sum.

Layouts: executed scores are (batch, queries, keys, *dims); the torch-level `keymask` takes the usual attention layout
(batch, *dims, queries, keys).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, get_args

from .. import provenance, rules, rulelang
from ..assumptions import BALANCED_EXPOSURE, Stated
from ..claims import KEYMASK_ATTENDING_COUNTS, KEYMASK_VISIBLE_COUNTS, ROUTED_EFFECTIVE_POSITIONS
from ..exponents import ONE, Mono, is_mono, mono_max, mono_min
from ..graph import DENSE, Dim, Graph, Op, Tensor
from ..lipschitz import no_rule, scaled
from ..overlap import Role, floored, gram, producer, through
from ..rulelang import DX, G, X, Absent, If, Var, claim, present
from .base import (MASKED, Dependence, KeyRestriction, PairCounts, Primitive, Sums, contracted_pairs, own_first,
                   visible_counts, same_axes)

Mode = Literal["window", "blocks", "topk"]
MODES = get_args(Mode)

SELECTION_FIXED = Stated(
    "selection fixed over a step",
    "a top-k key mask's selected set is held fixed over an optimizer step: the change of the masked scores is the "
    "visible scores' change. The omitted re-selection term (a route's `route_flip`: the swapped keys' weights times "
    "the root of the swapped fraction, min(1, step / margin)) dominates where the selector's step vanishes over a "
    "fixed margin. The selector receives no gradient through the selection (exact: it is piecewise constant)")


HIDDEN = Var("hidden_diagonal")       # `hidden_diagonal`


def _within(count: Mono, bound: Mono, name: str) -> Mono:
    """A derived ``count`` capped by the ``bound`` it restricts; fails closed where they grow along different axes
    (give the count explicitly, ``keys`` / ``queries``)."""
    capped = mono_min([count, bound])
    if not is_mono(capped):
        raise ValueError(f"keymask {name}: its count {count} and the {bound} it restricts grow differently by "
                         "direction; give keys / queries")
    return capped


class Keymask(Primitive):
    kind = "keymask"
    carries_copies = True                   # one mask per position pair for every slice of the dims
    affine = True
    first_step_excluded = None

    def axis_links(self, op):
        links = same_axes(op, [0])                       # the other inputs' dims prefix the scores'
        for i, t in enumerate(op.inputs[1:], 1):
            for k in range(len(t.dims)):
                links[k].append(("in", i, k))
        return links

    assumes = (SELECTION_FIXED, BALANCED_EXPOSURE)

    def stated(self, op, assumptions=None):
        return self.assumes if op.attrs["mode"] == "topk" else ()     # both are about the top-k selection

    builders = ("keymask",)

    sums = Sums.NONE  # masks scores

    def local_along(self, op, dim, index):
        return True                             # passes each visible score or masks it

    def capture_law(self, op, laws, scales):
        return laws[0]

    def capture_inputs(self, op, laws, scales):
        return (0,)

    @staticmethod
    def keymask(graph: Graph, scores: Tensor, name: str, mode: Mode, keys: Mono | None = None,
                queries: Mono | None = None, selector: Tensor | None = None, count: int | Dim | None = None,
                block: Dim | None = None) -> Tensor:
        """Restrict the keys each query of ``scores`` (a pairwise tensor, e.g. a `Graph.contract`) sees. ``mode``:
        "window" (the last ``count`` positions, causal), "blocks" (compressed entry i visible to query t iff
        floor(t / r) > i, r the size of the ``block`` dim) or "topk" (the top ``count`` keys of ``selector``, a
        pairwise tensor whose dims are a prefix of the scores': broadcast over the rest, e.g. one selection shared by
        every head). ``count``: an int (fixed) or a Dim (its size, growing as the Dim does). ``keys``: how the visible
        count grows (default: from ``count``, or for "blocks" the graph's ``seq`` over the block size,
        claims.KEYMASK_VISIBLE_COUNTS). ``queries``: how the number of queries seeing a key grows (default, from the
        input's query count Q: a window's min(w, Q) and block causality's Q, claims.KEYMASK_ATTENDING_COUNTS; top-k's
        max(1, Q k / K) under balanced exposure, claims.ROUTED_EFFECTIVE_POSITIONS, as a router's members). A read
        of the output gives the contraction behind it these counts (`base.read_pairs`)."""
        if mode not in MODES:
            raise ValueError(f"unknown keymask mode {mode!r}; one of {MODES}")
        if (mode == "topk") != (selector is not None):
            raise ValueError(f"keymask {name}: a selector is given exactly for mode 'topk'")
        if selector is not None and selector.dims != scores.dims[:len(selector.dims)]:
            raise ValueError(f"keymask {name}: selector dims {selector.dims} must prefix the scores' {scores.dims}")
        if mode == "blocks":
            if not isinstance(block, Dim):
                raise ValueError(f"keymask {name}: mode 'blocks' needs the block dim (its size r)")
            default = KEYMASK_VISIBLE_COUNTS.exponent(seq=graph.seq, ratio=block.size)[0]
        else:
            if count is None:
                raise ValueError(f"keymask {name}: mode {mode!r} needs a count")
            default = count.size if isinstance(count, Dim) else ONE
        before = visible_counts(scores, MASKED) or contracted_pairs(scores) or PairCounts(graph.seq, graph.seq)
        # top-k: a selected key is seen by 1 + Binomial(Q - 1, k / K) queries under balanced exposure; a window by
        # min(w, Q), block causality by Q (each attained by a constant fraction of keys); none exceeds the keys and
        # queries it restricts (an earlier mask's, else the contraction's own)
        given = (keys is not None, queries is not None)
        if keys is None:
            keys = _within(default, before.keys, name)
        if queries is None:
            queries = (_within(mono_max(ROUTED_EFFECTIVE_POSITIONS.exponent(
                positions=before.queries, top=default, members=before.keys)), before.queries, name) if mode == "topk"
                else _within(*KEYMASK_ATTENDING_COUNTS.exponent(
                    window=default if mode == "window" else before.queries, queries=before.queries), name))
        if not all(is_mono(count) for count in (keys, queries)):
            raise ValueError(f"keymask {name}: its counts ({keys}, {queries}) grow differently by direction")
        inputs = (scores,) if selector is None else (scores, selector)
        return graph._op(Keymask.kind, inputs, scores.dims, name, mode=mode, keys=keys, queries=queries, count=count,
                         block=block, **({"given": given} if any(given) else {}))

    # ----- theory: the identity on the visible scores ----------------------------------------------------------------
    # the change: the visible scores' (the selection is held fixed over a step, SELECTION_FIXED); the gradient: the
    # visible scores get g, the masked ones 0, and a top-k selector (input 1) gets none through the selection
    # the forward: x, or below it by the input's Gram where the mask hides a self-contraction's diagonal
    rule_set = rulelang.RuleSet(
        "keymask", forward=If(Absent(HIDDEN), claim("KEYMASK_RESTRICTION", x=X),
                              claim("KEYMASK_HIDDEN_DIAGONAL", x=X, overlap=HIDDEN)),
        delta=present("KEYMASK_RESTRICTION", x=DX), backward=(claim("KEYMASK_RESTRICTION", x=G),))
    claims = rule_set.claims() + ("KEYMASK_VISIBLE_COUNTS", "KEYMASK_ATTENDING_COUNTS",       # its builder reads
                                  "ROUTED_EFFECTIVE_POSITIONS")                               # the counts

    @staticmethod
    def own_position(op: Op) -> bool | None:
        """Whether every query sees its own position, keys and queries indexing the same positions (None: value
        dependent, or an empty window)."""
        mode, count = op.attrs["mode"], op.attrs["count"]
        if mode == "window":            # k = q is visible: q <= q < q + w for a count w >= 1
            return True if isinstance(count, Dim) or count >= 1 else None
        if mode == "blocks":            # k < q // r <= q: never k = q
            return False
        return None                     # top-k: the selector decides

    def visible_keys(self, op):
        return self.pair_restriction(op)

    def pair_restriction(self, op):
        return KeyRestriction(PairCounts(op.attrs["keys"], op.attrs["queries"], op.attrs.get("given", (False, False))),
                              MASKED)

    def pair_inputs(self, op):
        return (0,)                         # its scores (a selector is not read through it)

    def carried(self, op):
        return op.inputs[:1]                # the scores' coordinates (e.g. heads), entry by entry

    def dependence(self, op):
        # `predict` keeps the scores' moments on the selected keys: a top-k selection independent of the scores
        return Dependence(((0, 1),) if op.attrs["mode"] == "topk" else ())

    def own_gains(self, op):
        return own_first("it replaces the masked entries")

    # ----- structural zeros: visible entries pass, masked ones are -inf (never identically zero) ---------------------
    def forward_zero(self, op, z, pz):
        return False

    def backward_zero(self, op, z, pz):
        return [False] + [True] * (len(op.inputs) - 1), None

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)                       # the scores, or the selector (a changed selection)

    def init_parity(self, op, xs, sweep):
        return provenance.par_generic(*xs)

    def lipschitz(self, op, xs, weight, ctx):
        if op.attrs["mode"] == "topk":
            return no_rule(op, "no finite bound: the top-k selection jumps where the selector's scores tie")
        # a fixed mask: the identity on the visible slots, the masked ones absent (-inf at every point)
        return scaled(xs[0])

    def constants(self, op, step):
        c = step.constants[0]
        shown = _visible(op, step)
        if op.attrs["mode"] == "topk":          # which selectable entries are masked is value dependent
            return c.where(~shown | (c == float("-inf")), float("nan")).where(shown, float("-inf"))
        return c.where(shown, float("-inf"))

    def demand(self, op, step, out):
        # masked scores are the constant -inf; the selector gets no gradient through the selection
        return [out & _visible(op, step), *map(step.none, range(1, len(step.shapes)))], None

    # ----- execution -------------------------------------------------------------------------------------------------
    def run(self, op, xs, w, ctx):
        count = op.attrs["count"]
        if isinstance(count, Dim):
            count = ctx.size(count)
        block = ctx.size(op.attrs["block"]) if op.attrs["block"] is not None else None
        scores = xs[0].movedim((1, 2), (-2, -1))
        selector = xs[1].movedim((1, 2), (-2, -1)) if len(xs) > 1 else None
        return keymask(scores, op.attrs["mode"], count=count, block=block, selector=selector).movedim((-2, -1), (1, 2))

    def predict(self, op, xs, ctx):
        # the visible scores keep their moments; the restriction is noted for the softmax / attend downstream
        count = op.attrs["count"]
        block = op.attrs["block"]
        within = ctx.notes.get(op.inputs[1]) if len(op.inputs) > 1 else None
        ctx.notes[op.output] = Visibility(op.attrs["mode"],
                                          count=ctx.size(count) if isinstance(count, Dim) else (count or 0),
                                          block=ctx.size(block) if block is not None else 1,
                                          within=within if isinstance(within, Visibility) else None)
        return xs[0]

    def first_step(self, op, xs, y, sc):
        from ..step_constants import StepRule
        if op.attrs["mode"] == "topk":
            raise NotImplementedError(
                f"first-step coefficients of {op.output.name}: top-k needs the selector-covariance law")
        return StepRule(lambda g: (g,), inherit=True)       # the visible scores keep their classes (the softmax masks)

    limit_masked = True

    def limit(self, op, model, xs, layer, name):
        """The visible scores' series (an entry-wise multiplication by a fixed 0 / 1 array: linear, so every order
        passes), the masked entries recorded as the node's mask. A window or block mask is a function of positions; a
        top-k mask ranks the selector's series in the limit's lexicographic order (`tp.select`), among its visible
        entries, held fixed over the pass; the selector gets no gradient (its input is not recorded)."""
        from ..tp.select import TIED, refuse_untracked, topk_mask
        scores = xs[0]
        mode, count, block = op.attrs["mode"], op.attrs["count"], op.attrs["block"]
        if isinstance(count, Dim):
            count = model.ctx.size(count)
        block = None if block is None else model.ctx.size(block)
        extra = len(scores.shape) - 3
        if mode == "topk":
            selector = xs[1]
            allowed = None if selector.mask is None else ~selector.mask
            refuse_untracked(selector, model.refuse, op.output.name)
            chosen, ties = topk_mask(selector.value, count, 2, selector.shape, allowed)
            if ties:
                model.refuse(f"{op.output.name}: {TIED} at {ties} rows")
            keep = chosen.reshape(chosen.shape + (1,) * (len(scores.shape) - len(selector.shape)))
        else:
            keep = visible(mode, scores.shape[1], scores.shape[2], count, block).reshape(
                1, scores.shape[1], scores.shape[2], *([1] * extra))
        if scores.mask is not None:
            keep = keep & ~scores.mask
        axes = ("B", "P", "K") + tuple(op.output.dims)
        out = model.fixed_map(scores, lambda a: a * keep, axes, name, data=xs)
        out.mask = ~keep.expand(out.shape)
        return out

    def conformance_case(self):
        from ..validate import SMALL_SIZES, ConformanceCase
        base = {"feats": 16, "d": 32, "heads": 4, "head_dim": 8, "index_dim": 8, "block": 2, "classes": 8}
        # gradients at init (the measurement's): the indexer's readout-like operands are n^-1/2 there, not grown
        return ConformanceCase(conformance_graph, allowance=SMALL_SIZES, optimizers=("adam",),
                               kwargs=(("base", base), ("seq", 8), ("batch", 2), ("seeds", 48),
                                       ("gradient_scale", "init")))

    # ----- frontend ----------------------------------------------------------------------------------------------------
    def traced(self):
        return (keymask, objective)

    def trace(self, builder, node, args):
        from ..errors import FrontendError
        from ..frontend import Value
        if node.target is objective:
            x = args[0]
            builder.g.loss(x.tensor)
            if (roles := x.loss_roles()) is not None:
                builder.traced.loss_roles[node.name] = roles
            return x
        scores = args[0]
        if [a.role for a in scores.axes[-2:]] != ["pos", "pos"]:
            raise FrontendError(f"{node.name}: keymask needs (..., queries, keys) position axes last")
        mode = builder.literal(node, 1, "mode")[0]
        counts = builder.literal(node, 2, "count")
        count = None if counts[0] is None else (int(counts[0]) if len(set(counts)) == 1 else builder.dim(*counts))
        blocks = builder.literal(node, 3, "block")
        block = None if blocks[0] is None else builder.dim(*(int(b) for b in blocks))
        selector = builder.argument(node, "selector", 4)
        out = builder.g.keymask(scores.tensor, node.name, mode, selector=None if selector is None else selector.tensor,
                                count=count, block=block)
        return Value(out, list(scores.axes))


def _behind(op: Op) -> tuple[Op, tuple[Op, ...]] | None:
    """The pairwise contraction behind a keymask's scores (`overlap.Role` QUERIES, KEYS) and the keymasks from it to
    ``op`` (nearest the contraction first), through ops carrying values and positions unchanged (`overlap.through`);
    None past any other op."""
    masks, t = [op], through(op.inputs[0])
    while t.producer is not None and t.producer.kind == Keymask.kind:
        masks.append(t.producer)
        t = through(t.producer.inputs[0])
    pairs = producer(t, Role.QUERIES, Role.KEYS)
    return None if pairs is None else (pairs[0], tuple(reversed(masks)))


def _contracted(pairs: Op) -> tuple:
    """The dims a pairwise contraction sums over, as its operand 0's carry names them."""
    from . import of            # (the registry imports this module)
    a = pairs.inputs[0]
    return tuple(a.dims[i] for i in of(pairs).overlap_carry(pairs, 0).axes)


def _hiding(op: Op) -> Op | None:
    """The contraction behind ``op`` where ``op`` is the first keymask to hide the diagonal of a self-contraction (one
    tensor at both sides) and every earlier one shows it; None otherwise (a top-k on the chain included)."""
    behind = _behind(op)
    if behind is None:
        return None
    pairs, masks = behind
    shown = [Keymask.own_position(m) for m in masks]
    hides = pairs.inputs[0] is pairs.inputs[1] and shown == [True] * (len(masks) - 1) + [False]
    return pairs if hides else None


def hidden_diagonal(op: Op) -> Mono | None:
    """The exponent of P^1/2 (`overlap.gram` of the operand over the contracted dims) where ``op`` hides a
    self-contraction's coherent diagonal (`_hiding`; claims.CONTRACT_SELF_DIAGONAL); None where it hides none or the
    Gram is underived."""
    pairs = _hiding(op)
    return None if pairs is None else gram(pairs.inputs[0], _contracted(pairs))


def gram_attained(op: Op) -> bool:
    """Whether the hidden diagonal's P is the operand's Gram, not the 1/|contracted| fluctuation floor
    (`overlap.floored`), whose lower side rests on the rows' fourth moment."""
    pairs = _hiding(op)
    return pairs is not None and not floored(pairs.inputs[0], _contracted(pairs))


def _from_data(t: Tensor) -> bool:
    """Whether ``t`` carries a graph input position by position: through fresh maps and lookups (`overlap.Role` MAP,
    LOOKUP) and ops returning their input (`overlap.through`), so its position q reads only the input's position q."""
    while (step := producer(t, Role.MAP) or producer(t, Role.LOOKUP)) is not None:
        t = step[0].inputs[0]
    return through(t).producer is None


def keeps_input_scale(op: Op, assumptions) -> bool:
    """Whether the visible scores are derived at the input scores' scale (claims.KEYMASK_RESTRICTION attained): a
    pairwise contraction's (`_behind`) with entries alike (neither one tensor nor init-coherent,
    `rules.init_coherent`; unresolved ``assumptions`` fail closed); or, a self-contraction of a graph input carried
    position by position (`_from_data`) and no top-k on the chain, a coherent diagonal an earlier mask hid or ``op``
    shows among a fixed count of keys (a growing count averages it down)."""
    behind = _behind(op)
    if behind is None:
        return False
    pairs, masks = behind
    a, b = pairs.inputs
    if not (a is b or assumptions.init_coherent is None or rules.init_coherent(pairs, assumptions)):
        return True
    shown = [Keymask.own_position(m) for m in masks]
    if a is not b or None in shown or not _from_data(a):
        return False
    return False in shown[:-1] or (shown[-1] and op.attrs["keys"] == ONE)


def conformance_graph() -> Graph:
    """DeepSeek-V4-style attention in miniature: heads of a fixed size, a causal window over the raw keys and
    block-pooled keys selected by a top-k over an indexer's scores, one softmax over both key sets (scores concatenated
    along keys), values = keys. The indexer (one fixed-size head, RMS-normalised query and pooled key as V4.1's indexer
    key) reads the stream detached and is trained by an objective of its own on its scores masked to the complete
    earlier blocks (DeepSeek-V3.2's indexer loss, `objective`)."""
    g = Graph()
    feats, d, heads, hd = g.dim("feats"), g.dim("d", width=1), g.dim("heads", width=1), g.dim("head_dim")
    di, block = g.dim("index_dim"), g.dim("block")
    h = g.linear(g.input("x", feats, encoding=DENSE), d, "W_in")
    q, kv = g.linear(h, (heads, hd), "W_q"), g.linear(h, (heads, hd), "W_kv")
    kv_pooled = g.pool(kv, g.linear(h, (heads, hd), "W_z", zero_init=True), block, "kv_pooled")
    near = g.keymask(g.contract(q, kv, over=hd, name="scores_near"), "near", "window", count=4)
    detached = g.stop_gradient(h, "h_detached")
    qi = g.norm(g.linear(detached, di, "W_qi"), "qi", gain=False)
    ki = g.norm(g.pool(g.linear(detached, di, "W_ki"), g.linear(detached, di, "W_zi", zero_init=True), block,
                       "ki_pooled", bias=False), "ki", gain=False)
    selector = g.keymask(g.contract(qi, ki, over=di, name="index"), "selector", "blocks", block=block)
    g.loss(selector)
    far = g.keymask(g.contract(q, kv_pooled, over=hd, name="scores_far"), "far", "topk", selector=selector, count=2)
    probs = g.softmax(g.concat([near, far], (heads,), "scores", along="positions"), "probs", mask="none")
    values = g.concat([kv, kv_pooled], (heads, hd), "values", along="positions")
    g.loss(g.linear(g.attend(probs, values, "attended"), g.dim("classes"), "W_out"))
    return g


# ----- the torch computation (layout: (batch, *dims, queries, keys)) ---------------------------------------------------

def visible(mode: str, Tq: int, Tk: int, count: int | None = None, block: int | None = None, selector=None,
            device=None):
    """The boolean visibility (broadcastable to (..., Tq, Tk)) of a keymask mode (see the module docstring)."""
    import torch
    q = torch.arange(Tq, device=device)[:, None]
    k = torch.arange(Tk, device=device)[None, :]
    if mode == "window":
        return (k <= q) & (q - k < count)
    if mode == "blocks":
        return k < torch.div(q, block, rounding_mode="floor")
    if mode == "topk":
        def draw():
            finite = torch.isfinite(selector)
            top = selector.detach().topk(min(count, Tk), dim=-1).indices
            return torch.zeros_like(finite).scatter(-1, top, True) & finite
        from .. import torch_ops
        return torch_ops.select(draw)
    raise ValueError(f"unknown keymask mode {mode!r}")


def keymask(scores, mode: str, count: int | None = None, block: int | None = None, selector=None):
    """Scores (batch, *dims, queries, keys) with the keys a query does not see set to -inf (`Keymask`): mode
    "window" (the last ``count`` positions), "blocks" (entry i visible to query t iff t // ``block`` > i) or "topk" (the
    top ``count`` keys of ``selector``, (batch, *prefix of dims, queries, keys), among its finite entries)."""
    if selector is not None:
        extra = scores.dim() - selector.dim()
        selector = selector.reshape(selector.shape[:-2] + (1,) * extra + selector.shape[-2:])
    mask = visible(mode, scores.shape[-2], scores.shape[-1], count, block, selector, scores.device)
    return scores.masked_fill(~mask, float("-inf"))


def objective(x):
    """Mark ``x`` as feeding an auxiliary objective with O(1) sensitivity per entry (the identity; the frontend adds it
    to the graph's loss inputs, `Graph.loss`), e.g. a top-k selector's own training signal (DeepSeek-V3.2's indexer
    KL loss), which the language-model loss cannot give it through the selection."""
    return x


# ----- init-time visibility read by the softmax and attend primitives -----------------------------------------------

@dataclass(frozen=True)
class Visibility:
    """Which keys each query sees, as a function of the number of positions T (hashable, for the constants' cache):
    ``mode`` "causal" / "none" (a plain softmax), "window" / "blocks" / "topk" (a keymask; a top-k selection drawn at
    random among the ``within`` restriction, the selector being independent of the scores at init), "joint" (the
    ``parts`` concatenated along keys); ``sink``: the logit of a sink slot in the denominator (None: none)."""
    mode: str
    count: int = 0
    block: int = 1
    within: "Visibility | None" = None
    parts: tuple = ()
    sink: float | None = None

    @classmethod
    def join(cls, notes) -> "Visibility":
        return cls("joint", parts=tuple(notes))

    def with_sink(self, sink: float) -> "Visibility":
        return Visibility(self.mode, self.count, self.block, self.within, self.parts, sink)

    def keys(self, T: int) -> int:
        if self.mode == "blocks":
            return T // self.block
        if self.mode == "topk":
            return self.within.keys(T) if self.within is not None else T
        if self.mode == "joint":
            return sum(p.keys(T) for p in self.parts)
        return T

    def mask(self, T: int, keys: int | None = None):
        import numpy as np
        q = np.arange(T)[:, None]
        keys = self.keys(T) if keys is None else keys
        k = np.arange(keys)[None, :]
        if self.mode == "none":
            return np.ones((T, keys), dtype=bool)
        if self.mode == "causal":
            return k <= q
        if self.mode == "window":
            return (k <= q) & (q - k < self.count)
        if self.mode == "blocks":
            return np.broadcast_to(k < q // self.block, (T, keys)).copy()
        if self.mode == "topk":
            allowed = self.within.mask(T, keys) if self.within is not None else np.ones((T, keys), dtype=bool)
            rng = np.random.default_rng(0)
            out = np.zeros_like(allowed)
            for t in range(T):
                idx = np.flatnonzero(allowed[t])
                out[t, rng.permutation(idx)[:self.count]] = True
            return out
        if self.mode == "joint":
            return np.concatenate([p.mask(T) for p in self.parts], axis=1)
        raise ValueError(f"unknown visibility {self.mode!r}")


def _visible(op, step):
    """The scores (batch, queries, keys, *lead) a keymask may show: a top-k selection is value dependent, so any key
    whose selector entry is not -inf."""
    mode, count, block = op.attrs["mode"], op.attrs["count"], op.attrs["block"]
    shape = step.shapes[0]
    if mode == "topk":
        selectable = step.constants[1] != float("-inf")
        return selectable.reshape(*selectable.shape, *[1] * (len(shape) - selectable.dim()))
    shown = visible(mode, shape[1], shape[2], step.ctx.size(count) if isinstance(count, Dim) else count,
                    None if block is None else step.ctx.size(block))
    return shown.reshape(1, *shape[1:3], *[1] * (len(shape) - 3))
