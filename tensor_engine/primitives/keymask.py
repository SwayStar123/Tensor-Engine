"""keymask: restrict which keys each query sees, passing the visible scores through and setting the others to -inf, so
that a following ``softmax(mask="none")`` (or `sink_softmax`) and `attend` normalise over the visible keys only.


Modes (the key restriction of sliding-window, block-sparse and selected-key attention):

* "window": key s is visible to query t iff s <= t < s + w (a causal window of w keys: Longformer / Mistral / Gemma
  local layers, DeepSeek-V4's uncompressed branch);
* "blocks": compressed entry i is visible to query t iff floor(t / r) > i (block causality over T // r entries of
  complete earlier blocks: DeepSeek-V4's compressed keys, any causal pooled / chunked memory);
* "topk": the top k keys of a separate *selector* score tensor (the lightning indexer of DeepSeek-V3.2 / V4, any
  routed or retrieval attention), among its finite entries (so a selector masked first restricts the choice). The
  selection is piecewise constant: the selector gets no gradient through it (`objective` supplies its own loss).
  The change rule holds selection fixed. `report_selection` checks where re-selection cannot raise the exponent.

Theory (claims.KEYMASK_RESTRICTION): the identity on the visible scores (forward x, change dx, gradient g to the
scores, nothing to the selector). The visible counts, the keys each query sees (claims.KEYMASK_VISIBLE_COUNTS for block
causality: seq - ratio) and the queries that see each key (claims.KEYMASK_ATTENDING_COUNTS), are what the downstream
softmax / attend rules read (their ``keys`` / ``queries``, `base.visible_counts`), and what the contraction behind
the mask sums its backward over when the mask's output is read (the masked entries' score gradient is zero;
`base.read_pairs`). A joint softmax over two key sets (a window of raw keys and selected compressed keys) is a
concatenation of the masked scores along keys (`Graph.concat(..., along="positions")`, executed for pairwise tensors
along their keys), whose visible count is the parts' sum.

Layouts: executed scores are (batch, queries, keys, *dims); the torch-level `keymask` takes the usual attention layout
(batch, *dims, queries, keys).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Literal, get_args

from .. import provenance, rulelang
from ..assumptions import BALANCED_EXPOSURE, Decision, Stated
from ..claims import KEYMASK_ATTENDING_COUNTS, KEYMASK_VISIBLE_COUNTS, ROUTED_EFFECTIVE_POSITIONS
from ..counts import CountAnalysis
from ..exponents import ONE, Mono, is_mono, mono_max, mono_min
from ..graph import DENSE, Dim, Graph, Tensor
from ..lipschitz import layout_of, no_rule, scaled
from ..rulelang import DX, G, X, claim, present
from .base import (MASKED, Dependence, KeyRestriction, PairCounts, Primitive, Sums, contracted_pairs, own_first,
                   visible_counts, visible_keys, same_axes)
from ..errors import DerivationError

Mode = Literal["window", "blocks", "topk"]
MODES = get_args(Mode)

SELECTION_FIXED = Stated(
    "selection fixed over a step",
    "The held-selection change is read as the change itself. Re-selection can cancel it, so attainment remains "
    "stated even where the upper bound is derived. The selector gets no gradient through selection.")
RESELECTION_UPPER_BOUND = Stated(
    "re-selection bounded by the held change",
    "Re-selection does not raise the held-selection change's exponent at the attend.")


def _joins_keys(op):
    return (op is not None and op.kind == "concat" and op.attrs["along"] == "positions"
            and op.attrs.get("physical_axis", 2) == 2)


def _finite_slot(scores, counts):
    """A finite slot in every row independent of selection."""
    op = scores.producer
    if _joins_keys(op):
        return any(_finite_slot(part, counts) for part in op.inputs)
    window = op is not None and op.kind == "keymask" and op.attrs["mode"] == "window"
    if window:
        count = op.attrs["count"]
        if counts.positive(count) is None:
            return False
        scores = op.inputs[0]
    if visible_keys(scores) is not None:
        return False
    layout = layout_of(scores)
    if (layout is not None and len(layout) == 3 + len(scores.dims) and layout[0] == "batch"
            and layout[3:] == scores.dims):
        queries, keys = layout[1:3]
    elif scores.producer is not None and scores.producer.kind == "contract":
        q, k = (layout_of(t) for t in scores.producer.inputs)
        if q is None or k is None or min(len(q), len(k)) < 2 or q[0] != "batch" or k[0] != "batch":
            return False
        queries, keys = q[1], k[1]
    else:
        return False
    if isinstance(keys, int) and keys < 1:
        return False
    if window:
        return queries == keys or isinstance(queries, int) and isinstance(keys, int) and queries <= keys
    return keys == queries or counts.positive(keys) is not None


def _attention_readers(scores, readers, roots, counts):
    """Follow all paths from masked scores up to their first attention-weighted sum."""
    pending, seen, attends = [(scores, False)], set(), []
    while pending:
        t, weights = pending.pop()
        if (t, weights) in seen:
            continue
        seen.add((t, weights))
        if t in roots or not readers[t]:
            return (), f"{t.name} reaches an output or has no reader before an attend"
        for op in readers[t]:
            if weights and op.kind == "attend" and op.inputs[0] is t and op.inputs[1] is not t:
                attends.append(op)
            elif not weights and (op.kind == "sink_softmax" or op.kind == "softmax" and op.attrs["mask"] == "none"):
                if op.kind == "softmax" and not (_joins_keys(t.producer) and _finite_slot(t, counts)):
                    return (), f"{op.output.name}: re-selection can leave an empty softmax row"
                pending.append((op.output, True))
            elif not weights and _joins_keys(op):
                pending.append((op.output, False))
            else:
                return (), f"{op.output.name} ({op.kind}) reads {t.name} outside a softmax–attend path"
    return attends, None


def report_selection(d):
    """Compare the re-selection bound with the held change at each attend."""
    from ..solve import decide

    masks = [op.output for op in d.graph.ops if op.kind == "keymask" and op.attrs["mode"] == "topk"]
    if not masks:
        return
    readers = defaultdict(list)
    for op in d.graph.ops:
        for t in dict.fromkeys(op.inputs):
            readers[t].append(op)
    roots = set(d.graph.loss_inputs + d.graph.return_inputs)
    count_analysis = CountAnalysis(d.graph)
    for scores in masks:
        attends, reason = _attention_readers(scores, readers, roots, count_analysis)
        for op in attends:
            normaliser = op.inputs[0].producer
            shown = visible_keys(normaliser.inputs[0])
            if shown is None or shown.keys is None:
                reason = f"{op.output.name}: visible key count not derived"
                break
            counts = (shown.keys, normaliser.attrs["keys"], op.attrs["keys"])
            if (varying := next((count for count in counts if count != ONE), None)) is not None:
                reason = f"{op.output.name}: attended key count {varying} is not fixed"
                break
            if not d.settled:
                reason = "held change not derived because the derivation is unsettled"
                break
            held, values = d.delta.get(op.output.name), d.trained(op.inputs[1].name)
            if held is None:
                reason = f"{op.output.name}: no held change to cover the values' scale {values}"
                break
            if not values.le(held):
                reason = f"{op.output.name}: held change {held} falls below the values' scale {values} on some ray"
                break
        if reason is not None:
            decide(d, RESELECTION_UPPER_BOUND, Decision.FAILED, f"{scores.name}: {reason}")
        else:
            outputs = ", ".join(op.output.name for op in attends)
            decide(d, RESELECTION_UPPER_BOUND, Decision.DERIVED,
                   f"{scores.name} at {outputs}: the flip in ROUTE_CHANGE_SPLIT's first conjunct is a difference "
                   "of convex combinations over the union of selections (the sink has value zero). "
                   "RouteFlips.norm_sum_sub_le bounds it by the diameter, at most 2 sqrt(K) times the row's "
                   "value RMS. The visible count K is fixed and the held change reaches the values' scale")


def _within(count: Mono, bound: Mono, name: str) -> Mono:
    """A derived ``count`` capped by the ``bound`` it restricts; fails closed where they grow along different axes
    (give the count explicitly, ``keys`` / ``queries``)."""
    capped = mono_min([count, bound])
    if not is_mono(capped):
        raise DerivationError(f"keymask {name}: its count {count} and the {bound} it restricts grow differently by "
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

    def own_stated(self, op, assumptions=None):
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
            raise DerivationError(f"keymask {name}: its counts ({keys}, {queries}) grow differently by direction")
        inputs = (scores,) if selector is None else (scores, selector)
        return graph._op(Keymask.kind, inputs, scores.dims, name, mode=mode, keys=keys, queries=queries, count=count,
                         block=block, **({"given": given} if any(given) else {}))

    # ----- theory: the identity on the visible scores ----------------------------------------------------------------
    # the change: the visible scores' (the selection is held fixed over a step, SELECTION_FIXED); the gradient: the
    # visible scores get g, the masked ones 0, and a top-k selector (input 1) gets none through the selection
    rule_set = rulelang.RuleSet(
        "keymask", forward=claim("KEYMASK_RESTRICTION", x=X), delta=present("KEYMASK_RESTRICTION", x=DX),
        backward=(claim("KEYMASK_RESTRICTION", x=G),))
    claims = rule_set.claims() + ("KEYMASK_VISIBLE_COUNTS", "KEYMASK_ATTENDING_COUNTS",       # its builder reads
                                  "ROUTED_EFFECTIVE_POSITIONS")                               # the counts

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
        from ..errors import FirstStepRefused
        from ..step_constants import StepRule
        if op.attrs["mode"] == "topk":
            raise FirstStepRefused(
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
