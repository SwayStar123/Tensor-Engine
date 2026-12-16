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
  The change rule holds selection fixed. The post-solve check reports where a re-selection bound applies. With a
  ``block`` of r, the selector scores groups of r consecutive keys (key s in group floor(s / r)): the top k groups are
  selected and each is expanded to its r member keys, k r visible keys (Qwen3.8's QSA, NSA's selected blocks, MoBA);
  the read set of key s is its group's selector entry, keys past the last complete group are never selected.

Theory (claims.KEYMASK_RESTRICTION): the identity on the visible scores (forward x, change dx, gradient g to the
scores, nothing to the selector); where it alone hides a self-contraction's diagonal, x + P^1/2, a lower bound
whose P is stated (claims.KEYMASK_HIDDEN_DIAGONAL, `hidden_diagonal`, provenance.GRAM_ACROSS_POSITIONS). The visible counts, the keys each query sees
(claims.KEYMASK_VISIBLE_COUNTS for block causality: seq - ratio) and the queries that see each key (claims.KEYMASK_ATTENDING_COUNTS), are what the downstream
softmax / attend rules read (their ``keys`` / ``queries``, `base.visible_counts`), and what the contraction behind
the mask sums its backward over when the mask's output is read (the masked entries' score gradient is zero;
`base.read_pairs`). A joint softmax over two key sets (a window of raw keys and selected compressed keys) is a
concatenation of the masked scores along keys (`Graph.concat(..., along="positions")`, executed for pairwise tensors
along their keys), whose visible count is the parts' sum.

Layouts: executed scores are (batch, queries, keys, *dims); the torch-level `keymask` takes the usual attention layout
(batch, *dims, queries, keys).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, get_args

from .. import provenance, rules, rulelang
from ..assumptions import BALANCED_EXPOSURE, TYPICAL_MASK_COUNTS, Decided, Decision, Stated
from ..claims import KEYMASK_ATTENDING_COUNTS, KEYMASK_VISIBLE_COUNTS, ROUTED_EFFECTIVE_POSITIONS
from ..defn import term
from ..exponents import ONE, Mono, is_mono, mono_max, mono_min
from ..graph import DENSE, Dim, Graph, Op, Tensor, exact_count
from ..objectives import CROSS_ENTROPY, Objective
from ..lipschitz import no_rule, scaled
from ..overlap import Role, positions, producer, through
from ..rulelang import DX, G, X, Absent, If, Var, claim, present
from ..index_maps import FREE, IndexMap, Map, RowSupport, entry, extents, mask_lag
from .base import (first_order, MASKED, Dependence, KeyRestriction, PairCounts, Primitive, Sums, contracted_pairs,
                   key_position_count, own_first, visible_counts, visible_keys)
from ..errors import DerivationError

Mode = Literal["window", "blocks", "topk"]
MODES = get_args(Mode)

SELECTION_FIXED = Stated(
    "selection fixed over a step",
    "The held-selection change is read as the change itself. Re-selection can cancel it, so attainment remains "
    "stated even where the upper bound is derived. The selector gets no gradient through selection.")
RESELECTION_UPPER_BOUND = Stated(
    "re-selection bounded by the held change",
    "The re-selection path takes convex combinations over fixed counts, and the held change reaches the values' scale.")
RESELECTION_VALUE_SCALE = Stated(
    "re-selection values at tensor scale",
    "Rows and keys are exchangeable for selection: the selected row values have the post-step values tensor's RMS "
    "scale. The diameter is at most 2 sqrt(K) times the row RMS over the K slots in the old and new supports, "
    "including the zero-valued sink.")

HIDDEN = Var("hidden_diagonal")


def _selection_readers(scores, readers, roots):
    """Follow all paths from the scores to their first weighted sum."""
    from . import of

    pending, seen, sums = [(scores, False)], set(), []
    while pending:
        t, weights = pending.pop()
        if (t, weights) in seen:
            continue
        seen.add((t, weights))
        consumers = readers.get(t, ())
        if t in roots or not consumers:
            return (), f"{t.name} reaches an output or has no reader before a weighted sum"
        for op in consumers:
            read = of(op).convex_read(op, t, weights)
            if read is None:
                return (), (f"{op.output.name} ({op.kind}) reads {t.name} outside a convex-combination path "
                            "with a guaranteed finite slot")
            for count in read.key_counts:
                if count is None:
                    return (), f"{op.output.name}: visible key count not derived"
                if count != ONE:
                    return (), f"{op.output.name}: attended key count {count} is not fixed"
            if read.values is not None:
                sums.append((op.output, read.values))
            else:
                pending.append((op.output, read.weights))
    return sums, None


def _within(count: Mono, bound: Mono, name: str) -> Mono:
    """A derived ``count`` capped by the ``bound`` it restricts; fails closed where they grow along different axes
    (give the count explicitly, ``keys`` / ``queries``)."""
    capped = mono_min([count, bound])
    if not is_mono(capped):
        raise DerivationError(f"keymask {name}: its count {count} and the {bound} it restricts grow differently by "
                         "direction; give keys / queries")
    return capped


def declared_key_extent(op):
    """Read the local physical count declaration, without inferring an extent from a growth monomial."""
    from . import of

    extent = key_position_count(op)
    scores = op.inputs[0]
    layout = scores.physical_layout
    if extent is None and layout is not None and len(layout) == len(scores.dims) + 3:
        extent = layout[2]
    producer = scores.producer
    if extent is None and producer is not None and of(producer).contracts_pairs:
        extent = key_position_count(producer)
    return extent


def _selected(op, scores, key, count, block):
    """A detached selection on a prefix of the scores' features, expanded over complete groups of keys."""
    query = scores.labels[1]
    group = key if block is None else term.Label("group", term.KEY, extent=("floordiv", key, block))
    prefix = scores.labels[3:len(scores.labels) - len(op.inputs[0].dims) + len(op.inputs[1].dims)]
    labels = (term.B, query, group, *prefix)
    selector = term.Input(labels, 1)
    chosen = term.Sel(labels, selector, group, count, finite=True)
    if block is None:
        return chosen
    slot = term.Label("slot", term.KEY, extent=block)
    complete = term.Label("complete", term.KEY)
    repeated = term.move((term.B, query, group, slot, *prefix), term.Bc(slot, block), chosen)
    flat = term.move((term.B, query, complete, *prefix), term.Radix((group, slot), (complete,), ("infer",)), repeated)
    return term.move((term.B, query, key, *prefix), term.Aff(complete, key, hi=("mod", key, block)), flat)


class Keymask(Primitive):
    kind = "keymask"
    sums_operands = False
    unit_constant = False
    gradient_order = first_order
    carries_copies = True                   # one mask per position pair for every slice of the dims
    first_step_excluded = None              # not `affine`: a top-k mask moves with its selector

    def defn(self, op):
        query = term.position(op.attrs["queries"])
        key = term.Label("k", term.KEY, count=op.attrs["keys"], extent=declared_key_extent(op))
        scores = term.Input(term.pair(op.inputs[0], query, key), 0)
        mode, count, block = (op.attrs[k] for k in ("mode", "count", "block"))
        if mode == "window":
            visible = term.Pred((query, key), ("and", ("<=", key, query), ("<", query, ("add", key, count))))
        elif mode == "blocks":
            visible = term.Pred((query, key), ("<", key, ("floordiv", query, block)))
        else:
            visible = _selected(op, scores, key, count, block)
        out = term.Co(scores.labels, "where", (visible, scores, term.Const((), float("-inf"))))

        def execute(xs, w, ctx):
            n = ctx.size(count) if isinstance(count, Dim) else count
            r = ctx.size(block) if block is not None else None
            x = xs[0].movedim((1, 2), (-2, -1))
            selector = xs[1].movedim((1, 2), (-2, -1)) if len(xs) > 1 else None
            return keymask(x, mode, n, r, selector).movedim((-2, -1), (1, 2))

        return term.Defn(out, execute)

    def visible_key_extent(self, op):
        # the term's cap is its mask's count: a one-key row (`RowSupport.singleton`) caps at 1, which the core does not
        if _support(op).singleton:
            return 1
        count, block = op.attrs["count"], op.attrs["block"]
        if op.attrs["mode"] == "blocks":
            return None
        return ("mul", count, block) if op.attrs["mode"] == "topk" and block is not None else count

    def dead_entries(self, op):
        return op.attrs["mode"] == "topk"       # an unselected key passes no gradient

    def multiplicative_inputs(self, op):
        return ((0, 1),) if len(op.inputs) > 1 else ()        # the selector's top-k gates the scores

    def index_map(self, op):
        scores = Map(unsure=True, passes=True)
        return IndexMap((scores,) + (Map(detached=True),) * (len(op.inputs) - 1), None, mask=_support(op))

    assumes = (SELECTION_FIXED, BALANCED_EXPOSURE)

    def own_stated(self, op, assumptions=None):
        if op.attrs["mode"] == "topk":
            return self.assumes                 # both are about the top-k selection
        # its maps' law and its input's Gram magnitude (`Assumptions.hidden_diagonals`) are stated, not derived; counts
        # it read, typical
        hidden = (provenance.GRAM_ACROSS_POSITIONS,) if hidden_diagonal(op, assumptions) is not None else ()
        return hidden + (() if all(op.attrs.get("given", (False, False))) else (TYPICAL_MASK_COUNTS,))

    def post_solve_premises(self, op, d, readers):
        if op.attrs["mode"] != "topk":
            return ()

        def failed(reason):
            return (Decided(RESELECTION_UPPER_BOUND.name, Decision.FAILED, f"{op.output.name}: {reason}"),)

        count = op.attrs["count"]
        if isinstance(count, Dim) and count.size != ONE:
            return failed(f"top-k count {count.size} is not fixed")
        if op.attrs["keys"] != ONE:
            return failed(f"top-k declared key count {op.attrs['keys']} is not fixed")
        roots = set(d.graph.loss_inputs + d.graph.return_inputs)
        sums, reason = _selection_readers(op.output, readers, roots)
        if reason is not None:
            return failed(reason)
        if not d.settled:
            return failed("held change not derived because the derivation is unsettled")

        for output, values in sums:
            held, scale = d.delta.get(output.name), d.trained(values.name)
            if held is None:
                return failed(f"{output.name}: no held change to cover the values' scale {scale}")
            if not scale.le(held):
                return failed(f"{output.name}: held change {held} falls below the values' scale {scale} on some ray")

        from ..claims import CONVEX_COMBINATION_DIAMETER      # cited in the reason, read by no rule
        sources = provenance.upstream_sources(d.graph, op.inputs[1])
        dependent = [output.name for output, values in sums if sources & provenance.upstream_sources(d.graph, values)]
        outputs = ", ".join(output.name for output, _ in sums)
        reason = (f"{op.output.name} at {outputs}: convex combinations over fixed key counts and a held change "
                  "reaching the values' scale. "
                  f"{CONVEX_COMBINATION_DIAMETER.name} bounds the re-selection by the value diameter.")
        decision = Decided(RESELECTION_UPPER_BOUND.name, Decision.DERIVED, reason + (
            f" The premise '{RESELECTION_VALUE_SCALE.name}' is stated at {', '.join(dependent)}." if dependent else
            " The selector and values have disjoint upstream sources: distinct graph inputs read as independent "
            "(the data law's assumption)."))
        return (decision, RESELECTION_VALUE_SCALE) if dependent else (decision,)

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
        "window" (the last ``count`` positions, causal), "blocks" (compressed entry i visible to query t iff floor(t /
        r) > i, r the size of the ``block`` dim) or "topk" (the top ``count`` keys of ``selector``, a pairwise tensor
        whose dims are a prefix of the scores': broadcast over the rest, e.g. one selection shared by every head; with a
        ``block`` dim of size r, the top ``count`` groups of r keys, the selector having one key per group). ``count``:
        an int (fixed) or a Dim (its size, growing as the Dim does). ``keys``: how the visible count grows (default:
        from ``count``, or for "blocks" the graph's ``seq`` over the block size, claims.KEYMASK_VISIBLE_COUNTS; a
        grouped top-k's count times r). ``queries``: how the number of queries seeing a key grows (default, from the
        input's query count Q: a window's min(w, Q) and block causality's Q, claims.KEYMASK_ATTENDING_COUNTS; top-k's
        max(1, Q k / K) under balanced exposure, claims.ROUTED_EFFECTIVE_POSITIONS, as a router's members). A read of
        the output gives the contraction behind it these counts (`base.read_pairs`)."""
        if mode not in MODES:
            raise ValueError(f"unknown keymask mode {mode!r}; one of {MODES}")
        if (mode == "topk") != (selector is not None):
            raise ValueError(f"keymask {name}: a selector is given exactly for mode 'topk'")
        if selector is not None and selector.dims != scores.dims[:len(selector.dims)]:
            raise ValueError(f"keymask {name}: selector dims {selector.dims} must prefix the scores' {scores.dims}")
        among = None if selector is None else visible_counts(selector, MASKED) or contracted_pairs(selector)
        selected = None             # top-k: the selected selector entries per query
        if mode == "blocks":
            if not isinstance(block, Dim):
                raise ValueError(f"keymask {name}: mode 'blocks' needs the block dim (its size r)")
            default = KEYMASK_VISIBLE_COUNTS.exponent(seq=graph.counts.seq, ratio=block.size)[0]
        else:
            if not isinstance(count, Dim) and (type(count) is not int or count < 1):
                raise ValueError(f"keymask {name}: mode {mode!r} needs a count (a positive integer or Dim)")
            if block is not None and mode != "topk":
                raise ValueError(f"keymask {name}: a block dim groups the keys of modes 'blocks' and 'topk' only")
            default = count.size if isinstance(count, Dim) else ONE
            if among is not None:
                default = _within(default, among.keys, name)    # no more than the selector's visible entries
            selected = default
            if block is not None:
                default = default + block.size          # each selected group shows its r member keys (exponents add)
        before = (visible_counts(scores, MASKED) or contracted_pairs(scores)
                  or PairCounts(graph.counts.seq, graph.counts.seq))
        # top-k: a key is seen by 1 + Binomial(Q - 1, k / K) of the Q queries both the scores and the selector show it
        # to, under balanced exposure, k of the K selector entries a query sees selected; a window by min(w, Q),
        # block causality by Q (each attained by a constant fraction of keys); none exceeds the keys and queries it
        # restricts (an earlier mask's, else the contraction's own)
        given = (keys is not None, queries is not None)
        if keys is None:
            keys = _within(default, before.keys, name)
        if queries is None:
            if before.queries is None or (among or before).queries is None:
                raise DerivationError(f"keymask {name}: the input query scale is unresolved; give queries")
            eligible = _within(before.queries, (among or before).queries, name)    # see the key and select it
            queries = (_within(mono_max(ROUTED_EFFECTIVE_POSITIONS.exponent(
                positions=eligible, top=selected, members=(among or before).keys)), eligible, name) if mode == "topk"
                else _within(*KEYMASK_ATTENDING_COUNTS.exponent(
                    window=default if mode == "window" else before.queries, queries=before.queries), name))
        if not all(is_mono(count) for count in (keys, queries)):
            raise DerivationError(f"keymask {name}: its counts ({keys}, {queries}) grow differently by direction")
        inputs = (scores,) if selector is None else (scores, selector)
        ranked = {} if selector is None else {"selector_axes": score_axes(graph, selector)}
        return graph._op(Keymask.kind, inputs, scores.dims, name, mode=mode, keys=keys, queries=queries, count=count,
                         block=block, score_axes=score_axes(graph, scores), **ranked,
                         **({"given": given} if any(given) else {}))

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
        """Whether every query sees its own position on matching axes (None: value dependent)."""
        mode = op.attrs["mode"]
        if mode == "window":
            return True
        if mode == "blocks":            # k < q // r <= q: never k = q
            return False
        return None                     # top-k: the selector decides

    def pair_restriction(self, op):
        own = shows_every_row(op)
        return KeyRestriction(PairCounts(op.attrs["keys"], op.attrs["queries"], op.attrs.get("given", (False, False))),
                              MASKED, empty=not own, diagonal=own)

    def carried(self, op):
        return op.inputs[:1]                # the scores' coordinates (e.g. heads), entry by entry

    def dependence(self, op):
        # `predict` keeps the scores' moments on the selected keys: a top-k selection independent of the scores
        return Dependence(((0, 1),) if op.attrs["mode"] == "topk" else ())

    def own_gains(self, op):
        return own_first("it replaces the masked entries")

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

    # ----- execution -------------------------------------------------------------------------------------------------
    def predict(self, op, xs, ctx):
        # the visible scores keep their moments; the restriction is noted for the softmax / attend downstream
        count = op.attrs["count"]
        block = op.attrs["block"]
        from .softmax import noted_visibility       # cycle: softmax imports this module
        # through ops keeping masked entries (a positive scale): the restrictions the selector and scores carry
        ctx.notes[op.output] = Visibility(op.attrs["mode"],
                                          count=ctx.size(count) if isinstance(count, Dim) else (count or 0),
                                          block=ctx.size(block) if block is not None else 1,
                                          within=noted_visibility(op.inputs[1], ctx) if len(op.inputs) > 1 else None,
                                          extent=noted_visibility(op.inputs[0], ctx))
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
        entries (groups expanded to their member keys), held fixed over the pass; the selector gets no gradient (its
        input is not recorded)."""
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
            chosen = members(chosen.movedim(2, -1), block, scores.shape[2]).movedim(-1, 2)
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
        # gradients at init (the measurement's): the indexer's readout-like operands are n^-1/2 there, not grown.
        # 64 seeds: the limiting row, W_z's damped slope, has k se 0.27 at 48 (allowance 0.25), ~0.23 at 64 (~ n^-1/2)
        return ConformanceCase(conformance_graph, allowance=SMALL_SIZES, optimizers=("adam",),
                               kwargs=(("base", base), ("seq", 8), ("batch", 2), ("seeds", 64),
                                       ("gradient_scale", "init")))

    # ----- frontend ----------------------------------------------------------------------------------------------------
    def traced(self):
        return (keymask, objective)

    def trace(self, builder, node, args):
        from ..errors import FrontendError
        from ..frontend import Value
        if node.target is objective:
            x = args[0]
            # a cross-entropy over the keys per query row (`validate._objective`), O(1) per entry
            builder.g.loss(x.tensor, Objective("cross_entropy", "sum" if x.tensor.dims else None, "mean", "mean"))
            builder.traced.objective_tensors[node.name] = x.tensor.name
            if (roles := x.loss_roles()) is not None:
                builder.traced.loss_roles[node.name] = roles
            return x
        scores = args[0]
        if [a.role for a in scores.axes[-2:]] != ["pos", "pos"]:
            raise FrontendError(f"{node.name}: keymask needs (..., queries, keys) position axes last")
        mode = builder.literal(node, 1, "mode")[0]
        counts = builder.literal(node, 2, "count")
        blocks = builder.literal(node, 3, "block")
        for values in (counts, blocks):
            if not all(v is None for v in values) and not all(type(v) is int and v > 0 for v in values):
                raise FrontendError(f"{node.name}: keymask counts and block sizes must be positive integers")
        count = counts[0] if len(set(counts)) == 1 else builder.dim(*counts)
        block = None if blocks[0] is None else builder.dim(*blocks)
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


def _hiding(op: Op) -> Op | None:
    """The contraction behind ``op`` where ``op``, block causality, is the one mask on a self-contraction (one tensor at
    both sides past `overlap.through`, so read coherent whatever the assumptions); None otherwise. A window before it
    can leave no key visible (k > q - w and k < q // r)."""
    behind = _behind(op)
    if behind is None:
        return None
    pairs, masks = behind
    a, b = (through(t) for t in pairs.inputs)
    return pairs if a is b and masks == (op,) and Keymask.own_position(op) is False else None


def hidden_diagonal(op: Op, assumptions) -> Mono | None:
    """The exponent of P^1/2 where ``op`` hides a self-contraction's coherent diagonal (`_hiding`;
    claims.CONTRACT_SELF_DIAGONAL), its Gram's the core's (`Assumptions.hidden_diagonals`); None where it hides none or
    the Gram is underived."""
    pairs = _hiding(op)
    if pairs is None or assumptions is None:
        return None
    return dict(assumptions.hidden_diagonals or ()).get(pairs.output.name)


def derived_diagonals(graph: Graph, decided: dict) -> tuple[tuple[str, Mono], ...]:
    """`Assumptions.hidden_diagonals` from the core's overlap decisions ``decided`` (`provenance.core_overlaps`): the
    Gram exponent of each contraction a keymask of ``graph`` hides the diagonal of."""
    hidden = {pairs.output.name for op in graph.ops if op.kind == Keymask.kind and (pairs := _hiding(op)) is not None}
    return tuple(sorted((name, decided[name][0]) for name in hidden if decided.get(name, (None,))[0] is not None))


def keeps_input_scale(op: Op, assumptions) -> bool:
    """Whether the visible scores are derived at the input scores' scale (claims.KEYMASK_RESTRICTION attained), the
    masks on the chain (`_behind`) provably leaving each row a key (all windows, all block causality, or one top-k):
    entries alike (neither one tensor past `overlap.through` nor init-coherent, `rules.init_coherent`; unresolved
    ``assumptions`` fail closed); or windows showing the coherent diagonal (both sides on one source's positions,
    `overlap.positions`) among a fixed count of keys (a growing count averages it down); or block causality whose
    first mask read the hidden diagonal (`hidden_diagonal`)."""
    behind = _behind(op)
    if behind is None:
        return False
    pairs, masks = behind
    shown = [Keymask.own_position(m) for m in masks]
    windows, blocks = (all(s is kind for s in shown) for kind in (True, False))
    if not (windows or blocks or masks == (op,) and op.attrs["mode"] == "topk"):
        return False
    a, b = (through(t) for t in pairs.inputs)
    if not (a is b or assumptions.init_coherent is None or rules.init_coherent(pairs, assumptions)):
        return True
    if windows:                         # the coherent entries on k = q
        return op.attrs["keys"] == ONE and positions(a) is positions(b)
    return blocks and len(masks) > 1 and hidden_diagonal(masks[0], assumptions) is not None


def conformance_graph() -> Graph:
    """DeepSeek-V4-style attention in miniature: heads of a fixed size, a causal window over the raw keys,
    block-pooled keys selected by a top-k over an indexer's scores and raw keys of the top-scored blocks (the same
    indexer's top-k over groups of r keys, Qwen3.8's QSA), one softmax over the three key sets (scores concatenated
    along keys), values = keys. The indexer (one fixed-size head, RMS-normalised query and pooled key as V4.1's indexer
    key) reads the stream detached and is trained by an objective of its own on its scores masked to the complete
    earlier blocks (DeepSeek-V3.2's indexer loss, `objective`)."""
    g = Graph()
    feats, d, heads, hd = g.dim("feats"), g.dim("d", width=1), g.dim("heads", width=1), g.dim("head_dim")
    di, block = g.dim("index_dim"), g.dim("block", base_size=2)
    h = g.linear(g.input("x", feats, encoding=DENSE), d, "W_in")
    q, kv = g.linear(h, (heads, hd), "W_q"), g.linear(h, (heads, hd), "W_kv")
    kv_pooled = g.pool(kv, g.linear(h, (heads, hd), "W_z", zero_init=True), block, "kv_pooled")
    near = g.keymask(g.contract(q, kv, over=hd, name="scores_near"), "near", "window", count=4)
    detached = g.stop_gradient(h, "h_detached")
    qi = g.norm(g.linear(detached, di, "W_qi"), "qi", gain=False)
    ki = g.norm(g.pool(g.linear(detached, di, "W_ki"), g.linear(detached, di, "W_zi", zero_init=True), block,
                       "ki_pooled", bias=False), "ki", gain=False)
    selector = g.keymask(g.contract(qi, ki, over=di, name="index"), "selector", "blocks", block=block)
    g.loss(selector, CROSS_ENTROPY)
    far = g.keymask(g.contract(q, kv_pooled, over=hd, name="scores_far"), "far", "topk", selector=selector, count=2)
    grouped = g.keymask(g.contract(q, kv, over=hd, name="scores_grouped"), "grouped", "topk", selector=selector,
                        count=1, block=block)
    probs = g.softmax(g.concat([near, far, grouped], (heads,), "scores", along="positions"), "probs", mask="none")
    values = g.concat([kv, kv_pooled, kv], (heads, hd), "values", along="positions")
    g.loss(g.linear(g.attend(probs, values, "attended"), g.dim("classes"), "W_out"), CROSS_ENTROPY)
    return g


# ----- the torch computation (layout: (batch, *dims, queries, keys)) ---------------------------------------------------

def shows_every_row(op) -> bool:
    """Whether every query row of a keymask shows a key: a window's (`visible`: query t sees keys t - count < k <= t)
    over unmasked scores whose queries and keys are a contraction's own positions (`Graph.contract` with no key count),
    reached through ops keeping both. The matching extents ensure key t exists."""
    axes = op.attrs["score_axes"]
    return Keymask.own_position(op) is True and axes is not None and axes[0] == axes[1] and _own_pairs(op.inputs[0])


def _unchanged_pairs(t) -> tuple[Op, ...]:
    """The contractions behind unchanged (query, key) axes. No inference through a join or a shift."""
    from . import of
    sources, seen, pending = [], set(), [t]
    while pending:
        x = pending.pop()
        if x in seen:
            continue
        seen.add(x)
        if (op := x.producer) is None:
            return ()
        if of(op).contracts_pairs:
            sources.append(op)
            continue
        maps, passed = of(op).index_map(op), of(op).pair_pullback_inputs(op)
        if not (maps.pairs or maps.mask is not None or entry(op, maps)[0]) or not passed:
            return ()
        pending.extend(op.inputs[i] for i in passed)
    return tuple(sources)


def _own_pairs(t) -> bool:
    sources = _unchanged_pairs(t)
    return bool(sources) and all(key_position_count(op) is None for op in sources)


def score_axes(graph, scores):
    """Physical query and key extents of unrestricted pairs, not the visible-count growth exponents."""
    if visible_keys(scores) is not None or not (sources := _unchanged_pairs(scores)):
        return None
    spans = extents(graph, building=True)
    keys = {spans[op.inputs[1]].axis for op in sources}
    if len(keys) != 1 or keys.intersection((None, FREE)) or spans[scores].axis in (None, FREE):
        return None
    return spans[scores].axis, keys.pop()


def _support(op: Op) -> RowSupport:
    """A rank selection preserves the selector's finite slots up to its cap, not its gradient."""
    axes = op.attrs["score_axes"]
    group_dim = op.attrs["block"] if op.attrs["mode"] == "topk" else None
    group = 1 if group_dim is None else group_dim.extent
    if axes is None or type(group) is not int:
        return RowSupport()
    mask, count = op, axes[1]
    if op.attrs["mode"] == "topk":
        mask, count = op.inputs[1].producer, op.attrs["count"]
        keys = axes[1] if group_dim is None else ("floordiv", axes[1], group_dim)
        if mask is None or mask.kind != Keymask.kind:
            matched = op.attrs["selector_axes"] == (axes[0], keys)
            return RowSupport(singleton=matched and group == 1 and exact_count(count) == 1)
        if mask.attrs["score_axes"] != (axes[0], keys):
            return RowSupport()
        axes = mask.attrs["score_axes"]
    unknown = RowSupport(singleton=group == 1 and exact_count(count) == 1)
    if mask.attrs["mode"] == "blocks":
        ratio, width = mask.attrs["block"].extent, axes[1]
        if type(ratio) is not int:
            return unknown
    elif shows_every_row(mask):
        ratio, width = None, mask.attrs["count"]
    else:
        return unknown
    one, _ = mask_lag(*axes, count, width, ratio, group, 1)
    two, short = mask_lag(*axes, count, width, ratio, group, 2)
    return RowSupport(one, two, short)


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
            ranked = selector.detach().masked_fill(~finite, float("-inf"))         # a nonfinite entry takes no rank
            top = ranked.topk(min(count, selector.shape[-1]), dim=-1).indices
            return members(torch.zeros_like(finite).scatter(-1, top, True) & finite, block, Tk)
        from .. import torch_ops
        return torch_ops.select(draw)
    raise ValueError(f"unknown keymask mode {mode!r}")


def members(chosen, block: int | None, keys: int):
    """A selection over the keys // ``block`` complete groups of consecutive keys (last dim) expanded to its ``keys``
    member keys; keys past the last complete group are unselected. ``block`` None: ``chosen`` itself."""
    import torch
    if block is None:
        return chosen
    if chosen.shape[-1] != keys // block:
        raise ValueError(f"a grouped top-k over {keys} keys in groups of {block} has {keys // block} complete groups, "
                         f"not the selector's {chosen.shape[-1]}")
    expanded = chosen.repeat_interleave(block, dim=-1)
    return torch.cat([expanded, expanded.new_zeros(*expanded.shape[:-1], keys - expanded.shape[-1])], dim=-1)


def keymask(scores, mode: str, count: int | None = None, block: int | None = None, selector=None):
    """Scores (batch, *dims, queries, keys) with the keys a query does not see set to -inf (`Keymask`): mode
    "window" (the last ``count`` positions), "blocks" (entry i visible to query t iff t // ``block`` > i) or "topk" (the
    top ``count`` keys of ``selector``, (batch, *prefix of dims, queries, keys), among its finite entries; with
    ``block``, the top ``count`` groups of ``block`` keys, the selector having one key per group)."""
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
    random among the ``within`` restriction, the selector being independent of the scores at init, of groups of
    ``block`` keys among the scores' ``extent``, None: T), "joint" (the ``parts`` concatenated along keys); ``sink``:
    the logit of a sink slot in the denominator (None: none)."""
    mode: str
    count: int = 0
    block: int = 1
    within: "Visibility | None" = None
    parts: tuple = ()
    sink: float | None = None
    extent: "Visibility | None" = None

    @classmethod
    def join(cls, notes) -> "Visibility":
        return cls("joint", parts=tuple(notes))

    def with_sink(self, sink: float) -> "Visibility":
        return Visibility(self.mode, self.count, self.block, self.within, self.parts, sink, self.extent)

    def keys(self, T: int) -> int:
        if self.mode == "blocks":
            return T // self.block
        if self.mode == "topk" and self.block > 1:      # the scores' own keys, a tail past the last group masked
            return self.extent.keys(T) if self.extent is not None else T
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
            groups = keys // self.block
            allowed = self.within.mask(T, groups) if self.within is not None else np.ones((T, groups), dtype=bool)
            rng = np.random.default_rng(0)
            out = np.zeros((T, keys), dtype=bool)
            for t in range(T):
                for group in rng.permutation(np.flatnonzero(allowed[t]))[:self.count]:
                    out[t, group * self.block:(group + 1) * self.block] = True
            return out if self.extent is None else out & self.extent.mask(T, keys)   # the scores' own mask stands
        if self.mode == "joint":
            return np.concatenate([p.mask(T) for p in self.parts], axis=1)
        raise ValueError(f"unknown visibility {self.mode!r}")


def _visible(op, step):
    """The scores (batch, queries, keys, *lead) a keymask may show: a top-k selection is value dependent, so any key
    whose selector entry (its group's) is not infinite (NaN: unknown, so selectable)."""
    mode, count, block = op.attrs["mode"], op.attrs["count"], op.attrs["block"]
    shape = step.shapes[0]
    block = None if block is None else step.ctx.size(block)
    if mode == "topk":
        selectable = members(~step.constants[1].isinf().movedim(2, -1), block, shape[2]).movedim(-1, 2)
        return selectable.reshape(*selectable.shape, *[1] * (len(shape) - selectable.dim()))
    shown = visible(mode, shape[1], shape[2], step.ctx.size(count) if isinstance(count, Dim) else count, block)
    return shown.reshape(1, *shape[1:3], *[1] * (len(shape) - 3))
