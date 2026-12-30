"""The context axis (sequence length T): which parameters' step coefficients hold along a moving context.

One sequence's gradient G = sum_u g_u x_u^T has P_eff = T sum_u |x_u|^2 |g_u|^2 / tr(K_x K_g): a joint Gram statistic of
inputs and cotangents (findings 2026-12-25), the product of their own counts only where the two are independent. The
engine derives no count along the context from its read analysis, which only refuses: a parameter whose cotangent mixes
positions on some path (`mixing_reads`, decided in the verified core) has its step not derived where the context moves,
up or down (`Rule.step_limits`); the others read the declared P_eff under `CONTEXT_JOINT_COUNT` and `CONTEXT_IN_BATCH`. Clocks and decay along the
context are not derived (`CONTEXT_CLOCKS`).
"""
from __future__ import annotations

from . import core
from .assumptions import Stated
from .exponents import ONE, Mono, is_mono

CONTEXT_JOINT_COUNT = Stated(
    "joint context count",
    "Along seq a use's step reads the declared P_eff as its effective count, which is the joint Gram statistic "
    "T sum|x_u|^2|g_u|^2 / tr(K_x K_g) of its inputs and cotangents over a sequence (the product of their separate "
    "counts only for independent inputs and cotangents); its cotangent mixes no positions on any path.")

CONTEXT_IN_BATCH = Stated(
    "context count of a fresh tested use",
    "The declared count is a fresh tested use's, 1/P_eff = phi/r_s + (1 - phi)/r_nu (phi the input energy's share in "
    "a part of count r_s); the in-batch form's signal self cross term 2 phi / B is not included.")

CONTEXT_CLOCKS = Stated(
    "context clocks not derived",
    "Along seq the betas' clocks (1 - beta1, 1 - beta2) and weight decay are not derived: their seq exponent is 0 by "
    "default, not a derived rule and not the batch axis's SDE clock.")


def mixing_reads(graph) -> dict[int, frozenset[str]] | None:
    """Per tensor (by id), why each mixing read some path of its cotangent reaches does: the verified core's closure
    (`core.context_reads`, `ContextReads.run_sound`) over each op's index map (an op of none mixing), each stream
    update reaching its stream start (whose later layers read it); None without that closure."""
    from .graph import Graph
    from .index_maps import unknown
    from .primitives import of
    from .primitives.base import laid_out_pairwise
    ids: dict[int, int] = {}

    def tensor(t):
        return ids.setdefault(id(t), len(ids))

    ops, mapped = [], []
    for op in graph.ops:
        declared = of(op).index_map(op)
        maps = None if declared == unknown(op) else declared.inputs
        mapped.append(maps is not None)
        ops.append((tensor(op.output), laid_out_pairwise(op.output), [
            (tensor(x), False, "top", "top", False, False, False, False, laid_out_pairwise(x)) if maps is None else
            (tensor(x), True, m.kind, m.keys, m.moves, m.through, m.unsure, m.detached, laid_out_pairwise(x))
            for x, m in zip(op.inputs, maps or [None] * len(op.inputs))]))
    streams = [(tensor(op.output), tensor(Graph.stream_of(op.output))) for op in graph.ops if op.stream_role == "update"]
    found = core.context_reads(ops, streams)
    if found is None:
        return None

    def why(i, keyed):
        out = graph.ops[i].output
        if keyed:
            return f"a coupling across keys at {out.name}"
        if not mapped[i]:
            return f"an op of no index map at {out.name}"
        return ("a pairwise score's key side" if laid_out_pairwise(out) else "a read across positions") + f" at {out.name}"

    return {key: frozenset(why(*read) for read in found[n]) for key, n in ids.items()}


def context_growths(graph) -> tuple[Mono, ...]:
    """How the context grows: the declared seq, P_eff and hard use count net of the batch (`batch_factor`), each traced
    input's position extent and each op's key and query counts."""
    from .graph import batch_factor
    found = [graph.counts.seq, graph.positions, graph.uses - batch_factor(graph.uses, None, "the graph's uses"),
             *(scale for _, scale in graph.counts.position_extents.values() if scale is not None),
             *(op.attrs[key] for op in graph.ops for key in ("keys", "queries") if is_mono(op.attrs.get(key)))]
    return tuple(dict.fromkeys(g for g in found if g != ONE))


def context_reading(graph) -> tuple[tuple[Mono, ...], dict[str, str]]:
    """(the context's growths, each trained parameter whose cotangent mixes positions -> why); ((), {}) where the context
    is fixed. Without the core's closure every trained parameter is limited (`core.UNAVAILABLE`)."""
    growths = context_growths(graph)
    if not growths:
        return (), {}
    reads = mixing_reads(graph)
    trained = [op for op in graph.ops if op.param is not None and op.param.trainable]
    if reads is None:
        return growths, {op.param.name: f"not derived along the context: {core.UNAVAILABLE.name}: cannot decide which "
                         "cotangents mix positions" for op in trained}
    found: dict[str, set[str]] = {}
    for op in trained:
        if reads[id(op.output)]:
            found.setdefault(op.param.name, set()).update(reads[id(op.output)])
    return growths, {name: "not derived along the context: its cotangent mixes positions through "
                     + ", ".join(sorted(why)[:3]) + (f" and {len(why) - 3} more" if len(why) > 3 else "")
                     for name, why in found.items()}
