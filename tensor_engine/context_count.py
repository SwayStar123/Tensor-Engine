"""The context axis (sequence length T): which parameters' step coefficients hold along a moving context.

One sequence's gradient G = sum_u g_u x_u^T has P_eff = T sum_u |x_u|^2 |g_u|^2 / tr(K_x K_g): a joint Gram statistic of
inputs and cotangents (findings 2026-12-25), the product of their own counts only where the two are independent. The
engine derives no count along the context from its read analysis, which only refuses: a parameter whose cotangent mixes
positions on some path (`mixing_reads`) has its step not derived where the context moves, up or down (`Rule.step_limits`);
the others read the declared P_eff under `CONTEXT_JOINT_COUNT` and `CONTEXT_IN_BATCH`. Clocks and decay along the
context are not derived (`CONTEXT_CLOCKS`).
"""
from __future__ import annotations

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


def _mixes(consumer, slot: int, m) -> str | None:
    """Why ``consumer`` reading its input ``slot`` through Map ``m`` mixes its cotangent over positions; None: each entry
    reads its own position (a pairwise output's: its query's)."""
    from .index_maps import KEY_KEEPS
    from .primitives.base import laid_out_pairwise
    if m.kind == "identity" and m.keys in KEY_KEEPS and not (m.moves or m.through or m.unsure):
        return None
    side = "a pairwise score's key side" if laid_out_pairwise(consumer.output) else "a read across positions"
    return f"{side} at {consumer.output.name}"


def _couples_keys(consumer, slot: int, m) -> str | None:
    """Why ``consumer``, reading a pairwise input into a pairwise output at its own query, couples the cotangents of one
    query's keys (a softmax over keys: its Jacobian mixes the row); None: it reads each key at its own."""
    from .primitives.base import laid_out_pairwise
    if laid_out_pairwise(consumer.output) and laid_out_pairwise(consumer.inputs[slot]) and m.keys != "identity":
        return f"a coupling across keys at {consumer.output.name}"
    return None


def mixing_reads(graph) -> dict[int, frozenset[tuple[str, bool]]]:
    """Per tensor (by id), every mixing read some path of its cotangent reaches, as (why, keyed): position mixing
    (`_mixes`, an op of no index map counting as one) or, keyed, a coupling of one query's keys (`_couples_keys`). A
    keyed read stays at its query, so it is dropped where a pairwise output reads a per-position input (a score's
    query). One pass over the ops in reverse (topological) order."""
    from .primitives import of
    from .primitives.base import laid_out_pairwise
    reads: dict[int, set[tuple[str, bool]]] = {}
    for op in reversed(graph.ops):
        downstream = reads.setdefault(id(op.output), set())
        try:
            maps = of(op).index_map(op).inputs
        except (NotImplementedError, ValueError):
            maps = None
        for slot, x in enumerate(op.inputs):
            found = reads.setdefault(id(x), set())
            if maps is None:
                found.add((f"an op of no index map at {op.output.name}", False))
            elif maps[slot].detached:
                continue
            elif (why := _mixes(op, slot, maps[slot])) is not None:
                found.add((why, False))
            else:
                if (keyed := _couples_keys(op, slot, maps[slot])) is not None:
                    found.add((keyed, True))
                summed = laid_out_pairwise(op.output) and not laid_out_pairwise(x)
                found.update(r for r in downstream if not (summed and r[1]))
    return {key: frozenset(value) for key, value in reads.items()}


def context_growths(graph) -> tuple[Mono, ...]:
    """How the context grows: the declared seq, each traced input's position extent and each op's key count."""
    found = [graph.counts.seq, *(scale for _, scale in graph.counts.position_extents.values() if scale is not None),
             *(op.attrs["keys"] for op in graph.ops if is_mono(op.attrs.get("keys")))]
    return tuple(dict.fromkeys(g for g in found if g != ONE))


def context_reading(graph) -> tuple[tuple[Mono, ...], dict[str, str]]:
    """(the context's growths, each trained parameter whose cotangent mixes positions -> why); ((), {}) where the context
    is fixed."""
    growths = context_growths(graph)
    if not growths:
        return (), {}
    reads = mixing_reads(graph)
    found: dict[str, set[str]] = {}
    for op in graph.ops:
        if op.param is not None and op.param.trainable and reads[id(op.output)]:
            found.setdefault(op.param.name, set()).update(why for why, _ in reads[id(op.output)])
    return growths, {name: "not derived along the context: its cotangent mixes positions through "
                     + ", ".join(sorted(why)[:3]) + (f" and {len(why) - 3} more" if len(why) > 3 else "")
                     for name, why in found.items()}
