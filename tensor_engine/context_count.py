"""The context axis (sequence length T): which parameters' step coefficients hold along a growing seq.

One sequence's gradient G = sum_u g_u x_u^T has P_eff = T sum_u |x_u|^2 |g_u|^2 / tr(K_x K_g): a joint Gram statistic of
inputs and cotangents (findings 2026-12-25), the product of their own counts only where the two are independent. The
engine derives no count along seq from its read analysis, which only refuses: a parameter whose cotangent mixes positions
on some path (`mixing_reads`) has its step not derived where seq moves (`Rule.step_limits`); the others read the declared
P_eff under `CONTEXT_JOINT_COUNT` and `CONTEXT_IN_BATCH`. Clocks and decay along seq are not derived (`CONTEXT_CLOCKS`).
"""
from __future__ import annotations

from .assumptions import Stated
from .exponents import ONE, Mono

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
    """Why ``consumer`` reading its input ``slot`` through Map ``m`` mixes its cotangent over positions; None: it reads
    each position (a pairwise output's: its query's) at its own, every key kept."""
    from .index_maps import KEY_KEEPS
    from .primitives.base import laid_out_pairwise
    if m.kind == "identity" and m.keys in KEY_KEEPS and not (m.moves or m.through or m.unsure):
        return None
    side = "a pairwise score's key side" if laid_out_pairwise(consumer.output) else "a read across positions"
    return f"{side} at {consumer.output.name}"


def mixing_reads(graph) -> dict[int, frozenset[str]]:
    """Per tensor (by id), every mixing read (`_mixes`) some path of its cotangent reaches, an op with no index map
    counting as one: one pass over the ops in reverse (topological) order."""
    from .primitives import of
    reads: dict[int, set[str]] = {}
    for op in reversed(graph.ops):
        downstream = reads.setdefault(id(op.output), set())
        try:
            maps = of(op).index_map(op).inputs
        except (NotImplementedError, ValueError):
            maps = None
        for slot, x in enumerate(op.inputs):
            found = reads.setdefault(id(x), set())
            if maps is None:
                found.add(f"an op of no index map at {op.output.name}")
            elif not maps[slot].detached:
                why = _mixes(op, slot, maps[slot])
                found.update(downstream if why is None else {why})
    return {key: frozenset(value) for key, value in reads.items()}


def context_reading(graph) -> tuple[Mono, dict[str, str]]:
    """(the context's growth, each trained parameter whose cotangent mixes positions -> why) of a graph whose seq grows;
    (ONE, {}) where it does not."""
    growth = graph.counts.seq
    if growth == ONE:
        return ONE, {}
    reads = mixing_reads(graph)
    found: dict[str, set[str]] = {}
    for op in graph.ops:
        if op.param is not None and op.param.trainable and reads[id(op.output)]:
            found.setdefault(op.param.name, set()).update(reads[id(op.output)])
    return growth, {name: "not derived along seq: its cotangent mixes positions through " + ", ".join(sorted(why)[:3])
                    + (f" and {len(why) - 3} more" if len(why) > 3 else "") for name, why in found.items()}
