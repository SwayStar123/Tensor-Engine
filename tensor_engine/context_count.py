"""The context axis (sequence length T): how many effectively independent uses a weight gradient sums over a sequence,
and how each parameter use reads it.

A use's gradient over one sequence is G = sum_u g_u x_u^T, so ||G||_F^2 = sum_{u,v} (x_u . x_v)(g_u . g_v) = tr(K_x K_g)
and P_eff = T sum_u |x_u|^2 |g_u|^2 / tr(K_x K_g): a joint Gram statistic of input and cotangent. Its mean factors into
the inputs' and the cotangents' coherences only where the two are independent; a lookup-fed or attention-fed use, whose
input and cotangent depend on one token, is not that case. Counts are stated on levels: an equicorrelated joint kernel
(off-diagonal rho) has P_eff = T / (1 + (T - 1) rho), within a factor 2 of min(T, 1 / rho).

Along a growing seq a use's count is read from where its cotangent first mixes positions (`cotangent_reads`): a
position-wise path keeps the graph's declared P_eff; a causal average's values read T^0 (`CAUSAL_VALUE_COUNT`); a
pairwise score's key side leaves the step coefficients undetermined. Clocks and weight decay along seq are not
derived (`CONTEXT_CLOCKS`).
"""
from __future__ import annotations

import math
from enum import Enum

import numpy as np

from .assumptions import Stated
from .exponents import Mono

ZETA3 = 1.2020569031595942

CONTEXT_JOINT_COUNT = Stated(
    "joint context count",
    "A use's effective count over a sequence is the joint Gram statistic T sum|x_u|^2|g_u|^2 / tr(K_x K_g) of its "
    "inputs and cotangents, not the product of their separate counts (equal only for independent inputs and "
    "cotangents); its exponent along seq is read where the cotangent first mixes positions: none (the declared P_eff) "
    "or a causal average's values (T^0).")

CAUSAL_VALUE_COUNT = Stated(
    "causal value count",
    "The values of a causal average (query i weighting its i visible keys alike, as at init) get cotangent "
    "c_j = sum_{i >= j} g_i / i: for centred cotangents, i.i.d. across queries, the per-use energies w_j = "
    "sum_{i >= j} 1 / i^2 have participation count H_T^2 / sum_j w_j^2 -> (ln T)^2 / (3 zeta(3)): T^0 up to (ln T)^2 "
    "(`causal_value_count`). Coherent cotangents (one g at every query) make it Theta(T), the hard count: not read.")

CONTEXT_CLOCKS = Stated(
    "context clocks not derived",
    "Along seq the betas' clocks (1 - beta1, 1 - beta2) and weight decay are not derived: they print seq^0 by default, "
    "not as a derived rule and not as the batch axis's SDE clocks.")


class Cotangent(Enum):
    """Where a use's cotangent first mixes positions (`cotangent_reads`)."""
    POSITION_WISE = "position-wise"     # never: each position's cotangent is its own output's
    CAUSAL_VALUE = "causal value"       # summed over the queries at or after it by a causal average
    KEYS = "keys"                       # through a pairwise score's key side
    OTHER = "other"                     # another mixing read, or an op whose index map is not known


def inverse_count(kx: np.ndarray, kg: np.ndarray) -> float:
    """1 / P_eff = tr(K_x K_g) / (T sum_u K_x[u, u] K_g[u, u]) for one sequence's input and cotangent Gram matrices."""
    diagonal = float(np.dot(np.diag(kx), np.diag(kg)))
    return float(np.sum(kx * kg)) / (len(kx) * diagonal)


def centred(k: np.ndarray) -> np.ndarray:
    """H K H, H = I - 11^T / T: the Gram matrix of the same vectors less their sequence mean."""
    return k - k.mean(0) - k.mean(1)[:, None] + k.mean()


def centred_overlap(a: np.ndarray, b: np.ndarray) -> float:
    """tr(H a H b) / T^2 = P - 2 mean_u r_a(u) r_b(u) + m_a m_b, P = mean(a * b) the raw overlap, r the row means, m
    the grand means (a = b: P - 2 mean r^2 + m^2). Centring either side centres both."""
    return float(np.mean(a * b) - 2 * np.mean(a.mean(1) * b.mean(1)) + a.mean() * b.mean())


def equicorrelated_count(length: int, rho: float) -> float:
    """P_eff of a joint kernel with unit diagonal and off-diagonal ``rho``: T / (1 + (T - 1) rho), in
    [min(T, 1 / rho) / 2, min(T, 1 / rho)]; its crossover is the level T = 1 / rho (rho = rho_x rho_g for independent
    inputs and cotangents: centred cotangents of coherence rho cross at rho^-2)."""
    return length / (1 + (length - 1) * rho)


def alignment_inverse(signal: float, signal_count: float, noise_count: float, batch: int | None = None) -> float:
    """1 / P_eff of an input whose energy share ``signal`` (phi) lies in a part of count r_s and the rest in one of
    count r_nu: phi / r_s + (1 - phi) / r_nu for a fresh tested input, the same law as `inverse_count` (linear in
    K_x). In batch (``batch`` B: the tested use among the step's), the signal's self cross term 2 phi / B adds."""
    fresh = signal / signal_count + (1 - signal) / noise_count
    return fresh if batch is None else fresh + 2 * signal / batch


def causal_value_weights(length: int, coherent: bool = False) -> np.ndarray:
    """Per-use energies w_j of a causal uniform average's values (|x_j| = 1): sum_{i >= j} 1 / i^2 for centred i.i.d.
    unit cotangents, (sum_{i >= j} 1 / i)^2 for one coherent one."""
    inverse = 1 / np.arange(1, length + 1)
    if coherent:
        return np.cumsum(inverse[::-1])[::-1] ** 2
    return np.cumsum((inverse ** 2)[::-1])[::-1]


def participation(weights: np.ndarray) -> float:
    """(sum w)^2 / sum w^2."""
    return float(weights.sum() ** 2 / np.square(weights).sum())


def causal_value_count(length: int) -> float:
    """The leading form of `participation(causal_value_weights(T))`: (ln T)^2 / (3 zeta(3)), sum_j w_j^2 -> 3 zeta(3)
    exactly (zeta(2) only under w_j ~ 1 / j, which misses the small j)."""
    return math.log(length) ** 2 / (3 * ZETA3)


def _context_axes(graph) -> frozenset[str]:
    return frozenset(graph.counts.seq.axes)


def _off_context(count: Mono, axes: frozenset[str]) -> Mono:
    return Mono.from_dict({axis: power for axis, power in count.powers if axis not in axes})


def _causal(t) -> bool:
    """Whether pairwise ``t``'s weights show each query only the keys at or before it: some op on its pairwise path
    reads keys by prefix (`index_maps.Map.keys`)."""
    from .primitives import of
    from .primitives.base import laid_out_pairwise
    todo, seen = [t], set()
    while todo:
        x = todo.pop()
        if x.producer is None or id(x) in seen or not laid_out_pairwise(x):
            continue
        seen.add(id(x))
        try:
            maps = of(x.producer).index_map(x.producer).inputs
        except (NotImplementedError, ValueError):
            return False
        if any(m.keys == "prefix" for m in maps):
            return True
        todo.extend(x.producer.inputs)
    return False


def _read(consumer, slot: int, m) -> Cotangent | None:
    """How ``consumer`` reading its input ``slot`` through Map ``m`` mixes its cotangent; None: it does not."""
    from .index_maps import KEY_KEEPS
    from .primitives.base import laid_out_pairwise
    if m.kind == "identity" and m.keys in KEY_KEEPS and not m.moves:
        return None
    if laid_out_pairwise(consumer.output):
        return Cotangent.KEYS if m.kind in ("all", "across", "prefix") else Cotangent.OTHER
    weights = [x for k, x in enumerate(consumer.inputs) if k != slot and laid_out_pairwise(x)]
    if m.keys == "identity" and len(weights) == 1 and _causal(weights[0]):
        return Cotangent.CAUSAL_VALUE
    return Cotangent.OTHER


def _first_reads(graph) -> dict[int, frozenset[Cotangent]]:
    """Per tensor (by id), the first mixing reads its cotangent's paths reach (`_read`), POSITION_WISE for a path ending
    at a tensor no op reads: one pass over the ops in reverse (topological) order."""
    from .primitives import of
    reads: dict[int, set[Cotangent]] = {}
    for op in reversed(graph.ops):
        if id(op.output) not in reads:
            reads[id(op.output)] = {Cotangent.POSITION_WISE}
        try:
            maps = of(op).index_map(op).inputs
        except (NotImplementedError, ValueError):
            maps = None
        for slot, x in enumerate(op.inputs):
            found = reads.setdefault(id(x), set())
            if maps is None:
                found.add(Cotangent.OTHER)
            elif not maps[slot].detached:
                read = _read(op, slot, maps[slot])
                found.update(reads[id(op.output)] if read is None else {read})
    return {key: frozenset(value) for key, value in reads.items()}


def _kind(found: frozenset[Cotangent]) -> Cotangent:
    if len(found) == 1:
        return next(iter(found))
    return Cotangent.OTHER if found else Cotangent.POSITION_WISE


def cotangent_reads(graph) -> dict[str, Cotangent]:
    """Per parameter use (its output's name), where its cotangent first mixes positions: following each consumer that
    reads it at its own position (a pairwise one: its query's) to the first that does not (`index_maps.Map`). KEYS or
    CAUSAL_VALUE (`_causal` weights) where every path's first mixing read is that one, POSITION_WISE where none mixes,
    else OTHER."""
    reads = _first_reads(graph)
    return {op.output.name: _kind(reads[id(op.output)]) for op in graph.ops if op.param is not None}


def matrix_uses(graph):
    """The trained parameter uses whose P_eff a step reads (`positions` set)."""
    return [op for op in graph.ops if op.param is not None and op.param.trainable and "positions" in op.attrs]


def refreshed_counts(graph) -> dict[str, Mono]:
    """Each causal value use's P_eff (by its output's name) with its context powers dropped (T^0,
    `CAUSAL_VALUE_COUNT`)."""
    axes = _context_axes(graph)
    if not axes:
        return {}
    reads = cotangent_reads(graph)
    return {op.output.name: _off_context(op.attrs["positions"], axes) for op in matrix_uses(graph)
            if reads[op.output.name] is Cotangent.CAUSAL_VALUE}


def context_reading(graph) -> tuple[tuple[Stated, ...], dict[str, tuple[Stated, ...]], dict[str, str]]:
    """(whole-derivation statements, per-parameter statements, parameters whose step coefficients are open and why) of
    a graph whose seq grows: the clocks and decay not derived, each causal value use's count, each key-side use's lr,
    eps and decay (its forward is unaffected)."""
    if not _context_axes(graph):
        return (), {}, {}
    per: dict[str, tuple[Stated, ...]] = {}
    keys: dict[str, str] = {}
    reads = cotangent_reads(graph)
    for op in matrix_uses(graph):
        read, name = reads[op.output.name], op.param.name
        if read is Cotangent.CAUSAL_VALUE:
            per[name] = tuple(dict.fromkeys(per.get(name, ()) + (CONTEXT_JOINT_COUNT, CAUSAL_VALUE_COUNT)))
        elif read is Cotangent.KEYS:
            keys[name] = "not derived along seq: its cotangent reaches it through a pairwise score's key side, whose " \
                         "joint context count is open"
    return (CONTEXT_CLOCKS,), per, keys
