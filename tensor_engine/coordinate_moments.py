"""Exact first-step statistics through fixed coordinate maps: fixed-table quadrature and products of operands that share a
coordinate source (Wick moments for Gaussian sources, indicator laws for one-hot and position-index sources)."""
from __future__ import annotations

import collections
import functools
import math
from dataclasses import replace

import numpy as np

from .step_constants import Stat, StepContext
from .use_kernels import Uses, across_matrix, across_mean, mean_offdiagonal


def table_scaled(sc: StepContext, stat: Stat, table: np.ndarray) -> Stat:
    """Statistics of ``table * x`` under the stated coordinate law, by exact finite-table quadrature."""
    base = stat if stat.table is None else stat.table_base
    combined = table if stat.table is None else stat.table * table
    if base is None:
        raise ValueError("fixed table composition is missing its base statistic")
    lineage = stat.lineage
    position_values = None
    if lineage is not None and lineage[1] == "position_index":
        if combined.shape[0] > combined.shape[1]:
            raise ValueError("position-index fixed table has fewer features than positions")
        position_values = combined[np.arange(combined.shape[0]), np.arange(combined.shape[0])]
    probabilities = None if lineage is None else lineage[4]
    values = combined if position_values is None else position_values
    if position_values is None and probabilities is not None:
        measure = probabilities[lineage[2]]
        power = float(np.mean(np.sum(measure * values ** 2, axis=1)))
        fourth = float(np.mean(np.sum(measure * values ** 4, axis=1)))
        absolute = float(np.mean(np.sum(measure * np.abs(values), axis=1)))
    else:
        power = float(np.mean(values ** 2))
        fourth = float(np.mean(values ** 4))
        absolute = float(np.mean(np.abs(values)))
    if lineage is not None:
        weights = lineage[3] * table
        weight_values = (weights if lineage[1] != "position_index" else
                         weights[np.arange(weights.shape[0]), np.arange(weights.shape[0])])
        weight_power = (float(np.mean(np.sum(measure * weight_values ** 2, axis=1)))
                        if position_values is None and probabilities is not None else float(np.mean(weight_values ** 2)))
        weights = weights / math.sqrt(weight_power) if weight_power else np.zeros_like(weights)
        lineage = (*lineage[:3], weights, probabilities)
    if power == 0:
        uses = sc.uses_of(base)
        zero_uses = Uses(np.zeros_like(uses.within), np.zeros_like(across_matrix(uses)),
                         np.zeros_like(uses.within), np.zeros_like(across_matrix(uses)),
                         np.zeros_like(uses.within), np.zeros_like(across_matrix(uses)))
        return replace(base, rms=0.0, abs_mean=0.0, kurt=0.0, rho=0.0, rho_across=0.0,
                       uses=zero_uses, lineage=lineage, table=combined, table_base=base)
    uses = sc.uses_of(base)
    if position_values is None and probabilities is not None:
        coordinates = lineage[2]
        collision = float(np.sum(probabilities ** 2))
        same = coordinates[:, None, :, None] == coordinates[None, :, None, :]
        joint = probabilities[coordinates[:, None, :, None]] * probabilities[coordinates[None, :, None, :]]
        conditional = np.sum(same * joint * combined[:, None, :, None] * combined[None, :, None, :], axis=(2, 3)) / collision
        gram_across = conditional / power
        gram = gram_across.copy()
        np.fill_diagonal(gram, np.sum(probabilities[coordinates] * combined ** 2, axis=1) / power)
        conditional_fourth = np.sum(
            same * joint * combined[:, None, :, None] ** 2 * combined[None, :, None, :] ** 2, axis=(2, 3),
        ) / collision
        fourth_cross_across = conditional_fourth / power ** 2
        fourth_cross = fourth_cross_across.copy()
        np.fill_diagonal(fourth_cross, np.sum(probabilities[coordinates] * combined ** 4, axis=1) / power ** 2)
    else:
        gram = (np.mean(combined[:, None, :] * combined[None, :, :], axis=2) / power
                if position_values is None else position_values[:, None] * position_values[None, :] / power)
        fourth_cross = (np.mean(combined[:, None, :] ** 2 * combined[None, :, :] ** 2, axis=2) / power ** 2
                        if position_values is None else
                        position_values[:, None] ** 2 * position_values[None, :] ** 2 / power ** 2)
        gram_across = gram
        fourth_cross_across = fourth_cross
    within = uses.within * gram
    across = across_matrix(uses) * gram_across
    if position_values is None and probabilities is not None:
        spread = (np.zeros_like(uses.within) if uses.spread_within is None else uses.spread_within)
        spread = (spread + uses.within ** 2) * fourth_cross - within ** 2
        base_spread_across = across_matrix(uses, spread=True)
        spread_across = (base_spread_across + across_matrix(uses) ** 2) * fourth_cross_across - across ** 2
    else:
        spread = None if uses.spread_within is None else uses.spread_within * gram ** 2
        spread_across = across_matrix(uses, spread=True) * gram_across ** 2
    diagonal = np.diag(uses.within)
    if position_values is None and probabilities is not None:
        width_within = np.zeros_like(within)
        width_across = np.zeros_like(across)
    else:
        width_within = fourth_cross * (diagonal[:, None] * diagonal[None, :] + uses.within ** 2)
        base_across = across_matrix(uses)
        width_across = fourth_cross_across * (diagonal[:, None] * diagonal[None, :] + base_across ** 2)
    transformed = Uses(within, across, spread, spread_across, width_within, width_across)
    return replace(base, rms=base.rms * math.sqrt(power), abs_mean=base.abs * absolute,
                   kurt=base.kurt * fourth / power ** 2, rho=mean_offdiagonal(within),
                   rho_across=float(np.mean(across)), uses=transformed, lineage=lineage,
                   table=combined, table_base=base)


def _indicator_product(a: Stat, b: Stat, source_uses: Uses, name: str) -> Stat:
    law, pa, wa, probabilities = a.lineage[1:]
    pb, wb = b.lineage[2:4]
    if not np.array_equal(pa, pb):
        raise NotImplementedError(f"{name}: product of differently permuted indicator coordinates")
    products = wa * wb
    if law == "position_index":
        if products.shape[0] > products.shape[1]:
            raise ValueError(f"{name}: position-index source has fewer features than positions")
        values = products[np.arange(products.shape[0]), np.arange(products.shape[0])]
        power = float(np.mean(values ** 2))
        gram = values[:, None] * values[None, :] / power if power else np.zeros((len(values), len(values)))
        gram_across = gram
        fourth_kernel = gram ** 2
        absolute = float(np.mean(np.abs(values)))
        fourth = float(np.mean(values ** 4))
    else:
        other_probabilities = b.lineage[4]
        if ((probabilities is None) != (other_probabilities is None)
                or probabilities is not None and not np.array_equal(probabilities, other_probabilities)):
            raise ValueError(f"{name}: common coordinate source has inconsistent categorical laws")
        if probabilities is None:
            power = float(np.mean(products ** 2))
            gram = (np.mean(products[:, None, :] * products[None, :, :], axis=2) / power
                    if power else np.zeros((pa.shape[0], pa.shape[0])))
            gram_across = gram
            fourth_kernel = (np.mean(products[:, None, :] ** 2 * products[None, :, :] ** 2, axis=2) / power ** 2
                             if power else np.zeros_like(gram))
            absolute = float(np.mean(np.abs(products)))
            fourth = float(np.mean(products ** 4))
        else:
            measure = probabilities[pa]
            power = float(np.mean(np.sum(measure * products ** 2, axis=1)))
            absolute = float(np.mean(np.sum(measure * np.abs(products), axis=1)))
            fourth = float(np.mean(np.sum(measure * products ** 4, axis=1)))
            collision = float(np.sum(probabilities ** 2))
            joint = probabilities[pa[:, None, :, None]] * probabilities[pa[None, :, None, :]]
            same = pa[:, None, :, None] == pa[None, :, None, :]
            gram = (np.sum(same * joint * products[:, None, :, None] * products[None, :, None, :], axis=(2, 3))
                    / (collision * power) if power else np.zeros((pa.shape[0], pa.shape[0])))
            gram_across = gram.copy()
            fourth_kernel = (np.sum(same * joint * products[:, None, :, None] ** 2
                                    * products[None, :, None, :] ** 2, axis=(2, 3)) / (collision * power ** 2)
                             if power else np.zeros_like(gram))
            if power:
                np.fill_diagonal(gram, np.sum(measure * products ** 2, axis=1) / power)
                np.fill_diagonal(fourth_kernel, np.sum(measure * products ** 4, axis=1) / power ** 2)
    within = source_uses.within * gram
    across = across_matrix(source_uses) * gram_across
    source_spread = (np.zeros_like(source_uses.within) if source_uses.spread_within is None
                     else source_uses.spread_within)
    spread = (source_spread + source_uses.within ** 2) * fourth_kernel - within ** 2
    source_across = across_matrix(source_uses)
    spread_across = (across_matrix(source_uses, spread=True) + source_across ** 2) * fourth_kernel - across ** 2
    uses = Uses(within, across, spread, spread_across,
                np.zeros_like(within), np.zeros_like(across))
    lineage = None
    source_power = None
    if np.array_equal(pa, pb) and power:
        lineage = (a.lineage[0], law, pa, products / math.sqrt(power), probabilities)
        source_power = _source_power(a) + _source_power(b)
    return Stat(a.rms * b.rms * math.sqrt(power), abs_mean=a.rms * b.rms * absolute,
                kurt=fourth / power ** 2 if power else 0.0, rho=uses.mean,
                rho_across=across_mean(uses), uses=uses, lineage=lineage, source_power=source_power,
                source_uses=source_uses if lineage is not None else None)


def _source_power(stat: Stat) -> np.ndarray:
    return np.ones_like(stat.lineage[2], dtype=int) if stat.source_power is None else stat.source_power


def _gaussian_moment(correlation):
    """Return a memoized Wick moment calculator over counted ``(row, coordinate)`` variables."""
    @functools.cache
    def moment(counts):
        if not counts:
            return 1.0
        first_row, first_coordinate, first_count = counts[0]
        remaining = list(counts)
        remaining[0] = (first_row, first_coordinate, first_count - 1)
        if not remaining[0][2]:
            remaining.pop(0)
        total = 0.0
        for index, (row, coordinate, count) in enumerate(remaining):
            if coordinate != first_coordinate:
                continue
            covariance = correlation[first_row, row]
            if not covariance:
                continue
            paired = remaining.copy()
            paired[index] = (row, coordinate, count - 1)
            if not paired[index][2]:
                paired.pop(index)
            total += count * covariance * moment(tuple(paired))
        return total

    def evaluate(labels):
        counts = collections.Counter(labels)
        return moment(tuple(sorted((*label, count) for label, count in counts.items())))

    return evaluate


def _gaussian_monomial_product(a: Stat, b: Stat, source_uses: Uses, name: str) -> Stat:
    """Product of powers of the same Gaussian coordinate, including exact finite-width use fluctuations."""
    coordinates = a.lineage[2]
    powers = _source_power(a) + _source_power(b)
    weights = a.lineage[3] * b.lineage[3]

    def moment(power):
        return 0.0 if power % 2 else float(math.prod(range(1, int(power), 2)))

    power = float(np.mean(weights ** 2 * np.vectorize(moment)(2 * powers)))
    if not power:
        return Stat(0.0, kurt=0.0)

    def labels(q, j, r, k):
        return ([(q, int(coordinates[q, j]))] * int(powers[q, j])
                + [(r, int(coordinates[r, k]))] * int(powers[r, k]))

    def kernel(correlation):
        moment = _gaussian_moment(correlation)
        out = np.empty((coordinates.shape[0], coordinates.shape[0]))
        for q in range(coordinates.shape[0]):
            for r in range(coordinates.shape[0]):
                out[q, r] = np.mean([
                    weights[q, j] * weights[r, j] * moment(labels(q, j, r, j))
                    for j in range(coordinates.shape[1])])
        return out

    raw_within = kernel(source_uses.within)
    if not np.allclose(np.diag(raw_within), power):
        raise ValueError(f"{name}: Gaussian monomial has position-dependent variance")
    within = raw_within / power
    across = kernel(across_matrix(source_uses)) / power

    def width_kernel(correlation, second_sequence=False):
        out = np.empty_like(within)
        n = coordinates.shape[1]
        if second_sequence:
            cross = correlation
            correlation = np.block([[source_uses.within, cross], [cross.T, source_uses.within]])
            offset = coordinates.shape[0]
        else:
            offset = 0
        moment = _gaussian_moment(correlation)
        for q in range(coordinates.shape[0]):
            for r in range(coordinates.shape[0]):
                total = 0.0
                for j in range(n):
                    left = ([(q, int(coordinates[q, j]))] * int(powers[q, j])
                            + [(offset + r, int(coordinates[r, j]))] * int(powers[r, j]))
                    left_mean = moment(left)
                    for k in range(n):
                        right = ([(q, int(coordinates[q, k]))] * int(powers[q, k])
                                 + [(offset + r, int(coordinates[r, k]))] * int(powers[r, k]))
                        total += (weights[q, j] * weights[r, j] * weights[q, k] * weights[r, k]
                                  * (moment(left + right) - left_mean * moment(right)))
                out[q, r] = total / (n * power ** 2)
        return out

    uses = Uses(within, across, np.zeros_like(within), np.zeros_like(across),
                width_kernel(source_uses.within), width_kernel(across_matrix(source_uses), True))
    absolute_moment = np.vectorize(
        lambda p: 2 ** (p / 2) * math.gamma((p + 1) / 2) / math.sqrt(math.pi))(powers)
    absolute = float(np.mean(np.abs(weights) * absolute_moment))
    fourth = float(np.mean(weights ** 4 * np.vectorize(moment)(4 * powers)))
    lineage = (a.lineage[0], "gaussian", coordinates, weights / math.sqrt(power), None)
    return Stat(a.rms * b.rms * math.sqrt(power), abs_mean=a.rms * b.rms * absolute,
                kurt=fourth / power ** 2, rho=uses.mean, rho_across=across_mean(uses), uses=uses,
                lineage=lineage, source_power=powers, source_uses=source_uses)


def _gaussian_product(a: Stat, b: Stat, source_uses: Uses, name: str) -> Stat:
    pa, pb = a.lineage[2], b.lineage[2]
    wa, wb = a.lineage[3], b.lineage[3]

    def wick_kernel(correlation):
        kernel = np.empty_like(correlation)
        for q in range(pa.shape[0]):
            for r in range(pa.shape[0]):
                c = correlation[q, r]
                weights = wa[q] * wb[q] * wa[r] * wb[r]
                direct = ((pa[q] == pa[r]) & (pb[q] == pb[r])) * c * c
                paired = (pa[q] == pb[q]) & (pa[r] == pb[r])
                crossed = ((pa[q] == pb[r]) & (pb[q] == pa[r])) * c * c
                kernel[q, r] = np.mean(weights * (direct + paired + crossed))
        return kernel

    raw_within = wick_kernel(source_uses.within)
    diagonal = np.diag(raw_within)
    if not np.allclose(diagonal, diagonal[0]):
        raise ValueError(f"{name}: correlated permutations give position-dependent variance")
    power = float(diagonal[0])
    within = raw_within / power if power else np.zeros_like(raw_within)
    across = (wick_kernel(across_matrix(source_uses)) / power if power else np.zeros_like(raw_within))
    if source_uses.spread_within is not None and (np.any(source_uses.spread_within)
                                                   or np.any(across_matrix(source_uses, spread=True))):
        raise ValueError(f"{name}: Gaussian product with stochastic source correlations is unsupported")

    def gaussian_moment(labels, correlation):
        if not labels:
            return 1.0
        first = labels[0]
        total = 0.0
        for index in range(1, len(labels)):
            other = labels[index]
            covariance = correlation[first[0], other[0]] if first[1] == other[1] else 0.0
            if covariance:
                total += covariance * gaussian_moment(labels[1:index] + labels[index + 1:], correlation)
        return total

    def width_kernel(correlation, second_sequence=False):
        out = np.empty_like(source_uses.within)
        n = pa.shape[1]
        if second_sequence:
            correlation = np.block([[source_uses.within, correlation],
                                    [correlation.T, source_uses.within]])
            offset = pa.shape[0]
        else:
            offset = 0
        for q in range(pa.shape[0]):
            for r in range(pa.shape[0]):
                covariance_sum = 0.0
                for j in range(n):
                    left = [(q, pa[q, j]), (q, pb[q, j]),
                            (offset + r, pa[r, j]), (offset + r, pb[r, j])]
                    left_mean = gaussian_moment(left, correlation)
                    for k in range(n):
                        right = [(q, pa[q, k]), (q, pb[q, k]),
                                 (offset + r, pa[r, k]), (offset + r, pb[r, k])]
                        if not ({coordinate for _, coordinate in left}
                                & {coordinate for _, coordinate in right}):
                            continue
                        weight = (wa[q, j] * wb[q, j] * wa[r, j] * wb[r, j]
                                  * wa[q, k] * wb[q, k] * wa[r, k] * wb[r, k])
                        covariance_sum += weight * (gaussian_moment(left + right, correlation)
                                                    - left_mean * gaussian_moment(right, correlation))
                out[q, r] = covariance_sum / (n * power ** 2) if power else 0.0
        return out

    width_within = width_kernel(source_uses.within)
    width_across = width_kernel(across_matrix(source_uses), True)
    uses = Uses(within, across, np.zeros_like(within), np.zeros_like(across), width_within, width_across)
    same = pa == pb
    products = wa * wb
    absolute = float(np.mean(np.abs(products) * np.where(same, 1.0, 2.0 / math.pi)))
    fourth = float(np.mean(products ** 4 * np.where(same, 105.0, 9.0)))
    lineage = None
    source_power = None
    if np.array_equal(pa, pb) and power:
        lineage = (a.lineage[0], "gaussian", pa, products / math.sqrt(power), None)
        source_power = _source_power(a) + _source_power(b)
    return Stat(a.rms * b.rms * math.sqrt(power), abs_mean=a.rms * b.rms * absolute,
                kurt=fourth / power ** 2 if power else 0.0, rho=uses.mean,
                rho_across=across_mean(uses), uses=uses, lineage=lineage, source_power=source_power,
                source_uses=source_uses if lineage is not None else None)


def common_source_product(sc: StepContext, a: Stat, b: Stat, name: str) -> Stat:
    """Exact statistics for a product whose operands retain the same coordinate source."""
    if a.lineage is None or b.lineage is None or a.lineage[0] is not b.lineage[0]:
        raise ValueError(f"{name}: product operands do not share a coordinate source")
    ua = (a.source_uses if a.source_uses is not None else
          sc.uses_of(a.table_base) if a.table_base is not None else sc.uses_of(a))
    ub = (b.source_uses if b.source_uses is not None else
          sc.uses_of(b.table_base) if b.table_base is not None else sc.uses_of(b))
    if not np.allclose(ua.within, ub.within) or not np.allclose(across_matrix(ua), across_matrix(ub)):
        raise ValueError(f"{name}: common coordinate source has inconsistent use correlations")
    law = a.lineage[1]
    if law != b.lineage[1]:
        raise ValueError(f"{name}: common coordinate source has inconsistent laws")
    if law in ("one_hot", "position_index"):
        return _indicator_product(a, b, ua, name)
    if law == "gaussian":
        if np.array_equal(a.lineage[2], b.lineage[2]) and (a.source_power is not None or b.source_power is not None):
            return _gaussian_monomial_product(a, b, ua, name)
        return _gaussian_product(a, b, ua, name)
    raise ValueError(f"{name}: unsupported common coordinate law {law!r}")
