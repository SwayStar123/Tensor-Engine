"""First-step limit coefficients composed through a graph: each parameter's first-order function-space step per unit lr.

Exponents say how a rule scales; this module computes the O(1) constants in front of them for the first optimizer step
from the init, by composing per-primitive and per-transform rules (never a fitted number).

* Forward: each op's init statistics (RMS, cross-position correlation: `Primitive.predict`; mean absolute value and the
  rest of its first-step rule: `Primitive.first_step`) from its inputs'.
* Backward: the mean square of every gradient from the loss (cross-entropy at the logits: `constants.cross_entropy_gradient_ms`)
  back through each op's `StepRule.backward`; gradients of a tensor read by several ops add in mean square (their
  paths are uncorrelated at init).
* Parameter: each parameter use reports the law of its summed gradient (`GradientLaw`: G_ij = k Sum_u delta_ui x_uj over K
  uses, Gaussian given the forward values), and its transform (`Transform.first_step`) the first-order gain
  <G, T(G)> and the step size ||T(G)||_F per unit lr. A parameter on a normalised sphere takes steps of length lr
  ||W||_F, so its gain is rescaled by ||W||_F / ||T(G)||_F.

The gain is the first-order loss decrease: by `first_step_descent` (area Pairing) the loss changes by -lr <G, T(G)> to
first order, so each group's loss-aligned function-space learning rate (`function_space`: ``aligned``) is its total gain over
the loss gradient's norm, and "equal function-space step per group" means gains set equal (`group_constants`, ``by="gain"``).
The step's whole size (``rms``) and the quadratic model of the loss along it (``curvature``, ``greedy``) need more than the
gain: the logit change of the step summed over the K uses is the independent-Jacobian energy plus a part coherent across uses
through the Jacobian they share (claim `step_function_space_coherent`; `use_kernels`, `ParamStep.shared_factor`, and for
spectral transforms `ParamStep.coupling`). The constants read from the claims (area StepConstants, proved in Lean): the sign step's
sqrt(2/pi) (`step_gaussian_atoms`), the expected gains of Gaussian backward signals (`step_gain_gaussian`), Muon's p^5(1)
(`step_first_order_gain`), the chi mean of an input norm (`step_norm_mean`), the softmax backward second moment
(`softmax_backward_second_moment`), the rank-cap bracket of a Muon step (`muon_rank_cap`).

Assumptions (each says where a mismatch with a measurement could come from): (1) coordinates of forward tensors and of
backward signals are Gaussian with the predicted second moments (the width limit at init; `gp_limit`); (2) the backward
signal at a use is independent of its forward input (gradient independence); (3) the K uses of a weight have the correlation
structure the rules compute (`use_kernels.Uses`: inputs S, signals Gamma, Jacobian Gram M, within and across sequences; independent
beyond that); (4) attention scores are i.i.d. Gaussian across keys with the RMS the forward pass predicts; (5) Muon's gain needs
the gradient's singular values: those of one fixed-seed draw of the Gaussian ensemble of its law, whose inputs and signals have flat
covariance spectra unless a probe measured them (`assumptions.SpectralProbe`; random matrix theory, not proved here; exact for one
use); (6) the damping eps is negligible against the gradient (Adam is its sign at step 1); (7) the data's laws are `assumptions.DataLaw`:
by default uniform tokens and targets independent of the inputs, so the batch gradient has no population part (E dL/df = 0) and
everything predicted is the first step's fit of ITS OWN batch; a skewed unigram law of the targets gives every use the same logit
gradient, whose shared part sums coherently. The law is a structural input, not derivable from the graph.

Measured limits (findings 2026-10-04, T11): the gains are accurate (hidden, lookup and readout classes within 0-25% at widths
64-256 for Adam, SGD and Muon on an MLP and a GPT; the Muon hidden gain grows to +19-27% at width 256 with flat spectra, -4% with a
probe's); these observations are not the regression acceptance bands. Tests allow model error of 15% for Adam/Muon MLP
gains and 30% for SGD, plus three measured standard errors (other fixtures declare their own bands). The vector class
(norm gains and biases) is 0.5-0.94 of the measurement at widths 64-256; ``rms`` is a lower bound
except where the rules over- or under-state the cross-use structure: Adam hidden 0.59-0.87 of the measurement, vector 0.45-0.69,
Muon / HyperP hidden 0.39-0.61 (rising with width).
"""
from __future__ import annotations

import collections
import functools
import math
import re
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import Callable, Mapping, Sequence

import numpy as np

from . import constants
from .assumptions import DataLaw, SpectralProbe, Stated
from .use_kernels import (Coherence, Uses, across_mean, across_matrix, coherence, cross_shared, dense, draw, equicorrelated,
                          indicator_uses, mean_offdiagonal, project)
from .claims import (STEP_FIRST_ORDER_GAIN, STEP_FUNCTION_SPACE_COHERENT, STEP_FUNCTION_SPACE_SIGN, STEP_GAIN_GAUSSIAN,
                     MUON_RANK_CAP, READOUT_COHERENCE, STEP_GAUSSIAN_ATOMS, STEP_NORM_MEAN)


def sign_mean() -> float:
    """E|Z| for a standard Gaussian, sqrt(2/pi): the sign step's constant (claim `step_gaussian_atoms`)."""
    return STEP_GAUSSIAN_ATOMS.value("sign_mean")


def chi_mean(k: float) -> float:
    """E||x|| / sigma for k i.i.d. N(0, sigma^2) coordinates: sqrt(2) Gamma((k + 1) / 2) / Gamma(k / 2), exactly (claim
    `step_norm_mean`, for integer k; a non-integer k is its analytic continuation, used for effective counts)."""
    if k == 1:
        return STEP_NORM_MEAN.value("sign_mean")
    return math.sqrt(2.0) * math.exp(math.lgamma((k + 1) / 2) - math.lgamma(k / 2))


@dataclass(frozen=True)
class Stat:
    """A tensor's statistics at init, over its entries and positions: RMS, cross-position correlation (as
    `Primitive.predict`: within one sequence; ``rho_across``: between two sequences, the shared-mean part only),
    mean absolute value and kurtosis (fourth moment over squared second moment)."""
    rms: float
    rho: float = 0.0
    abs_mean: float | None = None
    kurt: float = 3.0           # E x^4 / (E x^2)^2: 3 for a Gaussian; a Gamma-matched energy needs it (`gamma_root`)
    rho_across: float | None = None     # correlation of two uses in different sequences (None: as ``rho``)
    # the full correlation structure of the uses when it is not equicorrelated (`use_kernels.Uses`); None: ``rho``, ``rho_across``
    uses: Uses | None = field(default=None, compare=False, repr=False)
    # backward signals only: the cumulative ratio of how a use-independent (shared) gradient and an independent one are
    # transmitted from the loss to this tensor, i.e. the correlation between two uses' Jacobians to the logits; and whether
    # the path from the logits passed through a random linear map (False: the tensor IS the logits up to additive terms)
    share: float = 1.0
    mixed: bool = False
    # backward signals only: Sum over the random linear maps between this tensor and the logits of 1 / (their fan-in), composed
    # as Wishart matrices (`logit_moment`): how far the Gram matrix of the Jacobian to the logits is from isotropic
    inv_width: float = 0.0
    rows_sum_zero: bool = False         # a gradient on softmax scores: its rows sum to zero along the keys (shift invariance)
    gram: Uses | None = field(default=None, compare=False, repr=False)   # the Jacobian's Gram matrix across uses, if not ``uses``
    # the eigenvalues of the second-moment matrix of its feature vectors, descending (`assumptions.SpectralProbe`); None: flat
    spectrum: object = field(default=None, compare=False, repr=False)
    # Exact coordinate provenance through deterministic fixed permutations.
    # source, its law, coordinate identities, normalized weights through diagonal maps, and categorical probabilities
    lineage: tuple[object, str, np.ndarray, np.ndarray, np.ndarray | None] | None = field(
        default=None, compare=False, repr=False)
    source_power: np.ndarray | None = field(default=None, compare=False, repr=False)
    source_uses: Uses | None = field(default=None, compare=False, repr=False)
    product_sources: tuple[object, ...] = field(default=(), compare=False, repr=False)
    # Consecutive fixed diagonal maps are retained until their product is known: averaging each map separately is not exact.
    table: np.ndarray | None = field(default=None, compare=False, repr=False)
    table_base: "Stat | None" = field(default=None, compare=False, repr=False)

    @property
    def abs(self) -> float:
        """E|x|: given, else that of a Gaussian of this RMS."""
        return sign_mean() * self.rms if self.abs_mean is None else self.abs_mean


def gaussian(ms: float) -> Stat:
    """The statistics of a Gaussian tensor of mean square ``ms`` (a sum over many independent terms)."""
    return Stat(math.sqrt(max(ms, 0.0)))


def sum_kurtosis(a: Stat, b: Stat) -> float:
    """The kurtosis of a sum of independent tensors (odd cross moments dropped: both read as symmetric): (m4_a + 6 ms_a ms_b +
    m4_b) / (ms_a + ms_b)^2."""
    ma, mb = a.rms ** 2, b.rms ** 2
    return (a.kurt * ma ** 2 + 6 * ma * mb + b.kurt * mb ** 2) / (ma + mb) ** 2 if ma + mb > 0 else 3.0


def scaled(stat: Stat, factor: float) -> Stat:
    """``stat`` times a constant factor: RMS and mean absolute value scale, the kurtosis and the correlations do not."""
    lineage = stat.lineage
    if lineage is not None and factor < 0:
        lineage = (*lineage[:3], -lineage[3], lineage[4])
    return replace(stat, rms=abs(factor) * stat.rms, abs_mean=abs(factor) * stat.abs, lineage=lineage)


def table_scaled(sc: "StepContext", stat: Stat, table: np.ndarray) -> Stat:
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


def common_source_product(sc: "StepContext", a: Stat, b: Stat, name: str) -> Stat:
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


def mixed_gaussian(g: Stat, ms: float, fan_in: float | None = None) -> Stat:
    """The gradient after a random linear map (a sum over many independent terms): Gaussian of mean square ``ms``, the
    correlations of the uses kept (the same matrix acts on every use), and now a random Jacobian. ``fan_in``: the map's
    input size, which it adds to the Jacobian's anisotropy (`inv_width`, the recursion of claim `readout_coherence`)."""
    out = replace(g, rms=math.sqrt(max(ms, 0.0)), abs_mean=None, kurt=3.0, mixed=True)
    return out if fan_in is None else replace(out, inv_width=wishart_inv_width(g.inv_width, fan_in))


def wishart_inv_width(w: float, fan_in: float) -> float:
    """The anisotropy after one more random map of fan-in n (claim `readout_coherence`): with the Gram matrix H of the Jacobian
    to V logits at normalised second moment V tr(H^2) / tr(H)^2 = 1 + (V + 1) w, a Gaussian map of fan-in n gives
    1 + (V + 1) w' with w' = w (1 + 1/n) + 1/n."""
    return READOUT_COHERENCE.formula(w, fan_in)


def logit_moment(stat: Stat, classes: int) -> float:
    """The normalised second moment V tr(H^2) / tr(H)^2 of the Gram matrix H of a backward signal's Jacobian to the V logits
    (claim `readout_coherence`; 1 when the Jacobian is isotropic): the factor by which the part of a step's logit change that
    is coherent through that Jacobian exceeds its projection on the loss gradient."""
    return 1.0 + (classes + 1) * stat.inv_width


def product_stat(sc: "StepContext", g: Stat, x: Stat, count: float = 1.0) -> Stat:
    """The statistics of g times an independent factor x per entry (the gradient of the other factor of a product), summed
    over ``count`` entries: the correlation of the uses is the Hadamard product of g's and x's, a shared gradient stays shared
    in proportion to x's pair correlation, E|g x| = E|g| E|x|, the kurtosis the product of the kurtoses; a sum of several
    such terms is Gaussian (a random Jacobian)."""
    ug, ux = sc.uses_of(g), sc.uses_of(x)
    within = ug.within * ux.within
    across = across_matrix(ug) * across_matrix(ux)
    out = replace(g, rms=g.rms * x.rms * math.sqrt(count), abs_mean=g.abs * x.abs, kurt=g.kurt * x.kurt,
                  rho=mean_offdiagonal(within), rho_across=float(np.mean(across)), uses=Uses(within, across),
                  share=g.share * sc.pair_correlation(x), rows_sum_zero=False)
    return out if count == 1 else replace(out, abs_mean=None, kurt=3.0, mixed=True)


def mix_uses(sc: "StepContext", parts: Sequence[tuple[Stat, float]]) -> Uses:
    """The uses of a sum of independent tensors: the energy-weighted mean of their correlations (and of the spread of
    the correlation, with squared weights)."""
    total = sum(e for _, e in parts)
    us = [(sc.uses_of(p), e / total) for p, e in parts]
    within = sum(w * u.within for u, w in us)
    across = sum(w * u.across for u, w in us)
    t = sc.seq_len
    spread_w = sum(w * w * (u.spread_within if u.spread_within is not None else np.zeros((t, t))) for u, w in us)
    return Uses(within, across, spread_w, sum(w * w * u.spread_across for u, w in us))


def gamma_root_var(k: float, nu: float) -> float:
    """E sqrt(Sum_{u <= k} w_u) for k i.i.d. positive unit-mean energies w of variance ``nu``: Gamma-matched (shape k / nu, scale
    nu), sqrt(nu) Gamma(shape + 1/2) / Gamma(shape); sqrt(k) for nu = 0, the chi mean (claim `step_norm_mean`) for
    nu = 2 (a squared standard Gaussian)."""
    if k <= 0:
        return 0.0
    if nu <= 1e-12:
        return math.sqrt(k)
    if abs(nu - 2.0) < 1e-12:
        return chi_mean(k)
    shape = k / nu
    return math.sqrt(nu) * math.exp(math.lgamma(shape + 0.5) - math.lgamma(shape))


def gamma_root(k: float, rms: float, kurt: float) -> float:
    """E sqrt(Sum_{u <= k} z_u^2) for k i.i.d. entries z of RMS ``rms`` and kurtosis ``kurt``: the energy's mean k ms and variance
    k (kurt - 1) ms^2 are matched by a Gamma law (shape k / (kurt - 1), scale (kurt - 1) ms), whose root mean is
    sqrt(scale) Gamma(shape + 1/2) / Gamma(shape). For a Gaussian (kurt 3) this IS the chi mean of claim `step_norm_mean`; a
    heavier-tailed entry (a gelu output: kurtosis 7) has a smaller root mean (measured: within 0.5% at k = 8, Gaussian 7% high)."""
    return rms * gamma_root_var(k, kurt - 1.0)


@dataclass(frozen=True)
class Column:
    """``count`` input columns of a weight with the same law of their energy X = Sum_u x_uj^2 over the K uses:
    its mean ``energy`` E X, the mean of its square root ``root`` E sqrt(X), and the fraction ``active`` of them that are
    not identically zero (a one-hot input's column that no position selects has X = 0)."""
    count: float
    energy: float
    root: float
    active: float = 1.0


def dense_columns(n: int, uses: float, x: Stat) -> tuple[Column, ...]:
    """The columns of a dense input (n entries of RMS x.rms, each used at ``uses`` positions): E X = K ms, and E sqrt(X) = E|x| for
    one use, the Gamma-matched root mean for K >= 2 (`gamma_root`; the chi mean of claim `step_norm_mean` for a Gaussian)."""
    root = x.abs if uses == 1 else gamma_root(uses, x.rms, x.kurt)
    return (Column(n, uses * x.rms ** 2, root),)


def sum_root(c: int, delta: Stat, corr: float = 0.0) -> float:
    """E|Sum of c i.i.d. entries of the backward signal delta| / (sqrt(2/pi) sigma): the column root of a lookup's column that
    c positions select (its input is the constant 1, so the gradient entry is a plain sum of c signals): 0 for none; the
    exact mean absolute value for one (claim `step_first_order_gain`); sqrt(c) for several, with the first Edgeworth
    correction for the signals' kurtosis, 1 - (kurtosis - 3) / (24 c) (a sum of c i.i.d. symmetric terms), clipped to [1/2, 3/2];
    signals with pair correlation ``corr`` (a skewed target law, attention's mixing) have the variance of the sum scaled by
    1 + (c - 1) corr."""
    if c == 0:
        return 0.0
    if c == 1:
        return delta.abs / (sign_mean() * delta.rms)
    return (math.sqrt(c * max(1.0 + (c - 1) * corr, 0.0)) * min(1.5, max(0.5, 1.0 - (delta.kurt - 3.0) / (24.0 * c))))


def lookup_columns(counts: Sequence[float], delta: Stat, corr: float = 0.0) -> tuple[Column, ...]:
    """The columns of a one-hot input: column j has energy equal to the number of positions that select it (times 1 + (c - 1)
    ``corr`` for backward signals correlated across uses)."""
    counts = np.asarray(counts, dtype=float)
    return tuple(Column(1, float(c) * (1.0 + (c - 1) * corr), sum_root(int(round(c)), delta, corr), 1.0 if c > 0 else 0.0)
                 for c in counts)


def _binomial_column(n: float, k: int, p: float, delta: Stat, corr: float = 0.0) -> Column:
    pmf = np.exp(_log_binom_pmf(k, p))
    root = float(sum(pmf[c] * sum_root(c, delta, corr) for c in range(k + 1)))
    return Column(n, k * p + corr * k * (k - 1) * p * p, root, 1.0 - float(pmf[0]))


def uniform_token_columns(n: int, uses: float, delta: Stat, corr: float = 0.0) -> tuple[Column, ...]:
    """The columns of one-hot inputs drawn uniformly over n values at ``uses`` positions: the count of a column is
    Binomial(K, 1/n), E X = K / n, and the root is the expectation of `sum_root` over the binomial."""
    return (_binomial_column(n, int(round(uses)), 1.0 / n, delta, corr),)


def token_columns(probs: Sequence[float], uses: float, delta: Stat, corr: float = 0.0) -> tuple[Column, ...]:
    """The columns of one-hot inputs drawn with unigram probabilities ``probs`` at ``uses`` positions: column j's count is
    Binomial(K, p_j)."""
    k = int(round(uses))
    return tuple(_binomial_column(1, k, float(p), delta, corr) for p in probs)


def _log_binom_pmf(k: int, p: float) -> np.ndarray:
    c = np.arange(k + 1)
    if p <= 0:
        out = np.full(k + 1, -np.inf)
        out[0] = 0.0
        return out
    if p >= 1:
        out = np.full(k + 1, -np.inf)
        out[k] = 0.0
        return out
    lgam = np.array([math.lgamma(i + 1) for i in range(k + 1)])
    return lgam[k] - lgam[c] - lgam[k - c] + c * math.log(p) + (k - c) * math.log1p(-p)


@dataclass(frozen=True)
class GradientLaw:
    """The summed gradient of a stored parameter at step 1: G_ij = k Sum_u delta_ui x_uj over the K uses u (positions),
    Gaussian given the forward values with variance k^2 sigma^2 X_j per entry (`step_gain_gaussian`).

    ``rows``: m outputs of the matrix (or the coordinates of a vector parameter); ``columns``: the inputs' energies
    (`Column`; a vector parameter has one column holding its own coordinate's energy); ``multiplier``: k, the fused
    factor times the forward multiplier; ``delta``: the backward signal's statistics per use at the outputs; ``uses``: K;
    ``matrix``: whether the transform sees a rows x cols matrix (False: an elementwise vector parameter); ``x``: the
    input's statistics when it is a dense random tensor (None: a one-hot lookup or a constant); ``stored_std``: the stored
    weight's init entry std (a normalised sphere's radius is ||W||_F = stored_std sqrt(numel))."""
    rows: int
    columns: tuple[Column, ...]
    multiplier: float
    delta: Stat
    uses: float
    matrix: bool = True
    x: Stat | None = None
    stored_std: float = 0.0
    dense: bool = True
    corr: float = 0.0                       # the average correlation of the input over two distinct uses (`StepContext.pair_correlation`)
    coherence: Coherence | None = None      # what the uses' correlations (input and signals) do to the step (`use_kernels`)
    # the population gradient E_y G of every entry (the gradient of the expected loss, `population_gradient`), where it has a
    # sign shared by all entries, and the spread of that mean over the init (a part proportional to the entry's own init
    # value); 0: none modelled
    mean: float = 0.0
    mean_sd: float = 0.0

    @property
    def effective_uses(self) -> float:
        """The number of independent uses of equal strength with the gradient's variance: ``uses`` for uncorrelated uses,
        sum(Gamma o S) (`use_kernels.Coherence`) for correlated ones, times the parameter's copies per use (a scalar gain or
        weight is summed over every entry of its op's output too, independent terms)."""
        c = self.coherence
        if c is None:
            return self.uses
        copies = self.uses / (c.batch * c.signals.seq) if c.batch and c.signals is not None else 1.0
        return c.effective_uses * copies

    @property
    def delta_ms(self) -> float:
        return self.delta.rms ** 2

    @property
    def cols(self) -> float:
        return sum(c.count for c in self.columns)

    @property
    def numel(self) -> float:
        return self.rows * self.cols

    @property
    def radius(self) -> float:
        """||W||_F of the stored parameter at init."""
        return self.stored_std * math.sqrt(self.numel)

    def grad_l1(self) -> float:
        """E ||G||_1 = the sign step's expected gain (`expected_l1`)."""
        return expected_l1(self)

    def grad_f2(self) -> float:
        """E ||G||_F^2 = SGD's expected gain (`expected_f2`)."""
        return expected_f2(self)

    def active_cols(self) -> float:
        """The number of input columns that are not identically zero."""
        return sum(c.count * c.active for c in self.columns)

    def nonzero(self) -> float:
        """The number of entries of G that are not identically zero (columns with no use have none; a gradient whose uses cancel
        exactly, a bias on the keys of a softmax, is zero)."""
        if self.x is not None and self.uses > 0 and self.effective_uses <= 1e-9 * self.uses:
            return 0.0
        return self.rows * self.active_cols()


def sign_function_space(rows: float, sigma: float, ell: Sequence[float], v: int) -> tuple[float, float]:
    """The mean and second moment of a sign step's change of logit ``v`` per unit of the step's input factor (claim
    `step_function_space_sign`): Jacobian entries i.i.d. N(0, sigma^2) from ``rows`` outputs to the logits, loss gradient ``ell``:
    E D_v = m sqrt(2/pi) sigma l_v / |l| and E D_v^2 = m (m - 1) (2/pi) sigma^2 l_v^2 / |l|^2 + m sigma^2."""
    c = STEP_FUNCTION_SPACE_SIGN.value("sign_mean")
    norm_sq = sum(x * x for x in ell)
    mean = rows * c * sigma * ell[v] / math.sqrt(norm_sq)
    return mean, rows * (rows - 1) * c ** 2 * sigma ** 2 * ell[v] ** 2 / norm_sq + rows * sigma ** 2


def population_gradient(sc: "StepContext", g: Stat, energy_derivative: float, multiplier: float) -> float:
    """The mean over the targets of a parameter entry's gradient at init: the loss gradient's mean is p - pi, not 0
    (`_loss_stat`), and with the logits' dependence on the op's output y through a Jacobian J (entries of mean square
    sigma_J^2 per unit loss gradient, J^T J ~ V sigma_J^2 on the outputs) and the softmax linearised at its uniform point, the
    mean of y's backward signal is sigma_J^2 y / B: the gradient of the expected loss is that of (sigma_J^2 / 2B) Sum_u |y_u|^2.
    ``energy_derivative``: d Sum_u |y_u|^2 / d theta_entry / 2 at init (an op's own rule: for a lerp's weight, the skip path's
    energy, -K ms(a) per output coordinate it scales); ``multiplier``: the parameter's forward multiplier."""
    sigma2 = g.rms ** 2 * sc.batch ** 2 / sc.loss_energy if sc.loss_energy else 0.0
    return multiplier * sigma2 * energy_derivative / sc.batch


def folded_mean(mean: float, sd: float) -> float:
    """E |mean + N(0, sd^2)|."""
    if sd <= 0:
        return abs(mean)
    z = mean / sd
    return sd * math.sqrt(2 / math.pi) * math.exp(-z * z / 2) + mean * math.erf(z / math.sqrt(2))


def expected_l1(law: GradientLaw) -> float:
    """E ||G||_1. One use: G_ij = k delta_i x_j and E|G_ij| = |k| E|delta| E|x_j| (independent factors; claim
    `step_first_order_gain`: <G, sign G> = |k| ||delta||_1 ||x||_1). K >= 2 uses of a random input: the entries are
    Gaussian scale mixtures given the energies, E|G_ij| = sqrt(2/pi) sqrt(ms_delta ms_x) E sqrt(Sum_u w_u) with w_u the unit-mean
    energy of use u (delta = s g with g Gaussian: w = s^2 x^2 / (ms_delta ms_x), variance kurt_delta kurt_x / 3 - 1),
    whose Gamma-matched root mean (`gamma_root_var`) is the chi mean of claim `step_norm_mean` for Gaussian delta and x
    and sqrt(K) for a constant input; a lookup's inputs are the given counts and the roots carry the signals' law
    (`sum_root`; claim `step_gain_gaussian`)."""
    if law.mean or law.mean_sd:
        entries = law.numel
        noise = math.sqrt(_noise_f2(law) / entries + law.mean_sd ** 2) if entries else 0.0
        return entries * folded_mean(law.mean, noise)
    k, d, x = abs(law.multiplier), law.delta, law.x
    c = STEP_GAIN_GAUSSIAN.value("sign_mean")
    columns = sum(col.count * col.root for col in law.columns)
    if x is None:
        return law.rows * k * c * d.rms * columns
    if law.uses == 1:
        return law.rows * k * d.abs * columns
    nu = max(d.kurt * x.kurt / 3.0 - 1.0, 0.0)
    return law.rows * law.cols * k * c * d.rms * x.rms * gamma_root_var(law.effective_uses, nu)


def expected_f2(law: GradientLaw) -> float:
    """E ||G||_F^2 = m k^2 sigma^2 Sum_j E X_j (claim `step_gain_gaussian`, part 4: uncorrelated uses; the constant 1 of
    this second moment has nothing to read), times sum(Gamma o S) / K for correlated uses (a lookup's columns carry it), plus
    the population gradient's square (`GradientLaw.mean`)."""
    return _noise_f2(law) + law.numel * (law.mean ** 2 + law.mean_sd ** 2)


def _noise_f2(law: GradientLaw) -> float:
    factor = 1.0 if law.x is None or law.uses == 0 else law.effective_uses / law.uses
    return factor * law.rows * law.multiplier ** 2 * law.delta_ms * sum(c.count * c.energy for c in law.columns)


def shared_factor(coh: Coherence | None, share: float) -> float:
    """The coherent function-space energy of a step over its aligned energy, 1 + share^2 (R - 1) with R = `Coherence.shared`
    (claim `step_function_space_coherent`); 1 without correlated uses."""
    return 1.0 if coh is None else STEP_FUNCTION_SPACE_COHERENT.formula(coh.shared, share)


@dataclass(frozen=True)
class StepResponse:
    """A transform's first step on a gradient law, per unit lr: ``gain`` = E <G, T(G)> (the first-order loss decrease)
    and ``fro`` = ||T(G)||_F."""
    gain: float
    fro: float
    # a spectral step: the coherence ratio R of its uses weighted by the map's partial divergence (`stein_shared`; None: the
    # law's own, `use_kernels.Coherence.shared`, which an entrywise step has)
    shared: float | None = None
    template: object = field(default=None, compare=False, repr=False)   # its S_D M Lambda (`use_kernels.Coherence.template`)
    kernel: object = field(default=None, compare=False, repr=False)     # its S_D M


@dataclass(frozen=True)
class StepRule:
    """What one op contributes to the first step's coefficients, from its inputs' statistics (`Primitive.first_step`).

    ``abs_mean`` and ``kurt``: E|y| and the kurtosis of its output where they are not a Gaussian's of the predicted RMS.
    ``backward``: the statistics of its output's gradient -> those of each input's gradient. ``gradient``: the same -> the
    law of its parameter's summed gradient (None for an op without a parameter)."""
    backward: Callable[[Stat], Sequence[Stat]]
    abs_mean: float | None = None
    gradient: Callable[[Stat], GradientLaw] | None = None
    kurt: float = 3.0
    rho_across: float | None = None     # correlation of its output between two sequences where the primitive knows it
    uses: Uses | None = None            # the correlation structure of its output across uses, where it is not its input's
    inherit: bool = False               # its output's uses are its first input's (a position-wise map keeping the correlation)
    preserve_lineage: bool = False      # its output entries retain the first input's coordinate identities
    preserve_table: bool = False        # its output retains the first input's pending fixed diagonal map
    rms: float | None = None
    rho: float | None = None
    lineage: tuple[object, str, np.ndarray, np.ndarray, np.ndarray | None] | None = field(
        default=None, compare=False, repr=False)
    source_power: np.ndarray | None = field(default=None, compare=False, repr=False)
    source_uses: Uses | None = field(default=None, compare=False, repr=False)
    product_sources: tuple[object, ...] = field(default=(), compare=False, repr=False)
    table: np.ndarray | None = field(default=None, compare=False, repr=False)
    table_base: Stat | None = field(default=None, compare=False, repr=False)


@dataclass
class StepContext:
    """What a first-step rule needs besides statistics: the model's context (sizes, factors, multipliers, init scales at
    the shape, `seq_len`, `notes`), the batch and the positions each op is used at, and the data's token counts."""
    ctx: object                                         # torch_ops.Context
    batch: int
    seq_len: int
    token_probs: Sequence[float] | None = None          # unigram probabilities of a one-hot token input (None: uniform)
    loss: Uses | None = None                            # the loss gradient's correlation across uses (`_loss_stat`)
    loss_energy: float = 0.0                            # E |p - onehot|^2 of one use (`_loss_stat`'s energy)

    def uses(self, op) -> float:
        """K: the independent uses of an op's parameter per step, batch x positions (every activation has a position axis)."""
        return float(self.batch * self.seq_len)

    def uses_of(self, x: Stat, positions: int | None = None) -> Uses:
        """The correlation structure of a tensor's uses: its own, or equicorrelated from its ``rho`` / ``rho_across``."""
        positions = self.seq_len if positions is None else positions
        if x.uses is not None:
            if x.uses.within.shape != (positions, positions):
                raise ValueError(f"use correlation has shape {x.uses.within.shape}; expected "
                                 f"({positions}, {positions}) for this position axis")
            return x.uses
        across = x.rho if x.rho_across is None else x.rho_across
        return Uses(equicorrelated(positions, x.rho), across)

    def pair_correlation(self, x: Stat) -> float:
        """The average correlation of a tensor's values over two distinct uses of the batch: within one sequence for the fraction
        (T - 1) / (K - 1) of the pairs, the between-sequence part for the rest."""
        k = self.batch * self.seq_len
        if k <= 1:
            return 0.0
        u = self.uses_of(x)
        within = (self.seq_len - 1) / (k - 1)
        return within * u.mean + (1 - within) * across_mean(u)

    def coherence(self, x: Stat, g: Stat, inputs: float | None = None) -> Coherence:
        """The coherence of the uses of a weight with input ``x`` (``inputs`` dense coordinates; None: a one-hot lookup or a
        constant) and backward signals ``g`` (`use_kernels.coherence`)."""
        return coherence(self.uses_of(x), self.uses_of(g), self.batch, g.gram, inputs, self.loss)

    def constant_uses(self) -> Uses:
        """The uses of the constant 1 (a bias's input): fully correlated."""
        return Uses(np.ones((self.seq_len, self.seq_len)), 1.0)

    def lookup_columns(self, tensor, uses: float, delta: Stat) -> tuple[Column, ...]:
        """The columns of a one-hot input tensor read by a lookup (`GradientLaw`): its encoding gives which index each position
        selects (tokens: i.i.d. over the unigram law, uniform by default; the position index: each of the first
        ``seq_len`` indices once per sequence)."""
        n = self.ctx.numel(tensor.dims)
        u = self.uses_of(delta)
        if tensor.encoding == "position_index":     # the batch's signals at one position come from different sequences
            used = min(self.seq_len, n)
            across = float(np.mean(np.diag(across_matrix(u))))
            energy = self.batch * (1.0 + (self.batch - 1) * across)
            return (Column(used, energy, sum_root(self.batch, delta, across)), Column(n - used, 0.0, 0.0, 0.0))
        corr = self.pair_correlation(delta)         # the signals of two random uses
        if self.token_probs is not None:
            if len(self.token_probs) != n:
                raise ValueError(f"token_probs has {len(self.token_probs)} entries for an input of size {n}")
            return token_columns(self.token_probs, uses, delta, corr)
        return uniform_token_columns(n, uses, delta, corr)


# ----- the transforms' first steps ------------------------------------------------------------------------------------

def ns_iterate(steps: int, t: float) -> float:
    """p^steps(t): Muon's executed quintic (the coefficients of claim `step_first_order_gain`) applied ``steps`` times."""
    a, b, c = (float(STEP_FIRST_ORDER_GAIN.value(name)) for name in ("ns_a", "ns_b", "ns_c"))
    for _ in range(steps):
        t = a * t + b * t ** 3 + c * t ** 5
    return t


def ns_derivative(steps: int, t: float) -> float:
    """d p^steps(t) / dt for Muon's executed quintic (chain rule through the iterates)."""
    a, b, c = (float(STEP_FIRST_ORDER_GAIN.value(name)) for name in ("ns_a", "ns_b", "ns_c"))
    d = 1.0
    for _ in range(steps):
        d *= a + 3 * b * t ** 2 + 5 * c * t ** 4
        t = a * t + b * t ** 3 + c * t ** 5
    return d


def _spectrum(stat: Stat | None, n: int) -> np.ndarray:
    """The relative eigenvalues (mean 1) of the covariance of ``stat``'s ``n`` feature coordinates: the probe's measured
    spectrum when it has one for this many features, else flat (independent coordinates)."""
    s = None if stat is None else stat.spectrum
    if s is None or len(s) != n:
        return np.ones(n)
    s = np.clip(np.asarray(s, dtype=float), 0.0, None)
    return s / s.mean() if s.mean() > 0 else np.ones(n)


def _gradient_draw(law: GradientLaw, rng: np.random.Generator):
    """One draw of the assumed ensemble of the summed gradient (`gradient_spectrum`): (Delta, X) with G = Delta X^T when the uses'
    correlations are drawn (signals rows x K and inputs cols x K), else (G, None). Correlated draws require
    O((rows + cols) * K) memory; they never replace large-K correlations with independence."""
    k, m = int(round(law.uses)), law.rows
    coh = law.coherence
    if law.x is None:                                    # a lookup: independent Gaussian columns with the given energies
        cols = [c for c in law.columns for _ in range(int(round(c.count * c.active)))]
        if not cols:
            return None, None
        scale = np.sqrt(np.array([c.energy / c.active for c in cols]))
        return rng.standard_normal((m, len(cols))) * scale, None
    if coh is not None and coh.inputs is not None and coh.batch * coh.inputs.seq == k:
        # the uses' correlations are colourings of the Gaussian signals and inputs: G = Delta X^T with both coloured, so a
        # part shared by all uses is a spike above the bulk
        return (draw(coh.signals, coh.batch, m, rng, _spectrum(law.delta, m)),
                draw(coh.inputs, coh.batch, int(law.cols), rng, _spectrum(law.x, int(law.cols))))
    if k > 8 * max(m, int(law.cols)):                    # many uses: the sum is an i.i.d. Gaussian matrix
        g = rng.standard_normal((m, int(law.cols)))
        return g * np.sqrt(np.outer(_spectrum(law.delta, m), _spectrum(law.x, int(law.cols)))), None
    return ((rng.standard_normal((m, k)) * np.sqrt(_spectrum(law.delta, m))[:, None]) @ (
        rng.standard_normal((int(law.cols), k)) * np.sqrt(_spectrum(law.x, int(law.cols)))[:, None]).T), None


def gradient_spectrum(law: GradientLaw) -> tuple[np.ndarray, float]:
    """The singular values of the summed gradient of K uses and its Frobenius norm: those of one fixed-seed draw from the
    assumed ensemble, G = k Delta X^T with Delta (rows x K) i.i.d. N(0, sigma^2) and X (cols x K) i.i.d. with the input's RMS
    (a lookup: the active columns with their energies; correlated uses: `use_kernels.draw`; a probe's covariance spectra of x and
    Delta, `assumptions.SpectralProbe`, colour the rows), rescaled to the predicted ||G||_F (random matrix theory: the draw's
    spectrum is within O(1/min(rows, cols)) of the ensemble's; not proved). A spectral transform's first step is a function
    of it."""
    frob = math.sqrt(law.grad_f2())
    a, b = _gradient_draw(law, np.random.default_rng(0))
    if a is None:
        return np.zeros(0), 0.0
    s = np.linalg.svd(a if b is None else a @ b.T, compute_uv=False)
    return s * (frob / np.linalg.norm(s)), frob


def spectral_divergence(g: np.ndarray, f: Callable, df: Callable, normalised: bool) -> tuple[np.ndarray, np.ndarray]:
    """The partial divergence of a spectral map F(G) = U f(S) V^T (with ``normalised``, f(S / ||G||_F), as Newton-Schulz
    after its normalisation): the n x n matrix D_jl = Sum_i dF_ij / dG_il, which Stein's lemma turns into the part of a step's
    output coherent with its own backward signals (`stein_shared`). It is diagonal in G's right singular basis, D = V diag(c)
    V^T, by the Daleckii-Krein derivative of a singular value function: for k <= r = min(m, n),
    c_k = f'(s_k) + Sum_{l != k} (s_l f(s_l) - s_k f(s_k)) / (s_l^2 - s_k^2) + (m - r) f(s_k) / s_k, and c_k = Sum_l f(s_l) / s_l
    for the n - r null directions of a wide G; the normalisation adds -t_k^2 f'(t_k) / ||G||_F with t = s / ||G||_F (and f'
    is taken in t). Checked against autograd of the executed `newton_schulz.orthogonalise` (tests). Returns (V, c)."""
    m, n = g.shape
    _, s, vt = np.linalg.svd(g, full_matrices=True)
    r = min(m, n)
    s = s[:r]
    norm = float(np.linalg.norm(s)) if normalised else 1.0
    t = s / norm
    fs, dfs = f(t), df(t) / norm                  # f and its derivative in s
    sf = s * fs
    c = np.zeros(n)
    tiny = 1e-300
    for k in range(r):
        den = s ** 2 - s[k] ** 2
        others = np.arange(r) != k
        safe = np.where(np.abs(den[others]) > tiny, den[others], tiny)
        c[k] = dfs[k] + np.sum((sf[others] - sf[k]) / safe) + (m - r) * fs[k] / max(s[k], tiny)
        if normalised:
            c[k] -= t[k] ** 2 * df(t[k:k + 1])[0] / norm
    if n > r:
        c[r:] = np.sum(fs / np.maximum(s, tiny))
    return vt.T, c


def stein_shared(law: GradientLaw, f: Callable, df: Callable, normalised: bool) -> tuple[float | None, tuple]:
    """The coherence ratio R = K tr((S_D M)^2) / tr(S_D M)^2 of a spectral step's uses (as `use_kernels.Coherence.shared`, with
    the inputs' Gram matrix S replaced by S_D = X^T D X, D the map's partial divergence, `spectral_divergence`): by Stein's
    lemma the mean of the step's output at use q given the loss gradient is Sum_u (x_q^T D x_u) times the Jacobian of use u
    applied to its loss gradient (the derivative of the step with respect to the backward signal of use u), so the uses'
    coherent change of the logits weights each pair by x_q^T D x_u instead of the entrywise steps' x_q . x_u. An orthogonalising
    map has a small divergence along the gradient's strong singular directions (D ~ f / s there), so a direction all uses
    share is suppressed. Computed on one fixed-seed draw of the gradient's ensemble (the one `gradient_spectrum` uses); None
    where the uses' correlations are not drawn (the law's own R applies). Also returns the template S_D M projected on the
    uses' block form (`use_kernels.project`), for the overlap with other parameters' coherent changes."""
    coh = law.coherence
    a, b = _gradient_draw(law, np.random.default_rng(0))
    if b is None or coh is None:
        return None, (None, None)
    v, c = spectral_divergence(a @ b.T, f, df, normalised)
    xv = v.T @ b
    s_d = xv.T @ (c[:, None] * xv)
    gram = law.delta.gram if law.delta.gram is not None else coh.signals
    sm = s_d @ dense(gram, coh.batch)
    tr = float(np.trace(sm))
    if tr <= 0:
        return None, (None, None)
    # the loss gradient's correlation across uses is not applied here (unlike `use_kernels.coherence`): the divergence weights
    # x_q^T D x_u of an orthogonalising map are not positive (D is small, even negative, along the shared directions the
    # loss correlation would weight), and the gain they would normalise is the spectrum's, not tr(S_D M Lambda)
    block = project(sm, coh.batch)
    return max(float(law.uses * np.sum(sm * sm.T) / tr ** 2), 1.0), (block, block)


def muon_spectrum_response(law: GradientLaw, steps: int = 5) -> StepResponse:
    """Muon's first step on a gradient of K uses: the gradient's singular values s_j (`gradient_spectrum`) go through the
    executed quintic, so <G, NS(G)> = Sum_j s_j p^steps(t_j) and ||NS(G)||_F^2 = Sum_j p^steps(t_j)^2 with t_j = s_j / ||G||_F
    (claim `newton_schulz_spectral`; one use is rank one, t = 1, p^5(1) = 0.6964: claim `step_first_order_gain`). p^5 is not
    monotone (it oscillates between 0.6 and 1.2), so the spectrum's spread matters, not only its mean."""
    s, frob = gradient_spectrum(law)
    p = np.array([ns_iterate(steps, float(t)) for t in s / frob]) if frob > 0 else np.zeros(0)
    gain = float(np.sum(s * p))

    def iterate(t):
        return np.array([ns_iterate(steps, float(x)) for x in t])

    def derivative(t):
        return np.array([ns_derivative(steps, float(x)) for x in t])

    shared, template = stein_shared(law, iterate, derivative, normalised=True)
    return StepResponse(gain, math.sqrt(float(np.sum(p ** 2))), shared, *template)


def _rank_cap_constants() -> tuple[Fraction, Fraction, Fraction]:
    """(121/100, 17/25, 7/2500): the constants of claim `muon_rank_cap` (the sup of the quintic's iterates on [0, 1], the lower
    edge of the band they lift and its smallest lifted eigenvalue's root), read from the claim's own statement."""
    pairs = re.findall(r"\((\d+) / (\d+)(?: : ℝ)?\)", MUON_RANK_CAP.lean_identity)[:3]
    upper, lower, edge = (Fraction(int(a), int(b)) for a, b in pairs)
    return upper, lower, edge


def muon_rank_cap_range(law: GradientLaw) -> tuple[float, float]:
    """The proved bracket of the size of a Muon step on this gradient (claim `muon_rank_cap`, exact for any gradient and for
    the executed Newton-Schulz with five steps): (17/25) sqrt(#{d_j >= (7/2500)^2}) <= ||NS(G)||_F <= (121/100) sqrt(rank G),
    d_j the eigenvalues of the oriented Gram matrix of G / ||G||_F. The rank and the d_j are read from the draw of
    `gradient_spectrum` (the rank cap R = min(uses, rows, cols) is the draw's own); the bracket is a theorem about the
    executed op, the point estimate of `muon_spectrum_response` is a model of the gradient's spectrum."""
    upper, lower, edge = _rank_cap_constants()
    s, frob = gradient_spectrum(law)
    if frob <= 0:
        return 0.0, 0.0
    d = (s / frob) ** 2
    rank = int(np.sum(s > 1e-12 * s.max()))
    return float(lower) * math.sqrt(float(np.sum(d >= float(edge) ** 2))), float(upper) * math.sqrt(rank)


def spectral_response(law: GradientLaw, power: float) -> StepResponse:
    """The first step of a transform that maps each singular value s_j of the gradient to s_j^power (the same singular
    vectors): <G, T(G)> = Sum_j s_j^(1 + power), ||T(G)||_F^2 = Sum_j s_j^(2 power), over the spectrum of `gradient_spectrum`;
    the singular directions the gradient does not have stay zero."""
    s, _ = gradient_spectrum(law)
    s = s[s > 1e-12 * s.max()] if s.size else s
    gain = float(np.sum(s ** (1 + power)))
    shared, template = stein_shared(law, lambda t: np.maximum(t, 1e-300) ** power,
                                    lambda t: power * np.maximum(t, 1e-300) ** (power - 1), normalised=False)
    return StepResponse(gain, math.sqrt(float(np.sum(s ** (2 * power)))), shared, *template)


# ----- the composition -------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class ParamStep:
    """One parameter's first step per unit BASE lr: ``lr`` the engine's per-parameter lr factor, ``response`` its transform's
    step on its gradient law, ``sphere`` whether it is kept on a normalised sphere (the step then has length lr ||W||_F),
    ``jacobian_ms``: sigma_J^2, the mean square of the loss-gradient-to-parameter-output Jacobian per unit loss gradient
    (so a backward signal has mean square sigma_J^2 |l|^2)."""
    name: str
    layer: int
    law: GradientLaw
    response: StepResponse
    lr: float
    sphere: bool
    transform: str
    jacobian_ms: float = 0.0
    action_ratio: float = 1.0
    mixed: bool = False                 # the Jacobian to the logits is a random matrix (False: the identity, e.g. a readout)
    share: float = 1.0                  # correlation between two uses' Jacobians to the logits (`Stat.share`)
    coherence: Coherence | None = None
    spectral: bool = False              # the transform is U f(S) V^T (`Transform.spectral`)
    logit_moment: float = 1.0           # V tr(H^2) / tr(H)^2 of the Gram matrix H of its Jacobian to the logits (`logit_moment`)

    @property
    def coupling(self) -> float:
        """The factor of a spectral step's non-aligned energy from the cross-use terms: its Gram T^T T acts on the span of the
        inputs as a scalar, so the change at use u has inner product c <x_u, x_u'> with the change at use u', and the
        logits' change sums them through the Jacobians' Gram M (correlation ``share`` between two uses): E ||f'||^2 =
        (incoherent energy per use) K (1 + share (tr(S M) / K - 1)) for a random Jacobian, 1 for the readout's identity.
        (Sign and SGD steps do not have this form: their coherent energy goes through the aligned part, `shared_factor`.)"""
        if not self.mixed or self.coherence is None:
            return 1.0
        return 1.0 + self.share * (self.coherence.mixed_uses - 1.0)

    @property
    def coherent_amplitude(self) -> float:
        """The factor of the aligned amplitude in the coherent energy across uses, sqrt(shared_factor): the same for every
        transform (Stein's lemma: the coherent mean of any step is its derivative with respect to the backward signals, so an
        entrywise step weights the uses' pairs by x_q . x_u and a spectral step by x_q^T D x_u, `stein_shared`)."""
        return math.sqrt(self.shared_factor)

    @property
    def shared_factor(self) -> float:
        """The coherent function-space energy over the aligned energy: 1 + share^2 (R - 1) with R = K tr((S Gamma)^2) /
        tr(S Gamma)^2 (`use_kernels.Coherence.shared`; for a spectral step the divergence-weighted R of its response,
        `stein_shared`): the step's change of the logits adds across uses through the Jacobian they share (claim
        `step_function_space_coherent`); 1 for uncorrelated uses or independent Jacobians."""
        if self.response.shared is not None:
            return STEP_FUNCTION_SPACE_COHERENT.formula(self.response.shared, self.share)
        return shared_factor(self.coherence, self.share)

    @property
    def template(self):
        """The uses' weights S M Lambda of its coherent logit change and S M (`use_kernels.Coherence.template`, `kernel`; a
        spectral step's S_D M Lambda and S_D M)."""
        if self.response.template is not None:
            return self.response.template, self.response.kernel
        return (None, None) if self.coherence is None else (self.coherence.template, self.coherence.kernel)

    def cross_factor(self, other: "ParamStep", uses: float) -> float:
        """The overlap of two parameters' coherent logit changes over their aligned parts: 1 + s s' (R' - 1) with R' the
        overlap of their templates (`use_kernels.cross_shared`) and s, s' their Jacobians' sharing across uses; for the parameter
        itself, `shared_factor`."""
        if other is self:
            return self.shared_factor
        (a, _), (b, b_kernel) = self.template, other.template
        if a is None or b is None:
            return 1.0
        return 1.0 + self.share * other.share * (cross_shared(a, b, b_kernel, uses) - 1.0)

    @property
    def gain(self) -> float:
        """E <G, step> per unit base lr: the first-order loss decrease. On a normalised sphere the step is lr ||W||_F
        T(G) / ||T(G)||_F (its retraction only acts at second order)."""
        scale = self.law.radius / self.response.fro if self.sphere else 1.0
        return self.lr * self.response.gain * scale

    @property
    def step_fro(self) -> float:
        """||step||_F per unit base lr."""
        return self.lr * (self.law.radius if self.sphere else self.response.fro)

    @property
    def input_energy(self) -> float:
        """E ||dW x||^2 / ||dW||_F^2 for an update dW independent of the input x of one use: the input's mean square for a dense
        input, 1 / (selected columns) for a lookup (the use reads one column of the step)."""
        return self.law.x.rms ** 2 if self.law.x is not None else 1.0 / max(self.law.active_cols(), 1.0)

    def incoherent(self, classes: int) -> float:
        """The part of the step's function-space change that is not aligned with the loss gradient, summed over the V logits
        of one use and per unit base lr squared: V sigma_J^2 k^2 ||step||_F^2 E ||dW x||^2 / ||dW||_F^2. The update is read as
        independent of a use's input beyond its aligned share (isotropic: for the sign step exactly claim
        `positions_sign_action`'s second term n S_qq per output), and the logit Jacobian as independent of it (claim
        `step_function_space_sign`'s second term m sigma^2 per logit)."""
        return (classes * self.jacobian_ms * self.law.multiplier ** 2 * self.step_fro ** 2 * self.input_energy
                * self.action_ratio)


@dataclass
class StepConstants:
    """The result: every parameter use's first step, the forward / backward statistics and the loss gradient's statistics:
    ``loss_gradient_ms`` the mean square of the cross-entropy gradient per logit and use (loss summed over positions, averaged
    over the batch), ``classes`` the logits V."""
    params: dict[tuple[str, int], ParamStep]
    forward: dict[str, list[Stat]] = field(default_factory=dict)
    backward: dict[str, list[float]] = field(default_factory=dict)
    loss_gradient_ms: float = 0.0
    batch: int = 1
    seq_len: int = 1
    classes: int = 1
    data: DataLaw = field(default_factory=DataLaw)
    input_laws: Mapping[str, Stat] = field(default_factory=dict)
    validation_probe: bool = False
    theory: StepConstants | None = field(default=None, repr=False)
    overridden_inputs: frozenset[str] = field(default_factory=frozenset)

    @property
    def stated(self) -> tuple[Stated, ...]:
        """The structural inputs the constants were computed under (the data's laws)."""
        def summary(value, correlation=False):
            if value is None or np.ndim(value) == 0:
                return str(value)
            array = np.asarray(value)
            entries = array[~np.eye(array.shape[0], dtype=bool)] if correlation else array.ravel()
            if not entries.size:
                return f"shape={array.shape}, off-diagonal empty"
            return (f"shape={array.shape}, mean={entries.mean():.6f}, "
                    f"min={entries.min():.6f}, max={entries.max():.6f}")

        def input_statement(name, law):
            source = ("overridden moments" if name in self.overridden_inputs else
                      "independent zero-mean Gaussian coordinates")
            across = law.rho if law.rho_across is None else law.rho_across
            correlations = (f"rho={law.rho:g}, rho_across={across:g}" if law.uses is None else
                            f"within={summary(law.uses.within, correlation=True)}, across={summary(law.uses.across)}, "
                            f"spread_within={summary(law.uses.spread_within)}, "
                            f"spread_across={summary(law.uses.spread_across)}")
            return Stated("dense input law" if name not in self.overridden_inputs else "input law override",
                          f"{name}: {source}; RMS {law.rms:g}, mean absolute {law.abs:g}, kurtosis {law.kurt:g}; {correlations}")
        inputs = tuple(input_statement(name, law) for name, law in self.input_laws.items())
        probes = (Stated("validation-only spectra", "measured spectra affect diagnostic gains; group constants use unprobed theory"),) if self.validation_probe else ()
        return self.data.statements() + inputs + probes

    @property
    def uses(self) -> float:
        return float(self.batch * self.seq_len)

    def _selected(self, names):
        return [p for key, p in self.params.items() if names is None or key[0] in names]

    def gain(self, names=None) -> float:
        """Total first-order loss decrease per unit base lr of the parameters ``names`` (default all)."""
        return sum(p.gain for p in self._selected(names))

    def function_space(self, names=None) -> dict[str, float]:
        """The function-space step of the parameters ``names`` stepped together, per unit base lr, over the K uses and V logits
        of the batch. ``gain``: the first-order loss decrease. ``aligned`` = gain / ||dL/df||: the part of the change of the logits
        along -dL/df (exact to first order, `first_step_descent`; validated). ``rms``: the RMS of the whole change over uses
        and logits, from the aligned part and the incoherent parts of the parameters (`ParamStep.incoherent`: independent
        uses; a LOWER bound where the uses are correlated, which they are across positions and for repeated inputs: measured
        up to 3x low for matrices that feed attention or are fed by repeated tokens, 0.9 for the readout and the vector
        parameters). ``curvature``: the second-order term of the loss along the step, per unit lr squared, at vanishing logits
        (p = 1/V, so the cross-entropy's Hessian on the logits is (1/B V) (I - 11'/V) per use) for an isotropic change:
        K (1 - 1/V) rms^2 / B (a lower bound, as rms is). ``greedy``: gain / curvature, the lr that minimises the quadratic model
        of the loss along the step: the best one-step lr of the group alone, an upper bound (by the lower bound of rms)."""
        params = self._selected(names)
        k, v = self.uses, self.classes
        gain = sum(p.gain for p in params)
        grad_sq = k * v * self.loss_gradient_ms                          # ||dL/df||^2 over the batch
        aligned_sq = gain ** 2 / grad_sq if grad_sq else 0.0
        # the coherent part: parameters with a random Jacobian add their aligned changes and the parts shared by all uses
        # (aligned energy x shared_factor), along H l rather than l itself: H, the Gram matrix of the Jacobian to the logits,
        # is the readout's (shared by every such parameter), anisotropic when it is narrower than the logits, which multiplies
        # the coherent energy by its normalised second moment (`logit_moment`, claim `readout_coherence`); a readout's
        # (Jacobian = identity) is inside its incoherent term. Each parameter's incoherent term already holds the fluctuation
        # of its own Jacobian around the coherent part, as for an isotropic V x rows Jacobian ((V + 1) / rows times the
        # coherent energy, the same claim): replaced by the shared one, so it is taken out
        mixed = [p for p in params if p.mixed and grad_sq]
        aligned = {id(p): p.gain / math.sqrt(grad_sq) for p in mixed}
        # two parameters' coherent changes overlap through their templates (`ParamStep.cross_factor`) and through the part of
        # their paths to the logits they share, at least as anisotropic as the less anisotropic of the two
        coherent = sum(aligned[id(p)] * aligned[id(q)] * p.cross_factor(q, k) * min(p.logit_moment, q.logit_moment)
                       for p in mixed for q in mixed)
        own = [max(k * p.incoherent(v) * (p.coupling if p.spectral else 1.0)
                   - (aligned[id(p)] ** 2 * p.shared_factor * (v + 1) / p.law.rows if id(p) in aligned else 0.0), 0.0)
               for p in params]
        total = coherent + sum(own)
        rms_sq = total / (k * v)
        curvature = k * (1 - 1 / v) * rms_sq / self.batch if v > 1 else 0.0
        return dict(gain=gain, aligned=math.sqrt(aligned_sq), rms=math.sqrt(rms_sq), curvature=curvature,
                    greedy=gain / curvature if curvature else math.inf)

    def group_constants(self, groups: Mapping[str, Sequence[str]], reference: str, by: str = "gain") -> dict[str, float]:
        """The lr multiplier of each group (relative to ``reference``) under a criterion, from `function_space`:
        ``by="gain"``: equal aligned step, m_g = gain_ref / gain_g (a group with twice the gain gets half the lr); ``"rms"``:
        equal RMS step (a lower bound of the step); ``"greedy"``: each group at its own one-step optimum t*_g = gain /
        curvature, m_g = t*_g / t*_ref (the quadratic model of the loss at init; step 1, not the long horizon)."""
        if self.theory is not None:
            return self.theory.group_constants(groups, reference, by)
        if by not in ("gain", "rms", "greedy"):
            raise ValueError(f"unknown criterion {by!r}: gain, rms or greedy")
        fs = {g: self.function_space(set(names)) for g, names in groups.items()}
        if by == "greedy":
            return {g: fs[g]["greedy"] / fs[reference]["greedy"] for g in fs}
        return {g: fs[reference][by] / fs[g][by] for g in fs}


def step_constants(model, optimizer, *, batch: int = 1, seq_len: int = 1, data: DataLaw | None = None,
                   probe: SpectralProbe | None = None, base_lr: float = 1.0,
                   input_stats: Mapping[str, Stat] | None = None) -> StepConstants:
    """The first step of a `GraphModel`'s parameters under an engine optimizer descriptor, composed from the
    primitives' and transforms' rules (module docstring). ``batch``, ``seq_len``: the sequences and positions of the
    batch the gradient is summed over (loss summed over positions, averaged over the batch, as `validate.measure`);
    ``data``: the data's laws (`assumptions.DataLaw`: the tokens' unigram law and the targets' law, default uniform), a
    structural input not derivable from the graph; a skewed target law gives every use the same loss gradient, whose shared
    part sums coherently. ``probe``: measured covariance spectra of activations and backward signals
    (`assumptions.SpectralProbe`), which spectral transforms read for validation-only diagnostics; default flat.
    Group constants always use the unprobed theory. Dense inputs default to independent zero-mean Gaussian coordinates
    with their encoding's RMS; ``input_stats`` supplies named input moments and correlations instead. These laws are
    reported in ``stated``. Output scaling of ops that publish prediction metadata is rejected until that metadata
    can represent the scale. Shared parameters across depth are unsupported until their joint gradient laws are composed."""
    from .primitives import of
    from .torch_model import param_groups
    from .torch_ops import ENCODINGS

    graph = model.graph
    if graph.depth_tied:
        raise NotImplementedError("first-step constants for depth-tied parameters require aggregation of shared-use gradient laws")
    ctx = replace(model.ctx, seq_len=seq_len, notes={})
    data = data or DataLaw()
    if data.transitions is not None:
        raise NotImplementedError("first-step constants of a Markov data law: its targets depend on the inputs")
    sc = StepContext(ctx, batch, seq_len, data.tokens)
    state: dict = {}                        # tensor -> instance id of its current producer (None: a graph input)
    instances: list[tuple] = []             # (op, layer, input instance ids)
    for t in graph.tensors.values():
        if t.producer is None:
            state[t] = None

    def record(op, layer):
        instances.append((op, layer, [state.get(t) for t in op.inputs]))
        state[op.output] = len(instances) - 1
    model._walk(record, state)
    stats: list[Stat] = []
    rules_: list[StepRule] = []
    input_stats = input_stats or {}
    input_names = {t.name for t in graph.tensors.values() if t.producer is None}
    unknown = input_stats.keys() - input_names
    if unknown:
        raise ValueError(f"unknown graph input names in input_stats: {sorted(unknown)}")
    inputs = {t: input_stats.get(t.name, _input_stat(t, sc)) for t in graph.tensors.values() if t.producer is None}
    forward: dict[str, list[Stat]] = {}
    ctx1 = replace(ctx, seq_len=1, notes={})          # one position per sequence: the correlation between two sequences
    for op, layer, ins in instances:
        xs = [inputs[t] if i is None else stats[i] for t, i in zip(op.inputs, ins)]
        y = of(op).predict(op, [(x.rms, x.rho) for x in xs], ctx)
        y1 = of(op).predict(op, [(x.rms, x.rho if x.rho_across is None else x.rho_across) for x in xs], ctx1)
        rule = of(op).first_step(op, xs, y, sc)
        factor = model.op_scale.get((op, layer), 1.0)
        if factor != 1.0:
            if op.output in ctx.notes:
                raise NotImplementedError(f"{op.output.name}: executed output scale {factor:g} cannot be composed with "
                                          "prediction metadata; its consumers reconstruct unscaled moments")
            original = rule
            rule = replace(rule,
                           backward=lambda g, r=original, f=factor: r.backward(scaled(g, f)),
                           gradient=None if original.gradient is None else
                           lambda g, r=original, f=factor: r.gradient(scaled(g, f)),
                           abs_mean=None if rule.abs_mean is None else abs(factor) * rule.abs_mean,
                           rms=None if rule.rms is None else abs(factor) * rule.rms,
                           table_base=None if rule.table_base is None else scaled(rule.table_base, factor))
            y = (abs(factor) * y[0], y[1])
        uses = rule.uses if rule.uses is not None else xs[0].uses if rule.inherit else None
        lineage = rule.lineage if rule.lineage is not None else xs[0].lineage if rule.preserve_lineage else None
        source_power = (rule.source_power if rule.source_power is not None else
                        xs[0].source_power if rule.preserve_lineage else None)
        source_uses = (rule.source_uses if rule.source_uses is not None else
                       xs[0].source_uses if rule.preserve_lineage else None)
        product_sources = (rule.product_sources or
                           tuple({id(source): source for x in xs for source in x.product_sources}.values()))
        table = rule.table if rule.table is not None else xs[0].table if rule.preserve_table else None
        table_base = rule.table_base if rule.table_base is not None else xs[0].table_base if rule.preserve_table else None
        if factor != 1.0 and rule.preserve_table and rule.table_base is None and table_base is not None:
            table_base = scaled(table_base, factor)
        stat = Stat(y[0] if rule.rms is None else rule.rms, y[1] if rule.rho is None else rule.rho,
                    rule.abs_mean, rule.kurt,
                    y1[1] if rule.rho_across is None else rule.rho_across, uses,
                    spectrum=None if probe is None else probe.forward.get((op.output.name, layer)), lineage=lineage,
                    source_power=source_power,
                    source_uses=source_uses,
                    product_sources=product_sources,
                    table=table, table_base=table_base)
        stats.append(stat)
        rules_.append(rule)
        forward.setdefault(op.output.name, []).append(stat)
    if len(graph.loss_inputs) != 1:
        raise NotImplementedError("first-step coefficients of a graph with several loss inputs")
    (t,) = graph.loss_inputs
    classes = ctx.numel(t.dims)
    raw = constants.cross_entropy_gradient_ms(classes, stats[state[t]].rms)
    loss_ms = raw / batch ** 2
    # claim `cross_entropy_uniform_gradient`: mean |p - onehot(y)| per class is 2 (V - 1) / V^2 whatever p (uniform y)
    logits = stats[state[t]]
    seed = _loss_stat(classes, loss_ms, batch, seq_len, data.targets, classes * raw, logits, sc.uses_of(logits))
    sc.loss = seed.uses
    sc.loss_energy = classes * raw

    def sweep(seed_stat: Stat) -> list[Stat]:
        """The gradient statistics of every op instance's output, from the loss backwards."""
        grads: list[list[Stat]] = [[] for _ in instances]
        grads[state[t]].append(seed_stat)
        totals: list[Stat] = []
        for iid in range(len(instances) - 1, -1, -1):
            op, layer, ins = instances[iid]
            g = _total(grads[iid])
            totals.append(g)
            if g.rms == 0.0:
                continue
            for i, gi in zip(ins, rules_[iid].backward(g)):
                if i is not None:
                    grads[i].append(gi)
        return totals[::-1]
    totals = sweep(seed)
    # the Jacobian's Gram matrix across uses is the backward structure of an i.i.d. loss gradient; it differs from the signals'
    # when the targets' law is skewed (the signals then share a part)
    iid = _loss_stat(classes, loss_ms, batch, seq_len, None, classes * raw)
    grams = sweep(iid) if (seed.rho > 0 or seed.rho_across > 0) else totals
    out: dict[tuple[str, int], ParamStep] = {}
    backward: dict[str, list[float]] = {}
    loss_unit = loss_ms * classes                       # |l|^2 of one use: a backward signal has mean square sigma_J^2 |l|^2
    groups = {g["name"]: g for g in param_groups(model, base_lr, None, optimizer=optimizer)}
    for iid in range(len(instances) - 1, -1, -1):
        op, layer, ins = instances[iid]
        g = totals[iid]
        backward.setdefault(op.output.name, []).append(g.rms ** 2)
        if g.rms == 0.0:
            continue
        rule = rules_[iid]
        if op.param is not None and rule.gradient is not None:
            key = (op.param.name, layer)
            if key in out:
                raise NotImplementedError(f"{op.param.name}: a parameter used by several ops (tied weights)")
            group = groups.get(model.key(op.param.name, layer))
            if group is None:                    # frozen
                continue
            law = rule.gradient(replace(g, gram=grams[iid].uses if grams is not totals else None,
                                        spectrum=None if probe is None else probe.backward.get((op.output.name, layer))))
            transform = group["transform"]
            jacobian = g.rms ** 2 * model.op_scale.get((op, layer), 1.0) ** 2 / loss_unit if loss_unit else 0.0
            out[key] = ParamStep(op.param.name, layer, law, transform.first_step(law), group["lr"] / base_lr,
                                 bool(group["sphere"]) and group["step"] == "normalized", transform.name, jacobian,
                                 transform.action_ratio(law), g.mixed, g.share, law.coherence, transform.spectral,
                                 logit_moment(g, classes) if g.mixed else 1.0)
    reported_inputs = {t.name: stat for t, stat in inputs.items()
                       if not ENCODINGS[t.encoding].selects or t.name in input_stats}
    theory = None if probe is None else step_constants(model, optimizer, batch=batch, seq_len=seq_len, data=data,
                                                       base_lr=base_lr, input_stats=input_stats)
    return StepConstants(out, forward, backward, loss_ms, batch, seq_len, classes, data, reported_inputs,
                         probe is not None, theory, overridden_inputs=frozenset(input_stats))


def _loss_stat(classes: int, ms: float, batch: int, seq_len: int = 1, target_probs: Sequence[float] | None = None,
               energy: float | None = None, logits: Stat | None = None, uses: Uses | None = None) -> Stat:
    """The cross-entropy gradient's entries (p - onehot(y)) / batch (mean |.| 2 (V - 1) / V^2 at a uniform p, claim
    `cross_entropy_uniform_gradient`; the kurtosis of that two-point law). Its mean over the targets is not zero: E l = p - pi,
    with pi the targets' law (uniform by default), a POPULATION gradient (the gradient of the expected loss) that each use
    has on top of its target noise e_y - pi (independent across uses). It has two parts: 1/V - pi, the same for every use (a
    skewed target law; energy Sum pi^2 - 1/V), and p - 1/V, which follows the use's logits (energy E |p|^2 - 1/V, zero at
    vanishing logits, the infinite-width limit of a muP readout, but not at a finite base width: logits of RMS 1 at init
    give (e - 1) / V of the energy of one use, which K correlated uses sum coherently). For logits Gaussian per class with
    variance s^2 and correlation r between two uses, the softmax deviations have correlation (e^(s^2 r) - 1) / (e^(s^2) - 1)
    (log-normal). ``energy``: E |p - onehot|^2 of one use before the batch normalisation; ``logits``: the logits' statistics
    and ``uses`` their correlation structure (None: the population part's logit-following share is not included, as for an
    i.i.d. loss gradient)."""
    v = classes
    m2 = ((1 - 1 / v) ** 2 / v + (1 - 1 / v) / v ** 2)
    m4 = ((1 - 1 / v) ** 4 / v + (1 - 1 / v) / v ** 4)
    energy = energy if energy else 1.0 - 1.0 / v
    skew = 0.0
    if target_probs is not None:
        if len(target_probs) != v:
            raise ValueError(f"target_probs has {len(target_probs)} entries for {v} classes")
        skew = max(sum(float(p) ** 2 for p in target_probs) - 1.0 / v, 0.0)
    follow = 0.0
    if logits is not None and uses is not None:
        follow = max(energy - (1.0 - 1.0 / v), 0.0)          # E |p|^2 - 1/V: the energy's excess over a uniform p
    s2 = 0.0 if logits is None else logits.rms ** 2

    def deviation(r):
        return np.expm1(s2 * np.asarray(r)) / math.expm1(s2) if s2 > 1e-12 else np.asarray(r) * 1.0
    t = seq_len
    if uses is None:
        within = equicorrelated(t, 0.0)
        across = 0.0
    else:
        within, across = deviation(uses.within), deviation(across_matrix(uses))
    noise = max(energy - follow - skew, 0.0)                    # E |e_y - pi|^2 = 1 - Sum pi^2: independent across uses
    w_within = (noise * np.eye(t) + follow * within + skew * np.ones((t, t))) / energy
    w_across = (follow * across + skew) / energy
    rho = mean_offdiagonal(w_within)
    return Stat(math.sqrt(ms), rho, 2 * (v - 1) / v ** 2 / batch, m4 / m2 ** 2,
                float(np.mean(w_across)), Uses(w_within, w_across))


def _total(parts: list[Stat]) -> Stat:
    """The gradient of a tensor read by several ops: independent paths add in mean square (a single path keeps its mean absolute
    value, several are read as Gaussian); the use correlations, the Jacobian sharing and its anisotropy are the energy-weighted
    means (the paths end in the same readout, whose anisotropy they share: not that of independent Jacobians, which would
    average out)."""
    if not parts:
        return Stat(0.0)
    if len(parts) == 1:
        return parts[0]
    energy = [p.rms ** 2 for p in parts]
    total = sum(energy)
    if total == 0:
        return Stat(0.0)
    w = [e / total for e in energy]
    uses = None
    if all(p.uses is not None for p in parts):
        uses = Uses(sum(wi * p.uses.within for wi, p in zip(w, parts)), sum(wi * p.uses.across for wi, p in zip(w, parts)))
    return Stat(math.sqrt(total), sum(wi * p.rho for wi, p in zip(w, parts)), None, 3.0,
                sum(wi * (p.rho if p.rho_across is None else p.rho_across) for wi, p in zip(w, parts)), uses,
                sum(wi * p.share for wi, p in zip(w, parts)), any(p.mixed for p in parts),
                sum(wi * p.inv_width for wi, p in zip(w, parts)))


def _input_stat(t, sc) -> Stat:
    """A graph input's statistics: its encoding's moments (`torch_ops.ENCODINGS`); a one-hot input has one entry of size 1
    per position (mean absolute value 1 over that entry) and holds the same index at two uses with the probability the
    encoding gives (two tokens: sum of the squared unigram probabilities; two positions of different sequences: 1 / seq),
    which is the mean of its correlation and its second moment (`use_kernels.indicator_uses`)."""
    from .torch_ops import ENCODINGS
    enc = ENCODINGS[t.encoding]
    n = sc.ctx.numel(t.dims)
    rms, rho = enc.moments(n, None)
    if not enc.selects:
        coordinates = np.tile(np.arange(n), (sc.seq_len, 1))
        return Stat(rms, rho, lineage=(t, "gaussian", coordinates, np.ones_like(coordinates, dtype=float), None))
    if enc.from_ids and sc.token_probs is not None:
        if len(sc.token_probs) != n:
            raise ValueError(f"token_probs has {len(sc.token_probs)} entries for input {t.name!r} of size {n}")
        rho = across = sum(float(p) ** 2 for p in sc.token_probs)
    else:
        across = enc.identical_across(n, sc.seq_len)
    return Stat(rms, rho, rms, 1.0, across, indicator_uses(sc.seq_len, rho, across),
                lineage=(t, t.encoding, np.tile(np.arange(n), (sc.seq_len, 1)), np.ones((sc.seq_len, n)),
                         np.asarray(sc.token_probs, dtype=float)
                         if t.encoding == "one_hot" and sc.token_probs is not None else None))
