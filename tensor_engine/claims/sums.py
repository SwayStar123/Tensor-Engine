"""Sums of many terms: the mean-plus-noise identity, the equicorrelated (coherence) model behind every
`rules.sum_gains`, its centring corollary (LayerNorm), and the bounded sum of squares.

Lean: statements generated into `formal/TensorEngine/Generated/Sums.lean`; proofs in
`formal/TensorEngine/Proofs/Sums.lean` (which also holds the general second-moment lemmas for pairwise
uncorrelated terms that the Linear and Attention proofs use)."""
from __future__ import annotations

from .core import Bounds, F, Claim, PROBABILITY, claim_exports
from ..assumptions import (ATTAINED_ACCUMULATED_UPDATE, ATTAINED_ALIGNMENT, ATTAINED_GROWN_ACTION_ON_A_NEW_VECTOR,
                           ATTAINED_SCAN_GRADIENT, ATTAINED_STEP_ACTION, ATTAINED_TRAINING_GRADIENT_SUM,
                           INDEPENDENT_POSITIONS, LAYER_NORM_UNCORRELATED, SQUARE_KURTOSIS)

AREA = "Sums"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.Moments.Basic",
                                 "TensorEngine.Ops", "TensorEngine.Serves")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

SUM_OF_MEAN_PLUS_NOISE = Claim(
    name="sum_of_mean_plus_noise",
    used_by="rules.init_gain (a sum of independent random terms: CLT); same reading as `equicorrelated_sum`",
    statement=("For K terms m + xi_j with xi_j pairwise uncorrelated (E[xi_i xi_j] = 0 for i != j), mean zero, "
               "second moment s^2, in L^2: E[(sum_j (m + xi_j))^2] = K^2 m^2 + K s^2 (the sum as executed: "
               "`Ops.sumFin`). Only these first and second moments are used: independence is not needed "
               "(the independent case is the corollary `sum_of_mean_plus_noise_independent`). In exponents "
               "(K = N^k, m = N^mean, s = N^noise) the sum's scale is max(k + mean, k/2 + noise)."),
    terms=((("size", F(1)), ("mean", F(1))), (("size", F(1, 2)), ("noise", F(1)))),
    counts=("size",),
    terms_kind="identity",
    term_constants=(F(1), F(1)),          # K^2 m^2 + K s^2, exactly
    lean_identity=PROBABILITY + """
  (K : ℕ) (m s : ℝ) (ξ : Fin K → Ω → ℝ),
  ∀ (hr_memlp_two : ∀ j, MemLp (ξ j) 2 volume),
  (∀ i j, i ≠ j → ∫ ω, ξ i ω * ξ j ω = 0) →
  (∀ j, ∫ ω, ξ j ω = 0) →
  (∀ j, ∫ ω, (ξ j ω) ^ 2 = s ^ 2) →
  ∫ ω, (Ops.sumFin K fun j => m + ξ j ω) ^ 2 = (K : ℝ) ^ 2 * m ^ 2 + (K : ℝ) * s ^ 2
""",
    lean_scaling="""
∀ (N k μ σ : ℝ), 0 < N →
  (N ^ k) ^ 2 * (N ^ μ) ^ 2 + N ^ k * (N ^ σ) ^ 2
    = (N ^ ({c0_size} * k + {c0_mean} * μ)) ^ 2 + (N ^ ({c1_size} * k + {c1_noise} * σ)) ^ 2
""",
)

EQUICORRELATED_SUM = Claim(
    name="equicorrelated_sum",
    bounds=Bounds.EXACT,
    used_by=("rules.effective_sum_gains (every sum's gain: rules.sum_gains, and primitives.base.weight_gradient at "
             "its P_eff) and rules._effective_count (K_eff: aligned, independent or a fraction beta: K_eff = K^beta)"),
    statement=("Coherence model of a sum (the engine's K_eff): K terms X_j in L^2 (any joint law) with average second "
               "moment v (sum_j E[X_j^2] = K v) and average off-diagonal product c (sum_{i != j} E[X_i X_j] = K (K - "
               "1) c; relative correlation c / v) have, exactly, E[(sum_j X_j)^2] = sum_j E[X_j^2] + sum_{i != j} "
               "E[X_i X_j] = K v + K (K - 1) c (the sum as executed: `Ops.sumFin`), and always K (K - 1) c <= K (K - "
               "1) v (E[X_i X_j] <= (E[X_i^2] + E[X_j^2]) / 2), so the relative correlation is at most 1. The "
               "equicorrelated case (unit second moments, every pair correlated c) is the corollary "
               "`equicorrelated_sum_uniform`; mean-plus-noise terms m + xi_j are the case c / v = m^2 / (m^2 + s^2). "
               "The upper side holds for every c: the sum is at most K v + K^2 max(c, 0). The lower side needs 0 <= c "
               "<= v: then (K v + K^2 c)/2 <= K v + K(K-1)c (the K(K-1) vs K^2 difference is a constant factor, "
               "not an exponent). The engine takes unit "
               "terms (v = 1) and writes c = 1/K_eff: with K = N^size and K_eff = N^effective the sum's scale is "
               "max(size - effective/2, size/2). The lower reading needs K_eff >= 1 (effective >= 0, i.e. c <= v: a genuine "
               "correlation) and c >= 0 (an anti-correlated sum can cancel below K). Aligned terms (c = 1 = "
               "K^-aligned_fraction, aligned_fraction = 0) sum to exactly K^2; uncorrelated terms (c = 0) to exactly "
               "K, which the reading K_eff = K^independent_fraction (independent_fraction = 1) gives within a factor "
               "2: only these two cases are covered. A fraction beta (K_eff = K^beta) is a value of c the rule "
               "assumes; the identity holds for every c, the choice of c is the rule's assumption. The constants' "
               "routing (the rule reading aligned_fraction / independent_fraction from this claim) is a consistency "
               "check, not a derivation of c."),
    terms=((("size", F(1)), ("effective", F(-1, 2))), (("size", F(1, 2)),)),
    constants=(("aligned_fraction", F(0)), ("independent_fraction", F(1))),
    constant_terms=(("aligned_fraction", (0,)), ("independent_fraction", (0,))),     # K_eff: term 0's `effective`
    counts=("size",),                   # effective = 1/c: the rule's correlation, not a traced count
    terms_kind="identity",
    lean_identity=PROBABILITY + """
  (K : ℕ) (v c : ℝ) (X : Fin K → Ω → ℝ)
  (hr_memlp_two : ∀ j, MemLp (X j) 2 volume)
  (hd_second_moment_average : ∑ j, ∫ ω, (X j ω) ^ 2 = (K : ℝ) * v)
  (hd_off_diagonal_average : ∑ i, ∑ j, (if i = j then 0 else ∫ ω, X i ω * X j ω) = (K : ℝ) * ((K : ℝ) - 1) * c),
  ∫ ω, (Ops.sumFin K fun j => X j ω) ^ 2 = (K : ℝ) * v + (K : ℝ) * ((K : ℝ) - 1) * c ∧
  (K : ℝ) * ((K : ℝ) - 1) * c ≤ (K : ℝ) * ((K : ℝ) - 1) * v ∧
  Serves.upper (∫ ω, (Ops.sumFin K fun j => X j ω) ^ 2 ≤ (K : ℝ) * v + (K : ℝ) ^ 2 * max c 0) ∧
  Serves.lower (∀ (hp_summed_terms_not_anticorrelated : 0 ≤ c) (hf_correlation_at_most_second_moment : c ≤ v),
    ((K : ℝ) * v + (K : ℝ) ^ 2 * c) / 2 ≤ ∫ ω, (Ops.sumFin K fun j => X j ω) ^ 2) ∧
  (K : ℝ) + (K : ℝ) * ((K : ℝ) - 1) * (K : ℝ) ^ (-{k_aligned_fraction}) = (K : ℝ) ^ 2 ∧
  ∀ (hr_at_least_one_term : 1 ≤ K),
    ((K : ℝ) + (K : ℝ) ^ 2 * (K : ℝ) ^ (-{k_independent_fraction})) / 2 ≤ (K : ℝ) ∧
    (K : ℝ) ≤ (K : ℝ) + (K : ℝ) ^ 2 * (K : ℝ) ^ (-{k_independent_fraction})
""",
    lean_scaling="""
∀ (N k e : ℝ), 0 < N →
  (N ^ k) ^ 2 * (N ^ e)⁻¹ + N ^ k
    = (N ^ ({c0_size} * k + {c0_effective} * e)) ^ 2 + (N ^ ({c1_size} * k)) ^ 2
""",
    rests=(INDEPENDENT_POSITIONS, ATTAINED_STEP_ACTION, ATTAINED_ACCUMULATED_UPDATE,
           ATTAINED_GROWN_ACTION_ON_A_NEW_VECTOR, ATTAINED_ALIGNMENT, ATTAINED_TRAINING_GRADIENT_SUM,
           ATTAINED_SCAN_GRADIENT),
)


def _centred_mean_square(constants, *, ms: float, n: int) -> float:
    return ms * (1 - 1 / n)


CENTRED_MEAN_SQUARE = Claim(
    name="centred_mean_square",
    used_by=("primitives.norm (LayerNorm's expected centred mean square in Norm.predict and Norm.first_step; not the "
             "first-step backward's (1 + r(2 - r))/n term)"),
    statement=("Centring n coordinates removes 1/n of their expected mean square when their off-diagonal products sum "
               "to zero: X_1..X_n in L^2 (any joint law) with sum_{i != j} E[X_i X_j] = 0 (e.g. pairwise uncorrelated "
               "with zero means; neither zero means nor equal second moments are needed) have, exactly, E[mean_i (X_i "
               "- mean_j X_j)^2] = (1 - 1/n) mean_i E[X_i^2]: the quantity `defn.lipschitz.numerator_rms` computes, in "
               "expectation, at the average second moment. The corollary of `equicorrelated_sum` at c = 0 (E[(sum_j "
               "X_j)^2] = n v) and mean_i (X_i - m)^2 = mean_i X_i^2 - m^2. A nonzero off-diagonal sum breaks it (an "
               "already centred input loses nothing); for X = W h at a fixed W the removed fraction is c/n with a "
               "random c = O(1), and the identity holds in expectation over W."),
    terms=(),
    evaluator=_centred_mean_square,
    lean_identity=PROBABILITY + """
  (n : ℕ) (X : Fin n → Ω → ℝ),
  ∀ (hr_memlp_two : ∀ j, MemLp (X j) 2 volume),
  ∀ (hp_layernorm_uncorrelated_coordinates : ∑ i, ∑ j, (if i = j then 0 else ∫ ω, X i ω * X j ω) = 0),
  ∫ ω, (∑ i, (X i ω - (∑ j, X j ω) / n) ^ 2) / n
    = (1 - (1 : ℝ) / n) * ((∑ i, ∫ ω, (X i ω) ^ 2) / n)
""",
    rests=(LAYER_NORM_UNCORRELATED,),
)

SUM_OF_SQUARES = Claim(
    name="sum_of_squares",
    used_by=("defn.program.Reading.bind (a sum or mean of a product of one subterm with itself reads no joint "
             "fourth-moment refusal: `primitives.base.squared`)"),
    statement=("A sum of squares S = sum_j Y_j^2 of n terms in L^4 (any joint law) with bounded kurtosis, E[Y_j^4] <= "
               "k^2 (E[Y_j^2])^2, is nonnegative, has mean E[S] = sum_j E[Y_j^2] and second moment E[S]^2 <= E[S^2] "
               "<= k^2 E[S]^2 (Cauchy-Schwarz: E[Y_i^2 Y_j^2]^2 <= E[Y_i^4] E[Y_j^4]). Its RMS is its mean within the "
               "factor |k|: nonnegative terms cannot cancel, so no sign premise and no independence is needed."),
    terms=(),
    lean_identity=PROBABILITY + """
  (n : ℕ) (k : ℝ) (Y : Fin n → Ω → ℝ),
  ∀ (hr_memlp_four : ∀ j, MemLp (Y j) 4 volume),
  ∀ (hp_bounded_kurtosis_of_squared_entries : ∀ j, ∫ ω, (Y j ω) ^ 4 ≤ k ^ 2 * (∫ ω, (Y j ω) ^ 2) ^ 2),
  (∀ ω, 0 ≤ ∑ j, (Y j ω) ^ 2) ∧
  ∫ ω, ∑ j, (Y j ω) ^ 2 = ∑ j, ∫ ω, (Y j ω) ^ 2 ∧
  (∫ ω, ∑ j, (Y j ω) ^ 2) ^ 2 ≤ ∫ ω, (∑ j, (Y j ω) ^ 2) ^ 2 ∧
  ∫ ω, (∑ j, (Y j ω) ^ 2) ^ 2 ≤ k ^ 2 * (∑ j, ∫ ω, (Y j ω) ^ 2) ^ 2
""",
    rests=(SQUARE_KURTOSIS,),
)

CLAIMS = (SUM_OF_MEAN_PLUS_NOISE, EQUICORRELATED_SUM, CENTRED_MEAN_SQUARE, SUM_OF_SQUARES)

# further Lean theorems (e.g. bridge lemmas about this area's ops) whose axioms the tests check: the Gram library
# (`Proofs/Gram.lean`: the second-moment expansion and its entry rules, used by every second-moment claim), the
# weighted second moment of fixed coefficients, and the independent case of `sum_of_mean_plus_noise` (the round-1
# statement, now a corollary); the equicorrelated (unit second moments, one common correlation) case of
# `equicorrelated_sum`; Cauchy-Schwarz for integrals, squared (`sum_of_squares`)
EXTRA_THEOREMS: tuple[str, ...] = ("Ops.sumFin_eq_sum", "Gram.pairInt_of_memLp", "Gram.entry_indep",
                                   "Gram.entry_indep_sq", "Gram.entry_orth_of_indep_centred", "Gram.indepFun_pair",
                                   "Gram.entry_vec_indep", "Gram.pairInt_vec_indep", "Gram.expand", "Gram.expand_sum",
                                   "Gram.expand_orth", "Gram.expand_ge_diag", "Gram.expand_rows", "Gram.expand_affine",
                                   "Gram.expand_affine_orth", "Gram.expand_mean_noise", "Gram.mean_noise_moment",
                                   "uncorrelated_of_iIndepFun", "second_moment_weighted_uncorr",
                                   "sum_of_mean_plus_noise_independent", "equicorrelated_sum_uniform",
                                   "integral_mul_sq_le")

# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())
