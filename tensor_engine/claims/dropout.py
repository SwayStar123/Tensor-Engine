"""Dropout: inverted-dropout moments and the engine's *noise channel*.

Inverted dropout is y_i = m_i x_i / q with keep probability q = 1 - p in (0, 1] and masks m_i in {0, 1},
P(m_i = 1) = q, drawn fresh at every step, independent of x (and of every weight). Write r^2 = p / q =
(1 - q) / q (the noise ratio r): y = x (1 + r xi) with xi = (m / q - 1) / r of mean 0 and variance 1.

The noise nu_i = y_i - x_i is mean zero given x, pairwise uncorrelated across coordinates, of second moment
r^2 E[x_i^2]. Because the mask is independent of everything else, nu adds *incoherently* through any
contraction, including a contraction aligned with the signal (where sum_i w_i x_i would be a law of large
numbers sum, ~ n): this is `dropout_noise_sum`, the reason fresh-per-step noise needs no alignment
assumption.

Lean: statements generated into `formal/TensorEngine/Generated/Dropout.lean`, proofs in
`formal/TensorEngine/Proofs/Dropout.lean`; self-contained Mathlib statements, no `Ops.*` (there is no dropout
op in the Lean model)."""
from __future__ import annotations

from .core import Bounds, F, Claim, PROBABILITY, claim_exports
from ..assumptions import MASK_INDEPENDENCE, MASK_INDEPENDENT_GRADIENT

AREA = "Dropout"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.Moments.Basic",)
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

# the hypotheses every statement below shares: masks are {0, 1}-valued with mean q (so E[m_i^2] = q too)
_MASKS = """
  ∀ (hf_dropout_keep_probability : 0 < q), ∀ (hd_probability_range : (q ≤ 1)),
  ∀ (hr_measurable_coordinates : ∀ i, Measurable (m i)), ∀ (hr_measurable_coordinates : ∀ i, Measurable (x i)),
  ∀ (hr_memlp_two : ∀ i, MemLp (x i) 2 volume),
  ∀ (hd_bernoulli_mask : ∀ i ω, m i ω = 0 ∨ m i ω = 1),
  ∀ (hd_bernoulli_mask : ∀ i, ∫ ω, m i ω = q),"""

DROPOUT_FORWARD = Claim(
    name="dropout_forward",
    bounds=Bounds.EXACT,
    used_by=("the dropout primitive's forward (y = m x / q) and backward (the input gradient is m g / q: the same "
             "map applied to the gradient, so the same identity with g in place of x)"),
    statement=("Inverted dropout y = m x / q, mask m in {0, 1} with P(m = 1) = q in (0, 1], m independent of x, "
               "x in L^2. Exactly: E[y] = E[x] (unbiased) and E[y^2] = E[x^2] / q = (1 + r^2) E[x^2] with "
               "r^2 = (1 - q) / q (m^2 = m, E[m] = q, and E[m x^2] = q E[x^2] by independence). The backward of "
               "the op is the same map: the gradient w.r.t. the input is m g / q, so the identity with g for x "
               "covers the backward pass only under an assumption: in a real backward pass g = dL/dy depends on "
               "the mask through the downstream computation, so independence of m and g is approximate (stated by "
               "the dropout primitive, `assumptions.MASK_INDEPENDENT_GRADIENT`). Exponent reading with "
               "x = N^x and r = N^ratio: the output's scale is max(x, x + ratio): the noise adds a factor "
               "1 + r^2 to the second moment, "
               "which matters exactly when ratio >= 0 (a fixed keep probability has ratio = 0 and changes only "
               "a constant)."),
    terms=((("x", F(1)),), (("x", F(1)), ("ratio", F(1)))),
    counts=(),                          # ratio r^2 = (1 - q) / q is not a count
    terms_kind="identity",
    lean_identity=PROBABILITY + """
  (q : ℝ) (m x : Ω → ℝ),
  ∀ (hf_dropout_keep_probability : 0 < q), ∀ (hd_probability_range : q ≤ 1),
  ∀ (hr_measurable_coordinates : Measurable m), ∀ (hr_measurable_coordinates : Measurable x),
  ∀ (hr_memlp_two : MemLp x 2 volume),
  ∀ (hd_bernoulli_mask : ∀ ω, m ω = 0 ∨ m ω = 1),
  ∀ (hd_bernoulli_mask : ∫ ω, m ω = q),
  ∀ (hp_fresh_masks : IndepFun m x volume),
  ∫ ω, m ω * x ω / q = ∫ ω, x ω ∧
  ∫ ω, (m ω * x ω / q) ^ 2 = (1 + (1 - q) / q) * ∫ ω, (x ω) ^ 2 ∧
  ∫ ω, (m ω * x ω / q) ^ 2 = (∫ ω, (x ω) ^ 2) / q
""",
    lean_scaling="""
∀ (N ξ ρ : ℝ), 0 < N →
  (N ^ ξ) ^ 2 * (1 + (N ^ ρ) ^ 2)
    = (N ^ ({c0_x} * ξ)) ^ 2 + (N ^ ({c1_x} * ξ + {c1_ratio} * ρ)) ^ 2
""",
    rests=(MASK_INDEPENDENCE, MASK_INDEPENDENT_GRADIENT),
)

DROPOUT_NOISE = Claim(
    name="dropout_noise",
    bounds=Bounds.EXACT,
    used_by=("the dropout primitive's noise channel (the noise nu = y - x it injects: mean zero given the input, "
             "uncorrelated across coordinates, second moment r^2 E[x^2])"),
    statement=("The dropout noise nu_i = y_i - x_i = (m_i / q - 1) x_i of inverted dropout (masks m_i in {0, 1}, "
               "P(m_i = 1) = q, the mask vector (m_i)_i independent of the input vector (x_i)_i, the masks "
               "pairwise independent, x_i in L^2): (1) E[nu_i f(x)] = 0 for every bounded measurable f of the "
               "input vector (nu is mean zero given x: the mask has no preference for any input), and in "
               "particular E[nu_i x_j] = 0 for all i, j (also unbounded x_j in L^2); (2) E[nu_i nu_j] = 0 for "
               "i != j (the masks' centred values (m_i / q - 1) are pairwise uncorrelated: E[m_i m_j] = q^2 by "
               "pairwise independence, so E[(m_i / q - 1)(m_j / q - 1)] = 0, and x_i x_j is integrable with the "
               "mask part factored off by the vector independence); (3) E[nu_i^2] = r^2 E[x_i^2] with r^2 = "
               "(1 - q) / q. The input's own correlation structure across coordinates is not needed. Exponent "
               "reading with x = N^x, r = N^ratio: the noise's scale is x + ratio."),
    terms=((("x", F(1)), ("ratio", F(1))),),
    lean_identity=PROBABILITY + """
  (n : ℕ) (q : ℝ) (m x : Fin n → Ω → ℝ),""" + _MASKS + """
  ∀ (hp_fresh_masks : ∀ i j, i ≠ j → IndepFun (m i) (m j) volume),
  ∀ (hp_fresh_masks : IndepFun (fun ω j => m j ω) (fun ω j => x j ω) volume),
  (∀ i (f : (Fin n → ℝ) → ℝ), ∀ (hd_test_function : Measurable f), ∀ (hd_test_function : (∃ C, ∀ v, |f v| ≤ C)),
    ∫ ω, (m i ω * x i ω / q - x i ω) * f (fun j => x j ω) = 0) ∧
  (∀ i j, ∫ ω, (m i ω * x i ω / q - x i ω) * x j ω = 0) ∧
  (∀ i j, ∀ (hd_distinct_indices : i ≠ j),
    ∫ ω, (m i ω * x i ω / q - x i ω) * (m j ω * x j ω / q - x j ω) = 0) ∧
  (∀ i, ∫ ω, (m i ω * x i ω / q - x i ω) ^ 2 = (1 - q) / q * ∫ ω, (x i ω) ^ 2)
""",
    lean_scaling="""
∀ (N ξ ρ : ℝ), 0 < N →
  (N ^ ρ) ^ 2 * (N ^ ξ) ^ 2 = (N ^ ({c0_x} * ξ + {c0_ratio} * ρ)) ^ 2
""",
    rests=(MASK_INDEPENDENCE,),
)

DROPOUT_NOISE_SUM = Claim(
    name="dropout_noise_sum",
    used_by=("the dropout primitive's noise channel through every contraction (linear, attention, readout): the "
             "mask noise is incoherent (CLT) through a sum even when the weights are aligned with the signal, "
             "so the noise needs no alignment assumption"),
    statement=("The heart of the noise channel: for ANY weights w_i, random, in L^2-compatible integrability "
               "(w_i x_i in L^2), depending arbitrarily on the input x (e.g. w_i = x_i, perfectly aligned with "
               "the signal) but independent of the mask vector (m_i)_i (masks pairwise independent, P(m_i = 1) "
               "= q), the mask noise nu_i = y_i - x_i satisfies, exactly, E[(sum_i w_i nu_i)^2] = r^2 "
               "sum_i E[w_i^2 x_i^2], r^2 = (1 - q) / q. The cross terms vanish because the centred masks "
               "(m_i / q - 1) are pairwise uncorrelated and independent of the integrable products w_i x_i w_j "
               "x_j, whatever their joint law. So the noise adds incoherently (CLT, ~ n) even through a sum that "
               "is aligned with the signal, where the signal part sum_i w_i x_i is a law of large numbers sum "
               "(~ n^2 in square). This is why fresh-per-step noise is independent through every contraction, "
               "including a weight's grown (aligned) part: the mask is new at every step, so it is independent "
               "of everything that produced the weights. Caveat: the weights must be independent of the current "
               "mask, true for weights from earlier steps, not for the same step's gradient or update (which saw "
               "this mask). Exponent reading with n = N^size terms, w_i x_i of scale N^(w + x), r = N^ratio: "
               "size / 2 + w + x + ratio (the square root of n r^2 (w x)^2)."),
    terms=((("size", F(1, 2)), ("w", F(1)), ("x", F(1)), ("ratio", F(1))),),
    lean_identity=PROBABILITY + """
  (n : ℕ) (q : ℝ) (m w x : Fin n → Ω → ℝ),
  ∀ (hf_dropout_keep_probability : 0 < q), ∀ (hd_probability_range : q ≤ 1),
  ∀ (hr_measurable_coordinates : ∀ i, Measurable (m i)), ∀ (hr_measurable_coordinates : ∀ i, Measurable (w i)),
  ∀ (hr_measurable_coordinates : ∀ i, Measurable (x i)),
  ∀ (hr_memlp_two : ∀ i, MemLp (fun ω => w i ω * x i ω) 2 volume),
  ∀ (hd_bernoulli_mask : ∀ i ω, m i ω = 0 ∨ m i ω = 1),
  ∀ (hd_bernoulli_mask : ∀ i, ∫ ω, m i ω = q),
  (∀ i j, i ≠ j → IndepFun (m i) (m j)) →
  IndepFun (fun ω j => m j ω) (fun ω j => (w j ω, x j ω)) →
  ∫ ω, (∑ i, w i ω * (m i ω * x i ω / q - x i ω)) ^ 2
    = (1 - q) / q * ∑ i, ∫ ω, (w i ω * x i ω) ^ 2
""",
    lean_scaling="""
∀ (N k a ξ ρ : ℝ), 0 < N →
  (N ^ ρ) ^ 2 * (N ^ k * ((N ^ a) ^ 2 * (N ^ ξ) ^ 2))
    = (N ^ ({c0_size} * k + {c0_w} * a + {c0_x} * ξ + {c0_ratio} * ρ)) ^ 2
""",
)

DROPOUT_FRESH_PAIR = Claim(
    name="dropout_fresh_pair",
    used_by=("the dropout primitive's coherence bookkeeping: an aligned sum's coherent part survives a fresh mask "
             "with common factor exactly 1; only the self term (the same mask on both factors) is inflated by "
             "1 + r^2"),
    statement=("Two independent inverted-dropout masks m, m' (P = q, masks mutually independent across the 2n "
               "coordinates, jointly independent of the inputs x, x' in L^2) give (1) E[sum_i y_i y'_i] = "
               "E[sum_i x_i x'_i] exactly: the coherent part of an aligned sum survives a fresh mask with "
               "common factor exactly 1, because inverted dropout renormalises (E[m_i / q] = 1); with "
               "non-inverted masks the factor would be q^2. (2) With the SAME mask on both factors, "
               "E[sum_i y_i^2] = (1 + r^2) E[sum_i x_i^2], r^2 = (1 - q) / q: the self term is inflated by "
               "1 + r^2 (the coherent part of a product of the same mask is q / q^2 = 1/q). (3) For "
               "deterministic x = a, x' = b: Var(sum_i y_i y'_i) = sum_i a_i^2 b_i^2 (1 / q^2 - 1): an "
               "incoherent (CLT) fluctuation around the coherent mean, a sum of independent per-coordinate "
               "variances. No exponent reading: the coherent part keeps the inputs' exponent (factor exactly "
               "1), the fluctuation is `dropout_noise_sum` read with the product of the two inputs."),
    terms=(),
    lean_identity=PROBABILITY + """
  (n : ℕ) (q : ℝ) (m m' x x' : Fin n → Ω → ℝ),
  ∀ (hf_dropout_keep_probability : 0 < q), ∀ (hd_probability_range : q ≤ 1),
  ∀ (hr_measurable_coordinates : ∀ i, Measurable (m i)), ∀ (hr_measurable_coordinates : ∀ i, Measurable (m' i)),
  ∀ (hr_measurable_coordinates : ∀ i, Measurable (x i)), ∀ (hr_measurable_coordinates : ∀ i, Measurable (x' i)),
  ∀ (hr_memlp_two : ∀ i, MemLp (x i) 2 volume), ∀ (hr_memlp_two : ∀ i, MemLp (x' i) 2 volume),
  ∀ (hd_bernoulli_mask : ∀ i ω, m i ω = 0 ∨ m i ω = 1), ∀ (hd_bernoulli_mask : ∀ i ω, m' i ω = 0 ∨ m' i ω = 1),
  ∀ (hd_bernoulli_mask : ∀ i, ∫ ω, m i ω = q), ∀ (hd_bernoulli_mask : ∀ i, ∫ ω, m' i ω = q),
  ∀ (hp_fresh_masks : iIndepFun (Sum.elim m m') volume),
  ∀ (hp_fresh_masks : IndepFun (fun ω (p : Fin n ⊕ Fin n) => Sum.elim m m' p ω) (fun ω j => (x j ω, x' j ω)) volume),
  ∫ ω, ∑ i, (m i ω * x i ω / q) * (m' i ω * x' i ω / q) = ∫ ω, ∑ i, x i ω * x' i ω ∧
  ∫ ω, ∑ i, (m i ω * x i ω / q) ^ 2 = (1 + (1 - q) / q) * ∫ ω, ∑ i, (x i ω) ^ 2 ∧
  (∀ a b : Fin n → ℝ,
    ProbabilityTheory.variance (fun ω => ∑ i, (m i ω * a i / q) * (m' i ω * b i / q)) volume
      = ∑ i, (a i) ^ 2 * (b i) ^ 2 * (1 / q ^ 2 - 1))
""",
    rests=(MASK_INDEPENDENCE,),
)

CLAIMS = (DROPOUT_FORWARD, DROPOUT_NOISE, DROPOUT_NOISE_SUM, DROPOUT_FRESH_PAIR)

# further Lean theorems whose axioms the tests check
EXTRA_THEOREMS: tuple[str, ...] = ()

# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())
