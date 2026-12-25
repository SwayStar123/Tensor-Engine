/- Steady-state EMA pairing (claim `momentum_steady_state_pairing`): for wide-sense stationary gradients in a real
   inner product space, the EMA of the whole past pairs positively with the current gradient. -/
import Mathlib.Analysis.InnerProductSpace.Continuous
import Mathlib.Analysis.InnerProductSpace.LinearMap
import Mathlib.MeasureTheory.Function.L2Space
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Topology.Algebra.InfiniteSum.NatInt

namespace TensorEngine.Pairing

open Filter Topology Finset

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- The steady-state EMA `m_t = (1 - b) Σ_k b^k G_(t-k)` of gradients with autocovariance `c`. -/
theorem ema_steady_state (b : ℝ) (c : ℕ → ℝ) (G m : ℤ → E) (hb0 : 0 ≤ b) (hb1 : b < 1)
    (hst : ∀ t s : ℤ, inner ℝ (G t) (G s) = c (t - s).natAbs)
    (hm : ∀ t : ℤ, HasSum (fun k : ℕ => ((1 - b) * b ^ k) • G (t - k)) (m t)) (t : ℤ) :
    inner ℝ (G t) (m t) = (1 - b) * ∑' k, b ^ k * c k ∧
    ‖m t‖ ^ 2 = (1 - b) / (1 + b) * (2 * ∑' k, b ^ k * c k - c 0) ∧
    c 0 / (1 + b) ≤ ∑' k, b ^ k * c k ∧ ∑' k, b ^ k * c k ≤ c 0 / (1 - b) ∧
    Real.sqrt (1 - b ^ 2) * (‖G t‖ * ‖m t‖) ≤ inner ℝ (G t) (m t) ∧
    inner ℝ (G t) (m t) ≤ ‖G t‖ * ‖m t‖ := by
  have h1b : 0 < 1 - b := by linarith
  have h1b' : 0 < 1 + b := by linarith
  set A := ∑' k, b ^ k * c k with hA
  set C := ∑' k, b ^ k * c (k + 1) with hC
  -- the pairing of a gradient with a buffer, termwise
  have hpair : ∀ u s : ℤ, HasSum (fun k : ℕ => (1 - b) * (b ^ k * c (u - (s - k)).natAbs)) (inner ℝ (G u) (m s)) := by
    intro u s
    have h := (hm s).mapL (innerSL ℝ (G u))
    simpa [Function.comp_def, inner_smul_right, hst, mul_assoc] using h
  have hsame : HasSum (fun k : ℕ => (1 - b) * (b ^ k * c k)) (inner ℝ (G t) (m t)) := by
    have h := hpair t t
    simpa using h
  have hnext : HasSum (fun k : ℕ => (1 - b) * (b ^ k * c (k + 1))) (inner ℝ (G (t + 1)) (m t)) := by
    have h := hpair (t + 1) t
    have e : ∀ k : ℕ, (t + 1 - (t - (k : ℤ))).natAbs = k + 1 := fun k => by omega
    simpa only [e] using h
  have hsumA : Summable (fun k : ℕ => b ^ k * c k) := (summable_mul_left_iff h1b.ne').mp hsame.summable
  have hGm : inner ℝ (G t) (m t) = (1 - b) * A := by rw [← hsame.tsum_eq, tsum_mul_left]
  have hGm' : inner ℝ (G (t + 1)) (m t) = (1 - b) * C := by rw [← hnext.tsum_eq, tsum_mul_left]
  have hAC : A = c 0 + b * C := by
    rw [hA, hsumA.tsum_eq_zero_add, hC, ← tsum_mul_left]
    simp only [pow_zero, one_mul, add_right_inj]
    exact tsum_congr fun k => by ring
  -- the recursion m_(t+1) = (1 - b) G_(t+1) + b m_t
  have hrec : m (t + 1) = (1 - b) • G (t + 1) + b • m t := by
    have h := (hasSum_nat_add_iff' 1).mpr (hm (t + 1))
    have h' : HasSum (fun k : ℕ => ((1 - b) * b ^ (k + 1)) • G (t + 1 - ((k + 1 : ℕ) : ℤ))) (b • m t) := by
      convert (hm t).const_smul b using 2 with k
      rw [smul_smul, show t + 1 - ((k + 1 : ℕ) : ℤ) = t - k by push_cast; ring]
      congr 1
      ring
    have h'' := h.unique h'
    simp only [sum_range_one, pow_zero, mul_one, Nat.cast_zero, sub_zero] at h''
    rw [← h'', add_sub_cancel]
  -- the buffer's norm does not depend on t
  have hstat : ‖m (t + 1)‖ ^ 2 = ‖m t‖ ^ 2 := by
    have hpart : ∀ (u : ℤ) (N : ℕ), inner ℝ (∑ k ∈ range N, ((1 - b) * b ^ k) • G (u - k))
        (∑ l ∈ range N, ((1 - b) * b ^ l) • G (u - l))
        = ∑ k ∈ range N, ∑ l ∈ range N, ((1 - b) * b ^ k) * (((1 - b) * b ^ l) * c ((k : ℤ) - l).natAbs) := by
      intro u N
      simp only [sum_inner, inner_sum, inner_smul_left, inner_smul_right, hst, conj_trivial]
      refine sum_congr rfl fun k _ => ?_
      rw [mul_sum]
      refine sum_congr rfl fun l _ => ?_
      rw [show u - (l : ℤ) - (u - k) = k - l by ring]
    have hlim : ∀ u : ℤ, Tendsto (fun N : ℕ => ∑ k ∈ range N, ∑ l ∈ range N,
        ((1 - b) * b ^ k) * (((1 - b) * b ^ l) * c ((k : ℤ) - l).natAbs)) atTop (𝓝 (inner ℝ (m u) (m u))) := by
      intro u
      have h := (hm u).tendsto_sum_nat
      have h2 := Filter.Tendsto.inner (𝕜 := ℝ) h h
      simpa only [hpart] using h2
    rw [← real_inner_self_eq_norm_sq, ← real_inner_self_eq_norm_sq]
    exact tendsto_nhds_unique (hlim (t + 1)) (hlim t)
  have hc0 : ‖G (t + 1)‖ ^ 2 = c 0 := by
    rw [← real_inner_self_eq_norm_sq, hst]; simp
  have hc0' : ‖G t‖ ^ 2 = c 0 := by
    rw [← real_inner_self_eq_norm_sq, hst]; simp
  have hQ : ‖m t‖ ^ 2 = (1 - b) / (1 + b) * (2 * A - c 0) := by
    have h := hstat
    rw [hrec, norm_add_sq_real, norm_smul, norm_smul, inner_smul_left, inner_smul_right, mul_pow, mul_pow, hc0, hGm',
      Real.norm_eq_abs, Real.norm_eq_abs, sq_abs, sq_abs] at h
    simp only [conj_trivial] at h
    field_simp
    rw [hAC]
    nlinarith [h]
  have hcs : inner ℝ (G t) (m t) ^ 2 ≤ ‖G t‖ ^ 2 * ‖m t‖ ^ 2 := by
    have := abs_real_inner_le_norm (G t) (m t)
    calc inner ℝ (G t) (m t) ^ 2 = |inner ℝ (G t) (m t)| ^ 2 := (sq_abs _).symm
      _ ≤ (‖G t‖ * ‖m t‖) ^ 2 := by gcongr
      _ = _ := by ring
  have hc0nn : 0 ≤ c 0 := hc0' ▸ sq_nonneg _
  -- Cauchy-Schwarz reads ((1 + b) A - c 0) ((1 - b) A - c 0) ≤ 0
  have hprod : ((1 + b) * A - c 0) * ((1 - b) * A - c 0) ≤ 0 := by
    rw [hGm, hc0', hQ] at hcs
    have h2 : (1 - b) ^ 2 * A ^ 2 * (1 + b) ≤ c 0 * ((1 - b) * (2 * A - c 0)) := by
      have := mul_le_mul_of_nonneg_right hcs h1b'.le
      calc (1 - b) ^ 2 * A ^ 2 * (1 + b) = ((1 - b) * A) ^ 2 * (1 + b) := by ring
        _ ≤ c 0 * ((1 - b) / (1 + b) * (2 * A - c 0)) * (1 + b) := this
        _ = _ := by field_simp
    nlinarith [h2, h1b]
  have hAnn : 0 ≤ A := by
    by_contra hneg
    rw [not_le] at hneg
    nlinarith [mul_pos_of_neg_of_neg (show (1 + b) * A - c 0 < 0 by nlinarith) (show (1 - b) * A - c 0 < 0 by nlinarith)]
  have hlo : c 0 / (1 + b) ≤ A := by
    rw [div_le_iff₀ h1b']
    by_contra hneg
    rw [not_le] at hneg
    have h3 : (1 - b) * A - c 0 < 0 := by nlinarith
    nlinarith [mul_pos_of_neg_of_neg (show (1 + b) * A - c 0 < 0 by linarith) h3]
  have hhi : A ≤ c 0 / (1 - b) := by
    rw [le_div_iff₀ h1b]
    by_contra hneg
    rw [not_le] at hneg
    have h3 : 0 < (1 + b) * A - c 0 := by nlinarith
    nlinarith [mul_pos h3 (show 0 < A * (1 - b) - c 0 by linarith)]
  refine ⟨hGm, hQ, hlo, hhi, ?_, real_inner_le_norm _ _⟩
  have hnn : 0 ≤ inner ℝ (G t) (m t) := hGm ▸ mul_nonneg h1b.le hAnn
  have hb2 : 0 ≤ 1 - b ^ 2 := by nlinarith
  have hsq : (Real.sqrt (1 - b ^ 2) * (‖G t‖ * ‖m t‖)) ^ 2 ≤ inner ℝ (G t) (m t) ^ 2 := by
    rw [mul_pow, Real.sq_sqrt hb2, mul_pow, hc0', hQ, hGm]
    have : (1 - b ^ 2) * (c 0 * ((1 - b) / (1 + b) * (2 * A - c 0))) = (1 - b) ^ 2 * (c 0 * (2 * A - c 0)) := by
      field_simp
      ring
    rw [this]
    nlinarith [sq_nonneg (A - c 0), sq_nonneg (1 - b)]
  exact le_trans (le_abs_self _) (abs_le_of_sq_le_sq hsq hnn)

open MeasureTheory in
/-- `ema_steady_state` for random vectors: the inner product of L² is the expectation of the pointwise one. -/
theorem ema_steady_state_L2 {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (d : ℕ) (b : ℝ) (c : ℕ → ℝ)
    (G m : ℤ → Lp (EuclideanSpace ℝ (Fin d)) 2 μ) (hb0 : 0 ≤ b) (hb1 : b < 1)
    (hst : ∀ t s : ℤ, ∫ ω, inner ℝ (G t ω) (G s ω) ∂μ = c (t - s).natAbs)
    (hm : ∀ t : ℤ, HasSum (fun k : ℕ => ((1 - b) * b ^ k) • G (t - k)) (m t)) (t : ℤ) :
    ∫ ω, inner ℝ (G t ω) (m t ω) ∂μ = (1 - b) * ∑' k, b ^ k * c k ∧
    ∫ ω, ‖m t ω‖ ^ 2 ∂μ = (1 - b) / (1 + b) * (2 * ∑' k, b ^ k * c k - c 0) ∧
    Real.sqrt (1 - b ^ 2) * (Real.sqrt (∫ ω, ‖G t ω‖ ^ 2 ∂μ) * Real.sqrt (∫ ω, ‖m t ω‖ ^ 2 ∂μ))
      ≤ ∫ ω, inner ℝ (G t ω) (m t ω) ∂μ := by
  have hnorm : ∀ f : Lp (EuclideanSpace ℝ (Fin d)) 2 μ, ∫ ω, ‖f ω‖ ^ 2 ∂μ = ‖f‖ ^ 2 := by
    intro f
    rw [← real_inner_self_eq_norm_sq, L2.inner_def]
    exact integral_congr_ae (Eventually.of_forall fun ω => (real_inner_self_eq_norm_sq _).symm)
  obtain ⟨h1, h2, -, -, h5, -⟩ :=
    ema_steady_state b c G m hb0 hb1 (fun t s => by rw [L2.inner_def]; exact hst t s) hm t
  rw [L2.inner_def] at h1 h5
  refine ⟨h1, by rw [hnorm, h2], ?_⟩
  rwa [hnorm, hnorm, Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq (norm_nonneg _)]

private lemma neg_one_zpow_inv (n : ℤ) : ((-1 : ℝ) ^ n)⁻¹ = (-1) ^ n := by
  rcases Int.even_or_odd n with h | h
  · simp [h.neg_one_zpow]
  · simp [h.neg_one_zpow]

private lemma neg_one_pow_natAbs (n : ℤ) : (-1 : ℝ) ^ n.natAbs = (-1) ^ n := by
  rcases Int.even_or_odd n with h | h
  · rw [h.neg_one_zpow, (Int.natAbs_even.mpr h).neg_one_pow]
  · rw [h.neg_one_zpow, (Int.natAbs_odd.mpr h).neg_one_pow]

/-- Non-vacuity, on an oscillating history: alternating gradients `G_t = (-1)^t` are stationary with `c k = (-1)^k`,
their steady-state EMA is `(1 - b)/(1 + b) G_t`, and `Σ_k b^k c_k = 1/(1 + b)` attains the lower bound. -/
theorem ema_steady_state_alternating (b : ℝ) (hb0 : 0 ≤ b) (hb1 : b < 1) :
    ∃ (c : ℕ → ℝ) (G m : ℤ → ℝ),
      (∀ t s : ℤ, inner ℝ (G t) (G s) = c (t - s).natAbs) ∧
      (∀ t : ℤ, HasSum (fun k : ℕ => ((1 - b) * b ^ k) • G (t - k)) (m t)) ∧
      G 1 = -G 0 ∧ c 0 = 1 ∧ ∑' k, b ^ k * c k = 1 / (1 + b) := by
  have habs : |(-b)| < 1 := by rw [abs_neg, abs_of_nonneg hb0]; exact hb1
  have hgeo := hasSum_geometric_of_abs_lt_one habs
  refine ⟨fun k => (-1) ^ k, fun t => (-1) ^ t, fun t => (1 - b) / (1 + b) * (-1) ^ t, ?_, ?_, by simp, by simp, ?_⟩
  · intro t s
    simp only [RCLike.inner_apply, conj_trivial, neg_one_pow_natAbs]
    rw [zpow_sub₀ (by norm_num), div_eq_mul_inv, neg_one_zpow_inv, mul_comm]
  · intro t
    have hterm : ∀ k : ℕ, ((1 - b) * b ^ k) • ((-1 : ℝ) ^ (t - (k : ℤ))) = (1 - b) * (-1) ^ t * (-b) ^ k := by
      intro k
      rw [smul_eq_mul, zpow_sub₀ (by norm_num : (-1 : ℝ) ≠ 0), div_eq_mul_inv, neg_one_zpow_inv, zpow_natCast,
        neg_pow b k]
      ring
    have hval : (1 - b) / (1 + b) * (-1 : ℝ) ^ t = (1 - b) * (-1) ^ t * (1 - -b)⁻¹ := by
      rw [sub_neg_eq_add]
      ring
    simp only [hterm, hval]
    exact hgeo.mul_left _
  · have : ∀ k : ℕ, b ^ k * (-1 : ℝ) ^ k = (-b) ^ k := fun k => by rw [neg_pow b k]; ring
    simp only [this]
    rw [tsum_geometric_of_abs_lt_one habs, sub_neg_eq_add, one_div]

end TensorEngine.Pairing
