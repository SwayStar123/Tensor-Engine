/- The three branches of the algorithm against the true erf, and their assembly:
     0 ≤ t < 1      |erfPos t − erf t| ≤ 1e-40     (`Series.erfPos_small`)
     1 ≤ t < 6      |erfPos t − erf t| ≤ 1e-18     (`erfPos_mid`: Laplace's representation 1 − erf t = e^{−t²}/(√π K),
                                                    K = t + ρ_0, against the loop value V; |K − V| ≤ 1e-18 by `Chain.cf_error`
                                                    and `Numeric.cf_const_bound`; e^{−t²} ≤ 1, √π ≥ 1, K, V ≥ 1)
     t ≥ 6          |1 − erf t| ≤ 1/(24·10^15)     (`erfPos_large`: e^{−t²}/(√π t) ≤ e^{−36}/6, e^{36} ≥ 4·10^15)
   and `realErf_sub_erf`: |realErf x − erf x| ≤ 1/(2·10^16) for every real x (erf odd). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.ErfBridge.Erfc
import TensorEngine.Proofs.ErfBridge.Numeric
import TensorEngine.Proofs.ErfBridge.Series

open MeasureTheory ProbabilityTheory

namespace TensorEngine.ErfBridge

open TensorEngine.Ops Gelu

/-- The loop value is positive and at least t (t > 0, depth ≥ 1). -/
lemma cfSt_ge {t : ℝ} (ht : 0 < t) (N : ℕ) (hN : 1 ≤ N) : t ≤ cfSt t N N := by
  obtain ⟨M, rfl⟩ : ∃ M, N = M + 1 := ⟨N - 1, by omega⟩
  rw [cfSt, cfFrom_succ, cfStep_real]
  have h : 0 < cfFrom t (M + 1) t M := by
    rw [cfFrom_eq ht ht]
    exact div_pos (Dq_pos ht ht _ M).2 (Dq_pos ht ht _ M).1
  have := cc_nonneg (M + 1) M
  have : 0 ≤ cc (M + 1) M / cfFrom t (M + 1) t M := div_nonneg this h.le
  linarith

/-- The loop's value against t + ρ_0 (the exact continued fraction), t ≥ 1. -/
theorem cf_final {t : ℝ} (h1 : 1 ≤ t) : |(t + rho t 0) - cfLoop t| ≤ 1 / 10 ^ 18 := by
  rw [cfLoop_eq]
  exact (cf_error h1 300).trans cf_const_bound

/-- Branch 2: 1 ≤ t < 6. -/
theorem erfPos_mid (t : ℝ) (h1 : 1 ≤ t) (h6 : t < 6) :
    |(erfPos t : ℝ) - ScalarErf.erf t| ≤ 1 / 10 ^ 18 := by
  have ht0 : 0 < t := by linarith
  have hlt1 : ¬ (t < 1) := by linarith
  have hlt6 : t < Scalar.ofNat 6 := by simpa using h6
  have hdef : (erfPos t : ℝ) = 1 - Real.exp (-(t * t)) / Real.sqrt Real.pi / cfSt t 300 300 := by
    rw [erfPos]
    simp only [hlt1, hlt6, ↓reduceIte]
    rw [cfLoop_eq]
    simp
  set V := cfSt t 300 300 with hV
  set K := t + rho t 0 with hK
  have hVt : t ≤ V := cfSt_ge ht0 300 (by norm_num)
  have hKt : t ≤ K := by have := rho_pos t ht0.le 0; linarith
  have herf := one_sub_erf_eq t ht0.le
  have hcf := cf_error h1 300
  have hconst := cf_const_bound
  have hVK : |K - V| ≤ 1 / 10 ^ 18 := by
    have : |K - V| ≤ (((300 : ℕ) : ℝ) + 1) / 2 * (∏ i ∈ Finset.range 300, cc 300 i) / (Eseq 1 300 300) ^ 2 := hcf
    exact this.trans hconst
  have hp : 1 ≤ Real.sqrt Real.pi := by
    rw [Real.one_le_sqrt]; linarith [Real.pi_gt_three]
  have hpp : 0 < Real.sqrt Real.pi := by linarith
  set e := Real.exp (-t ^ 2) with he
  have he0 : 0 < e := Real.exp_pos _
  have he1 : e ≤ 1 := by rw [he]; apply Real.exp_le_one_iff.mpr; nlinarith
  have hee : Real.exp (-(t * t)) = e := by rw [he]; congr 1; ring
  rw [hdef, hee]
  have hK0 : 0 < K := by linarith
  have hV0 : 0 < V := by linarith
  have key : 1 - e / Real.sqrt Real.pi / V - ScalarErf.erf t
      = e / Real.sqrt Real.pi * ((V - K) / (K * V)) := by
    have : (ScalarErf.erf t : ℝ) = 1 - e / (Real.sqrt Real.pi * K) := by rw [← herf]; ring
    rw [this]
    have hKn := hK0.ne'
    have hVn := hV0.ne'
    have hpn := hpp.ne'
    field_simp
    ring
  rw [key, abs_mul, abs_of_pos (by positivity : 0 < e / Real.sqrt Real.pi), abs_div,
    abs_of_pos (mul_pos hK0 hV0), abs_sub_comm]
  have hK1 : 1 ≤ K := le_trans h1 hKt
  have hV1 : 1 ≤ V := le_trans h1 hVt
  have hKV : 1 ≤ K * V := by nlinarith [mul_nonneg (sub_nonneg.2 hK1) (sub_nonneg.2 hV1)]
  have hfrac : |K - V| / (K * V) ≤ 1 / 10 ^ 18 := by
    rw [div_le_iff₀ (mul_pos hK0 hV0)]
    calc |K - V| ≤ 1 / 10 ^ 18 := hVK
      _ = 1 / 10 ^ 18 * 1 := by ring
      _ ≤ 1 / 10 ^ 18 * (K * V) := by apply mul_le_mul_of_nonneg_left hKV (by norm_num)
  have hep : e / Real.sqrt Real.pi ≤ 1 := by
    rw [div_le_one hpp]; linarith
  calc e / Real.sqrt Real.pi * (|K - V| / (K * V)) ≤ 1 * (1 / 10 ^ 18) :=
        mul_le_mul hep hfrac (div_nonneg (abs_nonneg _) (mul_pos hK0 hV0).le) (by norm_num)
    _ = 1 / 10 ^ 18 := by ring

/-- e^{36} ≥ 4 · 10^15. -/
lemma exp_36_ge : (4 : ℝ) * 10 ^ 15 ≤ Real.exp 36 := by
  have h := Real.exp_one_gt_d9
  have e36 : Real.exp 36 = Real.exp 1 ^ 36 := by
    rw [← Real.exp_nat_mul]; norm_num
  rw [e36]
  have : (2.7182818283 : ℝ) ^ 36 ≤ Real.exp 1 ^ 36 := pow_le_pow_left₀ (by norm_num) h.le 36
  refine le_trans ?_ this
  norm_num

/-- 1 − erf t ≤ e^{−t²}/(√π t) for t > 0 (and 0 ≤ 1 − erf t). -/
lemma one_sub_erf_bounds (t : ℝ) (ht : 0 < t) :
    0 ≤ 1 - (ScalarErf.erf t : ℝ) ∧ 1 - (ScalarErf.erf t : ℝ) ≤ Real.exp (-t ^ 2) / (Real.sqrt Real.pi * t) := by
  rw [one_sub_erf_eq t ht.le]
  have hr := rho_pos t ht.le 0
  have hp : 0 < Real.sqrt Real.pi := Real.sqrt_pos.mpr Real.pi_pos
  refine ⟨div_nonneg (Real.exp_pos _).le (mul_nonneg hp.le (by linarith)), ?_⟩
  apply div_le_div_of_nonneg_left (Real.exp_pos _).le (by positivity)
  exact mul_le_mul_of_nonneg_left (by linarith) hp.le

/-- Branch 3's value: erfPos t = 1 for t ≥ 6. -/
theorem erfPos_eq_one (t : ℝ) (h6 : 6 ≤ t) : (erfPos t : ℝ) = 1 := by
  have hlt1 : ¬ (t < 1) := by linarith
  have hlt6 : ¬ (t < Scalar.ofNat 6) := by simpa using h6
  rw [erfPos]
  simp only [hlt1, hlt6, ↓reduceIte]

/-- Branch 3: t ≥ 6. -/
theorem erfPos_large (t : ℝ) (h6 : 6 ≤ t) :
    |(erfPos t : ℝ) - ScalarErf.erf t| ≤ 1 / (2 * 10 ^ 16) := by
  have ht0 : 0 < t := by linarith
  have hlt1 : ¬ (t < 1) := by linarith
  have hlt6 : ¬ (t < Scalar.ofNat 6) := by simpa using h6
  have hdef : (erfPos t : ℝ) = 1 := by
    rw [erfPos]
    simp only [hlt1, hlt6, ↓reduceIte]
  rw [hdef]
  obtain ⟨hl, hu⟩ := one_sub_erf_bounds t ht0
  rw [abs_of_nonneg (by linarith : 0 ≤ 1 - (ScalarErf.erf t : ℝ))]
  refine hu.trans ?_
  have hp : 1 ≤ Real.sqrt Real.pi := by
    rw [Real.one_le_sqrt]; linarith [Real.pi_gt_three]
  have hE : Real.exp (-t ^ 2) ≤ Real.exp (-36) := Real.exp_le_exp.mpr (by nlinarith)
  have h36 : Real.exp (-36) ≤ 1 / (4 * 10 ^ 15) := by
    rw [Real.exp_neg, inv_eq_one_div]
    exact one_div_le_one_div_of_le (by positivity) exp_36_ge
  have hd : 6 ≤ Real.sqrt Real.pi * t := by nlinarith
  calc Real.exp (-t ^ 2) / (Real.sqrt Real.pi * t) ≤ (1 / (4 * 10 ^ 15)) / 6 := by
        apply div_le_div₀ (by positivity) (hE.trans h36) (by norm_num) hd
    _ ≤ 1 / (2 * 10 ^ 16) := by norm_num

/-- erf is odd. -/
theorem erf_neg (x : ℝ) : (ScalarErf.erf (-x) : ℝ) = -(ScalarErf.erf x : ℝ) := by
  have h : ∀ y : ℝ, (ScalarErf.erf y : ℝ) = 2 * normCdf (Real.sqrt 2 * y) - 1 := fun _ => rfl
  rw [h, h, mul_neg, normCdf_neg]
  ring

/-- Branches combined: for every t ≥ 0, |erfPos t − erf t| ≤ 1/(2·10^16), and ≤ 1e-18 for t < 6. -/
theorem erfPos_sub_erf (t : ℝ) (ht : 0 ≤ t) :
    |(erfPos t : ℝ) - ScalarErf.erf t| ≤ 1 / (2 * 10 ^ 16) ∧
      (t < 6 → |(erfPos t : ℝ) - ScalarErf.erf t| ≤ 1 / 10 ^ 18) := by
  by_cases h1 : t < 1
  · have := erfPos_small t ht h1
    have h18 : (1 : ℝ) / 10 ^ 40 ≤ 1 / 10 ^ 18 := by norm_num
    exact ⟨this.trans (by norm_num), fun _ => this.trans h18⟩
  · by_cases h6 : t < 6
    · have := erfPos_mid t (not_lt.mp h1) h6
      exact ⟨this.trans (by norm_num), fun _ => this⟩
    · exact ⟨erfPos_large t (not_lt.mp h6), fun h => absurd h h6⟩

/-- **The algorithm over ℝ against the true erf**: |realErf x − erf x| ≤ 1/(2·10^16) for every real x, and
    ≤ 1/10^18 for |x| < 6. -/
theorem realErf_sub_erf (x : ℝ) :
    |realErf x - (ScalarErf.erf x : ℝ)| ≤ 1 / (2 * 10 ^ 16) ∧
      (|x| < 6 → |realErf x - (ScalarErf.erf x : ℝ)| ≤ 1 / 10 ^ 18) := by
  have hx := erfPos_sub_erf |x| (abs_nonneg x)
  by_cases hneg : x < 0
  · have e1 : realErf x = -(erfPos |x|) := by
      rw [realErf]
      simp only [hneg, ↓reduceIte]
    have e2 : (ScalarErf.erf x : ℝ) = -(ScalarErf.erf |x| : ℝ) := by
      rw [abs_of_neg hneg, erf_neg]; ring
    have : realErf x - (ScalarErf.erf x : ℝ) = -((erfPos |x| : ℝ) - ScalarErf.erf |x|) := by
      rw [e1, e2]; ring
    rw [this, abs_neg]
    exact hx
  · have e1 : realErf x = erfPos |x| := by
      rw [realErf]
      simp only [hneg, ↓reduceIte]
    have e2 : |x| = x := abs_of_nonneg (not_lt.mp hneg)
    rw [e1]
    rw [e2] at hx ⊢
    exact hx

end TensorEngine.ErfBridge
