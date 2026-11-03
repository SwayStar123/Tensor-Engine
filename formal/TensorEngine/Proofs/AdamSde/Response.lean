/- The second-order response bound for the Adam step under iid N(0, 1) innovations (`claims/adam_sde.py`): pointwise
   in x, the step along x + τ𝟙 obeys the Taylor bound of `AdamSde/Line.lean` with
   |Σ a y| ≤ Λ √(Σ c y²), Λ = √(Σ a²/c) (weighted Cauchy–Schwarz); integrating gives
   |E upd(ξ + (τ + r)𝟙) − E upd(ξ + τ𝟙) − r E D(ξ + τ𝟙)| ≤ (1 + 2Λ) r² / e² for the pathwise derivative D. -/
import TensorEngine.Proofs.AdamSde.Line
import TensorEngine.Proofs.AdamSde.Basic

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.AdamSde

variable {n : ℕ}

/-- Weighted Cauchy–Schwarz: |Σ a y| ≤ √(Σ a²/c) √(Σ c y²) when c ≥ 0 and c_k = 0 forces a_k = 0. -/
lemma abs_sum_le_lambda {n : ℕ} (a c y : Fin n → ℝ) (hc : ∀ k, 0 ≤ c k) (hac : ∀ k, c k = 0 → a k = 0) :
    |∑ k, a k * y k| ≤ Real.sqrt (∑ k, a k ^ 2 / c k) * Real.sqrt (∑ k, c k * y k ^ 2) := by
  have hsplit : ∀ k, a k * y k = (a k / Real.sqrt (c k)) * (Real.sqrt (c k) * y k) := fun k => by
    by_cases h0 : c k = 0
    · simp [hac k h0, h0]
    · have hs : 0 < Real.sqrt (c k) := Real.sqrt_pos.2 (lt_of_le_of_ne (hc k) (Ne.symm h0))
      field_simp
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun k => a k / Real.sqrt (c k))
    (fun k => Real.sqrt (c k) * y k)
  have e1 : ∀ k, (a k / Real.sqrt (c k)) ^ 2 = a k ^ 2 / c k := fun k => by
    rw [div_pow, Real.sq_sqrt (hc k)]
  have e2 : ∀ k, (Real.sqrt (c k) * y k) ^ 2 = c k * y k ^ 2 := fun k => by
    rw [mul_pow, Real.sq_sqrt (hc k)]
  simp only [e1, e2, ← hsplit] at hcs
  rw [← Real.sqrt_mul (Finset.sum_nonneg fun k _ => div_nonneg (sq_nonneg _) (hc k)), ← Real.sqrt_sq_eq_abs]
  exact Real.sqrt_le_sqrt hcs

/-- σ = Σ c x² − (Σ c x)² = Σ c (x − Σ c x)² ≥ 0 for a unit-sum nonnegative row c. -/
lemma sigma_nonneg {c : Fin n → ℝ} (hc0 : ∀ k, 0 ≤ c k) (hc : ∑ k, c k = 1) (x : Fin n → ℝ) :
    0 ≤ ∑ k, c k * x k ^ 2 - (∑ k, c k * x k) ^ 2 := by
  set C := ∑ k, c k * x k
  have h : ∑ k, c k * (x k - C) ^ 2 = ∑ k, c k * x k ^ 2 - C ^ 2 := by
    have : ∀ k, c k * (x k - C) ^ 2 = c k * x k ^ 2 - 2 * C * (c k * x k) + C ^ 2 * c k := fun k => by ring
    simp only [this, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, hc]
    simp only [C]
    ring
  rw [← h]
  exact Finset.sum_nonneg fun k _ => mul_nonneg (hc0 k) (sq_nonneg _)

lemma sum_a_shift {a : Fin n → ℝ} (ha : ∑ k, a k = 1) (x : Fin n → ℝ) (τ : ℝ) :
    ∑ k, a k * (x k + τ) = ∑ k, a k * x k + τ := by
  simp only [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, ha, one_mul]

lemma sum_c_shift {c : Fin n → ℝ} (hc : ∑ k, c k = 1) (x : Fin n → ℝ) (τ : ℝ) :
    ∑ k, c k * (x k + τ) ^ 2 =
      (τ + ∑ k, c k * x k) ^ 2 + (∑ k, c k * x k ^ 2 - (∑ k, c k * x k) ^ 2) := by
  have : ∀ k, c k * (x k + τ) ^ 2 = c k * x k ^ 2 + 2 * τ * (c k * x k) + τ ^ 2 * c k := fun k => by ring
  simp only [this, Finset.sum_add_distrib, ← Finset.mul_sum, hc]
  ring

/-- The step along x + τ𝟙 is `gline` of (Σ a x, Σ c x, σ). -/
lemma step_line {a c : Fin n → ℝ} (ha : ∑ k, a k = 1) (hc : ∑ k, c k = 1) (e : ℝ) (x : Fin n → ℝ) (τ : ℝ) :
    upd a c e (fun k => x k + τ) =
      gline (∑ k, a k * x k) (∑ k, c k * x k) (∑ k, c k * x k ^ 2 - (∑ k, c k * x k) ^ 2) e τ := by
  unfold upd gline
  rw [sum_a_shift ha, sum_c_shift hc, add_comm τ]

/-- The pathwise derivative at r = 0 of the step along x + r𝟙. -/
def stepD (a c : Fin n → ℝ) (e : ℝ) (x : Fin n → ℝ) : ℝ :=
  dform (∑ k, a k * x k) (∑ k, c k * x k) (Real.sqrt (∑ k, c k * x k ^ 2)) e

lemma measurable_stepD (a c : Fin n → ℝ) (e : ℝ) : Measurable (stepD a c e) := by
  unfold stepD dform
  fun_prop

/-- The hypotheses of the response bound, as the bound on |m₀ + τ| of `Line.lean`. -/
lemma line_hyp {a c : Fin n → ℝ} (hc0 : ∀ k, 0 ≤ c k) (hac : ∀ k, c k = 0 → a k = 0) (ha : ∑ k, a k = 1)
    (hc : ∑ k, c k = 1) (x : Fin n → ℝ) (τ : ℝ) :
    |∑ k, a k * x k + τ| ≤ Real.sqrt (∑ k, a k ^ 2 / c k) *
      Real.sqrt ((τ + ∑ k, c k * x k) ^ 2 + (∑ k, c k * x k ^ 2 - (∑ k, c k * x k) ^ 2)) := by
  have h := abs_sum_le_lambda a c (fun k => x k + τ) hc0 hac
  rwa [sum_a_shift ha, sum_c_shift hc] at h

/-- The pathwise second-order bound of the step along x + r𝟙. -/
lemma step_taylor {a c : Fin n → ℝ} {e : ℝ} (he : 0 < e) (hc0 : ∀ k, 0 ≤ c k) (hac : ∀ k, c k = 0 → a k = 0)
    (ha : ∑ k, a k = 1) (hc : ∑ k, c k = 1) (x : Fin n → ℝ) (r : ℝ) :
    |upd a c e (fun k => x k + r) - upd a c e x - r * stepD a c e x| ≤
      (1 + 2 * Real.sqrt (∑ k, a k ^ 2 / c k)) / e ^ 2 * r ^ 2 := by
  have h := gline_taylor he (Real.sqrt_nonneg _) (sigma_nonneg hc0 hc x) (line_hyp hc0 hac ha hc x) r
  have h0 : upd a c e x = upd a c e (fun k => x k + 0) := by simp
  rw [h0, step_line ha hc, step_line ha hc]
  simpa [stepD] using h

/-- |D| ≤ (1 + Λ) / e. -/
lemma abs_stepD_le {a c : Fin n → ℝ} {e : ℝ} (he : 0 < e) (hc0 : ∀ k, 0 ≤ c k) (hac : ∀ k, c k = 0 → a k = 0)
    (ha : ∑ k, a k = 1) (hc : ∑ k, c k = 1) (x : Fin n → ℝ) :
    |stepD a c e x| ≤ (1 + Real.sqrt (∑ k, a k ^ 2 / c k)) / e := by
  have hσ := sigma_nonneg hc0 hc x
  have hq : Real.sqrt (∑ k, c k * x k ^ 2) =
      Real.sqrt ((∑ k, c k * x k) ^ 2 + (∑ k, c k * x k ^ 2 - (∑ k, c k * x k) ^ 2)) := by
    congr 1
    ring
  unfold stepD
  rw [hq]
  refine abs_dform_le he (Real.sqrt_nonneg _) (Real.sqrt_nonneg _) (Real.abs_le_sqrt (by linarith)) ?_
  simpa using line_hyp hc0 hac ha hc x 0

lemma integrable_stepD {a c : Fin n → ℝ} {e : ℝ} (he : 0 < e) (hc0 : ∀ k, 0 ≤ c k) (hac : ∀ k, c k = 0 → a k = 0)
    (ha : ∑ k, a k = 1) (hc : ∑ k, c k = 1) (τ : ℝ) :
    Integrable (fun x : Fin n → ℝ => stepD a c e (fun k => x k + τ)) (γ n) :=
  Integrable.mono' (integrable_const ((1 + Real.sqrt (∑ k, a k ^ 2 / c k)) / e))
    ((measurable_stepD a c e).comp (by fun_prop)).aestronglyMeasurable
    (Filter.Eventually.of_forall fun x => by
      rw [Real.norm_eq_abs]
      exact abs_stepD_le he hc0 hac ha hc _)

/-- The integrated bound at base shift τ: |E upd(ξ + (τ + r)𝟙) − E upd(ξ + τ𝟙) − r E D(ξ + τ𝟙)| ≤ (1 + 2Λ) r² / e². -/
lemma response_bound {a c : Fin n → ℝ} {e : ℝ} (he : 0 < e) (hc0 : ∀ k, 0 ≤ c k) (hac : ∀ k, c k = 0 → a k = 0)
    (ha : ∑ k, a k = 1) (hc : ∑ k, c k = 1) (τ r : ℝ) :
    |∫ x, upd a c e (fun k => x k + τ + r) ∂γ n - ∫ x, upd a c e (fun k => x k + τ) ∂γ n -
        r * ∫ x, stepD a c e (fun k => x k + τ) ∂γ n| ≤
      (1 + 2 * Real.sqrt (∑ k, a k ^ 2 / c k)) / e ^ 2 * r ^ 2 := by
  have h1 : Integrable (fun y : ℝ => y) N1 := by simpa using integrable_pow_gauss 1
  have iR : ∀ s : ℝ, Integrable (fun x : Fin n → ℝ => upd a c e (fun k => x k + τ + s)) (γ n) := fun s => by
    simpa only [add_comm, add_left_comm, add_assoc] using integrable_upd_shift h1 a c he (τ + s)
  have i0 : Integrable (fun x : Fin n → ℝ => upd a c e (fun k => x k + τ)) (γ n) := by simpa using iR 0
  have iD := integrable_stepD he hc0 hac ha hc τ
  set F : (Fin n → ℝ) → ℝ := fun x => upd a c e (fun k => x k + τ + r)
  set F0 : (Fin n → ℝ) → ℝ := fun x => upd a c e (fun k => x k + τ)
  set D0 : (Fin n → ℝ) → ℝ := fun x => stepD a c e (fun k => x k + τ)
  have hint : ∫ x, F x ∂γ n - ∫ x, F0 x ∂γ n - r * ∫ x, D0 x ∂γ n = ∫ x, (F x - F0 x - r * D0 x) ∂γ n := by
    have iF : Integrable F (γ n) := iR r
    rw [integral_sub (f := fun x => F x - F0 x) (g := fun x => r * D0 x) (iF.sub i0) (iD.const_mul r),
      integral_sub iF i0, integral_const_mul]
  rw [hint]
  have := norm_integral_le_of_norm_le_const (μ := γ n) (f := fun x => F x - F0 x - r * D0 x)
    (C := (1 + 2 * Real.sqrt (∑ k, a k ^ 2 / c k)) / e ^ 2 * r ^ 2)
    (Filter.Eventually.of_forall fun x => by
      rw [Real.norm_eq_abs]
      exact step_taylor he hc0 hac ha hc (fun k => x k + τ) r)
  simpa using this

end TensorEngine.AdamSde
