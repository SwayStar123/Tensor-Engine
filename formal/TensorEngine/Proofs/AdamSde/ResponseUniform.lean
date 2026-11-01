/- The linear response of the Adam step with a remainder constant free of Λ = √(Σ a²/c) (`claims/adam_sde.py`):
   along the line x + s𝟙 the step's second derivative is at most curv = (2 + 4 |m| / √V) / e² (pathwise, `Line.lean`),
   so E|D(ξ + τ𝟙) − D(ξ)| ≤ ∫_0^τ E curv(ξ + s𝟙) ds (Tonelli), and E curv ≤ (2 + 4 √(2K)) / e² by AM–GM when
   E m² ≤ 2 and E[1/V] ≤ K on |s| ≤ 1. Taylor then gives |R(r) − R(0) − r R'(0)| ≤ (1 + 2 √(2K)) r² / e² for |r| ≤ 1. -/
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import TensorEngine.Proofs.AdamSde.Response

open MeasureTheory ProbabilityTheory Set Interval

noncomputable section

namespace TensorEngine.AdamSde

variable {n : ℕ}

/-- R(r) = E upd(ξ + r𝟙) has derivative E D(ξ + τ𝟙) at every τ. -/
lemma hasDerivAt_mean {a c : Fin n → ℝ} {e : ℝ} (he : 0 < e) (hc0 : ∀ k, 0 ≤ c k)
    (hac : ∀ k, c k = 0 → a k = 0) (ha : ∑ k, a k = 1) (hc : ∑ k, c k = 1) (τ : ℝ) :
    HasDerivAt (fun r => ∫ x, upd a c e (fun k => x k + r) ∂γ n) (∫ x, stepD a c e (fun k => x k + τ) ∂γ n) τ := by
  have h : HasDerivAt (fun s => ∫ x, upd a c e (fun k => x k + τ + s) ∂γ n)
      (∫ x, stepD a c e (fun k => x k + τ) ∂γ n) (τ - τ) := by
    rw [sub_self]
    exact hasDerivAt_of_sq_bound fun s => by simpa using response_bound he hc0 hac ha hc τ s
  convert h.comp_sub_const τ τ using 1
  funext r
  congr 1
  funext x
  congr 1
  funext k
  ring

/-- The pathwise bound (2 + 4 |Σ a y| / √(Σ c y²)) / e² on the step's second derivative along the line. -/
def curv (a c : Fin n → ℝ) (e : ℝ) (y : Fin n → ℝ) : ℝ :=
  (2 + 4 * |∑ k, a k * y k| / Real.sqrt (∑ k, c k * y k ^ 2)) / e ^ 2

lemma curv_shift {a c : Fin n → ℝ} (ha : ∑ k, a k = 1) (hc : ∑ k, c k = 1) (e : ℝ) (x : Fin n → ℝ) (s : ℝ) :
    curv a c e (fun k => x k + s) = (2 + 4 * |∑ k, a k * x k + s| /
      Real.sqrt ((s + ∑ k, c k * x k) ^ 2 + (∑ k, c k * x k ^ 2 - (∑ k, c k * x k) ^ 2))) / e ^ 2 := by
  unfold curv
  rw [sum_a_shift ha, sum_c_shift hc]

lemma stepD_shift {a c : Fin n → ℝ} (ha : ∑ k, a k = 1) (hc : ∑ k, c k = 1) (e : ℝ) (x : Fin n → ℝ) (s : ℝ) :
    stepD a c e (fun k => x k + s) = dform (∑ k, a k * x k + s) (s + ∑ k, c k * x k)
      (Real.sqrt ((s + ∑ k, c k * x k) ^ 2 + (∑ k, c k * x k ^ 2 - (∑ k, c k * x k) ^ 2))) e := by
  unfold stepD
  rw [sum_a_shift ha, sum_a_shift hc, sum_c_shift hc, add_comm (∑ k, c k * x k) s]

/-- Pathwise: |D(x + τ𝟙) − D(x)| ≤ ∫_{Ι 0 τ} curv(x + s𝟙) ds. For σ > 0 by the fundamental theorem of calculus and
    |g''| ≤ curv; for σ = 0 the line is φ(s + C₀), whose derivative is (2/e²)-Lipschitz, and curv ≥ 2/e². -/
lemma stepD_sub_le {a c : Fin n → ℝ} {e : ℝ} (he : 0 < e) (hc0 : ∀ k, 0 ≤ c k) (hac : ∀ k, c k = 0 → a k = 0)
    (ha : ∑ k, a k = 1) (hc : ∑ k, c k = 1) (x : Fin n → ℝ) (τ : ℝ) :
    ENNReal.ofReal |stepD a c e (fun k => x k + τ) - stepD a c e x| ≤
      ∫⁻ s in Ι 0 τ, ENNReal.ofReal (curv a c e (fun k => x k + s)) := by
  have hx : stepD a c e x = stepD a c e (fun k => x k + 0) := by simp
  rw [hx]
  simp_rw [stepD_shift ha hc e x, curv_shift ha hc e x]
  have hσ0 := sigma_nonneg hc0 hc x
  have hline := line_hyp hc0 hac ha hc x
  set m₀ := ∑ k, a k * x k
  set C₀ := ∑ k, c k * x k
  set σ := ∑ k, c k * x k ^ 2 - C₀ ^ 2
  rcases hσ0.eq_or_lt with hσ | hσ
  · -- σ = 0: m₀ = C₀ and D(s) = e / (|s + C₀| + e)²
    have hm : m₀ = C₀ := by
      have h := hline (-C₀)
      rw [← hσ, neg_add_cancel] at h
      norm_num at h
      linarith
    have hD : ∀ s, dform (m₀ + s) (s + C₀) (Real.sqrt ((s + C₀) ^ 2 + σ)) e = e / (|s + C₀| + e) ^ 2 :=
      fun s => by rw [← hσ, add_zero, Real.sqrt_sq_eq_abs, hm, add_comm C₀ s, dform_self he]
    simp_rw [hD]
    have hlip := abs_dphi_sub_le he (τ + C₀) (0 + C₀)
    rw [add_sub_add_right_eq_sub, sub_zero] at hlip
    calc ENNReal.ofReal |e / (|τ + C₀| + e) ^ 2 - e / (|0 + C₀| + e) ^ 2|
        ≤ ENNReal.ofReal (2 / e ^ 2) * volume (Ι 0 τ) := by
          rw [Real.volume_uIoc, sub_zero, ← ENNReal.ofReal_mul (by positivity)]
          exact ENNReal.ofReal_le_ofReal hlip
      _ = ∫⁻ s in Ι 0 τ, ENNReal.ofReal (2 / e ^ 2) := (setLIntegral_const _ _).symm
      _ ≤ _ := setLIntegral_mono' measurableSet_uIoc fun s _ => ENNReal.ofReal_le_ofReal <|
          div_le_div_of_nonneg_right (le_add_of_nonneg_right (by positivity)) (by positivity)
  · -- σ > 0: the fundamental theorem of calculus
    set q : ℝ → ℝ := fun s => Real.sqrt ((s + C₀) ^ 2 + σ)
    have hq : ∀ s, 0 < q s := fun s => Real.sqrt_pos.2 (by positivity)
    set d2 : ℝ → ℝ := fun s => d2form (m₀ + s) (s + C₀) (q s) e
    have hcont : Continuous d2 := by
      have hqc : Continuous q := by fun_prop
      simp only [d2, d2form]
      refine Continuous.add (Continuous.div (by fun_prop) (by fun_prop) fun s => ?_)
        (Continuous.div (by fun_prop) (by fun_prop) fun s => ?_)
      · have := hq s
        positivity
      · have := hq s
        positivity
    have hftc : ∫ s in (0 : ℝ)..τ, d2 s = dform (m₀ + τ) (τ + C₀) (q τ) e - dform (m₀ + 0) (0 + C₀) (q 0) e :=
      intervalIntegral.integral_eq_sub_of_hasDerivAt (fun s _ => hasDerivAt_dform e he hσ s)
        (hcont.intervalIntegrable 0 τ)
    have hint : IntegrableOn (fun s => |d2 s|) (Ι 0 τ) :=
      (intervalIntegrable_iff.1 (hcont.abs.intervalIntegrable 0 τ))
    have hpt : ∀ s, |d2 s| ≤ (2 + 4 * |m₀ + s| / q s) / e ^ 2 := fun s => by
      have h := abs_d2form_le (hq s) he (by positivity : 0 ≤ |m₀ + s| / q s)
        (Real.abs_le_sqrt (by linarith : (s + C₀) ^ 2 ≤ (s + C₀) ^ 2 + σ))
        (div_mul_cancel₀ _ (hq s).ne').symm.le
      simpa only [d2, mul_div_assoc] using h
    calc ENNReal.ofReal |dform (m₀ + τ) (τ + C₀) (q τ) e - dform (m₀ + 0) (0 + C₀) (q 0) e|
        ≤ ENNReal.ofReal (∫ s in Ι 0 τ, |d2 s|) := by
          rw [← hftc]
          exact ENNReal.ofReal_le_ofReal (by
            simpa only [Real.norm_eq_abs] using intervalIntegral.norm_integral_le_integral_norm_uIoc (f := d2)
              (a := 0) (b := τ) (μ := volume))
      _ = ∫⁻ s in Ι 0 τ, ENNReal.ofReal |d2 s| :=
          ofReal_integral_eq_lintegral_ofReal hint (Filter.Eventually.of_forall fun s => abs_nonneg _)
      _ ≤ _ := setLIntegral_mono' measurableSet_uIoc fun s _ => ENNReal.ofReal_le_ofReal (hpt s)

end TensorEngine.AdamSde
