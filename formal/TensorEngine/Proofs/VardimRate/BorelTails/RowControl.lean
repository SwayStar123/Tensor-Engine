import TensorEngine.Proofs.Programs.Measurable.ControlledSmoothing
import TensorEngine.Proofs.Programs.Measurable.Controlled
import TensorEngine.Proofs.VardimRate.BorelTails.Model

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open Programs.Measurable

/-- Every polynomial growth envelope fits any positive exponential control power. -/
lemma Growth.control {k : ℕ} {f : (Fin k → ℝ) → ℝ} {q h : ℝ}
    (hG : Growth q f) (hq : 0 ≤ q) (hh : 0 < h) : Control h f := by
  obtain ⟨A, hA, hAf⟩ := hG
  refine ⟨A, hA, q/h+1, by positivity, fun u => (hAf u).trans ?_⟩
  let t := 1 + ‖u‖
  have ht : 0 < t := by
    dsimp [t]
    positivity
  have hv : 0 < t^h := Real.rpow_pos_of_pos ht _
  have hlog : h * Real.log t ≤ t^h := by
    have hh' := Real.log_le_sub_one_of_pos hv
    rw [Real.log_rpow ht] at hh'
    linarith
  have hc : Real.log t * q ≤ (q/h+1) * t^h := by
    have hu := mul_le_mul_of_nonneg_left hlog (div_nonneg hq hh.le)
    rw [← mul_assoc, div_mul_cancel₀ q hh.ne'] at hu
    nlinarith
  apply mul_le_mul_of_nonneg_left _ hA.le
  change t^q ≤ _
  rw [Real.rpow_def_of_pos ht]
  exact Real.exp_le_exp.2 hc

variable {k m : ℕ} {f g : (Fin k → ℝ) → ℝ} {q h : ℝ}

lemma Control.controlled (hf : Control h f) (hh : 0 < h) (hh₂ : h < 2) : Controlled f := by
  obtain ⟨A,hA,B,hB,hf⟩ := hf
  refine ⟨A * Real.exp (B*cBeta h), B*cBeta h, h, hh, hh₂, fun u => (hf u).trans ?_⟩
  rw [mul_assoc, ← Real.exp_add]
  apply mul_le_mul_of_nonneg_left _ hA.le
  apply Real.exp_le_exp.2
  have ht := add_rpow_le_cBeta zero_le_one (norm_nonneg u) hh.le
  rw [Real.one_rpow] at ht
  linarith [mul_le_mul_of_nonneg_left ht hB.le]

lemma Control.mul (hf : Control h f) (hg : Control h g) : Control h fun u => f u * g u := by
  obtain ⟨A,hA,B,hB,hf⟩ := hf
  obtain ⟨C,hC,D,hD,hg⟩ := hg
  refine ⟨A*C, by positivity, B+D, by positivity, fun u => ?_⟩
  rw [abs_mul, add_mul, Real.exp_add, mul_mul_mul_comm A C]
  exact mul_le_mul (hf u) (hg u) (abs_nonneg _) (by positivity)

lemma Growth.mul (hf : Growth q f) (hg : Growth q g) : Growth (2*q) fun u => f u * g u := by
  obtain ⟨A,hA,hf⟩ := hf
  obtain ⟨C,hC,hg⟩ := hg
  refine ⟨A*C, by positivity, fun u => ?_⟩
  rw [abs_mul, two_mul, Real.rpow_add (by positivity), mul_mul_mul_comm A C]
  exact mul_le_mul (hf u) (hg u) (abs_nonneg _) (by positivity)

lemma Control.comp (hf : Control h f) (hh : 0 < h) (r : (Fin m → ℝ) → Fin k → ℝ)
    (hr : ∀ u, ‖r u‖ ≤ ‖u‖) : Control h fun u => f (r u) := by
  obtain ⟨A,hA,B,hB,hf⟩ := hf
  refine ⟨A,hA,B,hB,fun u => (hf _).trans ?_⟩
  gcongr
  exact hr _

lemma Growth.comp (hf : Growth q f) (hq : 0 ≤ q) (r : (Fin m → ℝ) → Fin k → ℝ)
    (hr : ∀ u, ‖r u‖ ≤ ‖u‖) : Growth q fun u => f (r u) := by
  obtain ⟨A,hA,hf⟩ := hf
  refine ⟨A,hA,fun u => (hf _).trans ?_⟩
  gcongr
  exact hr _

/-- Controlled gates on linearly bounded rows have a common quadratic exponential majorant. -/
lemma controlled_linear_bound (hf : Controlled f) {K : ℝ} (hK : 0 < K) :
    ∃ L > (0:ℝ), ∀ r ≥ (0:ℝ), ∀ u, ‖u‖ ≤ K*r → |f u| ≤ L * Real.exp (r^2/4) := by
  obtain ⟨β,hβ,hβ₂,hf⟩ := hf.exists_bound
  obtain ⟨A,B,hA,hB,hf⟩ := hf β le_rfl
  let a := B * K^β
  have ha : 0 ≤ a := by
    unfold a
    positivity
  refine ⟨(A+1)*Real.exp (youngY β a), by positivity, fun r hr u hu => (hf u).trans ?_⟩
  rw [mul_assoc, ← Real.exp_add]
  refine mul_le_mul (le_add_of_nonneg_right zero_le_one) (Real.exp_le_exp.2 ?_) (Real.exp_pos _).le
    (by positivity)
  have he := mul_le_mul_of_nonneg_left (Real.rpow_le_rpow (norm_nonneg u) hu hβ.le) hB
  rw [Real.mul_rpow hK.le hr, ← mul_assoc] at he
  exact he.trans ((mul_rpow_le_youngY hβ hβ₂ ha hr).trans_eq (add_comm _ _))

end TensorEngine.VardimReal.BorelTails
