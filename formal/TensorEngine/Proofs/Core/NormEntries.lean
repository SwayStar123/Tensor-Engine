/- What the core's norm-entry conditions (`Core/NormGroup.lean`'s `structural`) give the norm's own gain update rows
   (`positivity.NORM_OWN_UPDATE`): the executed op's change is its entries times the gain step, of mean square within 2
   of `rho^2` above the floor (rms; layer with a nonzero centred input) and within `1 + C` of `rho^2 ms(x) / eps` on an
   rms floor, under a flat step `|dg_i| = rho` (a sign update, every gradient entry nonzero; another optimizer's `y dg`
   is trusted, as `gain_delta`'s `x dw`). Per statistic group. -/
import TensorEngine.Core.NormGroup
import TensorEngine.OpsReal.Norm

namespace TensorEngine.Core.NormEntries

open TensorEngine.Ops TensorEngine.Rules

/-- The conditions as the core decides them: the op's declared statistic (`norm_kind`) and its group's growth. -/
theorem unitEntries_iff (g : Cert.GOp) :
    Cert.unitEntries g = true ↔
      Protocol.str g.fields "norm_kind" "-" = "rms" ∨
        Protocol.str g.fields "norm_kind" "-" = "layer" ∧ g.group.any Gradient.grows = true := by
  unfold Cert.unitEntries
  split <;> simp_all

theorem unit_iff (c : Cert.Cert) (g : Cert.GOp) :
    Cert.structural c g "unit mean-square entries" = some [] ↔
      Protocol.str g.fields "norm_kind" "-" = "rms" ∨
        Protocol.str g.fields "norm_kind" "-" = "layer" ∧ g.group.any Gradient.grows = true := by
  rw [← unitEntries_iff]
  cases h : Cert.unitEntries g <;> simp [Cert.structural, h]

theorem uncentred_iff (c : Cert.Cert) (g : Cert.GOp) :
    Cert.structural c g "uncentred entries" = some [] ↔ Protocol.str g.fields "norm_kind" "-" = "rms" := by
  simp [Cert.structural, Cert.uncentredEntries]

/-- A gain step `dg` changes the rms norm's output by its normalised entries times `dg`, exactly. -/
theorem rmsnormGain_own_update {n : ℕ} (eps : ℝ) (g dg x : Fin n → ℝ) (i : Fin n) :
    rmsnormGain eps (fun j => g j + dg j) x i - rmsnormGain eps g x i = rmsnorm eps x i * dg i := by
  simp only [rmsnormGain_apply, rmsnorm_apply]
  ring

/-- A flat step acting entrywise scales the mean square by `rho^2`: nothing to cancel. -/
theorem flat_step_ms {n : ℕ} (y dg : Fin n → ℝ) {rho : ℝ} (h : ∀ i, |dg i| = rho) :
    meanSquare n (fun i => y i * dg i) = rho ^ 2 * meanSquare n y := by
  simp only [meanSquare_eq, mul_pow, ← sq_abs (dg _), h, ← Finset.sum_mul]
  ring

theorem rmsnorm_ms {n : ℕ} (eps : ℝ) (x : Fin n → ℝ) (h : 0 < meanSquare n x + eps) :
    meanSquare n (rmsnorm eps x) = meanSquare n x / (meanSquare n x + eps) := by
  have hs : Real.sqrt (meanSquare n x + eps) ^ 2 = meanSquare n x + eps := Real.sq_sqrt h.le
  rw [meanSquare_eq n (rmsnorm eps x)]
  simp only [rmsnorm_apply, div_pow, hs, ← Finset.sum_div]
  rw [meanSquare_eq]
  ring

/-- The own update's mean square under a flat step. -/
theorem rmsnormGain_own_update_ms {n : ℕ} (eps : ℝ) (g dg x : Fin n → ℝ) {rho : ℝ} (h : ∀ i, |dg i| = rho)
    (hs : 0 < meanSquare n x + eps) :
    meanSquare n (fun i => rmsnormGain eps (fun j => g j + dg j) x i - rmsnormGain eps g x i)
      = rho ^ 2 * (meanSquare n x / (meanSquare n x + eps)) := by
  simp only [rmsnormGain_own_update]
  rw [flat_step_ms _ _ h, rmsnorm_ms eps x hs]

/-- An rms statistic above its floor: the own update's mean square is `rho^2` within 2. -/
theorem rmsnormGain_own_update_unit {n : ℕ} (eps : ℝ) (g dg x : Fin n → ℝ) {rho : ℝ} (h : ∀ i, |dg i| = rho)
    (he : 0 ≤ eps) (hx : 0 < meanSquare n x) (habove : eps ≤ meanSquare n x) :
    rho ^ 2 / 2 ≤ meanSquare n (fun i => rmsnormGain eps (fun j => g j + dg j) x i - rmsnormGain eps g x i) ∧
      meanSquare n (fun i => rmsnormGain eps (fun j => g j + dg j) x i - rmsnormGain eps g x i) ≤ rho ^ 2 := by
  have hs : 0 < meanSquare n x + eps := by linarith
  rw [rmsnormGain_own_update_ms eps g dg x h hs]
  have hr := sq_nonneg rho
  constructor
  · rw [div_le_iff₀ two_pos, mul_assoc]
    exact le_mul_of_one_le_right hr (by rw [div_mul_eq_mul_div, le_div_iff₀ hs]; linarith)
  · exact mul_le_of_le_one_right hr ((div_le_one hs).mpr (by linarith))

/-- A layer statistic (the rms one of the centred input) above its floor: likewise. -/
theorem layernormGain_own_update_unit {n : ℕ} (eps : ℝ) (g dg x : Fin n → ℝ) {rho : ℝ} (h : ∀ i, |dg i| = rho)
    (he : 0 ≤ eps) (hx : 0 < meanSquare n (centre n x)) (habove : eps ≤ meanSquare n (centre n x)) :
    rho ^ 2 / 2 ≤ meanSquare n (fun i => layernormGain eps (fun j => g j + dg j) x i - layernormGain eps g x i) ∧
      meanSquare n (fun i => layernormGain eps (fun j => g j + dg j) x i - layernormGain eps g x i) ≤ rho ^ 2 :=
  rmsnormGain_own_update_unit eps g dg (centre n x) h he hx habove

/-- An rms statistic on its floor `ms(x) <= C eps`: the own update has the scale `rho^2 ms(x) / eps`, within `1 + C`. -/
theorem rmsnormGain_own_update_floor {n : ℕ} (eps C : ℝ) (g dg x : Fin n → ℝ) {rho : ℝ} (h : ∀ i, |dg i| = rho)
    (he : 0 < eps) (hfloor : meanSquare n x ≤ C * eps) :
    rho ^ 2 * meanSquare n x / ((1 + C) * eps)
        ≤ meanSquare n (fun i => rmsnormGain eps (fun j => g j + dg j) x i - rmsnormGain eps g x i) ∧
      meanSquare n (fun i => rmsnormGain eps (fun j => g j + dg j) x i - rmsnormGain eps g x i)
        ≤ rho ^ 2 * meanSquare n x / eps := by
  have hm := meanSquare_nonneg n x
  have hs : 0 < meanSquare n x + eps := by linarith
  have hr : 0 ≤ rho ^ 2 * meanSquare n x := mul_nonneg (sq_nonneg _) hm
  rw [rmsnormGain_own_update_ms eps g dg x h hs, ← mul_div_assoc]
  constructor
  · exact div_le_div_of_nonneg_left hr hs (by nlinarith)
  · exact div_le_div_of_nonneg_left hr he (by linarith)

end TensorEngine.Core.NormEntries
