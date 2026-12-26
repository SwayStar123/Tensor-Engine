/- What the core's norm-entry conditions (`Core/Attained.lean`'s `structuralHolds`) give the norm's own gain update rows
   (`positivity.NORM_OWN_UPDATE`). The executed op's change under a gain step `dg` is its normalised entries times `dg`
   (`rmsnormGain_own_update`); under a flat step `|dg_i| = rho` (the sign update) its mean square is
   `rho^2 ms(x) / (ms(x) + eps)` (`rmsnormGain_own_update_ms`): `rho^2` for an eps-free statistic, rms or layer
   (`unit mean-square entries`: `rmsnormGain_own_update_unit`, `layernormGain_own_update_unit`), and `rho^2 ms(x) / eps`
   within `1 + C` on the floor `ms(x) <= C eps` of an rms statistic (`uncentred entries`: `rmsnormGain_own_update_floor`;
   a layer statistic reads its centred input there, whose mean square can fall below the input's). -/
import TensorEngine.Core.Attained
import TensorEngine.OpsReal.Norm

namespace TensorEngine.Core.NormEntries

open TensorEngine.Ops TensorEngine.Rules

/-- The conditions as the core decides them: the op's declared statistic (`norm_kind`). -/
theorem unit_iff (g : Cert.GOp) :
    Cert.structuralHolds g "unit mean-square entries" = true ↔
      Protocol.str g.fields "norm_kind" "-" = "rms" ∨ Protocol.str g.fields "norm_kind" "-" = "layer" := by
  simp [Cert.structuralHolds]

theorem uncentred_iff (g : Cert.GOp) :
    Cert.structuralHolds g "uncentred entries" = true ↔ Protocol.str g.fields "norm_kind" "-" = "rms" := by
  simp [Cert.structuralHolds]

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

/-- An eps-free rms statistic: the own update has mean square `rho^2` exactly. -/
theorem rmsnormGain_own_update_unit {n : ℕ} (g dg x : Fin n → ℝ) {rho : ℝ} (h : ∀ i, |dg i| = rho)
    (hx : 0 < meanSquare n x) :
    meanSquare n (fun i => rmsnormGain 0 (fun j => g j + dg j) x i - rmsnormGain 0 g x i) = rho ^ 2 := by
  rw [rmsnormGain_own_update_ms 0 g dg x h (by simpa using hx), add_zero, div_self hx.ne', mul_one]

/-- An eps-free layer statistic (the rms one of the centred input): likewise. -/
theorem layernormGain_own_update_unit {n : ℕ} (g dg x : Fin n → ℝ) {rho : ℝ} (h : ∀ i, |dg i| = rho)
    (hx : 0 < meanSquare n (centre n x)) :
    meanSquare n (fun i => layernormGain 0 (fun j => g j + dg j) x i - layernormGain 0 g x i) = rho ^ 2 :=
  rmsnormGain_own_update_unit g dg (centre n x) h hx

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
