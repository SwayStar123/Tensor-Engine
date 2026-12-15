/- The kernel error of one step: the fitted kernel against the population kernel of a test, from the step record. -/
import TensorEngine.Proofs.DyckTracking.PopTelescope
import TensorEngine.Proofs.DyckTracking.Record

open Finset Real
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k t : ℕ} {R : WithTop ℝ} {U : Usage C M 0} {rd : PosProfile C → ℝ}

/-- The fitted slope is within the record's relative error of the Stein coefficient. -/
lemma slope_err_le (hk : k < K) (ht : Link U k t) {y : Sample U K R k} {B ε ρ : ℝ} {c : ℕ}
    (hsz : size U K y.i.val ≤ ρ) (hρ : 1 ≤ ρ) (hr : StepRecord B c ε ρ t y) (hε : 0 ≤ B * ρ ^ c * ε) :
    |slopeHat y t - slope U k t y.i.val| ≤ B * ρ ^ c * ε * (2 * ρ) := by
  rcases ht with ⟨he, -⟩ | hopp
  · have h0 : empiricalD y t = 0 := by simp [empiricalD, emp, feature, winAvg, he]
    have hz : slopeHat y t = 0 := by simp [slopeHat, h0]
    have hs0 : slope U k t y.i.val = 0 := by simp [slope, he]
    rw [hz, hs0, sub_self, abs_zero]
    positivity
  · refine hr.slope.trans (mul_le_mul_of_nonneg_left ?_ hε)
    have := floor_le y.i (U.skeleton.outputClass k)
    have := (refocusSum_le_size hk hopp.1).trans hsz
    unfold span
    linarith

/-- The fitted scale is within the square of the record's constant times `ε` of the population scale. -/
lemma scale_err_le {y : Sample U K R k} {B ε ρ : ℝ} {c : ℕ} (hB : 0 < B) (hρ : 1 ≤ ρ) (hε : 0 ≤ ε)
    (hr : StepRecord B c ε ρ t y) : |scaleHat y - scale y.i k| ≤ (B * ρ ^ c) ^ 2 * ε := by
  have hm : 0 < B * ρ ^ c := by positivity
  by_cases hP : 0 < pivot U y.i.val k
  · have hsh := hr.pos.mpr hP
    have hinv := hr.scale_inv hsh
    have hsc : 0 < scale y.i k := sqrt_pos.mpr hP
    have hsq : scale y.i k ^ 2 = pivot U y.i.val k := sq_sqrt hP.le
    have hS : 1 ≤ B * ρ ^ c * (scaleHat y + scale y.i k) :=
      calc 1 = B * ρ ^ c * (B * ρ ^ c)⁻¹ := (mul_inv_cancel₀ hm.ne').symm
        _ ≤ _ := mul_le_mul_of_nonneg_left (by linarith) hm.le
    have e : (scaleHat y - scale y.i k) * (scaleHat y + scale y.i k) = scaleHat y ^ 2 - pivot U y.i.val k := by
      rw [← hsq]
      ring
    have h2 : |scaleHat y - scale y.i k| * (scaleHat y + scale y.i k) ≤ B * ρ ^ c * ε := by
      have : |scaleHat y - scale y.i k| * (scaleHat y + scale y.i k) =
          |(scaleHat y - scale y.i k) * (scaleHat y + scale y.i k)| := by
        rw [abs_mul, abs_of_pos (add_pos hsh hsc)]
      rw [this, e]
      exact hr.scale
    calc |scaleHat y - scale y.i k| = |scaleHat y - scale y.i k| * 1 := (mul_one _).symm
      _ ≤ |scaleHat y - scale y.i k| * (B * ρ ^ c * (scaleHat y + scale y.i k)) :=
          mul_le_mul_of_nonneg_left hS (abs_nonneg _)
      _ = B * ρ ^ c * (|scaleHat y - scale y.i k| * (scaleHat y + scale y.i k)) := by ring
      _ ≤ B * ρ ^ c * (B * ρ ^ c * ε) := mul_le_mul_of_nonneg_left h2 hm.le
      _ = _ := by ring
  · have hs : scaleHat y = 0 := le_antisymm (not_lt.mp fun h => hP (hr.pos.mp h)) (sqrt_nonneg _)
    have h0 : scale y.i k = 0 := sqrt_eq_zero_of_nonpos (not_lt.mp hP)
    rw [hs, h0, sub_self, abs_zero]
    positivity

/-- The kernel error of a step of a test reading the class of the step, from the step record and an energy bound. -/
theorem stepErr_le (h : Admissible U K rd) (hk : k < K) (ht : Link U k t) {y : Sample U K R k} {B ε ρ : ℝ} {c : ℕ}
    (hB : 0 < B) (hsz : size U K y.i.val ≤ ρ) (hρ : 1 ≤ ρ) (hε0 : 0 ≤ ε) (hr : StepRecord B c ε ρ t y)
    (hdg : pivot U y.i.val k = 0 → scaleHat y = 0 ∧ slopeHat y t = 0) (hε : B * ρ ^ c * ε ≤ 1 / (2 * ρ))
    {g : Row (k+1) → ℝ} {A : ℝ} {q d : ℕ} (hA : 0 ≤ A) (hg : Test U (U.skeleton.outputClass k) A q g) {V : ℝ}
    (hd : 1 ≤ d) (hV : 0 ≤ V) (hv : ∀ u, |feature U k t u| ≤ V * (1 + ‖u‖) ^ d) {D : ℝ}
    (hD : emp y (U.skeleton.outputClass k) (energy U (U.skeleton.outputClass k) (d * (q + 1))) ≤ D) :
    |StepErr (U.skeleton.outputClass k) t y g| ≤
      lipRaw A (B * ρ ^ c + 1) V (B * ρ ^ c + 1) (B * ρ ^ c + ρ)⁻¹ q * D *
        (B * ρ ^ c * ε * (2 * ρ) + (B * ρ ^ c) ^ 2 * ε) := by
  have hρ0 : 0 < ρ := zero_lt_one.trans_le hρ
  have hm : 0 < B * ρ ^ c := by positivity
  have hmρ : 0 < B * ρ ^ c + ρ := by positivity
  have hD0 : 0 ≤ D := (emp_energy_nonneg y _ _).trans hD
  have hme : 0 ≤ B * ρ ^ c * ε := by positivity
  have hsl := slope_err_le hk ht hsz hρ hr hme
  have hsc := scale_err_le hB hρ hε0 hr
  have h2ρ : B * ρ ^ c * ε * (2 * ρ) ≤ 1 := by
    calc B * ρ ^ c * ε * (2 * ρ) ≤ 1 / (2 * ρ) * (2 * ρ) := mul_le_mul_of_nonneg_right hε (by positivity)
      _ = 1 := by field_simp
  have hε1 : B * ρ ^ c * ε ≤ 1 := by nlinarith
  have hα : |slopeHat y t| ≤ B * ρ ^ c + 1 := hr.slope_ctl.trans (by linarith)
  have hα' : |slope U k t y.i.val| ≤ B * ρ ^ c + 1 := by
    have := abs_sub_abs_le_abs_sub (slope U k t y.i.val) (slopeHat y t)
    rw [abs_sub_comm] at this
    linarith [hr.slope_ctl]
  have hl : 0 < (B * ρ ^ c + ρ)⁻¹ := inv_pos.mpr hmρ
  have hlive : 0 < pivot U y.i.val k → (B * ρ ^ c + ρ)⁻¹ ≤ scaleHat y ∧ (B * ρ ^ c + ρ)⁻¹ ≤ scale y.i k ∧
      scaleHat y ≤ B * ρ ^ c + 1 ∧ scale y.i k ≤ B * ρ ^ c + 1 := by
    intro hP
    have hsh := hr.pos.mpr hP
    have hpiv : 1 ≤ ρ * pivot U y.i.val k :=
      (one_le_size_mul_pivot hk hP).trans (mul_le_mul_of_nonneg_right hsz hP.le)
    have hL : (B * ρ ^ c + ρ)⁻¹ * (B * ρ ^ c + ρ) = 1 := inv_mul_cancel₀ hmρ.ne'
    have hLp : (B * ρ ^ c + ρ)⁻¹ ≤ pivot U y.i.val k := by
      nlinarith [mul_pos hl hm]
    have hL1 : (B * ρ ^ c + ρ)⁻¹ ≤ 1 := by nlinarith
    refine ⟨(inv_anti₀ hm (by linarith)).trans (hr.scale_inv hsh), ?_, hr.scale_ctl.trans (by linarith), ?_⟩
    · refine Real.le_sqrt_of_sq_le ?_
      nlinarith
    · rw [scale]
      refine Real.sqrt_le_iff.mpr ⟨by linarith, ?_⟩
      have h1 := (abs_le.mp hr.scale).1
      have h2 : scaleHat y ^ 2 ≤ (B * ρ ^ c) ^ 2 := pow_le_pow_left₀ (sqrt_nonneg _) hr.scale_ctl 2
      nlinarith
  have hS0 : (0 : ℝ) ≤ B * ρ ^ c + 1 := by linarith
  have hS := common_sub_Q h hk ht y hA hg hd hV hv hα hα' hl hS0 hlive hdg hD
  refine hS.trans ?_
  have hL := lipRaw_nonneg (S := B * ρ ^ c + 1) hA hV hS0 hS0 hl q
  exact mul_le_mul_of_nonneg_left (add_le_add hsl hsc) (mul_nonneg hL hD0)

end TensorEngine.DyckTracking
