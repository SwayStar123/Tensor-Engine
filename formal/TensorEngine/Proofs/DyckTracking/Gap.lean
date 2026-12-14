/- P484 (49)-(50): the leverage gap of a chain at a sample with a step record, from the record and one empirical energy. -/
import TensorEngine.Proofs.DyckTracking.Good

open Finset Real
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k t p q : ℕ} {R : ℝ} {U : Usage C M}

/-- At a dead step the fitted scale and shift vanish, so the fitted law and the common law agree. -/
lemma predict_eq_common_dead {y : Sample U K R k} {f : Row (k+1) → ℝ} (hr : Reads U (U.skeleton.outputClass k) (smoothed U t (slopeHat y t) (scaleHat y) f))
    (h0 : scaleHat y = 0) (h1 : slopeHat y t = 0) : predict y t f = common y t f := by
  rw [predict, common, empirical_focus _ _ hr]
  congr 1
  refine sum_congr rfl fun j _ => ?_
  simp [conditional, smoothed, kernel, rowScale, h0, h1]

/-- A chain at a sample with a step record has a leverage gap at most the energy bound times the record's constants. -/
theorem gap_of_record (h : Admissible U K) (hk : k < K) (ht : Link U k t) {y : Sample U K R k} {B ε ρ : ℝ} {c : ℕ}
    (hB : 0 < B) (hsz : size U K y.i.val ≤ ρ) (hρ : 1 ≤ ρ) (hr : StepRecord B c ε ρ t y)
    (hdg : pivot U y.i.val k = 0 → scaleHat y = 0 ∧ slopeHat y t = 0)
    (hdf : U.Opp t k → pivot U y.i.val t = 0 → empiricalD y t = 0) (hε : B * ρ ^ c * ε ≤ 1 / (2 * ρ))
    (hς : 2 * ρ * √(B * ρ ^ c) / √(width y.i (U.skeleton.outputClass k)) ≤ 1 / 2)
    {G : Row (k+1) → Jet p} {A : ℝ} {w : Mask p → ℕ → ℝ} (hG : POsc A q w G) {z : Param p} (hz : inside z)
    (hrd : Reads U (U.skeleton.outputClass k) fun u => G u (base p) z) {d : ℕ} {V : ℝ} (hd : 1 ≤ d) (hV : 0 ≤ V)
    (hv : ∀ u, |feature U k t u| ≤ V * (1 + ‖u‖)^d) {D : ℝ}
    (hD : emp y (U.skeleton.outputClass k) (energy U (U.skeleton.outputClass k) (d * (q + 1))) ≤ D) :
    |predict y t (fun u => G u (base p) z) - common y t (fun u => G u (base p) z)| ≤
      lipRaw A (B * ρ ^ c) V (B * ρ ^ c) ((B * ρ ^ c)⁻¹ / 2) q * (B * ρ ^ c) * D *
        (2 * ρ * √(B * ρ ^ c) / √(width y.i (U.skeleton.outputClass k))) := by
  have hρ0 : 0 < ρ := zero_lt_one.trans_le hρ
  have hBρ : 0 < B * ρ ^ c := by positivity
  have hl : 0 < (B * ρ ^ c)⁻¹ / 2 := by positivity
  have hw := width_pos y.i (U.skeleton.outputClass k)
  have hς0 : 0 ≤ 2 * ρ * √(B * ρ ^ c) / √(width y.i (U.skeleton.outputClass k)) := by positivity
  have hA := hG.nonneg
  have hD0 : 0 ≤ D := (emp_energy_nonneg y _ _).trans hD
  have hRHS : 0 ≤ lipRaw A (B * ρ ^ c) V (B * ρ ^ c) ((B * ρ ^ c)⁻¹ / 2) q * (B * ρ ^ c) * D *
      (2 * ρ * √(B * ρ ^ c) / √(width y.i (U.skeleton.outputClass k))) :=
    mul_nonneg (mul_nonneg (mul_nonneg (lipRaw_nonneg hA hV hBρ.le hBρ.le hl q) hBρ.le) hD0) hς0
  rcases (h.pivot_nonneg hk y.i.val).lt_or_eq with hP | hP
  · have hf : Test U (U.skeleton.outputClass k) A q (fun u => G u (base p) z) :=
      ⟨hrd, ((hG.at (base p) hz).meas), (hG.at (base p) hz).growth⟩
    refine leverage_gap ht hA hf hd hV hv hr.slope_ctl hl ?_ hr.scale_ctl hς
      (fun j => StepRecord.proj_le h hk ht hsz hρ hr hdf hε j) hD
    have := hr.scale_inv (hr.pos.mpr hP)
    linarith
  · have hs := hdg hP.symm
    have hf : Reads U (U.skeleton.outputClass k) (smoothed U t (slopeHat y t) (scaleHat y) fun u => G u (base p) z) :=
      hrd.kernel (fun u v huv => congrArg (slopeHat y t * ·) (ht.read u v huv)) _
    rw [predict_eq_common_dead hf hs.1 hs.2, sub_self, abs_zero]
    exact hRHS

end TensorEngine.DyckTracking
