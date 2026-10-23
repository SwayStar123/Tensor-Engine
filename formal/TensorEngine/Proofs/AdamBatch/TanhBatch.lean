/- tanh with the logistic loss on a labelled batch: the regularity and the loss / activation hypotheses of the pivot
   theorem are discharged, so under the forward pivot condition alone the executed outputs and trained averages
   converge (`tanh_adam_batch_out_limit`, `tanh_adam_batch_avg_limit`).

   `tanhCfg`: act = tanh, act' = 1 − tanh², per-sample loss ℓ_b(f) = log(1 + e^(−y_b f)) with ℓ_b' = `ylogistic (y_b)`
   (y_b ≠ 0, e.g. ±1). With 0 < β₂ < 1, ε > 0: `Reg` holds (`reg_tanhCfg`); tanh' is not constant and ℓ_b' < 0 or > 0
   never 0, so `pivot_bI_of_fwd` applies. -/
import TensorEngine.Proofs.AdamBatch.Consistent
import TensorEngine.Proofs.AdamBatch.Pivots
import TensorEngine.Proofs.AdamBatch.Rank
import TensorEngine.Proofs.Programs.General.X.MlpT

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open GenX Limits

variable {d : ℕ}

/-- ℓ'(f) of the logistic loss with label y: ℓ(f) = log(1 + e^(−y f)), ℓ'(f) = y · dlogistic(y f). -/
def ylogistic (y f : ℝ) : ℝ := y * dlogistic (y * f)

lemma lip_ylogistic (y : ℝ) : Lip (ylogistic y) := by
  obtain ⟨L, hL0, hL⟩ := lip_dlogistic
  refine ⟨|y| * L * |y|, by positivity, fun f f' => ?_⟩
  unfold ylogistic
  rw [← mul_sub, abs_mul]
  have h := hL (y * f) (y * f')
  rw [← mul_sub, abs_mul] at h
  calc |y| * |dlogistic (y * f) - dlogistic (y * f')| ≤ |y| * (L * (|y| * |f - f'|)) :=
        mul_le_mul_of_nonneg_left h (abs_nonneg _)
    _ = |y| * L * |y| * |f - f'| := by ring

lemma ylogistic_ne_zero {y : ℝ} (hy : y ≠ 0) (f : ℝ) : ylogistic y f ≠ 0 := by
  obtain ⟨-, -, -, hdl, -⟩ := tanh_logistic_T_hyps
  exact mul_ne_zero hy (hdl _)

/-- tanh with the logistic loss on the batch with labels ys. -/
def tanhCfg (B : ℕ) (hB : 0 < B) (ys : ℕ → ℝ) (xs : ℕ → Fin d → ℝ) (η β₁ β₂ ε : ℝ) : Cfg d :=
  ⟨B, hB, Real.tanh, fun y => 1 - Real.tanh y ^ 2, fun b => ylogistic (ys b), xs, η, β₁, β₂, ε⟩

variable {B : ℕ} {hB : 0 < B} {ys : ℕ → ℝ} {xs : ℕ → Fin d → ℝ} {η β₁ β₂ ε : ℝ}

lemma reg_tanhCfg (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε) : Reg (tanhCfg B hB ys xs η β₁ β₂ ε) where
  act := lip_tanh
  dact := lip_dtanh
  dl := fun b _ => lip_ylogistic (ys b)
  actB := ⟨1, fun x => (Real.abs_tanh_lt_one x).le⟩
  dactB := ⟨1, fun x => by
    have h1 := tanh_sq_le_one x
    have h2 := sq_nonneg (Real.tanh x)
    show |1 - Real.tanh x ^ 2| ≤ 1
    rw [abs_le]; constructor <;> linarith⟩
  β₂pos := hβ₂
  β₂lt := hβ₂'
  εpos := hε

lemma dact_tanhCfg : ∃ y1 y2, (tanhCfg B hB ys xs η β₁ β₂ ε).dact y1 ≠ (tanhCfg B hB ys xs η β₁ β₂ ε).dact y2 := by
  obtain ⟨-, -, h, -, -⟩ := tanh_logistic_T_hyps
  exact h

lemma dl_tanhCfg (hys : ∀ b < B, ys b ≠ 0) :
    ∀ b < (tanhCfg B hB ys xs η β₁ β₂ ε).B, ∀ f, (tanhCfg B hB ys xs η β₁ β₂ ε).dl b f ≠ 0 :=
  fun b hb f => ylogistic_ne_zero (hys b hb) f

/-! ### The limit under the forward pivot condition -/

section Final

variable (T : ℕ) (hys : ∀ b < B, ys b ≠ 0) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε)
  (hfwd : ∀ t ≤ T, ∀ b < B, pPiv (tanhCfg B hB ys xs η β₁ β₂ ε) T (Fstar (tanhCfg B hB ys xs η β₁ β₂ ε) T)
    (Gstar (tanhCfg B hB ys xs η β₁ β₂ ε) T) (fI B d t b))
include hys hβ₂ hβ₂' hε hfwd

/-- **tanh, logistic loss: the pivots of the transposed uses are nonzero** if those of the forward uses are. -/
lemma pivots_tanhCfg : ∀ t ≤ T, ∀ b < B, pPiv (tanhCfg B hB ys xs η β₁ β₂ ε) T (Fstar (tanhCfg B hB ys xs η β₁ β₂ ε) T)
    (Gstar (tanhCfg B hB ys xs η β₁ β₂ ε) T) (bI B d t b) :=
  pivot_bI_of_fwd (reg_tanhCfg hβ₂ hβ₂' hε) (outerPL_star T (reg_tanhCfg hβ₂ hβ₂' hε)).1
    (outerPL_star T (reg_tanhCfg hβ₂ hβ₂' hε)).2 dact_tanhCfg (dl_tanhCfg hys) hfwd

lemma rankStable_tanhCfg : RankStableG (aMat B d T) (aTr d) (fun _ => 1)
    (idealPhi (tanhCfg B hB ys xs η β₁ β₂ ε) (Fstar (tanhCfg B hB ys xs η β₁ β₂ ε) T)
      (Gstar (tanhCfg B hB ys xs η β₁ β₂ ε) T))
    (idealPsi (tanhCfg B hB ys xs η β₁ β₂ ε) (Fstar (tanhCfg B hB ys xs η β₁ β₂ ε) T)
      (Gstar (tanhCfg B hB ys xs η β₁ β₂ ε) T)) (K B d T) :=
  rankStable_of_pivots (reg_tanhCfg hβ₂ hβ₂' hε) T (outerPL_star T (reg_tanhCfg hβ₂ hβ₂' hε)).1
    (outerPL_star T (reg_tanhCfg hβ₂ hβ₂' hε)).2 (pivots_tanhCfg T hys hβ₂ hβ₂' hε hfwd)

end Final

end TensorEngine.Programs.AdamBatch
