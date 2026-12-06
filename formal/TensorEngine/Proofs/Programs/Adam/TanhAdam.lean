/- tanh with the logistic loss.

   `tanhCfg`: act = tanh, act' = 1 − tanh², ℓ' = `GenX.dlogistic` (ℓ(f) = log(1 + e^(−f))). With 0 < β₂ < 1, ε > 0,
   `Reg` holds (`reg_tanhCfg`), so the Adam limit applies; with also η ≠ 0, 0 ≤ β₁ < 1 the transposed limit pivots
   are nonzero (`pivots_tanhCfg`: tanh injective, tanh' > 0 and not constant, ℓ' < 0). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Adam.Pivots
import TensorEngine.Proofs.Programs.General.X.MlpT

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamMlp

open GenX Limits

/-- tanh with the logistic loss. -/
def tanhCfg (η β₁ β₂ ε : ℝ) : Cfg := ⟨Real.tanh, fun y => 1 - Real.tanh y ^ 2, dlogistic, η, β₁, β₂, ε⟩

variable {η β₁ β₂ ε : ℝ}

lemma reg_tanhCfg (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε) : Reg (tanhCfg η β₁ β₂ ε) where
  act := lip_tanh
  dact := lip_dtanh
  dl := lip_dlogistic
  actB := ⟨1, fun x => (Real.abs_tanh_lt_one x).le⟩
  dactB := ⟨1, fun x => by
    have h1 := tanh_sq_le_one x
    have h2 := sq_nonneg (Real.tanh x)
    show |1 - Real.tanh x ^ 2| ≤ 1
    rw [abs_le]; constructor <;> linarith⟩
  β₂pos := hβ₂
  β₂lt := hβ₂'
  εpos := hε

lemma pivots_tanhCfg (T : ℕ) (hη : η ≠ 0) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1)
    (hε : 0 < ε) (t : ℕ) (ht : t < T) :
    cholRec (cls (aMat T) aTr) (GenX.gramG (aMat T) aTr (fun _ => 1)
      (idealPhi (tanhCfg η β₁ β₂ ε) (Fstar (tanhCfg η β₁ β₂ ε) T) (Gstar (tanhCfg η β₁ β₂ ε) T)) (bI t)
      (GenX.thetaStarG (aMat T) aTr (fun _ => 1)
        (idealPhi (tanhCfg η β₁ β₂ ε) (Fstar (tanhCfg η β₁ β₂ ε) T) (Gstar (tanhCfg η β₁ β₂ ε) T))
        (idealPsi (tanhCfg η β₁ β₂ ε) (Fstar (tanhCfg η β₁ β₂ ε) T) (Gstar (tanhCfg η β₁ β₂ ε) T)) (K T) (bI t)))
      (bI t) (bI t) ≠ 0 := by
  obtain ⟨hinj, hd, hd2, hdl, -⟩ := tanh_logistic_T_hyps
  exact pivot_bI_star (reg_tanhCfg hβ₂ hβ₂' hε) hη hinj hd hd2 (fun _ _ => hdl _) hβ₁ hβ₁' t ht

end TensorEngine.Programs.AdamMlp
