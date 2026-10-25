/- tanh with the logistic loss: every hypothesis of the NormAdam limit is discharged.

   `tanhCfg`: act = tanh, act' = 1 − tanh², ℓ' = `GenX.dlogistic`. With η ≠ 0, γ ≠ 0, 0 ≤ β₁ < 1, 0 < β₂ < 1, positive
   Adam and norm epsilons: `Reg` holds and so do the pivot conditions (`allPivots_star`), so the executed outputs and
   trained averages after T μP Adam steps of the RMS-normalised MLP converge with no remaining hypothesis. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import TensorEngine.Proofs.NormAdam.Limit
import TensorEngine.Proofs.NormAdam.Pivots
import TensorEngine.Proofs.Programs.Adam.TanhAdam

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open GenX Limits

/-- tanh with the logistic loss, frozen gain γ. -/
def tanhCfg (η β₁ β₂ εA εN γ : ℝ) : Cfg :=
  ⟨Real.tanh, fun y => 1 - Real.tanh y ^ 2, dlogistic, η, β₁, β₂, εA, εN, γ⟩

variable {η β₁ β₂ εA εN γ : ℝ}

lemma reg_tanhCfg (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hεA : 0 < εA) (hεN : 0 < εN) :
    Reg (tanhCfg η β₁ β₂ εA εN γ) :=
  have h := AdamMlp.reg_tanhCfg (η := η) (β₁ := β₁) hβ₂ hβ₂' hεA
  ⟨h.act, h.dact, h.dl, h.actB, h.dactB, hβ₂, hβ₂', hεA, hεN⟩

variable (T : ℕ) (hη : η ≠ 0) (hγ : γ ≠ 0) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1)
  (hεA : 0 < εA) (hεN : 0 < εN)
include hη hγ hβ₁ hβ₁' hβ₂ hβ₂' hεA hεN

lemma allPivots_tanhCfg : AllPivots (tanhCfg η β₁ β₂ εA εN γ) T (Fstar (tanhCfg η β₁ β₂ εA εN γ) T)
    (Gstar (tanhCfg η β₁ β₂ εA εN γ) T) := by
  obtain ⟨hinj, hd, hd2, hdl, -⟩ := tanh_logistic_T_hyps
  exact allPivots_star (reg_tanhCfg hβ₂ hβ₂' hεA hεN) T hη hγ hinj hd hd2 hdl hβ₁ hβ₁'

lemma rankStable_tanhCfg : RankStableG (aMat T) aTr (fun _ => 1)
    (idealPhi (tanhCfg η β₁ β₂ εA εN γ) (Fstar (tanhCfg η β₁ β₂ εA εN γ) T) (Gstar (tanhCfg η β₁ β₂ εA εN γ) T))
    (idealPsi (tanhCfg η β₁ β₂ εA εN γ) (Fstar (tanhCfg η β₁ β₂ εA εN γ) T) (Gstar (tanhCfg η β₁ β₂ εA εN γ) T))
    (K T) :=
  rankStable_of_pivots (reg_tanhCfg hβ₂ hβ₂' hεA hεN) T (outerPL_star T (reg_tanhCfg hβ₂ hβ₂' hεA hεN)).1
    (outerPL_star T (reg_tanhCfg hβ₂ hβ₂' hεA hεN)).2 (allPivots_tanhCfg T hη hγ hβ₁ hβ₁' hβ₂ hβ₂' hεA hεN)

end TensorEngine.Programs.NormAdamExec
