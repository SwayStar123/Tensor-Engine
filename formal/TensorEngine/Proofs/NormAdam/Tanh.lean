/- tanh with the logistic loss.

   `tanhCfg`: act = tanh, act' = 1 − tanh², ℓ' = `GenX.dlogistic`. With 0 < β₂ < 1 and positive Adam and norm
   epsilons, `Reg` holds (`reg_tanhCfg`), so the NormAdam limit applies; with also η ≠ 0, γ ≠ 0, 0 ≤ β₁ < 1 and any
   gain learning rate ηG every limit pivot is nonzero (`allPivots_tanhCfg`; tanh has the zero 0). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import TensorEngine.Proofs.NormAdam.Pivots
import TensorEngine.Proofs.Programs.Adam.TanhAdam

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open GenX Limits

/-- tanh with the logistic loss, gain initial value γ and learning rate ηG. -/
def tanhCfg (η β₁ β₂ εA εN γ ηG : ℝ) : NormAdam.Cfg :=
  ⟨Real.tanh, fun y => 1 - Real.tanh y ^ 2, dlogistic, η, β₁, β₂, εA, εN, γ, ηG⟩

variable {η β₁ β₂ εA εN γ ηG : ℝ}

lemma reg_tanhCfg (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hεA : 0 < εA) (hεN : 0 < εN) :
    Reg (tanhCfg η β₁ β₂ εA εN γ ηG) :=
  reg_ofNet_iff.2 ⟨AdamMlp.reg_tanhCfg (η := η) (β₁ := β₁) hβ₂ hβ₂' hεA, hεN⟩

variable (T : ℕ) (hη : η ≠ 0) (hγ : γ ≠ 0) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1)
  (hεA : 0 < εA) (hεN : 0 < εN)
include hη hγ hβ₁ hβ₁' hβ₂ hβ₂' hεA hεN

lemma allPivots_tanhCfg : AllPivots (tanhCfg η β₁ β₂ εA εN γ ηG) T (Fstar (tanhCfg η β₁ β₂ εA εN γ ηG) T)
    (Gstar (tanhCfg η β₁ β₂ εA εN γ ηG) T) := by
  obtain ⟨hinj, hd, hd2, hdl, -⟩ := tanh_logistic_T_hyps
  exact allPivots_star (reg_tanhCfg hβ₂ hβ₂' hεA hεN) T hη hγ (Or.inr ⟨0, Real.tanh_zero⟩) hinj hd hd2 hdl hβ₁ hβ₁'

end TensorEngine.Programs.NormAdamExec
