/- sigmoid with the logistic loss: an act without a zero meets every hypothesis of the NormAdam limit.

   `sigmoidCfg`: act = σ, act' = σ (1 − σ), ℓ' = `GenX.dlogistic`. With η ≠ 0, γ ≠ 0, any gain learning rate ηG,
   0 ≤ β₁ < 1, 0 < β₂ < 1, positive Adam and norm epsilons: `Reg` holds and so do the pivot conditions
   (`allPivots_star`: σ is injective, σ (1 − σ) is never 0 and not constant), although σ > 0 everywhere. -/
import TensorEngine.Proofs.Coefficients.ActSups
import TensorEngine.Proofs.NormAdam.Pivots

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open GenX

/-- sigmoid with the logistic loss, gain initial value γ and learning rate ηG. -/
def sigmoidCfg (η β₁ β₂ εA εN γ ηG : ℝ) : NormAdam.Cfg :=
  ⟨Real.sigmoid, fun y => Real.sigmoid y * (1 - Real.sigmoid y), dlogistic, η, β₁, β₂, εA, εN, γ, ηG⟩

lemma sigmoidVjp_one (x : ℝ) : Ops.sigmoidVjp 1 x = Real.sigmoid x * (1 - Real.sigmoid x) := by
  rw [Ops.sigmoidVjp_real]
  ring

/-- σ is Lipschitz with |σ| ≤ 1; σ' = σ (1 − σ) is Lipschitz, |σ'| ≤ 1/4, never 0 and not constant. -/
lemma sigmoid_hyps :
    Lip Real.sigmoid ∧ Lip (fun y => Real.sigmoid y * (1 - Real.sigmoid y)) ∧ (∀ x, |Real.sigmoid x| ≤ 1) ∧
      (∀ x, |Real.sigmoid x * (1 - Real.sigmoid x)| ≤ 1 / 4) ∧ (∀ x, Real.sigmoid x * (1 - Real.sigmoid x) ≠ 0) ∧
      ∃ y1 y2, Real.sigmoid y1 * (1 - Real.sigmoid y1) ≠ Real.sigmoid y2 * (1 - Real.sigmoid y2) := by
  have hB : ∀ x, |Real.sigmoid x * (1 - Real.sigmoid x)| ≤ 1 / 4 := fun x => by
    rw [← sigmoidVjp_one]
    exact Coefficients.sigmoid_sups.2.1 x
  refine ⟨⟨1 / 4, by norm_num, fun x y => Coefficients.lip_of_deriv Real.hasDerivAt_sigmoid hB x y⟩,
    ⟨1 / 10, by norm_num, fun x y => ?_⟩, fun x => abs_le.2 ⟨by linarith [Real.sigmoid_pos x],
      (Real.sigmoid_lt_one x).le⟩, hB, fun x => mul_ne_zero (Real.sigmoid_pos x).ne'
      (sub_pos.2 (Real.sigmoid_lt_one x)).ne', ⟨0, 1, fun h => ?_⟩⟩
  · have := Coefficients.sigmoid_sups.2.2 x y
    rwa [sigmoidVjp_one, sigmoidVjp_one] at this
  · rw [Real.sigmoid_zero] at h
    have h1 : Real.sigmoid 1 = 2⁻¹ := by nlinarith [sq_nonneg (Real.sigmoid 1 - 2⁻¹)]
    exact one_ne_zero (Real.sigmoid_injective (h1.trans Real.sigmoid_zero.symm))

variable {η β₁ β₂ εA εN γ ηG : ℝ}

lemma reg_sigmoidCfg (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hεA : 0 < εA) (hεN : 0 < εN) :
    Reg (sigmoidCfg η β₁ β₂ εA εN γ ηG) :=
  have h := sigmoid_hyps
  reg_ofNet_iff.2 ⟨⟨h.1, h.2.1, lip_dlogistic, ⟨1, h.2.2.1⟩, ⟨1 / 4, h.2.2.2.1⟩, hβ₂, hβ₂', hεA⟩, hεN⟩

variable (T : ℕ) (hη : η ≠ 0) (hγ : γ ≠ 0) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1)
  (hεA : 0 < εA) (hεN : 0 < εN)
include hη hγ hβ₁ hβ₁' hβ₂ hβ₂' hεA hεN

lemma allPivots_sigmoidCfg : AllPivots (sigmoidCfg η β₁ β₂ εA εN γ ηG) T
    (Fstar (sigmoidCfg η β₁ β₂ εA εN γ ηG) T) (Gstar (sigmoidCfg η β₁ β₂ εA εN γ ηG) T) := by
  obtain ⟨-, -, -, -, hd, hd2⟩ := sigmoid_hyps
  exact allPivots_star (reg_sigmoidCfg hβ₂ hβ₂' hεA hεN) T hη hγ Real.sigmoid_injective hd hd2
    dlogistic_ne_zero hβ₁ hβ₁'

lemma rankStable_sigmoidCfg : RankStableG (aMat T) aTr (fun _ => 1)
    (idealPhi (sigmoidCfg η β₁ β₂ εA εN γ ηG) (Fstar (sigmoidCfg η β₁ β₂ εA εN γ ηG) T)
      (Gstar (sigmoidCfg η β₁ β₂ εA εN γ ηG) T))
    (idealPsi (sigmoidCfg η β₁ β₂ εA εN γ ηG) (Fstar (sigmoidCfg η β₁ β₂ εA εN γ ηG) T)
      (Gstar (sigmoidCfg η β₁ β₂ εA εN γ ηG) T)) (K T) :=
  rankStable_of_pivots (reg_sigmoidCfg hβ₂ hβ₂' hεA hεN) T (outerPL_star T (reg_sigmoidCfg hβ₂ hβ₂' hεA hεN)).1
    (outerPL_star T (reg_sigmoidCfg hβ₂ hβ₂' hεA hεN)).2 (allPivots_sigmoidCfg T hη hγ hβ₁ hβ₁' hβ₂ hβ₂' hεA hεN)

end TensorEngine.Programs.NormAdamExec
