/- tanh with the logistic loss: every hypothesis of the NormAdam limit is discharged.

   `tanhCfg`: act = tanh, act' = 1 − tanh², ℓ' = `GenX.dlogistic`. With η ≠ 0, 0 ≤ β₁ < 1, 0 < β₂ < 1, positive
   Adam and norm epsilons and a gain that cannot reach 0 within T steps (`gain_small`: every γ ≠ 0 with a small
   enough gain learning rate, frozen included): `Reg` holds and so do the pivot conditions (`allPivots_star`; tanh
   has the zero 0), so the executed outputs and trained averages after T μP Adam steps of the RMS-normalised MLP
   converge. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import TensorEngine.Proofs.NormAdam.Pivots
import TensorEngine.Proofs.Programs.Adam.TanhAdam

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open GenX Limits

/-- tanh with the logistic loss, gain initial value γ and learning rate ηG. -/
def tanhCfg (η β₁ β₂ εA εN γ ηG : ℝ) : Cfg :=
  ⟨Real.tanh, fun y => 1 - Real.tanh y ^ 2, dlogistic, η, β₁, β₂, εA, εN, γ, ηG⟩

/-- For every γ ≠ 0 the gain hypothesis of `allPivots_star` holds for all small enough gain learning rates. -/
lemma gain_small {a : AdamMlp.Cfg} (ha : AdamMlp.Reg a) (T : ℕ) {γ : ℝ} (hγ : γ ≠ 0) :
    ∃ η₀ > 0, ∀ ηG : ℝ, |ηG| < η₀ → ∀ t ≤ T, ∀ p : Fin t → ℝ, |ηG * AdamMlp.Uf a t p| < |γ| := by
  choose B hB0 hB using fun t : Fin (T + 1) => AdamMlp.Uf_bound ha t
  set S := ∑ t, B t
  have hS : ∀ t : Fin (T + 1), B t ≤ S := fun t =>
    Finset.single_le_sum (fun t _ => hB0 t) (Finset.mem_univ t)
  have hS0 : 0 ≤ S := Finset.sum_nonneg fun t _ => hB0 t
  have hγ0 : 0 < |γ| := abs_pos.2 hγ
  refine ⟨|γ| / (S + 1), by positivity, fun ηG hη t ht p => ?_⟩
  rw [abs_mul]
  calc |ηG| * |AdamMlp.Uf a t p| ≤ |ηG| * (S + 1) :=
        mul_le_mul_of_nonneg_left (((hB ⟨t, by omega⟩ p).trans (hS _)).trans (by linarith)) (abs_nonneg _)
    _ < |γ| / (S + 1) * (S + 1) := by gcongr
    _ = |γ| := by field_simp

variable {η β₁ β₂ εA εN γ ηG : ℝ}

lemma reg_tanhCfg (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hεA : 0 < εA) (hεN : 0 < εN) :
    Reg (tanhCfg η β₁ β₂ εA εN γ ηG) :=
  have h := AdamMlp.reg_tanhCfg (η := η) (β₁ := β₁) hβ₂ hβ₂' hεA
  ⟨h.act, h.dact, h.dl, h.actB, h.dactB, hβ₂, hβ₂', hεA, hεN⟩

variable (T : ℕ) (hη : η ≠ 0) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hεA : 0 < εA)
  (hεN : 0 < εN) (hgain : ∀ t ≤ T, ∀ p : Fin t → ℝ,
    |ηG * AdamMlp.Uf (tanhCfg η β₁ β₂ εA εN γ ηG).adam t p| < |γ|)
include hη hβ₁ hβ₁' hβ₂ hβ₂' hεA hεN hgain

lemma allPivots_tanhCfg : AllPivots (tanhCfg η β₁ β₂ εA εN γ ηG) T (Fstar (tanhCfg η β₁ β₂ εA εN γ ηG) T)
    (Gstar (tanhCfg η β₁ β₂ εA εN γ ηG) T) := by
  obtain ⟨hinj, hd, hd2, hdl, -⟩ := tanh_logistic_T_hyps
  exact allPivots_star (reg_tanhCfg hβ₂ hβ₂' hεA hεN) T hη hgain (Or.inr ⟨0, Real.tanh_zero⟩) hinj hd hd2 hdl hβ₁
    hβ₁'

lemma rankStable_tanhCfg : RankStableG (aMat T) aTr (fun _ => 1)
    (idealPhi (tanhCfg η β₁ β₂ εA εN γ ηG) (Fstar (tanhCfg η β₁ β₂ εA εN γ ηG) T)
      (Gstar (tanhCfg η β₁ β₂ εA εN γ ηG) T))
    (idealPsi (tanhCfg η β₁ β₂ εA εN γ ηG) (Fstar (tanhCfg η β₁ β₂ εA εN γ ηG) T)
      (Gstar (tanhCfg η β₁ β₂ εA εN γ ηG) T)) (K T) :=
  rankStable_of_pivots (reg_tanhCfg hβ₂ hβ₂' hεA hεN) T (outerPL_star T (reg_tanhCfg hβ₂ hβ₂' hεA hεN)).1
    (outerPL_star T (reg_tanhCfg hβ₂ hβ₂' hεA hεN)).2 (allPivots_tanhCfg T hη hβ₁ hβ₁' hβ₂ hβ₂' hεA hεN hgain)

end TensorEngine.Programs.NormAdamExec
