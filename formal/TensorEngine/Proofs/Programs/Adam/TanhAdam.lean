/- tanh with the logistic loss: every hypothesis of the Adam limit is discharged.

   `tanhCfg`: act = tanh, act' = 1 − tanh², ℓ' = `GenX.dlogistic` (ℓ(f) = log(1 + e^(−f))). With η ≠ 0, 0 ≤ β₁ < 1,
   0 < β₂ < 1, ε > 0: `Reg` holds (`reg_tanhCfg`) and so do the pivot conditions of `pivot_bI_star` (tanh injective,
   tanh' > 0 and not constant, ℓ' < 0), so the executed outputs and trained averages after T μP Adam steps converge
   with no remaining hypothesis (`tanh_adam_out_limit`, `tanh_adam_avg_limit`). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Adam.Limit
import TensorEngine.Proofs.Programs.Adam.Pivots
import TensorEngine.Proofs.Programs.Adam.Rank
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
  exact pivot_bI_star (reg_tanhCfg hβ₂ hβ₂' hε) hη hinj hd hd2 hdl hβ₁ hβ₁' t ht

variable (T : ℕ) (hη : η ≠ 0) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε)
include hη hβ₁ hβ₁' hβ₂ hβ₂' hε

lemma rankStable_tanhCfg : RankStableG (aMat T) aTr (fun _ => 1)
    (idealPhi (tanhCfg η β₁ β₂ ε) (Fstar (tanhCfg η β₁ β₂ ε) T) (Gstar (tanhCfg η β₁ β₂ ε) T))
    (idealPsi (tanhCfg η β₁ β₂ ε) (Fstar (tanhCfg η β₁ β₂ ε) T) (Gstar (tanhCfg η β₁ β₂ ε) T)) (K T) :=
  rankStable_of_pivots (reg_tanhCfg hβ₂ hβ₂' hε) T (outerPL_star T (reg_tanhCfg hβ₂ hβ₂' hε)).1
    (outerPL_star T (reg_tanhCfg hβ₂ hβ₂' hε)).2 (pivots_tanhCfg T hη hβ₁ hβ₁' hβ₂ hβ₂' hε)

/-- **tanh, logistic loss: the executed output after t ≤ T μP Adam steps converges in probability.** -/
theorem tanh_adam_out_limit {t : ℕ} (ht : t ≤ T) :
    InProb.ToConst (M := K T + 1) (fun n Ws => netOut (tanhCfg η β₁ β₂ ε).act
        (run (tanhCfg η β₁ β₂ ε) (init (tanhCfg η β₁ β₂ ε) T Ws) t).W
        (run (tanhCfg η β₁ β₂ ε) (init (tanhCfg η β₁ β₂ ε) T Ws) t).U
        (run (tanhCfg η β₁ β₂ ε) (init (tanhCfg η β₁ β₂ ε) T Ws) t).v x0)
      (∫ ξ, vv (tanhCfg η β₁ β₂ ε) (uStar (tanhCfg η β₁ β₂ ε) T (Fstar (tanhCfg η β₁ β₂ ε) T)
          (Gstar (tanhCfg η β₁ β₂ ε) T) ξ) (zStar (tanhCfg η β₁ β₂ ε) T (Fstar (tanhCfg η β₁ β₂ ε) T)
          (Gstar (tanhCfg η β₁ β₂ ε) T) ξ) t
        * (tanhCfg η β₁ β₂ ε).act (h2 (tanhCfg η β₁ β₂ ε) (uStar (tanhCfg η β₁ β₂ ε) T (Fstar (tanhCfg η β₁ β₂ ε) T)
          (Gstar (tanhCfg η β₁ β₂ ε) T) ξ) (zStar (tanhCfg η β₁ β₂ ε) T (Fstar (tanhCfg η β₁ β₂ ε) T)
          (Gstar (tanhCfg η β₁ β₂ ε) T) ξ) t) ∂(stdPi (K T))) :=
  adam_out_limit (reg_tanhCfg hβ₂ hβ₂' hε) (rankStable_tanhCfg T hη hβ₁ hβ₁' hβ₂ hβ₂' hε) ht

/-- **tanh, logistic loss: every degree-1 pseudo-Lipschitz average of the network's trained quantities after
    t ≤ T μP Adam steps converges in probability.** -/
theorem tanh_adam_avg_limit {D : ℕ} (sel : Fin D → Fin 5 × ℕ) (hsel : ∀ d, (sel d).2 ≤ T)
    {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) :
    InProb.ToConst (M := K T + 1)
      (fun n Ws => (∑ i, f fun d => netQ (tanhCfg η β₁ β₂ ε) T Ws (sel d).1 (sel d).2 i) / n)
      (∫ ξ, f (fun d => trainQ (tanhCfg η β₁ β₂ ε) (sel d).1 (sel d).2
        (uStar (tanhCfg η β₁ β₂ ε) T (Fstar (tanhCfg η β₁ β₂ ε) T) (Gstar (tanhCfg η β₁ β₂ ε) T) ξ)
        (zStar (tanhCfg η β₁ β₂ ε) T (Fstar (tanhCfg η β₁ β₂ ε) T) (Gstar (tanhCfg η β₁ β₂ ε) T) ξ))
        ∂(stdPi (K T))) :=
  adam_net_avg_limit (reg_tanhCfg hβ₂ hβ₂' hε) (rankStable_tanhCfg T hη hβ₁ hβ₁' hβ₂ hβ₂' hε) sel hsel hf

end TensorEngine.Programs.AdamMlp
