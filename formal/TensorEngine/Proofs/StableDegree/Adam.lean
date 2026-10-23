/- Degree p test functions for the executed Adam network (round 4).

   Round 3 (`adam_net_avg_limit`): under the pivot condition (the ideal program is rank stable) every degree-1
   average of the executed network's trained quantities (h1_t, act(h1_t), h2_t, v_t, δh2_t; e.g. ms(h1_t − h1_0) and
   ms(h2_t − h2_0), growth ‖u‖²) converges to its expectation under the limit rows. Here: every degree-p average
   converges if and only if the (p+1)-th powers of the selected executed quantities are empirically uniformly
   integrable (`adam_net_avg_degree`); the limit row map's coordinates are pseudo-Lipschitz (`limit_row_pl`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Adam.Limit
import TensorEngine.Proofs.StableDegree.Upgrade

open MeasureTheory ProbabilityTheory Filter Topology Finset

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.StableDeg

open Limits (PseudoLipschitz)

section Limit

variable {c : AdamMlp.Cfg} (hc : AdamMlp.Reg c) (T : ℕ) {Fs Gs : AdamMlp.OuterFns} (hF : AdamMlp.OuterPL Fs)
  (hG : AdamMlp.OuterPL Gs)

include hc hF hG

/-- A row functional that is pseudo-Lipschitz through the ideal events is a pseudo-Lipschitz function of the
    Gaussian row ξ at the limit rows (`uStar`, `zStar`). -/
lemma limit_row_pl (q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ) (hq : AdamMlp.IdealPL c Fs Gs q) :
    ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (fun ξ => q (AdamMlp.uStar c T Fs Gs ξ) (AdamMlp.zStar c T Fs Gs ξ)) L p := by
  set θ := GenX.thetaStarG (AdamMlp.aMat T) AdamMlp.aTr (fun _ => 1) (AdamMlp.idealPhi c Fs Gs)
    (AdamMlp.idealPsi c Fs Gs) (AdamMlp.K T) (AdamMlp.K T) with hθ
  set H : (Fin (AdamMlp.K T + AdamMlp.K T) → ℝ) → ℝ := fun v => q (eg fun j : Fin (AdamMlp.K T) => v (Fin.natAdd (AdamMlp.K T) j))
    (AdamMlp.idealZ c Fs Gs (eg fun j : Fin (AdamMlp.K T) => v (Fin.natAdd (AdamMlp.K T) j))
      (eg fun j : Fin (AdamMlp.K T) => v (Fin.castAdd (AdamMlp.K T) j))) with hH
  have hHp : GenX.Plx H := hq (AdamMlp.K T)
  obtain ⟨LH, pH, hHpl⟩ := hHp.pl
  have hφ := AdamMlp.jointPL_idealPhi hc hF hG
  have hzc : ∀ b : Fin (AdamMlp.K T), LocPL (Θ := ℝ) (K := AdamMlp.K T)
      (fun _ ξ => GenX.zG (AdamMlp.aMat T) AdamMlp.aTr (fun _ => 1) (AdamMlp.idealPhi c Fs Gs) (AdamMlp.K T) θ ξ b) 0 := by
    intro b
    obtain ⟨L, p, h⟩ := (GenX.locPL_stGM (AdamMlp.aMat T) AdamMlp.aTr (fun _ => 1) (AdamMlp.idealPhi c Fs Gs) hφ
      (AdamMlp.K T) θ b 0).pl_at
    exact LocPL.of_pl h
  have hcomp := LocPL.comp_pl hHpl (θ₀ := (0 : ℝ)) (K := AdamMlp.K T)
    (F := fun j (_ : ℝ) ξ => (Fin.append (fun b : Fin (AdamMlp.K T) => GenX.pg θ 4 b b)
      (GenX.zG (AdamMlp.aMat T) AdamMlp.aTr (fun _ => 1) (AdamMlp.idealPhi c Fs Gs) (AdamMlp.K T) θ ξ)) j)
    (fun j => by
      induction j using Fin.addCases with
      | left j' => simp only [Fin.append_left]; exact LocPL.const _
      | right j' => simp only [Fin.append_right]; exact hzc j')
  obtain ⟨L, p, h⟩ := hcomp.pl_at
  refine ⟨L, p, ?_⟩
  have hm : (eg fun j : Fin (AdamMlp.K T) => GenX.pg θ 4 j j) = AdamMlp.mStar c T Fs Gs := by
    funext b
    unfold eg AdamMlp.mStar AdamMlp.thStar
    split_ifs with hb
    · rfl
    · unfold GenX.pg; rw [dif_neg hb]
  have he : (fun ξ => q (AdamMlp.uStar c T Fs Gs ξ) (AdamMlp.zStar c T Fs Gs ξ))
      = fun ξ => H (fun j => (Fin.append (fun b : Fin (AdamMlp.K T) => GenX.pg θ 4 b b)
        (GenX.zG (AdamMlp.aMat T) AdamMlp.aTr (fun _ => 1) (AdamMlp.idealPhi c Fs Gs) (AdamMlp.K T) θ ξ)) j) := by
    funext ξ
    simp only [hH, Fin.append_right, Fin.append_left, hm]
    rfl
  rw [he]
  exact h

end Limit

section Net

variable {c : AdamMlp.Cfg} {T : ℕ} (hc : AdamMlp.Reg c)
  (hRS : GenX.RankStableG (AdamMlp.aMat T) AdamMlp.aTr (fun _ => 1)
    (AdamMlp.idealPhi c (AdamMlp.Fstar c T) (AdamMlp.Gstar c T))
    (AdamMlp.idealPsi c (AdamMlp.Fstar c T) (AdamMlp.Gstar c T)) (AdamMlp.K T))

include hc hRS

/-- **The executed Adam network, degree p.** Under round 3's hypotheses (`Reg c`, the ideal program rank stable), for
    the selected trained quantities of the executed network after t ≤ T steps: every degree-p average converges to
    its expectation under the limit rows if and only if the (p+1)-th powers of the selected quantities are
    empirically uniformly integrable in probability. -/
theorem adam_net_avg_degree {D : ℕ} (sel : Fin D → Fin 5 × ℕ) (hsel : ∀ d, (sel d).2 ≤ T) (p : ℕ) :
    ConvDeg p (fun n Ws i d => AdamMlp.netQ c T Ws (sel d).1 (sel d).2 i)
        (fun ξ d => AdamMlp.trainQ c (sel d).1 (sel d).2
          (AdamMlp.uStar c T (AdamMlp.Fstar c T) (AdamMlp.Gstar c T) ξ)
          (AdamMlp.zStar c T (AdamMlp.Fstar c T) (AdamMlp.Gstar c T) ξ))
      ↔ TailUI (p + 1) (fun n Ws i d => AdamMlp.netQ c T Ws (sel d).1 (sel d).2 i) := by
  have hF := (AdamMlp.outerPL_star T hc).1
  have hG := (AdamMlp.outerPL_star T hc).2
  have hZ : ∀ d, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (fun ξ => AdamMlp.trainQ c (sel d).1 (sel d).2
      (AdamMlp.uStar c T (AdamMlp.Fstar c T) (AdamMlp.Gstar c T) ξ)
      (AdamMlp.zStar c T (AdamMlp.Fstar c T) (AdamMlp.Gstar c T) ξ)) L p := fun d =>
    limit_row_pl hc T hF hG _ (AdamMlp.idealPL_of_gen hc hF hG (AdamMlp.genPL_trainQ hc _ _))
  have h1 : ConvDeg 1 (fun n Ws i d => AdamMlp.netQ c T Ws (sel d).1 (sel d).2 i)
      (fun ξ d => AdamMlp.trainQ c (sel d).1 (sel d).2
        (AdamMlp.uStar c T (AdamMlp.Fstar c T) (AdamMlp.Gstar c T) ξ)
        (AdamMlp.zStar c T (AdamMlp.Fstar c T) (AdamMlp.Gstar c T) ξ)) :=
    fun f L hf ε hε => AdamMlp.adam_net_avg_limit hc hRS sel hsel hf ε hε
  exact ⟨fun h => tailUI_of_convDeg hZ p h, fun h => convDeg_of_tailUI hZ h1 p h⟩

end Net

end TensorEngine.Programs.StableDeg
