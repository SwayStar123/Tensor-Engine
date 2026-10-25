/- Rank stability of the ideal NormAdam program from the pivots of the uses of W.

   Unlike `AdamMlp` (whose forward inputs x1_t read no moments), the normalised forward input x1_t = γ act(h1_t) s(μ_t)
   reads the moment μ_t, so the forward uses are not moment-free and need their pivots too. The placeholders (input 1,
   each its own matrix) are moment-free and first of their class, so `RankStableG` follows from nonzero limit pivots
   of the forward uses fI t (t ≤ T) and transposed uses bI t (t < T) (`rankStable_of_pivots`, via
   `GenX.rankStableG_of_degMomentFree`). -/
import TensorEngine.Proofs.NormAdam.Exec
import TensorEngine.Proofs.NormAdam.IdealPL
import TensorEngine.Proofs.Programs.Degenerate.Rank
import TensorEngine.Proofs.Programs.General.Algebra

open MeasureTheory

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open GenX

/-- The limit pivot of instruction u at its own stage is nonzero. -/
abbrev Piv (c : Cfg) (T : ℕ) (Fs Gs : OuterFns) (u : ℕ) : Prop :=
  cholRec (cls (aMat T) aTr) (GenX.gramG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) u
    (GenX.thetaStarG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T) u)) u u ≠ 0

/-- Every use of W in the program has a nonzero limit pivot: fI t (t ≤ T) and bI t (t < T). -/
def AllPivots (c : Cfg) (T : ℕ) (Fs Gs : OuterFns) : Prop :=
  (∀ t ≤ T, Piv c T Fs Gs (fI t)) ∧ (∀ t < T, Piv c T Fs Gs (bI t))

lemma aMat_notW {T k : ℕ} (hk : k < K T) (h : ¬ IsW k) : (aMat T k : ℕ) = k + 1 := by
  unfold aMat
  rw [if_neg h]
  simp only
  unfold K at hk ⊢
  omega

/-- A placeholder (not a use of W) is the only instruction of its class. -/
lemma cls_notW {T s u : ℕ} (hs : s < u) (hu : u < K T) (hW : ¬ IsW u)
    (hcl : cls (aMat T) aTr s = cls (aMat T) aTr u) : False := by
  obtain ⟨hm, -⟩ := (cls_eq_iff (aMat T) aTr).1 hcl
  have hm' := congrArg Fin.val hm
  rw [aMat_notW hu hW] at hm'
  by_cases hWs : IsW s
  · unfold aMat at hm'
    rw [if_pos hWs] at hm'
    simp at hm'
  · rw [aMat_notW (hs.trans hu) hWs] at hm'
    omega

lemma momentFree_notW (c : Cfg) (Fs Gs : OuterFns) {k : ℕ} (hW : ¬ IsW k) : MomentFreeAt (idealPhi c Fs Gs) k := by
  intro m m' u
  unfold idealPhi phiRow IsW at *
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega)]

/-- **RankStableG of the ideal NormAdam program from the pivots of the uses of W.** -/
theorem rankStable_of_pivots {c : Cfg} (hc : Reg c) (T : ℕ) {Fs Gs : OuterFns} (hF : AdamMlp.OuterPL Fs)
    (hG : AdamMlp.OuterPL Gs) (hP : AllPivots c T Fs Gs) :
    RankStableG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T) := by
  refine rankStableG_of_degMomentFree (aMat T) aTr (fun _ => 1) (jointPL_idealPhi hc hF hG)
    (jointPL_idealPsi hc hF hG) (K T) fun u hu h0 => ?_
  by_cases hW : IsW u
  · exfalso
    rcases hW.2 with h | h
    · have hut : u = fI ((u - 2) / 5) := by unfold fI; have := hW.1; omega
      refine hP.1 ((u - 2) / 5) (by unfold K at hu; omega) ?_
      rw [← hut]; exact h0
    · have hut : u = bI ((u - 2) / 5) := by unfold bI; have := hW.1; omega
      refine hP.2 ((u - 2) / 5) (by unfold K at hu; omega) ?_
      rw [← hut]; exact h0
  · exact ⟨momentFree_notW c Fs Gs hW, fun s hs hcl => (cls_notW hs hu hW hcl).elim⟩

end TensorEngine.Programs.NormAdamExec
