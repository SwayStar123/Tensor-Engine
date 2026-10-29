/- The limit pivots of the uses of W in the ideal NormAdam program (`Piv`, `AllPivots`; proved nonzero in
   `Pivots.lean`), and the layout of the placeholders (`aMat_notW`). The limit (`Limit.lean`) needs no pivots. -/
import TensorEngine.Proofs.NormAdam.IdealPL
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

end TensorEngine.Programs.NormAdamExec
