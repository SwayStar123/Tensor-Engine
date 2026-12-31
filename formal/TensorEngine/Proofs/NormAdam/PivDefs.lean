/- The limit pivots of the uses of W in the ideal NormAdam program (`limP`, `AllPivots`; proved nonzero in
   `Pivots.lean`), and the layout of the placeholders (`aMat_notW`). The limit (`NetLimit.lean`) needs no pivots. -/
import TensorEngine.Proofs.NormAdam.Construction
import TensorEngine.Proofs.Programs.Resampling.SpecPiv

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open GenX

/-- The ideal program's layout (its limit pivots: `GenX.ParamControlled.Spec.piv`). -/
abbrev limP (c : Cfg) (T : ℕ) (Fs Gs : OuterFns) : GenX.ParamControlled.Spec (K T + 1) :=
  ⟨aMat T, aTr, fun _ => 1, idealPhi c Fs Gs, idealPsi c Fs Gs, K T⟩

/-- Every use of W the run reads has a nonzero limit pivot: fI t (t ≤ T) and bI t (t < T); `bI T`, the step-T
    backward, is unread. -/
def AllPivots (c : Cfg) (T : ℕ) (Fs Gs : OuterFns) : Prop :=
  (∀ t ≤ T, (limP c T Fs Gs).piv (fI t)) ∧ (∀ t < T, (limP c T Fs Gs).piv (bI t))

lemma aMat_notW {T k : ℕ} (hk : k < K T) (h : ¬ IsW k) : (aMat T k : ℕ) = k + 1 := by
  unfold aMat
  rw [ite_eq_right h]
  simp only
  unfold K at hk ⊢
  omega

end TensorEngine.Programs.NormAdamExec
