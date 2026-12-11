-- owner: S-G5b
import TensorEngine.Proofs.ParamControlled.MixedSpecialization
import TensorEngine.Proofs.Programs.Degenerate.FrozenLimit
import TensorEngine.Proofs.Programs.NoRank.Zdot

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NoRank

variable {M : ℕ} (p : Spec M)

lemma mixed_stage (hA : ClassALoc p) (S : Set ℕ) (hS : OppCondition p S)
    (hi : ∀ a < p.K, Admissible S 2 (p.φ a) (fun b => p.mstar b) (p.row a))
    (hm : ∀ b ≤ p.K, Admissible S 1 (p.ψ b) (fun c => p.mstar c) (p.row b)) :
    ∀ a ≤ p.K, MixedStage p S a := by
  intro a ha
  exact mixedStage_of_noExternal p hA ha
    (driven_stage p.noExternal (productCoupling M) (zeroExternal M)
      (extLocal_of_readoutOnly p 0 hA) (zeroExternal_rate p) S
      (noExternal_opp p hA hS) (noExternal_prefixFree p S)
      (fun b hb => admissible_prod_ignore (hi b hb))
      (fun b hb => admissible_prod_ignore (hm b hb)) a ha)

lemma mixed_readout (hA : ClassALoc p) (S : Set ℕ) (hs : MixedStage p S p.K) (f : p.Test)
    (hf : Admissible S 1 f (fun b => p.mstar b) (p.row p.K)) :
    CvI ProbRate (matsLaw M) (p.average f) (p.expect f) := by
  sorry

/-- P447b R3 for no external feedback: only the opposite-class pivot hypotheses in (ii). -/
theorem mixed_master (hA : ClassALoc p) (S : Set ℕ) (hS : OppCondition p S)
    (hi : ∀ a < p.K, Admissible S 2 (p.φ a) (fun b => p.mstar b) (p.row a))
    (hm : ∀ b ≤ p.K, Admissible S 1 (p.ψ b) (fun c => p.mstar c) (p.row b)) :
    MixedStage p S p.K ∧ ∀ f : p.Test, Admissible S 1 f (fun b => p.mstar b) (p.row p.K) →
      CvI ProbRate (matsLaw M) (p.average f) (p.expect f) :=
  let h := mixed_stage p hA S hS hi hm p.K le_rfl
  ⟨h, mixed_readout p hA S h⟩

end TensorEngine.Programs.GenX.ParamControlled
