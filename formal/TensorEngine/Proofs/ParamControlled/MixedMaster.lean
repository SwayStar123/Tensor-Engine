-- owner: S-G5b
import TensorEngine.Proofs.ParamControlled.MixedSpecialization
import TensorEngine.Proofs.ParamControlled.Anticipative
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

set_option maxHeartbeats 1000000 in
lemma mixed_readout (hA : ClassALoc p) (S : Set ℕ) (hs : MixedStage p S p.K) (f : p.Test)
    (hf : Admissible S 1 f (fun b => p.mstar b) (p.row p.K)) :
    CvI ProbRate (matsLaw M) (p.average f) (p.expect f) := by
  let Q := productCoupling M
  have hds : DrivenStage p.noExternal Q (zeroExternal M) S p.K :=
    ⟨fun b hb => (hs.1 b hb).transport rateIdeal_probRate Q.measurable Q.marginal,
      hs.2.1.transport rateIdeal_probRate Q.measurable Q.marginal, noExternal_masked p hA hs.2.2⟩
  let g : p.noExternal.Test := fun m => f m.1
  have htest : Admissible S 1 g ((fun b => p.mstar b), 0) (p.row p.K) :=
    admissible_prod_ignore_dims hf
  have hc := driven_test_readout p.noExternal Q (zeroExternal M)
    (extLocal_of_readoutOnly p 0 hA) (zeroExternal_rate p) S hds g htest
  have hc' : CvI ProbRate (fun _ => productLaw M)
      (fun n ω => p.average f n (ω n)) (p.expect f) := hc
  have havg (n : ℕ) : Measurable (p.average f n) := by
    let pair (w : Idx M n → ℝ) : (Fin 0 → ℝ) × (Idx M n → ℝ) := (0, w)
    have hp : Measurable pair := measurable_const.prodMk measurable_id
    change Measurable ((fun x : (Fin 0 → ℝ) × (Idx M n → ℝ) =>
      p.noExternal.average g x.1 n x.2) ∘ pair)
    exact (measurable_ext_average p.noExternal (extLocal_of_readoutOnly p 0 hA) htest.1 n).comp hp
  exact cvI_of_product_marginals havg hc'

/-- P447b R3 for no external feedback: only the opposite-class pivot hypotheses in (ii). -/
theorem mixed_master (hA : ClassALoc p) (S : Set ℕ) (hS : OppCondition p S)
    (hi : ∀ a < p.K, Admissible S 2 (p.φ a) (fun b => p.mstar b) (p.row a))
    (hm : ∀ b ≤ p.K, Admissible S 1 (p.ψ b) (fun c => p.mstar c) (p.row b)) :
    MixedStage p S p.K ∧ ∀ f : p.Test, Admissible S 1 f (fun b => p.mstar b) (p.row p.K) →
      CvI ProbRate (matsLaw M) (p.average f) (p.expect f) :=
  let h := mixed_stage p hA S hS hi hm p.K le_rfl
  ⟨h, mixed_readout p hA S h⟩

#print axioms mixed_readout
#print axioms mixed_master

end TensorEngine.Programs.GenX.ParamControlled
