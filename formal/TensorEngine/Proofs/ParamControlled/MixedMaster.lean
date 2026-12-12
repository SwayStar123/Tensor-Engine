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
  let Q := productCoupling M
  have hds : DrivenStage p.noExternal Q (zeroExternal M) S p.K :=
    ⟨fun b hb => (hs.1 b hb).transport rateIdeal_probRate Q.measurable Q.marginal,
      hs.2.1.transport rateIdeal_probRate Q.measurable Q.marginal, noExternal_masked p hA hs.2.2⟩
  have hc := driven_test_readout p.noExternal Q (zeroExternal M)
    (extLocal_of_readoutOnly p 0 hA) (zeroExternal_rate p) S hds (fun m => f m.1)
    (admissible_prod_ignore_dims hf)
  refine cvI_of_product_marginals (F := p.average f) ?_ hc
  intro n
  obtain ⟨hφ, hψ⟩ := classA_measurable_maps p hA
  have hG : Measurable (p.rows p.K n) :=
    measurable_gvarsTM p.mat p.tr p.σ (meas_xM_of_meas p.σ hφ hψ) p.K
  change Measurable (fun W => (∑ i, f (fun b : Fin (p.K+1) =>
    momF p.ψ (p.rows p.K n W) b) (p.rows p.K n W i)) / n)
  refine (Finset.measurable_sum _ fun i _ => ?_).div_const _
  exact hf.1.measurable.comp
    ((measurable_pi_iff.2 fun b => (measurable_momF_of_meas hψ b).comp hG).prodMk
      ((measurable_pi_apply i).comp hG))

/-- P447b R3 for no external feedback: only the opposite-class pivot hypotheses in (ii). -/
theorem mixed_master (hA : ClassALoc p) (S : Set ℕ) (hS : OppCondition p S)
    (hi : ∀ a < p.K, Admissible S 2 (p.φ a) (fun b => p.mstar b) (p.row a))
    (hm : ∀ b ≤ p.K, Admissible S 1 (p.ψ b) (fun c => p.mstar c) (p.row b)) :
    MixedStage p S p.K ∧ ∀ f : p.Test, Admissible S 1 f (fun b => p.mstar b) (p.row p.K) →
      CvI ProbRate (matsLaw M) (p.average f) (p.expect f) :=
  let h := mixed_stage p hA S hS hi hm p.K le_rfl
  ⟨h, mixed_readout p hA S h⟩

end TensorEngine.Programs.GenX.ParamControlled
