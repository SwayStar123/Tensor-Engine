-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.GramRank
import TensorEngine.Proofs.BorelFeedback.ExactReduction
import TensorEngine.Proofs.BorelFeedback.Step

open Finset Filter MeasureTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

variable {M L K d : ℕ} {P : Program M L} {c : Coefficients L}

/-- Thm 2.4: the reconstruction uses prefix-projected scalars, lifts are extended Borel, and (2) only transfers
    assumed relations; arbitrary Borel Gram tests in the constant branch use a truncated population kernel. -/
theorem borel_feedback_rank_stability (h : HybridHyp P K ∅ c) :
    PrefixRankStable P K ∧
    (∀ (d : ℕ) (y : Row K × Row L → ℝ) (Y : Row K × Row L → Row d) (b : Row L → Row d),
      UniformRelation P c y Y b → RelationRate P y Y b) ∧
    (∀ (d r : ℕ) (Y : Row K × Row L → Row d), Measurable Y →
      (∀ j, (StagePolicy.hybrid ∅ c).Test P (fun x => Y x j)) → ∀ v : Fin r → Row L → Row d,
      KernelLifts P c Y v → LiftedGramRate P Y v) ∧
    (ConstantHyp P K → ∀ (d : ℕ) (Y : Row K → Row d), Measurable Y →
      P.badRate K fun _ => {G |
        matrixKer (empiricalGram P (fun x => Y x.1) G) ≠ borelKernel P Y ∨
        (empiricalGram P (fun x => Y x.1) G).rank ≠ d - Module.finrank ℝ (borelKernel P Y)}) := by
  have hs := feedback_prefix_induction (.hybrid ∅ c) h
  have hSeeds (j : ℕ) (hj : j < K) : SeedRates P (.hybrid ∅ c) j :=
    feedback_seed_rates h hj (hs j hj.le)
  exact ⟨rank_from_feedback h hs hSeeds, fun _ _ _ _ => relation_from_feedback h (hs K le_rfl),
    fun _ _ _ hm hg _ => lifted_gram_stability h (hs K le_rfl) hm hg,
    fun hc _ _ hm => truncated_borel_gram hc
      (feedback_prefix_induction (.hybrid ∅ (fun j _ => P.coef j)) (constant_hyp_to_hyp hc) K le_rfl) hm⟩

end TensorEngine.BorelFeedback
