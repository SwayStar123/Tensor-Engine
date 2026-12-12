import TensorEngine.Proofs.ParamControlled.NoRankZdot
import TensorEngine.Proofs.Programs.Degenerate.FrozenLimit
import TensorEngine.Proofs.Programs.NoRank.Zdot

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NoRank

variable {M : ℕ} (p : Spec M)

/-- Tight moments characterize convergence and frozen-row approximation; tight Ż moments suffice. -/
theorem momBdd_characterization (hA : ClassALoc p) :
    ((LocalConclusion p ProbRate ∧ ∀ a ≤ p.K, RowsClose (matsLaw M) (p.rows a) (p.frozenRows a)) ↔
      MomBdd (p.rows p.K)) ∧ (ZdotMom p.mat p.tr (xM p.σ p.φ p.ψ) p.K → MomBdd (p.rows p.K)) :=
  ⟨⟨fun h => momBdd_of_local_tests p h.1, local_of_momBdd p hA⟩, momBdd_of_zdot_A p hA⟩

/-- If all coordinates are selected, their tight moments imply tight sup-norm moments. -/
lemma momBdd_of_masked_univ (h : MaskedMomBdd (matsLaw M) Set.univ (p.rows p.K)) :
    MomBdd (p.rows p.K) := by
  apply momBdd_of_cols p.mat p.tr (K := p.K) le_rfl (xM p.σ p.φ p.ψ)
  intro c _ r
  exact h c (Set.mem_univ _) (2 * r)

lemma opp_condition_univ (hA : ClassALoc p)
    (hO : RankStableOpp p.mat p.tr p.σ p.φ p.ψ p.K) : OppCondition p Set.univ := by
  intro c hc _ t ht hct
  refine ⟨?_, ?_⟩
  · obtain ⟨hmat, htr⟩ := (cls_eq_opp_iff p.mat p.tr).1 hct
    by_cases hz : p.pivotStar t = 0
    · exact Or.inr (hO t c ht hc hmat htr hz)
    · exact Or.inl hz
  · obtain ⟨δ, hδ, C, r, hC, hr⟩ := (hA.input t (ht.trans hc)).growth
    exact ⟨δ, hδ, C, r, hC, fun m u hm => by simpa [maskedNorm] using hr m u hm⟩

lemma opp_full_momBdd (hA : ClassALoc p) (hO : RankStableOpp p.mat p.tr p.σ p.φ p.ψ p.K) :
    MomBdd (p.rows p.K) :=
  momBdd_of_masked_univ p
    (mixed_stage p hA Set.univ (opp_condition_univ p hA hO)
      (fun a ha => all_admissible (Or.inr rfl) (hA.input a ha))
      (fun b hb => all_admissible (Or.inl rfl) (hA.moment b hb)) p.K le_rfl).2.2

/-- Only opposite-orientation reuse requires rank stability. -/
theorem opposite_master (hA : ClassALoc p) (hO : RankStableOpp p.mat p.tr p.σ p.φ p.ψ p.K) :
    MomBdd (p.rows p.K) ∧ LocalConclusion p ProbRate := by
  have h := mixed_stage p hA Set.univ (opp_condition_univ p hA hO)
    (fun a ha => all_admissible (Or.inr rfl) (hA.input a ha))
    (fun b hb => all_admissible (Or.inl rfl) (hA.moment b hb)) p.K le_rfl
  exact ⟨momBdd_of_masked_univ p h.2.2, h.1,
    fun f hf => mixed_readout p hA Set.univ h f (all_admissible (Or.inl rfl) hf)⟩

#print axioms momBdd_characterization
#print axioms opposite_master

end TensorEngine.Programs.GenX.ParamControlled
