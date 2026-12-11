import TensorEngine.Proofs.RankFree.Admission
import TensorEngine.Proofs.RankFree.LocalLip

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.RankFree

/-- Same-draw witness: A1, (1 + mean(A1))A1, then Aᵀ applied to the second column. -/
def feedbackWitness : Program 1 3 1 where
  mat := fun _ => 0
  tr := fun k => k == 2
  stage := fun _ => 1
  ordered := fun _ _ _ => le_rfl
  terminal := fun _ _ => by decide
  φ := fun k (u, θ) => if k = 0 then 1 else if k = 1 then 1 + eg θ 0 else eg u 1
  scalar := fun _ => .inl fun (u, _) => eg u 0

/-- The terminal mean of the transposed use. -/
def witnessTest : Kernel 3 (count 1 feedbackWitness.stage 3) := fun (u, _) => u 2

lemma answer_moment_bound_instance :
    GenX.Meas feedbackWitness.input ∧ (∫ u, (u 0) ^ 2 ∂feedbackWitness.law 3) = 1 := by
  sorry

lemma linear_rank_free_rate_instance :
    feedbackWitness.gateCont (fun _ => 1) ∧ feedbackWitness.scalarCont (fun _ => 2) ∧
      HCont 2 witnessTest (feedbackWitness.law 3) (fun l => feedbackWitness.star 3 l) := by
  sorry

lemma all_degree_reduction_instance :
    (∃ p, feedbackWitness.gateCont p) ∧ ∃ p, feedbackWitness.scalarCont p :=
  ⟨⟨_, linear_rank_free_rate_instance.1⟩, ⟨_, linear_rank_free_rate_instance.2.1⟩⟩

lemma mixed_growth_rate_instance :
    feedbackWitness.Mixed Set.univ ∧ (∀ k < 3, k ∈ (Set.univ : Set ℕ) → feedbackWitness.admits Set.univ k) ∧
      Admissible Set.univ 1 witnessTest (feedbackWitness.law 3) (fun l => feedbackWitness.star 3 l) := by
  sorry

lemma local_joint_pl_rate_instance :
    feedbackWitness.gatePL 0 ∧ feedbackWitness.scalarPL 0 := by
  sorry

lemma local_joint_lip_rate_instance :
    feedbackWitness.gatePL 0 ∧ (∃ p, feedbackWitness.scalarCont p) :=
  ⟨local_joint_pl_rate_instance.1, ⟨_, linear_rank_free_rate_instance.2.1⟩⟩

lemma exact_opposite_rate_instance :
    feedbackWitness.Mixed Set.univ ∧ feedbackWitness.exactOpposite Set.univ ∧
      Admissible Set.univ 1 witnessTest (feedbackWitness.law 3) (fun l => feedbackWitness.star 3 l) ∧
      feedbackWitness.pivot 1 = 0 ∧ feedbackWitness.exactInput 1 := by
  sorry

end TensorEngine.Programs.RankFree
