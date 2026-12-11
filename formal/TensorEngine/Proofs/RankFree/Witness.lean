-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.Embedding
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

/-- The counterexample's input that actually uses its mean in the second MatMul. -/
def inexactWitness : Program 1 3 1 :=
  { feedbackWitness with
    φ := fun k (u, θ) => if k = 0 then 1 else if k = 1 then 1 + eg θ 0 * eg u 0 else eg u 1 }

/-- The erratum's three-use program satisfies all five requirements of clause (iv). -/
lemma single_pivot_instance :
    inexactWitness.Mixed Set.univ ∧ inexactWitness.SinglePivot Set.univ 1 2 := by
  sorry

lemma inexact_witness_first_uses (k : ℕ) (hk : k < 2) :
    ∀ t, ¬ inexactWitness.opp t k := by
  sorry

lemma inexact_witness_test :
    Admissible Set.univ 1 (fun v : Row 3 × Row (count 1 inexactWitness.stage 3) => v.1 2) (inexactWitness.law 3) (fun l => inexactWitness.star 3 l) := by
  sorry

lemma mixed_growth_rate_instance :
    inexactWitness.Mixed Set.univ ∧ (∀ k < 3, k ∈ (Set.univ : Set ℕ) → inexactWitness.admits Set.univ k) ∧
      Admissible Set.univ 1 (fun v : Row 3 × Row (count 1 inexactWitness.stage 3) => v.1 2) (inexactWitness.law 3) (fun l => inexactWitness.star 3 l) := by
  refine ⟨single_pivot_instance.1, ?_, ?_⟩
  · intro k hk _
    by_cases h : k = 2
    · subst k
      exact Or.inr (Or.inr (Or.inr ⟨1, single_pivot_instance.2⟩))
    · exact Or.inl (inexact_witness_first_uses k (by omega))
  · exact inexact_witness_test

/-- Selected coordinate 0 supplies the polynomial factor and unselected 1 supplies α = 1/2. -/
def mixedTermWitness : Program 2 3 1 where
  mat := fun k => if k = 1 then 1 else 0
  tr := fun _ => false
  stage := fun _ => 1
  ordered := fun _ _ _ => le_rfl
  terminal := fun _ _ => by decide
  φ := fun k (u, _) => if k < 2 then 1 else eg u 0 * √|eg u 1|
  scalar := fun _ => .inl fun (u, _) => eg u 0

lemma mixed_term_instance :
    mixedTermWitness.Mixed ({0, 2} : Set ℕ) ∧
      (∀ k < 3, k ∈ ({0, 2} : Set ℕ) → mixedTermWitness.admits ({0, 2} : Set ℕ) k) ∧
      MixedGrowth ({0, 2} : Set ℕ) 2 (mixedTermWitness.φ 2) (fun l => mixedTermWitness.star 2 l) := by
  sorry

/-- A genuinely quadratic moment, outside degree-zero joint PL. -/
def quadraticMomentWitness : Program 1 3 1 :=
  { feedbackWitness with scalar := fun _ => .inl fun (u, _) => (eg u 0) ^ 2 }

lemma local_joint_pl_degree_one_instance :
    quadraticMomentWitness.gatePL 1 ∧ quadraticMomentWitness.scalarPL 1 ∧
      ¬ quadraticMomentWitness.scalarPL 0 := by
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
