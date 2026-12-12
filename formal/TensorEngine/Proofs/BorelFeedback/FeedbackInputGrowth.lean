import TensorEngine.Proofs.BorelFeedback.Pivots
import TensorEngine.Proofs.BorelFeedback.PopulationScalars

open Filter MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

variable {M L K k : ℕ} {P : Program M L}

/-- Removing not-yet-visible parameters does not increase the distance between scalar vectors. -/
lemma norm_clipScalars_sub_le (P : Program M L) (a : ℕ) (t s : Row L) :
    ‖clipScalars P a t - clipScalars P a s‖ ≤ ‖t-s‖ := by
  refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun j => ?_
  by_cases hj : P.time j ≤ a
  · simpa only [Pi.sub_apply,clipScalars,hj,if_true] using norm_le_pi_norm (t-s) j
  · simp [clipScalars,hj,norm_nonneg]

/-- An input is unchanged by deleting the parameters hidden from it. -/
lemma input_clipScalars (P : Program M L) (a : ℕ) (u : Row a) (t : Row L) :
    P.input a u (clipScalars P a t) = P.input a u t := by
  unfold Program.input
  apply congrArg (fun v => P.φ a (u,v))
  funext j
  simp [clipScalars,j.property]

lemma embed_clipScalars {dead : Set ℕ} {c : Coefficients L} (h : P.Causal c K)
    (ha : k ≤ K) (t : Row L)
    (u : Row (Fintype.card ↑(P.pos k))) (v : Row (Fintype.card ↑(P.deadAt dead k))) :
    P.embed dead c k (clipScalars P k t) u v = P.embed dead c k t u v := by
  funext i
  have hc : c i.val (clipScalars P k t) = c i.val t :=
    h i.val (i.isLt.trans_le ha) _ _ (fun j hj => by simp [clipScalars,hj.trans i.isLt.le])
  simp only [Program.embed, rebuildRow,hc]

end TensorEngine.BorelFeedback
