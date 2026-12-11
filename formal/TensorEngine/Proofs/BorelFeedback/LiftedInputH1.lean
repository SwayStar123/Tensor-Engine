-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.H1Projection
import TensorEngine.Proofs.BorelFeedback.FeedbackInputGrowth
import TensorEngine.Proofs.BorelFeedback.FrozenPopulation

open Finset MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

variable {M L K k : ℕ} {P : Program M L} {c : Coefficients L}

/-- The earlier reduced marginal is the pushforward of the later one by coordinate restriction. -/
lemma reducedLaw_restrictPositiveRow (h : Standing P K) {a : ℕ}
    (hak : a ≤ k) (hk : k ≤ K) :
    (P.reducedLaw k).map (P.restrictPositiveRow a k) = P.reducedLaw a := by
  unfold Program.reducedLaw
  rw [Measure.map_map (measurable_restrictPositiveRow P a k) (measurable_pick _),
    ← population_law_restrRow h hak hk, Measure.map_map (measurable_pick _) (GenX.measurable_restrRow hak)]
  exact congrArg (fun f => (P.pop k).law.map f) (funext (restrictPositiveRow_pick P hak))

private lemma deadAt_empty_row_eq_zero (P : Program M L) (j : ℕ)
    (v : Row (Fintype.card ↑(P.deadAt (∅ : Set ℕ) j))) : v = 0 := by
  have hcard : Fintype.card ↑(P.deadAt (∅ : Set ℕ) j) = 0 := by simp [Program.deadAt]
  letI : Subsingleton (Row (Fintype.card ↑(P.deadAt (∅ : Set ℕ) j))) := by
    rw [hcard]
    infer_instance
  exact Subsingleton.elim _ _

/-- Earlier exact-composed inputs pull back to the current reduced prefix, including the
    scalar projection to the original instruction. -/
lemma h1_lifted_exact_input (h : HybridHyp P K ∅ c) (hk : k ≤ K) {a : ℕ} (ha : a ≤ k) (haK : a < K) :
    H1 (P.reducedLaw k) (P.pop k).θ (P.comp c (fun x => P.inputAt a x.1 x.2)) := by
  have hF : H1 (P.reducedLaw a) (P.pop a).θ (P.comp c (P.inputTest a)) :=
    (deadOsc_empty_iff P c _).1 (h.integrands.1 a haK)
  have hdist (t : Row L) : ‖clipScalars P a t-(P.pop a).θ‖ ≤ ‖t-(P.pop k).θ‖ := by
    rw [← clipScalars_pop P ha]
    exact norm_clipScalars_sub_le P a t (P.pop k).θ
  have hLift := h1_projection (measurable_restrictPositiveRow P a k) (norm_restrictPositiveRow_le P a k)
      (reducedLaw_restrictPositiveRow h.standing ha hk) (continuous_clipScalars P a).measurable
      (clipScalars_pop P ha) hdist hF
  have he :
      P.comp c (fun x => P.inputAt a x.1 x.2) =
        fun x => P.comp c (P.inputTest a) (P.restrictPositiveRow a k x.1,clipScalars P a x.2) := by
    funext x
    let w := P.embed ∅ c k x.2 x.1 0
    let v := GenX.restrRow ha w
    have hp : pick (P.pos k) w = x.1 := pick_embed_pos _ _ _
    have hd : pick (P.deadAt (∅ : Set ℕ) k) w = 0 := pick_embed_dead _ _ _
    have hw : w = P.embed ∅ c k x.2 (pick (P.pos k) w) (pick (P.deadAt (∅ : Set ℕ) k) w) := by
      rw [hp,hd]
    have hv : v = P.embed ∅ c a x.2 (P.restrictPositiveRow a k x.1) 0 := by
      have h := restrRow_embed_of_eq ha w x.2 hw
      change v = P.embed ∅ c a x.2 (pick (P.pos a) v) (pick (P.deadAt (∅ : Set ℕ) a) v) at h
      rw [← restrictPositiveRow_pick P ha w, hp, deadAt_empty_row_eq_zero P a (pick (P.deadAt ∅ a) v)] at h
      exact h
    change P.inputAt a w x.2 =
      P.input a (P.embed ∅ c a (clipScalars P a x.2) (P.restrictPositiveRow a k x.1) 0)
        (clipScalars P a x.2)
    rw [Program.inputAt,dite_eq_left ha, embed_clipScalars h.causal (ha.trans hk), input_clipScalars]
    exact congrArg (fun v => P.input a v x.2) hv
  rw [he]
  exact hLift

end TensorEngine.BorelFeedback
