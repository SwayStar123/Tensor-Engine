-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.LiftedInputH1
import TensorEngine.Proofs.BorelFeedback.PolicyProjection
import TensorEngine.Proofs.BorelFeedback.Stage

open MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

variable {M L K k : ℕ} {P : Program M L} {q : StagePolicy L}

/-- The oscillation hypothesis for an earlier input survives projection from a later reduced row. -/
lemma lifted_input_admitted (h : q.Valid P K) (hk : k < K) (a : ℕ) (ha : a ≤ k) :
    q.Test P (fun x : Row k × Row L => P.inputAt a x.1 x.2) := by
  have hT : ∀ t : Row L, ‖clipScalars P a t - (P.pop a).θ‖ ≤ ‖t - (P.pop k).θ‖ := by
    rw [← clipScalars_pop P ha]
    exact fun t => norm_clipScalars_sub_le P a t (P.pop k).θ
  cases q with
  | restricted =>
    have hLift := h2b_projection (measurable_restrictPositiveRow P a k)
      (norm_restrictPositiveRow_le P a k) (reducedLaw_restrictPositiveRow h.1 ha hk.le)
      (P.restrictDeadCLM Set.univ a k) (norm_restrictDeadCLM_le P Set.univ a k)
      (surrogate_restrict P Set.univ ha) (continuous_clipScalars P a).measurable
      (clipScalars_pop P ha) hT (h.2.1 a (ha.trans_lt hk))
    change P.osc (fun x : Row k × Row L => P.inputAt a x.1 x.2)
    unfold Program.osc
    convert hLift using 1
    funext x
    change P.inputAt a (P.merge k x.1.1 x.1.2) x.2 =
      P.input a (P.merge a (P.restrictPositiveRow a k x.1.1)
        (P.restrictDeadCLM Set.univ a k x.1.2)) (clipScalars P a x.2)
    rw [Program.inputAt,dite_eq_left ha,restrRow_merge P ha,input_clipScalars]
  | hybrid dead c =>
    have hLift := h2b_projection (measurable_restrictPositiveRow P a k)
      (norm_restrictPositiveRow_le P a k) (reducedLaw_restrictPositiveRow h.standing ha hk.le)
      (P.restrictDeadCLM dead a k) (norm_restrictDeadCLM_le P dead a k)
      (surrogate_restrict P dead ha) (continuous_clipScalars P a).measurable
      (clipScalars_pop P ha) hT (h.integrands.1 a (ha.trans_lt hk))
    change P.deadOsc dead c (fun x : Row k × Row L => P.inputAt a x.1 x.2)
    unfold Program.deadOsc
    convert hLift using 1
    funext x
    change P.inputAt a (P.embed dead c k x.2 x.1.1 x.1.2) x.2 =
      P.input a (P.embed dead c a (clipScalars P a x.2) (P.restrictPositiveRow a k x.1.1)
        (P.restrictDeadCLM dead a k x.1.2)) (clipScalars P a x.2)
    rw [Program.inputAt,dite_eq_left ha,restrRow_embed P dead c ha,
      embed_clipScalars h.causal (ha.trans hk.le),input_clipScalars]

end TensorEngine.BorelFeedback
