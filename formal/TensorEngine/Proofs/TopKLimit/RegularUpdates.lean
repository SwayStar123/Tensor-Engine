/- Assemble the regular update maps of a one-layer MoE. -/
import TensorEngine.Generated.TopKLimit
import TensorEngine.Proofs.Programs.UpdateMap.Instances

noncomputable section

namespace TensorEngine

open Programs TopKLimit

/-- Which optimizer updates satisfy R, and why entrywise matrix Adam does not. -/
theorem moe_regular_updates_identity_holds : moe_regular_updates_identity := by
  intro B η β wd β1 β2 ε
  exact ⟨⟨fun _ => (LinearFilter.sgd η).ent_regular, fun _ => (LinearFilter.sgd η).mat_regular B⟩,
    ⟨fun _ => (LinearFilter.heavyBall η β wd).ent_regular, fun _ => (LinearFilter.heavyBall η β wd).mat_regular B⟩,
    fun hε hb0 hb1 => ⟨fun _ => adamEnt_regular η β1 hε hb0 hb1, fun _ => (LinearFilter.heavyBall η β wd).mat_regular B⟩,
    adam_first_derivs, fun hB hη hε hb1 hb2 h => adamMat_not_regular hB hη hε hb1.2.ne hb2.2.ne (h.mat false)⟩

#print axioms moe_regular_updates_identity_holds

end TensorEngine
