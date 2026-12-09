/- Proofs of the identities generated from `tensor_engine/claims/vardim_modes.py`. -/
import TensorEngine.Generated.VardimModes
import TensorEngine.Proofs.ProgramsModes.AdversarialFields
import TensorEngine.Proofs.ProgramsModes.BoxModes

namespace TensorEngine

universe u

theorem vardim_ratio_modes_identity_holds : vardim_ratio_modes_identity.{u} :=
  @ProgramsModes.vardim_ratio_modes.{u}

theorem vardim_ratio_modes_as_identity_holds : vardim_ratio_modes_as_identity.{u} :=
  @ProgramsModes.vardim_ratio_modes_as.{u}

theorem vardim_box_modes_identity_holds : vardim_box_modes_identity.{u} :=
  fun P c R => ⟨ProgramsModes.vardim_box_modes P c R, ProgramsModes.vardim_box_conditional_as P c R⟩

theorem every_coupling_equivalence_identity_holds : every_coupling_equivalence_identity.{u} :=
  fun μ _ _ hX ℓ => ProgramsModes.every_coupling_equivalence μ hX ℓ

theorem vardim_shared_adversarial_fields_identity_holds : vardim_shared_adversarial_fields_identity :=
  ProgramsModes.vardim_shared_adversarial_fields

end TensorEngine
