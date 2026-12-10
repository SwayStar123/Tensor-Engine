/- Proofs of the TP3 row-mode identities generated from `tensor_engine/claims/programs_modes.py`.
   The square and classwise estimates instantiate the common row-model theorems in `ProgramsModes/RowLimits.lean`. -/
import TensorEngine.Generated.ProgramsModes
import TensorEngine.Proofs.ProgramsModes.ConditionalTails
import TensorEngine.Proofs.ProgramsModes.Initial
import TensorEngine.Proofs.ProgramsModes.Mean
import TensorEngine.Proofs.ProgramsModes.MeasurableWitness
import TensorEngine.Proofs.ProgramsModes.VarDimModes

namespace TensorEngine

universe u

theorem netsor_general_modes_identity_holds : netsor_general_modes_identity.{u} :=
  @ProgramsModes.netsor_general_modes.{u}

theorem netsor_initial_vectors_modes_identity_holds : netsor_initial_vectors_modes_identity.{u} :=
  @ProgramsModes.netsor_initial_vectors_modes.{u}

theorem netsor_plus_modes_identity_holds : netsor_plus_modes_identity.{u} :=
  @ProgramsModes.netsor_plus_modes.{u}

theorem vardim_modes_identity_holds : vardim_modes_identity.{u} :=
  @ProgramsModes.vardim_modes.{u}

theorem vardim_modes_reindex_identity_holds : vardim_modes_reindex_identity.{u} :=
  @ProgramsModes.vardim_modes_reindex.{u}

theorem vardim_moment_free_modes_identity_holds : vardim_moment_free_modes_identity.{u} :=
  @ProgramsModes.vardim_moment_free_modes.{u}

theorem vardim_moment_free_modes_reindex_identity_holds : vardim_moment_free_modes_reindex_identity.{u} :=
  @ProgramsModes.vardim_moment_free_modes_reindex.{u}

theorem netsor_measurable_modes_identity_holds : netsor_measurable_modes_identity.{u} :=
  @ProgramsModes.netsor_measurable_modes.{u}

theorem netsor_measurable_modes_witness_identity_holds : netsor_measurable_modes_witness_identity.{u} :=
  ⟨ProgramsModes.measurable_phiJ, ProgramsModes.modesWitness_hyps.2.1, ProgramsModes.modesWitness_hyps.2.2.1,
    ProgramsModes.modesWitness_hyps.2.2.2, ProgramsModes.modesWitness_modes.{u}⟩

theorem conditional_tails_identity_holds : conditional_tails_identity.{u} :=
  @ProgramsModes.condMean_ae_iff_tails.{u}

theorem conditional_tails_bounded_identity_holds : conditional_tails_bounded_identity.{u} :=
  @ProgramsModes.tails_iff_complete_of_bounded.{u}

end TensorEngine
