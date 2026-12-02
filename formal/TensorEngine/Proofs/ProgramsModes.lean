/- Proofs of the TP3 row-mode identities generated from `tensor_engine/claims/programs_modes.py`.
   The square and classwise estimates instantiate the common row-model theorems in `ProgramsModes/RowLimits.lean`. -/
import TensorEngine.Generated.ProgramsModes
import TensorEngine.Proofs.ProgramsModes.Initial
import TensorEngine.Proofs.ProgramsModes.Mean
import TensorEngine.Proofs.ProgramsModes.MeasurableQuad
import TensorEngine.Proofs.ProgramsModes.VarDim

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

theorem netsor_measurable_quad_modes_identity_holds : netsor_measurable_quad_modes_identity.{u} :=
  @ProgramsModes.netsor_measurable_quad_modes.{u}

theorem netsor_pl_poly_modes_identity_holds : netsor_pl_poly_modes_identity.{u} :=
  @ProgramsModes.netsor_pl_poly_modes.{u}

end TensorEngine
