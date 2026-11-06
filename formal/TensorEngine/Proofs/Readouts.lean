/- The readout claim identities collect the proved algebraic, probabilistic, and transfer results. -/
import TensorEngine.Generated.Readouts
import TensorEngine.Proofs.Readouts.AlignedUpdate
import TensorEngine.Proofs.Readouts.AlignedAsymptotics
import TensorEngine.Proofs.Readouts.GaussianAlignment
import TensorEngine.Proofs.Readouts.CompositionLaw
import TensorEngine.Proofs.Readouts.Transfer
import TensorEngine.Proofs.Readouts.Certificate
import TensorEngine.Proofs.Readouts.GeometricChaining

namespace TensorEngine

open MeasureTheory Filter Topology

theorem aligned_readout_exponent_identity_holds : aligned_readout_exponent_identity :=
  ⟨Readouts.aligned_readout_identity, Readouts.aligned_change_vanishes, Readouts.aligned_change_not_tight,
    Readouts.aligned_change_diverges, Readouts.selfAlignment_witness⟩

theorem adam_damping_executed_identity_holds : adam_damping_executed_identity :=
  ⟨Readouts.adamUpdate_scale_damping, Readouts.adamStep_scale, Readouts.adamUpdate_small_gradient⟩

theorem readout_transfer_lemmas_identity_holds : readout_transfer_lemmas_identity :=
  ⟨fun stages hstages F Fl B b hF hB hBm r =>
      Readouts.causalExecution_tendstoInDistribution stages hstages F Fl B b hF hB hBm r,
    Readouts.mean_diff_le_of_bl, Readouts.approximate_minimizer_transfer, Readouts.causalRun_sum_dist_le,
    Readouts.causalRun_eq_causalExecution⟩

theorem gaussian_readout_lemmas_identity_holds : gaussian_readout_lemmas_identity :=
  ⟨Readouts.uniform_limit_in_probability, Readouts.charFun_tendsto_of_conditional_gaussian,
    Readouts.integral_sup_le_card_rpow, Readouts.geometric_interpolation_chaining_bound⟩

end TensorEngine
