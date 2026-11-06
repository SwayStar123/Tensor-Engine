/- The readout claim identities collect the proved algebraic, probabilistic, and transfer results. -/
import TensorEngine.Generated.Readouts
import TensorEngine.Proofs.Readouts.AlignedUpdate
import TensorEngine.Proofs.Readouts.AlignedAsymptotics
import TensorEngine.Proofs.Readouts.CompositionProb
import TensorEngine.Proofs.Readouts.Transfer
import TensorEngine.Proofs.Readouts.Certificate
import TensorEngine.Proofs.Readouts.GaussianField

namespace TensorEngine

open MeasureTheory Filter Topology


theorem aligned_readout_exponent_identity_holds : aligned_readout_exponent_identity :=
  ⟨Readouts.aligned_readout_identity, Readouts.aligned_change_vanishes, Readouts.aligned_change_not_tight,
    Readouts.aligned_change_diverges⟩

theorem adam_damping_executed_identity_holds : adam_damping_executed_identity :=
  ⟨Readouts.adamUpdate_scale_damping, Readouts.adamStep_scale, Readouts.damped_ratio_linear_error⟩

theorem readout_transfer_identity_holds : readout_transfer_identity :=
  ⟨fun T Tl Z₀ Zl hTm hZ₀m hp hZ₀ r =>
      Readouts.tendstoInMeasure_causalExecution T Tl Z₀ Zl hTm hZ₀m hp hZ₀ r,
    Readouts.mean_diff_le_of_bl, Readouts.approximate_minimizer_transfer, Readouts.causalRun_sum_dist_le⟩

theorem readout_certificate_steps_identity_holds : readout_certificate_steps_identity :=
  ⟨Readouts.uniform_limit_in_probability, Readouts.charFun_tendsto_of_conditional_gaussian,
    Readouts.integral_sup_le_card_rpow, Readouts.geometric_interpolation_chaining_bound⟩

end TensorEngine
