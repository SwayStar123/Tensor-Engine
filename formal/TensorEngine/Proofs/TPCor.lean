import TensorEngine.Generated.TPCor
import TensorEngine.Proofs.TPCor.NTK.QuadraticGate

namespace TensorEngine

theorem netsor_gp_marginal_identity_holds : netsor_gp_marginal_identity :=
  @TPCor.GP.netsor_gp_marginal

theorem netsor_gp_kernel_ae_identity_holds : netsor_gp_kernel_ae_identity :=
  @TPCor.GP.kernel_ae

theorem gp_marginal_identity_holds : gp_marginal_identity :=
  @TPCor.GP.VariableWidth.gp_marginal

theorem vardim_gp_kernel_ae_identity_holds : vardim_gp_kernel_ae_identity :=
  @TPCor.GP.VariableWidth.kernel_ae

theorem network_ntk_at_init_identity_holds : network_ntk_at_init_identity :=
  @TPCor.NTK.network_ntk_at_init

theorem mlp_ntk_at_init_identity_holds : mlp_ntk_at_init_identity :=
  @TPCor.NTK.MLP.mlp_ntk_at_init

theorem mlp_trace_ntk_at_init_identity_holds : mlp_trace_ntk_at_init_identity :=
  @TPCor.NTK.MLP.mlp_trace_ntk_at_init

theorem ntk_at_real_ratios_identity_holds : ntk_at_real_ratios_identity :=
  @TPCor.NTK.VariableWidth.ntk_at_real_ratios

theorem rectangular_quadratic_ntk_identity_holds : rectangular_quadratic_ntk_identity :=
  @TPCor.NTK.Rectangular.rectangular_quadratic_ntk

theorem quadratic_gate_covariance_index_identity_holds : quadratic_gate_covariance_index_identity :=
  TPCor.NTK.MLP.quadratic_gate_covariance_index

theorem no_deterministic_ntk_identity_holds : no_deterministic_ntk_identity :=
  ⟨TPCor.TP2b.OscillatingGate.bounded_first_derivative, TPCor.TP2b.OscillatingGate.no_deterministic_ntk⟩

theorem independent_widths_no_output_limit_identity_holds : independent_widths_no_output_limit_identity :=
  ⟨TPCor.TP2b.independent_widths_no_output_limit, @TPCor.TP2b.independent_widths_no_limit_of_pos_variance⟩

theorem gradient_ball_limit_identity_holds : gradient_ball_limit_identity :=
  @TPCor.TP2b.gradient_ball_limit

theorem initial_tangent_limit_identity_holds : initial_tangent_limit_identity :=
  @TPCor.TP2b.initial_tangent_limit

theorem training_on_coupling_identity_holds : training_on_coupling_identity :=
  @TPCor.TP2b.training_on_coupling

theorem ntk_training_dynamics_identity_holds : ntk_training_dynamics_identity :=
  @TPCor.TP2b.ntk_training_dynamics

theorem ntk_trajectory_in_distribution_identity_holds : ntk_trajectory_in_distribution_identity :=
  @TPCor.TP2b.ntk_trajectory_in_distribution

end TensorEngine
