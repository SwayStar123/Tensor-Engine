/- TP3 random-matrix claims and paper counterexamples. -/
import TensorEngine.Generated.TPRMT

namespace TensorEngine

theorem tp3_semicircle_trace_moments_identity_holds : tp3_semicircle_trace_moments_identity :=
  @TPCor.RMT.semicircle_trace_moments

theorem tp3_semicircle_esd_identity_holds : tp3_semicircle_esd_identity :=
  @TPCor.RMT.semicircle_esd

theorem tp3_marchenko_pastur_trace_moments_identity_holds : tp3_marchenko_pastur_trace_moments_identity :=
  @TPCor.RMT.marchenkoPastur_trace_moments

theorem tp3_marchenko_pastur_esd_identity_holds : tp3_marchenko_pastur_esd_identity :=
  @TPCor.RMT.marchenkoPastur_esd

theorem tp3_netsor_asymptotically_free_identity_holds : tp3_netsor_asymptotically_free_identity :=
  @TPCor.RMT.netsor_asymptotically_free

theorem tp3_gaussian_deterministic_free_identity_holds : tp3_gaussian_deterministic_free_identity :=
  @TPCor.RMT.gaussian_deterministic_free

theorem tp3_independent_sign_diagonals_counterexample_identity_holds :
    tp3_independent_sign_diagonals_counterexample_identity :=
  @TPCor.RMT.independent_sign_diagonals_counterexample

theorem tp3_wishart_column_normalization_identity_holds : tp3_wishart_column_normalization_identity :=
  @TPCor.RMT.wishart_column_normalization

theorem tp3_relu_zero_input_body_nondifferentiable_identity_holds :
    tp3_relu_zero_input_body_nondifferentiable_identity :=
  @TPCor.RMT.relu_zero_input_body_nondifferentiable

end TensorEngine
