/- TP3 random-matrix claims and paper counterexamples. -/
import TensorEngine.Generated.TPRMT

namespace TensorEngine

theorem tp3_semicircle_trace_moments_identity_holds : tp3_semicircle_trace_moments_identity :=
  @TPCor.RMT.semicircle_trace_moments

theorem tp3_semicircle_esd_identity_holds : tp3_semicircle_esd_identity :=
  @TPCor.RMT.semicircle_esd

theorem tp3_marchenko_pastur_trace_moments_identity_holds : tp3_marchenko_pastur_trace_moments_identity :=
  @TPCor.RMT.marchenkoPastur_trace_moments

theorem tp3_wishart_column_normalization_identity_holds :
    tp3_wishart_column_normalization_identity :=
  TPCor.RMT.wishart_column_normalization (TPCor.RMT.RectDraw.canonical _)

theorem tp3_marchenko_pastur_esd_identity_holds : tp3_marchenko_pastur_esd_identity :=
  @TPCor.RMT.marchenkoPastur_esd

theorem tp3_gaussian_diagonal_free_identity_holds : tp3_gaussian_diagonal_free_identity :=
  @TPCor.RMT.gaussian_diagonal_free

theorem tp3_gaussian_deterministic_free_identity_holds : tp3_gaussian_deterministic_free_identity :=
  @TPCor.RMT.gaussian_deterministic_free

theorem tp3_independent_sign_diagonals_counterexample_identity_holds :
    tp3_independent_sign_diagonals_counterexample_identity :=
  TPCor.RMT.independent_sign_diagonals_counterexample
    (fun n (G : (n : ℕ) → Fin (n + 1) → Fin 4 → ℝ) => G n)
    (measurePreserving_eval_infinitePi fun n => Limits.weightLaw (n + 1) 4)

theorem tp3_body_gram_trace_moments_identity_holds : tp3_body_gram_trace_moments_identity :=
  @TPCor.RMT.bodyGram_trace_moments

theorem tp3_mlp_body_gate_spectra_identity_holds : tp3_mlp_body_gate_spectra_identity :=
  @TPCor.RMT.mlp_body_gate_spectra

theorem tp3_mlp_body_derivative_esd_identity_holds : tp3_mlp_body_derivative_esd_identity :=
  @TPCor.RMT.mlp_body_derivative_esd

theorem tp3_linear_gate_square_counterexample_identity_holds :
    tp3_linear_gate_square_counterexample_identity :=
  TPCor.RMT.linear_gate_square_counterexample (TPCor.RMT.MLPDraw.canonical 1 1)

theorem tp3_identity_two_weights_not_mp_identity_holds : tp3_identity_two_weights_not_mp_identity :=
  TPCor.RMT.identity_two_weights_not_mp (TPCor.RMT.MLPDraw.canonical 1 2)

end TensorEngine
