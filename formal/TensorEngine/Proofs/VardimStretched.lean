/- Sharp stretched-exponential VarDim concentration and the exact a.s. schedule condition. -/
import TensorEngine.Generated.VardimStretched
import TensorEngine.Proofs.VardimRate.BorelTails.DistinctProfiles
import TensorEngine.Proofs.VardimRate.BorelTails.GraphBudget
import TensorEngine.Proofs.VardimRate.BorelTails.SharedCounterexample
import TensorEngine.Proofs.VardimRate.BorelTails.Square
import TensorEngine.Proofs.VardimRate.BorelTails.TrialRate
import TensorEngine.Proofs.VardimRate.LipschitzConcentration

namespace TensorEngine

theorem gaussian_lipschitz_concentration_identity_holds : gaussian_lipschitz_concentration_identity :=
  fun hf hK _ hu => Poincare.lipschitzWith_tail hf hK hu

theorem vardim_forward_stretched_rate_identity_holds : vardim_forward_stretched_rate_identity :=
  fun S _ _ _ _ _ P hf c ψ hψ ε hε => VardimReal.vardim_forward_stretched_rate S P hf c ψ hψ ε hε

theorem vardim_forward_stretched_iff_identity_holds : vardim_forward_stretched_iff_identity :=
  fun D p pψ hD _ hρ n _ hn => VardimReal.vardim_forward_stretched_iff D p pψ hD hρ n hn

theorem vardim_lipschitz_balanced_rate_identity_holds : vardim_lipschitz_balanced_rate_identity :=
  fun S _ _ _ _ _ P hf hR c => VardimRate.vardim_lipschitz_balanced_rate S P hf hR c

theorem vardim_lipschitz_stretched_iff_identity_holds : vardim_lipschitz_stretched_iff_identity :=
  fun hρ n _ hn => VardimRate.vardim_lipschitz_stretched_iff hρ n hn

theorem vardim_beta_star_rate_identity_holds : vardim_beta_star_rate_identity :=
  VardimReal.BetaStar.vardim_beta_star_rate

theorem vardim_beta_star_sharp_identity_holds : vardim_beta_star_sharp_identity :=
  VardimReal.BetaStar.vardim_beta_star_sharp

theorem vardim_beta_star_three_identity_holds : vardim_beta_star_three_identity :=
  VardimReal.BetaStar.vardim_beta_star_three

theorem vardim_beta_star_stretched_iff_identity_holds : vardim_beta_star_stretched_iff_identity :=
  VardimReal.BetaStar.vardim_beta_star_stretched_iff

theorem vardim_borel_power_lower_identity_holds : vardim_borel_power_lower_identity :=
  VardimReal.BorelTails.vardim_borel_power_lower

theorem vardim_borel_controlled_lower_identity_holds : vardim_borel_controlled_lower_identity :=
  VardimReal.BorelTails.vardim_borel_controlled_lower

theorem vardim_borel_no_uniform_exponent_identity_holds : vardim_borel_no_uniform_exponent_identity :=
  VardimReal.BorelTails.vardim_borel_no_uniform_exponent

theorem vardim_borel_shared_lattice_failure_identity_holds : vardim_borel_shared_lattice_failure_identity :=
  VardimReal.BorelTails.vardim_borel_shared_lattice_failure

theorem vardim_borel_depth_sharp_identity_holds : vardim_borel_depth_sharp_identity :=
  VardimReal.BorelTails.vardim_borel_depth_sharp

theorem vardim_borel_box_sharp_identity_holds : vardim_borel_box_sharp_identity :=
  VardimReal.BorelTails.vardim_borel_box_sharp

theorem vardim_controlled_transpose_diverges_identity_holds : vardim_controlled_transpose_diverges_identity :=
  VardimReal.BorelTails.vardim_controlled_transpose_diverges

theorem vardim_controlled_transpose_finite_lower_identity_holds : vardim_controlled_transpose_finite_lower_identity :=
  VardimReal.BorelTails.vardim_controlled_transpose_finite_lower

theorem vardim_controlled_transpose_finite_as_failure_identity_holds : vardim_controlled_transpose_finite_as_failure_identity :=
  VardimReal.BorelTails.vardim_controlled_transpose_finite_as_failure

theorem vardim_borel_actual_tail_iff_identity_holds : vardim_borel_actual_tail_iff_identity :=
  VardimReal.BorelTails.vardim_borel_actual_tail_iff

theorem vardim_borel_distinct_profiles_box_identity_holds : vardim_borel_distinct_profiles_box_identity :=
  VardimReal.BorelTails.vardim_borel_distinct_profiles_box

theorem vardim_borel_distinct_ratio_as_identity_holds : vardim_borel_distinct_ratio_as_identity :=
  VardimReal.BorelTails.vardim_borel_distinct_ratio_as

theorem vardim_borel_two_scale_identity_holds : vardim_borel_two_scale_identity :=
  VardimReal.BorelTails.vardim_borel_two_scale

theorem vardim_borel_stretched_balanced_identity_holds : vardim_borel_stretched_balanced_identity :=
  VardimReal.BorelTails.vardim_borel_stretched_balanced

theorem vardim_borel_stretched_forward_identity_holds : vardim_borel_stretched_forward_identity :=
  VardimReal.BorelTails.vardim_borel_stretched_forward

theorem vardim_borel_controlled_log_rate_identity_holds : vardim_borel_controlled_log_rate_identity :=
  VardimReal.BorelTails.vardim_borel_controlled_log_rate

theorem vardim_borel_bounded_rate_identity_holds : vardim_borel_bounded_rate_identity :=
  VardimReal.BorelTails.vardim_borel_bounded_rate

theorem vardim_borel_square_rate_identity_holds : vardim_borel_square_rate_identity :=
  VardimReal.BorelTails.vardim_borel_square_rate

theorem vardim_borel_graph_rate_identity_holds : vardim_borel_graph_rate_identity :=
  VardimReal.BorelTails.vardim_borel_graph_rate

theorem vardim_borel_depth_schedule_iff_identity_holds : vardim_borel_depth_schedule_iff_identity :=
  VardimReal.BorelTails.vardim_borel_depth_schedule_iff

theorem vardim_borel_controlled_schedule_iff_identity_holds : vardim_borel_controlled_schedule_iff_identity :=
  VardimReal.BorelTails.vardim_borel_controlled_schedule_iff

theorem vardim_borel_full_polynomial_schedule_iff_identity_holds : vardim_borel_full_polynomial_schedule_iff_identity :=
  VardimReal.BorelTails.vardim_borel_full_polynomial_schedule_iff

theorem vardim_borel_full_controlled_schedule_iff_identity_holds : vardim_borel_full_controlled_schedule_iff_identity :=
  VardimReal.BorelTails.vardim_borel_full_controlled_schedule_iff

end TensorEngine
