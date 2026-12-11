/- Sharp stretched-exponential VarDim concentration and the exact a.s. schedule condition (P444, G9). -/
import TensorEngine.Generated.VardimStretched
import TensorEngine.Proofs.VardimRate.BorelTails.DistinctProfiles
import TensorEngine.Proofs.VardimRate.BorelTails.Square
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

/- P453 branch-only identities. -/

theorem vardim_borel_g6_identity_holds : vardim_borel_g6_identity := by
  unfold vardim_borel_g6_identity
  intros
  apply VardimReal.BorelTails.vardim_borel_g6 <;> assumption

theorem vardim_borel_power_lower_identity_holds : vardim_borel_power_lower_identity := by
  unfold vardim_borel_power_lower_identity
  intros
  apply VardimReal.BorelTails.vardim_borel_power_lower <;> assumption

theorem vardim_borel_controlled_lower_identity_holds : vardim_borel_controlled_lower_identity := by
  unfold vardim_borel_controlled_lower_identity
  intros
  apply VardimReal.BorelTails.vardim_borel_controlled_lower <;> assumption

theorem vardim_borel_no_uniform_exponent_identity_holds : vardim_borel_no_uniform_exponent_identity := by
  unfold vardim_borel_no_uniform_exponent_identity
  intros
  apply VardimReal.BorelTails.vardim_borel_no_uniform_exponent <;> assumption

theorem vardim_controlled_transpose_diverges_identity_holds : vardim_controlled_transpose_diverges_identity := by
  unfold vardim_controlled_transpose_diverges_identity
  intros
  apply VardimReal.BorelTails.vardim_controlled_transpose_diverges <;> assumption

theorem vardim_controlled_transpose_finite_lower_identity_holds : vardim_controlled_transpose_finite_lower_identity := by
  unfold vardim_controlled_transpose_finite_lower_identity
  intros
  apply VardimReal.BorelTails.vardim_controlled_transpose_finite_lower <;> assumption

theorem vardim_controlled_transpose_finite_as_failure_identity_holds : vardim_controlled_transpose_finite_as_failure_identity := by
  unfold vardim_controlled_transpose_finite_as_failure_identity
  intros
  apply VardimReal.BorelTails.vardim_controlled_transpose_finite_as_failure <;> assumption

theorem vardim_borel_stretched_balanced_identity_holds : vardim_borel_stretched_balanced_identity := by
  unfold vardim_borel_stretched_balanced_identity
  intros
  apply VardimReal.BorelTails.vardim_borel_stretched_balanced <;> assumption

theorem vardim_borel_stretched_forward_identity_holds : vardim_borel_stretched_forward_identity := by
  unfold vardim_borel_stretched_forward_identity
  intros
  apply VardimReal.BorelTails.vardim_borel_stretched_forward <;> assumption

theorem vardim_borel_controlled_log_rate_identity_holds : vardim_borel_controlled_log_rate_identity := by
  unfold vardim_borel_controlled_log_rate_identity
  intros
  apply VardimReal.BorelTails.vardim_borel_controlled_log_rate <;> assumption

theorem vardim_borel_bounded_rate_identity_holds : vardim_borel_bounded_rate_identity := by
  unfold vardim_borel_bounded_rate_identity
  intros
  apply VardimReal.BorelTails.vardim_borel_bounded_rate <;> assumption

theorem netsor_borel_stretched_rate_identity_holds : netsor_borel_stretched_rate_identity := by
  unfold netsor_borel_stretched_rate_identity
  intros
  apply VardimReal.BorelTails.netsor_borel_stretched_rate <;> assumption

theorem vardim_borel_depth_sharp_identity_holds : vardim_borel_depth_sharp_identity := by
  unfold vardim_borel_depth_sharp_identity
  intros
  apply VardimReal.BorelTails.vardim_borel_depth_sharp <;> assumption

theorem vardim_borel_actual_tail_iff_identity_holds : vardim_borel_actual_tail_iff_identity := by
  unfold vardim_borel_actual_tail_iff_identity
  intros
  apply VardimReal.BorelTails.vardim_borel_actual_tail_iff <;> assumption

theorem vardim_borel_depth_schedule_iff_identity_holds : vardim_borel_depth_schedule_iff_identity := by
  unfold vardim_borel_depth_schedule_iff_identity
  intros
  apply VardimReal.BorelTails.vardim_borel_depth_schedule_iff <;> assumption

theorem vardim_borel_controlled_schedule_iff_identity_holds : vardim_borel_controlled_schedule_iff_identity := by
  unfold vardim_borel_controlled_schedule_iff_identity
  intros
  apply VardimReal.BorelTails.vardim_borel_controlled_schedule_iff <;> assumption

theorem vardim_borel_full_polynomial_schedule_iff_identity_holds : vardim_borel_full_polynomial_schedule_iff_identity := by
  unfold vardim_borel_full_polynomial_schedule_iff_identity
  intros
  apply VardimReal.BorelTails.vardim_borel_full_polynomial_schedule_iff <;> assumption

theorem vardim_borel_full_controlled_schedule_iff_identity_holds : vardim_borel_full_controlled_schedule_iff_identity := by
  unfold vardim_borel_full_controlled_schedule_iff_identity
  intros
  apply VardimReal.BorelTails.vardim_borel_full_controlled_schedule_iff <;> assumption

theorem vardim_borel_distinct_profiles_box_identity_holds : vardim_borel_distinct_profiles_box_identity := by
  unfold vardim_borel_distinct_profiles_box_identity
  intros
  apply VardimReal.BorelTails.vardim_borel_distinct_profiles_box <;> assumption

theorem vardim_borel_graph_rate_identity_holds : vardim_borel_graph_rate_identity := by
  unfold vardim_borel_graph_rate_identity
  intros
  apply VardimReal.BorelTails.vardim_borel_graph_rate <;> assumption

theorem vardim_borel_distinct_ratio_as_identity_holds : vardim_borel_distinct_ratio_as_identity := by
  unfold vardim_borel_distinct_ratio_as_identity
  intros
  apply VardimReal.BorelTails.vardim_borel_distinct_ratio_as <;> assumption

theorem vardim_borel_box_sharp_identity_holds : vardim_borel_box_sharp_identity := by
  unfold vardim_borel_box_sharp_identity
  intros
  apply VardimReal.BorelTails.vardim_borel_box_sharp <;> assumption

theorem vardim_borel_two_scale_identity_holds : vardim_borel_two_scale_identity := by
  unfold vardim_borel_two_scale_identity
  intros
  apply VardimReal.BorelTails.vardim_borel_two_scale <;> assumption

end TensorEngine
