/- Proofs of the generated claim statements of area RuleBundles (`TensorEngine/Generated/RuleBundles.lean`, generated
   from `tensor_engine/claims/rule_bundles.py`). One `<claim>_identity_holds` per claim. Lemmas under `Proofs/RuleBundles/`. -/
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Generated.RuleBundles
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.RuleBundles.Attained
import TensorEngine.Proofs.RuleBundles.Orth
import TensorEngine.Proofs.RuleBundles.Spread
import TensorEngine.Proofs.RuleBundles.LinearValues
import TensorEngine.Proofs.RuleBundles.AttendW
import TensorEngine.Proofs.RuleBundles.Restate
import TensorEngine.Proofs.RuleBundles.WitAttend
import TensorEngine.Proofs.RuleBundles.WitResidual
import TensorEngine.Proofs.RuleBundles.WitAttnNet
import TensorEngine.Proofs.RuleBundles.WitDeepNet

open MeasureTheory ProbabilityTheory

namespace TensorEngine

theorem attend_coherent_bound_identity_holds : attend_coherent_bound_identity :=
  ⟨fun T d hT hd a b => Rules.Bundles.attend_ms_le hT hd a b,
    fun T hT P h0 h1 => ⟨Rules.Bundles.ms_prob_ge hT P h1, fun k => Rules.Bundles.prob_le_one P h0 h1 k⟩,
    fun T d hT v => Rules.Bundles.attend_uniform_attained hT v⟩

theorem attend_random_weights_identity_holds : attend_random_weights_identity := by
  intro Ω _ _ T P v hP0 hP1 hPm hv hind
  have e : ∀ ω, (Ops.attend (fun k => P k ω) fun k => v k ω) = ∑ k, P k ω * v k ω := fun ω => by
    simp [Ops.attend, Ops.sumFin_eq_sum]
  simp only [e]
  refine ⟨Rules.Bundles.attend_second_moment_eq P v hP0 hP1 hPm hv hind, fun σ2 ρ hdiag => ⟨fun hoff =>
    Rules.Bundles.attend_second_moment_weighted P v σ2 ρ hP0 hP1 hPm hv hind hdiag hoff, fun hoff =>
    Rules.Bundles.attend_second_moment P v σ2 ρ hP0 hP1 hPm hv hind hdiag hoff⟩⟩

theorem attend_linear_values_identity_holds : attend_linear_values_identity := by
  intro Ω _ _ n d T kv sd2 zz z W P hW2 horth hsd hz hind
  exact Rules.Bundles.linearValues_forward kv sd2 zz z W P hW2 horth hsd hz hind

theorem attend_spread_product_identity_holds : attend_spread_product_identity :=
  ⟨fun T q s => Rules.Bundles.causalSoftmaxRow_prob q s, fun {Ω} _ _ T hT q s M c hM hc hmeas Y hY hY0 =>
    Rules.Bundles.prodBound_softmax_of_spread hT q s M c hM hc hmeas hY hY0⟩

theorem attend_claims_real_identity_holds : attend_claims_real_identity :=
  fun R => R.claims

theorem forced_response_exact_norm_identity_holds : forced_response_exact_norm_identity := by
  intro E F _ _ _ _ _ _ T
  have := FiniteDimensional.proper ℝ E
  refine ⟨fun x => T.le_opNorm x, ?_⟩
  have hs : (Metric.sphere (0 : E) 1).Nonempty := by
    obtain ⟨x, hx⟩ := exists_norm_eq E (show 0 ≤ (1 : ℝ) by norm_num)
    exact ⟨x, by simpa [Metric.mem_sphere] using hx⟩
  obtain ⟨x, hx, hmax⟩ :=
    (isCompact_sphere (0 : E) 1).exists_isMaxOn hs T.continuous.norm.continuousOn
  refine ⟨x, by simpa [Metric.mem_sphere] using hx, le_antisymm (T.le_opNorm x |>.trans_eq ?_) ?_⟩
  · rw [show ‖x‖ = 1 by simpa [Metric.mem_sphere] using hx, mul_one]
  · apply ContinuousLinearMap.opNorm_le_bound T (norm_nonneg _)
    intro y
    by_cases hy : y = 0
    · simp [hy]
    let z := ‖y‖⁻¹ • y
    have hz : ‖z‖ = 1 := by simp [z, norm_smul, hy]
    have hm := hmax (show z ∈ Metric.sphere (0 : E) 1 by simpa [Metric.mem_sphere])
    have ey : y = ‖y‖ • z := by simp [z, smul_smul, hy]
    have hmul := mul_le_mul_of_nonneg_left hm (norm_nonneg y)
    rw [ey, map_smul]
    simpa [norm_smul, hz, mul_comm] using hmul

theorem residual_depth_sums_identity_holds : residual_depth_sums_identity := by
  intro Ω _ _ n M y hy
  refine ⟨Rules.Bundles.ms_sum_integral y hy, fun ω => Rules.Bundles.ms_sum_le (fun m i => y m i ω),
    fun x => Rules.Bundles.ms_sum_attained x, fun horth => Rules.Bundles.ms_sum_orth y hy horth,
    fun c hc => Rules.Bundles.ms_sum_corr y hy c hc⟩

theorem residual_branch_orthogonal_identity_holds : residual_branch_orthogonal_identity := by
  intro Ω _ _ n m a w W ha hw hW hind hmean kf
  exact Rules.Bundles.cross_zero_of_last_matrix a w W ha hw hW hind hmean kf

theorem residual_stack_forward_real_identity_holds : residual_stack_forward_real_identity := by
  intro Ω _ _ n Lb D N hX2 hB2 horthX horthB
  exact Rules.Bundles.resData_out_forward D N hX2 hB2 horthX horthB

theorem residual_claims_real_identity_holds : residual_claims_real_identity :=
  fun R => R.claims

end TensorEngine
