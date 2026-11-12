/- Proofs of the generated claim statements of area StepConstants (`TensorEngine/Generated/StepConstants.lean`, generated
   from `tensor_engine/claims/step_constants.py`). One `<claim>_identity_holds` per claim.

   The lemmas (`Proofs/StepConstants/`): `Gain` (the exact first-order gains and step sizes of SGD, sign and Muon for a
   rank-one gradient), `Expect` (Gaussian expectations of the gains, the function-space step of a sign update through the
   `AdamPositions` model with the roles of positions and logits exchanged, the norm mean), `Softmax` (the softmax backward
   map's second moment, and a sink row's), `Fourth` (the fourth moment of a weighted independent sum), `Chi` (the lower side of the norm mean), `Coherent` (the coherent energy of a step's change of a logit, and the Jacobian covariance), `Wishart` (the second
   moments of a Gaussian map composed after a fixed Jacobian, through the fourth-moment identity of Gaussian coordinates). The numeric enclosure of Muon's p^5(1) is proved here by exact rational arithmetic. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Generated.StepConstants
import TensorEngine.Proofs.StepConstants.ChiMean
import TensorEngine.Proofs.StepConstants.Coherent
import TensorEngine.Proofs.StepConstants.Fourth
import TensorEngine.Proofs.StepConstants.Gain
import TensorEngine.Proofs.StepConstants.Quintic
import TensorEngine.Proofs.StepConstants.Softmax
import TensorEngine.Proofs.StepConstants.Wishart

open MeasureTheory ProbabilityTheory

namespace TensorEngine

theorem step_gaussian_atoms_identity_holds : step_gaussian_atoms_identity := by
  refine ⟨fun v hv => Updates.integral_abs_gaussianReal hv, fun v => ?_, fun v hv => ?_, fun v hv => ?_⟩
  · have h := variance_id_gaussianReal (μ := 0) (v := v)
    rw [variance_eq_integral aemeasurable_id] at h
    simpa [integral_id_gaussianReal] using h
  · simp_rw [Updates.mul_real_sign]
    exact Updates.integral_abs_gaussianReal hv
  · have h0 : (gaussianReal 0 v) {0} = 0 := by
      have := nullSingletonClass_gaussianReal (μ := 0) hv
      exact measure_singleton 0
    have hne : ∀ᵐ z ∂(gaussianReal 0 v), z ≠ 0 := by
      simpa [ae_iff] using h0
    exact hne.mono fun z hz => Updates.real_sign_sq_of_ne_zero hz

theorem step_first_order_gain_identity_holds : step_first_order_gain_identity := by
  refine ⟨fun m n k δ x => ⟨StepConstants.sgd_gain m n k δ x, StepConstants.sign_gain m n k δ x,
    fun hk => StepConstants.sign_norm m n k hk δ x⟩,
    fun m n steps eps k δ x heps hk hδ hx => StepConstants.muon_rank_one m n steps eps k δ x heps hk hδ hx, ?_⟩
  norm_num [Function.iterate_succ]

theorem step_gain_gaussian_identity_holds : step_gain_gaussian_identity := by
  intro Ω _ _ m K n k σ Z x hZ
  exact StepConstants.gain_gaussian m K n k σ Z x hZ

theorem step_function_space_sign_identity_holds : step_function_space_sign_identity := by
  intro Ω _ _ m V σ l Z v hσ hl hZ hind
  exact StepConstants.function_space_sign m V σ l Z v hσ hl hZ hind

theorem step_norm_mean_identity_holds : step_norm_mean_identity := by
  intro Ω _ _ K σ Z hZ
  obtain ⟨hup, hK⟩ := StepConstants.norm_mean σ Z hZ
  exact ⟨hup, StepConstants.norm_mean_lower σ Z hZ, hK, fun hK0 => StepConstants.norm_mean_exact hK0 σ Z hZ⟩

theorem softmax_backward_second_moment_identity_holds : softmax_backward_second_moment_identity := by
  intro Ω _ _ T q s σ dP hL2 horth hmean hvar k
  exact StepConstants.softmax_backward_moment T q s σ dP hL2 horth hmean hvar k

theorem sink_softmax_backward_second_moment_identity_holds : sink_softmax_backward_second_moment_identity := by
  intro Ω _ _ T q s b σ dP hL2 horth hvar
  obtain ⟨hrow, hsink⟩ := StepConstants.weighted_backward_moment (Ops.causalSinkRow q s b)
    (-Ops.causalSinkWeight q s b) σ dP hL2 horth hvar
  refine ⟨fun k => ?_, ?_⟩
  · simp only [Ops.causalSinkBackRow_apply]
    exact hrow k
  · simp only [Ops.causalSinkBackSink_apply, ← neg_mul]
    rw [hsink, neg_sq]

theorem weighted_sum_fourth_moment_identity_holds : weighted_sum_fourth_moment_identity := by
  intro Ω _ _ n v c κ hind hL h0 h2 h4
  exact StepConstants.weighted_sum_fourth n v c κ hind hL h0 h2 h4

theorem step_function_space_coherent_identity_holds : step_function_space_coherent_identity := by
  intro Ω _ _ K R n m A q J g Z hZ hind hw
  refine ⟨fun s hs hb => ⟨?_, ?_, fun j => ?_⟩, ?_⟩
  · exact StepConstants.coherent_second_moment A q J g Z hZ hind hw s hs hb
  · exact StepConstants.coherent_second_moment_ge A q J g Z hZ hind hw s hs hb
  · simpa [StepConstants.termJ, AdamPositions.sum_lin_comb] using
      StepConstants.coherent_term_le A q J g s hs hb (hZ j)
  · intro V W hW σ2 ρ S l hcov v i
    exact StepConstants.jacobian_gradient_covariance W hW σ2 ρ S l hcov q v i

theorem readout_coherence_identity_holds : readout_coherence_identity := by
  intro Ω _ _ p n W hW hind A hA
  exact StepConstants.wishart_moments W hW hind A hA

theorem quintic_divided_difference_identity_holds : quintic_divided_difference_identity := by
  refine ⟨fun a b c p hp D C h0 hs k => ?_, fun x => rfl⟩
  exact StepConstants.quintic_divided_difference a b c p hp D C h0 hs k

end TensorEngine
