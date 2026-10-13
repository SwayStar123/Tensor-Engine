/- Proofs of the generated claim statements of area AdamPositions (`TensorEngine/Generated/AdamPositions.lean`, generated
   from `tensor_engine/claims/adam_positions.py`). One `<claim>_identity_holds` per claim.

   The lemmas (`Proofs/AdamPositions/`): `Defs` (the model: `lin`, `StdNoise`, `gram`, `posGamma`, `posVar`), `Pair`
   (Stein's identity for linear functionals of standard Gaussians), `Model` (sums of independent terms, the sign update's
   second moment), `General` (a general bounded step, the infinite-width statement), `Structure` (P_eff: Cauchy-Schwarz,
   independent and equally correlated positions, the size certificate), `Witness` (the product space). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Basic.Real.Sign
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Generated.AdamPositions
import TensorEngine.Proofs.Common

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open AdamPositions

theorem positions_stein_identity_holds : positions_stein_identity := by
  intro Ω _ _ R Z hZ a b hw
  exact ⟨fun s hs hb => stein_lin hZ a b hw s hs hb, stein_sign hZ a b hw⟩

theorem positions_sign_action_identity_holds : positions_sign_action_identity := by
  intro Ω _ _ n R K A g q Z hZ hind hw
  exact ⟨sign_positions_second_moment A g q Z hZ hind hw,
    fun j => sign_positions_coherence A g q (Z j) (hZ j) hw,
    fun hn => sign_positions_lln A g q Z hZ hind hw hn⟩

theorem positions_step_bound_identity_holds : positions_step_bound_identity := by
  intro Ω _ _ n R K A g q Z hZ hind hw hn
  refine ⟨fun s hs hb => ⟨positions_second_moment A g q Z hZ hind hw s hs hb,
    positions_second_moment_le A g q Z hZ hind hw s hs hb⟩, ?_⟩
  intro ε hε
  have hw' : ∑ l, gradVec A g l * gradVec A g l ≠ 0 := by
    rw [dot_gradVec_self]
    exact hw
  have hlower : Real.sqrt (2 / Real.pi) * Real.sqrt (posVar A g) - ε
      ≤ coherentMean (adamFirst ε) (posVar A g) := by
    simpa [dot_gradVec_self] using coherentMean_adamFirst_lower (hZ ⟨0, hn⟩) (gradVec A g) hw' hε
  refine ⟨abs_sub_eps_le_mul_adamFirst hε, hlower,
    fun hside => lt_of_lt_of_le (sub_pos.mpr hside) hlower,
    coherentMean_adamFirst_nonneg hε _, ?_⟩
  exact positions_second_moment_le A g q Z hZ hind hw (adamFirst ε) (measurable_adamFirst ε) (abs_adamFirst_le hε)

theorem positions_linear_step_identity_holds : positions_linear_step_identity := by
  intro Ω _ _ n R K A g q Z hZ hind ε hε
  exact linear_positions A g q Z hZ hind hε

theorem positions_effective_identity_holds : positions_effective_identity := by
  refine ⟨fun A g q => posGamma_sq_le A g q, fun K g q => ⟨posGamma_idMat K g q, posVar_idMat K g, ?_⟩,
    fun K c q => idMat_equal_signals K c q, fun K ρ h0 h1 q => ⟨posGamma_equiMat K h0 h1 q, posVar_equiMat K h0 h1,
      gram_equiMat_diag K h0 h1 q⟩, fun K ρ hK hρ hρ1 => equicorr_peff_bounds K ρ hK hρ hρ1, ?_⟩
  · simp [gram_idMat]
  · intro n hn S c hS hc
    exact sign_gain_theta n hn S c hS hc

theorem positions_witness_identity_holds : positions_witness_identity := by
  intro n R
  exact ⟨noise_stdNoise n R, noise_indep n R,
    fun hR => by subst hR; exact witness_two_positions n,
    fun hn => witness_two_positions_linear n hn⟩

end TensorEngine
