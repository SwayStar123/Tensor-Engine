/- Proofs of the generated claim statements of area Limits (`TensorEngine/Generated/Limits.lean`, generated
   from `tensor_engine/claims/limits.py`). One `<claim>_identity_holds` (and `<claim>_scaling_holds`
   when the claim has an exponent reading) per claim; `TensorEngine/Axioms/Limits.lean` checks they use no
   `sorry`.

   The lemmas: `Limits/Gaussian.lean` (Gaussian integrability and continuity in the variance, the law of
   `Ops.linear` with Gaussian weights, the iid law of large numbers with Chebyshev's rate, E Z⁴ = 3 v²),
   `Limits/MLP.lean` (one layer exactly at finite width; one layer of the limit, conditioning on the previous
   layers through the product structure of the weight law; the induction over depth), `Limits/Netsor.lean`
   (pseudo-Lipschitz test functions; one instruction of a program in which every matrix is used once;
   the induction over instructions). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Generated.Limits
import TensorEngine.Proofs.Limits.Netsor

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Ops

theorem mlp_layer_concentration_identity_holds : mlp_layer_concentration_identity := by
  intro m d σ a hm
  refine ⟨?_, Limits.layer_concentration hm σ a⟩
  rw [Limits.map_linear_gaussian, Limits.factor_sq_sum]

theorem mlp_gaussian_process_limit_identity_holds : mlp_gaussian_process_limit_identity := by
  intro d0 x σ φ Cφ pφ hφc hφ
  refine ⟨fun l ε hε => ⟨Limits.mlp_second_moment d0 x σ hφc hφ l hε,
    fun ψ C p hψc hψ => Limits.mlp_limit d0 x σ hφc hφ l hψc hψ hε⟩, fun hσ hx hy l => ?_⟩
  exact Limits.kernel_pos hφc hφ hy hσ hx l

theorem mlp_gaussian_process_limit_scaling_holds : mlp_gaussian_process_limit_scaling := by
  intro L N f σe κ ξ _ hsum
  have hid : (fun ξ' : ℝ => (1 : ℝ) * σe + ((1 : ℝ) / 2) * f + (1 : ℝ) * ξ' + (1 : ℝ) * κ) = id := by
    funext ξ'
    simp only [id]
    linarith
  rw [hid, Function.iterate_id, id]

theorem netsor_master_theorem_identity_holds : netsor_master_theorem_identity := by
  intro σ φ hφ
  refine ⟨fun k m => ?_, fun k => ?_, fun k ψ L p hψ ε hε => ?_⟩
  · show Fin.snoc (α := fun _ => NNReal) (Limits.progVar σ φ k) _ m.castSucc = _
    rw [Fin.snoc_castSucc]
  · obtain ⟨Lφ, pφ, hφk⟩ := hφ k
    show ((Fin.snoc (α := fun _ => NNReal) (Limits.progVar σ φ k) _ (Fin.last k) : NNReal) : ℝ) = _
    rw [Fin.snoc_last, Limits.gaussIter_eq_integral k _ _ _ _ hφk.sq,
      Real.coe_toNNReal _ (mul_nonneg (sq_nonneg _) (integral_nonneg fun u => sq_nonneg _))]
  · rw [← Limits.gaussIter_eq_integral k _ ψ L p hψ]
    exact Limits.netsor_master σ φ hφ k ψ L p hψ ε hε

end TensorEngine
