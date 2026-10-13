/- Proofs of the generated claim statements of area RatesPair (`TensorEngine/Generated/RatesPair.lean`, generated
   from `tensor_engine/claims/rates_pair.py`). One `<claim>_identity_holds` per claim. Lemmas under `Proofs/RatesPair/`.

   `Row.lean`: K rows of an iid Gaussian vector are N(0, G) (IsGaussian.ext_covarianceBilinDual); `Sqrt.lean`: the
   Frobenius perturbation of the symmetric square root; `Moments.lean`, `Couple.lean`: moments of absolute linear
   forms of a standard Gaussian and the coupling of Gaussian averages; `Layer.lean`: one layer for K inputs;
   `Depth.lean`, `Final.lean`: the induction over depth and the pre-activation consequences; `Pair.lean`: K = 2 in
   the Cholesky language of round 3; `Train.lean`: a rate for one μP SGD step. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Generated.RatesPair
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.RatesPair.Pair
import TensorEngine.Proofs.RatesPair.Train
import TensorEngine.Proofs.RatesPair.Witness

open MeasureTheory ProbabilityTheory

namespace TensorEngine

theorem mlp_kernel_rate_identity_holds : mlp_kernel_rate_identity := by
  refine ⟨fun K d0 x σ φ => ⟨rfl, fun l a b => rfl, fun l => rfl⟩,
    fun K S C hS hC f hf => RatesPair.gaussK_eq_factor hS C hC hf,
    fun A B K t lam => ⟨rfl, rfl, rfl, rfl⟩,
    fun σ φ L K d0 x lam n => ⟨rfl, fun l => rfl, fun l a b => rfl, fun LΨ l => rfl⟩, ?_⟩
  intro K d0 x σ φ L hK hφ lam l n hn
  refine ⟨fun hS => ⟨RatesPair.gram_mse d0 hK x σ hφ lam hn l hS, fun a b =>
      ⟨RatesPair.cross_mse d0 hK x σ hφ lam hn l hS a b, RatesPair.cross_l1 d0 hK x σ hφ lam hn l hS a b⟩⟩,
    fun hS Ψ LΨ hΨ => ⟨RatesPair.test_mse d0 hK x σ hφ lam hn l hS hΨ,
      RatesPair.test_l1 d0 hK x σ hφ lam hn l hS hΨ⟩⟩

theorem mlp_pair_rate_unbounded_identity_holds : mlp_pair_rate_unbounded_identity := by
  refine ⟨fun S ha hd => ⟨rfl, fun v => RatesPair.pairLam_le S ha hd v⟩,
    fun S ha hd g hg => RatesPair.gaussK_pair S ha hd hg,
    fun d0 x x' σ φ L hφ l hS => RatesPair.kernelK_pair σ hφ x x' l hS, ?_⟩
  intro d0 x x' σ φ L hφ l n hn
  exact ⟨fun hS => ⟨RatesPair.pair_cross_mse hφ x x' hn l hS, RatesPair.pair_cross_l1 hφ x x' hn l hS⟩,
    fun hS ψ Lψ hψ => ⟨RatesPair.pair_test_mse hφ x x' hn l hS hψ, RatesPair.pair_test_l1 hφ x x' hn l hS hψ⟩⟩

theorem mlp_training_step_rate_identity_holds : mlp_training_step_rate_identity := by
  refine ⟨fun φ Lφ M η ξ ξ' => rfl, fun d => rfl, fun φ Lφ M Lℓ Bℓ η ξ ξ' => rfl, ?_⟩
  intro d φ φ' dloss Lφ M Lℓ Bℓ η ξ ξ' hφ hφ'm hM hB hLℓ n hn
  exact ⟨RatesPair.out_init_rate hφ ξ hn, RatesPair.outAfter_rate hφ hφ'm hM hB hLℓ η ξ ξ' hn⟩

end TensorEngine
