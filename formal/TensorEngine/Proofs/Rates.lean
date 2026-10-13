/- Proofs of the generated claim statements of area Rates (`TensorEngine/Generated/Rates.lean`, generated
   from `tensor_engine/claims/rates.py`). One `<claim>_identity_holds` per claim.

   The lemmas: `Rates/Gaussian.lean` (Lipschitz functions; the exact mean-square error of an iid average; the
   fourth moment of φ(Z); Lipschitz dependence of Gaussian averages on √v), `Rates/MLP.lean` (one layer given the
   previous ones via Tonelli over the product weight law; the induction over depth for the input's mean square;
   the pre-activations' mean square and Lipschitz test functions; the degenerate case q_l = 0), `Rates/L1.lean`
   (Jensen for lower integrals: the L¹ rates). Two inputs: `Rates/Ortho.lean` (the law of a pair of rows:
   Gram–Schmidt and rotation invariance), `Rates/Chol.lean` (Cholesky perturbation), `Rates/Gauss2.lean`
   (Gaussian pair averages), `Rates/PairLayer.lean` (one layer), `Rates/Pair.lean` (depth). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Generated.Rates
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.Rates.Pair

open MeasureTheory ProbabilityTheory

namespace TensorEngine

theorem mlp_init_rate_identity_holds : mlp_init_rate_identity := by
  refine ⟨fun σ φ L q0 n => ⟨rfl, fun l => rfl, fun l => rfl, fun Lψ l => rfl, fun hL hn l =>
    ⟨Rates.postConst_nonneg σ φ hL q0 n l, Rates.postConst_le_one σ φ hL q0 hn l,
      fun m hnm => Rates.postConst_antitone σ φ hL q0 hn hnm l⟩⟩, ?_⟩
  intro d0 x σ φ L hφ l n hn
  exact ⟨Rates.pre_ms_mse d0 x σ hφ hn l, Rates.pre_ms_l1 d0 x σ hφ hn l, fun ψ Lψ hψ =>
    ⟨Rates.pre_test_mse d0 x σ hφ hn l hψ, Rates.pre_test_l1 d0 x σ hφ hn l hψ⟩⟩

theorem mlp_pair_rate_identity_holds : mlp_pair_rate_identity := by
  refine ⟨fun σ φ d0 x x' => ⟨rfl, fun l => rfl⟩, fun S ha hd => Rates.gauss2_moments S ha hd, fun S => rfl,
    fun σ φ B L d0 x x' n => ⟨rfl, fun l => rfl, fun l => rfl, fun Lψ l => rfl⟩, ?_⟩
  intro d0 x x' σ φ L B hφ hB l n hn hS
  have hS' := fun k (hk : k < l) => hS k hk.le
  have hd0 : 2 ≤ d0 := Rates.two_le_of_nondeg σ φ x x' (hS 0 (Nat.zero_le l)).1 (hS 0 (Nat.zero_le l)).2
  exact ⟨Rates.pair_cross_mse d0 x x' σ hφ hB hd0 hn l hS', Rates.pair_cross_l1 d0 x x' σ hφ hB hd0 hn l hS',
    fun ψ Lψ hψ => ⟨Rates.pair_test_mse d0 x x' σ hφ hB hd0 hn l hS hψ,
      Rates.pair_test_l1 d0 x x' σ hφ hB hd0 hn l hS hψ⟩⟩

end TensorEngine
