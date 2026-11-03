/- Proofs of the generated claim statements of area Rates (`TensorEngine/Generated/Rates.lean`, generated
   from `tensor_engine/claims/rates.py`). One `<claim>_identity_holds` per claim.

   The lemmas: `Rates/Gaussian.lean` (Lipschitz functions; the exact mean-square error of an iid average; the
   fourth moment of φ(Z); Lipschitz dependence of Gaussian averages on √v), `Rates/MLP.lean` (one layer given the
   previous ones via Tonelli over the product weight law; the induction over depth for the input's mean square;
   the pre-activations' mean square and Lipschitz test functions; the degenerate case q_l = 0), `Rates/L1.lean`
   (Jensen for lower integrals: the L¹ rates). Two inputs: `Rates/Ortho.lean` (the law of a pair of rows:
   Gram–Schmidt and rotation invariance), `Rates/Chol.lean` (Cholesky perturbation), `Rates/Gauss2.lean`
   (Gaussian pair averages), `Rates/PairLayer.lean` (one layer), `Rates/Pair.lean` (depth). Homogeneous φ and the
   first layer: `Rates/HomDefs.lean`, `Rates/Hom.lean`. Used-once programs: `Rates/UsedOnce*.lean`. The residual MLP:
   `Rates/ResidualRate.lean` (rate), `Rates/ResidualWindow.lean` (executed embedding, RMS window). Also
   `Rates/Embed.lean`, `Rates/GaussWsum.lean`, `Rates/MeasMs.lean`. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Generated.Rates
import TensorEngine.Proofs.Rates.GaussWsum
import TensorEngine.Proofs.Rates.Hom
import TensorEngine.Proofs.Rates.MeasMs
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

theorem used_once_init_rate_identity_holds : used_once_init_rate_identity :=
  ⟨fun σ φ Lφ w => ⟨fun k => rfl, fun k e => rfl, fun k => ⟨Rates.uoE_succ_last σ φ Lφ w k, fun j =>
    Rates.uoE_succ_castSucc σ φ Lφ w k j⟩, fun k a => rfl⟩,
    fun _ _ _ _ hlip n k hn => Rates.used_once_init_rate hlip n k hn⟩

theorem residual_init_rate_identity_holds : residual_init_rate_identity :=
  fun act La s0 σw c L hlip n l hn => Rates.residual_init_rate act La s0 σw c L hlip n l hn

theorem mlp_init_rate_homogeneous_identity_holds : mlp_init_rate_homogeneous_identity :=
  ⟨fun σ φ q0 n => ⟨rfl, fun l => rfl, rfl, fun l => rfl, fun l => rfl⟩, fun φ => ⟨rfl, rfl⟩,
    fun σ φ q0 hh n m hn h l => Rates.homMs_antitone σ q0 hh hn h l,
    fun d0 x σ φ hh l n hn => Rates.mlp_init_rate_homogeneous d0 x σ φ hh l n hn⟩

theorem first_layer_rate_identity_holds : first_layer_rate_identity :=
  fun d0 x σ φ n hn => Rates.first_layer_rate d0 x σ φ n hn

theorem gauss_iter_wsum_identity_holds : gauss_iter_wsum_identity :=
  fun m a f La p => Rates.gaussIter_wsum m a f La p

theorem embed_law_identity_holds : embed_law_identity :=
  fun n d0 s x => Rates.embed_law n d0 s x

theorem rms_window_identity_holds : rms_window_identity :=
  ⟨fun μ s X hX r M w n hw hM h => RatesGen.rms_wsum μ s X hX r M w n hw hM h,
    fun μ X hX rlo rhi rt x F M n hlo h1 h2 hx1 hx2 hF h =>
      RatesGen.rms_window_interval μ X hX rlo rhi rt x F M n hlo h1 h2 hx1 hx2 hF h⟩

theorem residual_init_window_identity_holds : residual_init_window_identity :=
  fun act La s σw c L hlip d0 _ P x w hw n l hn hl rlo rhi rt F hlo h1 h2 hx1 hx2 hF =>
    Rates.residual_init_window act La s σw c L hlip d0 P x w hw n l hn hl rlo rhi rt F hlo h1 h2 hx1 hx2 hF

theorem mse_window_interval_identity_holds : mse_window_interval_identity :=
  fun μ X hX rlo rhi rt x F M n hlo h1 h2 hx1 hx2 hF h =>
    RatesGen.mse_window_interval μ X hX rlo rhi rt x F M n hlo h1 h2 hx1 hx2 hF h

end TensorEngine
