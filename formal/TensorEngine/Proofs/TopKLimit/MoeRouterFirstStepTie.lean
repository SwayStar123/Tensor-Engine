/- Proof of `moe_router_first_step_tie_identity` (`tensor_engine/claims/topk_limit.py`). -/
import TensorEngine.Generated.TopKLimit
import TensorEngine.Proofs.TopKLimit.MoeRouterFirstStepTie.FrozenStep

namespace TensorEngine

open TopKLimit TopKLimit.FirstStepTie

theorem moe_router_first_step_tie_identity_holds : moe_router_first_step_tie_identity := by
  intro B N act dact φ dφ hreg k η β₁ β₂ ε hε hβ₁ hβ₂ dl hdl xs b e
  have hc (j) : Continuous (dl j) := by
    obtain ⟨_, hj⟩ := hdl j
    exact hj.continuous
  let sel (n : ℕ) (θ : MoeW N n) (j : Fin B) :=
    moeSel act φ k (1 / (n : ℝ)) none θ (xs j)
  have sgd : LipschitzWith (abs η).toNNReal (fun g : ℝ => η * g) := by
    apply LipschitzWith.of_dist_le_mul
    intro x y
    simp [Real.dist_eq, ← mul_sub, abs_mul, Real.coe_toNNReal _ (abs_nonneg _)]
  have adam : LipschitzWith (|η| / ε).toNNReal (fun g : ℝ => η * g / (|g| + ε)) := by
    apply LipschitzWith.of_dist_le_mul
    intro x y
    rw [Real.dist_eq, Real.dist_eq, Real.coe_toNNReal _ (by positivity)]
    exact adam_first_lipschitz_bound η ε hε x y
  constructor
  · change Programs.CvP (moeLaw N) (fun n θ => moeLogit act (1 / (n : ℝ))
      (moeSgdStep act dact φ dφ (1 / (n : ℝ)) η dl xs (sel n θ) θ) (xs b) e) 0
    simp_rw [moeLogit_sgd_eq]
    exact small_choose (fun S => frozen_step_small hreg sgd (by simp) dl hc xs S (xs b) e) sel
  · change Programs.CvP (moeLaw N) (fun n θ => moeLogit act (1 / (n : ℝ))
      (moeAdamStep act dact φ dφ (1 / (n : ℝ)) η β₁ β₂ ε dl xs (sel n θ) 0 (moeAdamInit θ)).1
      (xs b) e) 0
    simp_rw [moeLogit_adam_eq _ _ _ _ _ _ _ _ η β₁ β₂ ε hβ₁.2 hβ₂.2]
    exact small_choose (fun S => frozen_step_small hreg adam (by simp) dl hc xs S (xs b) e) sel

end TensorEngine
