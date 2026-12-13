import TensorEngine.Proofs.BorelFeedback.VarDim.Witness
import TensorEngine.Generated.DyckConverse
import TensorEngine.Proofs.DyckConverse.Converse

namespace TensorEngine

open BorelFeedback.VarDim

theorem vardim_stein_inner_variance_identity_holds : vardim_stein_inner_variance_identity :=
  fun U _ _ T => vardim_stein_inner_variance U T

theorem vardim_stein_downstream_converse_identity_holds : vardim_stein_downstream_converse_identity :=
  fun U _ _ T => vardim_stein_downstream_converse U T

theorem vardim_stein_moving_centre_converse_identity_holds : vardim_stein_moving_centre_converse_identity :=
  fun U _ _ T => vardim_stein_moving_centre_converse U T

theorem vardim_stein_inner_converse_identity_holds : vardim_stein_inner_converse_identity :=
  fun U _ _ T => vardim_stein_inner_converse U T

/-- A direct return on widths j+1 and (j+1)² meets the inner hypothesis with δ = 1/4 and p = 2. -/
theorem vardim_stein_inner_witness :
    ∃ T : Refocusing directUsage 1 0,
      (∀ j ∈ T.derive.chain.tail, directUsage.skeleton.mat j ≠ directUsage.skeleton.mat 0) ∧
      0 ∈ T.derive.chain ∧
      ∀ j,
        let n := wideClass (1 : Fin 2) j
        (n.1 (directUsage.skeleton.outputClass 0) : ℝ)^(1/4 : ℝ) = T.monomial directUsage n := by
  let T : Refocusing directUsage 1 0 := ⟨instance_necessity.1, .leaf instance_necessity.2.1⟩
  refine ⟨T, by simp [T, Derivation.chain], by simp [T, Derivation.chain], ?_⟩
  intro j
  let n := wideClass (1 : Fin 2) j
  change (n.1 1 : ℝ)^(1/4 : ℝ) = √((n.1 1 : ℝ) / n.1 0) * 1
  have hx : (n.1 1 : ℝ) = ((j : ℝ)+1)^2 := by simp [n, wideClass]
  have hy : (n.1 0 : ℝ) = (j : ℝ)+1 := by simp [n, wideClass]
  have hs : ((j : ℝ)+1)^2 / (j+1) = j+1 := by field_simp
  rw [hx, hy, mul_one, hs, Real.sqrt_eq_rpow,
    ← Real.rpow_natCast_mul (by positivity)]
  norm_num

end TensorEngine
