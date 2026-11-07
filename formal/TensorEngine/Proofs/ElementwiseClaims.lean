/- The forward identities of act (tanh, SiLU, sigmoid-family, ReLU), gain and reshape; kept apart from `Proofs/Elementwise.lean` so
   that `AbsInt` does not depend on the norm proofs. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Generated.Elementwise
import TensorEngine.Proofs.Gelu.Elementwise

namespace TensorEngine

open Ops

theorem act_bounded_forward_identity_holds : act_bounded_forward_identity := by
  have hR6 : ∀ z : ℝ, |Ops.relu6 z| ≤ |z| := fun z => by
    simp only [relu6_real]
    rcases le_total 0 z with h | h
    · rw [max_eq_left h, abs_of_nonneg (le_min h (by norm_num)), abs_of_nonneg h]; exact min_le_left _ _
    · rw [max_eq_right h, min_eq_left (by norm_num : (0 : ℝ) ≤ 6), abs_zero]; exact abs_nonneg z
  have hHS : ∀ z : ℝ, |z * Ops.hardSigmoid z| ≤ |z| := fun z => by
    simp only [hardSigmoid_real]
    rw [abs_mul, abs_of_nonneg (show (0 : ℝ) ≤ min (max (z / 6 + 1 / 2) 0) 1 from
      le_min (le_max_right _ _) zero_le_one)]
    exact mul_le_of_le_one_right (abs_nonneg z) (min_le_right _ _)
  refine ⟨fun z => ?_, fun z => abs_silu_facts z, Gelu.bounded_forward.1, fun z => ⟨hR6 z, hHS z⟩, ?_⟩
  · simpa only [tanhAct_real] using abs_tanh_facts z
  intro n R x hx
  obtain ⟨hg1, hg2⟩ := Gelu.bounded_forward.2 n R x hx
  have hT : ∀ i, |Ops.tanhAct (x i)| ≤ |x i| ∧ |Ops.tanhAct (x i)| ≤ 1 ∧
      |x i| / (1 + |x i|) ≤ |Ops.tanhAct (x i)| := fun i => by
    simpa only [tanhAct_real] using abs_tanh_facts (x i)
  refine ⟨?_, ?_, ?_, ?_, ?_, hg1, hg2, ?_, ?_⟩
  · simpa using meanSquare_le_mul (fun i => Ops.tanhAct (x i)) x 1
      fun i => by simpa using sq_le_of_abs_le (hT i).1
  · exact meanSquare_le_one _ fun i => by
      simpa using pow_le_pow_left₀ (abs_nonneg _) (hT i).2.1 2
  · have := mul_meanSquare_le (fun i => Ops.tanhAct (x i)) x (1 / (1 + R) ^ 2) fun i => by
      have hR : 0 ≤ R := le_trans (abs_nonneg _) (hx i)
      refine sq_div_le_of (by positivity) (le_trans ?_ (hT i).2.2)
      exact div_le_div_of_nonneg_left (abs_nonneg _) (by positivity) (by linarith [hx i])
    simpa [div_eq_mul_inv, mul_comm] using this
  · simpa using meanSquare_le_mul (fun i => Ops.silu (x i)) x 1
      fun i => by simpa using sq_le_of_abs_le (abs_silu_facts (x i)).1
  · have := mul_meanSquare_le (fun i => Ops.silu (x i)) x (1 / (1 + Real.exp R) ^ 2) fun i => by
      refine sq_div_le_of (by positivity) (le_trans ?_ (abs_silu_facts (x i)).2)
      exact div_le_div_of_nonneg_left (abs_nonneg _) (by positivity)
        (by linarith [Real.exp_le_exp.mpr (hx i)])
    simpa [div_eq_mul_inv, mul_comm] using this
  · simpa using meanSquare_le_mul (fun i => Ops.relu6 (x i)) x 1 fun i => by simpa using sq_le_of_abs_le (hR6 (x i))
  · simpa using meanSquare_le_mul (fun i => x i * Ops.hardSigmoid (x i)) x 1
      fun i => by simpa using sq_le_of_abs_le (hHS (x i))

theorem act_relu_forward_identity_holds : act_relu_forward_identity := by
  refine ⟨fun c z hc => ?_, gaussian_relu_sq⟩
  simp only [relu_real]
  rw [mul_max_of_nonneg _ _ hc, mul_zero]

theorem gain_forward_identity_holds : gain_forward_identity := by
  intro n lo hi w x
  exact ⟨meanSquare_mul_right x w, fun c => meanSquare_const_mul x c,
    (meanSquare_mul_bounds lo hi x w).1, (meanSquare_mul_bounds lo hi x w).2⟩

theorem reshape_forward_identity_holds : reshape_forward_identity := by
  intro m n σ x
  constructor
  · intro hσ
    rw [nat_mul_meanSquare, nat_mul_meanSquare]
    simp only [reindex]
    calc ∑ i, x (σ i) ^ 2 = ∑ j ∈ Finset.univ.image σ, x j ^ 2 := by
          rw [Finset.sum_image (fun a _ b _ h => hσ h)]
      _ ≤ ∑ j, x j ^ 2 := Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _)
          fun j _ _ => sq_nonneg _
  · intro hσ
    have hmn : m = n := by
      have := Fintype.card_congr (Equiv.ofBijective σ hσ)
      simpa using this
    subst hmn
    rw [meanSquare_eq, meanSquare_eq]
    simp only [reindex]
    rw [hσ.sum_comp (fun j => x j ^ 2)]

end TensorEngine
