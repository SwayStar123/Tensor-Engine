/- The forward identities of act (tanh, SiLU, sigmoid-family, ReLU, abs, leaky ReLU), gain and reshape; kept apart
   from `Proofs/Elementwise.lean` so that `AbsInt` does not depend on the norm proofs. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Generated.Elementwise
import TensorEngine.OpsReal.ElementwiseVjp
import TensorEngine.Proofs.Gelu.Elementwise
import TensorEngine.OpsReal.GeluTanh
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Ops

lemma abs_half_mul_one_add_tanh_le (z u : ℝ) : |z / 2 * (1 + Real.tanh u)| ≤ |z| := by
  have h1 := Real.tanh_lt_one u
  have h2 := Real.neg_one_lt_tanh u
  rw [abs_mul, abs_of_pos (by linarith : (0 : ℝ) < 1 + Real.tanh u), abs_div, abs_two]
  nlinarith [abs_nonneg z]

lemma abs_geluTanh_le (z : ℝ) : |Ops.geluTanh z| ≤ |z| := by
  rw [geluTanh_real]
  exact abs_half_mul_one_add_tanh_le _ _

lemma abs_scalarSin_le (z : ℝ) : |Ops.Scalar.sin z| ≤ |z| := by
  rw [sin_real]
  exact Real.abs_sin_le_abs

theorem act_bounded_forward_identity_holds : act_bounded_forward_identity := by
  refine ⟨fun z => ?_, fun z => abs_silu_facts z, Gelu.bounded_forward.1, abs_relu6_facts, abs_hardswish_facts,
    fun z => ⟨abs_geluTanh_le z, abs_scalarSin_le z⟩, fun n x => ⟨?_, ?_⟩, ?_⟩
  · simpa only [tanhAct_real] using abs_tanh_facts z
  · simpa using meanSquare_le_mul (fun i => Ops.geluTanh (x i)) x 1
      fun i => by simpa using sq_le_of_abs_le (abs_geluTanh_le (x i))
  · simpa using meanSquare_le_mul (fun i => Ops.Scalar.sin (x i)) x 1
      fun i => by simpa using sq_le_of_abs_le (abs_scalarSin_le (x i))
  intro n R x hx
  obtain ⟨hg1, hg2⟩ := Gelu.bounded_forward.2 n R x hx
  have hT : ∀ i, |Ops.tanhAct (x i)| ≤ |x i| ∧ |Ops.tanhAct (x i)| ≤ 1 ∧
      |x i| / (1 + |x i|) ≤ |Ops.tanhAct (x i)| := fun i => by
    simpa only [tanhAct_real] using abs_tanh_facts (x i)
  refine ⟨?_, ?_, ?_, ?_, ?_, hg1, hg2, ?_, ?_, fun hR => ?_⟩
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
  · simpa using meanSquare_le_mul (fun i => Ops.relu6 (x i)) x 1
      fun i => by simpa using sq_le_of_abs_le (abs_relu6_facts (x i)).1
  · simpa using meanSquare_le_mul (fun i => Ops.hardswish (x i)) x 1
      fun i => by simpa using sq_le_of_abs_le (abs_hardswish_facts (x i)).1
  · refine mul_meanSquare_le (fun i => Ops.hardswish (x i)) x _ fun i => ?_
    have hc : 0 ≤ 1 / 2 - R / 6 := by linarith
    have h : |x i| * (1 / 2 - R / 6) ≤ |Ops.hardswish (x i)| :=
      le_trans (mul_le_mul_of_nonneg_left (by linarith [hx i]) (abs_nonneg _)) (abs_hardswish_facts (x i)).2
    have := pow_le_pow_left₀ (mul_nonneg (abs_nonneg _) hc) h 2
    rw [mul_pow, sq_abs, sq_abs] at this
    nlinarith

theorem act_relu_forward_identity_holds : act_relu_forward_identity := fun c z hc => by
  simp only [relu_real]
  rw [mul_max_of_nonneg _ _ hc, mul_zero]

theorem act_abs_forward_identity_holds : act_abs_forward_identity :=
  ⟨fun c z hc => by rw [absAct_real, absAct_real, abs_mul, abs_of_nonneg hc], fun z => by rw [absAct_real, sq_abs]⟩

theorem act_leaky_relu_forward_identity_holds : act_leaky_relu_forward_identity := by
  refine ⟨fun s c z hc => ?_, fun s hs0 hs1 z => ?_⟩
  swap
  · simp only [leakyRelu_real]
    split_ifs
    · exact ⟨mul_le_of_le_one_left (sq_nonneg z) (by nlinarith), le_rfl⟩
    · rw [mul_pow]
      exact ⟨(mul_comm _ _).le, mul_le_of_le_one_right (sq_nonneg z) (by nlinarith)⟩
  simp only [leakyRelu_real]
  rcases hc.lt_or_eq with hc | hc
  · have e : (0 < c * z) = (0 < z) := propext ⟨fun h => pos_of_mul_pos_right h hc.le, mul_pos hc⟩
    simp only [e]
    split_ifs <;> ring
  · subst hc
    simp

theorem act_leaky_relu_forward_scaling_holds : act_leaky_relu_forward_scaling := by
  intro N ξ hN
  simp

theorem act_abs_forward_scaling_holds : act_abs_forward_scaling := by
  intro N ξ hN
  simp

theorem gain_forward_identity_holds : gain_forward_identity := by
  intro n lo hi w x
  exact ⟨meanSquare_mul_right x w, fun c => meanSquare_const_mul x c,
    (meanSquare_mul_bounds lo hi x w).1, (meanSquare_mul_bounds lo hi x w).2⟩

theorem reshape_forward_identity_holds : reshape_forward_identity := by
  intro m n σ x hσ
  have hmn : m = n := by
    have := Fintype.card_congr (Equiv.ofBijective σ hσ)
    simpa using this
  subst hmn
  rw [meanSquare_eq, meanSquare_eq]
  simp only [reindex]
  rw [hσ.sum_comp (fun j => x j ^ 2)]

end TensorEngine
