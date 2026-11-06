/- The forward identities of act (tanh, SiLU, sigmoid-family, ReLU), gain and reshape; kept apart from `Proofs/Elementwise.lean` so
   that `AbsInt` does not depend on the norm proofs. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Generated.Elementwise
import TensorEngine.OpsReal.ElementwiseVjp
import TensorEngine.Proofs.Gelu.Elementwise

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Ops

/-- `z²/2 ≤ (z s)² + (−z (1 − s))² ≤ z²` for `s ∈ [0, 1]` (the activations `z s(z)` with `s(z) + s(−z) = 1`). -/
theorem act_pair_bounds {z s : ℝ} (h0 : 0 ≤ s) (h1 : s ≤ 1) :
    z ^ 2 / 2 ≤ (z * s) ^ 2 + (-z * (1 - s)) ^ 2 ∧ (z * s) ^ 2 + (-z * (1 - s)) ^ 2 ≤ z ^ 2 := by
  constructor <;> nlinarith [sq_nonneg (2 * s - 1), mul_nonneg h0 (sub_nonneg.mpr h1), sq_nonneg z,
    mul_nonneg (sq_nonneg z) (mul_nonneg h0 (sub_nonneg.mpr h1))]

/-- relu6: `|relu6 z| ≤ |z|`, `relu6(z)² + relu6(−z)² = min(z², 36)`. -/
theorem relu6_facts (z : ℝ) : |Ops.relu6 z| ≤ |z| ∧ Ops.relu6 z ^ 2 + Ops.relu6 (-z) ^ 2 = min (z ^ 2) 36 := by
  have key : ∀ y : ℝ, 0 ≤ y → Ops.relu6 y = min y 6 ∧ Ops.relu6 (-y) = 0 := fun y hy => by
    simp only [relu6_real]
    rw [max_eq_left hy, max_eq_right (neg_nonpos.mpr hy), min_eq_left (by norm_num : (0 : ℝ) ≤ 6)]
    exact ⟨rfl, rfl⟩
  have sq : ∀ y : ℝ, 0 ≤ y → min y 6 ^ 2 = min (y ^ 2) 36 := fun y hy => by
    rcases le_total y 6 with h | h
    · rw [min_eq_left h, min_eq_left (by nlinarith)]
    · rw [min_eq_right h, min_eq_right (by nlinarith)]
      norm_num
  have bound : ∀ y : ℝ, 0 ≤ y → |min y 6| ≤ y := fun y hy => by
    rw [abs_of_nonneg (le_min hy (by norm_num))]
    exact min_le_left _ _
  rcases le_total 0 z with h | h
  · obtain ⟨e1, e2⟩ := key z h
    rw [e1, e2, abs_of_nonneg h]
    exact ⟨bound z h, by rw [sq z h]; ring⟩
  · obtain ⟨e1, e2⟩ := key (-z) (neg_nonneg.mpr h)
    rw [neg_neg] at e2
    rw [e1, e2, abs_of_nonpos h, ← neg_sq z]
    exact ⟨by simpa using h, by rw [sq (-z) (neg_nonneg.mpr h)]; ring⟩

/-- hardswish `z hardsigmoid(z)`: `|·| ≤ |z|` and the pairing `z²/2 ≤ φ(z)² + φ(−z)² ≤ z²` (`hs(z) + hs(−z) = 1`). -/
theorem hardSwish_facts (z : ℝ) : |Ops.hardSwish z| ≤ |z| ∧ z ^ 2 / 2 ≤ Ops.hardSwish z ^ 2 + Ops.hardSwish (-z) ^ 2 ∧
    Ops.hardSwish z ^ 2 + Ops.hardSwish (-z) ^ 2 ≤ z ^ 2 := by
  obtain ⟨h0, h1⟩ := hardSigmoid_bounds z
  rw [hardSwish_real, hardSwish_real, show Ops.hardSigmoid (-z) = 1 - Ops.hardSigmoid z by
    linarith [hardSigmoid_add_neg z]]
  refine ⟨?_, act_pair_bounds h0 h1⟩
  rw [abs_mul, abs_of_nonneg h0]
  exact mul_le_of_le_one_right (abs_nonneg z) h1

theorem act_bounded_forward_identity_holds : act_bounded_forward_identity := by
  refine ⟨fun z => ?_, fun z => abs_silu_facts z, Gelu.bounded_forward.1, relu6_facts, hardSwish_facts, ?_⟩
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
  · simpa using meanSquare_le_mul (fun i => Ops.relu6 (x i)) x 1
      fun i => by simpa using sq_le_of_abs_le (relu6_facts (x i)).1
  · simpa using meanSquare_le_mul (fun i => Ops.hardSwish (x i)) x 1
      fun i => by simpa using sq_le_of_abs_le (hardSwish_facts (x i)).1

theorem act_relu_forward_identity_holds : act_relu_forward_identity := by
  refine ⟨fun c z hc => ?_, gaussian_relu_sq⟩
  simp only [relu_real]
  rw [mul_max_of_nonneg _ _ hc, mul_zero]

theorem act_abs_forward_identity_holds : act_abs_forward_identity := by
  refine ⟨fun c z hc => by rw [abs_mul, abs_of_nonneg hc], fun v => ?_⟩
  simpa using integral_sq_gaussianReal_zero v

theorem act_leaky_relu_forward_identity_holds : act_leaky_relu_forward_identity := by
  intro s
  have hpair : ∀ z : ℝ, Ops.leakyRelu s z ^ 2 + Ops.leakyRelu s (-z) ^ 2 = (1 + s ^ 2) * z ^ 2 := fun z => by
    simp only [leakyRelu_real]
    rcases eq_or_ne z 0 with rfl | hz
    · simp
    split_ifs with h1 h2 h2
    · linarith
    · ring
    · ring
    · rcases hz.lt_or_gt with h | h <;> linarith
  refine ⟨fun c z hc => ?_, fun v => ?_⟩
  · simp only [leakyRelu_real]
    rcases hc.lt_or_eq with hc | hc
    · have e : (0 < c * z) = (0 < z) := propext ⟨fun h => pos_of_mul_pos_right h hc.le, mul_pos hc⟩
      simp only [e]
      split_ifs <;> ring
    · subst hc
      simp
  set μ := gaussianReal 0 v with hμ
  have hm : Measurable (Ops.leakyRelu s) := by
    simp only [funext (leakyRelu_real s)]
    exact Measurable.ite measurableSet_Ioi measurable_id (measurable_id.mul_const s)
  have hsq : Integrable (fun z : ℝ => z ^ 2) μ := (memLp_id_gaussianReal (μ := 0) (v := v) 2).integrable_sq
  have hle : ∀ z : ℝ, ‖Ops.leakyRelu s z ^ 2‖ ≤ (1 + s ^ 2) * z ^ 2 := fun z => by
    rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
    nlinarith [hpair z, sq_nonneg (Ops.leakyRelu s (-z))]
  have hI : Integrable (fun z => Ops.leakyRelu s z ^ 2) μ :=
    (hsq.const_mul _).mono' (hm.pow_const 2).aestronglyMeasurable (Filter.Eventually.of_forall hle)
  have hIn : Integrable (fun z => Ops.leakyRelu s (-z) ^ 2) μ :=
    (hsq.const_mul _).mono' ((hm.comp measurable_neg).pow_const 2).aestronglyMeasurable
      (Filter.Eventually.of_forall fun z => by simpa using hle (-z))
  have hneg : ∫ z, Ops.leakyRelu s (-z) ^ 2 ∂μ = ∫ z, Ops.leakyRelu s z ^ 2 ∂μ := by
    have := integral_map (μ := μ) (φ := fun z : ℝ => -z) (f := fun z => Ops.leakyRelu s z ^ 2)
      measurable_neg.aemeasurable (hm.pow_const 2).aestronglyMeasurable
    rw [hμ, gaussianReal_map_neg] at this
    simpa using this.symm
  have hsum : ∫ z, (Ops.leakyRelu s z ^ 2 + Ops.leakyRelu s (-z) ^ 2) ∂μ = (1 + s ^ 2) * v := by
    simp_rw [hpair]
    rw [integral_const_mul, integral_sq_gaussianReal_zero v]
  rw [integral_add hI hIn, hneg] at hsum
  linarith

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
