/- The forward identities of act (tanh, SiLU, sigmoid-family, ReLU, abs, leaky ReLU), gain and reshape; kept apart
   from `Proofs/Elementwise.lean` so that `AbsInt` does not depend on the norm proofs. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Generated.Elementwise
import TensorEngine.OpsReal.ElementwiseVjp
import TensorEngine.Proofs.Gelu.Elementwise

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Ops

theorem act_bounded_forward_identity_holds : act_bounded_forward_identity := by
  refine ⟨fun z => ?_, fun z => abs_silu_facts z, Gelu.bounded_forward.1, abs_relu6_facts, abs_hardswish_facts,
    fun n x => ?_, fun n R x hx => ?_⟩
  · simpa only [tanhAct_real] using abs_tanh_facts z
  all_goals have hT : ∀ z : ℝ, |Ops.tanhAct z| ≤ |z| ∧ |Ops.tanhAct z| ≤ 1 ∧
      |z| / (1 + |z|) ≤ |Ops.tanhAct z| := fun z => by simpa only [tanhAct_real] using abs_tanh_facts z
  · refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
    · simpa using meanSquare_le_mul (fun i => Ops.tanhAct (x i)) x 1
        fun i => by simpa using sq_le_of_abs_le (hT (x i)).1
    · exact meanSquare_le_one _ fun i => by
        simpa using pow_le_pow_left₀ (abs_nonneg _) (hT (x i)).2.1 2
    · simpa using meanSquare_le_mul (fun i => Ops.silu (x i)) x 1
        fun i => by simpa using sq_le_of_abs_le (abs_silu_facts (x i)).1
    · simpa using meanSquare_le_mul (fun i => Ops.gelu (x i)) x 1
        fun i => by simpa using sq_le_of_abs_le (Gelu.bounded_forward.1 (x i)).1
    · simpa using meanSquare_le_mul (fun i => Ops.relu6 (x i)) x 1
        fun i => by simpa using sq_le_of_abs_le (abs_relu6_facts (x i)).1
    · simpa using meanSquare_le_mul (fun i => Ops.hardswish (x i)) x 1
        fun i => by simpa using sq_le_of_abs_le (abs_hardswish_facts (x i)).1
  refine ⟨?_, ?_, (Gelu.bounded_forward.2 n R x hx).2, fun hR => ?_⟩
  · have := mul_meanSquare_le (fun i => Ops.tanhAct (x i)) x (1 / (1 + R) ^ 2) fun i => by
      have hR : 0 ≤ R := le_trans (abs_nonneg _) (hx i)
      refine sq_div_le_of (by positivity) (le_trans ?_ (hT (x i)).2.2)
      exact div_le_div_of_nonneg_left (abs_nonneg _) (by positivity) (by linarith [hx i])
    simpa [div_eq_mul_inv, mul_comm] using this
  · have := mul_meanSquare_le (fun i => Ops.silu (x i)) x (1 / (1 + Real.exp R) ^ 2) fun i => by
      refine sq_div_le_of (by positivity) (le_trans ?_ (abs_silu_facts (x i)).2)
      exact div_le_div_of_nonneg_left (abs_nonneg _) (by positivity)
        (by linarith [Real.exp_le_exp.mpr (hx i)])
    simpa [div_eq_mul_inv, mul_comm] using this
  · refine mul_meanSquare_le (fun i => Ops.hardswish (x i)) x _ fun i => ?_
    have hc : 0 ≤ 1 / 2 - R / 6 := by linarith
    have h : |x i| * (1 / 2 - R / 6) ≤ |Ops.hardswish (x i)| :=
      le_trans (mul_le_mul_of_nonneg_left (by linarith [hx i]) (abs_nonneg _)) (abs_hardswish_facts (x i)).2
    have := pow_le_pow_left₀ (mul_nonneg (abs_nonneg _) hc) h 2
    rw [mul_pow, sq_abs, sq_abs] at this
    nlinarith

theorem act_relu_forward_identity_holds : act_relu_forward_identity := by
  refine ⟨fun c z => ?_, fun s => ?_⟩
  · simp only [relu_real]
    rw [mul_max_of_nonneg _ _ (abs_nonneg c), mul_zero]
  · rw [gaussian_relu_sq, Real.coe_toNNReal _ (sq_nonneg s)]

theorem act_abs_forward_identity_holds : act_abs_forward_identity := by
  have hsq : ∀ z : ℝ, Ops.absAct z ^ 2 = z ^ 2 := fun z => by rw [absAct_real, sq_abs]
  refine ⟨fun c z => by rw [absAct_real, absAct_real, abs_mul], fun n x => ?_, fun s => ?_⟩
  · simp only [meanSquare_eq, hsq, one_mul]
  · simp only [hsq, mul_one]
    rw [integral_sq_gaussianReal_zero, Real.coe_toNNReal _ (sq_nonneg s)]

theorem act_leaky_relu_forward_identity_holds : act_leaky_relu_forward_identity := by
  refine ⟨fun s => ?_, fun s hs0 hs1 z => ?_⟩
  swap
  · simp only [leakyRelu_real]
    split_ifs
    · exact ⟨mul_le_of_le_one_left (sq_nonneg z) (by nlinarith), le_rfl⟩
    · rw [mul_pow]
      exact ⟨(mul_comm _ _).le, mul_le_of_le_one_right (sq_nonneg z) (by nlinarith)⟩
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
