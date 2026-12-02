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
  refine ⟨fun z => ?_, fun z => abs_silu_facts z, Gelu.bounded_forward.1, abs_relu6_facts, abs_hardswish_facts, ?_⟩
  · simpa only [tanhAct_real] using abs_tanh_facts z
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

theorem act_relu_forward_identity_holds : act_relu_forward_identity := by
  refine ⟨fun c z hc => ?_, gaussian_relu_sq⟩
  simp only [relu_real]
  rw [mul_max_of_nonneg _ _ hc, mul_zero]

theorem act_abs_forward_identity_holds : act_abs_forward_identity := by
  refine ⟨fun c z hc => by rw [absAct_real, absAct_real, abs_mul, abs_of_nonneg hc], fun v => ?_⟩
  simpa [absAct_real] using integral_sq_gaussianReal_zero v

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
  intro m n σ x hσ
  have hmn : m = n := by
    have := Fintype.card_congr (Equiv.ofBijective σ hσ)
    simpa using this
  subst hmn
  rw [meanSquare_eq, meanSquare_eq]
  simp only [reindex]
  rw [hσ.sum_comp (fun j => x j ^ 2)]

theorem reshape_selection_identity_holds : reshape_selection_identity := by
  classical
  constructor
  · intro m n r σ x hr
    rw [nat_mul_meanSquare, mul_assoc, nat_mul_meanSquare]
    simp only [reindex]
    rw [← Finset.sum_fiberwise Finset.univ σ (fun i => x (σ i) ^ 2), Finset.mul_sum]
    refine Finset.sum_le_sum fun j _ => ?_
    calc
      (∑ i with σ i = j, x (σ i) ^ 2) = ∑ i with σ i = j, x j ^ 2 :=
        Finset.sum_congr rfl fun i hi => by rw [(Finset.mem_filter.mp hi).2]
      _ = ((Finset.univ.filter fun i => σ i = j).card : ℝ) * x j ^ 2 := by simp [nsmul_eq_mul]
      _ ≤ (r : ℝ) * x j ^ 2 := mul_le_mul_of_nonneg_right (by exact_mod_cast hr j) (sq_nonneg _)
  · intro m n σ x c hm _ h
    calc
      c * ((n : ℝ) / m) * meanSquare n x = (c * n * meanSquare n x) / m := by ring
      _ ≤ meanSquare m (reindex σ x) := (div_le_iff₀ hm).2 (by simpa only [mul_comm] using h)

theorem concat_backward_slice_identity_holds : concat_backward_slice_identity := by
  intro m n σ g C hm hσ hcount
  have hrep (j : Fin n) : (Finset.univ.filter fun i => σ i = j).card ≤ 1 := by
    apply Finset.card_le_one.mpr
    intro a ha b hb
    exact hσ ((Finset.mem_filter.mp ha).2.trans (Finset.mem_filter.mp hb).2.symm)
  have henergy := reshape_selection_identity_holds.1 m n 1 σ g hrep
  simp only [Nat.cast_one, one_mul] at henergy
  refine le_of_mul_le_mul_left ?_ hm
  calc
    (m : ℝ) * meanSquare m (reindex σ g) ≤ n * meanSquare n g := henergy
    _ ≤ (C * m) * meanSquare n g := mul_le_mul_of_nonneg_right hcount (Ops.meanSquare_nonneg n g)
    _ = (m : ℝ) * (C * meanSquare n g) := by ring

end TensorEngine
