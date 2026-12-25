/- Proofs of the generated claim statements of area ActLower (`TensorEngine/Generated/ActLower.lean`, generated
   from `tensor_engine/claims/act_lower.py`). One `<claim>_identity_holds` (and `<claim>_scaling_holds`
   when the claim has an exponent reading) per claim; `TensorEngine/Axioms/ActLower.lean` checks they use no
   `sorry`. The analysis is in `Proofs/ActLower/*.lean`: pointwise inequalities (`Pointwise`), their Gaussian and
   moment-only integrals (`Gaussian`), the rational bracket checks and their soundness (`Check`, `Brackets`), the
   independence factorisation of the backward maps and the kernel positivity (`Compose`), the relu6 / gelu_tanh /
   hardswish / sin moments (`Moments`), bounded_decay's slope (`BoundedDecay`), the remaining backward maps' Gaussian
   lower bounds (`Backward`); the deterministic leaky ReLU bounds are here. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import TensorEngine.Generated.ActLower
import TensorEngine.Proofs.ActLower.AbsMean
import TensorEngine.Proofs.ActLower.Backward
import TensorEngine.Proofs.ActLower.BoundedDecay
import TensorEngine.Proofs.ActLower.Brackets
import TensorEngine.Proofs.ActLower.HomMean
import TensorEngine.Proofs.Gelu.CdfSeries

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Ops

/-! ### act_tanh_lower -/

theorem act_tanh_lower_identity_holds : act_tanh_lower_identity := by
  refine ⟨fun X hX => ActLower.tanh_sq_lower_moments (μ := volume) X hX, fun v => ?_⟩
  have hlo := ActLower.gauss_tanh_sq_lower v
  refine ⟨hlo, le_trans ?_ hlo, ActLower.gauss_tanh_sq_upper v⟩
  have hv : (0 : ℝ) ≤ v := v.2
  rw [le_div_iff₀ (by positivity)]
  rcases le_total (v : ℝ) 1 with h | h
  · rw [min_eq_left h]; nlinarith
  · rw [min_eq_right h]; nlinarith

theorem act_tanh_lower_scaling_holds : act_tanh_lower_scaling := by
  intro N ξ hN hξ
  rw [one_mul]
  have hw0 : (0 : ℝ) ≤ (N ^ ξ) ^ 2 := sq_nonneg _
  have hw1 := ActLower.rpow_sq_le_one hN hξ
  have hlo := ActLower.gauss_tanh_sq_lower ((N ^ ξ) ^ 2).toNNReal
  have hup := ActLower.gauss_tanh_sq_upper ((N ^ ξ) ^ 2).toNNReal
  rw [Real.coe_toNNReal _ hw0] at hlo hup
  set w := (N ^ ξ) ^ 2
  constructor
  · refine le_trans ?_ hlo
    rw [le_div_iff₀ (by positivity)]
    nlinarith
  · refine hup.trans ?_
    -- 1 - 1/√(1 + 2w) ≤ w: (1 - w)² (1 + 2w) = 1 - w² (3 - 2w) ≤ 1
    have h := ActLower.le_one_div_sqrt (d := 1 - w) (x := 1 + 2 * w) (by linarith) (by positivity)
      (by nlinarith [mul_nonneg (sq_nonneg w) (by linarith : (0 : ℝ) ≤ 3 - 2 * w)])
    linarith

/-! ### act_silu_lower -/

theorem act_silu_lower_identity_holds : act_silu_lower_identity :=
  ⟨ActLower.sym_pair_sq (show Measurable fun z : ℝ => silu z by simp only [silu_real]; fun_prop)
    ActLower.silu_sq_add_ge ActLower.silu_sq_add_le,
    fun X R hX hR => ActLower.silu_sq_lower_moments (μ := volume) X hX hR⟩

theorem act_silu_lower_scaling_holds : act_silu_lower_scaling := fun _ _ _ =>
  ActLower.sym_scaling act_silu_lower_identity_holds.{0}.1

/-! ### act_relu_lower -/

theorem act_relu_lower_identity_holds : act_relu_lower_identity := fun μ hμ hz => by
  have hpair : ∀ z : ℝ, Ops.relu z ^ 2 + Ops.relu (-z) ^ 2 = z ^ 2 := fun z => by
    simp only [relu_real]
    rcases le_total z 0 with h | h
    · rw [max_eq_right h, max_eq_left (neg_nonneg.mpr h)]
      ring
    · rw [max_eq_left h, max_eq_right (neg_nonpos.mpr h)]
      ring
  have h := ActLower.sym_pair hμ (show Measurable fun z : ℝ => Ops.relu z by simp only [relu_real]; fun_prop)
    hz hz (fun z => (hpair z).ge) (fun z => (hpair z).le)
  constructor <;> linarith [h.1, h.2]

theorem act_relu_lower_scaling_holds : act_relu_lower_scaling := fun _ _ _ =>
  ActLower.sym_scaling act_relu_lower_identity_holds

/-! ### act_backward_lower -/

theorem act_backward_lower_identity_holds : act_backward_lower_identity := by
  refine ⟨fun G X hG hX hGX => ?_, fun v hv => ?_, fun v => (ActLower.gauss_tanhVjp_sq v).1,
    fun v => (ActLower.gauss_sigmoidVjp_sq v).1, fun v => ?_, fun v hv => ActLower.gauss_absVjp_sq hv,
    fun v hv => ActLower.gauss_relu6Vjp_sq hv, fun v hv => ActLower.gauss_hardSigmoidVjp_sq hv,
    fun v hv => ActLower.gauss_hardswishVjp_sq hv, fun v hv => ActLower.gauss_geluTanhVjp_sq hv,
    ActLower.gauss_sinVjp_sq, fun X hX => ⟨ActLower.tanhVjp_sq_lower_moments (μ := volume) X hX,
      ActLower.sigmoidVjp_sq_lower_moments (μ := volume) X hX⟩⟩
  · obtain ⟨a, b, c, d⟩ := ActLower.vjp_sq_indep G X hG hX hGX
    exact ⟨a, b, c, d, ActLower.vjp_sq_indep_more G X hG hX hGX⟩
  · rw [ActLower.gauss_reluVjp_sq v hv]
  · have := (ActLower.gauss_siluVjp_sq v).1
    linarith

theorem act_backward_lower_scaling_holds : act_backward_lower_scaling := by
  -- c (N^γ)² ≤ (N^γ)² E from c ≤ E
  have key : ∀ (N γ c E : ℝ), c ≤ E → c * (N ^ γ) ^ 2 ≤ (N ^ γ) ^ 2 * E := fun N γ c E h => by
    rw [mul_comm]; exact mul_le_mul_of_nonneg_left h (sq_nonneg _)
  -- N^ξ > 0, so the variance (N^ξ)² is a nonzero NNReal
  have hne : ∀ N ξ : ℝ, 0 < N → ((N ^ ξ) ^ 2).toNNReal ≠ 0 := fun N ξ hN h0 => by
    have hw : (0 : ℝ) < (N ^ ξ) ^ 2 := by have := Real.rpow_pos_of_pos hN ξ; positivity
    have := congrArg (fun x : NNReal => (x : ℝ)) h0
    simp only [Real.coe_toNNReal _ hw.le, NNReal.coe_zero] at this
    linarith
  refine ⟨fun N γ ξ hN => ?_, fun N γ ξ hN hξ => ?_⟩
  · rw [one_mul]
    have h := hne N ξ hN
    refine ⟨key N γ _ _ ?_, key N γ _ _ ?_, key N γ _ _ ?_, key N γ _ _ (ActLower.gauss_hardswishVjp_sq h),
      key N γ _ _ (ActLower.gauss_geluTanhVjp_sq h), key N γ _ _ ?_⟩
    · rw [ActLower.gauss_reluVjp_sq _ h]
    · have := (ActLower.gauss_siluVjp_sq ((N ^ ξ) ^ 2).toNNReal).1
      linarith
    · rw [ActLower.gauss_absVjp_sq h]
    · rw [ActLower.gauss_sinVjp_sq]
      linarith [Real.exp_pos (-2 * (((N ^ ξ) ^ 2).toNNReal : ℝ))]
  rw [one_mul]
  have hN0 : 0 < N := lt_of_lt_of_le one_pos hN
  have hw0 : (0 : ℝ) ≤ (N ^ ξ) ^ 2 := sq_nonneg _
  have hw1 := ActLower.rpow_sq_le_one hN hξ
  have hc := Real.coe_toNNReal _ hw0
  have h := hne N ξ hN0
  set w := (N ^ ξ) ^ 2
  refine ⟨key N γ _ _ ?_, key N γ _ _ ?_, key N γ _ _ ?_, key N γ _ _ ?_⟩
  · have h := (ActLower.gauss_tanhVjp_sq w.toNNReal).1
    rw [hc] at h
    refine le_trans ?_ h
    exact ActLower.le_one_div_sqrt (by norm_num) (by positivity) (by nlinarith)
  · have h := (ActLower.gauss_sigmoidVjp_sq w.toNNReal).1
    rw [hc] at h
    refine le_trans ?_ h
    have h2 := ActLower.le_one_div_sqrt (d := 1 / 2) (x := 1 + w) (by norm_num) (by positivity) (by nlinarith)
    have hs : 0 < Real.sqrt (1 + w) := Real.sqrt_pos.mpr (by positivity)
    have e : 1 / (16 * Real.sqrt (1 + w)) = (1 / Real.sqrt (1 + w)) / 16 := by field_simp
    rw [e]
    linarith
  · have h := ActLower.gauss_relu6Vjp_sq h
    rw [hc] at h
    linarith
  · have h := ActLower.gauss_hardSigmoidVjp_sq h
    rw [hc] at h
    linarith

/-! ### act_gelu_lower, act_gelu_backward_lower (exact GELU: `Proofs/Gelu/*.lean`) -/

theorem act_gelu_lower_identity_holds : act_gelu_lower_identity :=
  ⟨ActLower.sym_pair_sq Gelu.measurable_gelu Gelu.gelu_sq_add_ge Gelu.gelu_sq_add_le,
    fun X _ hX hR => Gelu.gelu_sq_lower_moments (μ := volume) X hX hR⟩

theorem act_gelu_lower_scaling_holds : act_gelu_lower_scaling := fun _ _ _ =>
  ActLower.sym_scaling act_gelu_lower_identity_holds.{0}.1

theorem act_gelu_backward_lower_identity_holds : act_gelu_backward_lower_identity := by
  refine ⟨fun G X hG hX hGX => Gelu.geluVjp_sq_indep G X hG hX hGX, fun v => ?_⟩
  obtain ⟨h1, h2⟩ := Gelu.gauss_geluVjp_sq v
  constructor <;> linarith

theorem act_gelu_backward_lower_scaling_holds : act_gelu_backward_lower_scaling := by
  intro N γ ξ hN
  rw [one_mul]
  have h := (Gelu.gauss_geluVjp_sq ((N ^ ξ) ^ 2).toNNReal).1
  have := mul_le_mul_of_nonneg_left h (sq_nonneg (N ^ γ))
  linarith

/-! ### act_bounded_decay_backward_lower -/

theorem act_bounded_decay_backward_lower_identity_holds : act_bounded_decay_backward_lower_identity :=
  ⟨fun G X hG hX hGX => ActLower.boundedDecayVjp_sq_indep G X hG hX hGX,
    fun X hX => ActLower.boundedDecayVjp_sq_lower_moments (μ := volume) X hX⟩

theorem act_bounded_decay_backward_lower_scaling_holds : act_bounded_decay_backward_lower_scaling := by
  intro N γ ξ hN hξ Ω _ _ X hX hm
  rw [one_mul]
  have hw1 := ActLower.rpow_sq_le_one hN hξ
  have h := ActLower.boundedDecayVjp_sq_lower_moments (μ := volume) X hX
  have hc : 75 * Real.exp (-10) / 484 ≤ ∫ ω, (Ops.boundedDecayVjp 1 (X ω)) ^ 2 := by
    nlinarith [mul_le_mul_of_nonneg_left (hm.trans hw1) (Real.exp_pos (-10)).le]
  have := mul_le_mul_of_nonneg_left hc (sq_nonneg (N ^ γ))
  linarith

/-! ### act_leaky_relu_backward_lower, act_leaky_relu_change_lower -/

theorem act_leaky_relu_backward_lower_identity_holds : act_leaky_relu_backward_lower_identity :=
  fun s h0 h1 _ dy x => mul_meanSquare_le _ dy _ fun i => by
    rw [leakyReluVjp_real]
    split_ifs
    · exact mul_le_of_le_one_left (sq_nonneg _) (pow_le_one₀ h0 h1)
    · exact le_of_eq (by ring)

theorem act_leaky_relu_backward_lower_scaling_holds : act_leaky_relu_backward_lower_scaling := by
  intro N γ s _ hs0 hs1 n dy x h
  rw [one_mul, ← h]
  exact act_leaky_relu_backward_lower_identity_holds s hs0.le hs1 n dy x

/-- A change d moves leaky ReLU at a slope s in [0, 1] by at least s |d|. -/
private lemma leakyRelu_change_ge {s : ℝ} (h0 : 0 ≤ s) (h1 : s ≤ 1) (x d : ℝ) :
    s ^ 2 * d ^ 2 ≤ (Ops.leakyRelu s (x + d) - Ops.leakyRelu s x) ^ 2 := by
  have key : ∀ a b : ℝ, a ≤ b → s * (b - a) ≤ Ops.leakyRelu s b - Ops.leakyRelu s a := fun a b hab => by
    have := mul_nonneg h0 (sub_nonneg.2 hab)
    have := mul_nonneg (sub_nonneg.2 h1) (sub_nonneg.2 hab)
    simp only [leakyRelu_real]
    split_ifs <;> nlinarith
  rcases le_total 0 d with h | h
  · have hk := key x (x + d) (by linarith)
    have := mul_nonneg h0 h
    nlinarith
  · have hk := key (x + d) x (by linarith)
    have := mul_nonneg h0 (neg_nonneg.2 h)
    nlinarith

theorem act_leaky_relu_change_lower_identity_holds : act_leaky_relu_change_lower_identity :=
  fun _ h0 h1 _ x d => mul_meanSquare_le _ d _ fun i => leakyRelu_change_ge h0 h1 (x i) (d i)

theorem act_leaky_relu_change_lower_scaling_holds : act_leaky_relu_change_lower_scaling := by
  intro N δ s _ hs0 hs1 n x d h
  rw [one_mul, ← h]
  exact act_leaky_relu_change_lower_identity_holds s hs0.le hs1 n x d

/-! ### act_relu6_lower, act_gelu_tanh_lower, act_hardswish_lower, act_sin_lower (`Proofs/ActLower/Moments.lean`) -/

theorem act_relu6_lower_identity_holds : act_relu6_lower_identity :=
  ⟨fun l _ hl1 v => ActLower.gauss_relu6_quad l hl1 v, ActLower.gauss_relu6_le⟩

theorem act_relu6_lower_scaling_holds : act_relu6_lower_scaling := fun _ _ hN hξ =>
  ActLower.quad_scaling 1 zero_le_one le_rfl (by norm_num) (by norm_num) act_relu6_lower_identity_holds.1
    act_relu6_lower_identity_holds.2 hN hξ

theorem act_gelu_tanh_lower_identity_holds : act_gelu_tanh_lower_identity :=
  ActLower.sym_pair_sq ActLower.measurable_geluTanh (fun z => (ActLower.geluTanh_pair z).1)
    (fun z => (ActLower.geluTanh_pair z).2)

theorem act_gelu_tanh_lower_scaling_holds : act_gelu_tanh_lower_scaling := fun _ _ _ =>
  ActLower.sym_scaling act_gelu_tanh_lower_identity_holds

theorem act_hardswish_lower_identity_holds : act_hardswish_lower_identity :=
  ActLower.sym_pair_sq measurable_hardswish (fun z => (ActLower.hardswish_pair z).1)
    (fun z => (ActLower.hardswish_pair z).2)

theorem act_hardswish_lower_scaling_holds : act_hardswish_lower_scaling := fun _ _ _ =>
  ActLower.sym_scaling act_hardswish_lower_identity_holds

theorem act_sin_lower_identity_holds : act_sin_lower_identity :=
  ⟨ActLower.gauss_sin_quad, fun v => (ActLower.gauss_sq_le Real.measurable_sin ActLower.sin_sq_le v).2⟩

theorem act_sin_lower_scaling_holds : act_sin_lower_scaling := fun _ _ hN hξ =>
  ActLower.quad_scaling (1 / 2) (by norm_num) (by norm_num) zero_le_one (by norm_num) act_sin_lower_identity_holds.1
    act_sin_lower_identity_holds.2 hN hξ

/-! ### act_abs_mean -/

theorem act_abs_mean_identity_holds : act_abs_mean_identity := fun v => by
  rw [ActLower.gauss_abs_silu v, ActLower.gauss_abs_gelu v]
  constructor <;> ring

/-! ### act_homogeneous_mean -/

theorem act_homogeneous_mean_identity_holds : act_homogeneous_mean_identity :=
  ⟨fun μ _ hi h0 => ActLower.centred_means μ hi h0, fun μ _ hf => ActLower.moment_holder μ hf,
    ActLower.integral_abs_gauss, fun n M y c hn hy hc hm => ActLower.sum_sq_le_integral_meanSquare n M y c hn hy hc hm⟩

/-! ### act_gaussian_brackets -/

theorem act_gaussian_brackets_identity_holds : act_gaussian_brackets_identity := by
  intro a b lo hi v ha hb
  exact ⟨fun h => ActLower.bracketOk_sound .tanhSq a b lo hi h v ha hb,
    fun h => ActLower.bracketOk_sound .siluSq a b lo hi h v ha hb,
    fun h => ActLower.bracketOk_sound .sigmoidSq a b lo hi h v ha hb,
    fun h => ActLower.bracketOk_sound .reluD a b lo hi h v ha hb,
    fun h => ActLower.bracketOk_sound .tanhD a b lo hi h v ha hb,
    fun h => ActLower.bracketOk_sound .sigmoidD a b lo hi h v ha hb,
    fun h => ActLower.bracketOk_sound .siluD a b lo hi h v ha hb,
    fun h => ActLower.bracketOk_sound .geluSq a b lo hi h v ha hb,
    fun h => ActLower.bracketOk_sound .geluD a b lo hi h v ha hb⟩

/-! ### normal_cdf_brackets -/

theorem normal_cdf_brackets_identity_holds : normal_cdf_brackets_identity := by
  intro m a b lo hi v ha hb h
  exact ActLower.cdfOk_sound m a b lo hi h v ha hb

/-! ### act_kernel_pos -/

theorem act_kernel_pos_identity_holds : act_kernel_pos_identity := by
  refine ⟨ActLower.kernel_pos, fun σ q0 hσ hq0 l => ⟨?_, ?_, ?_, ?_, Gelu.kernel_pos_gelu σ q0 hσ hq0 l⟩⟩
  · have hfun : (relu : ℝ → ℝ) = fun x => max x 0 := funext relu_real
    refine ActLower.kernel_pos σ q0 relu 1 1 hσ hq0 (by rw [hfun]; fun_prop) (fun y => ?_) ⟨1, by simp⟩ l
    rw [relu_real, pow_one, one_mul]
    rcases le_total y 0 with h | h
    · rw [max_eq_right h, abs_zero]; positivity
    · rw [max_eq_left h]; linarith [le_abs_self y, abs_nonneg y]
  · have hfun : (tanhAct : ℝ → ℝ) = Real.tanh := funext tanhAct_real
    refine ActLower.kernel_pos σ q0 tanhAct 1 0 hσ hq0 (by rw [hfun]; fun_prop) (fun y => ?_) ⟨1, ?_⟩ l
    · rw [tanhAct_real, pow_zero, one_mul]
      linarith [(Real.abs_tanh_lt_one y).le]
    · rw [tanhAct_real]
      intro h0
      have := ActLower.sq_le_tanh_sq_mul 1
      rw [h0] at this
      norm_num at this
  · have hfun : (sigmoid : ℝ → ℝ) = Real.sigmoid := funext sigmoid_real
    refine ActLower.kernel_pos σ q0 sigmoid 1 0 hσ hq0 (by rw [hfun]; exact continuous_sigmoid) (fun y => ?_)
      ⟨0, ?_⟩ l
    · rw [sigmoid_real, pow_zero, one_mul, abs_of_pos (Real.sigmoid_pos y)]
      linarith [Real.sigmoid_le_one y]
    · rw [sigmoid_real]; exact (Real.sigmoid_pos 0).ne'
  · have hfun : (silu : ℝ → ℝ) = fun x => x * Real.sigmoid x := funext silu_real
    refine ActLower.kernel_pos σ q0 silu 1 1 hσ hq0 (by rw [hfun]; exact continuous_id.mul continuous_sigmoid)
      (fun y => ?_) ⟨1, ?_⟩ l
    · rw [pow_one, one_mul]
      have h := ActLower.silu_sq_le y
      have : |silu y| ≤ |y| := sq_le_sq.mp h
      linarith
    · rw [silu_real, one_mul]; exact (Real.sigmoid_pos 1).ne'

end TensorEngine
