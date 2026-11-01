/- A quantitative Gaussian readout approximation from the hidden empirical second-moment MSE. -/
import TensorEngine.Proofs.CLT.GaussianMixture
import TensorEngine.Proofs.Rates.MLP

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.CLT

open Programs Limits Rates

/-- Bounded Lipschitz tests of a fresh Gaussian readout inherit the empirical second-moment MSE rate. -/
theorem gaussian_readout_test_bound {Ω : Type*} [MeasurableSpace Ω]
    (μ : Measure Ω) [IsProbabilityMeasure μ] {n : ℕ}
    (h : Ω → Fin n → ℝ) (hh : Measurable h) (q : NNReal) (hq : 0 < (q : ℝ))
    (H : ℝ → ℝ) {B L C : ℝ} (hB : ∀ z, |H z| ≤ B)
    (hH : ∀ x y, |H x - H y| ≤ L * |x - y|) (hC : 0 ≤ C)
    (hmse : ∫⁻ ω, ENNReal.ofReal (((∑ i, h ω i ^ 2) / n - q) ^ 2) ∂μ ≤ ENNReal.ofReal C) :
    ((∫ p, H (readout (h p.1) p.2) ∂(μ.prod (stdPi n))) - gaussAvg H q) ^ 2
      ≤ L ^ 2 * C / q := by
  have hc := lip_continuous hH
  let V : Ω → ℝ := fun ω => (∑ i, h ω i ^ 2) / n
  let Y : Ω → ℝ := fun ω => gaussAvg H (V ω).toNNReal - gaussAvg H q
  have hV : Measurable V :=
    (Finset.measurable_sum _ fun i _ => ((measurable_pi_apply i).comp hh).pow_const 2).div_const _
  have hY : Measurable Y :=
    (((continuous_gaussAvg hc (lip_growth' hH)).comp continuous_real_toNNReal).measurable.comp hV).sub_const _
  have hY2 : MemLp Y 2 μ := MemLp.of_bound hY.aestronglyMeasurable (2 * B)
    (Eventually.of_forall fun ω => by
      rw [Real.norm_eq_abs]
      dsimp [Y]
      have hb₁ := abs_gaussAvg_le hB (V ω).toNNReal
      have hb₂ := abs_gaussAvg_le hB q
      linarith [abs_sub (gaussAvg H (V ω).toNNReal) (gaussAvg H q)])
  have hJ : (∫ ω, Y ω ∂μ) ^ 2 ≤ ∫ ω, Y ω ^ 2 ∂μ := by
    have hv := variance_nonneg Y μ
    rw [variance_eq_sub hY2] at hv
    simpa only [Pi.pow_apply] using (sub_nonneg.mp hv)
  have hpoint : ∀ ω, Y ω ^ 2 ≤ 0 + (L ^ 2 / q) * (V ω - q) ^ 2 := by
    intro ω
    have hv0 : 0 ≤ V ω := by
      dsimp [V]
      positivity
    have ht := gauss_lip_sq hH (V ω).toNNReal q hq
    rw [Real.coe_toNNReal _ hv0] at ht
    exact ht.trans_eq (by ring)
  have hbound := lintegral_affine_le μ (fun ω => Y ω ^ 2) (fun ω => (V ω - q) ^ 2)
    (α := 0) (β := L ^ 2 / q) (B := C) le_rfl (by positivity) hC
    (fun ω => sq_nonneg _) hpoint hmse
  have he : ENNReal.ofReal ((∫ ω, Y ω ∂μ) ^ 2) ≤ ENNReal.ofReal (L ^ 2 * C / q) := by
    refine (ENNReal.ofReal_le_ofReal hJ).trans ?_
    rw [ofReal_integral_eq_lintegral_ofReal hY2.integrable_sq (Eventually.of_forall fun ω => sq_nonneg _)]
    simpa only [zero_add, div_mul_eq_mul_div] using hbound
  have hr : (∫ ω, Y ω ∂μ) ^ 2 ≤ L ^ 2 * C / q := (ENNReal.ofReal_le_ofReal_iff (by positivity)).mp he
  have hi : Integrable (fun ω => gaussAvg H (V ω).toNNReal) μ :=
    Integrable.of_bound
      (((continuous_gaussAvg hc (lip_growth' hH)).comp continuous_real_toNNReal).measurable.comp hV).aestronglyMeasurable B
      (Eventually.of_forall fun ω => by simpa only [Real.norm_eq_abs] using abs_gaussAvg_le hB _)
  have heq : ∫ ω, Y ω ∂μ = (∫ ω, gaussAvg H (V ω).toNNReal ∂μ) - gaussAvg H q := by
    change (∫ ω, gaussAvg H (V ω).toNNReal - gaussAvg H q ∂μ) = _
    rw [integral_sub hi (integrable_const _)]
    simp
  rw [integral_readout μ h hh H hc hB]
  simpa only [heq, V] using hr

set_option backward.isDefEq.respectTransparency false in
/-- The fixed-depth MLP execution has an O(n⁻¹ᐟ²) Gaussian approximation for a fresh scalar
    readout, measured by bounded Lipschitz tests, whenever its limiting feature second moment is positive. -/
theorem mlp_readout_test_bound (d0 : ℕ) (x : Fin d0 → ℝ) (σ : ℝ)
    {φ : ℝ → ℝ} {Lφ : ℝ} (hφ : ∀ y y', |φ y - φ y'| ≤ Lφ * |y - y'|)
    {n : ℕ} (hn : 0 < n) (l : ℕ)
    (hq : 0 < postKernel σ φ (Ops.meanSquare d0 x) (l + 1))
    (H : ℝ → ℝ) {B LH : ℝ} (hB : ∀ z, |H z| ≤ B)
    (hH : ∀ y y', |H y - H y'| ≤ LH * |y - y'|) :
    ((∫ p : Space d0 n (l + 1) × (Fin n → ℝ),
      H (Ops.linear (1 / Real.sqrt n) (fun _ : Fin 1 => p.2)
        (post d0 n σ φ x (l + 1) p.1) 0) ∂((law d0 n (l + 1)).prod (stdPi n))) -
      gaussAvg H (postKernel σ φ (Ops.meanSquare d0 x) (l + 1)).toNNReal) ^ 2
      ≤ LH ^ 2 * postConst σ φ Lφ (Ops.meanSquare d0 x) 1 (l + 1) /
        (n * postKernel σ φ (Ops.meanSquare d0 x) (l + 1)) := by
  have hm : Measurable (post d0 n σ φ x (l + 1)) :=
    measurable_post d0 n σ (lip_continuous hφ).measurable x (l + 1)
  have hC : 0 ≤ postConst σ φ Lφ (Ops.meanSquare d0 x) n (l + 1) / n :=
    div_nonneg (postConst_nonneg σ φ (lip_nonneg hφ) _ n (l + 1)) (Nat.cast_nonneg n)
  have hq' : 0 < ((postKernel σ φ (Ops.meanSquare d0 x) (l + 1)).toNNReal : ℝ) := by
    rwa [Real.coe_toNNReal _ hq.le]
  have hmse : ∫⁻ ω, ENNReal.ofReal (((∑ i : Fin n, post d0 n σ φ x (l + 1) ω i ^ 2) / n -
      ((postKernel σ φ (Ops.meanSquare d0 x) (l + 1)).toNNReal : ℝ)) ^ 2) ∂(law d0 n (l + 1)) ≤
      ENNReal.ofReal (postConst σ φ Lφ (Ops.meanSquare d0 x) n (l + 1) / n) := by
    rw [Real.coe_toNNReal _ hq.le]
    have ht := post_mse d0 x σ hφ hn (l + 1)
    change (∫⁻ ω, ENNReal.ofReal ((Ops.meanSquare n (post d0 n σ φ x (l + 1) ω) -
      postKernel σ φ (Ops.meanSquare d0 x) (l + 1)) ^ 2) ∂law d0 n (l + 1)) ≤ _ at ht
    simpa only [Ops.meanSquare_eq] using ht
  have ht := gaussian_readout_test_bound (n := n) (law d0 n (l + 1)) (post d0 n σ φ x (l + 1)) hm
    (postKernel σ φ (Ops.meanSquare d0 x) (l + 1)).toNNReal hq' H hB hH hC hmse
  have heq : ∀ p : Space d0 n (l + 1) × (Fin n → ℝ),
      Ops.linear (1 / Real.sqrt n) (fun _ : Fin 1 => p.2) (post d0 n σ φ x (l + 1) p.1) 0 =
        readout (post d0 n σ φ x (l + 1) p.1) p.2 := by
    intro p
    rw [Ops.linear_apply]
    simp only [readout, fanIn, div_eq_mul_inv, one_mul]
  simp_rw [heq]
  rw [Real.coe_toNNReal _ hq.le] at ht
  refine ht.trans ?_
  calc LH ^ 2 * (postConst σ φ Lφ (Ops.meanSquare d0 x) n (l + 1) / n) /
      postKernel σ φ (Ops.meanSquare d0 x) (l + 1) =
      LH ^ 2 * postConst σ φ Lφ (Ops.meanSquare d0 x) n (l + 1) /
        (n * postKernel σ φ (Ops.meanSquare d0 x) (l + 1)) := by ring
    _ ≤ _ := div_le_div_of_nonneg_right
      (mul_le_mul_of_nonneg_left (postConst_le_one σ φ (lip_nonneg hφ) _ hn (l + 1)) (sq_nonneg LH))
      (mul_nonneg (Nat.cast_nonneg n) hq.le)

#print axioms gaussian_readout_test_bound
#print axioms mlp_readout_test_bound

end TensorEngine.CLT
