/- At He initialization the executed ReLU MLP has unit limiting energy and variance 5l for
   its centered sqrt-width energy fluctuation, at every fixed depth l. -/
import TensorEngine.Proofs.CLT.Homogeneous
import TensorEngine.Proofs.ElementwiseBasic

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.CLT

open Limits Programs Rates

lemma relu_homogeneous (c y : ℝ) (hc : 0 ≤ c) : Ops.relu (c * y) = c * Ops.relu y := by
  simp only [Ops.relu_real]
  rw [mul_max_of_nonneg _ _ hc, mul_zero]

lemma relu_fourth_add (z : ℝ) : Ops.relu z ^ 4 + Ops.relu (-z) ^ 4 = z ^ 4 := by
  simp only [Ops.relu_real]
  rcases le_total 0 z with hz | hz
  · simp [max_eq_left hz, max_eq_right (neg_nonpos.mpr hz)]
  · simp only [max_eq_right hz, max_eq_left (neg_nonneg.mpr hz), zero_pow (by norm_num : 4 ≠ 0), zero_add]
    ring

/-- The fourth ReLU moment is one half of the Gaussian fourth moment. -/
theorem gaussian_relu_fourth (v : NNReal) :
    ∫ z, Ops.relu z ^ 4 ∂(gaussianReal 0 v) = (3 / 2 : ℝ) * (v : ℝ) ^ 2 := by
  have hfour : ∀ z : ℝ, |z| ^ 4 = z ^ 4 := Even.pow_abs ⟨2, rfl⟩
  have h4 : Integrable (fun z : ℝ => z ^ 4) (gaussianReal 0 v) := by
    simpa only [hfour] using integrable_abs_pow_gaussian 4 v
  have hrel : Integrable (fun z : ℝ => Ops.relu z ^ 4) (gaussianReal 0 v) := by
    refine h4.mono' (measurable_relu.pow_const 4).aestronglyMeasurable (Eventually.of_forall fun z => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
    nlinarith [relu_fourth_add z, show 0 ≤ Ops.relu (-z) ^ 4 by positivity]
  have hnegint : Integrable (fun z : ℝ => Ops.relu (-z) ^ 4) (gaussianReal 0 v) := by
    refine h4.mono' ((measurable_relu.comp measurable_neg).pow_const 4).aestronglyMeasurable
      (Eventually.of_forall fun z => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
    nlinarith [relu_fourth_add z, show 0 ≤ Ops.relu z ^ 4 by positivity]
  have hneg : ∫ z, Ops.relu (-z) ^ 4 ∂(gaussianReal 0 v) =
      ∫ z, Ops.relu z ^ 4 ∂(gaussianReal 0 v) := by
    have hi := integral_map (μ := gaussianReal 0 v) (φ := fun z : ℝ => -z)
      (f := fun z : ℝ => Ops.relu z ^ 4) measurable_neg.aemeasurable
      (measurable_relu.pow_const 4).aestronglyMeasurable
    rw [gaussianReal_map_neg] at hi
    simpa only [neg_zero] using hi.symm
  have hsum : ∫ z, (Ops.relu z ^ 4 + Ops.relu (-z) ^ 4) ∂(gaussianReal 0 v) = 3 * (v : ℝ) ^ 2 := by
    simp_rw [relu_fourth_add]
    exact integral_pow_four_gaussianReal v
  rw [integral_add hrel hnegint, hneg] at hsum
  linarith

lemma homG_relu : homG (Ops.relu : ℝ → ℝ) = 1 / 2 := by
  simpa only [homG, gaussAvg, NNReal.coe_one, one_mul] using gaussian_relu_sq 1

lemma homKappa_relu : homKappa (Ops.relu : ℝ → ℝ) = 5 / 4 := by
  unfold homKappa
  rw [homG_relu]
  change (∫ z, Ops.relu z ^ 4 ∂(gaussianReal 0 1)) - (1 / 2 : ℝ) ^ 2 = 5 / 4
  rw [gaussian_relu_fourth]
  norm_num

lemma postKernel_relu_he (l : ℕ) : postKernel (Real.sqrt 2) Ops.relu 1 l = 1 := by
  induction l with
  | zero => rfl
  | succ l ih =>
      have hnonneg : 0 ≤ postKernel (Real.sqrt 2) Ops.relu 1 l := by
        rw [ih]
        norm_num
      rw [postKernel_succ_hom relu_homogeneous _ _ l hnonneg rfl, ih,
        homG_relu, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]
      norm_num

lemma homEnergyVariance_relu_he (l : ℕ) :
    homEnergyVariance (Real.sqrt 2) Ops.relu 1 l = 5 * l := by
  induction l with
  | zero => simp [homEnergyVariance]
  | succ l ih =>
      have hc : (1 : ℝ) * Real.sqrt 2 ^ (2 * l) * homG Ops.relu ^ l = 1 := by
        rw [← postKernel_homogeneous relu_homogeneous _ _ (by norm_num), postKernel_relu_he]
      rw [homEnergyVariance_succ, hc, ih, homG_relu, homKappa_relu,
        show Real.sqrt 2 ^ 4 = 4 by nlinarith [Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)],
        Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]
      push_cast
      ring

/-- A nonlinear deep-network CLT with no convergence, rank, or positivity hypotheses: the He-scaled
    ReLU network on input 1 has centered energy fluctuation N(0,5l) at every fixed depth. -/
theorem relu_he_energy_clt (l : ℕ) :
    TendstoInDistribution
      (fun n (ω : Space 1 n l) => Real.sqrt n *
        (Ops.meanSquare (fanIn 1 n l) (post 1 n (Real.sqrt 2) Ops.relu (fun _ => 1) l ω) - 1))
      atTop id (fun n => law 1 n l) (gaussianReal 0 (5 * (l : ℝ)).toNNReal) := by
  have ht := homogeneous_energy_clt relu_homogeneous 1 (Real.sqrt 2) (fun _ => 1) l
  have hq : Ops.meanSquare 1 (fun _ : Fin 1 => (1 : ℝ)) = 1 := by
    simp [Ops.meanSquare_eq]
  simpa only [hq, postKernel_relu_he, homEnergyVariance_relu_he] using ht

#print axioms gaussian_relu_fourth
#print axioms relu_he_energy_clt

end TensorEngine.CLT
