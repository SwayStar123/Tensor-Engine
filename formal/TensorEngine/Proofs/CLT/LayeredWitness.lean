/- A nonhomogeneous activation and a non-energy test at every fixed depth. -/
import TensorEngine.Proofs.CLT.Layered
import TensorEngine.Proofs.CLT.TwoLayerWitness

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.CLT

open Limits

lemma postKernel_shiftedTanh_ge_one (l : ℕ) : 1 ≤ postKernel 1 shiftedTanh 1 l := by
  cases l with
  | zero => rfl
  | succ l =>
      rw [postKernel_succ]
      exact gaussAvg_shiftedTanh_sq_ge_one _

lemma postKernel_shiftedTanh_pos (l : ℕ) : 0 < postKernel 1 shiftedTanh 1 l :=
  lt_of_lt_of_le zero_lt_one (postKernel_shiftedTanh_ge_one l)

lemma shiftedTanh_scaled_energy_variance_pos {q : ℝ} (hq : 0 < q) :
    0 < Var[fun z => shiftedTanh (Real.sqrt q * z) ^ 2; gaussianReal 0 1] := by
  have h2 : MemLp (fun z => shiftedTanh (Real.sqrt q * z) ^ 2) 2 (gaussianReal 0 1) := by
    simpa only [one_mul] using scaledGaussian_memLp (shiftedTanh_lip.continuous.measurable.pow_const 2)
      (growth_sq shiftedTanh_growth) 1 q
  apply gaussian_variance_pos
    ((shiftedTanh_lip.continuous.comp (continuous_const.mul continuous_id)).pow 2) zero_lt_one h2
  refine ⟨1 / Real.sqrt q, 0, ?_⟩
  have hs : Real.sqrt q ≠ 0 := (Real.sqrt_pos.mpr hq).ne'
  have he : Real.sqrt q * (1 / Real.sqrt q) = 1 := by field_simp
  simpa only [Function.comp_apply, Pi.pow_apply, Pi.mul_apply, id_eq, he, mul_zero] using
    shiftedTanh_sq_nonconstant

lemma layerEnergyVariance_shiftedTanh_pos (l : ℕ) : 0 < layerEnergyVariance 1 shiftedTanh 1 (l + 1) := by
  unfold layerEnergyVariance layerStatisticVariance
  refine add_pos_of_pos_of_nonneg ?_ (mul_nonneg (sq_nonneg _) (layerEnergyVariance_nonneg 1 shiftedTanh 1 l))
  simpa only [one_mul] using shiftedTanh_scaled_energy_variance_pos (postKernel_shiftedTanh_pos l)

/-- Every layer after the first has a strictly positive contribution from its random input kernel. -/
lemma shiftedTanh_layered_cos_propagation_pos (l : ℕ) :
    0 < scaledGaussianSlope Real.cos 1 (postKernel 1 shiftedTanh 1 (l + 1)) ^ 2 *
      layerEnergyVariance 1 shiftedTanh 1 (l + 1) := by
  rw [scaledGaussianSlope_cos (postKernel_shiftedTanh_pos (l + 1))]
  exact mul_pos
    (sq_pos_of_ne_zero (div_ne_zero (neg_ne_zero.mpr (Real.exp_ne_zero _)) (by norm_num)))
    (layerEnergyVariance_shiftedTanh_pos l)

/-- The nonhomogeneous activation has a positive energy kernel at every depth, so the general
    energy CLT applies without a positivity premise. -/
theorem shiftedTanh_layered_energy_clt (l : ℕ) :
    TendstoInDistribution
      (fun n (ω : Space 1 n l) => Real.sqrt n *
        (Ops.meanSquare (fanIn 1 n l) (post 1 n 1 shiftedTanh (fun _ => 1) l ω) -
          postKernel 1 shiftedTanh 1 l))
      atTop id (fun n => law 1 n l) (gaussianReal 0 (layerEnergyVariance 1 shiftedTanh 1 l).toNNReal) := by
  have hx : Ops.meanSquare 1 (fun _ : Fin 1 => (1 : ℝ)) = 1 := by simp [Ops.meanSquare_eq]
  have h := layered_energy_clt shiftedTanh_lip.continuous shiftedTanh_growth
    1 1 (fun _ => 1) l (fun k _ => by
      rw [hx]
      exact postKernel_shiftedTanh_pos k)
  simpa only [hx] using h

/-- Variance of the cosine hidden statistic, including the propagated random-kernel correction. -/
def shiftedTanhLayeredCosVariance (l : ℕ) : ℝ :=
  layerStatisticVariance 1 Real.cos (postKernel 1 shiftedTanh 1 l) (layerEnergyVariance 1 shiftedTanh 1 l)

lemma shiftedTanhLayeredCosVariance_pos (l : ℕ) : 0 < shiftedTanhLayeredCosVariance l := by
  have hf := cos_scaled_variance_pos (postKernel_shiftedTanh_pos l)
  have he := layerEnergyVariance_nonneg 1 shiftedTanh 1 l
  unfold shiftedTanhLayeredCosVariance layerStatisticVariance
  simp only [one_mul]
  exact add_pos_of_pos_of_nonneg hf (mul_nonneg (sq_nonneg _) he)

/-- At arbitrary fixed depth, cosine of the hidden pre-activation has a nondegenerate centered
    Gaussian fluctuation under the actual network law, with all hypotheses discharged. -/
theorem shiftedTanh_layered_cos_clt (l : ℕ) :
    0 < shiftedTanhLayeredCosVariance l ∧
      TendstoInDistribution
        (fun n (ω : Space 1 n (l + 1)) => Real.sqrt n *
          ((∑ i, Real.cos (pre 1 n 1 shiftedTanh (fun _ => 1) l ω i)) / n -
            Real.exp (-postKernel 1 shiftedTanh 1 l / 2)))
        atTop id (fun n => law 1 n (l + 1))
        (gaussianReal 0 (shiftedTanhLayeredCosVariance l).toNNReal) := by
  refine ⟨shiftedTanhLayeredCosVariance_pos l, ?_⟩
  have hx : Ops.meanSquare 1 (fun _ : Fin 1 => (1 : ℝ)) = 1 := by simp [Ops.meanSquare_eq]
  have h := layered_statistic_clt shiftedTanh_lip.continuous shiftedTanh_growth
    Real.continuous_cos cos_growth 1 1 (fun _ => 1) l
    (fun k _ => by
      rw [hx]
      exact postKernel_shiftedTanh_pos k)
  have hm : gaussAvg Real.cos (kernel 1 shiftedTanh 1 l).toNNReal =
      Real.exp (-postKernel 1 shiftedTanh 1 l / 2) := by
    rw [kernel_eq_postKernel]
    simp only [one_pow, one_mul, gaussAvg_cos,
      Real.coe_toNNReal _ (postKernel_shiftedTanh_pos l).le]
  simpa only [hx, hm, shiftedTanhLayeredCosVariance] using h

#print axioms shiftedTanh_layered_energy_clt
#print axioms shiftedTanh_layered_cos_clt
#print axioms shiftedTanh_layered_cos_propagation_pos

end TensorEngine.CLT
