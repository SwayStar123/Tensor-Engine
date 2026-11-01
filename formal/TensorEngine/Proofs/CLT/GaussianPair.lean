/- Propagating an input fluctuation into the next statistic: the triangular two-stage Gaussian. -/
import Mathlib.Probability.Distributions.Gaussian.Multivariate

open MeasureTheory ProbabilityTheory Matrix
open scoped Topology RealInnerProductSpace

noncomputable section

namespace TensorEngine.CLT

/-- Covariance after adding d times the first-layer fluctuation to the fresh second-layer noise. -/
def twoStageCovariance (vf vg d : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  ![![vf, d * vf], ![d * vf, vg + d ^ 2 * vf]]

/-- The joint linearized fluctuations of the first and second stages. -/
def twoStageTransform (d : ℝ) (z : EuclideanSpace ℝ (Fin 2)) : EuclideanSpace ℝ (Fin 2) :=
  WithLp.toLp 2 ![z 0, z 1 + d * z 0]

lemma continuous_twoStageTransform (d : ℝ) : Continuous (twoStageTransform d) := by
  unfold twoStageTransform
  fun_prop

lemma twoStageCovariance_posSemidef {vf vg : ℝ} (hvf : 0 ≤ vf) (hvg : 0 ≤ vg) (d : ℝ) :
    (twoStageCovariance vf vg d).PosSemidef := by
  rw [posSemidef_iff_dotProduct_mulVec]
  refine ⟨?_, fun x => ?_⟩
  · ext i j
    change star (twoStageCovariance vf vg d j i) = twoStageCovariance vf vg d i j
    fin_cases i <;> fin_cases j <;> simp [twoStageCovariance]
  · have he : star x ⬝ᵥ (twoStageCovariance vf vg d *ᵥ x) =
        vf * (x 0 + d * x 1) ^ 2 + vg * x 1 ^ 2 := by
      simp [twoStageCovariance, dotProduct, Matrix.mulVec, Fin.sum_univ_two]
      ring
    rw [he]
    positivity

/-- The linearized pair has the explicit two-layer Gaussian covariance, including singular cases. -/
theorem two_stage_gaussian_map {vf vg : ℝ} (hvf : 0 ≤ vf) (hvg : 0 ≤ vg) (d : ℝ) :
    (multivariateGaussian 0 (twoStageCovariance vf vg 0)).map
      (twoStageTransform d) = multivariateGaussian 0 (twoStageCovariance vf vg d) := by
  have hdiag := twoStageCovariance_posSemidef hvf hvg 0
  have hK := twoStageCovariance_posSemidef hvf hvg d
  have hT := (continuous_twoStageTransform d).measurable
  let μ := multivariateGaussian (0 : EuclideanSpace ℝ (Fin 2)) (twoStageCovariance vf vg 0)
  change μ.map (twoStageTransform d) = multivariateGaussian 0 (twoStageCovariance vf vg d)
  apply Measure.ext_of_charFun
  funext t
  have hc : charFun (μ.map (twoStageTransform d)) t =
      charFun μ (WithLp.toLp 2 ![t 0 + d * t 1, t 1]) := by
    rw [charFun_apply, charFun_apply, integral_map hT.aemeasurable (by fun_prop)]
    apply integral_congr_ae
    exact ae_of_all _ fun z => by
      have hi : inner ℝ (twoStageTransform d z) t =
          inner ℝ z (WithLp.toLp 2 ![t 0 + d * t 1, t 1]) := by
        simp [twoStageTransform, EuclideanSpace.inner_eq_star_dotProduct, dotProduct, Fin.sum_univ_two]
        ring
      dsimp only
      rw [hi]
  rw [hc, charFun_multivariateGaussian hdiag, charFun_multivariateGaussian hK]
  simp only [inner_zero_right, Complex.ofReal_zero, zero_mul, zero_sub]
  have hq : (WithLp.toLp 2 ![t 0 + d * t 1, t 1] : EuclideanSpace ℝ (Fin 2)) ⬝ᵥ
        twoStageCovariance vf vg 0 *ᵥ WithLp.toLp 2 ![t 0 + d * t 1, t 1] =
      t ⬝ᵥ twoStageCovariance vf vg d *ᵥ t := by
    simp [twoStageCovariance, dotProduct, Matrix.mulVec, Fin.sum_univ_two]
    ring
  rw [hq]

/-- Two independent centered scalar Gaussians have the corresponding diagonal Gaussian law. -/
theorem gaussian_pair_diagonal_map {κ V : ℝ} (hκ : 0 ≤ κ) (hV : 0 ≤ V) :
    ((gaussianReal 0 κ.toNNReal).prod (gaussianReal 0 V.toNNReal)).map
      (fun z : ℝ × ℝ => WithLp.toLp 2 ![z.1, z.2]) =
      multivariateGaussian 0 (twoStageCovariance κ V 0) := by
  apply Measure.ext_of_charFun
  funext t
  have hc : charFun
      (((gaussianReal 0 κ.toNNReal).prod (gaussianReal 0 V.toNNReal)).map
        (fun z : ℝ × ℝ => WithLp.toLp 2 ![z.1, z.2])) t =
      charFun (gaussianReal 0 κ.toNNReal) (t 0) *
        charFun (gaussianReal 0 V.toNNReal) (t 1) := by
    rw [charFun_apply, integral_map (by fun_prop) (by fun_prop)]
    calc
      _ = ∫ z : ℝ × ℝ,
          Complex.exp ((t 0 : ℂ) * z.1 * Complex.I) *
          Complex.exp ((t 1 : ℂ) * z.2 * Complex.I)
          ∂((gaussianReal 0 κ.toNNReal).prod (gaussianReal 0 V.toNNReal)) := by
        apply integral_congr_ae
        exact ae_of_all _ fun z => by
          dsimp only
          rw [← Complex.exp_add]
          congr 1
          simp [EuclideanSpace.inner_eq_star_dotProduct, dotProduct, Fin.sum_univ_two]
          ring
      _ = _ := by
        rw [integral_prod_mul (fun x : ℝ => Complex.exp ((t 0 : ℂ) * x * Complex.I))
          (fun x : ℝ => Complex.exp ((t 1 : ℂ) * x * Complex.I)),
          charFun_apply_real, charFun_apply_real]
  rw [hc, charFun_multivariateGaussian (twoStageCovariance_posSemidef hκ hV 0),
    charFun_gaussianReal, charFun_gaussianReal, ← Complex.exp_add]
  congr 1
  simp [twoStageCovariance, dotProduct, Matrix.mulVec, Fin.sum_univ_two,
    Real.coe_toNNReal _ hκ, Real.coe_toNNReal _ hV]
  ring

/-- Independent input and sampling fluctuations give the explicit propagated covariance. -/
theorem gaussian_pair_two_stage_map {κ V : ℝ} (hκ : 0 ≤ κ) (hV : 0 ≤ V) (d : ℝ) :
    ((gaussianReal 0 κ.toNNReal).prod (gaussianReal 0 V.toNNReal)).map
      (fun z : ℝ × ℝ => WithLp.toLp 2 ![z.1, z.2 + d * z.1]) =
      multivariateGaussian 0 (twoStageCovariance κ V d) := by
  have h := congrArg (fun μ : Measure (EuclideanSpace ℝ (Fin 2)) =>
    μ.map (twoStageTransform d)) (gaussian_pair_diagonal_map hκ hV)
  rw [Measure.map_map (continuous_twoStageTransform d).measurable (by fun_prop),
    two_stage_gaussian_map hκ hV d] at h
  exact h

#print axioms gaussian_pair_diagonal_map
#print axioms gaussian_pair_two_stage_map

end TensorEngine.CLT
