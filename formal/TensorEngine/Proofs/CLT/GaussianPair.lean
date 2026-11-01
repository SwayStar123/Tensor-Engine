import TensorEngine.Proofs.CLT.TwoLayerCovariance

open MeasureTheory ProbabilityTheory Matrix
open scoped Topology RealInnerProductSpace

noncomputable section

namespace TensorEngine.CLT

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

/-- The propagated scalar fluctuation has variance equal to sampling plus propagated variance. -/
theorem gaussian_pair_scalar_map {κ V : ℝ} (hκ : 0 ≤ κ) (hV : 0 ≤ V) (d : ℝ) :
    ((gaussianReal 0 κ.toNNReal).prod (gaussianReal 0 V.toNNReal)).map
      (fun z : ℝ × ℝ => z.2 + d * z.1) = gaussianReal 0 (V + d ^ 2 * κ).toNNReal := by
  have h := congrArg (fun μ : Measure (EuclideanSpace ℝ (Fin 2)) => μ.map (fun z => z 1))
    (gaussian_pair_two_stage_map hκ hV d)
  rw [Measure.map_map (by fun_prop) (by fun_prop),
    (measurePreserving_eval_multivariateGaussian
      (twoStageCovariance_posSemidef hκ hV d) (i := (1 : Fin 2))).map_eq] at h
  simpa [twoStageCovariance, Function.comp_def] using h

#print axioms gaussian_pair_diagonal_map
#print axioms gaussian_pair_two_stage_map
#print axioms gaussian_pair_scalar_map

end TensorEngine.CLT
