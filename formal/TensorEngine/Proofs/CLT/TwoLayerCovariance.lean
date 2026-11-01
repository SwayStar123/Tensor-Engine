/- Independent sampling noise and propagated first-layer noise give the two-layer covariance recursion. -/
import TensorEngine.Proofs.CLT.IidVector

open MeasureTheory ProbabilityTheory Filter Matrix
open scoped Topology RealInnerProductSpace

noncomputable section

namespace TensorEngine.CLT

/-- The two independent row statistics whose joint CLT drives a second-layer statistic. -/
def twoStageTest {A B : Type*} (f : A → ℝ) (g : B → ℝ) : Fin 2 → (A × B) → ℝ :=
  ![fun p => f p.1, fun p => g p.2]

section Tests

variable {A B : Type*} [MeasurableSpace A] [MeasurableSpace B]
variable (ν : Measure A) (ρ : Measure B) [IsProbabilityMeasure ν] [IsProbabilityMeasure ρ]
variable {f : A → ℝ} {g : B → ℝ}

lemma twoStageTest_measurable (hf : Measurable f) (hg : Measurable g) (i : Fin 2) :
    Measurable (twoStageTest f g i) := by
  fin_cases i
  · exact hf.comp measurable_fst
  · exact hg.comp measurable_snd

lemma twoStageTest_memLp (hf : MemLp f 2 ν) (hg : MemLp g 2 ρ) (i : Fin 2) :
    MemLp (twoStageTest f g i) 2 (ν.prod ρ) := by
  fin_cases i
  · exact hf.comp_fst ρ
  · exact hg.comp_snd ν

lemma twoStageTest_mean (hf : Measurable f) (hg : Measurable g) (i : Fin 2) :
    ∫ p, twoStageTest f g i p ∂(ν.prod ρ) = ![∫ u, f u ∂ν, ∫ z, g z ∂ρ] i := by
  fin_cases i
  · have h := integral_map (μ := ν.prod ρ) (φ := Prod.fst) (f := f)
      measurable_fst.aemeasurable hf.aestronglyMeasurable
    rw [Measure.map_fst_prod, measure_univ, one_smul] at h
    exact h.symm
  · have h := integral_map (μ := ν.prod ρ) (φ := Prod.snd) (f := g)
      measurable_snd.aemeasurable hg.aestronglyMeasurable
    rw [Measure.map_snd_prod, measure_univ, one_smul] at h
    exact h.symm

/-- Sampling noise from independent layers has diagonal covariance before propagation. -/
theorem twoStageTest_covariance (hf : Measurable f) (hg : Measurable g)
    (h2f : MemLp f 2 ν) (h2g : MemLp g 2 ρ) :
    testCov (ν.prod ρ) (twoStageTest f g) = ![![Var[f; ν], 0], ![0, Var[g; ρ]]] := by
  ext i j
  fin_cases i <;> fin_cases j
  · change cov[fun p : A × B => f p.1, fun p => f p.1; ν.prod ρ] = Var[f; ν]
    exact (covariance_self (hf.comp measurable_fst).aemeasurable).trans
      (measurePreserving_fst.variance_fun_comp hf.aemeasurable)
  · exact (indepFun_prod hf hg).covariance_eq_zero (h2f.comp_fst ρ) (h2g.comp_snd ν)
  · exact (indepFun_prod hf hg).symm.covariance_eq_zero (h2g.comp_snd ν) (h2f.comp_fst ρ)
  · change cov[fun p : A × B => g p.2, fun p => g p.2; ν.prod ρ] = Var[g; ρ]
    exact (covariance_self (hg.comp measurable_snd).aemeasurable).trans
      (measurePreserving_snd.variance_fun_comp hg.aemeasurable)

end Tests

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

section Laws

variable {A B : Type*} [MeasurableSpace A] [MeasurableSpace B]
variable (ν : Measure A) (ρ : Measure B) [IsProbabilityMeasure ν] [IsProbabilityMeasure ρ]
variable {f : A → ℝ} {g : B → ℝ}

/-- Independent statistic covariances propagate by the explicit triangular Gaussian transformation. -/
theorem two_stage_gaussian_law (hf : Measurable f) (hg : Measurable g)
    (h2f : MemLp f 2 ν) (h2g : MemLp g 2 ρ) (d : ℝ) :
    (multivariateGaussian 0 (testCov (ν.prod ρ) (twoStageTest f g))).map (twoStageTransform d) =
      multivariateGaussian 0 (twoStageCovariance Var[f; ν] Var[g; ρ] d) := by
  rw [twoStageTest_covariance ν ρ hf hg h2f h2g]
  simpa only [twoStageCovariance, zero_mul, zero_pow (by norm_num : 2 ≠ 0), add_zero] using
    two_stage_gaussian_map (variance_nonneg f ν) (variance_nonneg g ρ) d

/-- Second-layer variance is fresh sampling variance plus the squared gain times first-layer variance. -/
theorem two_stage_scalar_gaussian_law (hf : Measurable f) (hg : Measurable g)
    (h2f : MemLp f 2 ν) (h2g : MemLp g 2 ρ) (d : ℝ) :
    (multivariateGaussian 0 (testCov (ν.prod ρ) (twoStageTest f g))).map
      (fun z : EuclideanSpace ℝ (Fin 2) => z 1 + d * z 0) =
      gaussianReal 0 (Var[g; ρ] + d ^ 2 * Var[f; ν]).toNNReal := by
  have hK := twoStageCovariance_posSemidef (variance_nonneg f ν) (variance_nonneg g ρ) d
  have h := congrArg (fun μ : Measure (EuclideanSpace ℝ (Fin 2)) => μ.map (fun z => z 1))
    (two_stage_gaussian_law ν ρ hf hg h2f h2g d)
  rw [Measure.map_map (by fun_prop) (continuous_twoStageTransform d).measurable,
    (measurePreserving_eval_multivariateGaussian hK (i := (1 : Fin 2))).map_eq] at h
  simpa [twoStageTransform, twoStageCovariance, Function.comp_def] using h

#print axioms twoStageTest_covariance
#print axioms two_stage_gaussian_law
#print axioms two_stage_scalar_gaussian_law

end Laws

end TensorEngine.CLT
