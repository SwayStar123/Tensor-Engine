import TensorEngine.Proofs.Limits.MLP

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.CLT

/-- The executed two-matrix linear readout with one hidden particle. -/
def oneParticleOutput (p : ℝ × ℝ) : ℝ :=
  Ops.linear 1 (fun _ : Fin 1 => fun _ : Fin 1 => p.2)
    (Ops.linear 1 (fun _ : Fin 1 => fun _ : Fin 1 => p.1) (fun _ : Fin 1 => 1)) 0

lemma oneParticleOutput_eq (p : ℝ × ℝ) : oneParticleOutput p = p.1 * p.2 := by
  simp [oneParticleOutput, Ops.linear_apply, mul_comm]

lemma measurable_oneParticleOutput : Measurable oneParticleOutput := by
  change Measurable (fun p => oneParticleOutput p)
  simp only [oneParticleOutput_eq]
  fun_prop

lemma oneParticleOutput_mean :
    ∫ p, oneParticleOutput p ∂(gaussianReal 0 1).prod (gaussianReal 0 1) = 0 := by
  simp only [oneParticleOutput_eq]
  rw [integral_prod_mul (fun x : ℝ => x) (fun x : ℝ => x)]
  simp

/-- Matching covariance at finite particle count does not imply Gaussianity. -/
theorem oneParticleOutput_second :
    ∫ p, oneParticleOutput p ^ 2 ∂(gaussianReal 0 1).prod (gaussianReal 0 1) = 1 := by
  simp only [oneParticleOutput_eq, mul_pow]
  rw [integral_prod_mul (fun x : ℝ => x ^ 2) (fun x : ℝ => x ^ 2)]
  have h : (∫ x : ℝ, x ^ 2 ∂gaussianReal 0 1) = 1 := Limits.gaussAvg_sq 1
  rw [h]
  norm_num

theorem oneParticleOutput_variance :
    Var[oneParticleOutput; (gaussianReal 0 1).prod (gaussianReal 0 1)] = 1 := by
  rw [variance_eq_integral measurable_oneParticleOutput.aemeasurable, oneParticleOutput_mean]
  simpa using oneParticleOutput_second

/-- The finite-particle coefficient has fourth moment nine; its Gaussian limit has fourth moment three. -/
theorem oneParticleOutput_fourth :
    ∫ p, oneParticleOutput p ^ 4 ∂(gaussianReal 0 1).prod (gaussianReal 0 1) = 9 := by
  simp only [oneParticleOutput_eq, mul_pow]
  rw [integral_prod_mul (fun x : ℝ => x ^ 4) (fun x : ℝ => x ^ 4),
    Limits.integral_pow_four_gaussianReal]
  norm_num

theorem oneParticleOutput_not_gaussian :
    ((gaussianReal 0 1).prod (gaussianReal 0 1)).map oneParticleOutput ≠ gaussianReal 0 1 := by
  intro heq
  have h := integral_map (μ := (gaussianReal 0 1).prod (gaussianReal 0 1))
    (φ := oneParticleOutput) (f := fun x : ℝ => x ^ 4) measurable_oneParticleOutput.aemeasurable
    (by fun_prop)
  rw [heq, Limits.integral_pow_four_gaussianReal, oneParticleOutput_fourth] at h
  norm_num at h

#print axioms oneParticleOutput_second
#print axioms oneParticleOutput_variance
#print axioms oneParticleOutput_fourth
#print axioms oneParticleOutput_not_gaussian

end TensorEngine.CLT
