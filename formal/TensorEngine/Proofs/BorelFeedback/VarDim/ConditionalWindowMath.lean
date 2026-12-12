import TensorEngine.Proofs.BorelFeedback.ConditionalGaussianMoment

open Set Filter Finset MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable

variable {d : ℕ}

/-- Frozen Gaussian smoothing on one retained class is measurable and polynomially bounded. -/
lemma polynomial_affine_smoothing {g : Row (d+1) → ℝ} (hg : Measurable g) (hG : PolyBounded g)
    {m : Row d → ℝ} (hm : Measurable m) (hM : PolyBounded m) (σ : ℝ) :
    Measurable (fun u => ∫ z, g (Fin.snoc u (m u + σ*z)) ∂gaussianReal 0 1) ∧
    PolyBounded (fun u => ∫ z, g (Fin.snoc u (m u + σ*z)) ∂gaussianReal 0 1) := by
  have hInt : Measurable (fun (x : Row d × ℝ) => g (Fin.snoc x.1 (m x.1 + σ*x.2))) :=
    hg.comp ((measurable_snoc d).comp (measurable_fst.prodMk
      ((hm.comp measurable_fst).add (measurable_const.mul measurable_snd))))
  refine ⟨hInt.stronglyMeasurable.integral_prod_right'.measurable,?_⟩
  obtain ⟨A,hA,p,hA'⟩ := hG.exists_nonneg
  obtain ⟨B,hB,q,hB'⟩ := hM.exists_nonneg
  let C := 2+B+|σ|
  let J := ∫ z : ℝ, (1+|z|)^p ∂gaussianReal 0 1
  have hC : 0 ≤ C := by dsimp [C]; positivity
  have hJ : 0 ≤ J := integral_nonneg fun _ => by positivity
  refine ⟨A*C^p*J,(q+1)*p,fun u => ?_⟩
  have hW : 1 ≤ 1+‖u‖ := le_add_of_nonneg_right (norm_nonneg u)
  have hWq : (1+‖u‖)^q ≤ (1+‖u‖)^(q+1) := pow_le_pow_right₀ hW (Nat.le_succ _)
  have hW₁ : 1+‖u‖ ≤ (1+‖u‖)^(q+1) := by
    simpa only [pow_one] using pow_le_pow_right₀ hW (show 1 ≤ q+1 by omega)
  have hm' : conditionalMagnitude u (m u) σ ≤ C*(1+‖u‖)^(q+1) := by
    dsimp [conditionalMagnitude,C]
    nlinarith [hB' u,mul_le_mul_of_nonneg_left hWq hB,one_le_pow₀ hW (n := q+1),
      mul_le_mul_of_nonneg_left (one_le_pow₀ hW (n := q+1)) (abs_nonneg σ)]
  have hi := affine_snoc_test_moment_le hA hg hA' u (m u) σ 1
  simp only [pow_one,mul_one] at hi
  refine abs_integral_le_integral_abs.trans (hi.trans ?_)
  calc
    _ ≤ A*(C*(1+‖u‖)^(q+1))^p*J :=
      mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left
        (pow_le_pow_left₀ (conditionalMagnitude_nonneg _ _ _) hm' _) hA) hJ
    _ = _ := by rw [mul_pow,← pow_mul]; ring

end TensorEngine.BorelFeedback.VarDim
