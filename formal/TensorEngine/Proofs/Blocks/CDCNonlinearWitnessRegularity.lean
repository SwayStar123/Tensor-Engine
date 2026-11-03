/- The executed SiLU activation is polynomially smooth, genuinely nonlinear, and has
   Gaussian input-output covariance 1/2. These discharge the nonlinear CDC witness. -/
import TensorEngine.Proofs.ActLower.Gaussian
import TensorEngine.Proofs.Blocks.UniversalRegularity
import TensorEngine.Proofs.ElementwiseBasic
import TensorEngine.Proofs.Programs.Univ.Tanh

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Blocks.CDC

open Programs.Univ

/-- SiLU here is the engine's executed `Ops.silu`, including every derivative order. -/
theorem polySmooth_silu_coord {k : ℕ} (a : Fin k) :
    PolySmooth (fun u : Fin k → ℝ => Ops.silu (u a)) := by
  have ht := polySmooth_comp_coord contDiff_tanh iteratedDeriv_tanh_bound a
  have hh : PolySmooth (fun u : Fin k → ℝ => Real.tanh (u a / 2)) := by
    simpa only [smul_apply, ContinuousLinearMap.id_apply,
      Pi.smul_apply, smul_eq_mul, div_eq_mul_inv, mul_comm, one_mul] using
      polySmooth_comp_linear ht ((1 / 2 : ℝ) • ContinuousLinearMap.id ℝ (Fin k → ℝ))
  have hs : PolySmooth (fun u : Fin k → ℝ => Real.sigmoid (u a)) := by
    simp_rw [ActLower.sigmoid_eq_tanh_half, div_eq_mul_inv]
    exact (polySmooth_const _).add (hh.mul (polySmooth_const _))
  simpa only [Ops.silu_real] using (polySmooth_coord a).mul hs

lemma silu_lipschitz (x y : ℝ) : |Ops.silu x - Ops.silu y| ≤ 3 / 2 * |x - y| := by
  simp only [Ops.silu_real]
  exact abs_sub_le_of_deriv (f := fun z => z * Real.sigmoid z)
    (f' := fun z => 1 * Real.sigmoid z + z * (Real.sigmoid z * (1 - Real.sigmoid z)))
    (fun z => (hasDerivAt_id' z).mul (Real.hasDerivAt_sigmoid z))
    (fun z => by
      have he : 1 * Real.sigmoid z + z * (Real.sigmoid z * (1 - Real.sigmoid z)) =
          Real.sigmoid z * (1 + z * (1 - Real.sigmoid z)) := by ring
      rw [he]
      exact silu_deriv_abs_le z) x y

/-- Gaussian symmetry identifies the nonzero transpose-reuse coefficient exactly. -/
theorem integral_silu_mul_gaussian :
    ∫ x, Ops.silu x * x ∂gaussianReal 0 1 = (1 / 2 : ℝ) := by
  have hc : Continuous (fun x : ℝ => Ops.silu x * x) := by
    simp only [Ops.silu_real]
    fun_prop
  have hi : Integrable (fun x : ℝ => Ops.silu x * x) (gaussianReal 0 1) := by
    refine (ActLower.integrable_sq_gauss 1).mono' hc.aestronglyMeasurable ?_
    filter_upwards [] with x
    rw [Real.norm_eq_abs, abs_mul]
    calc |Ops.silu x| * |x| ≤ |x| * |x| := mul_le_mul_of_nonneg_right (abs_silu_facts x).1 (abs_nonneg x)
      _ = x ^ 2 := by rw [← sq_abs]; ring
  rw [ActLower.integral_symmetrize 1 _ hc.measurable hi]
  have he : (fun x : ℝ => Ops.silu x * x + Ops.silu (-x) * (-x)) = fun x => x ^ 2 := by
    funext x
    simp only [Ops.silu_real, Real.sigmoid_neg]
    ring
  rw [he, ActLower.integral_sq_gauss]
  norm_num

/-- The activation is not an affine map, so the universality witness is genuinely nonlinear. -/
theorem silu_not_affine : ¬ ∃ a b : ℝ, ∀ x : ℝ, Ops.silu x = a * x + b := by
  rintro ⟨a, b, h⟩
  have hb : b = 0 := by simpa only [Ops.silu_real, zero_mul, mul_zero, zero_add] using (h 0).symm
  have h1 := h 1
  have hn := h (-1)
  simp only [Ops.silu_real, Real.sigmoid_neg, hb, add_zero, mul_one, one_mul,
    neg_mul] at h1 hn
  have hs : Real.sigmoid 1 = 1 / 2 := by linarith
  have hstrict := Real.sigmoid_strictMono (show (0 : ℝ) < 1 by norm_num)
  rw [Real.sigmoid_zero, hs] at hstrict
  norm_num at hstrict

#print axioms polySmooth_silu_coord
#print axioms integral_silu_mul_gaussian
#print axioms silu_not_affine

end TensorEngine.Blocks.CDC
