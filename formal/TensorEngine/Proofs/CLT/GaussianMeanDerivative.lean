/- Differentiating Gaussian averages in the variance does not require differentiating the test. -/
import TensorEngine.Proofs.CLT.GaussianDifferentiation
import Mathlib.Analysis.SpecialFunctions.Sqrt

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.CLT

open Limits

def gaussianPrefactor (v : ℝ) : ℝ :=
  (Real.sqrt (2 * Real.pi))⁻¹ * (Real.sqrt v)⁻¹

lemma gaussianPrefactor_hasDerivAt {q : ℝ} (hq : 0 < q) :
    HasDerivAt gaussianPrefactor (-gaussianPrefactor q / (2 * q)) q := by
  have hs : Real.sqrt q ≠ 0 := (Real.sqrt_pos.2 hq).ne'
  have h := ((Real.hasDerivAt_sqrt hq.ne').inv hs).const_mul
    ((Real.sqrt (2 * Real.pi))⁻¹)
  change HasDerivAt gaussianPrefactor _ q at h
  apply h.congr_deriv
  rw [Real.sq_sqrt hq.le]
  unfold gaussianPrefactor
  field_simp [hq.ne', hs]

lemma gaussAvg_eq_prefactor_laplace (f : ℝ → ℝ) {q : ℝ} (hq : 0 < q) :
    gaussAvg f q.toNNReal = gaussianPrefactor q * gaussianLaplace f (1 / (2 * q)) := by
  have hq0 : q.toNNReal ≠ 0 := (Real.toNNReal_pos.2 hq).ne'
  rw [gaussAvg, integral_gaussianReal_eq_integral_smul hq0]
  simp only [gaussianPDFReal, sub_zero, Real.coe_toNNReal _ hq.le, smul_eq_mul]
  unfold gaussianLaplace
  rw [← integral_const_mul]
  apply integral_congr_ae
  refine Eventually.of_forall fun x => ?_
  simp only [gaussianPrefactor]
  rw [Real.sqrt_mul (by positivity : 0 ≤ 2 * Real.pi)]
  have he : -(x ^ 2) / (2 * q) = -(1 / (2 * q)) * x ^ 2 := by ring
  rw [he]
  simp only [one_div, mul_inv_rev]
  ring

/-- The variance derivative written as Gaussian second moments. -/
lemma gaussAvg_hasDerivAt_moments {f : ℝ → ℝ} (hm : Measurable f) {C : ℝ} {p : ℕ}
    (hf : ∀ x, |f x| ≤ C * (1 + |x| ^ p)) {q : ℝ} (hq : 0 < q) :
    HasDerivAt (fun v : ℝ => gaussAvg f v.toNNReal)
      ((gaussAvg (fun x => f x * x ^ 2) q.toNNReal - q * gaussAvg f q.toNNReal) /
        (2 * q ^ 2)) q := by
  have hb : HasDerivAt (fun v : ℝ => 1 / (2 * v)) (-1 / (2 * q ^ 2)) q := by
    convert ((hasDerivAt_id' q).const_mul 2).inv (by positivity : 2 * q ≠ 0) using 1
    · funext v
      simp
    · field_simp [hq.ne']
  have hL := (gaussianLaplace_hasDerivAt hm hf
    (by positivity : 0 < 1 / (2 * q))).comp q hb
  have h := (gaussianPrefactor_hasDerivAt hq).mul hL
  have he : (fun v : ℝ => gaussAvg f v.toNNReal) =ᶠ[𝓝 q]
      (fun v => gaussianPrefactor v * gaussianLaplace f (1 / (2 * v))) := by
    filter_upwards [Ioi_mem_nhds hq] with v hv
    exact gaussAvg_eq_prefactor_laplace f hv
  apply (h.congr_of_eventuallyEq he).congr_deriv
  have hi : (∫ x, f x * (-(x ^ 2) * Real.exp (-(1 / (2 * q)) * x ^ 2))) =
      -gaussianLaplace (fun x => f x * x ^ 2) (1 / (2 * q)) := by
    rw [gaussianLaplace, ← integral_neg]
    apply integral_congr_ae
    exact Eventually.of_forall fun x => by ring
  rw [hi, gaussAvg_eq_prefactor_laplace f hq,
    gaussAvg_eq_prefactor_laplace (fun x => f x * x ^ 2) hq]
  simp only [Function.comp_def]
  field_simp [hq.ne']
  ring

/-- Gaussian averaging has the score derivative for every measurable polynomially bounded test. -/
theorem gaussAvg_hasDerivAt {f : ℝ → ℝ} (hm : Measurable f) {C : ℝ} {p : ℕ}
    (hf : ∀ x, |f x| ≤ C * (1 + |x| ^ p)) {q : ℝ} (hq : 0 < q) :
    HasDerivAt (fun v : ℝ => gaussAvg f v.toNNReal)
      (∫ x, f x * (x ^ 2 - q) / (2 * q ^ 2) ∂gaussianReal 0 q.toNNReal) q := by
  apply (gaussAvg_hasDerivAt_moments hm hf hq).congr_deriv
  have hfi := integrable_of_growth hm hf q.toNNReal
  have hx : MemLp (fun x : ℝ => x ^ 2) 2 (gaussianReal 0 q.toNNReal) := by
    apply memLp_two_of_growth (by fun_prop) (C := 1) (p := 2) _ q.toNNReal
    intro x
    rw [abs_pow, one_mul]
    linarith
  have hgi : Integrable (fun x => f x * x ^ 2) (gaussianReal 0 q.toNNReal) :=
    (memLp_two_of_growth hm hf q.toNNReal).integrable_mul hx
  rw [integral_div]
  have he : (fun x : ℝ => f x * (x ^ 2 - q)) =
      fun x => f x * x ^ 2 - q * f x := by
    funext x
    ring
  rw [he, integral_sub hgi (hfi.const_mul q), integral_const_mul]
  rfl

#print axioms gaussAvg_hasDerivAt

end TensorEngine.CLT
