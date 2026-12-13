import TensorEngine.Proofs.WidthRegion.Statement
import TensorEngine.Proofs.Limits.Gaussian

open MeasureTheory ProbabilityTheory
open scoped ENNReal NNReal

noncomputable section

namespace TensorEngine.WidthRegion

/-- Gaussian average E v(m + √σ² G). -/
def Psi (v : ℝ → ℝ) (m : ℝ) (σ2 : ℝ≥0) : ℝ := ∫ x, v x ∂gaussianReal m σ2

/-- A density ratio between two non-degenerate Gaussians transfers integrals. -/
lemma gaussian_density_transfer {m m' : ℝ} {σ2 σ2' : ℝ≥0} (h : σ2 ≠ 0) (h' : σ2' ≠ 0) {ρ : ℝ → ℝ}
    (hρ : ∀ x, gaussianPDFReal m' σ2' x = gaussianPDFReal m σ2 x * ρ x) (f : ℝ → ℝ) :
    ∫ x, f x ∂gaussianReal m' σ2' = ∫ x, ρ x * f x ∂gaussianReal m σ2 := by
  rw [integral_gaussianReal_eq_integral_smul h', integral_gaussianReal_eq_integral_smul h]
  refine integral_congr_ae (Filter.Eventually.of_forall fun x => ?_)
  simp only [smul_eq_mul, hρ]
  ring

/-- Cauchy-Schwarz for square integrable functions. -/
lemma integral_mul_le_sqrt {μ : Measure ℝ} {f g : ℝ → ℝ} (hf : MemLp f 2 μ) (hg : MemLp g 2 μ) :
    |∫ x, f x * g x ∂μ| ≤ √(∫ x, f x ^ 2 ∂μ) * √(∫ x, g x ^ 2 ∂μ) := by
  have hfa : MemLp (fun x => |f x|) (ENNReal.ofReal 2) μ := by
    rw [show ENNReal.ofReal 2 = 2 by norm_num]
    exact hf.abs
  have hga : MemLp (fun x => |g x|) (ENNReal.ofReal 2) μ := by
    rw [show ENNReal.ofReal 2 = 2 by norm_num]
    exact hg.abs
  have h := integral_mul_le_Lp_mul_Lq_of_nonneg Real.HolderConjugate.two_two
    (Filter.Eventually.of_forall fun x => abs_nonneg (f x))
    (Filter.Eventually.of_forall fun x => abs_nonneg (g x)) hfa hga
  calc |∫ x, f x * g x ∂μ| ≤ ∫ x, |f x * g x| ∂μ := abs_integral_le_integral_abs
    _ = ∫ x, |f x| * |g x| ∂μ := by simp only [abs_mul]
    _ ≤ _ := h
    _ = _ := by
      simp only [Real.rpow_two, sq_abs, one_div]
      rw [Real.sqrt_eq_rpow, Real.sqrt_eq_rpow]
      simp [one_div]


lemma gauss_exp_integrable (α β m : ℝ) (σ2 : ℝ≥0) :
    Integrable (fun x => Real.exp (α * x + β)) (gaussianReal m σ2) := by
  have := (integrable_exp_mul_gaussianReal (μ := m) (v := σ2) α).mul_const (Real.exp β)
  simpa [Real.exp_add] using this

lemma gauss_exp_integral (α β m : ℝ) (σ2 : ℝ≥0) :
    ∫ x, Real.exp (α * x + β) ∂gaussianReal m σ2 = Real.exp (β + α * m + σ2 * α ^ 2 / 2) := by
  have h := congrFun (mgf_fun_id_gaussianReal (μ := m) (v := σ2)) α
  simp only [mgf] at h
  have e : ∀ x : ℝ, Real.exp (α * x + β) = Real.exp (α * x) * Real.exp β := fun x => Real.exp_add _ _
  simp_rw [e]
  rw [integral_mul_const, h, ← Real.exp_add]
  congr 1
  ring

/-- The exponential tilt with φ_{m+δ} = φ_m · tilt. -/
def tilt (m δ : ℝ) (σ2 : ℝ≥0) (x : ℝ) : ℝ :=
  Real.exp (δ / σ2 * x + (-(δ / σ2) * m - δ ^ 2 / (2 * σ2)))

lemma tilt_sq (m δ : ℝ) (σ2 : ℝ≥0) (x : ℝ) :
    tilt m δ σ2 x ^ 2 =
      Real.exp (2 * (δ / σ2) * x + 2 * (-(δ / σ2) * m - δ ^ 2 / (2 * σ2))) := by
  unfold tilt
  rw [sq, ← Real.exp_add]
  congr 1
  ring

lemma measurable_tilt (m δ : ℝ) (σ2 : ℝ≥0) : Measurable (tilt m δ σ2) := by
  unfold tilt
  fun_prop

lemma tilt_integral (m δ : ℝ) {σ2 : ℝ≥0} (hσ : σ2 ≠ 0) : ∫ x, tilt m δ σ2 x ∂gaussianReal m σ2 = 1 := by
  have hσ' : (σ2 : ℝ) ≠ 0 := NNReal.coe_ne_zero.2 hσ
  unfold tilt
  rw [gauss_exp_integral, ← Real.exp_zero]
  congr 1
  field_simp
  ring

lemma tilt_sq_integral (m δ : ℝ) {σ2 : ℝ≥0} (hσ : σ2 ≠ 0) :
    ∫ x, tilt m δ σ2 x ^ 2 ∂gaussianReal m σ2 = Real.exp (δ ^ 2 / σ2) := by
  have hσ' : (σ2 : ℝ) ≠ 0 := NNReal.coe_ne_zero.2 hσ
  simp_rw [tilt_sq]
  rw [gauss_exp_integral]
  congr 1
  field_simp
  ring

lemma tilt_integrable (m δ : ℝ) (σ2 : ℝ≥0) : Integrable (tilt m δ σ2) (gaussianReal m σ2) :=
  gauss_exp_integrable _ _ _ _

lemma tilt_sq_integrable (m δ : ℝ) (σ2 : ℝ≥0) : Integrable (fun x => tilt m δ σ2 x ^ 2) (gaussianReal m σ2) := by
  simp_rw [tilt_sq]
  exact gauss_exp_integrable _ _ _ _

lemma tilt_memLp (m δ : ℝ) (σ2 : ℝ≥0) : MemLp (tilt m δ σ2) 2 (gaussianReal m σ2) :=
  (memLp_two_iff_integrable_sq (measurable_tilt m δ σ2).aestronglyMeasurable).2 (tilt_sq_integrable m δ σ2)

lemma tilt_pdf (m δ : ℝ) {σ2 : ℝ≥0} (hσ : σ2 ≠ 0) (x : ℝ) :
    gaussianPDFReal (m + δ) σ2 x = gaussianPDFReal m σ2 x * tilt m δ σ2 x := by
  have hσ' : (σ2 : ℝ) ≠ 0 := NNReal.coe_ne_zero.2 hσ
  have hexp : Real.exp (-(x - (m + δ)) ^ 2 / (2 * σ2)) = Real.exp (-(x - m) ^ 2 / (2 * σ2)) *
      Real.exp (δ / σ2 * x + (-(δ / σ2) * m - δ ^ 2 / (2 * σ2))) := by
    rw [← Real.exp_add]
    congr 1
    field_simp
    ring
  unfold gaussianPDFReal tilt
  rw [hexp]
  ring

/-- The Gaussian average moves by at most the second moment times √(e^{δ²/σ²} - 1) under a mean shift δ. -/
lemma psi_mean_shift {v : ℝ → ℝ} {m δ : ℝ} {σ2 : ℝ≥0} (hσ : σ2 ≠ 0)
    (hv : MemLp v 2 (gaussianReal m σ2)) :
    |Psi v (m + δ) σ2 - Psi v m σ2| ≤
      √(∫ x, v x ^ 2 ∂gaussianReal m σ2) * √(Real.exp (δ ^ 2 / σ2) - 1) := by
  have htr := gaussian_density_transfer hσ hσ (tilt_pdf m δ hσ) v
  unfold Psi
  rw [htr]
  have hρv : Integrable (fun x => tilt m δ σ2 x * v x) (gaussianReal m σ2) :=
    (tilt_memLp m δ σ2).integrable_mul hv
  have hvi : Integrable v (gaussianReal m σ2) := hv.integrable one_le_two
  have hdiff : ∫ x, tilt m δ σ2 x * v x ∂gaussianReal m σ2 - ∫ x, v x ∂gaussianReal m σ2 =
      ∫ x, (tilt m δ σ2 x - 1) * v x ∂gaussianReal m σ2 := by
    rw [← integral_sub hρv hvi]
    congr 1
    funext x
    ring
  rw [hdiff]
  have hsq : ∫ x, (tilt m δ σ2 x - 1) ^ 2 ∂gaussianReal m σ2 = Real.exp (δ ^ 2 / σ2) - 1 := by
    have e : ∀ x, (tilt m δ σ2 x - 1) ^ 2 = tilt m δ σ2 x ^ 2 - 2 * tilt m δ σ2 x + 1 := fun x => by ring
    simp_rw [e]
    have h2 : Integrable (fun x => 2 * tilt m δ σ2 x) (gaussianReal m σ2) :=
      (tilt_integrable m δ σ2).const_mul 2
    have h1 : Integrable (fun x => tilt m δ σ2 x ^ 2 - 2 * tilt m δ σ2 x) (gaussianReal m σ2) :=
      (tilt_sq_integrable m δ σ2).sub h2
    rw [integral_add h1 (integrable_const 1), integral_sub (tilt_sq_integrable m δ σ2) h2,
      integral_const_mul, tilt_sq_integral m δ hσ, tilt_integral m δ hσ]
    simp
    ring
  have hcs := integral_mul_le_sqrt (f := fun x => tilt m δ σ2 x - 1) (g := v)
    ((tilt_memLp m δ σ2).sub (memLp_const 1)) hv
  rw [hsq, mul_comm] at hcs
  exact hcs

end TensorEngine.WidthRegion
