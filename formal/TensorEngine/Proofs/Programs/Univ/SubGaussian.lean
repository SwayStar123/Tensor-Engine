/- Sub-Gaussian toolkit of the universality programme (task 41): the proxy is monotone, N(0, 1) is sub-Gaussian with
   proxy 1, a linear form Σ_i a_i w_(e i) of independent sub-Gaussian(c) coordinates is sub-Gaussian with proxy
   c Σ a_i² (`hasSubgaussianMGF_form`), and a sub-Gaussian variable with proxy c has E|Z|^q ≤ 2 q! e^{1/2} (√c)^q
   (from |z|^q ≤ q! s^{-q} (e^{sz} + e^{-sz}) at s = c^{-1/2}). -/
import Mathlib.Probability.Moments.SubGaussian
import Mathlib.Probability.Independence.Basic
import Mathlib.Analysis.SpecialFunctions.Gaussian.GaussianIntegral
import Mathlib.Probability.Distributions.Gaussian.Real

open MeasureTheory ProbabilityTheory

noncomputable section

open scoped NNReal

namespace TensorEngine.Programs.Univ

lemma hasSubgaussianMGF_mono {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} {Z : Ω → ℝ} {c c' : NNReal}
    (h : c ≤ c') (hZ : HasSubgaussianMGF Z c P) : HasSubgaussianMGF Z c' P := by
  refine ⟨hZ.integrable_exp_mul, fun t => (hZ.mgf_le t).trans (Real.exp_le_exp.2 ?_)⟩
  have := NNReal.coe_le_coe.2 h
  gcongr

theorem hasSubgaussianMGF_gaussian : HasSubgaussianMGF id 1 (gaussianReal 0 1) :=
  ⟨fun t => by simpa using integrable_exp_mul_gaussianReal (μ := 0) (v := 1) t, fun t => by simp [mgf_id_gaussianReal]⟩

/-- A linear form of independent sub-Gaussian(c) coordinates (through an injective `e`) has proxy c Σ a_i². -/
lemma hasSubgaussianMGF_form {ι κ : Type*} [Fintype ι] [Fintype κ] [DecidableEq κ] {ν : κ → Measure ℝ}
    [∀ k, IsProbabilityMeasure (ν k)] {c : NNReal} (hν : ∀ k, HasSubgaussianMGF id c (ν k)) {e : ι → κ}
    (he : Function.Injective e) (a : ι → ℝ) :
    HasSubgaussianMGF (fun w : κ → ℝ => ∑ i, a i * w (e i)) (c * ∑ i, ‖a i‖₊ ^ 2) (Measure.pi ν) := by
  have hcoord : ∀ k, HasSubgaussianMGF (fun w : κ → ℝ => w k) c (Measure.pi ν) := fun k =>
    HasSubgaussianMGF.of_map (c := c) (X := id) (Y := fun w : κ → ℝ => w k)
      (measurable_pi_apply k).aemeasurable (by rw [(measurePreserving_eval ν k).map_eq]; exact hν k)
  have hind : iIndepFun (fun (i : ι) (w : κ → ℝ) => a i * w (e i)) (Measure.pi ν) := by
    have h := (iIndepFun_pi (μ := ν) (X := fun _ (x : ℝ) => x) fun _ => aemeasurable_id).precomp he
    exact h.comp (fun i x => a i * x) fun i => measurable_const.mul measurable_id
  have := HasSubgaussianMGF.sum_of_iIndepFun hind (s := Finset.univ) fun i _ => (hcoord (e i)).const_mul (a i)
  have hv : (c * ∑ i, ‖a i‖₊ ^ 2 : NNReal) = ∑ i, ⟨a i ^ 2, sq_nonneg _⟩ * c := by
    refine NNReal.eq ?_
    simp only [NNReal.coe_mul, NNReal.coe_sum, NNReal.coe_pow, coe_nnnorm, Real.norm_eq_abs, sq_abs, Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => mul_comm _ _
  rw [hv]
  simpa only [mul_comm] using this

/-- Every absolute moment of a sub-Gaussian variable is integrable. -/
lemma _root_.ProbabilityTheory.HasSubgaussianMGF.integrable_abs_pow {Ω : Type*} [MeasurableSpace Ω]
    {ν : Measure Ω} [IsProbabilityMeasure ν] {Z : Ω → ℝ} {c : ℝ≥0} (h : HasSubgaussianMGF Z c ν) (q : ℕ) :
    Integrable (fun ω => |Z ω| ^ q) ν := by
  simpa only [Real.norm_eq_abs] using (h.memLp (q : ℝ≥0)).integrable_norm_pow'

lemma exp_abs_le (z : ℝ) : Real.exp |z| ≤ Real.exp z + Real.exp (-z) := by
  rcases abs_cases z with ⟨h, _⟩ | ⟨h, _⟩
  · rw [h]
    linarith [Real.exp_pos (-z)]
  · rw [h]
    linarith [Real.exp_pos z]

lemma abs_pow_le_exp (q : ℕ) {s : ℝ} (hs : 0 < s) (x : ℝ) :
    |x| ^ q ≤ q.factorial * (s⁻¹) ^ q * (Real.exp (s * x) + Real.exp (-s * x)) := by
  have h1 := Real.pow_div_factorial_le_exp (s * |x|) (by positivity) q
  have hf : (0 : ℝ) < q.factorial := by positivity
  rw [div_le_iff₀ hf, mul_pow] at h1
  have h2 : Real.exp (s * |x|) ≤ Real.exp (s * x) + Real.exp (-s * x) := by
    simpa [abs_mul, abs_of_pos hs, neg_mul] using exp_abs_le (s * x)
  calc |x| ^ q = (s⁻¹) ^ q * (s ^ q * |x| ^ q) := by
        rw [← mul_assoc, ← mul_pow, inv_mul_cancel₀ hs.ne', one_pow, one_mul]
    _ ≤ (s⁻¹) ^ q * (Real.exp (s * |x|) * q.factorial) := by gcongr
    _ ≤ (s⁻¹) ^ q * ((Real.exp (s * x) + Real.exp (-s * x)) * q.factorial) := by gcongr
    _ = _ := by ring

/-- Absolute moments of a sub-Gaussian variable with proxy c. -/
theorem integral_abs_pow_le {Ω : Type*} [MeasurableSpace Ω] {ν : Measure Ω} [IsProbabilityMeasure ν]
    {Z : Ω → ℝ} {c : ℝ≥0} (h : HasSubgaussianMGF Z c ν) (q : ℕ) :
    ∫ ω, |Z ω| ^ q ∂ν ≤ 2 * q.factorial * Real.exp (1 / 2) * Real.sqrt c ^ q := by
  have hK : 1 ≤ 2 * (q.factorial : ℝ) * Real.exp (1 / 2) := by
    have := Real.one_le_exp (show (0 : ℝ) ≤ 1 / 2 by norm_num)
    have : (1 : ℝ) ≤ q.factorial := by exact_mod_cast q.factorial_pos
    nlinarith
  rcases eq_or_ne c 0 with rfl | hc
  · have hZ := HasSubgaussianMGF.ae_eq_zero_of_hasSubgaussianMGF_zero h
    rw [integral_congr_ae (g := fun _ => (0 : ℝ) ^ q) (by filter_upwards [hZ] with ω hω using by simp [hω])]
    simp only [integral_const, probReal_univ, one_smul, NNReal.coe_zero, Real.sqrt_zero]
    exact le_mul_of_one_le_left (pow_nonneg le_rfl q) hK
  have hcpos : 0 < Real.sqrt c := Real.sqrt_pos.2 (by positivity)
  set s := (Real.sqrt c)⁻¹ with hs
  have hspos : 0 < s := inv_pos.2 hcpos
  have hint : Integrable (fun ω => q.factorial * (s⁻¹) ^ q *
      (Real.exp (s * Z ω) + Real.exp (-s * Z ω))) ν :=
    ((h.integrable_exp_mul s).add (h.integrable_exp_mul (-s))).const_mul _
  have hmono := integral_mono_of_nonneg (μ := ν) (f := fun ω => |Z ω| ^ q)
    (ae_of_all _ fun ω => by positivity) hint (ae_of_all _ fun ω => abs_pow_le_exp q hspos (Z ω))
  refine hmono.trans ?_
  rw [integral_const_mul, integral_add (h.integrable_exp_mul s) (h.integrable_exp_mul (-s))]
  have hs2 : (c : ℝ) * s ^ 2 / 2 = 1 / 2 := by
    rw [hs, inv_pow, Real.sq_sqrt c.coe_nonneg]
    field_simp [NNReal.coe_ne_zero.2 hc]
  have h1 := h.mgf_le s
  have h2 := h.mgf_le (-s)
  rw [neg_sq, hs2] at h2
  rw [hs2] at h1
  have hsum : ∫ ω, Real.exp (s * Z ω) ∂ν + ∫ ω, Real.exp (-s * Z ω) ∂ν ≤ 2 * Real.exp (1 / 2) := by
    unfold mgf at h1 h2
    linarith
  calc _ ≤ q.factorial * (s⁻¹) ^ q * (2 * Real.exp (1 / 2)) := by gcongr
    _ = _ := by
      rw [hs, inv_inv]
      ring

end TensorEngine.Programs.Univ
