/- Gaussian moments of the executed GELU (z ~ N(0, v), every v ≥ 0), the integrated form of
   `Proofs/Gelu/Pointwise.lean` with the tools of `Proofs/ActLower/Gaussian.lean`:
   * v/4 ≤ E gelu(z)² ≤ v/2 (symmetry: gelu(z)² + gelu(−z)² = z²(Φ² + (1 − Φ)²) ∈ [z²/2, z²]);
   * 1/4 ≤ E gelu'(z)² ≤ 13/16 (gelu'(−z) = 1 − gelu'(z), so a² + (1 − a)² ∈ [1/2, 13/8] for a ∈ [−1/4, 5/4]);
   * E[geluVjp(G, X)²] = E[G²] E[gelu'(X)²] for G independent of X;
   * the Gaussian-process kernel recursion with gelu stays positive;
   * any law in L⁴, R > 0: (E X² − E X⁴/R²) Φ(−R)² ≤ E gelu(X)². -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.ActLower.Compose
import TensorEngine.Proofs.ActLower.Gaussian
import TensorEngine.Proofs.Gelu.Pointwise

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Gelu

open Ops ActLower

lemma integrable_gelu_sq (v : NNReal) : Integrable (fun z : ℝ => (gelu z) ^ 2) (gaussianReal 0 v) := by
  refine (integrable_sq_gauss v).mono' (measurable_gelu.pow_const 2).aestronglyMeasurable
    (Filter.Eventually.of_forall fun z => ?_)
  rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
  exact gelu_sq_le z

/-- v/4 ≤ E gelu(z)² ≤ v/2 for z ~ N(0, v). -/
theorem gauss_gelu_sq (v : NNReal) :
    (v : ℝ) / 4 ≤ ∫ z, (gelu z) ^ 2 ∂(gaussianReal 0 v) ∧ ∫ z, (gelu z) ^ 2 ∂(gaussianReal 0 v) ≤ (v : ℝ) / 2 := by
  have hmeas : Measurable fun z : ℝ => (gelu z) ^ 2 := measurable_gelu.pow_const 2
  have hI := integrable_gelu_sq v
  have hneg : Integrable (fun z : ℝ => (gelu (-z)) ^ 2) (gaussianReal 0 v) := by
    refine (integrable_sq_gauss v).mono' ((measurable_gelu.comp measurable_neg).pow_const 2).aestronglyMeasurable
      (Filter.Eventually.of_forall fun z => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
    have := gelu_sq_le (-z); rwa [neg_sq] at this
  have hs := integral_symmetrize v (fun z => (gelu z) ^ 2) hmeas hI
  have hsum := hI.add hneg
  have hv := integral_sq_gauss v
  constructor
  · have : ∫ z, z ^ 2 / 2 ∂(gaussianReal 0 v) ≤ ∫ z, ((gelu z) ^ 2 + (gelu (-z)) ^ 2) ∂(gaussianReal 0 v) :=
      integral_mono ((integrable_sq_gauss v).div_const 2) hsum fun z => gelu_sq_add_ge z
    rw [integral_div, hv] at this
    rw [hs]; linarith
  · have : ∫ z, ((gelu z) ^ 2 + (gelu (-z)) ^ 2) ∂(gaussianReal 0 v) ≤ ∫ z, z ^ 2 ∂(gaussianReal 0 v) :=
      integral_mono hsum (integrable_sq_gauss v) fun z => gelu_sq_add_le z
    rw [hv] at this
    rw [hs]; linarith

/-- E gelu(z)² ≤ v (from |gelu z| ≤ |z|). -/
theorem gauss_gelu_sq_le (v : NNReal) : ∫ z, (gelu z) ^ 2 ∂(gaussianReal 0 v) ≤ (v : ℝ) := by
  have := (gauss_gelu_sq v).2
  have : (0 : ℝ) ≤ v := v.2
  linarith

lemma integrable_geluVjp_sq {Ω : Type*} {mΩ : MeasurableSpace Ω} {μ : Measure Ω} [IsProbabilityMeasure μ]
    (X : Ω → ℝ) (hX : AEStronglyMeasurable X μ) : Integrable (fun ω => (geluVjp 1 (X ω)) ^ 2) μ := by
  refine (integrable_const ((5 / 4 : ℝ) ^ 2)).mono' ?_ (Filter.Eventually.of_forall fun ω => ?_)
  · simp only [geluVjp_one]
    exact (continuous_geluD.comp_aestronglyMeasurable hX).pow 2
  · rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _), geluVjp_one]
    exact geluD_sq_le _

/-- 1/4 ≤ E gelu'(z)² ≤ 13/16 for z ~ N(0, v). -/
theorem gauss_geluVjp_sq (v : NNReal) :
    1 / 4 ≤ ∫ z, (geluVjp 1 z) ^ 2 ∂(gaussianReal 0 v) ∧ ∫ z, (geluVjp 1 z) ^ 2 ∂(gaussianReal 0 v) ≤ 13 / 16 := by
  have hmeas : Measurable fun z : ℝ => (geluVjp 1 z) ^ 2 := by
    simp only [geluVjp_one]; exact measurable_geluD.pow_const 2
  have hI := integrable_geluVjp_sq (μ := gaussianReal 0 v) (fun z => z) aestronglyMeasurable_id
  have hneg := integrable_geluVjp_sq (μ := gaussianReal 0 v) (fun z => -z) aestronglyMeasurable_id.neg
  have hs := integral_symmetrize v (fun z => (geluVjp 1 z) ^ 2) hmeas hI
  constructor
  · have : ∫ _z : ℝ, (1 / 2 : ℝ) ∂(gaussianReal 0 v)
        ≤ ∫ z, ((geluVjp 1 z) ^ 2 + (geluVjp 1 (-z)) ^ 2) ∂(gaussianReal 0 v) :=
      integral_mono (integrable_const _) (hI.add hneg) fun z => by
        simp only [geluVjp_one]; exact geluD_sq_add_ge z
    simp only [integral_const, probReal_univ, smul_eq_mul, one_mul] at this
    rw [hs]; linarith
  · have : ∫ z, ((geluVjp 1 z) ^ 2 + (geluVjp 1 (-z)) ^ 2) ∂(gaussianReal 0 v)
        ≤ ∫ _z : ℝ, (13 / 8 : ℝ) ∂(gaussianReal 0 v) :=
      integral_mono (hI.add hneg) (integrable_const _) fun z => by
        simp only [geluVjp_one]; exact geluD_sq_add_le z
    simp only [integral_const, probReal_univ, smul_eq_mul, one_mul] at this
    rw [hs]; linarith

/-- For an incoming gradient G independent of the pre-activation X: E[geluVjp(G, X)²] = E[G²] E[geluVjp(1, X)²]. -/
theorem geluVjp_sq_indep {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (G X : Ω → ℝ) (hG : Measurable G) (hX : Measurable X) (hGX : IndepFun G X) :
    ∫ ω, (geluVjp (G ω) (X ω)) ^ 2 = (∫ ω, G ω ^ 2) * ∫ ω, (geluVjp 1 (X ω)) ^ 2 := by
  simp_rw [geluVjp_eq_mul (G _)]
  have e : (geluVjp (1 : ℝ)) = geluD := funext geluVjp_one
  exact mul_sq_indep G X hG hX hGX _ (by rw [e]; exact measurable_geluD)

/-- The Gaussian-process kernel recursion with gelu is positive at every depth (σ ≠ 0, q0 > 0). -/
theorem kernel_pos_gelu (σ q0 : ℝ) (hσ : σ ≠ 0) (hq0 : 0 < q0) (l : ℕ) :
    0 < Limits.kernel σ (fun x => gelu x) q0 l := by
  refine ActLower.kernel_pos σ q0 (fun x => gelu x) 1 1 hσ hq0 continuous_gelu (fun y => ?_) ⟨1, ?_⟩ l
  · rw [pow_one, one_mul]; linarith [abs_gelu_le y, abs_nonneg y]
  · rw [gelu_eq, one_mul]; exact (normCdf_pos 1).ne'

/-- **GELU lower bound, any law in L⁴**: for R > 0, (E X² − E X⁴/R²) Φ(−R)² ≤ E gelu(X)²
    (|gelu x| ≥ |x| Φ(−R) on |x| ≤ R; the minorant x² − x⁴/R² is negative for |x| > R). -/
theorem gelu_sq_lower_moments {Ω : Type*} {mΩ : MeasurableSpace Ω} {μ : Measure Ω} [IsProbabilityMeasure μ]
    (X : Ω → ℝ) (hX : MemLp X 4 μ) {R : ℝ} (hR : 0 < R) :
    ((∫ ω, X ω ^ 2 ∂μ) - (∫ ω, X ω ^ 4 ∂μ) / R ^ 2) * normCdf (-R) ^ 2 ≤ ∫ ω, (gelu (X ω)) ^ 2 ∂μ := by
  have h2 : MemLp X 2 μ := hX.mono_exponent (by norm_num)
  have i2 : Integrable (fun ω => X ω ^ 2) μ := h2.integrable_sq
  have i4 : Integrable (fun ω => X ω ^ 4) μ := by
    have h4 : MemLp X ((4 : ℕ) : ENNReal) μ := by simpa using hX
    have hi := h4.integrable_norm_pow (by norm_num)
    refine hi.congr (Filter.Eventually.of_forall fun ω => ?_)
    simp only [Real.norm_eq_abs]
    rw [show (4 : ℕ) = 2 * 2 from rfl, pow_mul, sq_abs, ← pow_mul]
  have hS : Integrable (fun ω => (gelu (X ω)) ^ 2) μ := by
    refine i2.mono' ?_ (Filter.Eventually.of_forall fun ω => ?_)
    · exact (continuous_gelu.comp_aestronglyMeasurable hX.aestronglyMeasurable).pow 2
    · rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
      exact gelu_sq_le _
  set c := normCdf (-R) ^ 2
  have hc : 0 ≤ c := sq_nonneg _
  have hl : ∫ ω, (X ω ^ 2 - X ω ^ 4 / R ^ 2) * c ∂μ
      = ((∫ ω, X ω ^ 2 ∂μ) - (∫ ω, X ω ^ 4 ∂μ) / R ^ 2) * c := by
    rw [integral_mul_const, integral_sub i2 (i4.div_const _), integral_div]
  rw [← hl]
  refine integral_mono ((i2.sub (i4.div_const _)).mul_const _) hS fun ω => ?_
  set x := X ω
  rcases le_or_gt |x| R with h | h
  · have hΦ : normCdf (-R) ≤ normCdf x := strictMono_normCdf.monotone (by linarith [neg_abs_le x])
    have hΦ0 : 0 ≤ normCdf (-R) := normCdf_nonneg _
    have hsq : c ≤ normCdf x ^ 2 := pow_le_pow_left₀ hΦ0 hΦ 2
    have e1 : (gelu x) ^ 2 = x ^ 2 * normCdf x ^ 2 := by rw [gelu_eq]; ring
    rw [e1]
    have : x ^ 2 - x ^ 4 / R ^ 2 ≤ x ^ 2 := by
      have : 0 ≤ x ^ 4 / R ^ 2 := by positivity
      linarith
    calc (x ^ 2 - x ^ 4 / R ^ 2) * c ≤ x ^ 2 * c := mul_le_mul_of_nonneg_right this hc
      _ ≤ x ^ 2 * normCdf x ^ 2 := mul_le_mul_of_nonneg_left hsq (sq_nonneg x)
  · have hx2 : R ^ 2 < x ^ 2 := by
      have := mul_self_lt_mul_self hR.le h
      rw [← sq_abs x]; nlinarith
    have : x ^ 2 - x ^ 4 / R ^ 2 ≤ 0 := by
      rw [show x ^ 4 / R ^ 2 = x ^ 2 * (x ^ 2 / R ^ 2) by ring]
      have : 1 ≤ x ^ 2 / R ^ 2 := by rw [le_div_iff₀ (by positivity)]; linarith
      nlinarith [sq_nonneg x]
    nlinarith [sq_nonneg (gelu x)]

end TensorEngine.Gelu
