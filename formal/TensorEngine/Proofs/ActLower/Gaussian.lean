/- Gaussian (and moment-only) lower and upper bounds for E φ(X)² and E φ'(X)², φ the executed activations: the
   integrated form of `Proofs/ActLower/Pointwise.lean`.

   Tools: pairing z with −z on any symmetric law (`sym_pair`), the symmetry of N(0, v) (`integral_comp_neg_gauss`), its second and fourth moments v, 3v²
   (`Limits.integral_pow_four_gaussianReal`), the Gaussian integral E exp(−c z²) = 1/√(1 + 2cv)
   (`integral_exp_neg_mul_sq`, from Mathlib's `integral_gaussian`), and z/2 ~ N(0, v/4) (`integral_comp_half`).

   Results (z ~ N(0, v), every v ≥ 0 unless stated):
   * tanh:      v/(1 + 3v) ≤ E tanh² z ≤ 1 − 1/√(1 + 2v);   any law: (EX²)² ≤ (EX² + EX⁴) E tanh² X.
   * silu:      v/4 ≤ E silu² z ≤ v/2 (E z²/4 ≤ E silu² ≤ E z²/2 on any symmetric law);                       any law, R > 0: (EX² − EX⁴/R²)/(1 + e^R)² ≤ E silu² X.
   * sigmoid:   1/4 + v/(4(4 + 3v)) ≤ E σ² z ≤ 1/2 − 1/(4√(1 + v/2)).
   * relu':     E relu'(z)² = 1/2 (v ≠ 0).
   * tanh':     1/√(1 + 4v) ≤ E tanh'(z)² ≤ (1 + 2v)/(1 + 3v);  any law in L²: exp(−2 EX²) ≤ E tanh'(X)².
   * sigmoid':  1/(16√(1 + v)) ≤ E σ'(z)² ≤ (2 + v)/(8(4 + 3v));  any law in L²: exp(−EX²/2)/16 ≤ E σ'(X)².
   * silu':     1/8 ≤ E silu'(z)² ≤ 9/4.
   (φ' is the executed backward map at dy = 1: `Ops.reluVjp 1`, `Ops.tanhVjp 1`, ...) -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.ActLower.Pointwise
import TensorEngine.Proofs.Limits.Gaussian

open MeasureTheory ProbabilityTheory

namespace TensorEngine.ActLower

open Ops

/-! ### Gaussian tools -/

lemma integral_sq_gauss (v : NNReal) : ∫ z, z ^ 2 ∂(gaussianReal 0 v) = v := by
  have h := variance_eq_integral (μ := gaussianReal 0 v) (X := fun x : ℝ => x) measurable_id.aemeasurable
  rw [variance_fun_id_gaussianReal, integral_id_gaussianReal] at h
  simpa using h.symm

lemma integrable_sq_gauss (v : NNReal) : Integrable (fun z : ℝ => z ^ 2) (gaussianReal 0 v) :=
  (memLp_id_gaussianReal (μ := 0) (v := v) 2).integrable_sq

/-- N(0, v) is symmetric: E f(−z) = E f(z). -/
lemma integral_comp_neg_gauss (v : NNReal) (f : ℝ → ℝ) (hf : Measurable f) :
    ∫ z, f (-z) ∂(gaussianReal 0 v) = ∫ z, f z ∂(gaussianReal 0 v) := by
  have := integral_map (μ := gaussianReal 0 v) (φ := fun z : ℝ => -z) (f := f) measurable_neg.aemeasurable
    hf.aestronglyMeasurable
  rw [gaussianReal_map_neg, neg_zero] at this
  exact this.symm

/-- E f(z) = E (f(z) + f(−z)) / 2 under N(0, v). -/
lemma integral_symmetrize (v : NNReal) (f : ℝ → ℝ) (hf : Measurable f) (hi : Integrable f (gaussianReal 0 v)) :
    ∫ z, f z ∂(gaussianReal 0 v) = (∫ z, (f z + f (-z)) ∂(gaussianReal 0 v)) / 2 := by
  have hneg : Integrable (fun z => f (-z)) (gaussianReal 0 v) := by
    have hm : gaussianReal 0 v = (gaussianReal 0 v).map (fun x => -x) := by rw [gaussianReal_map_neg, neg_zero]
    have h := hi
    rw [hm] at h
    exact (integrable_map_measure (by rw [← hm]; exact hf.aestronglyMeasurable)
      measurable_neg.aemeasurable).mp h
  rw [integral_add hi hneg, integral_comp_neg_gauss v f hf]
  ring

/-! ### Symmetric laws (`μ.map (−·) = μ`; N(0, v) is one, `gaussianReal_symm`) -/

lemma gaussianReal_symm (v : NNReal) : (gaussianReal 0 v).map (fun z => -z) = gaussianReal 0 v := by
  rw [gaussianReal_map_neg, neg_zero]

/-- Pairing z with −z: `a ≤ φ(z)² + φ(−z)² ≤ b` pointwise (`a`, `b` integrable) gives `∫ a / 2 ≤ ∫ φ² ≤ ∫ b / 2`
    on a symmetric measure. -/
theorem sym_pair {μ : Measure ℝ} (hμ : μ.map (fun z => -z) = μ) {φ a b : ℝ → ℝ} (hm : Measurable φ)
    (ha : Integrable a μ) (hb : Integrable b μ) (hlo : ∀ z, a z ≤ φ z ^ 2 + φ (-z) ^ 2)
    (hhi : ∀ z, φ z ^ 2 + φ (-z) ^ 2 ≤ b z) :
    (∫ z, a z ∂μ) / 2 ≤ ∫ z, φ z ^ 2 ∂μ ∧ ∫ z, φ z ^ 2 ∂μ ≤ (∫ z, b z ∂μ) / 2 := by
  have hm2 : Measurable fun z => φ z ^ 2 := hm.pow_const 2
  have hI : Integrable (fun z => φ z ^ 2) μ := hb.mono' hm2.aestronglyMeasurable
    (Filter.Eventually.of_forall fun z => by
      rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
      nlinarith [hhi z, sq_nonneg (φ (-z))])
  have hneg : Integrable (fun z => φ (-z) ^ 2) μ := hb.mono' (hm2.comp measurable_neg).aestronglyMeasurable
    (Filter.Eventually.of_forall fun z => by
      rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
      nlinarith [hhi z, sq_nonneg (φ z)])
  have heq : ∫ z, φ (-z) ^ 2 ∂μ = ∫ z, φ z ^ 2 ∂μ := by
    have h := integral_map (μ := μ) (φ := fun z : ℝ => -z) (f := fun z => φ z ^ 2) measurable_neg.aemeasurable
      hm2.aestronglyMeasurable
    rw [hμ] at h
    exact h.symm
  have l := integral_mono ha (hI.add hneg) hlo
  have u := integral_mono (hI.add hneg) hb hhi
  simp only [Pi.add_apply] at l u
  rw [integral_add hI hneg, heq] at l u
  constructor <;> linarith

/-- `E z²/4 ≤ E φ(Z)² ≤ E z²/2` on a symmetric measure with finite `E z²` when `z²/2 ≤ φ(z)² + φ(−z)² ≤ z²`. -/
theorem sym_pair_sq {φ : ℝ → ℝ} (hm : Measurable φ) (hlo : ∀ z, z ^ 2 / 2 ≤ φ z ^ 2 + φ (-z) ^ 2)
    (hhi : ∀ z, φ z ^ 2 + φ (-z) ^ 2 ≤ z ^ 2) (μ : Measure ℝ) (hμ : μ.map (fun z => -z) = μ)
    (hz : Integrable (fun z : ℝ => z ^ 2) μ) :
    1 / 4 * ∫ z, z ^ 2 ∂μ ≤ ∫ z, φ z ^ 2 ∂μ ∧ ∫ z, φ z ^ 2 ∂μ ≤ 1 / 2 * ∫ z, z ^ 2 ∂μ := by
  have h := sym_pair hμ hm (hz.div_const 2) hz hlo hhi
  rw [integral_div] at h
  constructor <;> linarith [h.1, h.2]

/-- A symmetric-law bound `lo E z² ≤ E φ(Z)² ≤ hi E z²` read on `N(0, v)`. -/
theorem gauss_of_sym {φ : ℝ → ℝ} {lo hi : ℝ}
    (h : ∀ μ : Measure ℝ, μ.map (fun z => -z) = μ → Integrable (fun z : ℝ => z ^ 2) μ →
      lo * ∫ z, z ^ 2 ∂μ ≤ ∫ z, φ z ^ 2 ∂μ ∧ ∫ z, φ z ^ 2 ∂μ ≤ hi * ∫ z, z ^ 2 ∂μ) (v : NNReal) :
    lo * v ≤ ∫ z, φ z ^ 2 ∂gaussianReal 0 v ∧ ∫ z, φ z ^ 2 ∂gaussianReal 0 v ≤ hi * v := by
  simpa only [integral_sq_gauss] using h _ (gaussianReal_symm v) (integrable_sq_gauss v)

/-- z/2 ~ N(0, v/4): E f(z/2) = E_{N(0, v/4)} f. -/
lemma integral_comp_half (v : NNReal) (f : ℝ → ℝ) (hf : Measurable f) :
    ∫ z, f (z / 2) ∂(gaussianReal 0 v) = ∫ z, f z ∂(gaussianReal 0 (v / 4)) := by
  have h := gaussianReal_map_const_mul (μ := 0) (v := v) (1 / 2 : ℝ)
  have hw : gaussianReal ((1 / 2 : ℝ) * 0) (.mk ((1 / 2 : ℝ) ^ 2) (sq_nonneg _) * v)
      = gaussianReal 0 (v / 4) := by
    congr 1
    · ring
    · ext
      simp only [NNReal.coe_mul, NNReal.coe_mk, NNReal.coe_div]
      push_cast
      ring
  rw [hw] at h
  rw [← h, integral_map (by fun_prop) hf.aestronglyMeasurable]
  congr 1
  ext z
  congr 1
  ring

/-- The Gaussian integral E exp(−c z²) = 1/√(1 + 2cv) for z ~ N(0, v), c ≥ 0. -/
lemma integral_exp_neg_mul_sq (v : NNReal) {c : ℝ} (hc : 0 ≤ c) :
    ∫ z, Real.exp (-(c * z ^ 2)) ∂(gaussianReal 0 v) = 1 / Real.sqrt (1 + 2 * c * v) := by
  by_cases hv : v = 0
  · subst hv
    simp [gaussianReal_zero_var]
  · have hvpos : (0 : ℝ) < v := lt_of_le_of_ne v.2 (by exact_mod_cast (Ne.symm hv))
    rw [integral_gaussianReal_eq_integral_smul hv]
    set b : ℝ := 1 / (2 * v) + c with hb
    have hbpos : 0 < b := by positivity
    have e : ∀ x : ℝ, gaussianPDFReal 0 v x • Real.exp (-(c * x ^ 2))
        = (Real.sqrt (2 * Real.pi * v))⁻¹ * Real.exp (-b * x ^ 2) := by
      intro x
      rw [gaussianPDFReal, smul_eq_mul, mul_assoc, ← Real.exp_add]
      congr 2
      rw [hb]
      field_simp
      ring
    simp_rw [e]
    rw [integral_const_mul, integral_gaussian]
    have h2 : (0 : ℝ) ≤ 2 * Real.pi * v := by positivity
    have hden : (0 : ℝ) < 1 + 2 * c * v := by positivity
    have key : (Real.pi / b) / (2 * Real.pi * v) = 1 / (1 + 2 * c * v) := by
      rw [hb]
      have : (0 : ℝ) < Real.pi := Real.pi_pos
      field_simp
    calc (Real.sqrt (2 * Real.pi * v))⁻¹ * Real.sqrt (Real.pi / b)
        = Real.sqrt (Real.pi / b) / Real.sqrt (2 * Real.pi * v) := by rw [inv_mul_eq_div]
      _ = Real.sqrt ((Real.pi / b) / (2 * Real.pi * v)) := (Real.sqrt_div' _ h2).symm
      _ = Real.sqrt (1 / (1 + 2 * c * v)) := by rw [key]
      _ = 1 / Real.sqrt (1 + 2 * c * v) := by rw [Real.sqrt_div' _ hden.le, Real.sqrt_one]

/-! ### tanh -/

/-- **Moment lower bound for tanh, any law** (μ a probability measure, X ∈ L⁴):
    (E X²)² ≤ (E X² + E X⁴) · E tanh(X)², i.e. E tanh² ≥ m / (1 + κ m) with m = E X², κ = E X⁴ / m². -/
theorem tanh_sq_lower_moments {Ω : Type*} {mΩ : MeasurableSpace Ω} {μ : Measure Ω} [IsProbabilityMeasure μ]
    (X : Ω → ℝ) (hX : MemLp X 4 μ) :
    (∫ ω, X ω ^ 2 ∂μ) ^ 2 ≤ ((∫ ω, X ω ^ 2 ∂μ) + ∫ ω, X ω ^ 4 ∂μ) * ∫ ω, (tanhAct (X ω)) ^ 2 ∂μ := by
  have h2 : MemLp X 2 μ := hX.mono_exponent (by norm_num)
  have i2 : Integrable (fun ω => X ω ^ 2) μ := h2.integrable_sq
  have i4 : Integrable (fun ω => X ω ^ 4) μ := by
    have h4 : MemLp X ((4 : ℕ) : ENNReal) μ := by simpa using hX
    have hi := h4.integrable_norm_pow (by norm_num)
    refine hi.congr (Filter.Eventually.of_forall fun ω => ?_)
    simp only [Real.norm_eq_abs]
    rw [show (4 : ℕ) = 2 * 2 from rfl, pow_mul, sq_abs, ← pow_mul]
  have hT : Integrable (fun ω => (tanhAct (X ω)) ^ 2) μ := by
    refine (integrable_const (1 : ℝ)).mono' ?_ (Filter.Eventually.of_forall fun ω => ?_)
    · exact ((continuous_tanh.comp_aestronglyMeasurable hX.aestronglyMeasurable).pow 2)
    · rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _), tanhAct_real]
      exact tanh_sq_le_one _
  set m := ∫ ω, X ω ^ 2 ∂μ with hm
  set M := ∫ ω, X ω ^ 4 ∂μ with hM
  set T := ∫ ω, (tanhAct (X ω)) ^ 2 ∂μ with hTdef
  have hm0 : 0 ≤ m := integral_nonneg fun ω => sq_nonneg _
  have hM0 : 0 ≤ M := integral_nonneg fun ω => by positivity
  have hT0 : 0 ≤ T := integral_nonneg fun ω => sq_nonneg _
  have quad : ∀ u0 : ℝ, (1 + 2 * u0) * m - M ≤ (1 + u0) ^ 2 * T := by
    intro u0
    have hl : ∫ ω, ((1 + 2 * u0) * X ω ^ 2 - X ω ^ 4) ∂μ = (1 + 2 * u0) * m - M := by
      rw [integral_sub (i2.const_mul _) i4, integral_const_mul]
    have hr : ∫ ω, (1 + u0) ^ 2 * (tanhAct (X ω)) ^ 2 ∂μ = (1 + u0) ^ 2 * T := integral_const_mul _ _
    rw [← hl, ← hr]
    refine integral_mono ((i2.const_mul _).sub i4) (hT.const_mul _) fun ω => ?_
    simp only [tanhAct_real]
    exact tanh_sq_quad (X ω) u0
  rcases hm0.eq_or_lt with h0 | hpos
  · rw [← h0]
    simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, zero_add]
    positivity
  · have hq := quad (M / m)
    have e1 : (1 + 2 * (M / m)) * m - M = m + M := by field_simp; ring
    have e2 : (1 + M / m) ^ 2 = (m + M) ^ 2 / m ^ 2 := by field_simp
    rw [e1, e2] at hq
    have hmM : 0 < m + M := by linarith
    have : m ^ 2 * (m + M) ≤ (m + M) ^ 2 * T := by
      rw [div_mul_eq_mul_div, le_div_iff₀ (by positivity)] at hq
      linarith
    nlinarith

/-- E tanh(z)² ≥ v / (1 + 3v) for z ~ N(0, v). -/
theorem gauss_tanh_sq_lower (v : NNReal) :
    (v : ℝ) / (1 + 3 * v) ≤ ∫ z, (tanhAct z) ^ 2 ∂(gaussianReal 0 v) := by
  have h := tanh_sq_lower_moments (μ := gaussianReal 0 v) (fun z => z)
    (memLp_id_gaussianReal (μ := 0) (v := v) 4)
  rw [integral_sq_gauss, Limits.integral_pow_four_gaussianReal] at h
  set T := ∫ z, (tanhAct z) ^ 2 ∂(gaussianReal 0 v)
  have hv : (0 : ℝ) ≤ v := v.2
  rw [div_le_iff₀ (by positivity)]
  have hT0 : 0 ≤ T := integral_nonneg fun z => sq_nonneg _
  rcases hv.eq_or_lt with h0 | hpos
  · rw [← h0]; simpa using hT0
  · nlinarith

/-- E tanh(z)² ≤ 1 − 1/√(1 + 2v) for z ~ N(0, v) (tanh² ≤ 1 − exp(−z²)). -/
theorem gauss_tanh_sq_upper (v : NNReal) :
    ∫ z, (tanhAct z) ^ 2 ∂(gaussianReal 0 v) ≤ 1 - 1 / Real.sqrt (1 + 2 * v) := by
  have he := integral_exp_neg_mul_sq v (c := 1) zero_le_one
  rw [mul_one] at he
  have hexp : Integrable (fun z : ℝ => Real.exp (-(1 * z ^ 2))) (gaussianReal 0 v) := by
    refine (integrable_const (1 : ℝ)).mono' (by fun_prop) (Filter.Eventually.of_forall fun z => ?_)
    rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _), Real.exp_le_one_iff]
    nlinarith [sq_nonneg z]
  have hT : Integrable (fun z : ℝ => (tanhAct z) ^ 2) (gaussianReal 0 v) := by
    refine (integrable_const (1 : ℝ)).mono' (by simp only [tanhAct_real]; fun_prop)
      (Filter.Eventually.of_forall fun z => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _), tanhAct_real]
    exact tanh_sq_le_one _
  rw [← he]
  have : ∫ z, (1 - Real.exp (-(1 * z ^ 2))) ∂(gaussianReal 0 v)
      = 1 - ∫ z, Real.exp (-(1 * z ^ 2)) ∂(gaussianReal 0 v) := by
    rw [integral_sub (integrable_const _) hexp]; simp
  rw [← this]
  refine integral_mono hT ((integrable_const _).sub hexp) fun z => ?_
  simp only [tanhAct_real, one_mul]
  linarith [exp_neg_sq_le_sech_sq z]

/-! ### tanh' -/

lemma integrable_tanhVjp_sq {Ω : Type*} {mΩ : MeasurableSpace Ω} {μ : Measure Ω} [IsProbabilityMeasure μ]
    (X : Ω → ℝ) (hX : AEStronglyMeasurable X μ) : Integrable (fun ω => (tanhVjp 1 (X ω)) ^ 2) μ := by
  refine (integrable_const (1 : ℝ)).mono' ?_ (Filter.Eventually.of_forall fun ω => ?_)
  · simp only [tanhVjp_real]
    exact ((continuous_const.mul (continuous_const.sub
      (continuous_tanh.mul continuous_tanh))).comp_aestronglyMeasurable hX).pow 2
  · rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _), tanhVjp_one_sq]
    have h0 := sech_sq_nonneg (X ω)
    have h1 := sech_sq_le_one (X ω)
    nlinarith

/-- **tanh' lower bound, any law in L²**: exp(−2 E X²) ≤ E tanh'(X)² (pointwise sech⁴ ≥ exp(−2x²) and the tangent
    line of exp at −2 E X²). -/
theorem tanhVjp_sq_lower_moments {Ω : Type*} {mΩ : MeasurableSpace Ω} {μ : Measure Ω} [IsProbabilityMeasure μ]
    (X : Ω → ℝ) (hX : MemLp X 2 μ) :
    Real.exp (-(2 * ∫ ω, X ω ^ 2 ∂μ)) ≤ ∫ ω, (tanhVjp 1 (X ω)) ^ 2 ∂μ := by
  have i2 : Integrable (fun ω => X ω ^ 2) μ := hX.integrable_sq
  generalize hm : ∫ ω, X ω ^ 2 ∂μ = m
  have hlin : Integrable (fun ω => Real.exp (-(2 * m)) * (1 + 2 * m - 2 * X ω ^ 2)) μ :=
    (((integrable_const _).sub (i2.const_mul 2))).const_mul _
  have hval : ∫ ω, Real.exp (-(2 * m)) * (1 + 2 * m - 2 * X ω ^ 2) ∂μ = Real.exp (-(2 * m)) := by
    rw [integral_const_mul, integral_sub (integrable_const _) (i2.const_mul 2), integral_const_mul, hm]
    simp
  rw [← hval]
  refine integral_mono hlin (integrable_tanhVjp_sq X hX.aestronglyMeasurable) fun ω => ?_
  rw [tanhVjp_one_sq]
  refine le_trans ?_ (exp_neg_two_sq_le_sech_four (X ω))
  have := Real.add_one_le_exp (-(2 * X ω ^ 2) + 2 * m)
  have e : Real.exp (-(2 * X ω ^ 2)) = Real.exp (-(2 * m)) * Real.exp (-(2 * X ω ^ 2) + 2 * m) := by
    rw [← Real.exp_add]; ring_nf
  rw [e]
  have hp := Real.exp_pos (-(2 * m))
  nlinarith

/-- 1/√(1 + 4v) ≤ E tanh'(z)² ≤ (1 + 2v)/(1 + 3v) for z ~ N(0, v). -/
theorem gauss_tanhVjp_sq (v : NNReal) :
    1 / Real.sqrt (1 + 4 * v) ≤ ∫ z, (tanhVjp 1 z) ^ 2 ∂(gaussianReal 0 v) ∧
      ∫ z, (tanhVjp 1 z) ^ 2 ∂(gaussianReal 0 v) ≤ (1 + 2 * v) / (1 + 3 * v) := by
  have hm : AEStronglyMeasurable (fun z : ℝ => z) (gaussianReal 0 v) := aestronglyMeasurable_id
  have hI := integrable_tanhVjp_sq (μ := gaussianReal 0 v) (fun z => z) hm
  constructor
  · have he := integral_exp_neg_mul_sq v (c := 2) zero_le_two
    rw [show (1 : ℝ) + 2 * 2 * v = 1 + 4 * v by ring] at he
    rw [← he]
    have hexp : Integrable (fun z : ℝ => Real.exp (-(2 * z ^ 2))) (gaussianReal 0 v) := by
      refine (integrable_const (1 : ℝ)).mono' (by fun_prop) (Filter.Eventually.of_forall fun z => ?_)
      rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _), Real.exp_le_one_iff]
      nlinarith [sq_nonneg z]
    refine integral_mono hexp hI fun z => ?_
    rw [tanhVjp_one_sq]
    exact exp_neg_two_sq_le_sech_four z
  · have hlow := gauss_tanh_sq_lower v
    have hT : Integrable (fun z : ℝ => (tanhAct z) ^ 2) (gaussianReal 0 v) := by
      refine (integrable_const (1 : ℝ)).mono' (by simp only [tanhAct_real]; fun_prop)
        (Filter.Eventually.of_forall fun z => ?_)
      rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _), tanhAct_real]
      exact tanh_sq_le_one _
    have h1 : ∫ z, (tanhVjp 1 z) ^ 2 ∂(gaussianReal 0 v) ≤ ∫ z, (1 - (tanhAct z) ^ 2) ∂(gaussianReal 0 v) :=
      integral_mono hI ((integrable_const _).sub hT) fun z => by
        rw [tanhVjp_one_sq, tanhAct_real]; exact sech_four_le_sech_sq z
    rw [integral_sub (integrable_const _) hT] at h1
    simp only [integral_const, probReal_univ, smul_eq_mul, one_mul] at h1
    have hv : (0 : ℝ) ≤ v := v.2
    have e : (1 + 2 * (v : ℝ)) / (1 + 3 * v) = 1 - v / (1 + 3 * v) := by field_simp; ring
    rw [e]
    linarith

/-! ### SiLU -/

/-- v/4 ≤ E silu(z)² ≤ v/2 for z ~ N(0, v) (`sym_pair_sq`: silu(z)² + silu(−z)² = z²(σ² + (1 − σ)²) ∈ [z²/2, z²]). -/
theorem gauss_silu_sq (v : NNReal) :
    (v : ℝ) / 4 ≤ ∫ z, (silu z) ^ 2 ∂(gaussianReal 0 v) ∧ ∫ z, (silu z) ^ 2 ∂(gaussianReal 0 v) ≤ (v : ℝ) / 2 := by
  have h := gauss_of_sym (sym_pair_sq (show Measurable fun z : ℝ => silu z by simp only [silu_real]; fun_prop)
    silu_sq_add_ge silu_sq_add_le) v
  constructor <;> linarith [h.1, h.2]

/-- **SiLU lower bound, any law in L⁴**: for R > 0, (E X² − E X⁴/R²)/(1 + e^R)² ≤ E silu(X)²
    (|silu x| ≥ |x|/(1 + e^|x|) on |x| ≤ R; the minorant is negative for |x| > R). -/
theorem silu_sq_lower_moments {Ω : Type*} {mΩ : MeasurableSpace Ω} {μ : Measure Ω} [IsProbabilityMeasure μ]
    (X : Ω → ℝ) (hX : MemLp X 4 μ) {R : ℝ} (hR : 0 < R) :
    ((∫ ω, X ω ^ 2 ∂μ) - (∫ ω, X ω ^ 4 ∂μ) / R ^ 2) / (1 + Real.exp R) ^ 2 ≤ ∫ ω, (silu (X ω)) ^ 2 ∂μ := by
  have h2 : MemLp X 2 μ := hX.mono_exponent (by norm_num)
  have i2 : Integrable (fun ω => X ω ^ 2) μ := h2.integrable_sq
  have i4 : Integrable (fun ω => X ω ^ 4) μ := by
    have h4 : MemLp X ((4 : ℕ) : ENNReal) μ := by simpa using hX
    have hi := h4.integrable_norm_pow (by norm_num)
    refine hi.congr (Filter.Eventually.of_forall fun ω => ?_)
    simp only [Real.norm_eq_abs]
    rw [show (4 : ℕ) = 2 * 2 from rfl, pow_mul, sq_abs, ← pow_mul]
  have hS : Integrable (fun ω => (silu (X ω)) ^ 2) μ := by
    refine i2.mono' ?_ (Filter.Eventually.of_forall fun ω => ?_)
    · simp only [silu_real]
      exact ((continuous_id.mul continuous_sigmoid).comp_aestronglyMeasurable
        hX.aestronglyMeasurable).pow 2
    · rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
      exact silu_sq_le _
  set D := (1 + Real.exp R) ^ 2
  have hD : 0 < D := by positivity
  have hl : ∫ ω, (X ω ^ 2 - X ω ^ 4 / R ^ 2) / D ∂μ
      = ((∫ ω, X ω ^ 2 ∂μ) - (∫ ω, X ω ^ 4 ∂μ) / R ^ 2) / D := by
    rw [integral_div, integral_sub i2 (i4.div_const _), integral_div]
  rw [← hl]
  refine integral_mono ((i2.sub (i4.div_const _)).div_const _) hS fun ω => ?_
  set x := X ω
  rw [div_le_iff₀ hD]
  rcases le_or_gt |x| R with h | h
  · -- |silu x| ≥ |x| / (1 + e^|x|) ≥ |x| / (1 + e^R)
    have hsig : 1 / (1 + Real.exp R) ≤ Real.sigmoid x := by
      rw [Real.sigmoid_def, ← one_div]
      refine one_div_le_one_div_of_le (by positivity) ?_
      have : Real.exp (-x) ≤ Real.exp R := Real.exp_le_exp.mpr (by linarith [neg_le_abs x])
      linarith
    have hs0 : 0 ≤ 1 / (1 + Real.exp R) := by positivity
    have hsq : (1 / (1 + Real.exp R)) ^ 2 ≤ Real.sigmoid x ^ 2 := pow_le_pow_left₀ hs0 hsig 2
    have e1 : (silu x) ^ 2 * D = x ^ 2 * (Real.sigmoid x ^ 2 * D) := by rw [silu_real]; ring
    have e2 : (1 / (1 + Real.exp R)) ^ 2 * D = 1 := by simp only [D]; field_simp
    have hge : 1 ≤ Real.sigmoid x ^ 2 * D := by
      rw [← e2]; exact mul_le_mul_of_nonneg_right hsq hD.le
    rw [e1]
    have : x ^ 2 - x ^ 4 / R ^ 2 ≤ x ^ 2 := by
      have : 0 ≤ x ^ 4 / R ^ 2 := by positivity
      linarith
    nlinarith [sq_nonneg x]
  · have hx2 : R ^ 2 < x ^ 2 := by
      have := mul_self_lt_mul_self hR.le h
      rw [← sq_abs x]; nlinarith
    have : x ^ 2 - x ^ 4 / R ^ 2 ≤ 0 := by
      rw [show x ^ 4 / R ^ 2 = x ^ 2 * (x ^ 2 / R ^ 2) by ring]
      have : 1 ≤ x ^ 2 / R ^ 2 := by rw [le_div_iff₀ (by positivity)]; linarith
      nlinarith [sq_nonneg x]
    nlinarith [sq_nonneg (silu x)]

/-! ### SiLU' -/

lemma integrable_siluVjp_sq {Ω : Type*} {mΩ : MeasurableSpace Ω} {μ : Measure Ω} [IsProbabilityMeasure μ]
    (X : Ω → ℝ) (hX : AEStronglyMeasurable X μ) : Integrable (fun ω => (siluVjp 1 (X ω)) ^ 2) μ := by
  refine (integrable_const (9 / 4 : ℝ)).mono' ?_ (Filter.Eventually.of_forall fun ω => ?_)
  · simp only [siluVjp_one]
    exact ((continuous_sigmoid.mul (continuous_const.add (continuous_id.mul
      (continuous_const.sub continuous_sigmoid)))).comp_aestronglyMeasurable hX).pow 2
  · rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
    exact siluVjp_sq_le _

/-- 1/8 ≤ E silu'(z)² ≤ 9/4 for z ~ N(0, v) (silu'(z)² + silu'(−z)² ≥ 1/4; |silu'| ≤ 3/2). -/
theorem gauss_siluVjp_sq (v : NNReal) :
    1 / 8 ≤ ∫ z, (siluVjp 1 z) ^ 2 ∂(gaussianReal 0 v) ∧ ∫ z, (siluVjp 1 z) ^ 2 ∂(gaussianReal 0 v) ≤ 9 / 4 := by
  have hmeas : Measurable fun z : ℝ => (siluVjp 1 z) ^ 2 := by simp only [siluVjp_one]; fun_prop
  have hI := integrable_siluVjp_sq (μ := gaussianReal 0 v) (fun z => z) aestronglyMeasurable_id
  constructor
  · have hneg := integrable_siluVjp_sq (μ := gaussianReal 0 v) (fun z => -z) aestronglyMeasurable_id.neg
    have hs := integral_symmetrize v (fun z => (siluVjp 1 z) ^ 2) hmeas hI
    have : ∫ _z : ℝ, (1 / 4 : ℝ) ∂(gaussianReal 0 v)
        ≤ ∫ z, ((siluVjp 1 z) ^ 2 + (siluVjp 1 (-z)) ^ 2) ∂(gaussianReal 0 v) :=
      integral_mono (integrable_const _) (hI.add hneg) fun z => siluVjp_sq_add_ge z
    simp only [integral_const, probReal_univ, smul_eq_mul, one_mul] at this
    rw [hs]; linarith
  · have : ∫ z, (siluVjp 1 z) ^ 2 ∂(gaussianReal 0 v) ≤ ∫ _z : ℝ, (9 / 4 : ℝ) ∂(gaussianReal 0 v) :=
      integral_mono hI (integrable_const _) fun z => siluVjp_sq_le z
    simpa using this

/-! ### ReLU' -/

/-- E relu'(z)² = P(z > 0) = 1/2 for z ~ N(0, v), v ≠ 0 (symmetric, no atom at 0; torch's relu'(0) = 0). -/
theorem gauss_reluVjp_sq (v : NNReal) (hv : v ≠ 0) :
    ∫ z, (reluVjp 1 z) ^ 2 ∂(gaussianReal 0 v) = 1 / 2 := by
  have hmeas : Measurable fun z : ℝ => (reluVjp 1 z) ^ 2 := by
    have : (fun z : ℝ => (reluVjp 1 z) ^ 2) = Set.indicator (Set.Ioi 0) (fun _ => (1 : ℝ)) := by
      ext z; rw [reluVjp_one_sq]; simp [Set.indicator, Set.mem_Ioi]
    rw [this]; exact measurable_const.indicator measurableSet_Ioi
  have hI : Integrable (fun z : ℝ => (reluVjp 1 z) ^ 2) (gaussianReal 0 v) := by
    refine (integrable_const (1 : ℝ)).mono' hmeas.aestronglyMeasurable (Filter.Eventually.of_forall fun z => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _), reluVjp_one_sq]
    split_ifs <;> norm_num
  have hs := integral_symmetrize v (fun z => (reluVjp 1 z) ^ 2) hmeas hI
  have h0 : gaussianReal 0 v {0} = 0 := by
    have := nullSingletonClass_gaussianReal (μ := 0) hv
    exact measure_singleton 0
  have hae : ∀ᵐ z ∂(gaussianReal 0 v), (reluVjp 1 z) ^ 2 + (reluVjp 1 (-z)) ^ 2 = 1 := by
    filter_upwards [measure_eq_zero_iff_ae_notMem.mp h0] with z hz
    exact reluVjp_sq_add (by simpa using hz)
  rw [hs, integral_congr_ae hae]
  simp

/-! ### sigmoid and sigmoid' (through tanh at half the argument: z/2 ~ N(0, v/4)) -/

lemma coe_div_four (v : NNReal) : ((v / 4 : NNReal) : ℝ) = (v : ℝ) / 4 := by
  rw [NNReal.coe_div]; norm_num

/-- 1/4 + v/(4(4 + 3v)) ≤ E σ(z)² ≤ 1/2 − 1/(4√(1 + v/2)) for z ~ N(0, v). -/
theorem gauss_sigmoid_sq (v : NNReal) :
    1 / 4 + (v : ℝ) / (4 * (4 + 3 * v)) ≤ ∫ z, (sigmoid z) ^ 2 ∂(gaussianReal 0 v) ∧
      ∫ z, (sigmoid z) ^ 2 ∂(gaussianReal 0 v) ≤ 1 / 2 - 1 / (4 * Real.sqrt (1 + v / 2)) := by
  set μ := gaussianReal 0 v
  have hT : Integrable (fun z : ℝ => Real.tanh (z / 2)) μ :=
    (integrable_const (1 : ℝ)).mono' (by fun_prop) (Filter.Eventually.of_forall fun z => by
      rw [Real.norm_eq_abs]; exact (Real.abs_tanh_lt_one _).le)
  have hT2 : Integrable (fun z : ℝ => Real.tanh (z / 2) ^ 2) μ :=
    (integrable_const (1 : ℝ)).mono' (by fun_prop) (Filter.Eventually.of_forall fun z => by
      rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]; exact tanh_sq_le_one _)
  have hodd : ∫ z, Real.tanh (z / 2) ∂μ = 0 := by
    have := integral_comp_neg_gauss v (fun z => Real.tanh (z / 2)) (by fun_prop)
    simp only [neg_div, Real.tanh_neg, integral_neg] at this
    linarith
  have hhalf : ∫ z, Real.tanh (z / 2) ^ 2 ∂μ = ∫ z, (tanhAct z) ^ 2 ∂(gaussianReal 0 (v / 4)) := by
    have := integral_comp_half v (fun z => (tanhAct z) ^ 2) (by simp only [tanhAct_real]; fun_prop)
    simpa only [tanhAct_real] using this
  have heq : ∫ z, (sigmoid z) ^ 2 ∂μ = 1 / 4 + (∫ z, (tanhAct z) ^ 2 ∂(gaussianReal 0 (v / 4))) / 4 := by
    simp_rw [sigmoid_sq_eq]
    have h1 : Integrable (fun z : ℝ => 1 / 4 + Real.tanh (z / 2) / 2) μ := (integrable_const _).add (hT.div_const _)
    have h2 : Integrable (fun z : ℝ => Real.tanh (z / 2) ^ 2 / 4) μ := hT2.div_const _
    have h3 : Integrable (fun z : ℝ => Real.tanh (z / 2) / 2) μ := hT.div_const _
    rw [integral_add h1 h2, integral_add (integrable_const _) h3, integral_div, integral_div, hodd, ← hhalf]
    simp [integral_div]
  have hlo := gauss_tanh_sq_lower (v / 4)
  have hhi := gauss_tanh_sq_upper (v / 4)
  rw [coe_div_four] at hlo hhi
  have hv : (0 : ℝ) ≤ v := v.2
  rw [heq]
  constructor
  · have e : (v : ℝ) / (4 * (4 + 3 * v)) = (v / 4 / (1 + 3 * (v / 4))) / 4 := by field_simp
    rw [e]; linarith
  · have e : (1 : ℝ) + 2 * (v / 4) = 1 + v / 2 := by ring
    rw [e] at hhi
    have e2 : (1 : ℝ) / 2 - 1 / (4 * Real.sqrt (1 + v / 2)) = 1 / 4 + (1 - 1 / Real.sqrt (1 + v / 2)) / 4 := by
      have : 0 < Real.sqrt (1 + v / 2) := Real.sqrt_pos.mpr (by positivity)
      field_simp; ring
    rw [e2]; linarith

/-- 1/(16√(1 + v)) ≤ E σ'(z)² ≤ (2 + v)/(8(4 + 3v)) for z ~ N(0, v) (σ' = (1 − tanh²(z/2))/4). -/
theorem gauss_sigmoidVjp_sq (v : NNReal) :
    1 / (16 * Real.sqrt (1 + v)) ≤ ∫ z, (sigmoidVjp 1 z) ^ 2 ∂(gaussianReal 0 v) ∧
      ∫ z, (sigmoidVjp 1 z) ^ 2 ∂(gaussianReal 0 v) ≤ (2 + v) / (8 * (4 + 3 * v)) := by
  have heq : ∫ z, (sigmoidVjp 1 z) ^ 2 ∂(gaussianReal 0 v)
      = (∫ z, (tanhVjp 1 z) ^ 2 ∂(gaussianReal 0 (v / 4))) / 16 := by
    have := integral_comp_half v (fun z => (tanhVjp 1 z) ^ 2) (by simp only [tanhVjp_real]; fun_prop)
    simp only [tanhVjp_one_sq] at this
    simp_rw [sigmoidVjp_one_sq, tanhVjp_one_sq]
    rw [integral_div, this]
  obtain ⟨hlo, hhi⟩ := gauss_tanhVjp_sq (v / 4)
  rw [coe_div_four] at hlo hhi
  have hv : (0 : ℝ) ≤ v := v.2
  rw [heq]
  constructor
  · have e : (1 : ℝ) + 4 * (v / 4) = 1 + v := by ring
    rw [e] at hlo
    have : 1 / (16 * Real.sqrt (1 + v)) = (1 / Real.sqrt (1 + v)) / 16 := by
      have : 0 < Real.sqrt (1 + v) := Real.sqrt_pos.mpr (by positivity)
      field_simp
    rw [this]; linarith
  · have e : (2 + (v : ℝ)) / (8 * (4 + 3 * v)) = ((1 + 2 * (v / 4)) / (1 + 3 * (v / 4))) / 16 := by
      field_simp; ring
    rw [e]; linarith

/-- **sigmoid' lower bound, any law in L²**: exp(−E X²/2)/16 ≤ E σ'(X)² (σ' = sech²(x/2)/4, sech⁴ y ≥ exp(−2y²)). -/
theorem sigmoidVjp_sq_lower_moments {Ω : Type*} {mΩ : MeasurableSpace Ω} {μ : Measure Ω} [IsProbabilityMeasure μ]
    (X : Ω → ℝ) (hX : MemLp X 2 μ) :
    Real.exp (-((∫ ω, X ω ^ 2 ∂μ) / 2)) / 16 ≤ ∫ ω, (sigmoidVjp 1 (X ω)) ^ 2 ∂μ := by
  have hY : MemLp (fun ω => X ω / 2) 2 μ := by
    simpa [div_eq_mul_inv, mul_comm] using hX.const_mul (2⁻¹ : ℝ)
  have h := tanhVjp_sq_lower_moments (fun ω => X ω / 2) hY
  have e1 : ∫ ω, (X ω / 2) ^ 2 ∂μ = (∫ ω, X ω ^ 2 ∂μ) / 4 := by
    rw [← integral_div]; congr 1; ext ω; ring
  rw [e1] at h
  have e2 : ∫ ω, (sigmoidVjp 1 (X ω)) ^ 2 ∂μ = (∫ ω, (tanhVjp 1 (X ω / 2)) ^ 2 ∂μ) / 16 := by
    rw [← integral_div]; congr 1; ext ω; rw [sigmoidVjp_one_sq, tanhVjp_one_sq]
  rw [e2, show -((∫ ω, X ω ^ 2 ∂μ) / 2) = -(2 * ((∫ ω, X ω ^ 2 ∂μ) / 4)) by ring]
  linarith

end TensorEngine.ActLower
