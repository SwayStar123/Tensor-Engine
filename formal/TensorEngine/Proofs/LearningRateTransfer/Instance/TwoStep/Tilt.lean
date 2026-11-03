import TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep.Reduce

/-! The Gaussian tilt identities (P5e (41)) and the erf-mixture first row. For H₁ = m + jV + √v₀ E with (E, V)
standard, a quadratic in (E, V) against c e^{−A H₁²} integrates in closed form (`tilt`, via the rotation of
`Reduce` and a completed square); conditioning the row law on x then gives the mixture moments ϱ̃, S̃₁₁, τ̃, ε̃ of
d̃ = Σ c_j e^{−κ_j² x²} as one-dimensional integrals of `rhoInt`, `s11Int`, `tauInt`, `epsInt` (`rho_mix` …). -/

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance

open Window

attribute [local fun_prop] Instance.continuous_tanh continuous_H continuous_d continuous_Hplus

/-! ### The tilt coefficients -/

/-- D_A = 1 + 2Av. -/
def tiltD (A v : ℝ) : ℝ := 1 + 2 * A * v

/-- W = c D_A^{−1/2} e^{−Aμ²/D_A}. -/
def tiltW (c A μ v : ℝ) : ℝ := c / Real.sqrt (tiltD A v) * Real.exp (-(A * μ ^ 2 / tiltD A v))

/-- b = 2A/D_A. -/
def tiltB (A v : ℝ) : ℝ := 2 * A / tiltD A v

/-- ξ = −bμj. -/
def tiltXi (A μ j v : ℝ) : ℝ := -(tiltB A v * (μ * j))

/-- ζ = 1 − bj². -/
def tiltZeta (A j v : ℝ) : ℝ := 1 - tiltB A v * j ^ 2

/-- A quadratic p₀ + p₁V + p₂V² + p₃E + p₄EV in w = (E, V). -/
def quad (p₀ p₁ p₂ p₃ p₄ : ℝ) (w : ℝ × ℝ) : ℝ := p₀ + p₁ * w.2 + p₂ * w.2 ^ 2 + p₃ * w.1 + p₄ * (w.1 * w.2)

/-- The closed form (41) of E[quad · c e^{−AH₁²}], v = v₀ + j². -/
def tiltQuad (c A m j v₀ p₀ p₁ p₂ p₃ p₄ : ℝ) : ℝ :=
  tiltW c A m (v₀ + j ^ 2) * (p₀ + p₁ * tiltXi A m j (v₀ + j ^ 2) +
    p₂ * (tiltZeta A j (v₀ + j ^ 2) + tiltXi A m j (v₀ + j ^ 2) ^ 2) -
    p₃ * (Real.sqrt v₀ * tiltB A (v₀ + j ^ 2) * m) +
    p₄ * (Real.sqrt v₀ * j * (tiltB A (v₀ + j ^ 2) ^ 2 * m ^ 2 - tiltB A (v₀ + j ^ 2))))

lemma tiltW_one (c A μ v : ℝ) : tiltW c A μ v = c * tiltW 1 A μ v := by
  unfold tiltW
  ring

lemma tiltD_pos {A v : ℝ} (hA : 0 ≤ A) (hv : 0 ≤ v) : 0 < tiltD A v := by
  unfold tiltD
  positivity

/-! ### One dimension: a completed square -/

/-- E[a₀ + a₁X + a₂X²] = a₀ + a₁μ + a₂(μ² + v) for X ~ N(μ, v). -/
lemma integral_quad_gaussianReal (μ : ℝ) (v : NNReal) (a₀ a₁ a₂ : ℝ) :
    ∫ x, a₀ + a₁ * x + a₂ * x ^ 2 ∂gaussianReal μ v = a₀ + a₁ * μ + a₂ * (μ ^ 2 + v) := by
  have hm := memLp_id_gaussianReal (μ := μ) (v := v) 2
  have h1 : Integrable (fun x : ℝ => x) (gaussianReal μ v) := hm.integrable one_le_two
  have h2 : Integrable (fun x : ℝ => x ^ 2) (gaussianReal μ v) := hm.integrable_sq
  have hvar := variance_eq_sub hm
  rw [variance_id_gaussianReal] at hvar
  simp only [Pi.pow_apply, id_eq] at hvar
  rw [integral_add (f := fun x => a₀ + a₁ * x) ((integrable_const _).add (h1.const_mul _)) (h2.const_mul _),
    integral_add (integrable_const _) (h1.const_mul _), integral_const_mul, integral_const_mul, integral_const,
    integral_id_gaussianReal, probReal_univ, one_smul]
  have hi : ∫ x, x ∂gaussianReal μ v = μ := integral_id_gaussianReal
  rw [hi] at hvar
  rw [show ∫ x, x ^ 2 ∂gaussianReal μ v = μ ^ 2 + v by linarith]

/-- E[(a₀ + a₁z + a₂z²) e^{−A(m + σz)²}] = D^{−1/2} e^{−Am²/D} (a₀ + a₁μ′ + a₂(μ′² + 1/D)), D = 1 + 2Aσ²,
    μ′ = −2Amσ/D: the tilted law is N(μ′, 1/D). -/
lemma integral_quad_tilt {A : ℝ} (hA : 0 ≤ A) (m σ a₀ a₁ a₂ : ℝ) :
    ∫ z, (a₀ + a₁ * z + a₂ * z ^ 2) * Real.exp (-(A * (m + σ * z) ^ 2)) ∂γ =
      tiltW 1 A m (σ ^ 2) * (a₀ + a₁ * -(tiltB A (σ ^ 2) * (m * σ)) +
        a₂ * ((tiltB A (σ ^ 2) * (m * σ)) ^ 2 + 1 / tiltD A (σ ^ 2))) := by
  set D := tiltD A (σ ^ 2)
  have hD : 0 < D := tiltD_pos hA (sq_nonneg σ)
  set μ' := -(tiltB A (σ ^ 2) * (m * σ))
  let v' : NNReal := ⟨1 / D, by positivity⟩
  have hv'r : (v' : ℝ) = 1 / D := rfl
  have hv' : v' ≠ 0 := fun h => by
    have h0 := hv'r
    rw [h, NNReal.coe_zero] at h0
    linarith [one_div_pos.2 hD]
  have hq := integral_quad_gaussianReal μ' v' a₀ a₁ a₂
  have hpt : ∀ z, gaussianPDFReal 0 1 z • ((a₀ + a₁ * z + a₂ * z ^ 2) * Real.exp (-(A * (m + σ * z) ^ 2))) =
      tiltW 1 A m (σ ^ 2) * (gaussianPDFReal μ' v' z • (a₀ + a₁ * z + a₂ * z ^ 2)) := fun z => by
    have hs : Real.sqrt (2 * Real.pi * (v' : ℝ)) = Real.sqrt (2 * Real.pi) / Real.sqrt D := by
      rw [hv'r, ← div_eq_mul_one_div, Real.sqrt_div' _ hD.le]
    have hsD : 0 < Real.sqrt D := Real.sqrt_pos.2 hD
    have h2 : 0 < Real.sqrt (2 * Real.pi) := Real.sqrt_pos.2 (by positivity)
    rw [gaussianPDFReal, gaussianPDFReal, hs, smul_eq_mul, smul_eq_mul, tiltW, show tiltD A (σ ^ 2) = D from rfl]
    simp only [NNReal.coe_one, mul_one, sub_zero, hv'r]
    have he : Real.exp (-z ^ 2 / 2) * Real.exp (-(A * (m + σ * z) ^ 2)) =
        Real.exp (-(A * m ^ 2 / D)) * Real.exp (-(z - μ') ^ 2 / (2 * (1 / D))) := by
      rw [← Real.exp_add, ← Real.exp_add]
      congr 1
      simp only [μ', tiltB, D, tiltD]
      field_simp
      ring
    calc _ = (Real.sqrt (2 * Real.pi))⁻¹ * (a₀ + a₁ * z + a₂ * z ^ 2) *
          (Real.exp (-z ^ 2 / 2) * Real.exp (-(A * (m + σ * z) ^ 2))) := by ring
      _ = _ := by
        rw [he]
        field_simp
  rw [integral_gaussianReal_eq_integral_smul one_ne_zero]
  simp_rw [hpt]
  rw [integral_const_mul, ← integral_gaussianReal_eq_integral_smul hv', hq, hv'r]
  simp only [μ', neg_sq]

/-! ### Two dimensions: the rotation of `Reduce` -/

lemma abs_gauss_le {A : ℝ} (hA : 0 ≤ A) (c y : ℝ) : |c * Real.exp (-(A * y ^ 2))| ≤ |c| := by
  rw [abs_mul, abs_of_pos (Real.exp_pos _)]
  exact mul_le_of_le_one_right (abs_nonneg _) (Real.exp_le_one_iff.2 (by nlinarith [sq_nonneg y]))

lemma integrable_sq_gaussian : Integrable (fun z : ℝ => z ^ 2) γ := (memLp_id_gaussianReal 2).integrable_sq

/-- A quadratic times a bounded continuous function is γ-integrable. -/
lemma integrable_poly_mul {g : ℝ → ℝ} (hg : Continuous g) {B : ℝ} (hb : ∀ z, |g z| ≤ B) (a₀ a₁ a₂ : ℝ) :
    Integrable (fun z => (a₀ + a₁ * z + a₂ * z ^ 2) * g z) γ :=
  (((integrable_const a₀).add (integrable_id_gaussian.const_mul a₁)).add
    (integrable_sq_gaussian.const_mul a₂)).mul_bdd hg.aestronglyMeasurable
    (ae_of_all _ fun z => by simpa only [Real.norm_eq_abs] using hb z)

/-- **The Gaussian tilt (P5e (41))**: for (E, V) standard, H₁ = m + √v₀ E + jV and A ≥ 0,
    E[quad(E, V) · c e^{−AH₁²}] = `tiltQuad`. Rotating (z, r) ↦ (E, V) = (νz − tr, tz + νr) makes H₁ = m + σz,
    σ = √(v₀ + j²); r integrates out and z by the completed square. -/
theorem tilt {A : ℝ} (hA : 0 ≤ A) (m j : ℝ) {v₀ : ℝ} (hv : 0 < v₀) (c p₀ p₁ p₂ p₃ p₄ : ℝ) :
    ∫ w, quad p₀ p₁ p₂ p₃ p₄ w * (c * Real.exp (-(A * (m + Real.sqrt v₀ * w.1 + j * w.2) ^ 2))) ∂columnLaw =
      tiltQuad c A m j v₀ p₀ p₁ p₂ p₃ p₄ := by
  obtain ⟨σ, hσ, hσ2⟩ : ∃ σ : ℝ, 0 < σ ∧ σ ^ 2 = v₀ + j ^ 2 :=
    ⟨Real.sqrt (v₀ + j ^ 2), Real.sqrt_pos.2 (by positivity), Real.sq_sqrt (by positivity)⟩
  have he := Real.sq_sqrt hv.le
  obtain ⟨t, ht⟩ : ∃ t, t = j / σ := ⟨_, rfl⟩
  obtain ⟨ν, hν⟩ : ∃ ν, ν = Real.sqrt v₀ / σ := ⟨_, rfl⟩
  have hj : j = t * σ := by
    rw [ht]
    field_simp
  have hv0 : Real.sqrt v₀ = ν * σ := by
    rw [hν]
    field_simp
  have hu : t ^ 2 + ν ^ 2 = 1 := by
    rw [ht, hν, div_pow, div_pow, he, ← add_div, hσ2, add_comm, div_self (by positivity)]
  have hT := planeRot_measurePreserving hu
  let g : ℝ → ℝ := fun z => c * Real.exp (-(A * (m + σ * z) ^ 2))
  have hg : Continuous g := by fun_prop
  have hgb : ∀ z, |g z| ≤ |c| := fun z => abs_gauss_le hA c _
  have hF : Continuous fun w : ℝ × ℝ =>
      quad p₀ p₁ p₂ p₃ p₄ w * (c * Real.exp (-(A * (m + Real.sqrt v₀ * w.1 + j * w.2) ^ 2))) := by
    unfold quad
    fun_prop
  have hmap := integral_map (μ := columnLaw) hT.measurable.aemeasurable hF.aestronglyMeasurable
  rw [hT.map_eq] at hmap
  set b₁ := p₁ * t + p₃ * ν
  set b₂ := p₂ * t ^ 2 + p₄ * (ν * t)
  set q₂ := p₂ * ν ^ 2 - p₄ * (t * ν)
  let e₁ : ℝ → ℝ := fun z => (p₁ * ν - p₃ * t + (2 * p₂ * (t * ν) + p₄ * (ν ^ 2 - t ^ 2)) * z) * g z
  have hpt : ∀ w : ℝ × ℝ, quad p₀ p₁ p₂ p₃ p₄ (planeRot t ν w) *
      (c * Real.exp (-(A * (m + Real.sqrt v₀ * (planeRot t ν w).1 + j * (planeRot t ν w).2) ^ 2))) =
      (p₀ + b₁ * w.1 + b₂ * w.1 ^ 2) * g w.1 * 1 + e₁ w.1 * w.2 + q₂ * g w.1 * w.2 ^ 2 := fun w => by
    have hL : m + Real.sqrt v₀ * (planeRot t ν w).1 + j * (planeRot t ν w).2 = m + σ * w.1 := by
      rw [planeRot_apply, hv0, hj]
      linear_combination σ * w.1 * hu
    rw [hL]
    simp only [quad, planeRot_apply, e₁, g, b₁, b₂, q₂]
    ring
  have i₀ : Integrable (fun w : ℝ × ℝ => (p₀ + b₁ * w.1 + b₂ * w.1 ^ 2) * g w.1 * 1) columnLaw :=
    (integrable_poly_mul hg hgb p₀ b₁ b₂).mul_prod (integrable_const (μ := γ) (1 : ℝ))
  have i₁ : Integrable (fun w : ℝ × ℝ => e₁ w.1 * w.2) columnLaw :=
    (((integrable_const (p₁ * ν - p₃ * t)).add (integrable_id_gaussian.const_mul
      (2 * p₂ * (t * ν) + p₄ * (ν ^ 2 - t ^ 2)))).mul_bdd hg.aestronglyMeasurable
      (ae_of_all _ fun z => by simpa only [Real.norm_eq_abs] using hgb z)).mul_prod integrable_id_gaussian
  have i₂ : Integrable (fun w : ℝ × ℝ => q₂ * g w.1 * w.2 ^ 2) columnLaw :=
    ((integrable_bounded (μ := γ) hg.aestronglyMeasurable hgb).const_mul q₂).mul_prod integrable_sq_gaussian
  have hg₀ : ∫ z, (p₀ + b₁ * z + b₂ * z ^ 2) * g z ∂γ =
      c * (tiltW 1 A m (σ ^ 2) * (p₀ + b₁ * -(tiltB A (σ ^ 2) * (m * σ)) +
        b₂ * ((tiltB A (σ ^ 2) * (m * σ)) ^ 2 + 1 / tiltD A (σ ^ 2)))) := by
    rw [← integral_quad_tilt hA m σ p₀ b₁ b₂, ← integral_const_mul]
    exact integral_congr_ae (ae_of_all _ fun z => by
      simp only [g]
      ring)
  have hg₂ : ∫ z, q₂ * g z ∂γ = q₂ * c * (tiltW 1 A m (σ ^ 2) * (1 + 0 * -(tiltB A (σ ^ 2) * (m * σ)) +
      0 * ((tiltB A (σ ^ 2) * (m * σ)) ^ 2 + 1 / tiltD A (σ ^ 2)))) := by
    rw [← integral_quad_tilt hA m σ 1 0 0, ← integral_const_mul]
    exact integral_congr_ae (ae_of_all _ fun z => by
      simp only [g]
      ring)
  have k₀ : ∫ w : ℝ × ℝ, (p₀ + b₁ * w.1 + b₂ * w.1 ^ 2) * g w.1 * 1 ∂columnLaw =
      ∫ z, (p₀ + b₁ * z + b₂ * z ^ 2) * g z ∂γ :=
    (integral_prod_mul (μ := γ) (ν := γ) (fun z => (p₀ + b₁ * z + b₂ * z ^ 2) * g z) fun _ => (1 : ℝ)).trans
      (by simp)
  have k₁ : ∫ w : ℝ × ℝ, e₁ w.1 * w.2 ∂columnLaw = 0 :=
    (integral_prod_mul (μ := γ) (ν := γ) e₁ fun r => r).trans (by rw [integral_id_gaussianReal, mul_zero])
  have k₂ : ∫ w : ℝ × ℝ, q₂ * g w.1 * w.2 ^ 2 ∂columnLaw = ∫ z, q₂ * g z ∂γ :=
    (integral_prod_mul (μ := γ) (ν := γ) (fun z => q₂ * g z) fun r => r ^ 2).trans (by rw [gaussian_sq, mul_one])
  rw [hmap, integral_congr_ae (ae_of_all _ hpt),
    integral_add (f := fun w : ℝ × ℝ => (p₀ + b₁ * w.1 + b₂ * w.1 ^ 2) * g w.1 * 1 + e₁ w.1 * w.2)
      (i₀.add i₁) i₂, integral_add i₀ i₁, k₀, k₁, k₂, hg₀, hg₂]
  have hD1 : 1 / tiltD A (σ ^ 2) = 1 - tiltB A (σ ^ 2) * σ ^ 2 := by
    have := tiltD_pos hA (sq_nonneg σ)
    unfold tiltB
    field_simp
    unfold tiltD
    ring
  unfold tiltQuad tiltXi tiltZeta
  rw [← hσ2, tiltW_one c, hD1, hv0, hj]
  simp only [b₁, b₂, q₂]
  linear_combination c * tiltW 1 A m (σ ^ 2) * p₂ * hu

/-- The five tilt identities (41): E[c e^{−AH₁²}] = W, E[V ·] = Wξ, E[V² ·] = W(ζ + ξ²), E[E ·] = −W√v₀ bm,
    E[EV ·] = W√v₀ j(b²m² − b), at v = v₀ + j². -/
theorem tilt_identities {A : ℝ} (hA : 0 ≤ A) (m j : ℝ) {v₀ : ℝ} (hv : 0 < v₀) (c : ℝ) :
    let e := fun w : ℝ × ℝ => c * Real.exp (-(A * (m + Real.sqrt v₀ * w.1 + j * w.2) ^ 2))
    let v := v₀ + j ^ 2
    ∫ w, e w ∂columnLaw = tiltW c A m v ∧
      ∫ w, w.2 * e w ∂columnLaw = tiltW c A m v * tiltXi A m j v ∧
      ∫ w, w.2 ^ 2 * e w ∂columnLaw = tiltW c A m v * (tiltZeta A j v + tiltXi A m j v ^ 2) ∧
      ∫ w, w.1 * e w ∂columnLaw = -(tiltW c A m v * Real.sqrt v₀ * tiltB A v * m) ∧
      ∫ w, w.1 * w.2 * e w ∂columnLaw =
        tiltW c A m v * Real.sqrt v₀ * j * (tiltB A v ^ 2 * m ^ 2 - tiltB A v) := by
  intro e v
  have h (p₀ p₁ p₂ p₃ p₄ : ℝ) := tilt hA m j hv c p₀ p₁ p₂ p₃ p₄
  simp only [quad, tiltQuad] at h
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · simpa using h 1 0 0 0 0
  · simpa using h 0 1 0 0 0
  · simpa using h 0 0 1 0 0
  · convert h 0 0 0 1 0 using 1 <;> simp [e, v]
    ring
  · convert h 0 0 0 0 1 using 1 <;> simp [e, v]
    ring

/-! ### Conditioning the row law on x -/

/-- The first forward is H₁ = m + √v₀ E + jV with m = (C/q)H and j = J d(H). -/
lemma Hplus_eq (s : ℝ) (w : (ℝ × ℝ) × ℝ) :
    Hplus s w = C s / q * H w.1.1 + Real.sqrt (sigmaSq s) * w.1.2 + J s * d (H w.1.1) * w.2 := by
  simp only [Hplus, G, sigmaSq]
  ring

lemma abs_quad_le (p₀ p₁ p₂ p₃ p₄ : ℝ) (w : ℝ × ℝ) :
    |quad p₀ p₁ p₂ p₃ p₄ w| ≤ (|p₀| + |p₁| + |p₂| + |p₃| + |p₄|) * (1 + w.1 ^ 2 + w.2 ^ 2) := by
  set M := 1 + w.1 ^ 2 + w.2 ^ 2
  have hE : |w.1| ≤ M := by nlinarith [sq_abs w.1, abs_nonneg w.1, sq_nonneg (|w.1| - 1), sq_nonneg w.2]
  have hV : |w.2| ≤ M := by nlinarith [sq_abs w.2, abs_nonneg w.2, sq_nonneg (|w.2| - 1), sq_nonneg w.1]
  have hEV : |w.1 * w.2| ≤ M := by
    rw [abs_mul]
    nlinarith [sq_abs w.1, sq_abs w.2, sq_nonneg (|w.1| - |w.2|)]
  have hV2 : |w.2 ^ 2| ≤ M := by
    rw [abs_of_nonneg (sq_nonneg _)]
    nlinarith [sq_nonneg w.1]
  have h1 : (1 : ℝ) ≤ M := by nlinarith [sq_nonneg w.1, sq_nonneg w.2]
  have t (p x : ℝ) (hx : |x| ≤ M) : |p * x| ≤ |p| * M := by
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_left hx (abs_nonneg p)
  have t₀ : |p₀| ≤ |p₀| * M := le_mul_of_one_le_right (abs_nonneg _) h1
  unfold quad
  have := abs_add_le (p₀ + p₁ * w.2 + p₂ * w.2 ^ 2 + p₃ * w.1) (p₄ * (w.1 * w.2))
  have := abs_add_le (p₀ + p₁ * w.2 + p₂ * w.2 ^ 2) (p₃ * w.1)
  have := abs_add_le (p₀ + p₁ * w.2) (p₂ * w.2 ^ 2)
  have := abs_add_le p₀ (p₁ * w.2)
  nlinarith [t p₁ _ hV, t p₂ _ hV2, t p₃ _ hE, t p₄ _ hEV]

lemma integrable_env2 : Integrable (fun w : ℝ × ℝ => 1 + w.1 ^ 2 + w.2 ^ 2) columnLaw :=
  ((integrable_const 1).add (integrable_sq_gaussian.comp_fst γ)).add (integrable_sq_gaussian.comp_snd γ)

lemma continuous_quad (p₀ p₁ p₂ p₃ p₄ : ℝ) : Continuous (quad p₀ p₁ p₂ p₃ p₄) := by
  unfold quad
  fun_prop

lemma integrable_quad (p₀ p₁ p₂ p₃ p₄ : ℝ) : Integrable (quad p₀ p₁ p₂ p₃ p₄) columnLaw :=
  (integrable_env2.const_mul _).mono' (continuous_quad p₀ p₁ p₂ p₃ p₄).aestronglyMeasurable
    (ae_of_all _ fun w => by simpa only [Real.norm_eq_abs] using abs_quad_le p₀ p₁ p₂ p₃ p₄ w)

lemma abs_gauss_sum_le {ι : Type*} [Fintype ι] (c A : ι → ℝ) (hA : ∀ k, 0 ≤ A k) (y : ℝ) :
    |∑ k, c k * Real.exp (-(A k * y ^ 2))| ≤ ∑ k, |c k| :=
  (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun k _ => abs_gauss_le (hA k) _ _)

/-- Conditioning on x and (41): a row-law moment of a quadratic in (E, V) with coefficients of linear growth in x,
    against a Gaussian sum Σ_k c_k e^{−A_k H₁²}, is the x-integral of the closed forms. -/
theorem row_moment {ι : Type*} [Fintype ι] {s : ℝ} (hs : s ≠ 0) (c A : ι → ℝ) (hA : ∀ k, 0 ≤ A k)
    {p₀ p₁ p₂ p₃ p₄ : ℝ → ℝ} (h₀ : Continuous p₀) (h₁ : Continuous p₁) (h₂ : Continuous p₂)
    (h₃ : Continuous p₃) (h₄ : Continuous p₄) {K : ℝ}
    (hK : ∀ x, |p₀ x| + |p₁ x| + |p₂ x| + |p₃ x| + |p₄ x| ≤ K * (1 + |x|)) :
    ∫ w, quad (p₀ w.1.1) (p₁ w.1.1) (p₂ w.1.1) (p₃ w.1.1) (p₄ w.1.1) (w.1.2, w.2) *
        ∑ k, c k * Real.exp (-(A k * Hplus s w ^ 2)) ∂rowLaw =
      ∫ x, ∑ k, tiltQuad (c k) (A k) (C s / q * H x) (J s * d (H x)) (sigmaSq s)
        (p₀ x) (p₁ x) (p₂ x) (p₃ x) (p₄ x) ∂γ := by
  have hv := residual_variance_pos hs
  let Φ : ℝ × (ℝ × ℝ) → ℝ := fun y => quad (p₀ y.1) (p₁ y.1) (p₂ y.1) (p₃ y.1) (p₄ y.1) y.2 *
    ∑ k, c k * Real.exp (-(A k * (C s / q * H y.1 + Real.sqrt (sigmaSq s) * y.2.1 + J s * d (H y.1) * y.2.2) ^ 2))
  have hK0 : 0 ≤ K := by
    have := hK 0
    simp only [abs_zero, add_zero, mul_one] at this
    linarith [abs_nonneg (p₀ 0), abs_nonneg (p₁ 0), abs_nonneg (p₂ 0), abs_nonneg (p₃ 0), abs_nonneg (p₄ 0)]
  have hΦ : Integrable Φ (γ.prod columnLaw) := by
    have henv : Integrable (fun y : ℝ × (ℝ × ℝ) => (1 + |y.1|) * (1 + y.2.1 ^ 2 + y.2.2 ^ 2)) (γ.prod columnLaw) :=
      ((integrable_const (1 : ℝ)).add integrable_id_gaussian.abs).mul_prod integrable_env2
    have hc : Continuous Φ := by
      unfold Φ quad
      fun_prop
    refine (henv.const_mul ((∑ k, |c k|) * K)).mono' hc.aestronglyMeasurable (ae_of_all _ fun y => ?_)
    rw [Real.norm_eq_abs, abs_mul]
    have hq := (abs_quad_le (p₀ y.1) (p₁ y.1) (p₂ y.1) (p₃ y.1) (p₄ y.1) y.2).trans
      (mul_le_mul_of_nonneg_right (hK y.1) (by positivity))
    have hsum := abs_gauss_sum_le c A hA (C s / q * H y.1 + Real.sqrt (sigmaSq s) * y.2.1 + J s * d (H y.1) * y.2.2)
    calc _ ≤ K * (1 + |y.1|) * (1 + y.2.1 ^ 2 + y.2.2 ^ 2) * ∑ k, |c k| :=
          mul_le_mul hq hsum (abs_nonneg _) (by positivity)
      _ = _ := by ring
  have hrow : ∫ w, quad (p₀ w.1.1) (p₁ w.1.1) (p₂ w.1.1) (p₃ w.1.1) (p₄ w.1.1) (w.1.2, w.2) *
      ∑ k, c k * Real.exp (-(A k * Hplus s w ^ 2)) ∂rowLaw = ∫ y, Φ y ∂(γ.prod columnLaw) := by
    rw [← (measurePreserving_prodAssoc γ γ γ).integral_comp' Φ]
    exact integral_congr_ae (ae_of_all _ fun w => by
      simp only [Φ, Hplus_eq]
      rfl)
  rw [hrow, integral_prod Φ hΦ]
  refine integral_congr_ae (ae_of_all _ fun x => ?_)
  simp only [Φ, Finset.mul_sum]
  rw [integral_finsetSum _ fun k _ => (integrable_quad _ _ _ _ _).mul_bdd
    (Continuous.aestronglyMeasurable (by fun_prop))
    (ae_of_all _ fun w => by simpa only [Real.norm_eq_abs] using abs_gauss_le (hA k) (c k) _)]
  exact Finset.sum_congr rfl fun k _ => tilt (hA k) _ _ hv _ _ _ _ _ _

/-! ### The erf-mixture first row (`rowProg`, params s, p = q, c = C, qq = Q, dd = D) -/

/-- c_j = 2w_jκ_j/√π, so d̃ = Σ c_j e^{−κ_j²x²}. -/
def mixC (j : Fin 3) : ℝ := 2 * (mixW j : ℝ) * mixK j / Real.sqrt Real.pi

/-- The coefficient c_i c_k = 4w_iw_kκ_iκ_k/π of d̃² = Σ_{i,k} c_i c_k e^{−(κ_i² + κ_k²)x²}. -/
def mixC2 (i k : Fin 3) : ℝ := 4 * (mixW i : ℝ) * mixW k * mixK i * mixK k / Real.pi

/-- v₀ = Q − C²/q at raw parameters. -/
def rawV0 (p c qq : ℝ) : ℝ := qq - c ^ 2 / p

/-- The mean μ = (c/p)h of the first forward given x, h = √p x. -/
def rowMu (p c x : ℝ) : ℝ := c / p * (Real.sqrt p * x)

/-- Its readout slope j = s(c + dd) d(h). -/
def rowJ (s p c dd x : ℝ) : ℝ := s * (c + dd) * d (Real.sqrt p * x)

/-- Its variance v = v₀ + j². -/
def rowV (s p c qq dd x : ℝ) : ℝ := rawV0 p c qq + rowJ s p c dd x ^ 2

/-- a = s tanh h. -/
def rowA (s p x : ℝ) : ℝ := s * Real.tanh (Real.sqrt p * x)

/-- The integrand of ϱ̃ = E[V d(H) a₁ d̃(H₁)]: d(h) Σ_j W_j(ζ_j + ξ_j² + aξ_j). -/
def rhoInt (s p c qq dd x : ℝ) : ℝ :=
  d (Real.sqrt p * x) * ∑ j, tiltW (mixC j) ((mixK j : ℝ) ^ 2) (rowMu p c x) (rowV s p c qq dd x) *
    (tiltZeta ((mixK j : ℝ) ^ 2) (rowJ s p c dd x) (rowV s p c qq dd x) +
      tiltXi ((mixK j : ℝ) ^ 2) (rowMu p c x) (rowJ s p c dd x) (rowV s p c qq dd x) ^ 2 +
      rowA s p x * tiltXi ((mixK j : ℝ) ^ 2) (rowMu p c x) (rowJ s p c dd x) (rowV s p c qq dd x))

/-- The integrand of S̃₁₁ = E[a₁² d̃(H₁)²]: Σ_{i,k} W_{ik}(ζ_{ik} + (ξ_{ik} + a)²), A = κ_i² + κ_k². -/
def s11Int (s p c qq dd x : ℝ) : ℝ :=
  ∑ i, ∑ k, tiltW (mixC2 i k) ((mixK i : ℝ) ^ 2 + (mixK k : ℝ) ^ 2) (rowMu p c x) (rowV s p c qq dd x) *
    (tiltZeta ((mixK i : ℝ) ^ 2 + (mixK k : ℝ) ^ 2) (rowJ s p c dd x) (rowV s p c qq dd x) +
      (tiltXi ((mixK i : ℝ) ^ 2 + (mixK k : ℝ) ^ 2) (rowMu p c x) (rowJ s p c dd x) (rowV s p c qq dd x) +
        rowA s p x) ^ 2)

/-- The integrand of τ̃ = E[H a₁ d̃(H₁)]: h Σ_j W_j(ξ_j + a). -/
def tauInt (s p c qq dd x : ℝ) : ℝ :=
  Real.sqrt p * x * ∑ j, tiltW (mixC j) ((mixK j : ℝ) ^ 2) (rowMu p c x) (rowV s p c qq dd x) *
    (tiltXi ((mixK j : ℝ) ^ 2) (rowMu p c x) (rowJ s p c dd x) (rowV s p c qq dd x) + rowA s p x)

/-- The integrand of ε̃ = E[E a₁ d̃(H₁)]: √v₀ Σ_j W_j(j(b_j²μ² − b_j) − a b_j μ). -/
def epsInt (s p c qq dd x : ℝ) : ℝ :=
  Real.sqrt (rawV0 p c qq) * ∑ j, tiltW (mixC j) ((mixK j : ℝ) ^ 2) (rowMu p c x) (rowV s p c qq dd x) *
    (rowJ s p c dd x * (tiltB ((mixK j : ℝ) ^ 2) (rowV s p c qq dd x) ^ 2 * rowMu p c x ^ 2 -
      tiltB ((mixK j : ℝ) ^ 2) (rowV s p c qq dd x)) -
      rowA s p x * tiltB ((mixK j : ℝ) ^ 2) (rowV s p c qq dd x) * rowMu p c x)

lemma dT_eq (y : ℝ) : dT y = ∑ j, mixC j * Real.exp (-((mixK j : ℝ) ^ 2 * y ^ 2)) := rfl

lemma dT_sq (y : ℝ) :
    dT y ^ 2 =
      ∑ ik : Fin 3 × Fin 3, mixC2 ik.1 ik.2 * Real.exp (-(((mixK ik.1 : ℝ) ^ 2 + (mixK ik.2 : ℝ) ^ 2) * y ^ 2)) := by
  rw [dT_eq, sq, Finset.sum_mul_sum, ← Finset.sum_product']
  refine Finset.sum_congr rfl fun ik _ => ?_
  have hπ0 := Real.sqrt_pos.2 Real.pi_pos
  rw [mul_mul_mul_comm, ← Real.exp_add, mixC, mixC, mixC2]
  field_simp
  rw [Real.sq_sqrt Real.pi_pos.le]
  ring_nf

lemma abs_H_le (x : ℝ) : |H x| ≤ |x| := by
  rw [H, abs_mul, abs_of_nonneg (Real.sqrt_nonneg _)]
  exact mul_le_of_le_one_left (abs_nonneg _) (Real.sqrt_le_one.2 (moment_bounds measurable_id).2)

lemma abs_d_mul_le (a : ℝ) {B : ℝ} (h : |a| ≤ B) (y : ℝ) : |d y * a| ≤ B := by
  rw [abs_mul]
  exact (mul_le_of_le_one_left (abs_nonneg _) (abs_d_le y)).trans h

lemma abs_rowA_le (s x : ℝ) : |s * Real.tanh (H x)| ≤ |s| := by
  rw [abs_mul]
  exact mul_le_of_le_one_right (abs_nonneg _) (abs_tanh_le_one _)

lemma le_lin {a K : ℝ} (x : ℝ) (h : a ≤ K) (hK : 0 ≤ K) : a ≤ K * (1 + |x|) :=
  h.trans (le_mul_of_one_le_right hK (by linarith [abs_nonneg x]))

/-- The true row moments condition the same way: every first-row integrand is a quadratic in (E, V) with
    coefficients in h = H x, a = s tanh h, d(h), times a Gaussian sum in H₁. -/
lemma row_close {ι : Type*} [Fintype ι] (s x : ℝ) (c A : ι → ℝ) (p₀ p₁ p₂ p₃ p₄ : ℝ) :
    ∑ j, tiltQuad (c j) (A j) (C s / q * H x) (J s * d (H x)) (sigmaSq s) p₀ p₁ p₂ p₃ p₄ =
      ∑ j, tiltW (c j) (A j) (rowMu q (C s) x) (rowV s q (C s) (Q s) (D s) x) *
        (p₀ + p₁ * tiltXi (A j) (rowMu q (C s) x) (rowJ s q (C s) (D s) x) (rowV s q (C s) (Q s) (D s) x) +
          p₂ * (tiltZeta (A j) (rowJ s q (C s) (D s) x) (rowV s q (C s) (Q s) (D s) x) +
            tiltXi (A j) (rowMu q (C s) x) (rowJ s q (C s) (D s) x) (rowV s q (C s) (Q s) (D s) x) ^ 2) -
          p₃ * (Real.sqrt (rawV0 q (C s) (Q s)) * tiltB (A j) (rowV s q (C s) (Q s) (D s) x) * rowMu q (C s) x) +
          p₄ * (Real.sqrt (rawV0 q (C s) (Q s)) * rowJ s q (C s) (D s) x *
            (tiltB (A j) (rowV s q (C s) (Q s) (D s) x) ^ 2 * rowMu q (C s) x ^ 2 -
              tiltB (A j) (rowV s q (C s) (Q s) (D s) x)))) := rfl

/-- ϱ̃ (P5e (42)): the mixture moment E[V d(H) a₁ d̃(H₁)] is ∫ rhoInt. -/
theorem rho_mix {s : ℝ} (hs : s ≠ 0) :
    ∫ x, rhoInt s q (C s) (Q s) (D s) x ∂γ = ∫ w, w.2 * d (H w.1.1) * a1 s w * dT (Hplus s w) ∂rowLaw := by
  have h := row_moment hs mixC (fun j => (mixK j : ℝ) ^ 2) (fun j => sq_nonneg _) (p₀ := fun _ => 0)
    (p₁ := fun x => d (H x) * (s * Real.tanh (H x))) (p₂ := fun x => d (H x)) (p₃ := fun _ => 0)
    (p₄ := fun _ => 0) (by fun_prop) (by fun_prop) (by fun_prop) (by fun_prop) (by fun_prop) (K := |s| + 1)
    fun x => le_lin x (by
      have := abs_d_mul_le _ (abs_rowA_le s x) (H x)
      simp only [abs_zero, add_zero]
      linarith [abs_d_le (H x)]) (by positivity)
  rw [integral_congr_ae (ae_of_all _ fun w => show w.2 * d (H w.1.1) * a1 s w * dT (Hplus s w) =
      quad 0 (d (H w.1.1) * (s * Real.tanh (H w.1.1))) (d (H w.1.1)) 0 0 (w.1.2, w.2) *
        ∑ j, mixC j * Real.exp (-((mixK j : ℝ) ^ 2 * Hplus s w ^ 2)) by
      rw [← dT_eq, quad, a1]
      ring), h]
  refine integral_congr_ae (ae_of_all _ fun x => ?_)
  dsimp only
  rw [row_close]
  simp only [rhoInt, Finset.mul_sum, rowA, H]
  exact Finset.sum_congr rfl fun j _ => by ring

/-- S̃₁₁: the mixture moment E[a₁² d̃(H₁)²] is ∫ s11Int. -/
theorem s11_mix {s : ℝ} (hs : s ≠ 0) :
    ∫ x, s11Int s q (C s) (Q s) (D s) x ∂γ = ∫ w, a1 s w ^ 2 * dT (Hplus s w) ^ 2 ∂rowLaw := by
  have h := row_moment hs (fun ik : Fin 3 × Fin 3 => mixC2 ik.1 ik.2)
    (fun ik => (mixK ik.1 : ℝ) ^ 2 + (mixK ik.2 : ℝ) ^ 2) (fun ik => by positivity)
    (p₀ := fun x => (s * Real.tanh (H x)) ^ 2) (p₁ := fun x => 2 * (s * Real.tanh (H x))) (p₂ := fun _ => 1)
    (p₃ := fun _ => 0) (p₄ := fun _ => 0) (by fun_prop) (by fun_prop) (by fun_prop) (by fun_prop) (by fun_prop)
    (K := (|s| + 1) ^ 2) fun x => le_lin x (by
      have ha := abs_rowA_le s x
      have h2 : |2 * (s * Real.tanh (H x))| ≤ 2 * |s| := by
        rw [abs_mul, abs_two]
        linarith
      have hsq : |(s * Real.tanh (H x)) ^ 2| ≤ |s| ^ 2 := by
        rw [abs_pow]
        exact pow_le_pow_left₀ (abs_nonneg _) ha 2
      simp only [abs_zero, abs_one, add_zero]
      nlinarith) (by positivity)
  rw [integral_congr_ae (ae_of_all _ fun w => show a1 s w ^ 2 * dT (Hplus s w) ^ 2 =
      quad ((s * Real.tanh (H w.1.1)) ^ 2) (2 * (s * Real.tanh (H w.1.1))) 1 0 0 (w.1.2, w.2) *
        ∑ ik : Fin 3 × Fin 3, mixC2 ik.1 ik.2 *
          Real.exp (-(((mixK ik.1 : ℝ) ^ 2 + (mixK ik.2 : ℝ) ^ 2) * Hplus s w ^ 2)) by
      rw [← dT_sq, quad, a1]
      ring), h]
  refine integral_congr_ae (ae_of_all _ fun x => ?_)
  dsimp only
  rw [row_close]
  simp only [s11Int, rowA, H]
  rw [← Fintype.sum_prod_type']
  exact Finset.sum_congr rfl fun ik _ => by ring

/-- τ̃: the mixture moment E[H a₁ d̃(H₁)] is ∫ tauInt. -/
theorem tau_mix {s : ℝ} (hs : s ≠ 0) :
    ∫ x, tauInt s q (C s) (Q s) (D s) x ∂γ = ∫ w, H w.1.1 * a1 s w * dT (Hplus s w) ∂rowLaw := by
  have h := row_moment hs mixC (fun j => (mixK j : ℝ) ^ 2) (fun j => sq_nonneg _)
    (p₀ := fun x => H x * (s * Real.tanh (H x))) (p₁ := fun x => H x) (p₂ := fun _ => 0) (p₃ := fun _ => 0)
    (p₄ := fun _ => 0) (by fun_prop) (by fun_prop) (by fun_prop) (by fun_prop) (by fun_prop) (K := |s| + 1)
    fun x => by
      have ha := abs_rowA_le s x
      have hH := abs_H_le x
      rw [abs_mul]
      simp only [abs_zero, add_zero]
      nlinarith [abs_nonneg (H x), abs_nonneg x, abs_nonneg (s * Real.tanh (H x))]
  rw [integral_congr_ae (ae_of_all _ fun w => show H w.1.1 * a1 s w * dT (Hplus s w) =
      quad (H w.1.1 * (s * Real.tanh (H w.1.1))) (H w.1.1) 0 0 0 (w.1.2, w.2) *
        ∑ j, mixC j * Real.exp (-((mixK j : ℝ) ^ 2 * Hplus s w ^ 2)) by
      rw [← dT_eq, quad, a1]
      ring), h]
  refine integral_congr_ae (ae_of_all _ fun x => ?_)
  dsimp only
  rw [row_close]
  simp only [tauInt, Finset.mul_sum, rowA, H]
  exact Finset.sum_congr rfl fun j _ => by ring

/-- ε̃: the mixture moment E[E a₁ d̃(H₁)] is ∫ epsInt. -/
theorem eps_mix {s : ℝ} (hs : s ≠ 0) :
    ∫ x, epsInt s q (C s) (Q s) (D s) x ∂γ = ∫ w, w.1.2 * a1 s w * dT (Hplus s w) ∂rowLaw := by
  have h := row_moment hs mixC (fun j => (mixK j : ℝ) ^ 2) (fun j => sq_nonneg _) (p₀ := fun _ => 0)
    (p₁ := fun _ => 0) (p₂ := fun _ => 0) (p₃ := fun x => s * Real.tanh (H x)) (p₄ := fun _ => 1)
    (by fun_prop) (by fun_prop) (by fun_prop) (by fun_prop) (by fun_prop) (K := |s| + 1)
    fun x => le_lin x (by
      simp only [abs_zero, abs_one, zero_add]
      linarith [abs_rowA_le s x]) (by positivity)
  rw [integral_congr_ae (ae_of_all _ fun w => show w.1.2 * a1 s w * dT (Hplus s w) =
      quad 0 0 0 (s * Real.tanh (H w.1.1)) 1 (w.1.2, w.2) *
        ∑ j, mixC j * Real.exp (-((mixK j : ℝ) ^ 2 * Hplus s w ^ 2)) by
      rw [← dT_eq, quad, a1]
      ring), h]
  refine integral_congr_ae (ae_of_all _ fun x => ?_)
  dsimp only
  rw [row_close]
  simp only [epsInt, Finset.mul_sum, rowA, H]
  exact Finset.sum_congr rfl fun j _ => by ring

#print axioms tilt
#print axioms tilt_identities
#print axioms row_moment
#print axioms rho_mix
#print axioms s11_mix
#print axioms tau_mix
#print axioms eps_mix

end TensorEngine.LearningRateTransfer.Instance
