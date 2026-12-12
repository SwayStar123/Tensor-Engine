/- Gaussian integration by parts (Stein's lemma) and Yang's Ż formula for the NETSOR⊤ limit.

   * `stein_gaussianReal`: E[Z f(Z)] = v E[f'(Z)] for Z ~ N(0, v) and f differentiable with f, f' polynomially
     bounded (integration by parts against the density; v = 0 is the Dirac case).
   * `stein_stdPi`: E[ξ_j f(ξ)] = E[∂_j f(ξ)] for ξ ~ N(0, I_k) (`stdPi`), f differentiable (Fréchet) with f
     and ∂_j f polynomially bounded (Fubini over coordinate j + the univariate identity).
   * `zdot_stein`: in the limit of a NETSOR⊤ program of class `FwdThenBwd` (each matrix used at most once
     forward, then at most once transposed: so ξ_s = Ẑ_s / a*_s is an independent standard coordinate and ∂/∂ξ_s
     with the other coordinates fixed is Yang's ∂/∂Ẑ_s; Yang's general formula sums over several correlated
     forward uses of one matrix, a weight at several positions or batch items, which is not covered here), the Ż
     coefficient of a transposed
     use t of the matrix used forward at s is b*_t = E[∂F_t/∂ξ_s] / a*_s = E[∂x̃^t/∂Ẑ_s], where
     F_t(ξ) = x̃^t(Z(ξ)) is the backward input as a function of the standard Gaussian coordinates and
     Ẑ_s = Z_s = a*_s ξ_s is the forward output (Yang's formula; φ differentiable and pseudo-Lipschitz).
     Corollaries: b*_t = 0 iff that expected derivative vanishes (`zdot_eq_zero_iff`); b*_t = 0 if x̃^t does
     not depend on ξ_s (`zdot_eq_zero_of_indep`); b*_t = σ_t when x̃^t = σ_t Z_s (`zdot_of_input_eq_out`:
     backprop of the loss ½‖h‖² through the output layer, the stage-3 test case). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Kernel
import TensorEngine.Proofs.Programs.Transpose.AlgebraT
import TensorEngine.Proofs.Programs.Transpose.Limit

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs

open Limits (PseudoLipschitz)

/-! ### Univariate Stein identity -/

lemma hasDerivAt_gaussianPDFReal {v : NNReal} (x : ℝ) :
    HasDerivAt (gaussianPDFReal 0 v) (-(x / v) * gaussianPDFReal 0 v x) x := by
  have h1 : HasDerivAt (fun y : ℝ => -y ^ 2 / (2 * (v : ℝ))) (-(2 * x) / (2 * (v : ℝ))) x := by
    have := ((hasDerivAt_pow 2 x).neg).div_const (2 * (v : ℝ))
    convert this using 1
    push_cast
    ring
  have h2 := h1.exp.const_mul (Real.sqrt (2 * Real.pi * v))⁻¹
  have heq : gaussianPDFReal 0 v = fun y => (Real.sqrt (2 * Real.pi * v))⁻¹
      * Real.exp (-y ^ 2 / (2 * (v : ℝ))) := by
    funext y
    simp [gaussianPDFReal]
  rw [heq]
  convert h2 using 1
  by_cases hv : (v : ℝ) = 0
  · simp [hv]
  · field_simp

/-- A measurable function with polynomial growth times the Gaussian density is Lebesgue integrable. -/
lemma integrable_pdf_mul {v : NNReal} (hv : v ≠ 0) {g : ℝ → ℝ} (hg : Measurable g) {C : ℝ} {q : ℕ}
    (hgb : ∀ x, |g x| ≤ C * (1 + |x|) ^ q) :
    Integrable (fun x => gaussianPDFReal 0 v x * g x) := by
  have hint : Integrable g (gaussianReal 0 v) :=
    Integrable.mono' ((Limits.integrable_one_add_abs_pow q v).const_mul C) hg.aestronglyMeasurable
      (Eventually.of_forall fun x => by rw [Real.norm_eq_abs]; exact hgb x)
  rw [gaussianReal_of_var_ne_zero 0 hv,
    integrable_withDensity_iff_integrable_smul' (measurable_gaussianPDF 0 v)
      (Eventually.of_forall fun _ => gaussianPDF_lt_top)] at hint
  simpa [toReal_gaussianPDF, smul_eq_mul] using hint

lemma growth_const_nonneg' {f : ℝ → ℝ} {C : ℝ} {q : ℕ} (hf : ∀ x, |f x| ≤ C * (1 + |x|) ^ q) : 0 ≤ C := by
  have h := (abs_nonneg _).trans (hf 0)
  have hpos : 0 < (1 + |(0 : ℝ)|) ^ q := by positivity
  exact nonneg_of_mul_nonneg_left h hpos

/-- **Stein's lemma (Gaussian integration by parts).** For Z ~ N(0, v) and f differentiable with derivative f',
    f and f' polynomially bounded: E[Z f(Z)] = v E[f'(Z)]. -/
theorem stein_gaussianReal (v : NNReal) {f f' : ℝ → ℝ} (hf : ∀ x, HasDerivAt f (f' x) x) {C : ℝ} {q : ℕ}
    (hfb : ∀ x, |f x| ≤ C * (1 + |x|) ^ q) (hf'b : ∀ x, |f' x| ≤ C * (1 + |x|) ^ q) :
    ∫ x, x * f x ∂(gaussianReal 0 v) = v * ∫ x, f' x ∂(gaussianReal 0 v) := by
  by_cases hv : v = 0
  · subst hv
    simp
  have hv' : (v : ℝ) ≠ 0 := by exact_mod_cast hv
  have hC := growth_const_nonneg' hfb
  have hfc : Continuous f := continuous_iff_continuousAt.2 fun x => (hf x).continuousAt
  have hf'eq : f' = deriv f := funext fun x => (hf x).deriv.symm
  have hf'm : Measurable f' := hf'eq ▸ measurable_deriv f
  rw [integral_gaussianReal_eq_integral_smul hv, integral_gaussianReal_eq_integral_smul hv]
  simp only [smul_eq_mul]
  -- integration by parts with u = f, V = the density, V' = -(x/v) V
  have hibp := integral_mul_deriv_eq_deriv_mul_of_integrable (A := ℝ) (u := f) (u' := f')
    (v := gaussianPDFReal 0 v) (v' := fun x => -(x / v) * gaussianPDFReal 0 v x)
    (fun x _ => hf x) (fun x _ => hasDerivAt_gaussianPDFReal x) ?_ ?_ ?_
  · have hl : (fun x => f x * (-(x / v) * gaussianPDFReal 0 v x))
        = fun x => -(1 / (v : ℝ)) * (gaussianPDFReal 0 v x * (x * f x)) := by
      funext x
      field_simp
    have hr : (fun x => f' x * gaussianPDFReal 0 v x) = fun x => gaussianPDFReal 0 v x * f' x := by
      funext x
      ring
    simp only [hl, hr, integral_const_mul] at hibp
    field_simp at hibp
    simp only [mul_assoc] at hibp
    linarith
  · -- u * V' integrable
    have h := integrable_pdf_mul hv (g := fun x => -(1 / (v : ℝ)) * (x * f x))
      (measurable_const.mul (measurable_id.mul hfc.measurable)) (C := |1 / (v : ℝ)| * C) (q := q + 1)
      (fun x => by
        rw [abs_mul, abs_mul, pow_succ]
        have h1 : |x| ≤ 1 + |x| := by linarith
        have := hfb x
        have hp : 0 ≤ (1 + |x|) ^ q := by positivity
        rw [abs_neg]
        calc |1 / (v : ℝ)| * (|x| * |f x|) ≤ |1 / (v : ℝ)| * ((1 + |x|) * (C * (1 + |x|) ^ q)) := by
              gcongr
          _ = |1 / (v : ℝ)| * C * ((1 + |x|) ^ q * (1 + |x|)) := by ring)
    refine h.congr (Eventually.of_forall fun x => ?_)
    simp only [Pi.mul_apply]
    field_simp
  · -- u' * V integrable
    have h := integrable_pdf_mul hv hf'm hf'b
    exact h.congr (Eventually.of_forall fun x => by simp only [Pi.mul_apply]; ring)
  · -- u * V integrable
    have h := integrable_pdf_mul hv hfc.measurable hfb
    exact h.congr (Eventually.of_forall fun x => by simp only [Pi.mul_apply]; ring)

/-! ### Multivariate Stein identity on `stdPi` -/

lemma insertNth_eq_add {m : ℕ} (j : Fin (m + 1)) (t : ℝ) (y : Fin m → ℝ) :
    (Fin.insertNth (α := fun _ => ℝ) j t y : Fin (m + 1) → ℝ)
      = Fin.insertNth (α := fun _ => ℝ) j 0 y + t • Pi.single j 1 := by
  funext i
  refine Fin.succAboveCases j ?_ (fun i' => ?_) i
  · simp
  · simp [Fin.succAbove_ne]

lemma norm_insertNth_le {m : ℕ} (j : Fin (m + 1)) (t : ℝ) (y : Fin m → ℝ) :
    ‖(Fin.insertNth (α := fun _ => ℝ) j t y : Fin (m + 1) → ℝ)‖ ≤ |t| + ‖y‖ := by
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => ?_
  refine Fin.succAboveCases j ?_ (fun i' => ?_) i
  · simp only [Fin.insertNth_apply_same, Real.norm_eq_abs]
    linarith [norm_nonneg y]
  · simp only [Fin.insertNth_apply_succAbove]
    linarith [norm_le_pi_norm y i', abs_nonneg t]

lemma integrable_one_add_norm_pow_stdPi (k r : ℕ) :
    Integrable (fun ξ : Fin k → ℝ => (1 + ‖ξ‖) ^ r) (stdPi k) := by
  refine Integrable.mono' (Integrable.fintype_prod (f := fun _ (x : ℝ) => (1 + |x|) ^ r)
    (μ := fun _ => gaussianReal 0 1) fun _ => Limits.integrable_one_add_abs_pow r 1)
    (by fun_prop) (Eventually.of_forall fun u => ?_)
  rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
  exact Limits.one_add_norm_pow_le_prod u r

/-- A polynomially bounded function is integrable under N(0, I_k). -/
lemma integrable_stdPi_of_growth {k : ℕ} {g : (Fin k → ℝ) → ℝ} (hg : AEStronglyMeasurable g (stdPi k))
    {C : ℝ} {r : ℕ} (hb : ∀ x, |g x| ≤ C * (1 + ‖x‖) ^ r) : Integrable g (stdPi k) :=
  Integrable.mono' ((integrable_one_add_norm_pow_stdPi k r).const_mul C) hg
    (Eventually.of_forall fun x => by rw [Real.norm_eq_abs]; exact hb x)

/-- Integrating out coordinate j of N(0, I_(m+1)) (Fubini; the coordinate is innermost). -/
lemma integral_stdPi_insertNth {m : ℕ} (j : Fin (m + 1)) {g : (Fin (m + 1) → ℝ) → ℝ}
    (hg : Integrable g (stdPi (m + 1))) :
    ∫ ξ, g ξ ∂(stdPi (m + 1))
      = ∫ y, ∫ t, g (Fin.insertNth (α := fun _ => ℝ) j t y) ∂(gaussianReal 0 1) ∂(stdPi m) := by
  have hmp := (measurePreserving_piFinSuccAbove (α := fun _ => ℝ) (fun _ => gaussianReal 0 1) j).symm
  have hsymm : ∀ z : ℝ × (Fin m → ℝ),
      (MeasurableEquiv.piFinSuccAbove (fun _ => ℝ) j).symm z = Fin.insertNth (α := fun _ => ℝ) j z.1 z.2 := by
    intro z
    simp [MeasurableEquiv.piFinSuccAbove_symm_apply, Fin.insertNthEquiv]
  have hint : Integrable (fun z => g ((MeasurableEquiv.piFinSuccAbove (fun _ => ℝ) j).symm z))
      ((gaussianReal 0 1).prod (Measure.pi fun _ : Fin m => gaussianReal 0 1)) :=
    (hmp.integrable_comp_emb (MeasurableEquiv.measurableEmbedding _)).mpr hg
  show ∫ ξ, g ξ ∂(Measure.pi fun _ => gaussianReal 0 1) = _
  rw [← hmp.integral_comp' (g := g), integral_prod_symm _ hint]
  simp only [hsymm]
  rfl

/-- **Multivariate Stein identity** (coordinate j of N(0, I_(m+1))). f differentiable (Fréchet) with
    derivative f'; f and its partial derivative ∂_j f = f' · e_j polynomially bounded. Then
    E[ξ_j f(ξ)] = E[∂_j f(ξ)]. -/
theorem stein_stdPi_succ {m : ℕ} (j : Fin (m + 1)) {f : (Fin (m + 1) → ℝ) → ℝ}
    {f' : (Fin (m + 1) → ℝ) → (Fin (m + 1) → ℝ) →L[ℝ] ℝ} (hf : ∀ x, HasFDerivAt f (f' x) x) {C : ℝ} {q : ℕ}
    (hfb : ∀ x, |f x| ≤ C * (1 + ‖x‖) ^ q) (hf'b : ∀ x, |f' x (Pi.single j 1)| ≤ C * (1 + ‖x‖) ^ q) :
    ∫ ξ, ξ j * f ξ ∂(stdPi (m + 1)) = ∫ ξ, f' ξ (Pi.single j 1) ∂(stdPi (m + 1)) := by
  have hC : 0 ≤ C := by
    have h := (abs_nonneg _).trans (hfb 0)
    exact nonneg_of_mul_nonneg_left h (by positivity)
  have hfc : Continuous f := continuous_iff_continuousAt.2 fun x => (hf x).continuousAt
  have hf'eq : ∀ x, f' x (Pi.single j 1) = fderiv ℝ f x (Pi.single j 1) := fun x => by rw [(hf x).fderiv]
  have hf'm : Measurable fun x => f' x (Pi.single j 1) := by
    simp only [hf'eq]
    exact measurable_fderiv_apply_const ℝ f _
  -- both integrands are polynomially bounded
  have hint1 : Integrable (fun ξ : Fin (m + 1) → ℝ => ξ j * f ξ) (stdPi (m + 1)) := by
    refine integrable_stdPi_of_growth ((measurable_pi_apply j).mul hfc.measurable).aestronglyMeasurable
      (C := C) (r := q + 1) fun x => ?_
    rw [abs_mul, pow_succ]
    have h1 : |x j| ≤ 1 + ‖x‖ := by
      have := norm_le_pi_norm x j
      rw [Real.norm_eq_abs] at this
      linarith
    calc |x j| * |f x| ≤ (1 + ‖x‖) * (C * (1 + ‖x‖) ^ q) :=
          mul_le_mul h1 (hfb x) (abs_nonneg _) (by positivity)
      _ = C * ((1 + ‖x‖) ^ q * (1 + ‖x‖)) := by ring
  have hint2 : Integrable (fun ξ => f' ξ (Pi.single j 1)) (stdPi (m + 1)) :=
    integrable_stdPi_of_growth hf'm.aestronglyMeasurable hf'b
  rw [integral_stdPi_insertNth j hint1, integral_stdPi_insertNth j hint2]
  refine integral_congr_ae (Eventually.of_forall fun y => ?_)
  simp only [Fin.insertNth_apply_same]
  -- the univariate identity along coordinate j, at fixed y
  have hd : ∀ t : ℝ, HasDerivAt (fun s => f (Fin.insertNth (α := fun _ => ℝ) j s y))
      (f' (Fin.insertNth (α := fun _ => ℝ) j t y) (Pi.single j 1)) t := by
    intro t
    have hl : HasDerivAt (fun s : ℝ => (Fin.insertNth (α := fun _ => ℝ) j s y : Fin (m + 1) → ℝ))
        (Pi.single j 1) t := by
      have := ((hasDerivAt_id t).smul_const (Pi.single j (1 : ℝ) : Fin (m + 1) → ℝ)).const_add
        (Fin.insertNth (α := fun _ => ℝ) j (0 : ℝ) y : Fin (m + 1) → ℝ)
      simp only [id, one_smul] at this
      convert this using 1
      funext s
      exact insertNth_eq_add j s y
    exact (hf _).comp_hasDerivAt t hl
  have hb : ∀ (g : (Fin (m + 1) → ℝ) → ℝ), (∀ x, |g x| ≤ C * (1 + ‖x‖) ^ q) →
      ∀ t : ℝ, |g (Fin.insertNth (α := fun _ => ℝ) j t y)| ≤ (C * (1 + ‖y‖) ^ q) * (1 + |t|) ^ q := by
    intro g hg t
    refine (hg _).trans ?_
    have h1 : 1 + ‖(Fin.insertNth (α := fun _ => ℝ) j t y : Fin (m + 1) → ℝ)‖ ≤ (1 + ‖y‖) * (1 + |t|) := by
      have := norm_insertNth_le j t y
      nlinarith [norm_nonneg y, abs_nonneg t]
    calc C * (1 + ‖(Fin.insertNth (α := fun _ => ℝ) j t y : Fin (m + 1) → ℝ)‖) ^ q
        ≤ C * ((1 + ‖y‖) * (1 + |t|)) ^ q := by gcongr
      _ = (C * (1 + ‖y‖) ^ q) * (1 + |t|) ^ q := by rw [mul_pow]; ring
  have h := stein_gaussianReal 1 hd (hb f hfb) (hb (fun x => f' x (Pi.single j 1)) hf'b)
  rw [h, NNReal.coe_one, one_mul]

/-- **Multivariate Stein identity** for ξ ~ N(0, I_k): E[ξ_j f(ξ)] = E[∂_j f(ξ)] (f differentiable, f and
    ∂_j f = f'(ξ) e_j polynomially bounded). -/
theorem stein_stdPi {k : ℕ} (j : Fin k) {f : (Fin k → ℝ) → ℝ} {f' : (Fin k → ℝ) → (Fin k → ℝ) →L[ℝ] ℝ}
    (hf : ∀ x, HasFDerivAt f (f' x) x) {C : ℝ} {q : ℕ}
    (hfb : ∀ x, |f x| ≤ C * (1 + ‖x‖) ^ q) (hf'b : ∀ x, |f' x (Pi.single j 1)| ≤ C * (1 + ‖x‖) ^ q) :
    ∫ ξ, ξ j * f ξ ∂(stdPi k) = ∫ ξ, f' ξ (Pi.single j 1) ∂(stdPi k) := by
  cases k with
  | zero => exact j.elim0
  | succ m => exact stein_stdPi_succ j hf hfb hf'b

/-- A pseudo-Lipschitz function has a polynomially bounded derivative: ‖DF(x)‖ ≤ |L| 2^p (1 + ‖x‖)^p
    (the derivative is 0 where F is not differentiable). -/
lemma norm_fderiv_le_of_pl {k : ℕ} {F : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hF : PseudoLipschitz F L p) (x₀ : Fin k → ℝ) :
    ‖fderiv ℝ F x₀‖ ≤ |L| * 2 ^ p * (1 + ‖x₀‖) ^ p := by
  refine norm_fderiv_le_of_lip' ℝ (by positivity) ?_
  filter_upwards [Metric.ball_mem_nhds x₀ one_pos] with x hx
  rw [Metric.mem_ball, dist_eq_norm] at hx
  have hxn : ‖x‖ ≤ ‖x₀‖ + 1 := by
    have := norm_sub_norm_le x x₀
    linarith
  rw [Real.norm_eq_abs]
  refine (hF.abs_const x x₀).trans ?_
  have h2 : (1 + ‖x‖ + ‖x₀‖) ^ p ≤ (2 * (1 + ‖x₀‖)) ^ p :=
    pow_le_pow_left₀ (by positivity) (by linarith) p
  calc |L| * (1 + ‖x‖ + ‖x₀‖) ^ p * ‖x - x₀‖ ≤ |L| * (2 * (1 + ‖x₀‖)) ^ p * ‖x - x₀‖ := by gcongr
    _ = |L| * 2 ^ p * (1 + ‖x₀‖) ^ p * ‖x - x₀‖ := by rw [mul_pow]; ring

/-- Stein's identity for a differentiable pseudo-Lipschitz function of ξ ~ N(0, I_k). -/
theorem stein_stdPi_pl {k : ℕ} (j : Fin k) {F : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hF : PseudoLipschitz F L p)
    (hd : Differentiable ℝ F) :
    ∫ ξ, ξ j * F ξ ∂(stdPi k) = ∫ ξ, fderiv ℝ F ξ (Pi.single j 1) ∂(stdPi k) := by
  refine stein_stdPi j (fun x => (hd x).hasFDerivAt) (C := |F 0| + |L| + |L| * 2 ^ p) (q := p + 1)
    (fun x => ?_) (fun x => ?_)
  · refine (hF.growth x).trans (mul_le_mul_of_nonneg_right ?_ (by positivity))
    linarith [show 0 ≤ |L| * 2 ^ p by positivity]
  · have h1 : ‖(Pi.single j (1 : ℝ) : Fin k → ℝ)‖ = 1 := by rw [Pi.norm_single, norm_one]
    have h2 := (fderiv ℝ F x).le_opNorm (Pi.single j 1)
    rw [h1, mul_one, Real.norm_eq_abs] at h2
    have h3 : (1 + ‖x‖) ^ p ≤ (1 + ‖x‖) ^ (p + 1) :=
      pow_le_pow_right₀ (by linarith [norm_nonneg x]) (Nat.le_succ p)
    calc |fderiv ℝ F x (Pi.single j 1)| ≤ |L| * 2 ^ p * (1 + ‖x‖) ^ p := h2.trans (norm_fderiv_le_of_pl hF x)
      _ ≤ |L| * 2 ^ p * (1 + ‖x‖) ^ (p + 1) := by gcongr
      _ ≤ (|F 0| + |L| + |L| * 2 ^ p) * (1 + ‖x‖) ^ (p + 1) := by
          gcongr
          linarith [abs_nonneg (F 0), abs_nonneg L]

/-! ### The limit of a NETSOR⊤ program restricted to its first j coordinates -/

section Restrict

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)

theorem phiT_castLE : ∀ (k : ℕ) (θ : Fin k → ℝ × ℝ) (e : Fin k → ℝ) (j : ℕ) (h : j ≤ k) (i : Fin j),
    phiT mat σ φ k θ e (Fin.castLE h i)
      = phiT mat σ φ j (fun i => θ (Fin.castLE h i)) (fun i => e (Fin.castLE h i)) i
  | 0, _, _, j, h, i => by
      have : j = 0 := by omega
      subst this
      exact i.elim0
  | k + 1, θ, e, j, h, i => by
      rcases Nat.lt_or_ge j (k + 1) with hj | hj
      · have hj' : j ≤ k := by omega
        have hc : Fin.castLE h i = Fin.castSucc (Fin.castLE hj' i) := Fin.ext rfl
        rw [hc]
        simp only [phiT, Fin.snoc_castSucc]
        rw [phiT_castLE k (Fin.init θ) (Fin.init e) j hj' i]
        rfl
      · have : j = k + 1 := by omega
        subst this
        rfl

theorem thetaStar_castLE : ∀ (k j : ℕ) (h : j ≤ k) (i : Fin j),
    thetaStar mat tr σ φ k (Fin.castLE h i) = thetaStar mat tr σ φ j i
  | 0, j, h, i => by
      have : j = 0 := by omega
      subst this
      exact i.elim0
  | k + 1, j, h, i => by
      rcases Nat.lt_or_ge j (k + 1) with hj | hj
      · have hj' : j ≤ k := by omega
        have hc : Fin.castLE h i = Fin.castSucc (Fin.castLE hj' i) := Fin.ext rfl
        rw [hc]
        simp only [thetaStar, Fin.snoc_castSucc]
        exact thetaStar_castLE k j hj' i
      · have : j = k + 1 := by omega
        subst this
        rfl

lemma measurable_restrict_castLE {k j : ℕ} (h : j ≤ k) :
    Measurable fun ξ : Fin k → ℝ => fun i : Fin j => ξ (Fin.castLE h i) :=
  measurable_pi_iff.2 fun _ => measurable_pi_apply _

/-- The first j coordinates of N(0, I_k) are N(0, I_j). -/
theorem stdPi_map_castLE (k : ℕ) : ∀ (j : ℕ) (h : j ≤ k),
    (stdPi k).map (fun ξ : Fin k → ℝ => fun i : Fin j => ξ (Fin.castLE h i)) = stdPi j := by
  induction k with
  | zero =>
      intro j h
      have : j = 0 := by omega
      subst this
      have hid : (fun ξ : Fin 0 → ℝ => fun i : Fin 0 => ξ (Fin.castLE h i)) = id := rfl
      rw [hid, Measure.map_id]
  | succ k ih =>
      intro j h
      rcases Nat.lt_or_ge j (k + 1) with hj | hj
      · have hj' : j ≤ k := by omega
        have hcomp : (fun ξ : Fin (k + 1) → ℝ => fun i : Fin j => ξ (Fin.castLE h i))
            = (fun ξ : Fin k → ℝ => fun i : Fin j => ξ (Fin.castLE hj' i)) ∘ (fun ξ => Fin.init ξ) := rfl
        rw [hcomp, ← Measure.map_map (measurable_restrict_castLE hj') (measurable_init k), stdPi_map_init,
          ih j hj']
      · have : j = k + 1 := by omega
        subst this
        have hid : (fun ξ : Fin (k + 1) → ℝ => fun i : Fin (k + 1) => ξ (Fin.castLE h i)) = id := rfl
        rw [hid, Measure.map_id]

lemma integral_stdPi_castLE {k j : ℕ} (h : j ≤ k) {g : (Fin j → ℝ) → ℝ} (hg : Continuous g) :
    ∫ ξ, g (fun i => ξ (Fin.castLE h i)) ∂(stdPi k) = ∫ u, g u ∂(stdPi j) := by
  conv_rhs => rw [← stdPi_map_castLE k j h]
  rw [integral_map (measurable_restrict_castLE h).aemeasurable hg.aestronglyMeasurable]

end Restrict

/-! ### Differentiability of the limit row map -/

section Diff

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)

lemma differentiable_inp (hφd : ∀ m, Differentiable ℝ (φ m)) (k a : ℕ) : Differentiable ℝ (inp σ φ k a) := by
  unfold inp
  by_cases h : a ≤ k
  · simp only [h, ↓reduceDIte]
    exact ((hφd a).comp (differentiable_pi.2 fun i => differentiable_apply _)).const_mul _
  · simp only [h, ↓reduceDIte]
    exact differentiable_const 0

lemma differentiable_partIn (hφd : ∀ m, Differentiable ℝ (φ m)) (k : ℕ) :
    Differentiable ℝ (partIn mat σ φ k) := by
  unfold partIn
  refine Differentiable.fun_sum fun s _ => ?_
  by_cases h : mat (s : ℕ) = mat k
  · simp only [h, ite_true]
    exact differentiable_inp σ φ hφd k s
  · simp only [h, ite_false]
    exact differentiable_const 0

lemma differentiable_init (k : ℕ) : Differentiable ℝ fun e : Fin (k + 1) → ℝ => (Fin.init e : Fin k → ℝ) :=
  differentiable_pi.2 fun _ => differentiable_apply _

/-- Every coordinate of the limit row map is differentiable in the Gaussian coordinates when every φ is. -/
theorem differentiable_phiT (hφd : ∀ m, Differentiable ℝ (φ m)) :
    ∀ (k : ℕ) (θ : Fin k → ℝ × ℝ) (a : Fin k), Differentiable ℝ fun e => phiT mat σ φ k θ e a
  | 0, _, a => a.elim0
  | k + 1, θ, a => by
      have hrec : Differentiable ℝ fun e : Fin (k + 1) → ℝ => phiT mat σ φ k (Fin.init θ) (Fin.init e) :=
        (differentiable_pi.2 (differentiable_phiT hφd k (Fin.init θ))).comp (differentiable_init k)
      refine Fin.lastCases ?_ (fun a' => ?_) a
      · have h1 : Differentiable ℝ fun e : Fin (k + 1) → ℝ =>
            (θ (Fin.last k)).2 * partIn mat σ φ k (phiT mat σ φ k (Fin.init θ) (Fin.init e))
              + (θ (Fin.last k)).1 * e (Fin.last k) :=
          (((differentiable_partIn mat σ φ hφd k).comp hrec).const_mul _).add
            ((differentiable_apply _).const_mul _)
        have heq : (fun e => phiT mat σ φ (k + 1) θ e (Fin.last k)) = fun e : Fin (k + 1) → ℝ =>
            (θ (Fin.last k)).2 * partIn mat σ φ k (phiT mat σ φ k (Fin.init θ) (Fin.init e))
              + (θ (Fin.last k)).1 * e (Fin.last k) := by
          funext e
          simp only [phiT, Fin.snoc_last]
        rw [heq]
        exact h1
      · have h1 : Differentiable ℝ fun e : Fin (k + 1) → ℝ =>
            phiT mat σ φ k (Fin.init θ) (Fin.init e) a' :=
          (differentiable_phiT hφd k (Fin.init θ) a').comp (differentiable_init k)
        have heq : (fun e => phiT mat σ φ (k + 1) θ e (Fin.castSucc a')) = fun e : Fin (k + 1) → ℝ =>
            phiT mat σ φ k (Fin.init θ) (Fin.init e) a' := by
          funext e
          simp only [phiT, Fin.snoc_castSucc]
        rw [heq]
        exact h1

end Diff

/-! ### Yang's Ż formula -/

section Zdot

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)

/-- The input x̃^t(Z) of instruction t in the limit, as a function of the standard Gaussian coordinates ξ of
    the first t instructions (Z = `phiT t θ* ξ`). -/
def limIn (t : ℕ) (ξ : Fin t → ℝ) : ℝ := inp σ φ t t (phiT mat σ φ t (thetaStar mat tr σ φ t) ξ)

/-- The output of a forward use s in the limit is a*_s ξ_s (no Ż term). -/
theorem phiT_fwd_coord {s t : ℕ} (hst : s < t) (hs : tr s = false) (ξ : Fin t → ℝ) :
    phiT mat σ φ t (thetaStar mat tr σ φ t) ξ ⟨s, hst⟩ = (thetaStar mat tr σ φ t ⟨s, hst⟩).1 * ξ ⟨s, hst⟩ := by
  have hc : (Fin.castLE hst (Fin.last s) : Fin t) = ⟨s, hst⟩ := Fin.ext rfl
  have hb : (thetaStar mat tr σ φ t ⟨s, hst⟩).2 = 0 := by
    rw [← hc, thetaStar_castLE mat tr σ φ t (s + 1) hst (Fin.last s)]
    simp [thetaStar, Fin.snoc_last, hs]
  have h := phiT_castLE mat σ φ t (thetaStar mat tr σ φ t) ξ (s + 1) hst (Fin.last s)
  rw [hc] at h
  rw [h]
  simp only [phiT, Fin.snoc_last, hc, hb, zero_mul, zero_add]

/-- The limit mean square of the input of instruction s, read at a later stage t, is (a*_s)². -/
theorem integral_inp_sq {s t : ℕ} (hst : s < t) (hφc : ∀ m, Continuous (φ m))
    (hcont : Continuous fun u : Fin s → ℝ => phiT mat σ φ s (thetaStar mat tr σ φ s) u) :
    ∫ ξ, inp σ φ t s (phiT mat σ φ t (thetaStar mat tr σ φ t) ξ) ^ 2 ∂(stdPi t)
      = (thetaStar mat tr σ φ t ⟨s, hst⟩).1 ^ 2 := by
  have hle : s ≤ t := le_of_lt hst
  have hrestr : ∀ ξ : Fin t → ℝ, (fun i : Fin s => phiT mat σ φ t (thetaStar mat tr σ φ t) ξ (Fin.castLE hle i))
      = phiT mat σ φ s (thetaStar mat tr σ φ s) (fun i => ξ (Fin.castLE hle i)) := by
    intro ξ
    funext i
    rw [phiT_castLE mat σ φ t _ ξ s hle i]
    congr 1
    funext i'
    exact thetaStar_castLE mat tr σ φ t s hle i'
  have hlhs : ∀ ξ : Fin t → ℝ, inp σ φ t s (phiT mat σ φ t (thetaStar mat tr σ φ t) ξ) ^ 2
      = (fun u : Fin s → ℝ => (σ s * φ s (phiT mat σ φ s (thetaStar mat tr σ φ s) u)) ^ 2)
          (fun i => ξ (Fin.castLE hle i)) := by
    intro ξ
    simp only [inp, hle, ↓reduceDIte]
    rw [hrestr ξ]
  simp_rw [hlhs]
  have hint := integral_stdPi_castLE hle
    (g := fun u : Fin s → ℝ => (σ s * φ s (phiT mat σ φ s (thetaStar mat tr σ φ s) u)) ^ 2)
    ((continuous_const.mul ((hφc s).comp hcont)).pow 2)
  rw [hint]
  have hc : (Fin.castLE hst (Fin.last s) : Fin t) = ⟨s, hst⟩ := Fin.ext rfl
  rw [← hc, thetaStar_castLE mat tr σ φ t (s + 1) hst (Fin.last s)]
  simp only [thetaStar, Fin.snoc_last]
  rw [Real.sq_sqrt (integral_nonneg fun _ => sq_nonneg _)]
  simp only [inp, le_refl, ↓reduceDIte, Fin.castLE_refl]

variable (hφ : ∀ m, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ m) L p) (hφd : ∀ m, Differentiable ℝ (φ m))
include hφ hφd

omit hφd in
lemma limIn_pl (t : ℕ) : ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (limIn mat tr σ φ t) L p := by
  obtain ⟨Lx, px, hx⟩ := pseudoLipschitz_inp (σ := σ) hφ t t
  obtain ⟨L0, p0, h0⟩ := locPL_comp_phiT mat σ φ hφ (thetaStar mat tr σ φ t)
    (locPL_phiT mat σ φ hφ t (thetaStar mat tr σ φ t)) hx
  refine ⟨L0, p0, fun e e' => ?_⟩
  have := h0 (thetaStar mat tr σ φ t) (thetaStar mat tr σ φ t) e e' (by simp) (by simp)
  simpa [limIn] using this

omit hφ in
lemma limIn_differentiable (t : ℕ) : Differentiable ℝ (limIn mat tr σ φ t) :=
  (differentiable_inp σ φ hφd t t).comp (differentiable_pi.2 (differentiable_phiT mat σ φ hφd t _))

/-- **Stein form of the Ż numerator.** For a transposed use t of the matrix used forward at s (class
    `FwdThenBwd`): E[Z_s x̃^t(Z)] = a*_s E[∂x̃^t/∂ξ_s], where x̃^t(Z) = `limIn t ξ` and Z_s = a*_s ξ_s.
    Equivalently E[Z_s x̃^t(Z)] = Var(Z_s) E[∂x̃^t/∂Ẑ_s] with Ẑ_s = Z_s = a*_s ξ_s (Yang). -/
theorem zdot_numerator {s t : ℕ} (hst : s < t) (hm : mat s = mat t) (hFB : FwdThenBwd mat tr (t + 1)) :
    ∫ ξ, partOut mat t (phiT mat σ φ t (thetaStar mat tr σ φ t) ξ) * limIn mat tr σ φ t ξ ∂(stdPi t)
      = (thetaStar mat tr σ φ t ⟨s, hst⟩).1
          * ∫ ξ, fderiv ℝ (limIn mat tr σ φ t) ξ (Pi.single ⟨s, hst⟩ 1) ∂(stdPi t) := by
  have hs : tr s = false := (hFB s t hst (by omega) hm).1
  have hout : ∀ u : Fin t → ℝ, partOut mat t u = u ⟨s, hst⟩ := fun u =>
    sum_partner mat tr hFB hst hm (fun r => u r)
  simp_rw [hout, phiT_fwd_coord mat tr σ φ hst hs, mul_assoc]
  rw [integral_const_mul]
  obtain ⟨L, p, hL⟩ := limIn_pl mat tr σ φ hφ t
  rw [stein_stdPi_pl ⟨s, hst⟩ hL (limIn_differentiable mat tr σ φ hφd t)]

/-- **Yang's Ż formula** (unconditional form): b*_t = a*_s E[∂x̃^t/∂ξ_s] / (a*_s)². -/
theorem zdot_stein' {s t : ℕ} (hst : s < t) (hm : mat s = mat t) (htr : tr t = true)
    (hFB : FwdThenBwd mat tr (t + 1)) :
    (thetaStar mat tr σ φ (t + 1) (Fin.last t)).2
      = (thetaStar mat tr σ φ t ⟨s, hst⟩).1
          * (∫ ξ, fderiv ℝ (limIn mat tr σ φ t) ξ (Pi.single ⟨s, hst⟩ 1) ∂(stdPi t))
          / (thetaStar mat tr σ φ t ⟨s, hst⟩).1 ^ 2 := by
  have hin : ∀ u : Fin t → ℝ, partIn mat σ φ t u = inp σ φ t s u := fun u =>
    sum_partner mat tr hFB hst hm (fun r => inp σ φ t r u)
  have hφc : ∀ m, Continuous (φ m) := fun m => (hφd m).continuous
  have hcont : Continuous fun u : Fin s → ℝ => phiT mat σ φ s (thetaStar mat tr σ φ s) u :=
    continuous_pi fun a => (differentiable_phiT mat σ φ hφd s _ a).continuous
  have hnum := zdot_numerator mat tr σ φ hφ hφd hst hm hFB
  simp only [limIn] at hnum
  simp only [thetaStar, Fin.snoc_last, htr, ite_true]
  simp_rw [hin]
  rw [integral_inp_sq mat tr σ φ hst hφc hcont, hnum]

/-- **Yang's Ż formula.** In the limit of a NETSOR⊤ program of class `FwdThenBwd`, the Ż coefficient of a
    transposed use t of the matrix used forward at s is b*_t = E[∂x̃^t/∂ξ_s] / a*_s = E[∂x̃^t/∂Ẑ_s], where
    x̃^t(Z) = σ_t φ_t(Z) as a function of the standard Gaussian coordinates (`limIn t`, ξ ~ N(0, I_t)) and
    Ẑ_s = Z_s = a*_s ξ_s is the forward output (so ∂/∂Ẑ_s = (1/a*_s) ∂/∂ξ_s, the total derivative through every
    later coordinate). Hypotheses: every φ differentiable and pseudo-Lipschitz; a*_s ≠ 0 (`NonDegenerateT`). -/
theorem zdot_stein {s t : ℕ} (hst : s < t) (hm : mat s = mat t) (htr : tr t = true)
    (hFB : FwdThenBwd mat tr (t + 1)) (ha : (thetaStar mat tr σ φ t ⟨s, hst⟩).1 ≠ 0) :
    (thetaStar mat tr σ φ (t + 1) (Fin.last t)).2
      = (∫ ξ, fderiv ℝ (limIn mat tr σ φ t) ξ (Pi.single ⟨s, hst⟩ 1) ∂(stdPi t))
          / (thetaStar mat tr σ φ t ⟨s, hst⟩).1 := by
  rw [zdot_stein' mat tr σ φ hφ hφd hst hm htr hFB]
  field_simp

/-- GIA holds at instruction t (b*_t = 0) iff the expected derivative of the backward input with respect to
    the forward output vanishes. -/
theorem zdot_eq_zero_iff {s t : ℕ} (hst : s < t) (hm : mat s = mat t) (htr : tr t = true)
    (hFB : FwdThenBwd mat tr (t + 1)) (ha : (thetaStar mat tr σ φ t ⟨s, hst⟩).1 ≠ 0) :
    (thetaStar mat tr σ φ (t + 1) (Fin.last t)).2 = 0
      ↔ ∫ ξ, fderiv ℝ (limIn mat tr σ φ t) ξ (Pi.single ⟨s, hst⟩ 1) ∂(stdPi t) = 0 := by
  rw [zdot_stein mat tr σ φ hφ hφd hst hm htr hFB ha, div_eq_zero_iff]
  simp [ha]

/-- GIA when the backward input does not depend on the forward output's Gaussian coordinate ξ_s
    (e.g. a backward signal from a fresh readout vector): b*_t = 0 (no nondegeneracy needed). -/
theorem zdot_eq_zero_of_indep {s t : ℕ} (hst : s < t) (hm : mat s = mat t) (htr : tr t = true)
    (hFB : FwdThenBwd mat tr (t + 1))
    (hind : ∀ (ξ : Fin t → ℝ) (c : ℝ), limIn mat tr σ φ t (Function.update ξ ⟨s, hst⟩ c) = limIn mat tr σ φ t ξ) :
    (thetaStar mat tr σ φ (t + 1) (Fin.last t)).2 = 0 := by
  have hzero : ∀ ξ, fderiv ℝ (limIn mat tr σ φ t) ξ (Pi.single ⟨s, hst⟩ 1) = 0 := by
    intro ξ
    have hl : HasDerivAt (fun c : ℝ => ξ + c • (Pi.single ⟨s, hst⟩ (1 : ℝ) : Fin t → ℝ))
        (Pi.single ⟨s, hst⟩ (1 : ℝ) : Fin t → ℝ) 0 := by
      simpa using ((hasDerivAt_id (0 : ℝ)).smul_const (Pi.single ⟨s, hst⟩ (1 : ℝ) : Fin t → ℝ)).const_add ξ
    have hd := ((limIn_differentiable mat tr σ φ hφd t ξ).hasFDerivAt).comp_hasDerivAt_of_eq 0 hl (by simp)
    have hconst : (limIn mat tr σ φ t ∘ fun c : ℝ => ξ + c • (Pi.single ⟨s, hst⟩ (1 : ℝ) : Fin t → ℝ))
        = fun _ => limIn mat tr σ φ t ξ := by
      funext c
      have : ξ + c • (Pi.single ⟨s, hst⟩ (1 : ℝ) : Fin t → ℝ) = Function.update ξ ⟨s, hst⟩ (ξ ⟨s, hst⟩ + c) := by
        funext i
        by_cases hi : i = ⟨s, hst⟩
        · subst hi
          simp
        · simp [hi]
      rw [Function.comp_apply, this, hind]
    rw [hconst] at hd
    exact hd.unique (hasDerivAt_const (0 : ℝ) (limIn mat tr σ φ t ξ))
  rw [zdot_stein' mat tr σ φ hφ hφd hst hm htr hFB]
  simp [hzero]

/-- GIA fails when the backward input IS the forward output (backprop of the loss ½‖h‖² through the layer
    whose output is h, the stage-3 test case): if φ_t(u) = u_s then b*_t = σ_t. -/
theorem zdot_of_input_eq_out {s t : ℕ} (hst : s < t) (hm : mat s = mat t) (htr : tr t = true)
    (hFB : FwdThenBwd mat tr (t + 1)) (ha : (thetaStar mat tr σ φ t ⟨s, hst⟩).1 ≠ 0)
    (hφt : ∀ u : Fin t → ℝ, φ t u = u ⟨s, hst⟩) :
    (thetaStar mat tr σ φ (t + 1) (Fin.last t)).2 = σ t := by
  have hs : tr s = false := (hFB s t hst (by omega) hm).1
  set a := (thetaStar mat tr σ φ t ⟨s, hst⟩).1
  have hF : limIn mat tr σ φ t = fun ξ => (σ t * a) * ξ ⟨s, hst⟩ := by
    funext ξ
    simp only [limIn, inp, le_refl, ↓reduceDIte, hφt]
    have := phiT_fwd_coord mat tr σ φ hst hs ξ
    simp only [Fin.castLE_refl] at this ⊢
    rw [this]
    ring
  have hder : ∀ ξ, fderiv ℝ (limIn mat tr σ φ t) ξ (Pi.single ⟨s, hst⟩ 1) = σ t * a := by
    intro ξ
    have hlin : limIn mat tr σ φ t
        = ⇑((σ t * a) • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin t => ℝ) ⟨s, hst⟩) := by
      rw [hF]
      funext x
      simp
    rw [hlin, ContinuousLinearMap.fderiv]
    simp
  rw [zdot_stein mat tr σ φ hφ hφd hst hm htr hFB ha]
  simp_rw [hder]
  rw [integral_const]
  simp only [probReal_univ, one_smul]
  show σ t * a / a = σ t
  field_simp

end Zdot

end TensorEngine.Programs
