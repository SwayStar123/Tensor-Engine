import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Spec
import TensorEngine.Proofs.Gelu.Cdf

/-! The replacement-error ledger (p4b (16)–(19)): from the uniform approximation (11) and the convolution identities
(13), the true C, Q, D, their step derivatives and the endpoint output F are within the stated errors of their
erf-mixture forms. -/

open MeasureTheory ProbabilityTheory Set Filter
open TensorEngine.Ops

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance.Window

/-! ### Gaussian smoothing of a bounded C¹ function -/

lemma continuous_of_hasDerivAt {g g' : ℝ → ℝ} (hg : ∀ x, HasDerivAt g (g' x) x) : Continuous g :=
  continuous_iff_continuousAt.mpr fun x => (hg x).continuousAt

lemma integrable_id_gaussian : Integrable (fun z : ℝ => z) γ :=
  (memLp_id_gaussianReal (μ := 0) (v := 1) 2).integrable one_le_two

/-- (18): E|Z² − 1| = 4 φ(1) ≤ 1. -/
lemma gaussian_abs_sq_sub_one : (∫ z : ℝ, |z ^ 2 - 1| ∂γ) ≤ 1 := by
  have hs : Integrable (fun z : ℝ => z ^ 2) γ := (memLp_id_gaussianReal 2).integrable_sq
  have hmc : Continuous fun z : ℝ => max (1 - z ^ 2) 0 := by fun_prop
  have hm : Integrable (fun z : ℝ => max (1 - z ^ 2) 0) γ :=
    integrable_bounded (B := 1) hmc.aestronglyMeasurable fun z => by
      rw [abs_of_nonneg (le_max_right _ _)]
      exact max_le (by nlinarith [sq_nonneg z]) zero_le_one
  have hsplit : (fun z : ℝ => |z ^ 2 - 1|) = fun z => (z ^ 2 - 1) + 2 * max (1 - z ^ 2) 0 := by
    funext z
    rcases le_total (z ^ 2) 1 with h | h
    · rw [abs_of_nonpos (by linarith), max_eq_left (by linarith)]
      ring
    · rw [abs_of_nonneg (by linarith), max_eq_right (by linarith)]
      ring
  have hpdf : Continuous (gaussianPDFReal 0 1) := continuous_of_hasDerivAt gaussian_density_deriv
  have hc : Continuous fun z : ℝ => gaussianPDFReal 0 1 z * (1 - z ^ 2) := hpdf.mul (by fun_prop)
  have hmax : (∫ z : ℝ, max (1 - z ^ 2) 0 ∂γ) = 2 * gaussianPDFReal 0 1 1 := by
    rw [integral_gaussianReal_eq_integral_smul (by norm_num : (1 : NNReal) ≠ 0)]
    simp only [smul_eq_mul]
    rw [← setIntegral_eq_integral_of_forall_compl_eq_zero (s := Ioc (-1) 1) fun z hz => by
      rw [mem_Ioc, not_and_or, not_lt, not_le] at hz
      rw [max_eq_right (by rcases hz with h | h <;> nlinarith), mul_zero]]
    rw [← intervalIntegral.integral_of_le (by norm_num),
      intervalIntegral.integral_congr (g := fun z => gaussianPDFReal 0 1 z * (1 - z ^ 2)) fun z hz => by
        rw [uIcc_of_le (by norm_num), mem_Icc] at hz
        rw [max_eq_left (by nlinarith)]]
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (f := fun z => z * gaussianPDFReal 0 1 z)
      (fun z _ => by
        convert (hasDerivAt_id' z).mul (gaussian_density_deriv z) using 1
        ring)
      (hc.intervalIntegrable _ _)]
    have hneg : gaussianPDFReal 0 1 (-1) = gaussianPDFReal 0 1 1 := by
      rw [← normPdf_eq_gaussianPDFReal, ← normPdf_eq_gaussianPDFReal, Gelu.normPdf_neg]
    rw [hneg]
    ring
  have h1 := Gelu.abs_mul_normPdf_le 1
  rw [abs_one, one_mul, normPdf_eq_gaussianPDFReal] at h1
  have hsum : (∫ z : ℝ, (z ^ 2 - 1) + 2 * max (1 - z ^ 2) 0 ∂γ) =
      (∫ z : ℝ, (z ^ 2 - 1) ∂γ) + ∫ z : ℝ, 2 * max (1 - z ^ 2) 0 ∂γ :=
    integral_add (hs.sub (integrable_const 1)) (hm.const_mul 2)
  have hsub : (∫ z : ℝ, (z ^ 2 - 1) ∂γ) = (∫ z : ℝ, z ^ 2 ∂γ) - ∫ _ : ℝ, (1 : ℝ) ∂γ :=
    integral_sub hs (integrable_const 1)
  rw [hsplit, hsum, hsub, integral_const_mul, hmax, gaussian_sq]
  simp only [integral_const, probReal_univ, one_smul]
  linarith

lemma hasDerivAt_affine {g g' : ℝ → ℝ} (hg : ∀ x, HasDerivAt g (g' x) x) (a c x : ℝ) :
    HasDerivAt (fun z => g (a + c * z)) (c * g' (a + c * x)) x := by
  have hi : HasDerivAt (fun z => a + c * z) c x := by
    simpa using ((hasDerivAt_id' x).const_mul c).const_add a
  have h := (hg (a + c * x)).comp x hi
  rw [mul_comm] at h
  exact h

lemma hasDerivAt_step {g g' : ℝ → ℝ} (hg : ∀ x, HasDerivAt g (g' x) x) (a b z t : ℝ) :
    HasDerivAt (fun t => g (a + t * b * z)) (b * z * g' (a + t * b * z)) t := by
  have hi : HasDerivAt (fun t => a + t * b * z) (b * z) t := by
    simpa using (((hasDerivAt_id' t).mul_const b).mul_const z).const_add a
  have h := (hg (a + t * b * z)).comp t hi
  rw [mul_comm] at h
  exact h

/-- Differentiation of a Gaussian smoothing along the step, dominated by |b| B |z|. -/
lemma hasDerivAt_smooth {g g' : ℝ → ℝ} (hg : ∀ x, HasDerivAt g (g' x) x) (hc : Continuous g')
    {B : ℝ} (hA : ∀ x, |g x| ≤ B) (hB : ∀ x, |g' x| ≤ B) (a b s : ℝ) :
    HasDerivAt (fun t => ∫ z, g (a + t * b * z) ∂γ) (∫ z, b * z * g' (a + s * b * z) ∂γ) s := by
  have hgc := continuous_of_hasDerivAt hg
  refine (hasDerivAt_integral_of_dominated_loc_of_deriv_le (bound := fun z => |b| * B * |z|) univ_mem
    (Eventually.of_forall fun t => (by fun_prop : Continuous fun z => g (a + t * b * z)).aestronglyMeasurable)
    (integrable_bounded (by fun_prop : Continuous fun z => g (a + s * b * z)).aestronglyMeasurable fun z => hA _)
    (by fun_prop : Continuous fun z => b * z * g' (a + s * b * z)).aestronglyMeasurable ?_
    (integrable_id_gaussian.abs.const_mul _)
    (Eventually.of_forall fun z t _ => hasDerivAt_step hg a b z t)).2
  refine Eventually.of_forall fun z t _ => ?_
  rw [Real.norm_eq_abs, abs_mul, abs_mul]
  have h := mul_le_mul_of_nonneg_left (hB (a + t * b * z)) (mul_nonneg (abs_nonneg b) (abs_nonneg z))
  linarith

/-- Stein's identity along the step: s E[b Z g′(a + s b Z)] = E[(Z² − 1) g(a + s b Z)]. -/
lemma stein_smooth {g g' : ℝ → ℝ} (hg : ∀ x, HasDerivAt g (g' x) x) (hc : Continuous g')
    {B : ℝ} (hA : ∀ x, |g x| ≤ B) (hB : ∀ x, |g' x| ≤ B) (a b s : ℝ) :
    s * ∫ z, b * z * g' (a + s * b * z) ∂γ = ∫ z, (z ^ 2 - 1) * g (a + s * b * z) ∂γ := by
  have hgc := continuous_of_hasDerivAt hg
  have hs : Integrable (fun z : ℝ => z ^ 2) γ := (memLp_id_gaussianReal 2).integrable_sq
  have hf : Continuous fun z => g (a + s * b * z) := by fun_prop
  have hf' : Continuous fun z => s * b * g' (a + s * b * z) := by fun_prop
  have hfb : ∀ᵐ z ∂γ, ‖g (a + s * b * z)‖ ≤ B := Eventually.of_forall fun z => hA _
  have hfb' : ∀ᵐ z ∂γ, ‖s * b * g' (a + s * b * z)‖ ≤ |s * b| * B := Eventually.of_forall fun z => by
    rw [Real.norm_eq_abs, abs_mul]
    exact mul_le_mul_of_nonneg_left (hB _) (abs_nonneg _)
  have i0 : Integrable (fun z => g (a + s * b * z)) γ := integrable_bounded hf.aestronglyMeasurable fun z => hA _
  have i1 : Integrable (fun z => z * g (a + s * b * z)) γ :=
    integrable_id_gaussian.mul_bdd hf.aestronglyMeasurable hfb
  have i2 : Integrable (fun z => z ^ 2 * g (a + s * b * z)) γ := hs.mul_bdd hf.aestronglyMeasurable hfb
  have i3 : Integrable (fun z => z * (s * b * g' (a + s * b * z))) γ :=
    integrable_id_gaussian.mul_bdd hf'.aestronglyMeasurable hfb'
  have hibp := integral_mul_deriv_eq_deriv_mul_of_integrable
    (u := gaussianPDFReal 0 1) (u' := fun x => -x * gaussianPDFReal 0 1 x)
    (v := fun z => z * g (a + s * b * z))
    (v' := fun z => g (a + s * b * z) + z * (s * b * g' (a + s * b * z)))
    (fun x _ => gaussian_density_deriv x)
    (fun x _ => by
      convert (hasDerivAt_id' x).mul (hasDerivAt_affine hg a (s * b) x) using 1
      ring)
    (integrable_gaussian_density (i0.add i3))
    (by
      convert (integrable_gaussian_density i2).neg using 1
      funext x
      simp only [Pi.mul_apply, Pi.neg_apply]
      ring)
    (integrable_gaussian_density i1)
  have key : (∫ z, (g (a + s * b * z) + z * (s * b * g' (a + s * b * z))) ∂γ) =
      ∫ z, z ^ 2 * g (a + s * b * z) ∂γ := by
    rw [integral_gaussianReal_eq_integral_smul (by norm_num : (1 : NNReal) ≠ 0),
      integral_gaussianReal_eq_integral_smul (by norm_num : (1 : NNReal) ≠ 0)]
    simp only [smul_eq_mul]
    rw [hibp, ← integral_neg]
    congr 1
    funext x
    ring
  rw [integral_add i0 i3] at key
  calc
    _ = ∫ z, z * (s * b * g' (a + s * b * z)) ∂γ := by
      rw [← integral_const_mul]
      congr 1
      funext z
      ring
    _ = (∫ z, z ^ 2 * g (a + s * b * z) ∂γ) - ∫ z, g (a + s * b * z) ∂γ := by linarith
    _ = _ := by
      rw [← integral_sub i2 i0]
      congr 1
      funext z
      ring

/-- (17) with (18): a smoothed derivative of a function bounded by ε is at most ε / s. -/
lemma smooth_deriv_bound {g g' : ℝ → ℝ} (hg : ∀ x, HasDerivAt g (g' x) x) (hc : Continuous g')
    {B : ℝ} (hA : ∀ x, |g x| ≤ B) (hB : ∀ x, |g' x| ≤ B) {ε : ℝ} (hε : ∀ x, |g x| ≤ ε) (a b : ℝ)
    {s : ℝ} (hs : 0 < s) : |∫ z, b * z * g' (a + s * b * z) ∂γ| ≤ ε / s := by
  have hε0 : 0 ≤ ε := (abs_nonneg _).trans (hε 0)
  have habs : Integrable (fun z : ℝ => |z ^ 2 - 1|) γ :=
    ((memLp_id_gaussianReal 2).integrable_sq.sub (integrable_const 1)).abs
  have h : |∫ z, (z ^ 2 - 1) * g (a + s * b * z) ∂γ| ≤ ε := by
    calc
      _ ≤ ∫ z, ε * |z ^ 2 - 1| ∂γ := norm_integral_le_of_norm_le
        (f := fun z => (z ^ 2 - 1) * g (a + s * b * z)) (habs.const_mul ε)
        (Eventually.of_forall fun z => by
          rw [Real.norm_eq_abs, abs_mul, mul_comm]
          exact mul_le_mul_of_nonneg_right (hε _) (abs_nonneg _))
      _ ≤ ε := by
        rw [integral_const_mul]
        exact mul_le_of_le_one_right hε0 gaussian_abs_sq_sub_one
  rw [← stein_smooth hg hc hA hB a b s, abs_mul, abs_of_pos hs] at h
  rw [le_div_iff₀ hs]
  linarith

/-! ### The mixture: derivatives (13)–(15) and bounds -/

lemma hasDerivAt_erf (x : ℝ) :
    HasDerivAt (ScalarErf.erf : ℝ → ℝ) (2 / Real.sqrt Real.pi * Real.exp (-x ^ 2)) x := by
  have h := (((Gelu.hasDerivAt_normCdf (Real.sqrt 2 * x)).comp x
    ((hasDerivAt_id' x).const_mul (Real.sqrt 2))).const_mul 2).sub_const 1
  convert h using 1
  · rfl
  unfold normPdf
  rw [Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 2), mul_pow, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2),
    show -(2 * x ^ 2) / 2 = -x ^ 2 by ring]
  have h2 : 0 < Real.sqrt 2 := by positivity
  have hπ : 0 < Real.sqrt Real.pi := Real.sqrt_pos.mpr Real.pi_pos
  field_simp

lemma hasDerivAt_phiT (x : ℝ) : HasDerivAt phiT (dT x) x := by
  have h := HasDerivAt.fun_sum (u := Finset.univ) fun j _ =>
    ((hasDerivAt_erf ((mixK j : ℝ) * x)).comp x ((hasDerivAt_id' x).const_mul (mixK j : ℝ))).const_mul
      (mixW j : ℝ)
  convert h using 1
  · rfl
  unfold dT
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [mul_pow]
  ring

/-- d̃′, the derivative of d̃. -/
def dTd (x : ℝ) : ℝ :=
  ∑ j, 2 * (mixW j : ℝ) * mixK j / Real.sqrt Real.pi * Real.exp (-((mixK j : ℝ) ^ 2 * x ^ 2)) *
    -(2 * (mixK j : ℝ) ^ 2 * x)

lemma hasDerivAt_dT (x : ℝ) : HasDerivAt dT (dTd x) x := by
  have h := HasDerivAt.fun_sum (u := Finset.univ) fun j _ =>
    ((((hasDerivAt_id' x).fun_pow 2).const_mul ((mixK j : ℝ) ^ 2)).fun_neg.exp).const_mul
      (2 * (mixW j : ℝ) * mixK j / Real.sqrt Real.pi)
  convert h using 1
  · rfl
  unfold dTd
  refine Finset.sum_congr rfl fun j _ => ?_
  simp only [Nat.cast_ofNat, Nat.add_one_sub_one, pow_one, mul_one]
  ring

lemma two_abs_mul_exp_neg_sq_le (y : ℝ) : 2 * |y| * Real.exp (-y ^ 2) ≤ 1 := by
  have h1 : 2 * |y| ≤ y ^ 2 + 1 := by nlinarith [sq_abs y, sq_nonneg (|y| - 1)]
  have h2 : y ^ 2 + 1 ≤ Real.exp (y ^ 2) := Real.add_one_le_exp _
  have h3 : Real.exp (y ^ 2) * Real.exp (-y ^ 2) = 1 := by
    rw [← Real.exp_add]
    simp
  nlinarith [Real.exp_pos (-y ^ 2)]

lemma abs_dTd_le (x : ℝ) :
    |dTd x| ≤ ∑ j, |2 * (mixW j : ℝ) * mixK j / Real.sqrt Real.pi * mixK j| := by
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => ?_)
  set c := 2 * (mixW j : ℝ) * mixK j / Real.sqrt Real.pi
  set k := (mixK j : ℝ)
  calc
    _ = |c * k| * (2 * |k * x| * Real.exp (-(k * x) ^ 2)) := by
      rw [show c * Real.exp (-(k ^ 2 * x ^ 2)) * -(2 * k ^ 2 * x) =
          -(c * k) * (2 * (k * x) * Real.exp (-(k * x) ^ 2)) by rw [mul_pow]; ring,
        ]
      simp only [abs_mul, abs_neg, abs_two, Real.abs_exp]
    _ ≤ _ := mul_le_of_le_one_right (abs_nonneg _) (two_abs_mul_exp_neg_sq_le _)

lemma mixR_pos (j : Fin 3) {v : ℝ} (hv : 0 ≤ v) : 0 < mixR j v := by
  unfold mixR
  positivity

lemma hasDerivAt_mixR (j : Fin 3) (v : ℝ) : HasDerivAt (mixR j) (2 * (mixK j : ℝ) ^ 2) v := by
  have h := ((hasDerivAt_id' v).const_mul (2 * (mixK j : ℝ) ^ 2)).const_add 1
  rw [mul_one] at h
  exact h

/-- (14): M_v is the variance derivative of M. -/
lemma hasDerivAt_mixM (μ : ℝ) {v : ℝ} (hv : 0 ≤ v) : HasDerivAt (mixM μ) (mixMv μ v) v := by
  have h := HasDerivAt.fun_sum (u := Finset.univ) fun j _ =>
    ((hasDerivAt_erf _).comp v ((hasDerivAt_const v ((mixK j : ℝ) * μ)).fun_div
      ((hasDerivAt_mixR j v).sqrt (mixR_pos j hv).ne') (Real.sqrt_pos.mpr (mixR_pos j hv)).ne')).const_mul
      (mixW j : ℝ)
  convert h using 1
  · rfl
  unfold mixMv mixGj
  rw [← Finset.sum_neg_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  have hr := mixR_pos j hv
  have hs := Real.sqrt_pos.mpr hr
  have hπ : 0 < Real.sqrt Real.pi := Real.sqrt_pos.mpr Real.pi_pos
  rw [div_pow, mul_pow, Real.sq_sqrt hr.le]
  field_simp
  ring

/-- (15): G_v is the variance derivative of G. -/
lemma hasDerivAt_mixG (μ : ℝ) {v : ℝ} (hv : 0 ≤ v) : HasDerivAt (mixG μ) (mixGv μ v) v := by
  have h := HasDerivAt.fun_sum (u := Finset.univ) fun j _ =>
    ((hasDerivAt_const v (2 * (mixW j : ℝ) * mixK j / Real.sqrt Real.pi)).fun_div
      ((hasDerivAt_mixR j v).sqrt (mixR_pos j hv).ne') (Real.sqrt_pos.mpr (mixR_pos j hv)).ne').fun_mul
      ((hasDerivAt_const v ((mixK j : ℝ) ^ 2 * μ ^ 2)).fun_div (hasDerivAt_mixR j v)
        (mixR_pos j hv).ne').fun_neg.exp
  convert h using 1
  · rfl
  unfold mixGv mixGj
  refine Finset.sum_congr rfl fun j _ => ?_
  have hr := mixR_pos j hv
  have hs := Real.sqrt_pos.mpr hr
  have hπ : 0 < Real.sqrt Real.pi := Real.sqrt_pos.mpr Real.pi_pos
  rw [Real.sq_sqrt hr.le]
  field_simp
  ring

lemma hasDerivAt_innerV (b s u : ℝ) : HasDerivAt (fun t => innerV b t u) (innerV' b s u) s := by
  unfold innerV innerV'
  convert (((hasDerivAt_id' s).fun_pow 2).const_mul b).mul_const (d u ^ 2) using 1
  simp only [Nat.cast_ofNat, Nat.add_one_sub_one, pow_one, mul_one]
  ring

/-! ### Replacement inside the column law -/

attribute [local fun_prop] continuous_tanh continuous_d continuous_u

/-- A true activation g₁ and its approximation g₂: C¹, with bounded values and derivatives, within tol. -/
structure ApproxPair (g₁ g₁' g₂ g₂' : ℝ → ℝ) : Prop where
  deriv₁ : ∀ x, HasDerivAt g₁ (g₁' x) x
  deriv₂ : ∀ x, HasDerivAt g₂ (g₂' x) x
  cont₁ : Continuous g₁'
  cont₂ : Continuous g₂'
  bound : ∃ B, ∀ x, |g₁ x| ≤ B ∧ |g₂ x| ≤ B ∧ |g₁' x| ≤ B ∧ |g₂' x| ≤ B
  close : ∀ x, |g₁ x - g₂ x| ≤ tol

lemma u_apply (s x z : ℝ) : u s (x, z) = x + s * (d x * Real.sqrt beta) * z := by
  simp only [u]
  ring

lemma integrable_column {f : ℝ × ℝ → ℝ} (hf : Continuous f) {B : ℝ} (hb : ∀ w, |f w| ≤ B) :
    Integrable f columnLaw := integrable_bounded hf.aestronglyMeasurable hb

lemma integrable_column_slope {f : ℝ × ℝ → ℝ} (hf : Continuous f) {B : ℝ}
    (hb : ∀ w, |f w| ≤ B * |Real.sqrt beta * w.2|) : Integrable f columnLaw :=
  (integrable_abs_B.const_mul B).mono' hf.aestronglyMeasurable (Eventually.of_forall hb)

lemma weight_bound {ω : ℝ → ℝ} (hω1 : ∀ x, |ω x| ≤ 1) {a B : ℝ} (ha : |a| ≤ B) (x : ℝ) :
    |ω x * a| ≤ B := by
  rw [abs_mul]
  exact (mul_le_of_le_one_left (abs_nonneg _) (hω1 x)).trans ha

lemma slope_bound {ω : ℝ → ℝ} (hω1 : ∀ x, |ω x| ≤ 1) {a B : ℝ} (ha : |a| ≤ B) (w : ℝ × ℝ) :
    |ω w.1 * (d w.1 * Real.sqrt beta * w.2) * a| ≤ B * |Real.sqrt beta * w.2| := by
  have hd : |d w.1 * Real.sqrt beta * w.2| ≤ |Real.sqrt beta * w.2| := by
    rw [mul_assoc, abs_mul, abs_of_nonneg (d_bounds _).1]
    exact mul_le_of_le_one_left (abs_nonneg _) (d_bounds _).2
  rw [abs_mul, abs_mul, mul_comm]
  exact mul_le_mul ha ((mul_le_of_le_one_left (abs_nonneg _) (hω1 _)).trans hd) (by positivity)
    ((abs_nonneg _).trans ha)

/-- Fubini: a column integral of ω(U) g(u) is the U-average of ω times the Gaussian smoothing of g. -/
lemma column_fubini {g : ℝ → ℝ} (hg : Continuous g) {B : ℝ} (hb : ∀ x, |g x| ≤ B) {ω : ℝ → ℝ}
    (hω : Continuous ω) (hω1 : ∀ x, |ω x| ≤ 1) (s : ℝ) :
    (∫ w, ω w.1 * g (u s w) ∂columnLaw) =
      ∫ x, ω x * ∫ z, g (x + s * (d x * Real.sqrt beta) * z) ∂γ ∂γ := by
  rw [integral_prod _ (integrable_column (by fun_prop) fun w => weight_bound hω1 (hb _) w.1)]
  congr 1
  funext x
  rw [← integral_const_mul]
  simp only [u_apply]

/-- Fubini for the slope integrand: the inner integral is the step derivative M′ of the smoothing. -/
lemma column_fubini_deriv {g g' : ℝ → ℝ} (hg : ∀ x, HasDerivAt g (g' x) x) (hc : Continuous g')
    {B : ℝ} (hA : ∀ x, |g x| ≤ B) (hB : ∀ x, |g' x| ≤ B) {ω : ℝ → ℝ} (hω : Continuous ω)
    (hω1 : ∀ x, |ω x| ≤ 1) {s : ℝ} {M' : ℝ → ℝ}
    (hM : ∀ x, HasDerivAt (fun t => ∫ z, g (x + t * (d x * Real.sqrt beta) * z) ∂γ) (M' x) s) :
    (∫ w, ω w.1 * (d w.1 * Real.sqrt beta * w.2) * g' (u s w) ∂columnLaw) = ∫ x, ω x * M' x ∂γ := by
  rw [integral_prod _ (integrable_column_slope (by fun_prop) (fun w => slope_bound hω1 (hB (u s w)) w))]
  congr 1
  funext x
  rw [← (hasDerivAt_smooth hg hc hA hB x (d x * Real.sqrt beta) s).unique (hM x), ← integral_const_mul]
  congr 1
  funext z
  rw [u_apply]
  ring

/-- The value column: replacing g₁ by g₂ under the weight ω costs tol E|ω|. -/
lemma column_value_gap {g₁ g₁' g₂ g₂' : ℝ → ℝ} (hp : ApproxPair g₁ g₁' g₂ g₂') {ω : ℝ → ℝ}
    (hω : Continuous ω) (hω1 : ∀ x, |ω x| ≤ 1) (s : ℝ) :
    |(∫ w, ω w.1 * g₁ (u s w) ∂columnLaw) - ∫ w, ω w.1 * g₂ (u s w) ∂columnLaw| ≤
      tol * ∫ x, |ω x| ∂γ := by
  obtain ⟨B, hB⟩ := hp.bound
  have hc₁ := continuous_of_hasDerivAt hp.deriv₁
  have hc₂ := continuous_of_hasDerivAt hp.deriv₂
  rw [← integral_sub (integrable_column (by fun_prop) fun w => weight_bound hω1 (hB _).1 w.1)
    (integrable_column (by fun_prop) fun w => weight_bound hω1 (hB _).2.1 w.1)]
  calc
    _ ≤ ∫ w, tol * |ω w.1| ∂columnLaw := norm_integral_le_of_norm_le
        (f := fun w => ω w.1 * g₁ (u s w) - ω w.1 * g₂ (u s w))
        ((integrable_column (by fun_prop) fun w => by rw [abs_abs]; exact hω1 w.1).const_mul tol)
        (Eventually.of_forall fun w => by
          rw [Real.norm_eq_abs, ← mul_sub, abs_mul, mul_comm]
          exact mul_le_mul_of_nonneg_right (hp.close _) (abs_nonneg _))
    _ = _ := by
      rw [integral_const_mul, integral_fun_fst (μ := γ) (ν := γ) (fun x => |ω x|)]
      simp only [probReal_univ, one_smul]

/-- The derivative column: by (17)–(18), replacing g₁′ by g₂′ in the slope integrand costs tol E|ω| / s. -/
lemma column_deriv_gap {g₁ g₁' g₂ g₂' : ℝ → ℝ} (hp : ApproxPair g₁ g₁' g₂ g₂') {ω : ℝ → ℝ}
    (hω : Continuous ω) (hω1 : ∀ x, |ω x| ≤ 1) {s : ℝ} (hs : 0 < s) :
    |(∫ w, ω w.1 * (d w.1 * Real.sqrt beta * w.2) * g₁' (u s w) ∂columnLaw) -
      ∫ w, ω w.1 * (d w.1 * Real.sqrt beta * w.2) * g₂' (u s w) ∂columnLaw| ≤
      tol * (∫ x, |ω x| ∂γ) / s := by
  obtain ⟨B, hB⟩ := hp.bound
  have hc₁ := hp.cont₁
  have hc₂ := hp.cont₂
  have hd : ∀ x, |g₁' x - g₂' x| ≤ B + B := fun x =>
    (abs_sub _ _).trans (add_le_add (hB x).2.2.1 (hB x).2.2.2)
  have hv : ∀ x, |g₁ x - g₂ x| ≤ B + B := fun x =>
    (abs_sub _ _).trans (add_le_add (hB x).1 (hB x).2.1)
  rw [← integral_sub (integrable_column_slope (by fun_prop) (fun w => slope_bound hω1 (hB (u s w)).2.2.1 w))
    (integrable_column_slope (by fun_prop) (fun w => slope_bound hω1 (hB (u s w)).2.2.2 w))]
  have hf : Integrable (fun w : ℝ × ℝ =>
      ω w.1 * (d w.1 * Real.sqrt beta * w.2) * (g₁' (u s w) - g₂' (u s w))) columnLaw :=
    integrable_column_slope (by fun_prop) (fun w => slope_bound hω1 (hd (u s w)) w)
  set I : ℝ → ℝ := fun x => ∫ z, d x * Real.sqrt beta * z *
    (g₁' (x + s * (d x * Real.sqrt beta) * z) - g₂' (x + s * (d x * Real.sqrt beta) * z)) ∂γ
  have he : (∫ w, (ω w.1 * (d w.1 * Real.sqrt beta * w.2) * g₁' (u s w) -
      ω w.1 * (d w.1 * Real.sqrt beta * w.2) * g₂' (u s w)) ∂columnLaw) = ∫ x, ω x * I x ∂γ := by
    calc
      _ = ∫ w, ω w.1 * (d w.1 * Real.sqrt beta * w.2) * (g₁' (u s w) - g₂' (u s w)) ∂columnLaw := by
        congr 1
        funext w
        ring
      _ = _ := by
        rw [integral_prod _ hf]
        congr 1
        funext x
        rw [← integral_const_mul]
        congr 1
        funext z
        simp only [u_apply]
        ring
  rw [he]
  calc
    _ ≤ ∫ x, tol / s * |ω x| ∂γ := by
      refine norm_integral_le_of_norm_le (f := fun x => ω x * I x)
        ((integrable_bounded (B := 1) (by fun_prop : Continuous fun x => |ω x|).aestronglyMeasurable
          fun x => by rw [abs_abs]; exact hω1 x).const_mul _) (Eventually.of_forall fun x => ?_)
      rw [Real.norm_eq_abs, abs_mul, mul_comm]
      exact mul_le_mul_of_nonneg_right (smooth_deriv_bound (fun y => (hp.deriv₁ y).sub (hp.deriv₂ y))
        (hc₁.sub hc₂) hv hd hp.close x _ hs) (abs_nonneg _)
    _ = _ := by
      rw [integral_const_mul]
      ring

/-! ### The two approximation pairs and the convolution identities along the step -/

lemma tol_nonneg : 0 ≤ tol := by norm_num [tol]

lemma abs_le_of_close {a b B : ℝ} (ha : |a| ≤ B) (h : |a - b| ≤ tol) : |b| ≤ B + tol := by
  have := abs_sub_abs_le_abs_sub b a
  rw [abs_sub_comm] at this
  linarith

lemma abs_d_le (x : ℝ) : |d x| ≤ 1 := by
  rw [abs_of_nonneg (d_bounds x).1]
  exact (d_bounds x).2

/-- tanh against φ̃, with derivatives d and d̃. -/
lemma tanh_pair (hA : ApproxBound) : ApproxPair Real.tanh d phiT dT where
  deriv₁ := hasDerivAt_tanh
  deriv₂ := hasDerivAt_phiT
  cont₁ := continuous_d
  cont₂ := continuous_of_hasDerivAt hasDerivAt_dT
  bound := ⟨1 + tol, fun x => by
    have ht := (Real.abs_tanh_lt_one x).le
    refine ⟨by linarith [tol_nonneg], abs_le_of_close ht (hA x).1, by linarith [abs_d_le x, tol_nonneg],
      abs_le_of_close (abs_d_le x) (hA x).2⟩⟩
  close x := (hA x).1

/-- d against d̃, with derivatives d′ = −2 tanh d and d̃′. -/
lemma d_pair (hA : ApproxBound) : ApproxPair d (fun x => -2 * Real.tanh x * d x) dT dTd where
  deriv₁ := hasDerivAt_d
  deriv₂ := hasDerivAt_dT
  cont₁ := by fun_prop
  cont₂ := by
    unfold dTd
    fun_prop
  bound := by
    set S := ∑ j, |2 * (mixW j : ℝ) * mixK j / Real.sqrt Real.pi * mixK j|
    have hS : 0 ≤ S := Finset.sum_nonneg fun j _ => abs_nonneg _
    refine ⟨2 + tol + S, fun x => ⟨?_, ?_, ?_, ?_⟩⟩
    · linarith [abs_d_le x, tol_nonneg]
    · linarith [abs_le_of_close (abs_d_le x) (hA x).2]
    · have h : |-2 * Real.tanh x * d x| ≤ 2 := by
        rw [abs_mul, abs_mul, abs_neg, abs_two]
        nlinarith [(Real.abs_tanh_lt_one x).le, abs_d_le x, abs_nonneg (Real.tanh x), abs_nonneg (d x)]
      linarith [tol_nonneg]
    · linarith [abs_dTd_le x, tol_nonneg]
  close x := (hA x).2

lemma integral_abs_scale (f : ℝ → ℝ) (a c : ℝ) :
    (∫ z, f (a + |c| * z) ∂γ) = ∫ z, f (a + c * z) ∂γ := by
  rcases abs_choice c with h | h
  · rw [h]
  · rw [h, ← gamma_reflection.integral_comp measurableEmbedding_neg (fun z => f (a + c * z))]
    simp only [neg_mul, mul_neg]

lemma innerV_nonneg (t x : ℝ) : 0 ≤ innerV beta t x := by
  have := beta_pos
  unfold innerV
  positivity

lemma sqrt_innerV (t x : ℝ) : Real.sqrt (innerV beta t x) = |t * (d x * Real.sqrt beta)| := by
  rw [← Real.sqrt_sq_eq_abs, mul_pow, mul_pow, Real.sq_sqrt beta_pos.le]
  unfold innerV
  ring_nf

/-- (13) along the step: E φ̃(U + t d(U) √β Z) = M(U, v_t(U)) and E d̃(U + t d(U) √β Z) = G(U, v_t(U)). -/
lemma conv_step (hC : ConvIdentities) (x t : ℝ) :
    (∫ z, phiT (x + t * (d x * Real.sqrt beta) * z) ∂γ) = mixM x (innerV beta t x) ∧
      (∫ z, dT (x + t * (d x * Real.sqrt beta) * z) ∂γ) = mixG x (innerV beta t x) := by
  rw [← integral_abs_scale phiT, ← integral_abs_scale dT, ← sqrt_innerV]
  exact hC x _ (innerV_nonneg t x)

lemma hasDerivAt_conv_M (hC : ConvIdentities) (x s : ℝ) :
    HasDerivAt (fun t => ∫ z, phiT (x + t * (d x * Real.sqrt beta) * z) ∂γ)
      (mixMv x (innerV beta s x) * innerV' beta s x) s := by
  rw [show (fun t => ∫ z, phiT (x + t * (d x * Real.sqrt beta) * z) ∂γ) = fun t => mixM x (innerV beta t x)
    from funext fun t => (conv_step hC x t).1]
  exact (hasDerivAt_mixM x (innerV_nonneg s x)).comp s (hasDerivAt_innerV beta s x)

lemma hasDerivAt_conv_G (hC : ConvIdentities) (x s : ℝ) :
    HasDerivAt (fun t => ∫ z, dT (x + t * (d x * Real.sqrt beta) * z) ∂γ)
      (mixGv x (innerV beta s x) * innerV' beta s x) s := by
  rw [show (fun t => ∫ z, dT (x + t * (d x * Real.sqrt beta) * z) ∂γ) = fun t => mixG x (innerV beta t x)
    from funext fun t => (conv_step hC x t).2]
  exact (hasDerivAt_mixG x (innerV_nonneg s x)).comp s (hasDerivAt_innerV beta s x)

/-! ### The ledger -/

lemma mean_abs_tanh_le : (∫ x, |Real.tanh x| ∂γ) ≤ Real.sqrt q :=
  (le_abs_self _).trans (Real.abs_le_sqrt (mean_abs_sq_le
    (MemLp.of_bound continuous_tanh.aestronglyMeasurable 1
      (Eventually.of_forall fun x => (Real.abs_tanh_lt_one x).le))))

lemma integral_d_eq : (∫ x, d x ∂γ) = 1 - q := by
  unfold d
  rw [integral_sub (integrable_const _) (integrable_tanh_sq (μ := γ) (h := fun x => x) measurable_id)]
  simp [q]

lemma mean_abs_d : (∫ x, |d x| ∂γ) = 1 - q := by
  rw [← integral_d_eq]
  exact integral_congr_ae (Eventually.of_forall fun x => abs_of_nonneg (d_bounds x).1)

lemma abs_tanh_weight (x : ℝ) : |Real.tanh x| ≤ 1 := (Real.abs_tanh_lt_one x).le

lemma abs_tanh_le_abs (x : ℝ) : |Real.tanh x| ≤ |x| := by
  simpa using tanh_lipschitz x 0

lemma abs_neg_one_weight (_ : ℝ) : |(-1 : ℝ)| ≤ 1 := by norm_num

lemma mean_abs_neg_one : (∫ _ : ℝ, |(-1 : ℝ)| ∂γ) = 1 := by simp

/-- The value column of (16). -/
theorem ledger_value (hA : ApproxBound) (hC : ConvIdentities) : LedgerValue := by
  intro s
  obtain ⟨Bt, hBt⟩ := (tanh_pair hA).bound
  obtain ⟨Bd, hBd⟩ := (d_pair hA).bound
  have hφ := continuous_of_hasDerivAt hasDerivAt_phiT
  have hdT := continuous_of_hasDerivAt hasDerivAt_dT
  refine ⟨?_, ?_, ?_⟩
  · have e : Ct beta s = ∫ w, Real.tanh w.1 * phiT (u s w) ∂columnLaw := by
      rw [column_fubini hφ (fun x => (hBt x).2.1) continuous_tanh abs_tanh_weight s]
      unfold Ct
      exact integral_congr_ae (Eventually.of_forall fun x => by simp only [cInt, (conv_step hC x s).1])
    rw [e]
    exact (column_value_gap (tanh_pair hA) continuous_tanh abs_tanh_weight s).trans
      (mul_le_mul_of_nonneg_left mean_abs_tanh_le tol_nonneg)
  · have e1 : Q s = 1 + ∫ w, -1 * d (u s w) ∂columnLaw := by
      have hi : Integrable (fun w => X s w ^ 2) columnLaw := integrable_tanh_sq (continuous_u s).measurable
      have h : (∫ w, -1 * d (u s w) ∂columnLaw) = Q s - 1 := by
        calc
          _ = ∫ w, (X s w ^ 2 - 1) ∂columnLaw :=
            integral_congr_ae (Eventually.of_forall fun w => by simp only [X, d]; ring)
          _ = Q s - 1 := by
            rw [integral_sub hi (integrable_const 1)]
            simp [Q]
      linarith
    have e2 : Qt beta s = 1 + ∫ w, -1 * dT (u s w) ∂columnLaw := by
      rw [column_fubini (ω := fun _ => (-1 : ℝ)) hdT (fun x => (hBd x).2.1) continuous_const
        abs_neg_one_weight s]
      unfold Qt
      rw [sub_eq_add_neg, ← integral_neg]
      congr 1
      exact integral_congr_ae (Eventually.of_forall fun x => by
        simp only [qInt, (conv_step hC x s).2]
        ring)
    rw [e1, e2, add_sub_add_left_eq_sub]
    have h := column_value_gap (d_pair hA) (ω := fun _ => (-1 : ℝ)) continuous_const abs_neg_one_weight s
    rwa [mean_abs_neg_one, mul_one] at h
  · have e : Dt beta s = ∫ w, d w.1 * dT (u s w) ∂columnLaw := by
      rw [column_fubini hdT (fun x => (hBd x).2.1) continuous_d abs_d_le s]
      unfold Dt
      exact integral_congr_ae (Eventually.of_forall fun x => by simp only [dInt, (conv_step hC x s).2])
    rw [e, ← mean_abs_d]
    exact column_value_gap (d_pair hA) continuous_d abs_d_le s

/-- The derivative column of (16). -/
theorem ledger_deriv (hA : ApproxBound) (hC : ConvIdentities) : LedgerDeriv := by
  intro s hs
  obtain ⟨Bt, hBt⟩ := (tanh_pair hA).bound
  obtain ⟨Bd, hBd⟩ := (d_pair hA).bound
  refine ⟨?_, ?_, ?_⟩
  · have e1 : C' s = ∫ w, Real.tanh w.1 * (d w.1 * Real.sqrt beta * w.2) * d (u s w) ∂columnLaw := by
      unfold C'
      exact integral_congr_ae (Eventually.of_forall fun w => by
        simp only [cSlope, uSlope]
        ring)
    have e2 : Ct' beta s =
        ∫ w, Real.tanh w.1 * (d w.1 * Real.sqrt beta * w.2) * dT (u s w) ∂columnLaw := by
      rw [column_fubini_deriv hasDerivAt_phiT (tanh_pair hA).cont₂ (fun x => (hBt x).2.1)
        (fun x => (hBt x).2.2.2) continuous_tanh abs_tanh_weight (hasDerivAt_conv_M hC · s)]
      unfold Ct'
      exact integral_congr_ae (Eventually.of_forall fun x => by
        simp only [cInt']
        ring)
    rw [e1, e2]
    exact (column_deriv_gap (tanh_pair hA) continuous_tanh abs_tanh_weight hs).trans
      (div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left mean_abs_tanh_le tol_nonneg) hs.le)
  · have e1 : Q' s = ∫ w, -1 * (d w.1 * Real.sqrt beta * w.2) * (-2 * Real.tanh (u s w) * d (u s w))
        ∂columnLaw := by
      unfold Q'
      exact integral_congr_ae (Eventually.of_forall fun w => by
        simp only [qSlope, uSlope, X]
        ring)
    have e2 : Qt' beta s = ∫ w, -1 * (d w.1 * Real.sqrt beta * w.2) * dTd (u s w) ∂columnLaw := by
      rw [column_fubini_deriv (ω := fun _ => (-1 : ℝ)) hasDerivAt_dT (d_pair hA).cont₂
        (fun x => (hBd x).2.1) (fun x => (hBd x).2.2.2) continuous_const abs_neg_one_weight
        (hasDerivAt_conv_G hC · s)]
      unfold Qt'
      exact integral_congr_ae (Eventually.of_forall fun x => by
        simp only [qInt']
        ring)
    rw [e1, e2]
    have h := column_deriv_gap (d_pair hA) (ω := fun _ => (-1 : ℝ)) continuous_const abs_neg_one_weight hs
    rwa [mean_abs_neg_one, mul_one] at h
  · have e1 : D' s = ∫ w, d w.1 * (d w.1 * Real.sqrt beta * w.2) * (-2 * Real.tanh (u s w) * d (u s w))
        ∂columnLaw := by
      unfold D'
      exact integral_congr_ae (Eventually.of_forall fun w => by
        simp only [dSlope, uSlope]
        ring)
    have e2 : Dt' beta s = ∫ w, d w.1 * (d w.1 * Real.sqrt beta * w.2) * dTd (u s w) ∂columnLaw := by
      rw [column_fubini_deriv hasDerivAt_dT (d_pair hA).cont₂ (fun x => (hBd x).2.1)
        (fun x => (hBd x).2.2.2) continuous_d abs_d_le (hasDerivAt_conv_G hC · s)]
      unfold Dt'
      exact integral_congr_ae (Eventually.of_forall fun x => by
        simp only [dInt']
        ring)
    rw [e1, e2, ← mean_abs_d]
    exact column_deriv_gap (d_pair hA) continuous_d abs_d_le hs

/-! ### The endpoint output (19) -/

attribute [local fun_prop] continuous_H

lemma continuous_Y (s : ℝ) : Continuous (Y s) := by
  unfold Y R
  fun_prop

lemma sigmaSq_nonneg (s : ℝ) : 0 ≤ sigmaSq s := by
  rw [sigmaSq, ← residualL2_norm_sq]
  positivity

lemma abs_mul_mul_le {c e a B : ℝ} (he : |e| ≤ 1) (ha : |a| ≤ B) : |c * e * a| ≤ |c| * B := by
  rw [abs_mul, abs_mul, mul_assoc]
  exact mul_le_mul_of_nonneg_left ((mul_le_of_le_one_left (abs_nonneg _) he).trans ha) (abs_nonneg _)

/-- The outer integrand with activations a (for d) and b (for tanh) at the outer Gaussian Y. -/
lemma integrable_outer (s : ℝ) {a b : ℝ → ℝ} (ha : Continuous a) (hb : Continuous b) {B : ℝ}
    (hab : ∀ x, |a x| ≤ B ∧ |b x| ≤ B) :
    Integrable (fun w : ℝ × ℝ => J s * d (H w.1) * a (Y s w) + s * Real.tanh (H w.1) * b (Y s w))
      columnLaw := by
  have hY := continuous_Y s
  exact integrable_column (by fun_prop) fun w => (abs_add_le _ _).trans
    (add_le_add (abs_mul_mul_le (abs_d_le _) (hab _).1) (abs_mul_mul_le (abs_tanh_weight _) (hab _).2))

/-- The endpoint replacement error (19). -/
theorem outer_bound (hA : ApproxBound) (hC : ConvIdentities) : OuterBound := by
  intro s
  obtain ⟨B, hB⟩ := (tanh_pair hA).bound
  have hφ := continuous_of_hasDerivAt hasDerivAt_phiT
  have hdT := continuous_of_hasDerivAt hasDerivAt_dT
  have hf := integrable_outer s continuous_d continuous_tanh fun x => ⟨(hB x).2.2.1, (hB x).1⟩
  have hg := integrable_outer s hdT hφ fun x => ⟨(hB x).2.2.2, (hB x).2.1⟩
  have hout : Fout s q (C s) (D s) (sigmaSq s) =
      ∫ w, J s * d (H w.1) * dT (Y s w) + s * Real.tanh (H w.1) * phiT (Y s w) ∂columnLaw := by
    rw [integral_prod _ hg]
    unfold Fout
    congr 1
    funext x
    have hc := hC (C s / q * H x) (R s (H x)) (add_nonneg (sigmaSq_nonneg s) (by positivity))
    have hl : Continuous fun z => C s / q * H x + Real.sqrt (R s (H x)) * z := by fun_prop
    change _ = ∫ z, J s * d (H x) * dT (C s / q * H x + Real.sqrt (R s (H x)) * z) +
      s * Real.tanh (H x) * phiT (C s / q * H x + Real.sqrt (R s (H x)) * z) ∂γ
    have i1 : Integrable (fun z => J s * d (H x) * dT (C s / q * H x + Real.sqrt (R s (H x)) * z)) γ :=
      (integrable_bounded (hdT.comp hl).aestronglyMeasurable fun z => (hB _).2.2.2).const_mul _
    have i2 : Integrable (fun z => s * Real.tanh (H x) * phiT (C s / q * H x + Real.sqrt (R s (H x)) * z)) γ :=
      (integrable_bounded (hφ.comp hl).aestronglyMeasurable fun z => (hB _).2.1).const_mul _
    rw [integral_add i1 i2,
      integral_const_mul, integral_const_mul, hc.1, hc.2]
    rfl
  rw [F_eq_outer, hout, ← integral_sub hf hg]
  have hi : Integrable (fun w : ℝ × ℝ => tol * |J s| + tol * |s| * Real.sqrt q * |w.1|) columnLaw :=
    (integrable_const _).add ((integrable_id_gaussian.abs.const_mul _).comp_fst γ)
  calc
    _ ≤ ∫ w : ℝ × ℝ, (tol * |J s| + tol * |s| * Real.sqrt q * |w.1|) ∂columnLaw :=
      norm_integral_le_of_norm_le (f := fun w =>
        J s * d (H w.1) * d (Y s w) + s * Real.tanh (H w.1) * Real.tanh (Y s w) -
          (J s * d (H w.1) * dT (Y s w) + s * Real.tanh (H w.1) * phiT (Y s w))) hi
        (Eventually.of_forall fun w => by
        have hH : |Real.tanh (H w.1)| ≤ Real.sqrt q * |w.1| := by
          have := abs_tanh_le_abs (H w.1)
          rwa [H, abs_mul, abs_of_nonneg (Real.sqrt_nonneg _)] at this
        have h1 := abs_mul_mul_le (c := J s) (abs_d_le (H w.1)) (hA (Y s w)).2
        have h2 : |s * Real.tanh (H w.1) * (Real.tanh (Y s w) - phiT (Y s w))| ≤
            |s| * (Real.sqrt q * |w.1|) * tol := by
          rw [abs_mul, abs_mul]
          exact mul_le_mul (mul_le_mul_of_nonneg_left hH (abs_nonneg _)) (hA _).1 (abs_nonneg _)
            (by positivity)
        rw [Real.norm_eq_abs, show J s * d (H w.1) * d (Y s w) + s * Real.tanh (H w.1) * Real.tanh (Y s w) -
          (J s * d (H w.1) * dT (Y s w) + s * Real.tanh (H w.1) * phiT (Y s w)) =
          J s * d (H w.1) * (d (Y s w) - dT (Y s w)) +
            s * Real.tanh (H w.1) * (Real.tanh (Y s w) - phiT (Y s w)) by ring]
        refine (abs_add_le _ _).trans ?_
        nlinarith)
    _ ≤ _ := by
      rw [integral_add (integrable_const _) ((integrable_id_gaussian.abs.const_mul _).comp_fst γ),
        integral_const, integral_const_mul, integral_fun_fst (μ := γ) (ν := γ) (fun x => |x|)]
      simp only [probReal_univ, one_smul]
      have h0 : 0 ≤ tol * |s| * Real.sqrt q := by
        have := tol_nonneg
        positivity
      nlinarith [mul_le_mul_of_nonneg_left gaussian_abs_le_one h0]

/-- The replacement-error ledger (16) and (19) from the approximation and the convolution identities. -/
theorem ledger (hA : ApproxBound) (hC : ConvIdentities) : LedgerValue ∧ LedgerDeriv ∧ OuterBound :=
  ⟨ledger_value hA hC, ledger_deriv hA hC, outer_bound hA hC⟩

end TensorEngine.LearningRateTransfer.Instance.Window
