import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Sqrt

/-!
Laurent–Massart χ² tails (P51 §2.2, Lemma 3): Chernoff bounds from the exact mgf `(1 - 2t)^(-D/2)` of
`χ²_D` under `Measure.pi`, with `ψ(t) ≤ D t²/(1-2t)` (upper) and `ψ(-s) ≤ D s²` (lower) as 1-d inequalities.
-/

open MeasureTheory ProbabilityTheory

namespace TensorEngine.TransposeBounds

/-- Pointwise Gaussian integrand: pdf times `exp (t x²)` is a rescaled Gaussian. -/
private lemma pdf_mul_exp {t : ℝ} (x : ℝ) :
    gaussianPDFReal 0 1 x * Real.exp (t * x ^ 2)
      = (√(2 * Real.pi))⁻¹ * Real.exp (-(1 / 2 - t) * x ^ 2) := by
  rw [gaussianPDFReal_def]
  simp only [NNReal.coe_one, mul_one, sub_zero]
  rw [mul_assoc, ← Real.exp_add]
  congr 2
  ring

private lemma integrable_exp_sq {t : ℝ} (ht : t < 1 / 2) :
    Integrable (fun x : ℝ => Real.exp (t * x ^ 2)) (gaussianReal 0 1) := by
  have h : Integrable (fun x : ℝ => gaussianPDFReal 0 1 x • Real.exp (t * x ^ 2)) := by
    simp_rw [smul_eq_mul, pdf_mul_exp]
    exact (integrable_exp_neg_mul_sq (by linarith)).const_mul _
  rw [gaussianReal_of_var_ne_zero _ one_ne_zero]
  refine (integrable_withDensity_iff_integrable_smul' (measurable_gaussianPDF 0 1)
    (ae_of_all _ fun _ => gaussianPDF_lt_top)).2 ?_
  simpa [gaussianPDF, ENNReal.toReal_ofReal (gaussianPDFReal_nonneg _ _ _)] using h

/-- The mgf of `Z²` for `Z ~ N(0,1)`. -/
private lemma integral_exp_sq {t : ℝ} (ht : t < 1 / 2) :
    ∫ x : ℝ, Real.exp (t * x ^ 2) ∂(gaussianReal 0 1) = (1 - 2 * t) ^ (-(1 / 2 : ℝ)) := by
  rw [integral_gaussianReal_eq_integral_smul one_ne_zero]
  simp_rw [smul_eq_mul, pdf_mul_exp]
  rw [integral_const_mul, integral_gaussian]
  have h : (0 : ℝ) < 1 - 2 * t := by linarith
  rw [Real.rpow_neg h.le, ← Real.sqrt_eq_rpow, ← Real.sqrt_inv, ← Real.sqrt_inv,
    ← Real.sqrt_mul (by positivity)]
  congr 1
  field_simp

private lemma log_le_half_sub_inv {z : ℝ} (hz : 1 ≤ z) : Real.log z ≤ (z - z⁻¹) / 2 := by
  let g : ℝ → ℝ := fun z => (z - z⁻¹) / 2 - Real.log z
  have hd : ∀ x ∈ Set.Ici (1 : ℝ), HasDerivAt g (((1 + (x ^ 2)⁻¹) / 2) - x⁻¹) x := by
    intro x hx
    have hx0 : x ≠ 0 := by
      have := Set.mem_Ici.1 hx
      positivity
    have := (((hasDerivAt_id x).sub (hasDerivAt_inv hx0)).div_const 2).sub (Real.hasDerivAt_log hx0)
    convert this using 1
    · funext z
      simp [g]
    · simp
  have hmono : MonotoneOn g (Set.Ici 1) := by
    refine monotoneOn_of_deriv_nonneg (convex_Ici 1) (fun x hx => (hd x hx).continuousAt.continuousWithinAt)
      (fun x hx => (hd x (interior_subset hx)).differentiableAt.differentiableWithinAt) fun x hx => ?_
    rw [(hd x (interior_subset hx)).deriv]
    have hx1 : 1 < x := by simpa using hx
    have : 0 < x := by linarith
    have : ((1 + (x ^ 2)⁻¹) / 2) - x⁻¹ = (1 - x⁻¹) ^ 2 / 2 := by
      field_simp
      ring
    rw [this]
    positivity
  have := hmono (Set.mem_Ici.2 le_rfl) (Set.mem_Ici.2 hz) hz
  simp only [g, inv_one, sub_self, zero_div, Real.log_one] at this
  linarith

private lemma sub_sq_le_log_one_add {y : ℝ} (hy : 0 ≤ y) : y - y ^ 2 / 2 ≤ Real.log (1 + y) := by
  let g : ℝ → ℝ := fun y => Real.log (1 + y) - y + y ^ 2 / 2
  have hd : ∀ x ∈ Set.Ici (0 : ℝ), HasDerivAt g ((1 + x)⁻¹ - 1 + x) x := by
    intro x hx
    have hx0 : 1 + x ≠ 0 := by
      have := Set.mem_Ici.1 hx
      positivity
    have h1 : HasDerivAt (fun y : ℝ => 1 + y) 1 x := (hasDerivAt_id x).const_add 1
    have := (((h1.log hx0).sub (hasDerivAt_id x)).add ((hasDerivAt_pow 2 x).div_const 2))
    convert this using 1
    · funext z
      simp [g]
    · simp
  have hmono : MonotoneOn g (Set.Ici 0) := by
    refine monotoneOn_of_deriv_nonneg (convex_Ici 0) (fun x hx => (hd x hx).continuousAt.continuousWithinAt)
      (fun x hx => (hd x (interior_subset hx)).differentiableAt.differentiableWithinAt) fun x hx => ?_
    rw [(hd x (interior_subset hx)).deriv]
    have hx1 : 0 < x := by simpa using hx
    have : (1 + x)⁻¹ - 1 + x = x ^ 2 / (1 + x) := by
      field_simp
      ring
    rw [this]
    positivity
  have := hmono (Set.mem_Ici.2 le_rfl) (Set.mem_Ici.2 hy) hy
  simp only [g, add_zero, Real.log_one, zero_sub, neg_zero, ne_eq, OfNat.ofNat_ne_zero,
    not_false_eq_true, zero_pow, zero_div] at this
  linarith

private noncomputable abbrev chiLaw (D : ℕ) : Measure (Fin D → ℝ) :=
  Measure.pi fun _ => gaussianReal 0 1

private lemma chi_cgf {D : ℕ} {t : ℝ} (ht : t < 1 / 2) :
    Integrable (fun z : Fin D → ℝ => Real.exp (t * ∑ i, z i ^ 2)) (chiLaw D) ∧
      cgf (fun z : Fin D → ℝ => ∑ i, z i ^ 2) (chiLaw D) t = -(D / 2) * Real.log (1 - 2 * t) := by
  have hind : iIndepFun (fun (i : Fin D) (z : Fin D → ℝ) => z i ^ 2) (chiLaw D) :=
    iIndepFun_pi (X := fun _ (y : ℝ) => y ^ 2) fun _ => (measurable_id.pow_const 2).aemeasurable
  have hm : ∀ i : Fin D, Measurable fun z : Fin D → ℝ => z i ^ 2 :=
    fun i => (measurable_pi_apply i).pow_const 2
  have hint : ∀ i : Fin D, Integrable (fun z : Fin D → ℝ => Real.exp (t * z i ^ 2)) (chiLaw D) :=
    fun i => (measurePreserving_eval (fun _ : Fin D => gaussianReal 0 1) i).integrable_comp_of_integrable
      (integrable_exp_sq ht)
  have hsum : (∑ i : Fin D, fun z : Fin D → ℝ => z i ^ 2) = fun z => ∑ i, z i ^ 2 := by
    funext z
    simp [Finset.sum_apply]
  have h1 := hind.integrable_exp_mul_sum (t := t) hm (s := Finset.univ) fun i _ => hint i
  have h2 := hind.cgf_sum (t := t) hm (s := Finset.univ) fun i _ => hint i
  rw [hsum] at h1 h2
  refine ⟨h1, h2.trans ?_⟩
  have hc : ∀ i : Fin D, cgf (fun z : Fin D → ℝ => z i ^ 2) (chiLaw D) t
      = -(1 / 2) * Real.log (1 - 2 * t) := by
    intro i
    have : mgf (fun z : Fin D → ℝ => z i ^ 2) (chiLaw D) t = (1 - 2 * t) ^ (-(1 / 2 : ℝ)) := by
      rw [← integral_exp_sq ht, mgf]
      have h := integral_map (μ := chiLaw D) (φ := fun z : Fin D → ℝ => z i)
        (measurable_pi_apply i).aemeasurable (f := fun x : ℝ => Real.exp (t * x ^ 2))
        (by fun_prop)
      rw [(measurePreserving_eval (fun _ : Fin D => gaussianReal 0 1) i).map_eq] at h
      exact h.symm
    rw [cgf, this, Real.log_rpow (by linarith)]
  simp_rw [hc]
  simp
  ring

private lemma upper_exponent {c w : ℝ} (hc : 0 < c) (hw : 0 ≤ w) :
    -(w / (c + 2 * w)) * (c ^ 2 + 2 * (c * w) + 2 * w ^ 2)
      + -(c ^ 2 / 2) * Real.log (c / (c + 2 * w)) ≤ -w ^ 2 := by
  have hcw : 0 < c + 2 * w := by linarith
  have hz : 1 ≤ (c + 2 * w) / c := by
    rw [le_div_iff₀ hc]
    linarith
  have hl := log_le_half_sub_inv hz
  have e : Real.log (c / (c + 2 * w)) = -Real.log ((c + 2 * w) / c) := by
    rw [← Real.log_inv, inv_div]
  rw [e]
  have h2 : c ^ 2 / 2 * Real.log ((c + 2 * w) / c)
      ≤ c ^ 2 / 2 * (((c + 2 * w) / c - ((c + 2 * w) / c)⁻¹) / 2) :=
    mul_le_mul_of_nonneg_left hl (by positivity)
  have h3 : -(w / (c + 2 * w)) * (c ^ 2 + 2 * (c * w) + 2 * w ^ 2)
      + c ^ 2 / 2 * (((c + 2 * w) / c - ((c + 2 * w) / c)⁻¹) / 2) = -w ^ 2 := by
    field_simp
    ring
  linarith

private lemma lower_exponent {c w : ℝ} (hc : 0 < c) (hw : 0 ≤ w) :
    (w / c) * (c ^ 2 - 2 * (c * w)) + -(c ^ 2 / 2) * Real.log (1 + 2 * (w / c)) ≤ -w ^ 2 := by
  have hl := sub_sq_le_log_one_add (y := 2 * (w / c)) (by positivity)
  have h2 : c ^ 2 / 2 * (2 * (w / c) - (2 * (w / c)) ^ 2 / 2) ≤ c ^ 2 / 2 * Real.log (1 + 2 * (w / c)) :=
    mul_le_mul_of_nonneg_left hl (by positivity)
  have h3 : (w / c) * (c ^ 2 - 2 * (c * w)) - c ^ 2 / 2 * (2 * (w / c) - (2 * (w / c)) ^ 2 / 2)
      = -w ^ 2 := by
    field_simp
    ring
  linarith

private lemma measure_le_of_real {D : ℕ} {s : Set (Fin D → ℝ)} {r : ℝ}
    (h : (chiLaw D).real s ≤ r) : chiLaw D s ≤ ENNReal.ofReal r := by
  rw [← ENNReal.ofReal_toReal (measure_ne_top (chiLaw D) s)]
  exact ENNReal.ofReal_le_ofReal h

/-- Small ball at radius exp(-t) √D. Unlike the additive lower tail this buys a factor
    exp(-t) per coordinate, enough for a fine net even just below aspect one. -/
theorem chi_sq_small (D : ℕ) (t : ℝ) :
    (Measure.pi fun _ : Fin D => gaussianReal 0 1)
      {z | ∑ i, z i ^ 2 ≤ Real.exp (-t) ^ 2 * D} ≤ ENNReal.ofReal (Real.exp ((1/2 - t) * D)) := by
  let s := -Real.exp (2*t) / 2
  have hs : s ≤ 0 := by
    unfold s
    linarith [Real.exp_pos (2*t)]
  obtain ⟨hint, hcgf⟩ := chi_cgf (D := D) (show s < 1 / 2 by linarith)
  have h := measure_le_le_exp_cgf (μ := chiLaw D) (X := fun z : Fin D → ℝ => ∑ i, z i ^ 2)
    (Real.exp (-t) ^ 2 * D) hs hint
  rw [hcgf] at h
  refine measure_le_of_real (h.trans (Real.exp_le_exp.mpr ?_))
  have hl : 2*t ≤ Real.log (1 - 2*s) := by
    rw [Real.le_log_iff_exp_le (by linarith)]
    unfold s
    linarith
  have he : Real.exp (2*t) * Real.exp (-t) ^ 2 = 1 := by
    rw [sq, ← Real.exp_add, ← Real.exp_add]
    ring_nf
    exact Real.exp_zero
  have ha : -s * (Real.exp (-t) ^ 2 * D) = (D : ℝ) / 2 := by
    unfold s
    calc
      _ = (D : ℝ) / 2 * (Real.exp (2*t) * Real.exp (-t) ^ 2) := by ring
      _ = _ := by rw [he, mul_one]
  rw [ha]
  nlinarith [mul_le_mul_of_nonneg_left hl (Nat.cast_nonneg D : (0 : ℝ) ≤ D)]

/-- Laurent–Massart upper tail of `χ²_D` (P51 §2.2, Lemma 3). -/
theorem chi_sq_upper (D : ℕ) {u : ℝ} (hu : 0 ≤ u) :
    (Measure.pi fun _ : Fin D => gaussianReal 0 1)
        {z | (D : ℝ) + 2 * √(D * u) + 2 * u < ∑ i, z i ^ 2}
      ≤ ENNReal.ofReal (Real.exp (-u)) := by
  rcases Nat.eq_zero_or_pos D with rfl | hD
  · have : {z : Fin 0 → ℝ | ((0 : ℕ) : ℝ) + 2 * √(((0 : ℕ) : ℝ) * u) + 2 * u < ∑ i, z i ^ 2} = ∅ := by
      ext z
      simp only [Nat.cast_zero, zero_mul, Real.sqrt_zero, mul_zero, zero_add, Finset.univ_eq_empty,
        Finset.sum_empty, Set.mem_ofPred_eq, Set.mem_empty_iff_false, iff_false, not_lt]
      linarith
    rw [this, measure_empty]
    simp
  set c := √(D : ℝ) with hcdef
  set w := √u with hwdef
  have hc : 0 < c := Real.sqrt_pos.2 (by exact_mod_cast hD)
  have hw : 0 ≤ w := Real.sqrt_nonneg _
  have hc2 : c ^ 2 = D := Real.sq_sqrt (Nat.cast_nonneg _)
  have hw2 : w ^ 2 = u := Real.sq_sqrt hu
  have hcw : 0 < c + 2 * w := by linarith
  have ht0 : 0 ≤ w / (c + 2 * w) := by positivity
  have ht : w / (c + 2 * w) < 1 / 2 := by
    rw [div_lt_iff₀ hcw]
    linarith
  have h1t : 1 - 2 * (w / (c + 2 * w)) = c / (c + 2 * w) := by
    field_simp
    ring
  obtain ⟨hint, hcgf⟩ := chi_cgf (D := D) ht
  have hch := measure_ge_le_exp_cgf (μ := chiLaw D) (X := fun z : Fin D → ℝ => ∑ i, z i ^ 2)
    ((D : ℝ) + 2 * √(D * u) + 2 * u) ht0 hint
  rw [hcgf, h1t] at hch
  have ha : (D : ℝ) + 2 * √(D * u) + 2 * u = c ^ 2 + 2 * (c * w) + 2 * w ^ 2 := by
    rw [Real.sqrt_mul (Nat.cast_nonneg _), hc2, hw2]
  rw [ha] at hch
  have hfin : -(w / (c + 2 * w)) * (c ^ 2 + 2 * (c * w) + 2 * w ^ 2)
      + -(↑D / 2) * Real.log (c / (c + 2 * w)) ≤ -u := by
    rw [← hc2, ← hw2]
    exact upper_exponent hc hw
  have hsub : {z : Fin D → ℝ | (D : ℝ) + 2 * √(D * u) + 2 * u < ∑ i, z i ^ 2}
      ⊆ {z : Fin D → ℝ | c ^ 2 + 2 * (c * w) + 2 * w ^ 2 ≤ ∑ i, z i ^ 2} :=
    fun z hz => by
      have hz' : (D : ℝ) + 2 * √(D * u) + 2 * u < ∑ i, z i ^ 2 := hz
      show c ^ 2 + 2 * (c * w) + 2 * w ^ 2 ≤ ∑ i, z i ^ 2
      rw [← ha]
      exact hz'.le
  exact (measure_mono hsub).trans (measure_le_of_real (hch.trans (Real.exp_le_exp.2 hfin)))

/-- Laurent–Massart lower tail of `χ²_D` (P51 §2.2, Lemma 3). -/
theorem chi_sq_lower (D : ℕ) {u : ℝ} (hu : 0 ≤ u) :
    (Measure.pi fun _ : Fin D => gaussianReal 0 1)
        {z | ∑ i, z i ^ 2 < (D : ℝ) - 2 * √(D * u)}
      ≤ ENNReal.ofReal (Real.exp (-u)) := by
  rcases Nat.eq_zero_or_pos D with rfl | hD
  · have : {z : Fin 0 → ℝ | ∑ i, z i ^ 2 < ((0 : ℕ) : ℝ) - 2 * √(((0 : ℕ) : ℝ) * u)} = ∅ := by
      ext z
      simp
    rw [this, measure_empty]
    simp
  set c := √(D : ℝ) with hcdef
  set w := √u with hwdef
  have hc : 0 < c := Real.sqrt_pos.2 (by exact_mod_cast hD)
  have hw : 0 ≤ w := Real.sqrt_nonneg _
  have hc2 : c ^ 2 = D := Real.sq_sqrt (Nat.cast_nonneg _)
  have hw2 : w ^ 2 = u := Real.sq_sqrt hu
  have ht0 : -(w / c) ≤ 0 := by have : 0 ≤ w / c := by positivity
                                linarith
  have ht : -(w / c) < 1 / 2 := by linarith
  obtain ⟨hint, hcgf⟩ := chi_cgf (D := D) ht
  have hch := measure_le_le_exp_cgf (μ := chiLaw D) (X := fun z : Fin D → ℝ => ∑ i, z i ^ 2)
    ((D : ℝ) - 2 * √(D * u)) ht0 hint
  rw [hcgf] at hch
  have ha : (D : ℝ) - 2 * √(D * u) = c ^ 2 - 2 * (c * w) := by
    rw [Real.sqrt_mul (Nat.cast_nonneg _), hc2]
  have h12 : 1 - 2 * -(w / c) = 1 + 2 * (w / c) := by ring
  rw [ha, h12] at hch
  have hfin : -(-(w / c)) * (c ^ 2 - 2 * (c * w))
      + -(↑D / 2) * Real.log (1 + 2 * (w / c)) ≤ -u := by
    rw [← hc2, ← hw2, neg_neg]
    exact lower_exponent hc hw
  have hsub : {z : Fin D → ℝ | ∑ i, z i ^ 2 < (D : ℝ) - 2 * √(D * u)}
      ⊆ {z : Fin D → ℝ | ∑ i, z i ^ 2 ≤ c ^ 2 - 2 * (c * w)} :=
    fun z hz => by
      have hz' : ∑ i, z i ^ 2 < (D : ℝ) - 2 * √(D * u) := hz
      show ∑ i, z i ^ 2 ≤ c ^ 2 - 2 * (c * w)
      rw [← ha]
      exact hz'.le
  exact (measure_mono hsub).trans (measure_le_of_real (hch.trans (Real.exp_le_exp.2 hfin)))

end TensorEngine.TransposeBounds
