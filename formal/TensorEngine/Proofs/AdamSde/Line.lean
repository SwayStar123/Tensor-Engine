/- The Adam step with unit-sum rows along the diagonal line x + τ𝟙 depends on x only through
   (m₀, C₀, σ) = (Σ a x, Σ c x, Σ c (x − C₀)²): g(τ) = (m₀ + τ) / (√((τ + C₀)² + σ) + e). Its pathwise second-order
   Taylor bound (1 + 2Λ) τ² / e² follows from |m₀ + τ| ≤ Λ √((τ + C₀)² + σ): for σ > 0 the denominator never
   vanishes and |g''| ≤ (2 + 4Λ) / e²; for σ = 0 the line is φ(τ + C₀) with φ(y) = y / (|y| + e), whose derivative
   is (2 / e²)-Lipschitz. -/
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Shift
import Mathlib.Analysis.SpecialFunctions.Sqrt
import TensorEngine.Proofs.AdamSde.Taylor

namespace TensorEngine.AdamSde

/-- The Adam step along the diagonal line x + τ𝟙 for Σ a = Σ c = 1: with m = m₀ + τ, w = τ + C₀ and
    V = w² + σ, (m₀ + τ) / (√((τ + C₀)² + σ) + e). -/
noncomputable def gline (m₀ C₀ σ e τ : ℝ) : ℝ := (m₀ + τ) / (Real.sqrt ((τ + C₀) ^ 2 + σ) + e)

/-- Its derivative at τ = 0, in terms of q = √(C₀² + σ) (x / 0 = 0). -/
noncomputable def dform (m C q e : ℝ) : ℝ := 1 / (q + e) - m * C / (q * (q + e) ^ 2)

/-- The second derivative of `gline` (as a function of m, w, q). -/
noncomputable def d2form (m w q e : ℝ) : ℝ :=
  -(2 * w + m) / (q * (q + e) ^ 2) + m * w ^ 2 * (3 * q + e) / (q ^ 3 * (q + e) ^ 3)

/-- |g''| ≤ 2/(q + e)² + 4|m|/(q (q + e)²) from |w| ≤ q (the pathwise curvature of the step). -/
lemma abs_d2form_le_sharp {m w q e : ℝ} (hq : 0 < q) (he : 0 ≤ e) (hw : |w| ≤ q) :
    |d2form m w q e| ≤ 2 / (q + e) ^ 2 + 4 * |m| / (q * (q + e) ^ 2) := by
  have hqe : 0 < q + e := by linarith
  have hq0 : 0 < q * (q + e) ^ 2 := by positivity
  have t1 : |-(2 * w + m) / (q * (q + e) ^ 2)| ≤ 2 / (q + e) ^ 2 + |m| / (q * (q + e) ^ 2) := by
    have h : |2 * w + m| ≤ 2 * q + |m| := by
      calc |2 * w + m| ≤ |2 * w| + |m| := abs_add_le _ _
        _ ≤ 2 * q + |m| := by rw [abs_mul, abs_two]; linarith
    rw [abs_div, abs_neg, abs_of_pos hq0]
    calc |2 * w + m| / (q * (q + e) ^ 2) ≤ (2 * q + |m|) / (q * (q + e) ^ 2) := by gcongr
      _ = 2 / (q + e) ^ 2 + |m| / (q * (q + e) ^ 2) := by field_simp
  have hq3 : 0 < q ^ 3 * (q + e) ^ 3 := by positivity
  have t2 : |m * w ^ 2 * (3 * q + e) / (q ^ 3 * (q + e) ^ 3)| ≤ 3 * |m| / (q * (q + e) ^ 2) := by
    have hw2 : w ^ 2 ≤ q ^ 2 := by nlinarith [abs_nonneg w, sq_abs w]
    have hnum : |m * w ^ 2 * (3 * q + e)| ≤ 3 * |m| * (q ^ 2 * (q + e)) := by
      rw [abs_mul, abs_mul, abs_of_nonneg (sq_nonneg w), abs_of_nonneg (by positivity : 0 ≤ 3 * q + e)]
      calc |m| * w ^ 2 * (3 * q + e) ≤ |m| * q ^ 2 * (3 * (q + e)) := by
            gcongr
            linarith
        _ = 3 * |m| * (q ^ 2 * (q + e)) := by ring
    rw [abs_div, abs_of_pos hq3]
    calc |m * w ^ 2 * (3 * q + e)| / (q ^ 3 * (q + e) ^ 3) ≤ 3 * |m| * (q ^ 2 * (q + e)) / (q ^ 3 * (q + e) ^ 3) := by
          gcongr
      _ = 3 * |m| / (q * (q + e) ^ 2) := by field_simp
  unfold d2form
  calc _ ≤ _ := abs_add_le _ _
    _ ≤ 2 / (q + e) ^ 2 + |m| / (q * (q + e) ^ 2) + 3 * |m| / (q * (q + e) ^ 2) := add_le_add t1 t2
    _ = 2 / (q + e) ^ 2 + 4 * |m| / (q * (q + e) ^ 2) := by ring

lemma abs_d2form_le {m w q Λ e : ℝ} (hq : 0 < q) (he : 0 < e) (hΛ : 0 ≤ Λ) (hw : |w| ≤ q) (hm : |m| ≤ Λ * q) :
    |d2form m w q e| ≤ (2 + 4 * Λ) / e ^ 2 := by
  have hqe2 : e ^ 2 ≤ (q + e) ^ 2 := pow_le_pow_left₀ he.le (by linarith) 2
  have h1 : 2 / (q + e) ^ 2 ≤ 2 / e ^ 2 := div_le_div_of_nonneg_left (by norm_num) (by positivity) hqe2
  have h2 : 4 * |m| / (q * (q + e) ^ 2) ≤ 4 * Λ / e ^ 2 := by
    rw [div_le_div_iff₀ (by positivity) (by positivity)]
    nlinarith [mul_le_mul_of_nonneg_right hm (sq_nonneg e), mul_le_mul_of_nonneg_left hqe2 (mul_nonneg hΛ hq.le)]
  calc _ ≤ _ := abs_d2form_le_sharp hq he.le hw
    _ ≤ 2 / e ^ 2 + 4 * Λ / e ^ 2 := add_le_add h1 h2
    _ = (2 + 4 * Λ) / e ^ 2 := by ring

/-- q(τ) = √((τ + C₀)² + σ) has derivative (τ + C₀) / q where q > 0. -/
lemma hasDerivAt_q {C₀ σ τ : ℝ} (hpos : 0 < (τ + C₀) ^ 2 + σ) :
    HasDerivAt (fun τ => Real.sqrt ((τ + C₀) ^ 2 + σ)) ((τ + C₀) / Real.sqrt ((τ + C₀) ^ 2 + σ)) τ := by
  have hp : HasDerivAt (fun τ : ℝ => (τ + C₀) ^ 2 + σ) (2 * (τ + C₀)) τ := by
    have := ((hasDerivAt_id' τ).add_const C₀).pow 2
    simpa using this.add_const σ
  have h := hp.sqrt hpos.ne'
  have hq : Real.sqrt ((τ + C₀) ^ 2 + σ) ≠ 0 := (Real.sqrt_pos.2 hpos).ne'
  convert h using 1
  field_simp

lemma hasDerivAt_gline {m₀ C₀ σ : ℝ} (e : ℝ) (he : 0 < e) (hσ : 0 < σ) (τ : ℝ) :
    HasDerivAt (gline m₀ C₀ σ e)
      (dform (m₀ + τ) (τ + C₀) (Real.sqrt ((τ + C₀) ^ 2 + σ)) e) τ := by
  have hq : 0 < Real.sqrt ((τ + C₀) ^ 2 + σ) := Real.sqrt_pos.2 (by positivity)
  have hm : HasDerivAt (fun τ : ℝ => m₀ + τ) 1 τ := by simpa using (hasDerivAt_id' τ).const_add m₀
  have hqe : HasDerivAt (fun τ => Real.sqrt ((τ + C₀) ^ 2 + σ) + e) _ τ :=
    (hasDerivAt_q (C₀ := C₀) (by positivity : 0 < (τ + C₀) ^ 2 + σ)).add_const e
  have hd := HasDerivAt.div hm hqe (by positivity)
  unfold gline dform
  convert hd using 1
  field_simp

/-- The derivative of g' along the line, wherever q > 0. -/
lemma hasDerivAt_dform {m₀ C₀ σ τ : ℝ} (e : ℝ) (he : 0 ≤ e) (hpos : 0 < (τ + C₀) ^ 2 + σ) :
    HasDerivAt (fun τ => dform (m₀ + τ) (τ + C₀) (Real.sqrt ((τ + C₀) ^ 2 + σ)) e)
      (d2form (m₀ + τ) (τ + C₀) (Real.sqrt ((τ + C₀) ^ 2 + σ)) e) τ := by
  have hq : 0 < Real.sqrt ((τ + C₀) ^ 2 + σ) := Real.sqrt_pos.2 hpos
  have hq' := hasDerivAt_q (C₀ := C₀) hpos
  have hm : HasDerivAt (fun τ : ℝ => m₀ + τ) 1 τ := by simpa using (hasDerivAt_id' τ).const_add m₀
  have hw : HasDerivAt (fun τ : ℝ => τ + C₀) 1 τ := (hasDerivAt_id' τ).add_const C₀
  have hqe : HasDerivAt (fun τ => Real.sqrt ((τ + C₀) ^ 2 + σ) + e) _ τ := hq'.add_const e
  have hpos : Real.sqrt ((τ + C₀) ^ 2 + σ) + e ≠ 0 := by positivity
  have h1 := HasDerivAt.inv hqe hpos
  have h2 := HasDerivAt.div (HasDerivAt.mul hm hw) (HasDerivAt.mul hq' (hqe.pow 2))
    (by simp only [Pi.mul_apply, Pi.pow_apply]; positivity)
  have h3 := HasDerivAt.sub h1 h2
  unfold dform d2form
  convert h3 using 1
  · funext τ
    simp [one_div]
  · simp only [Pi.mul_apply, Pi.pow_apply]
    field_simp
    ring
/-- φ(y) = y / (|y| + e): the Adam step along the line when the denominator vanishes at one point. -/
noncomputable def phi (e y : ℝ) : ℝ := y / (|y| + e)

lemma hasDerivAt_phi_zero {e : ℝ} (he : 0 < e) : HasDerivAt (phi e) (e / (|0| + e) ^ 2) 0 := by
  have hd : e / (|0| + e) ^ 2 = 1 / e := by simp [sq]
  rw [hd]
  refine hasDerivAt_of_sq_bound (L := 1 / e ^ 2) fun r => ?_
  have h0 : phi e 0 = 0 := by simp [phi]
  have hr : phi e r - phi e 0 - r * (1 / e) = -(r * |r|) / (e * (|r| + e)) := by
    rw [h0]
    unfold phi
    field_simp
    ring
  rw [hr, abs_div, abs_neg, abs_mul, abs_abs, abs_of_pos (by positivity : 0 < e * (|r| + e)),
    div_le_iff₀ (by positivity)]
  have h2 : |r| * |r| = r ^ 2 := by rw [← sq, sq_abs]
  have h1 : 1 ≤ 1 / e ^ 2 * (e * (|r| + e)) := by
    rw [show 1 / e ^ 2 * (e * (|r| + e)) = (|r| + e) / e by field_simp, le_div_iff₀ he]
    linarith [abs_nonneg r]
  rw [h2]
  nlinarith [sq_nonneg r]

lemma hasDerivAt_phi {e : ℝ} (he : 0 < e) (y : ℝ) : HasDerivAt (phi e) (e / (|y| + e) ^ 2) y := by
  rcases lt_trichotomy y 0 with hy | hy | hy
  · have h : HasDerivAt (fun y : ℝ => y / (e - y)) (e / (e - y) ^ 2) y := by
      have := (hasDerivAt_id' y).div ((hasDerivAt_id' y).const_sub e) (by simp; linarith)
      convert this using 1
      field_simp
      ring
    refine (h.congr_of_eventuallyEq ?_).congr_deriv ?_
    · filter_upwards [Iio_mem_nhds hy] with z hz
      simp only [phi, Set.mem_Iio] at hz ⊢
      rw [abs_of_neg hz]
      ring
    · rw [abs_of_neg hy]
      ring
  · subst hy
    exact hasDerivAt_phi_zero he
  · have h : HasDerivAt (fun y : ℝ => y / (y + e)) (e / (y + e) ^ 2) y := by
      have := (hasDerivAt_id' y).div ((hasDerivAt_id' y).add_const e) (by simp; linarith)
      convert this using 1
      field_simp
      ring
    refine h.congr_of_eventuallyEq ?_ |>.congr_deriv (by rw [abs_of_pos hy])
    filter_upwards [Ioi_mem_nhds hy] with z hz
    simp only [phi, Set.mem_Ioi] at hz ⊢
    rw [abs_of_pos hz]

/-- φ' = e / (|y| + e)² is (2 / e²)-Lipschitz. -/
lemma abs_dphi_sub_le {e : ℝ} (he : 0 < e) (y y' : ℝ) :
    |e / (|y| + e) ^ 2 - e / (|y'| + e) ^ 2| ≤ 2 / e ^ 2 * |y - y'| := by
  set A := |y| + e
  set B := |y'| + e
  have hA : e ≤ A := by linarith [abs_nonneg y]
  have hB : e ≤ B := by linarith [abs_nonneg y']
  have hA0 : 0 < A := by linarith
  have hB0 : 0 < B := by linarith
  have h1 : |A - B| ≤ |y - y'| := by
    simp only [A, B]
    rw [add_sub_add_right_eq_sub]
    exact abs_abs_sub_abs_le_abs_sub y y'
  have h2 : e / A ^ 2 - e / B ^ 2 = e * ((B - A) * (B + A)) / (A ^ 2 * B ^ 2) := by
    field_simp
    ring
  rw [h2, abs_div, abs_mul, abs_mul, abs_of_pos he, abs_of_pos (by positivity : 0 < A ^ 2 * B ^ 2),
    abs_of_pos (by positivity : 0 < B + A), div_le_iff₀ (by positivity), abs_sub_comm B A]
  have e3A : e ^ 3 * A ≤ A ^ 2 * B ^ 2 := by
    calc e ^ 3 * A = (e * e) * (e * A) := by ring
      _ ≤ (B * B) * (A * A) := mul_le_mul (mul_le_mul hB hB he.le hB0.le)
          (mul_le_mul_of_nonneg_right hA hA0.le) (by positivity) (by positivity)
      _ = A ^ 2 * B ^ 2 := by ring
  have e3B : e ^ 3 * B ≤ A ^ 2 * B ^ 2 := by
    calc e ^ 3 * B = (e * e) * (e * B) := by ring
      _ ≤ (A * A) * (B * B) := mul_le_mul (mul_le_mul hA hA he.le hA0.le)
          (mul_le_mul_of_nonneg_right hB hB0.le) (by positivity) (by positivity)
      _ = A ^ 2 * B ^ 2 := by ring
  have key : e * (B + A) ≤ 2 / e ^ 2 * (A ^ 2 * B ^ 2) := by
    rw [div_mul_eq_mul_div, le_div_iff₀ (by positivity)]
    nlinarith
  calc e * (|A - B| * (B + A)) ≤ e * (|y - y'| * (B + A)) := by gcongr
    _ = |y - y'| * (e * (B + A)) := by ring
    _ ≤ |y - y'| * (2 / e ^ 2 * (A ^ 2 * B ^ 2)) := by gcongr
    _ = 2 / e ^ 2 * |y - y'| * (A ^ 2 * B ^ 2) := by ring

/-- The pathwise Taylor bound along the line when the denominator never vanishes (σ > 0). -/
lemma gline_taylor_pos {m₀ C₀ σ Λ e : ℝ} (he : 0 < e) (hΛ : 0 ≤ Λ) (hσ : 0 < σ)
    (H : ∀ τ, |m₀ + τ| ≤ Λ * Real.sqrt ((τ + C₀) ^ 2 + σ)) (r : ℝ) :
    |gline m₀ C₀ σ e r - gline m₀ C₀ σ e 0 - r * dform m₀ C₀ (Real.sqrt (C₀ ^ 2 + σ)) e| ≤
      (1 + 2 * Λ) / e ^ 2 * r ^ 2 := by
  set D : ℝ → ℝ := fun τ => dform (m₀ + τ) (τ + C₀) (Real.sqrt ((τ + C₀) ^ 2 + σ)) e
  have hLip : ∀ τ, |D τ - D 0| ≤ (2 + 4 * Λ) / e ^ 2 * |τ| := fun τ => by
    have := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le (𝕜 := ℝ) (f := D) (s := Set.univ)
      (f' := fun τ => d2form (m₀ + τ) (τ + C₀) (Real.sqrt ((τ + C₀) ^ 2 + σ)) e) (C := (2 + 4 * Λ) / e ^ 2)
      (fun x _ => (hasDerivAt_dform e he.le (by positivity : 0 < (x + C₀) ^ 2 + σ)).hasDerivWithinAt)
      (fun x _ => by
        rw [Real.norm_eq_abs]
        exact abs_d2form_le (Real.sqrt_pos.2 (by positivity)) he hΛ
          (Real.abs_le_sqrt (by linarith)) (H x))
      convex_univ (Set.mem_univ 0) (Set.mem_univ τ)
    simpa using this
  have h := taylor_sq (hasDerivAt_gline (m₀ := m₀) (C₀ := C₀) e he hσ) r fun τ _ => hLip τ
  simpa [D, show (2 + 4 * Λ) / e ^ 2 / 2 = (1 + 2 * Λ) / e ^ 2 by ring] using h

lemma dform_self {C e : ℝ} (he : 0 < e) : dform C C |C| e = e / (|C| + e) ^ 2 := by
  unfold dform
  rcases eq_or_ne C 0 with rfl | hC
  · simp [sq]
  · have hq : 0 < |C| := abs_pos.2 hC
    have : C * C = |C| ^ 2 := by rw [sq_abs, sq]
    rw [this]
    field_simp
    ring

/-- The pathwise Taylor bound along the line when the denominator vanishes at one point (σ = 0). -/
lemma gline_taylor_zero {m₀ C₀ Λ e : ℝ} (he : 0 < e) (hΛ : 0 ≤ Λ)
    (H : ∀ τ, |m₀ + τ| ≤ Λ * Real.sqrt ((τ + C₀) ^ 2 + 0)) (r : ℝ) :
    |gline m₀ C₀ 0 e r - gline m₀ C₀ 0 e 0 - r * dform m₀ C₀ (Real.sqrt (C₀ ^ 2 + 0)) e| ≤
      (1 + 2 * Λ) / e ^ 2 * r ^ 2 := by
  have hm : m₀ = C₀ := by
    have h := H (-C₀)
    simp at h
    linarith [abs_nonneg (m₀ - C₀)]
  subst hm
  have hg : ∀ τ, gline m₀ m₀ 0 e τ = phi e (τ + m₀) := fun τ => by
    simp only [gline, phi, add_zero, Real.sqrt_sq_eq_abs, add_comm m₀ τ]
  simp only [hg, add_zero, Real.sqrt_sq_eq_abs, dform_self he]
  have h := taylor_sq (g := fun τ => phi e (τ + m₀)) (D := fun τ => e / (|τ + m₀| + e) ^ 2) (M := 2 / e ^ 2)
    (fun τ => (hasDerivAt_phi he (τ + m₀)).comp_add_const τ m₀) r
    (fun τ _ => by simpa using abs_dphi_sub_le he (τ + m₀) (0 + m₀))
  refine (by simpa using h : _ ≤ 2 / e ^ 2 / 2 * r ^ 2).trans ?_
  have : 2 / e ^ 2 / 2 = 1 / e ^ 2 := by ring
  rw [this, div_mul_eq_mul_div, div_mul_eq_mul_div]
  refine div_le_div_of_nonneg_right ?_ (by positivity)
  nlinarith [sq_nonneg r, mul_nonneg hΛ (sq_nonneg r)]

/-- Pathwise second-order Taylor bound of the Adam step along the line x + τ𝟙. -/
lemma gline_taylor {m₀ C₀ σ Λ e : ℝ} (he : 0 < e) (hΛ : 0 ≤ Λ) (hσ : 0 ≤ σ)
    (H : ∀ τ, |m₀ + τ| ≤ Λ * Real.sqrt ((τ + C₀) ^ 2 + σ)) (r : ℝ) :
    |gline m₀ C₀ σ e r - gline m₀ C₀ σ e 0 - r * dform m₀ C₀ (Real.sqrt (C₀ ^ 2 + σ)) e| ≤
      (1 + 2 * Λ) / e ^ 2 * r ^ 2 := by
  rcases hσ.eq_or_lt with rfl | hσ
  · exact gline_taylor_zero he hΛ H r
  · exact gline_taylor_pos he hΛ hσ H r

/-- |g'(0)| ≤ (1 + Λ) / e from |C| ≤ q and |m| ≤ Λ q. -/
lemma abs_dform_le {m C q Λ e : ℝ} (he : 0 < e) (hΛ : 0 ≤ Λ) (hq : 0 ≤ q) (hC : |C| ≤ q) (hm : |m| ≤ Λ * q) :
    |dform m C q e| ≤ (1 + Λ) / e := by
  unfold dform
  rcases hq.eq_or_lt with rfl | hq
  · simp only [zero_mul, div_zero, sub_zero, zero_add, abs_div, abs_one, abs_of_pos he]
    exact div_le_div_of_nonneg_right (by linarith) he.le
  have hqe : 0 < q + e := by positivity
  have h1 : |1 / (q + e)| ≤ 1 / e := by
    rw [abs_of_pos (by positivity)]
    exact one_div_le_one_div_of_le he (by linarith)
  have h2 : |m * C / (q * (q + e) ^ 2)| ≤ Λ / e := by
    rw [abs_div, abs_mul, abs_of_pos (by positivity : 0 < q * (q + e) ^ 2), div_le_iff₀ (by positivity)]
    calc |m| * |C| ≤ (Λ * q) * q := mul_le_mul hm hC (abs_nonneg _) (by positivity)
      _ = Λ / e * (q * (q + e) ^ 2) * (q * e / (q + e) ^ 2) := by field_simp
      _ ≤ Λ / e * (q * (q + e) ^ 2) * 1 := by
          gcongr
          rw [div_le_one (by positivity)]
          nlinarith
      _ = Λ / e * (q * (q + e) ^ 2) := by ring
  calc |1 / (q + e) - m * C / (q * (q + e) ^ 2)| ≤ |1 / (q + e)| + |m * C / (q * (q + e) ^ 2)| := abs_sub _ _
    _ ≤ 1 / e + Λ / e := add_le_add h1 h2
    _ = (1 + Λ) / e := by ring

end TensorEngine.AdamSde
