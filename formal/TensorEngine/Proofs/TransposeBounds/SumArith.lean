/- The real arithmetic of P51 §4.5 (the sum of a site's transposed vectors): under the site width condition
   u / d ≤ ε² / (1024 J² (1 + R)), the Gram-event bounds on the complement and the span of the consumers' forward
   inputs give (1 − ε) D ≤ ‖g‖² ≤ (1 + R + ε) D and the radial bound (4.5). -/
import Mathlib.Analysis.SpecialFunctions.Pow.Real

noncomputable section

namespace TensorEngine.TransposeBounds

/-- The site width condition read as a root a = √(u/d), with the scalar bounds the three bounds below consume. -/
theorem site_root {d u ε J R : ℝ} (hd : 0 < d) (hu : 0 ≤ u) (hε : 0 < ε) (hε1 : ε ≤ 1) (hJ : 1 ≤ J) (hR : 0 ≤ R)
    (hsite : u / d ≤ ε ^ 2 / (1024 * J ^ 2 * (1 + R))) :
    ∃ a : ℝ, 0 ≤ a ∧ u = d * a ^ 2 ∧ √(d * u) = d * a ∧ √(J * u) = √J * √d * a ∧ √(R * d) = √R * √d ∧
      4 * a + 5 * a ^ 2 ≤ ε / 4 ∧ 16 * (√R * √J * a) ≤ ε / 2 ∧ 64 * J * a ^ 2 ≤ ε / 16 := by
  have hq : 0 < 1 + R := by linarith
  have hJ0 : 0 ≤ J := by linarith
  obtain ⟨a, ha0, ha2⟩ : ∃ a : ℝ, 0 ≤ a ∧ a ^ 2 = u / d :=
    ⟨√(u / d), Real.sqrt_nonneg _, Real.sq_sqrt (div_nonneg hu hd.le)⟩
  have hu' : u = d * a ^ 2 := by
    rw [ha2]
    field_simp
  have hq1 : 1 ≤ √(1 + R) := by
    calc (1 : ℝ) = √1 := Real.sqrt_one.symm
      _ ≤ √(1 + R) := Real.sqrt_le_sqrt (by linarith)
  have hq2 : √(1 + R) ^ 2 = 1 + R := Real.sq_sqrt hq.le
  have hρq : √R ≤ √(1 + R) := Real.sqrt_le_sqrt (by linarith)
  have hσ1 : 1 ≤ √J := by
    calc (1 : ℝ) = √1 := Real.sqrt_one.symm
      _ ≤ √J := Real.sqrt_le_sqrt hJ
  have hσJ : √J ≤ J := by
    nlinarith [Real.sq_sqrt hJ0]
  have hJq : 1 ≤ J * √(1 + R) := one_le_mul_of_one_le_of_one_le hJ hq1
  have hsq : a ^ 2 * (1024 * J ^ 2 * (1 + R)) ≤ ε ^ 2 := by
    rw [ha2]
    exact (le_div_iff₀ (by positivity)).1 hsite
  have hkey : a * (J * √(1 + R)) ≤ ε / 32 := by
    refine le_of_not_gt fun h => ?_
    have hx : 0 ≤ a * (J * √(1 + R)) := by positivity
    have : (a * (J * √(1 + R))) ^ 2 = a ^ 2 * J ^ 2 * (1 + R) := by
      rw [mul_pow, mul_pow, hq2]
      ring
    nlinarith
  have ha32 : a ≤ ε / 32 := by
    nlinarith [mul_le_mul_of_nonneg_left hJq ha0]
  have hρσ : √R * √J * a ≤ ε / 32 := by
    have : √R * √J ≤ √(1 + R) * J := mul_le_mul hρq hσJ (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
    nlinarith [mul_le_mul_of_nonneg_right this ha0]
  have hJa : J * a ^ 2 ≤ ε ^ 2 / 1024 := by
    have h1 : J * a ^ 2 ≤ (a * (J * √(1 + R))) ^ 2 := by
      have e : (a * (J * √(1 + R))) ^ 2 = J * a ^ 2 * (J * (1 + R)) := by
        rw [mul_pow, mul_pow, hq2]
        ring
      rw [e]
      exact le_mul_of_one_le_right (by positivity) (one_le_mul_of_one_le_of_one_le hJ (by linarith))
    have h2 : (a * (J * √(1 + R))) ^ 2 ≤ (ε / 32) ^ 2 := pow_le_pow_left₀ (by positivity) hkey 2
    nlinarith
  have hεε : ε ^ 2 ≤ ε := by nlinarith
  have ha2' : a ^ 2 ≤ ε / 1024 := by
    nlinarith [mul_le_mul_of_nonneg_left ha32 ha0]
  refine ⟨a, ha0, hu', ?_, ?_, ?_, by linarith, by linarith, by linarith⟩
  · have : d * u = (d * a) ^ 2 := by
      rw [hu']
      ring
    rw [this, Real.sqrt_sq (by positivity)]
  · rw [Real.sqrt_mul hJ0, hu', Real.sqrt_mul hd.le, Real.sqrt_sq ha0]
    ring
  · exact Real.sqrt_mul hR d

/-- **Lower side.** ‖P_H^⊥ z‖² ≥ (d − r − 4√(du) − 4u) D with r ≤ u gives (1 − ε) D ≤ ‖z‖² / d. -/
theorem sum_lower_arith {d u r ε J R D L : ℝ} (hd : 0 < d) (hr0 : 0 ≤ r) (hru : r ≤ u) (hε : 0 < ε) (hε1 : ε ≤ 1)
    (hJ : 1 ≤ J) (hR : 0 ≤ R) (hsite : u / d ≤ ε ^ 2 / (1024 * J ^ 2 * (1 + R))) (hD : 0 ≤ D)
    (hL : (d - r - (4 * √(d * u) + 4 * u)) * D ≤ L) :
    (1 - ε) * D ≤ L / d := by
  obtain ⟨a, ha0, hu', hdu, -, -, hf, -, -⟩ :=
    site_root hd (hr0.trans hru) hε hε1 hJ hR hsite
  rw [le_div_iff₀ hd]
  rw [hdu] at hL
  have hr : r ≤ d * a ^ 2 := hu' ▸ hru
  have hcoef : (1 - ε) * d ≤ d - r - (4 * (d * a) + 4 * u) := by
    nlinarith [mul_le_mul_of_nonneg_left hf hd.le, mul_pos hd hε]
  nlinarith [mul_le_mul_of_nonneg_right hcoef hD]

/-- **Upper side.** The complement part at most (d + 4√(du) + 4u) D and the span part at most (√(Rd) + 8√(Ju))² D
    give ‖z‖² / d ≤ (1 + R + ε) D. -/
theorem sum_upper_arith {d u ε J R D Pn Qn : ℝ} (hd : 0 < d) (hu : 0 ≤ u) (hε : 0 < ε) (hε1 : ε ≤ 1)
    (hJ : 1 ≤ J) (hR : 0 ≤ R) (hsite : u / d ≤ ε ^ 2 / (1024 * J ^ 2 * (1 + R))) (hD : 0 ≤ D)
    (hP : Pn ≤ (d + 4 * √(d * u) + 4 * u) * D) (hQ : Qn ≤ (√(R * d) + 8 * √(J * u)) ^ 2 * D) :
    (Pn + Qn) / d ≤ (1 + R + ε) * D := by
  obtain ⟨a, ha0, hu', hdu, hJu, hRd, hf, he1, he2⟩ := site_root hd hu hε hε1 hJ hR hsite
  rw [div_le_iff₀ hd]
  rw [hdu, hu'] at hP
  have hsq : (√R * √d + 8 * (√J * √d * a)) ^ 2 = (R + 16 * (√R * √J * a) + 64 * J * a ^ 2) * d := by
    calc _ = (√R ^ 2 + 16 * (√R * √J * a) + 64 * √J ^ 2 * a ^ 2) * √d ^ 2 := by ring
      _ = _ := by rw [Real.sq_sqrt hR, Real.sq_sqrt (by linarith), Real.sq_sqrt hd.le]
  rw [hRd, hJu, hsq] at hQ
  have hx : 4 * a + 4 * a ^ 2 + 16 * (√R * √J * a) + 64 * J * a ^ 2 ≤ ε := by
    nlinarith [sq_nonneg a]
  nlinarith [mul_le_mul_of_nonneg_left hx (mul_nonneg hD hd.le)]

/-- **Radial side (4.5).** With the complement part Pn ≥ (d − r − 4√(du) − 4u) D, the inner product I with a vector
    y of the span (|y|² = Y) at most √(Y Qn) and at most (√(Rd) + 2√(Ju)) √(D Y):
    I² ≤ (1 − (1 − ε)/(1 + R)) Y (Pn + Qn). -/
theorem sum_angle_arith {d u r ε J R D Pn Qn I Y : ℝ} (hd : 0 < d) (hr0 : 0 ≤ r) (hru : r ≤ u) (hε : 0 < ε)
    (hε1 : ε ≤ 1) (hJ : 1 ≤ J) (hR : 0 ≤ R) (hsite : u / d ≤ ε ^ 2 / (1024 * J ^ 2 * (1 + R))) (hD : 0 ≤ D)
    (hY : 0 ≤ Y) (hQn : 0 ≤ Qn) (hP : (d - r - (4 * √(d * u) + 4 * u)) * D ≤ Pn)
    (hIQ : I ^ 2 ≤ Y * Qn) (hIC : I ^ 2 ≤ (√(R * d) + 2 * √(J * u)) ^ 2 * D * Y) :
    I ^ 2 ≤ (1 - (1 - ε) / (1 + R)) * Y * (Pn + Qn) := by
  obtain ⟨a, ha0, hu', hdu, hJu, hRd, hf, he1, he2⟩ :=
    site_root hd (hr0.trans hru) hε hε1 hJ hR hsite
  have hq : 0 < 1 + R := by linarith
  have hJ0 : 0 ≤ J := by linarith
  have hr : r ≤ d * a ^ 2 := hu' ▸ hru
  rw [hdu] at hP
  have hPn : (1 - (4 * a + 5 * a ^ 2)) * d * D ≤ Pn := by
    nlinarith [mul_le_mul_of_nonneg_right (show (1 - (4 * a + 5 * a ^ 2)) * d ≤ d - r - (4 * (d * a) + 4 * u) by
      nlinarith) hD]
  obtain ⟨C, hC⟩ : ∃ C, C = R + 4 * (√R * √J * a) + 4 * J * a ^ 2 := ⟨_, rfl⟩
  have hsq : (√R * √d + 2 * (√J * √d * a)) ^ 2 = C * d := by
    rw [hC]
    calc _ = (√R ^ 2 + 4 * (√R * √J * a) + 4 * √J ^ 2 * a ^ 2) * √d ^ 2 := by ring
      _ = _ := by rw [Real.sq_sqrt hR, Real.sq_sqrt (by linarith), Real.sq_sqrt hd.le]
  rw [hRd, hJu, hsq] at hIC
  have hf0 : 0 ≤ 4 * a + 5 * a ^ 2 := by positivity
  have he0 : 0 ≤ C - R := by
    have h1 := mul_nonneg hJ0 (sq_nonneg a)
    have h2 : 0 ≤ √R * √J * a := by positivity
    rw [hC]
    linarith
  have hkey0 : (1 - ε) * C ≤ (R + ε) * (1 - (4 * a + 5 * a ^ 2)) := by
    nlinarith [mul_le_mul_of_nonneg_left hf hR, mul_le_mul_of_nonneg_left hf hε.le, mul_nonneg hε.le he0,
      mul_nonneg hε.le (sub_nonneg.2 hε1), mul_nonneg hR hε.le]
  obtain ⟨w, hwdef⟩ : ∃ w, w = (1 - ε) / (1 + R) := ⟨_, rfl⟩
  rw [← hwdef]
  have hw : w * (1 + R) = 1 - ε := by
    rw [hwdef]
    exact div_mul_cancel₀ _ hq.ne'
  have hw0 : 0 ≤ w := by
    rw [hwdef]
    exact div_nonneg (by linarith) hq.le
  have hw1 : 0 ≤ 1 - w := by nlinarith [mul_nonneg hw0 hR]
  have hkey : w * C ≤ (1 - w) * (1 - (4 * a + 5 * a ^ 2)) := by
    refine le_of_mul_le_mul_left ?_ hq
    calc (1 + R) * (w * C) = (w * (1 + R)) * C := by ring
      _ = (1 - ε) * C := by rw [hw]
      _ ≤ (R + ε) * (1 - (4 * a + 5 * a ^ 2)) := hkey0
      _ = (1 + R) * ((1 - w) * (1 - (4 * a + 5 * a ^ 2))) := by
        have : R + ε = (1 + R) * (1 - w) := by linarith
        rw [this]
        ring
  have h1 : w * (C * d * D) ≤ (1 - w) * Pn := by
    calc w * (C * d * D) = (w * C) * (d * D) := by ring
      _ ≤ ((1 - w) * (1 - (4 * a + 5 * a ^ 2))) * (d * D) :=
        mul_le_mul_of_nonneg_right hkey (mul_nonneg hd.le hD)
      _ = (1 - w) * ((1 - (4 * a + 5 * a ^ 2)) * d * D) := by ring
      _ ≤ (1 - w) * Pn := mul_le_mul_of_nonneg_left hPn hw1
  rcases le_or_gt Qn (C * d * D) with hcase | hcase
  · have h2 : w * Qn ≤ (1 - w) * Pn :=
      (mul_le_mul_of_nonneg_left hcase hw0).trans h1
    calc I ^ 2 ≤ Y * Qn := hIQ
      _ ≤ Y * ((1 - w) * (Pn + Qn)) := mul_le_mul_of_nonneg_left (by linarith) hY
      _ = (1 - w) * Y * (Pn + Qn) := by ring
  · have h2 : (1 - w) * (C * d * D) ≤ (1 - w) * Qn := mul_le_mul_of_nonneg_left hcase.le hw1
    calc I ^ 2 ≤ C * d * D * Y := hIC
      _ ≤ ((1 - w) * (Pn + Qn)) * Y := mul_le_mul_of_nonneg_right (by linarith) hY
      _ = (1 - w) * Y * (Pn + Qn) := by ring

end TensorEngine.TransposeBounds
