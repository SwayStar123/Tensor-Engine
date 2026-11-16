/- P92 (9.2)-(9.4): |q'(t) - A| ≤ A K₀ t² on [-1, 1] for q = p⁵, A = a⁵, K₀ = (3B/a) Σ_{j<5} a^(2j). The product of
   slopes ∏ p'(x_i), x_i = p^i(t), is at most a^j: a factor above a (only for x_i > 11/10) follows a factor below 2
   and is below 9/2, and the next iterate is back below 11/10 (the pairs' product 9 < a²). Then the
   recursion q_j' - a^j = a (q_{j-1}' - a^(j-1)) + (p'(x_{j-1}) - a) q_{j-1}' with |p'(s) - a| ≤ 3B s². -/
import TensorEngine.Proofs.PostFilter.Quintic

namespace TensorEngine.PostFilter

lemma slope_eq (s : ℝ) :
    quinticSlope s = 34445 / 10000 - 14325 / 1000 * s + 101575 / 10000 * s ^ 2 := by
  unfold quinticSlope
  norm_num
  ring

lemma slope_abs_le_a {x : ℝ} (h0 : 0 ≤ x) (h1 : x ≤ 11 / 10) : |quinticSlope (x ^ 2)| ≤ 34445 / 10000 := by
  have hu : x ^ 2 ≤ 121 / 100 := by nlinarith
  have hu0 : 0 ≤ x ^ 2 := sq_nonneg x
  rw [slope_eq, abs_le]
  constructor <;> nlinarith [sq_nonneg (x ^ 2 - 705 / 1000)]

lemma slope_abs_le_big {x : ℝ} (h0 : 0 ≤ x) (h1 : x ≤ 121 / 100) : |quinticSlope (x ^ 2)| ≤ 9 / 2 := by
  have hu : x ^ 2 ≤ 14641 / 10000 := by nlinarith
  have hu0 : 0 ≤ x ^ 2 := sq_nonneg x
  rw [slope_eq, abs_le]
  constructor <;> nlinarith [sq_nonneg (x ^ 2 - 705 / 1000), mul_nonneg hu0 (sub_nonneg.2 hu)]

lemma slope_abs_lt_two {x : ℝ} (h0 : 2 / 5 ≤ x) (h1 : x ≤ 4 / 5) : |quinticSlope (x ^ 2)| < 2 := by
  have hu : x ^ 2 ≤ 64 / 100 := by nlinarith
  have hu0 : 16 / 100 ≤ x ^ 2 := by nlinarith
  rw [slope_eq, abs_lt]
  constructor <;> nlinarith [sq_nonneg (x ^ 2 - 705 / 1000), mul_nonneg (sub_nonneg.2 hu0) (sub_nonneg.2 hu)]

lemma slope_sub_le {x : ℝ} (h0 : 0 ≤ x) (h1 : x ≤ 121 / 100) :
    |quinticSlope (x ^ 2) - 34445 / 10000| ≤ 3 * (4775 / 1000) * x ^ 2 := by
  have hu : x ^ 2 ≤ 14641 / 10000 := by nlinarith
  have hu0 : 0 ≤ x ^ 2 := sq_nonneg x
  rw [slope_eq, abs_le]
  constructor <;> nlinarith [mul_nonneg hu0 (sub_nonneg.2 hu), mul_nonneg hu0 hu0]

lemma quintic_le_small {x : ℝ} (h0 : 0 ≤ x) (h1 : x ≤ 2 / 5) : quintic x ≤ 11 / 10 := by
  rw [quintic_eq]
  nlinarith [mul_nonneg h0 (sub_nonneg.2 h1), mul_nonneg (mul_nonneg h0 h0) (sub_nonneg.2 h1),
    mul_nonneg (pow_nonneg h0 3) (sub_nonneg.2 h1), pow_nonneg h0 3, pow_nonneg h0 4, pow_nonneg h0 5]

lemma quintic_le_large {x : ℝ} (h0 : 4 / 5 ≤ x) (h1 : x ≤ 121 / 100) : quintic x ≤ 11 / 10 := by
  rw [quintic_eq]
  nlinarith [mul_nonneg (sub_nonneg.2 h0) (sub_nonneg.2 h1), sq_nonneg (x - 105 / 100),
    mul_nonneg (mul_nonneg (sub_nonneg.2 h0) (sub_nonneg.2 h1)) (sq_nonneg x),
    mul_nonneg (mul_nonneg (sub_nonneg.2 h0) (sub_nonneg.2 h1)) (sq_nonneg (x - 105 / 100)),
    mul_nonneg (sub_nonneg.2 h0) (sq_nonneg (x - 105 / 100)), mul_nonneg (sub_nonneg.2 h1) (sq_nonneg (x - 105 / 100))]

lemma quintic_le_121 {x : ℝ} (h0 : 0 ≤ x) (h1 : x ≤ 121 / 100) : quintic x ≤ 121 / 100 := by
  rw [quintic_eq]
  nlinarith [sq_nonneg (x - 5545 / 10000), mul_nonneg h0 (sub_nonneg.2 h1), sq_nonneg x,
    mul_nonneg (mul_nonneg h0 h0) (sq_nonneg (x - 5545 / 10000)), mul_nonneg h0 (sq_nonneg (x - 5545 / 10000))]

/-- The derivative of the j-step map at t, the product of slopes along the orbit. -/
noncomputable def slopeProd (t : ℝ) (j : ℕ) : ℝ := ∏ i ∈ Finset.range j, quinticSlope ((quintic^[i] t) ^ 2)

lemma orbit_mem {t : ℝ} (h0 : 0 ≤ t) (h1 : t ≤ 1) (j : ℕ) : 0 ≤ quintic^[j] t ∧ quintic^[j] t ≤ 121 / 100 := by
  induction j with
  | zero => exact ⟨by simpa using h0, by simp; linarith⟩
  | succ j ih =>
    rw [Function.iterate_succ_apply']
    exact ⟨quintic_nonneg ih.1, quintic_le_121 ih.1 ih.2⟩

/-- |q_j'(t)| ≤ a^j, with the slope after a large orbit point bounded so the next product stays below. -/
lemma slopeProd_bound {t : ℝ} (h0 : 0 ≤ t) (h1 : t ≤ 1) (j : ℕ) :
    |slopeProd t j| ≤ (34445 / 10000) ^ j ∧
      (11 / 10 < quintic^[j] t → |slopeProd t j| ≤ (34445 / 10000) ^ (j + 1) / (9 / 2)) := by
  induction j with
  | zero => exact ⟨by simp [slopeProd], fun h => absurd h (by simp; linarith)⟩
  | succ j ih =>
    obtain ⟨ih1, ih2⟩ := ih
    obtain ⟨m0, m1⟩ := orbit_mem h0 h1 j
    have hstep : slopeProd t (j + 1) = slopeProd t j * quinticSlope ((quintic^[j] t) ^ 2) := by
      unfold slopeProd
      rw [Finset.prod_range_succ]
    have ha : (0 : ℝ) < (34445 / 10000) ^ j := by positivity
    rw [hstep, abs_mul, Function.iterate_succ_apply']
    rcases le_or_gt (quintic^[j] t) (11 / 10) with hle | hgt
    · have hs := slope_abs_le_a m0 hle
      refine ⟨?_, fun hbig => ?_⟩
      · calc |slopeProd t j| * |quinticSlope ((quintic^[j] t) ^ 2)| ≤ (34445 / 10000) ^ j * (34445 / 10000) :=
            mul_le_mul ih1 hs (abs_nonneg _) ha.le
          _ = (34445 / 10000) ^ (j + 1) := by ring
      · have hmid : 2 / 5 < quintic^[j] t ∧ quintic^[j] t < 4 / 5 := by
          by_contra hc
          rw [not_and_or] at hc
          rcases hc with hc | hc
          · exact absurd hbig (not_lt.2 (quintic_le_small m0 (not_lt.1 hc)))
          · exact absurd hbig (not_lt.2 (quintic_le_large (not_lt.1 hc) (by linarith)))
        have h2 := slope_abs_lt_two hmid.1.le hmid.2.le
        calc |slopeProd t j| * |quinticSlope ((quintic^[j] t) ^ 2)| ≤ (34445 / 10000) ^ j * 2 :=
              mul_le_mul ih1 h2.le (abs_nonneg _) ha.le
          _ ≤ (34445 / 10000) ^ (j + 1 + 1) / (9 / 2) := by
              rw [pow_succ, pow_succ, le_div_iff₀ (by norm_num)]
              nlinarith
    · have hs := slope_abs_le_big m0 m1
      have hb := ih2 hgt
      refine ⟨?_, fun hbig => absurd hbig (not_lt.2 (quintic_le_large (by linarith) m1))⟩
      calc |slopeProd t j| * |quinticSlope ((quintic^[j] t) ^ 2)| ≤ (34445 / 10000) ^ (j + 1) / (9 / 2) * (9 / 2) :=
            mul_le_mul hb hs (abs_nonneg _) (by positivity)
        _ = (34445 / 10000) ^ (j + 1) := by field_simp

/-- a |q_j'(t) - a^j| ≤ 3B a^j t² Σ_{i<j} a^(2i). -/
lemma slopeProd_dev {t : ℝ} (h0 : 0 ≤ t) (h1 : t ≤ 1) (j : ℕ) :
    34445 / 10000 * |slopeProd t j - (34445 / 10000) ^ j|
      ≤ 3 * (4775 / 1000) * (34445 / 10000) ^ j * t ^ 2 * ∑ i ∈ Finset.range j, (34445 / 10000) ^ (2 * i) := by
  induction j with
  | zero => simp [slopeProd]
  | succ j ih =>
    obtain ⟨m0, m1⟩ := orbit_mem h0 h1 j
    have hstep : slopeProd t (j + 1) = slopeProd t j * quinticSlope ((quintic^[j] t) ^ 2) := by
      unfold slopeProd
      rw [Finset.prod_range_succ]
    have hsum := Finset.sum_range_succ (fun i => ((34445 : ℝ) / 10000) ^ (2 * i)) j
    have hx := (quintic_iterate_bound h0 (by linarith) j).2.2
    have hx2 : (quintic^[j] t) ^ 2 ≤ (34445 / 10000) ^ (2 * j) * t ^ 2 := by
      have : (quintic^[j] t) ^ 2 ≤ ((34445 / 10000) ^ j * t) ^ 2 := by
        apply pow_le_pow_left₀ m0
        have : (3.4445 : ℝ) = 34445 / 10000 := by norm_num
        rw [this] at hx
        exact hx
      calc (quintic^[j] t) ^ 2 ≤ ((34445 / 10000) ^ j * t) ^ 2 := this
        _ = (34445 / 10000) ^ (2 * j) * t ^ 2 := by ring
    have hsl := slope_sub_le m0 m1
    have hb := (slopeProd_bound h0 h1 j).1
    have key : slopeProd t (j + 1) - (34445 / 10000) ^ (j + 1)
        = 34445 / 10000 * (slopeProd t j - (34445 / 10000) ^ j)
          + (quinticSlope ((quintic^[j] t) ^ 2) - 34445 / 10000) * slopeProd t j := by
      rw [hstep]
      ring
    have h3 : |quinticSlope ((quintic^[j] t) ^ 2) - 34445 / 10000| * |slopeProd t j|
        ≤ 3 * (4775 / 1000) * ((34445 / 10000) ^ (2 * j) * t ^ 2) * (34445 / 10000) ^ j := by
      refine mul_le_mul (hsl.trans ?_) hb (abs_nonneg _) (by positivity)
      exact mul_le_mul_of_nonneg_left hx2 (by norm_num)
    have h4 : |slopeProd t (j + 1) - (34445 / 10000) ^ (j + 1)|
        ≤ 34445 / 10000 * |slopeProd t j - (34445 / 10000) ^ j|
          + |quinticSlope ((quintic^[j] t) ^ 2) - 34445 / 10000| * |slopeProd t j| := by
      rw [key]
      refine (abs_add_le _ _).trans ?_
      rw [abs_mul (34445 / 10000), abs_mul]
      norm_num
    rw [hsum]
    have h5 : 34445 / 10000 * (34445 / 10000 * |slopeProd t j - (34445 / 10000) ^ j|)
        ≤ 34445 / 10000 * (3 * (4775 / 1000) * (34445 / 10000) ^ j * t ^ 2
          * ∑ i ∈ Finset.range j, (34445 / 10000) ^ (2 * i)) :=
      mul_le_mul_of_nonneg_left ih (by norm_num)
    have h6 := mul_le_mul_of_nonneg_left h3 (by norm_num : (0 : ℝ) ≤ 34445 / 10000)
    calc 34445 / 10000 * |slopeProd t (j + 1) - (34445 / 10000) ^ (j + 1)|
        ≤ 34445 / 10000 * (34445 / 10000 * |slopeProd t j - (34445 / 10000) ^ j|
          + |quinticSlope ((quintic^[j] t) ^ 2) - 34445 / 10000| * |slopeProd t j|) :=
          mul_le_mul_of_nonneg_left h4 (by norm_num)
      _ = 34445 / 10000 * (34445 / 10000 * |slopeProd t j - (34445 / 10000) ^ j|)
          + 34445 / 10000 * (|quinticSlope ((quintic^[j] t) ^ 2) - 34445 / 10000| * |slopeProd t j|) := by ring
      _ ≤ _ + _ := add_le_add h5 h6
      _ = _ := by ring

lemma quintic_iterate_neg (k : ℕ) (t : ℝ) : quintic^[k] (-t) = -quintic^[k] t := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [Function.iterate_succ_apply', Function.iterate_succ_apply', ih]
    unfold quintic
    ring

lemma slopeProd_neg (t : ℝ) (j : ℕ) : slopeProd (-t) j = slopeProd t j := by
  unfold slopeProd
  simp only [quintic_iterate_neg, neg_sq]

/-- P92 (9.4): |q'(t) - A| ≤ A K₀ t² on [-1, 1]. -/
lemma quintic_deriv_dev {t : ℝ} (ht : |t| ≤ 1) :
    HasDerivAt (quintic^[5]) (slopeProd t 5) t ∧
      |slopeProd t 5 - 3.4445 ^ 5|
        ≤ 3.4445 ^ 5 * (3 * 4.775 / 3.4445 * ∑ j ∈ Finset.range 5, 3.4445 ^ (2 * j)) * t ^ 2 := by
  refine ⟨hasDerivAt_quintic_iterate 5 t, ?_⟩
  have heven : slopeProd t 5 = slopeProd |t| 5 := by
    rcases le_total 0 t with h | h
    · rw [abs_of_nonneg h]
    · rw [abs_of_nonpos h, slopeProd_neg]
  have h := slopeProd_dev (abs_nonneg t) ht 5
  rw [← heven, sq_abs] at h
  have e1 : (3.4445 : ℝ) = 34445 / 10000 := by norm_num
  have e2 : (4.775 : ℝ) = 4775 / 1000 := by norm_num
  rw [e1, e2]
  simp only [Finset.sum_range_succ, Finset.sum_range_zero] at h ⊢
  norm_num at h ⊢
  nlinarith [abs_nonneg (slopeProd t 5 - (34445 / 10000) ^ 5 : ℝ), sq_nonneg t]

lemma damping_arith : (3 * 4.775 / 3.4445 * ∑ j ∈ Finset.range 5, (3.4445 : ℝ) ^ (2 * j)) < 90000 ∧
    (301 : ℝ) ^ 4 - 90000 * 302 ^ 2 > 0 := by
  constructor <;> norm_num [Finset.sum_range_succ]

lemma damping_bracket {K e : ℝ} (hK : K < 90000) (he : 301 ≤ e) : K / e ^ 3 < e / (1 + e) ^ 2 := by
  have he0 : 0 < e := by linarith
  have h1 : 301 ^ 2 * (1 + e) ≤ 302 * e ^ 2 := by nlinarith [mul_nonneg (sub_nonneg.2 he) (sub_nonneg.2 he)]
  have h2 : 90000 * (1 + e) ^ 2 < e ^ 4 := by
    have : (90000 : ℝ) * (302 ^ 2) < 301 ^ 4 := by norm_num
    nlinarith [mul_nonneg (sub_nonneg.2 h1) (add_nonneg (mul_nonneg (by norm_num : (0 : ℝ) ≤ 302) (sq_nonneg e))
      (mul_nonneg (by norm_num : (0 : ℝ) ≤ 301 ^ 2) (by linarith : (0 : ℝ) ≤ 1 + e))), sq_nonneg (1 + e)]
  rw [div_lt_div_iff₀ (by positivity) (by positivity)]
  nlinarith [sq_nonneg (1 + e), mul_pos he0 he0]

end TensorEngine.PostFilter
