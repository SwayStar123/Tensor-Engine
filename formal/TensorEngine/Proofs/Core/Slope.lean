/- Soundness of the whole-row slope decision (`Core/Slope.lean`, P442).

   A row whose energy (its RMS `exp y` to the power `p`) at width `exp x` is a nonnegative combination of powers
   `exp (p a_k x)` has every pairwise secant of its log RMS `y`, and so its least-squares log-log slope, between the
   least and greatest RMS exponent
   (`expansion_lower`, `expansion_upper`, `pairSlope_lower`, `pairSlope_upper`, `ols_eq_pairSlope`). `certify`'s bounds
   are its terms' least and greatest exponents (`certify_lower`, `certify_upper`), and a side a judge rejects is never
   a true bound's, given the measured slope within the error bound (`judgeLower_sound`, `judgeUpper_sound`). `sound`
   composes them: a row with such an expansion, every power between two of its terms' exponents, is never rejected.
   Unproved premises, the caller's: the row's energy is that expansion exactly at the sampled widths (fixed
   coefficients: exact powers, width-fixed nonnegative cross terms; a derived exponent alone is asymptotic and gives
   none), its terms are all listed, and the measured slope is within `err` of the least-squares slope of that energy's
   log (a seed estimator's error is a statistical bound). -/
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Analysis.SpecialFunctions.Exp
import TensorEngine.Core.Slope

namespace TensorEngine.Core.Slope

open Finset

/-- The least-squares slope of `y` on `x` over `m` points (`np.polyfit`'s degree-one coefficient). -/
noncomputable def ols {m : ℕ} (x y : Fin m → ℝ) : ℝ :=
  ((m : ℝ) * ∑ i, x i * y i - (∑ i, x i) * ∑ i, y i) /
    ((m : ℝ) * ∑ i, x i * x i - (∑ i, x i) * ∑ i, x i)

/-- Every ordered pair's product of spreads. -/
noncomputable def pairSlope {m : ℕ} (x y : Fin m → ℝ) : ℝ :=
  (∑ i, ∑ j, (x j - x i) * (y j - y i)) / ∑ i, ∑ j, (x j - x i) * (x j - x i)

theorem pair_sum {m : ℕ} (x y : Fin m → ℝ) :
    ∑ i, ∑ j, (x j - x i) * (y j - y i) = 2 * ((m : ℝ) * ∑ i, x i * y i - (∑ i, x i) * ∑ i, y i) := by
  have h : ∀ i j, (x j - x i) * (y j - y i) = x j * y j + x i * y i - x j * y i - x i * y j := fun i j => by ring
  simp only [h, Finset.sum_sub_distrib, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, nsmul_eq_mul]
  simp only [← Finset.mul_sum, ← Finset.sum_mul]
  ring

/-- The least-squares slope is the pairwise secants' average weighted by their squared spreads. -/
theorem ols_eq_pairSlope {m : ℕ} (x y : Fin m → ℝ) : ols x y = pairSlope x y := by
  rw [pairSlope, pair_sum, pair_sum, ols, mul_div_mul_left _ _ (two_ne_zero : (2 : ℝ) ≠ 0)]

theorem pairSlope_lower {m : ℕ} (x y : Fin m → ℝ) (L : ℝ) (hpos : 0 < ∑ i, ∑ j, (x j - x i) * (x j - x i))
    (hsec : ∀ i j, x i ≤ x j → L * (x j - x i) ≤ y j - y i) : L ≤ pairSlope x y := by
  have term : ∀ i j, L * ((x j - x i) * (x j - x i)) ≤ (x j - x i) * (y j - y i) := by
    intro i j
    rcases le_total (x i) (x j) with h | h
    · nlinarith [mul_le_mul_of_nonneg_left (hsec i j h) (sub_nonneg.mpr h)]
    · nlinarith [mul_le_mul_of_nonneg_left (hsec j i h) (sub_nonneg.mpr h)]
  have hsum := Finset.sum_le_sum fun i (_ : i ∈ univ) => Finset.sum_le_sum fun j (_ : j ∈ univ) => term i j
  simp only [← Finset.mul_sum] at hsum
  exact (le_div_iff₀ hpos).mpr hsum

theorem pairSlope_upper {m : ℕ} (x y : Fin m → ℝ) (U : ℝ) (hpos : 0 < ∑ i, ∑ j, (x j - x i) * (x j - x i))
    (hsec : ∀ i j, x i ≤ x j → y j - y i ≤ U * (x j - x i)) : pairSlope x y ≤ U := by
  have term : ∀ i j, (x j - x i) * (y j - y i) ≤ U * ((x j - x i) * (x j - x i)) := by
    intro i j
    rcases le_total (x i) (x j) with h | h
    · nlinarith [mul_le_mul_of_nonneg_left (hsec i j h) (sub_nonneg.mpr h)]
    · nlinarith [mul_le_mul_of_nonneg_left (hsec j i h) (sub_nonneg.mpr h)]
  have hsum := Finset.sum_le_sum fun i (_ : i ∈ univ) => Finset.sum_le_sum fun j (_ : j ∈ univ) => term i j
  simp only [← Finset.mul_sum] at hsum
  exact (div_le_iff₀ hpos).mpr hsum

private theorem spread {p a b u v : ℝ} (hp : 0 < p) (hab : a ≤ b) (huv : u ≤ v) :
    p * a * v + p * b * u ≤ p * a * u + p * b * v := by
  nlinarith [mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hab (sub_nonneg.mpr huv)) hp.le]

/-- A nonnegative power expansion of the energy grows at least at its least power between any two widths. -/
theorem expansion_lower {m K : ℕ} (x y : Fin m → ℝ) (c a : Fin K → ℝ) (p L : ℝ) (hp : 0 < p)
    (hc : ∀ k, 0 ≤ c k) (ha : ∀ k, L ≤ a k)
    (hY : ∀ j, Real.exp (p * y j) = ∑ k, c k * Real.exp (p * a k * x j)) :
    ∀ i j, x i ≤ x j → L * (x j - x i) ≤ y j - y i := by
  intro i j hij
  have key : Real.exp (p * y i + p * L * (x j - x i)) ≤ Real.exp (p * y j) := by
    rw [hY j, Real.exp_add, hY i, Finset.sum_mul]
    refine Finset.sum_le_sum fun k _ => ?_
    rw [mul_assoc (c k), ← Real.exp_add]
    refine mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr ?_) (hc k)
    nlinarith [spread hp (ha k) hij]
  have h := Real.exp_le_exp.mp key
  have h' : p * (L * (x j - x i)) ≤ p * (y j - y i) := by nlinarith [h]
  exact le_of_mul_le_mul_left h' hp

/-- A nonnegative power expansion of the energy grows at most at its greatest power between any two widths. -/
theorem expansion_upper {m K : ℕ} (x y : Fin m → ℝ) (c a : Fin K → ℝ) (p U : ℝ) (hp : 0 < p)
    (hc : ∀ k, 0 ≤ c k) (ha : ∀ k, a k ≤ U)
    (hY : ∀ j, Real.exp (p * y j) = ∑ k, c k * Real.exp (p * a k * x j)) :
    ∀ i j, x i ≤ x j → y j - y i ≤ U * (x j - x i) := by
  intro i j hij
  have key : Real.exp (p * y j) ≤ Real.exp (p * y i + p * U * (x j - x i)) := by
    rw [hY j, Real.exp_add, hY i, Finset.sum_mul]
    refine Finset.sum_le_sum fun k _ => ?_
    rw [mul_assoc (c k), ← Real.exp_add]
    refine mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr ?_) (hc k)
    nlinarith [spread hp (ha k) hij]
  have h := Real.exp_le_exp.mp key
  have h' : p * (y j - y i) ≤ p * (U * (x j - x i)) := by nlinarith [h]
  exact le_of_mul_le_mul_left h' hp

theorem least_le_self : ∀ (a : ℚ) (es : List ℚ), least a es ≤ a
  | a, [] => le_rfl
  | a, e :: es => by
    simp only [least]
    refine le_trans (least_le_self _ es) ?_
    split_ifs with h
    · exact h.le
    · exact le_rfl

theorem least_le_mem : ∀ (a : ℚ) (es : List ℚ), ∀ e ∈ es, least a es ≤ e
  | _, [], _, h => by cases h
  | a, x :: es, e, h => by
    simp only [least]
    rcases List.mem_cons.mp h with rfl | h
    · refine le_trans (least_le_self _ es) ?_
      split_ifs with hx
      · exact le_rfl
      · exact not_lt.mp hx
    · exact least_le_mem _ es e h

theorem self_le_greatest : ∀ (a : ℚ) (es : List ℚ), a ≤ greatest a es
  | a, [] => le_rfl
  | a, e :: es => by
    simp only [greatest]
    refine le_trans ?_ (self_le_greatest _ es)
    split_ifs with h
    · exact h.le
    · exact le_rfl

theorem mem_le_greatest : ∀ (a : ℚ) (es : List ℚ), ∀ e ∈ es, e ≤ greatest a es
  | _, [], _, h => by cases h
  | a, x :: es, e, h => by
    simp only [greatest]
    rcases List.mem_cons.mp h with rfl | h
    · refine le_trans ?_ (self_le_greatest _ es)
      split_ifs with hx
      · exact le_rfl
      · exact not_lt.mp hx
    · exact mem_le_greatest _ es e h

/-- A certified lower bound is at most every term's exponent. -/
theorem certify_lower {ts : List (Option ℚ)} {nonneg : Bool} {L : ℚ} (h : (certify ts nonneg).1 = .bound L) :
    ∀ e, some e ∈ ts → L ≤ e := by
  intro e he
  have hmem : e ∈ ts.filterMap (fun x => x) := List.mem_filterMap.mpr ⟨some e, he, rfl⟩
  unfold certify at h
  cases hm : firstMissing ts 0 with
  | some i => simp [hm] at h
  | none =>
    cases hf : ts.filterMap (fun x => x) with
    | nil => rw [hf] at hmem; cases hmem
    | cons e₀ es =>
      cases nonneg with
      | false => simp [hm, hf] at h
      | true =>
        simp [hm, hf] at h
        subst h
        rw [hf] at hmem
        rcases List.mem_cons.mp hmem with rfl | hes
        · exact least_le_self _ _
        · exact least_le_mem _ _ _ hes

/-- A certified upper bound is at least every term's exponent. -/
theorem certify_upper {ts : List (Option ℚ)} {nonneg : Bool} {U : ℚ} (h : (certify ts nonneg).2 = .bound U) :
    ∀ e, some e ∈ ts → e ≤ U := by
  intro e he
  have hmem : e ∈ ts.filterMap (fun x => x) := List.mem_filterMap.mpr ⟨some e, he, rfl⟩
  unfold certify at h
  cases hm : firstMissing ts 0 with
  | some i => simp [hm] at h
  | none =>
    cases hf : ts.filterMap (fun x => x) with
    | nil => rw [hf] at hmem; cases hmem
    | cons e₀ es =>
      cases nonneg with
      | false => simp [hm, hf] at h
      | true =>
        simp [hm, hf] at h
        subst h
        rw [hf] at hmem
        rcases List.mem_cons.mp hmem with rfl | hes
        · exact self_le_greatest _ _
        · exact mem_le_greatest _ _ _ hes

/-- The lower side never rejects a slope whose true value is at least its bound. -/
theorem judgeLower_sound {L lo hi tol err : ℚ} {S Ŝ : ℝ} (hL : (L : ℝ) ≤ S) (htol : 0 ≤ tol)
    (herr : |Ŝ - S| ≤ err) (hhi : Ŝ ≤ hi) : judgeLower (.bound L) lo hi tol err ≠ .rejects := by
  simp only [judgeLower]
  split_ifs with h h'
  · exfalso
    have hq : (hi : ℝ) < (L : ℝ) - tol - err := by exact_mod_cast h
    have ht : (0 : ℝ) ≤ tol := by exact_mod_cast htol
    have he := (abs_le.mp herr).1
    linarith
  · decide
  · decide

/-- The upper side never rejects a slope whose true value is at most its bound. -/
theorem judgeUpper_sound {U lo hi tol err : ℚ} {S Ŝ : ℝ} (hU : S ≤ (U : ℝ)) (htol : 0 ≤ tol)
    (herr : |Ŝ - S| ≤ err) (hlo : (lo : ℝ) ≤ Ŝ) : judgeUpper (.bound U) lo hi tol err ≠ .rejects := by
  simp only [judgeUpper]
  split_ifs with h h'
  · exfalso
    have hq : (U : ℝ) + tol + err < (lo : ℝ) := by exact_mod_cast h
    have ht : (0 : ℝ) ≤ tol := by exact_mod_cast htol
    have he := (abs_le.mp herr).2
    linarith
  · decide
  · decide

/-- The decision never rejects a row whose energy is a nonnegative power expansion with every power between two of
    its terms' exponents, given a measured slope `Ŝ` within `err` of its least-squares slope and enclosed in
    `[lo, hi]`. -/
theorem sound {m K : ℕ} (ts : List (Option ℚ)) (nonneg : Bool) (x y : Fin m → ℝ) (c a : Fin K → ℝ) (p : ℝ)
    (hp : 0 < p) (hc : ∀ k, 0 ≤ c k)
    (hspan : ∀ k, ∃ e₁ e₂, some e₁ ∈ ts ∧ some e₂ ∈ ts ∧ (e₁ : ℝ) ≤ a k ∧ a k ≤ e₂)
    (hY : ∀ j, Real.exp (p * y j) = ∑ k, c k * Real.exp (p * a k * x j))
    (hpos : 0 < ∑ i, ∑ j, (x j - x i) * (x j - x i))
    {lo hi tol err : ℚ} {Ŝ : ℝ} (htol : 0 ≤ tol) (herr : |Ŝ - ols x y| ≤ err) (hlo : (lo : ℝ) ≤ Ŝ)
    (hhi : Ŝ ≤ hi) :
    judgeLower (certify ts nonneg).1 lo hi tol err ≠ .rejects ∧
      judgeUpper (certify ts nonneg).2 lo hi tol err ≠ .rejects := by
  constructor
  · cases hl : (certify ts nonneg).1 with
    | bound L =>
      have ha : ∀ k, (L : ℝ) ≤ a k := fun k => by
        obtain ⟨e₁, _, he₁, _, h₁, _⟩ := hspan k
        exact le_trans (by exact_mod_cast certify_lower hl e₁ he₁) h₁
      have hS : (L : ℝ) ≤ ols x y := by
        rw [ols_eq_pairSlope]
        exact pairSlope_lower x y L hpos (expansion_lower x y c a p L hp hc ha hY)
      exact judgeLower_sound hS htol herr hhi
    | _ => simp [judgeLower]
  · cases hu : (certify ts nonneg).2 with
    | bound U =>
      have ha : ∀ k, a k ≤ (U : ℝ) := fun k => by
        obtain ⟨_, e₂, _, he₂, _, h₂⟩ := hspan k
        exact le_trans h₂ (by exact_mod_cast certify_upper hu e₂ he₂)
      have hS : ols x y ≤ (U : ℝ) := by
        rw [ols_eq_pairSlope]
        exact pairSlope_upper x y U hpos (expansion_upper x y c a p U hp hc ha hY)
      exact judgeUpper_sound hS htol herr hlo
    | _ => simp [judgeUpper]

end TensorEngine.Core.Slope
