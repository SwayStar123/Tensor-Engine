/- Pointwise monotone-shift bound used for tanh and sigmoid under Adam. -/
import TensorEngine.Proofs.Coefficients.SmoothShift
import Mathlib.Basic.Real.Sign

namespace TensorEngine.ShiftExp

/-- A monotone function changes at least as much over a longer interval in the same direction. -/
private lemma monotone_shift_abs_mono {F : ℝ → ℝ} (hmono : Monotone F) (s q d m : ℝ)
    (hq : q = 1 ∨ q = -1) (hd : 0 ≤ d) (hdm : d ≤ m) :
    |F (s - q * d) - F s| ≤ |F (s - q * m) - F s| := by
  rcases hq with rfl | rfl
  · have hsm : s - m ≤ s - d := sub_le_sub_left hdm s
    have h1 := hmono hsm
    have h2 := hmono (sub_le_self s hd)
    simp only [one_mul]
    rw [abs_of_nonpos (sub_nonpos.mpr h2), abs_of_nonpos (sub_nonpos.mpr (h1.trans h2))]
    linarith
  · have hsm : s - -1 * d ≤ s - -1 * m := by linarith
    have h1 := hmono (le_add_of_nonneg_right hd : s ≤ s + d)
    have h2 := hmono hsm
    simp only [neg_mul, one_mul, sub_neg_eq_add] at hsm h2 ⊢
    rw [abs_of_nonneg (sub_nonneg.mpr h1), abs_of_nonneg (sub_nonneg.mpr (h1.trans h2))]
    linarith

/-- Taylor's theorem gives the local lower bound in either direction. -/
private lemma local_shift_lower {F F' : ℝ → ℝ} {S2 : ℝ}
    (hF : ∀ x, HasDerivAt F (F' x) x)
    (hLip : ∀ x y, |F' x - F' y| ≤ S2 * |x - y|)
    (hmono : Monotone F) (s q d L : ℝ)
    (hq : q = 1 ∨ q = -1) (hd : 0 ≤ d) (hdL : d ≤ L) :
    d * max (F' s - L * S2 / 2) 0 ≤ |F (s - q * d) - F s| := by
  have hS2 : 0 ≤ S2 := by
    have h := hLip 0 1
    simpa only [sub_zero, zero_sub, abs_neg, abs_one, mul_one] using
      (abs_nonneg (F' 0 - F' 1)).trans h
  rcases hq with rfl | rfl
  · have ht := Coefficients.taylor_second_order F F' S2 hF hLip s (-d)
    have hm := hmono (sub_le_self s hd)
    simp only [one_mul]
    rw [abs_of_nonpos (sub_nonpos.mpr hm)]
    have hlo := (abs_le.1 ht).2
    ring_nf at hlo
    by_cases hp : 0 ≤ F' s - L * S2 / 2
    · rw [max_eq_left hp]
      nlinarith [mul_le_mul_of_nonneg_left hdL hS2]
    · rw [max_eq_right (le_of_not_ge hp)]
      linarith
  · have ht := Coefficients.taylor_second_order F F' S2 hF hLip s d
    have hm := hmono (le_add_of_nonneg_right hd : s ≤ s + d)
    simp only [neg_mul, one_mul, sub_neg_eq_add]
    rw [abs_of_nonneg (sub_nonneg.mpr hm)]
    have hlo := (abs_le.1 ht).1
    by_cases hp : 0 ≤ F' s - L * S2 / 2
    · rw [max_eq_left hp]
      nlinarith [mul_le_mul_of_nonneg_left hdL hS2]
    · rw [max_eq_right (le_of_not_ge hp)]
      linarith

/-- **E4, pointwise.** Truncate a monotone shift at `L`, then apply the second-order Taylor bound. -/
theorem monotone_shift_pointwise {F F' : ℝ → ℝ} {S2 : ℝ}
    (hF : ∀ x, HasDerivAt F (F' x) x)
    (hLip : ∀ x y, |F' x - F' y| ≤ S2 * |x - y|)
    (hmono : Monotone F) (hF' : ∀ x, 0 ≤ F' x)
    (s u m L : ℝ) (hm : 0 ≤ m) (hm0 : u = 0 → m = 0) (hL : 0 ≤ L) :
    min m L * max (F' s - L * S2 / 2) 0 ≤
      |F (s - Real.sign u * m) - F s| := by
  by_cases hu : u = 0
  · have hz := hm0 hu
    subst u
    subst m
    rw [min_eq_left hL]
    simp
  have hsign : Real.sign u = 1 ∨ Real.sign u = -1 := by
    rcases lt_or_gt_of_ne hu with hu | hu
    · exact Or.inr (Real.sign_of_neg hu)
    · exact Or.inl (Real.sign_of_pos hu)
  have hd0 : 0 ≤ min m L := le_min hm hL
  have hdm : min m L ≤ m := min_le_left _ _
  exact (local_shift_lower hF hLip hmono s (Real.sign u) (min m L) L hsign hd0
    (min_le_right _ _)).trans
    (monotone_shift_abs_mono hmono s (Real.sign u) (min m L) m hsign hd0 hdm)


/-- The correlation form of the pointwise bound, with exactly the bracket later integrated. -/
theorem monotone_adam_pointwise {F F' : ℝ → ℝ} {S2 : ℝ}
    (hF : ∀ x, HasDerivAt F (F' x) x)
    (hLip : ∀ x y, |F' x - F' y| ≤ S2 * |x - y|)
    (hmono : Monotone F) (hF' : ∀ x, 0 ≤ F' x)
    (s u k η ε L : ℝ) (hk : 0 < k) (hη : 0 ≤ η) (hε : 0 ≤ ε)
    (hL : 0 < L) (hLη : L ≤ k * η / 2) :
    L * (k * |u| * (F' s - L * S2 / 2) - ε) / k ≤
      -u * (F (s - k * η * ((k * F' s * u) / (|k * F' s * u| + ε))) - F s) := by
  set a := F' s - L * S2 / 2
  set g := k * F' s * u
  set ψ := g / (|g| + ε)
  set m := k * η * |ψ|
  have hm : 0 ≤ m := mul_nonneg (mul_nonneg hk.le hη) (abs_nonneg _)
  have hψdir : ψ = Real.sign u * |ψ| := by
    rcases lt_trichotomy u 0 with hu | rfl | hu
    · rw [Real.sign_of_neg hu]
      by_cases hx : F' s = 0
      · simp [ψ, g, hx]
      · have hxpos : 0 < F' s := lt_of_le_of_ne (hF' s) (Ne.symm hx)
        have hg : g < 0 := by
          dsimp [g]
          exact mul_neg_of_pos_of_neg (mul_pos hk hxpos) hu
        rw [abs_of_neg (div_neg_of_neg_of_pos hg
          (add_pos_of_pos_of_nonneg (abs_pos.2 hg.ne) hε))]
        ring
    · simp [ψ, g]
    · rw [Real.sign_of_pos hu]
      have hg : 0 ≤ g := by
        dsimp [g]
        exact mul_nonneg (mul_nonneg hk.le (hF' s)) hu.le
      dsimp [ψ]
      rw [one_mul, abs_of_nonneg (div_nonneg hg (add_nonneg (abs_nonneg g) hε))]
  have hshift : k * η * ψ = Real.sign u * m := by
    rw [hψdir]
    dsimp [m]
    ring
  have halign : -u * (F (s - k * η * ψ) - F s) =
      |u| * |F (s - Real.sign u * m) - F s| := by
    rw [hshift]
    rcases lt_trichotomy u 0 with hu | rfl | hu
    · rw [Real.sign_of_neg hu, abs_of_neg hu]
      have hFs : F s ≤ F (s - -1 * m) := hmono (by linarith)
      rw [abs_of_nonneg (sub_nonneg.mpr hFs)]
    · simp
    · rw [Real.sign_of_pos hu, abs_of_pos hu]
      have hFs : F (s - 1 * m) ≤ F s := hmono (by linarith)
      rw [abs_of_nonpos (sub_nonpos.mpr hFs)]
      ring
  rw [halign]
  by_cases hb : 0 < k * |u| * a - ε
  · have hu : u ≠ 0 := by
      intro hz
      subst u
      simp at hb
      linarith
    have ha : 0 < a := by
      by_contra hn
      have := mul_nonpos_of_nonneg_of_nonpos (mul_nonneg hk.le (abs_nonneg u)) (le_of_not_gt hn)
      linarith
    have hgε : ε < |g| := by
      have hS : 0 ≤ S2 := by
        have h := hLip 0 1
        simpa only [sub_zero, zero_sub, abs_neg, abs_one, mul_one] using
          (abs_nonneg (F' 0 - F' 1)).trans h
      have hx : a ≤ F' s := by
        dsimp [a]
        nlinarith [hL.le]
      have := mul_le_mul_of_nonneg_left hx (mul_nonneg hk.le (abs_nonneg u))
      rw [abs_mul, abs_mul, abs_of_pos hk, abs_of_nonneg (hF' s)] at *
      nlinarith
    have hg0 : g ≠ 0 := abs_pos.mp (hε.trans_lt hgε)
    have hhalf : (1 / 2 : ℝ) ≤ |ψ| := by
      dsimp [ψ]
      rw [abs_div, abs_of_pos (add_pos_of_pos_of_nonneg (abs_pos.2 hg0) hε)]
      apply (le_div_iff₀ (add_pos_of_pos_of_nonneg (abs_pos.2 hg0) hε)).2
      nlinarith
    have hLm : L ≤ m := by dsimp [m]; nlinarith
    have hp := monotone_shift_pointwise hF hLip hmono hF' s u m L hm (fun hz => (hu hz).elim) hL.le
    rw [min_eq_right hLm, max_eq_left ha.le] at hp
    have hk0 := hk.le
    calc
      L * (k * |u| * a - ε) / k ≤ |u| * (L * a) := by
        apply (div_le_iff₀ hk).2
        nlinarith [mul_nonneg hL.le hε]
      _ ≤ |u| * |F (s - Real.sign u * m) - F s| :=
        mul_le_mul_of_nonneg_left hp (abs_nonneg u)
  · have hlhs : L * (k * |u| * a - ε) / k ≤ 0 := by
      exact div_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonneg_of_nonpos hL.le (le_of_not_gt hb)) hk.le
    exact hlhs.trans (mul_nonneg (abs_nonneg u) (abs_nonneg _))

end TensorEngine.ShiftExp
