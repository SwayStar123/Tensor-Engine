-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.SquareValidity
import TensorEngine.Proofs.Limits.Clip

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

/-- Increase the PL degree or constant for a scalar witness map. -/
theorem scalar_pl_mono {f : ℝ → ℝ} {L L' : ℝ} {p q : ℕ}
    (hf : Limits.PLn f L p) (hL : 0 ≤ L) (hLL : L ≤ L') (hpq : p ≤ q) :
    Limits.PLn f L' q := by
  intro x y
  have hbase : 1 ≤ 1 + ‖x‖ + ‖y‖ := by linarith [norm_nonneg x,norm_nonneg y]
  exact (hf x y).trans (mul_le_mul_of_nonneg_right
    ((mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hbase hpq) hL).trans
      (mul_le_mul_of_nonneg_right hLL (by positivity))) (norm_nonneg _))

/-- Scaling a scalar witness map scales its PL constant. -/
theorem scalar_pl_mul {f : ℝ → ℝ} {L : ℝ} {p : ℕ} (hf : Limits.PLn f L p) (a : ℝ) :
    Limits.PLn (fun x => a*f x) (|a| *L) p := by
  intro x y
  rw [← mul_sub, abs_mul, mul_assoc (|a| *L), mul_assoc]
  exact mul_le_mul_of_nonneg_left (by simpa only [mul_assoc] using hf x y) (abs_nonneg _)

/-- The real power of the thresholded ReLU has the same PL degree as its unshifted gate. -/
theorem reluPow_pl (p : ℕ) (T : ℝ) :
    Limits.PLn (reluPow p T) ((p+1 : ℝ)*(1+|T|)^p) p := by
  intro x y
  let h (v : ℝ) := max (v-T) 0
  have hn (v : ℝ) : 0 ≤ h v := le_max_right _ _
  have hd : |h x - h y| ≤ |x-y| := by
    have hh := abs_max_sub_max_le_max (x-T) (0:ℝ) (y-T) (0:ℝ)
    simpa only [h, sub_self, abs_zero, max_eq_left (abs_nonneg (x-y)), sub_sub_sub_cancel_right] using hh
  have hbound (v : ℝ) : |h v| ≤ |v| + |T| := by
    rw [abs_of_nonneg (hn v)]
    exact max_le ((le_abs_self _).trans (abs_sub _ _)) (by positivity)
  let s := 1+‖x‖+‖y‖
  have hm : max |h x| |h y| ≤ (1+|T|)*s := by
    have hs : 1 ≤ s := by unfold s; linarith [norm_nonneg x,norm_nonneg y]
    have hp : |T| ≤ |T| *s := (le_mul_of_one_le_right (abs_nonneg _) hs)
    have hsx : |x| ≤ s := by unfold s; rw [Real.norm_eq_abs,Real.norm_eq_abs]; linarith [abs_nonneg y]
    have hsy : |y| ≤ s := by unfold s; rw [Real.norm_eq_abs,Real.norm_eq_abs]; linarith [abs_nonneg x]
    rw [add_mul, one_mul]
    exact max_le ((hbound x).trans (add_le_add hsx hp)) ((hbound y).trans (add_le_add hsy hp))
  have hpow := abs_pow_sub_pow_le (h x) (h y) (p+1)
  simp only [Nat.add_sub_cancel, Nat.cast_add, Nat.cast_one] at hpow
  calc
    _ = |h x^(p+1)-h y^(p+1)| := rfl
    _ ≤ |h x-h y| *(p+1:ℝ)*max |h x| |h y| ^ p := hpow
    _ ≤ |x-y| *(p+1:ℝ)*((1+|T|)*s)^p := by
      exact mul_le_mul (mul_le_mul_of_nonneg_right hd (by positivity))
        (pow_le_pow_left₀ (by positivity) hm p) (by positivity) (by positivity)
    _ = _ := by simp only [mul_pow,Real.norm_eq_abs,s]; ring

/-- A 1-Lipschitz scalar map satisfies every PL degree. -/
theorem scalar_unit_pl (f : ℝ → ℝ) (h : ∀ x y, |f x-f y| ≤ |x-y|) (p : ℕ) :
    Limits.PLn f 1 p := by
  intro x y
  have hbase : 1 ≤ (1+‖x‖+‖y‖)^p := one_le_pow₀ (by linarith [norm_nonneg x,norm_nonneg y])
  refine (h x y).trans ?_
  rw [one_mul,Real.norm_eq_abs (x-y)]
  exact le_mul_of_one_le_left (abs_nonneg (x-y)) hbase

/-- Taking the minimum with a constant is 1-Lipschitz. -/
theorem min_const_lip (T x y : ℝ) : |min x T-min y T| ≤ |x-y| := by
  simpa only [sub_self,abs_zero,max_eq_left (abs_nonneg (x-y))] using
    abs_min_sub_min_le_max x T y T

/-- Composition with the finite safe accessor retains the PL degree. -/
theorem readAt_pl {k p : ℕ} {j : ℕ} {f : ℝ → ℝ} {L : ℝ} (hL : 0 ≤ L)
    (hf : Limits.PLn f L p) :
    Limits.PseudoLipschitz (fun u : Fin k → ℝ => f (readAt u j)) L p := by
  by_cases hj : j < k
  · simpa only [readAt, dite_eq_left hj] using coordinate_pl hL hf ⟨j,hj⟩
  · simpa only [readAt,dite_eq_right hj] using constant_pl (k := k) (p := p) hL (f 0)

/-- Safe accessor equality from the one declared coordinate. -/
theorem readAt_eq {k j : ℕ} {u v : Fin k → ℝ}
    (h : ∀ i : Fin k, i.val = j → u i = v i) :
    readAt u j = readAt v j := by
  by_cases hj : j < k
  · simpa only [readAt, dite_eq_left hj] using h ⟨j,hj⟩ rfl
  · simp [readAt,hj]

end TensorEngine.VardimReal.BetaStar
