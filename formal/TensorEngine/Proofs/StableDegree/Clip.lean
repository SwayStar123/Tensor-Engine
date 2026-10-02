/- Degree p > 1 test functions (round 4): the coordinatewise clip, the empirical tail of a (p+1)-th power, and
   the deterministic estimates behind the transfer of degree-p averages.

   Convention (`Limits.PseudoLipschitz f L p`): |f u − f u'| ≤ L (1 + ‖u‖ + ‖u'‖)^p ‖u − u'‖, so DEGREE p means
   growth ‖u‖^(p+1): degree 1 already contains ms(h) = (1/n) Σ h_i², products of two coordinates, ‖u‖²; degree 2
   contains cubic tests and degree 3 the fourth moments (1/n) Σ h_i⁴.

   The clip c_R(u) = (max(−R, min(R, u_c)))_c is 1-Lipschitz in the sup norm, equals the identity on ‖u‖ ≤ R, and
   moves a point by at most its norm. For f pseudo-Lipschitz of degree p, f ∘ c_R is globally Lipschitz
   (constant |L| (1 + 2R)^p) and f − f ∘ c_R is bounded by |L| 3^p ‖u‖^(p+1) on ‖u‖ > R and vanishes elsewhere:
   the high-degree part of a test function lives in the tail of ‖u‖^(p+1). -/
import TensorEngine.Proofs.StableDegree.Defs
import TensorEngine.Proofs.Programs.Stability.Transfer
import TensorEngine.Proofs.Limits.Netsor

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.StableDeg

open Limits (PseudoLipschitz)

variable {k : ℕ}

lemma abs_clip_sub_clip (R a b : ℝ) : |max (-R) (min R a) - max (-R) (min R b)| ≤ |a - b| := by
  rw [max_comm (-R) (min R a), max_comm (-R) (min R b)]
  refine (abs_max_sub_max_le_abs (min R a) (min R b) (-R)).trans ?_
  have h := abs_min_sub_min_le_max R a R b
  simpa using h

lemma clip_sub_le (R : ℝ) (u u' : Fin k → ℝ) : ‖clip R u - clip R u'‖ ≤ ‖u - u'‖ := by
  refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun c => ?_
  rw [Real.norm_eq_abs, Pi.sub_apply]
  refine (abs_clip_sub_clip R (u c) (u' c)).trans ?_
  have := norm_le_pi_norm (u - u') c
  rwa [Real.norm_eq_abs, Pi.sub_apply] at this

lemma abs_clip_le (R a : ℝ) (hR : 0 ≤ R) : |max (-R) (min R a)| ≤ |a| := by
  rw [abs_le]
  rcases le_total a (-R) with h | h
  · rw [min_eq_right (by linarith), max_eq_left h]
    constructor <;> linarith [abs_nonneg a, neg_abs_le a, le_abs_self a]
  · rcases le_total a R with h' | h'
    · rw [min_eq_right h', max_eq_right h]
      exact ⟨neg_abs_le a, le_abs_self a⟩
    · rw [min_eq_left h', max_eq_right (by linarith)]
      constructor <;> linarith [le_abs_self a]

lemma abs_clip_le_R (R a : ℝ) (hR : 0 ≤ R) : |max (-R) (min R a)| ≤ R := by
  rw [abs_le]
  constructor
  · exact le_max_left _ _
  · exact max_le (by linarith) (min_le_left _ _)

lemma abs_sub_clip_le (R a : ℝ) (hR : 0 ≤ R) : |a - max (-R) (min R a)| ≤ |a| := by
  rw [abs_le]
  rcases le_total a (-R) with h | h
  · rw [min_eq_right (by linarith), max_eq_left h]
    constructor <;> linarith [neg_abs_le a, le_abs_self a, abs_nonneg a]
  · rcases le_total a R with h' | h'
    · rw [min_eq_right h', max_eq_right h]
      constructor <;> linarith [abs_nonneg a]
    · rw [min_eq_left h', max_eq_right (by linarith)]
      constructor <;> linarith [neg_abs_le a, le_abs_self a, abs_nonneg a]

lemma clip_eq_of_abs_le (R a : ℝ) (h : |a| ≤ R) : max (-R) (min R a) = a := by
  rw [abs_le] at h
  rw [min_eq_right h.2, max_eq_right h.1]

lemma norm_clip_le_self (R : ℝ) (hR : 0 ≤ R) (u : Fin k → ℝ) : ‖clip R u‖ ≤ ‖u‖ := by
  refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun c => ?_
  rw [Real.norm_eq_abs]
  refine (abs_clip_le R (u c) hR).trans ?_
  have := norm_le_pi_norm u c
  rwa [Real.norm_eq_abs] at this

lemma norm_clip_le_R (R : ℝ) (hR : 0 ≤ R) (u : Fin k → ℝ) : ‖clip R u‖ ≤ R := by
  refine (pi_norm_le_iff_of_nonneg hR).2 fun c => ?_
  rw [Real.norm_eq_abs]
  exact abs_clip_le_R R (u c) hR

lemma norm_sub_clip_le (R : ℝ) (hR : 0 ≤ R) (u : Fin k → ℝ) : ‖u - clip R u‖ ≤ ‖u‖ := by
  refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun c => ?_
  rw [Real.norm_eq_abs, Pi.sub_apply]
  refine (abs_sub_clip_le R (u c) hR).trans ?_
  have := norm_le_pi_norm u c
  rwa [Real.norm_eq_abs] at this

lemma clip_eq_self (R : ℝ) {u : Fin k → ℝ} (h : ‖u‖ ≤ R) : clip R u = u := by
  funext c
  refine clip_eq_of_abs_le R (u c) ?_
  have := norm_le_pi_norm u c
  rw [Real.norm_eq_abs] at this
  linarith

/-! ### The clipped test function -/

section Clip

variable {f : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ}

/-- f ∘ clip_R is globally Lipschitz with constant |L| (1 + 2R)^p. -/
lemma lipschitz_clip (hf : PseudoLipschitz f L p) {R : ℝ} (hR : 0 ≤ R) (u u' : Fin k → ℝ) :
    |f (clip R u) - f (clip R u')| ≤ |L| * (1 + 2 * R) ^ p * ‖u - u'‖ := by
  have h := Limits.PseudoLipschitz.abs_const hf (clip R u) (clip R u')
  have h1 : (1 + ‖clip R u‖ + ‖clip R u'‖) ^ p ≤ (1 + 2 * R) ^ p :=
    pow_le_pow_left₀ (by positivity) (by linarith [norm_clip_le_R R hR u, norm_clip_le_R R hR u']) p
  calc |f (clip R u) - f (clip R u')|
      ≤ |L| * (1 + ‖clip R u‖ + ‖clip R u'‖) ^ p * ‖clip R u - clip R u'‖ := h
    _ ≤ |L| * (1 + 2 * R) ^ p * ‖u - u'‖ := by
        gcongr
        exact clip_sub_le R u u'

/-- f ∘ clip_R is pseudo-Lipschitz of degree 1 (it is Lipschitz). -/
lemma pseudoLipschitz_clip (hf : PseudoLipschitz f L p) {R : ℝ} (hR : 0 ≤ R) :
    PseudoLipschitz (fun u => f (clip R u)) (|L| * (1 + 2 * R) ^ p) 1 := by
  intro u u'
  refine (lipschitz_clip hf hR u u').trans ?_
  have : (1 : ℝ) ≤ (1 + ‖u‖ + ‖u'‖) ^ 1 := by
    rw [pow_one]; linarith [norm_nonneg u, norm_nonneg u']
  have hK : 0 ≤ |L| * (1 + 2 * R) ^ p := by positivity
  nlinarith [norm_nonneg (u - u'), mul_nonneg hK (norm_nonneg (u - u'))]

/-- The part of f above the clip level: |f u − f (clip_R u)| ≤ |L| 3^p ‖u‖^(p+1) 1{‖u‖ > R}. -/
lemma tail_bound (hf : PseudoLipschitz f L p) {R : ℝ} (hR : 1 ≤ R) (u : Fin k → ℝ) :
    |f u - f (clip R u)| ≤ if R < ‖u‖ then |L| * 3 ^ p * ‖u‖ ^ (p + 1) else 0 := by
  have hR0 : 0 ≤ R := by linarith
  split_ifs with h
  · have h1 := Limits.PseudoLipschitz.abs_const hf u (clip R u)
    have hu1 : 1 ≤ ‖u‖ := hR.trans h.le
    have hb : (1 + ‖u‖ + ‖clip R u‖) ^ p ≤ (3 * ‖u‖) ^ p :=
      pow_le_pow_left₀ (by positivity) (by linarith [norm_clip_le_self R hR0 u]) p
    calc |f u - f (clip R u)| ≤ |L| * (1 + ‖u‖ + ‖clip R u‖) ^ p * ‖u - clip R u‖ := h1
      _ ≤ |L| * (3 * ‖u‖) ^ p * ‖u‖ := by
          gcongr
          exact norm_sub_clip_le R hR0 u
      _ = |L| * 3 ^ p * ‖u‖ ^ (p + 1) := by rw [mul_pow, pow_succ]; ring
  · rw [clip_eq_self R (not_lt.1 h), sub_self, abs_zero]

end Clip

/-! ### Empirical tails -/

lemma tailPow_nonneg (q : ℕ) (R : ℝ) {n : ℕ} (G : Fin n → Fin k → ℝ) : 0 ≤ tailPow q R G :=
  div_nonneg (sum_nonneg fun i _ => by split_ifs <;> positivity) (Nat.cast_nonneg n)

/-- The tail is non-increasing in the level. -/
lemma tailPow_anti (q : ℕ) {R R' : ℝ} (h : R ≤ R') {n : ℕ} (G : Fin n → Fin k → ℝ) :
    tailPow q R' G ≤ tailPow q R G := by
  unfold tailPow
  refine div_le_div_of_nonneg_right (sum_le_sum fun i _ => ?_) (Nat.cast_nonneg n)
  by_cases h2 : R' < ‖G i‖ ^ q
  · simp [h2, lt_of_le_of_lt h h2]
  · simp only [h2, ite_false]
    split_ifs <;> positivity

/-- The tail at level R^q is the tail of the indicator of ‖G_i‖ > R. -/
lemma tailPow_pow_eq {q : ℕ} (hq : q ≠ 0) {R : ℝ} (hR : 0 ≤ R) {n : ℕ} (G : Fin n → Fin k → ℝ) :
    tailPow q (R ^ q) G = (∑ i, if R < ‖G i‖ then ‖G i‖ ^ q else 0) / n := by
  unfold tailPow
  congr 1
  refine sum_congr rfl fun i _ => ?_
  exact if_congr (pow_lt_pow_iff_left₀ hR (norm_nonneg _) hq) rfl rfl

end TensorEngine.Programs.StableDeg
