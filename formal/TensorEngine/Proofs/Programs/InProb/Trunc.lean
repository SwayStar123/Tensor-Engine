/- A bounded Lipschitz map of products of two unbounded close vectors is close (`close_lip_bdd_mul`), with only mean
   squares of the second versions bounded in probability: products of two unbounded close rows are not close in mean
   square in general, but a bounded map only sees the products where both factors are moderate (the rest is small in
   probability, by the truncation level s of `toZero_of_trunc`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.InProb.Outer

open MeasureTheory ProbabilityTheory Filter Finset Topology

noncomputable section

namespace TensorEngine.Programs.InProb

open Stab

variable {M : ℕ}

/-- |Y| ≤ s |W| + Z / s for every s > 0, with W → 0 and Z bounded in probability: Y → 0. -/
lemma toZero_of_trunc {Y W Z : RV M} (hW : ToZero W) (hZ : BddInProb Z)
    (h : ∀ n Ws, ∀ s : ℝ, 0 < s → |Y n Ws| ≤ s * |W n Ws| + Z n Ws / s) : ToZero Y := by
  intro ε hε
  rw [ENNReal.tendsto_nhds_zero]
  intro δ hδ
  obtain ⟨B, hB⟩ := hZ (δ / 2) (ENNReal.half_pos hδ.ne')
  have hB1 : 0 < |B| + 1 := by positivity
  set s := 2 * (|B| + 1) / ε with hs
  have hs0 : 0 < s := by positivity
  filter_upwards [hB, ENNReal.tendsto_nhds_zero.1 (hW (ε / (2 * s)) (by positivity)) (δ / 2)
    (ENNReal.half_pos hδ.ne')] with n h1 h2
  refine (measure_mono (t := {Ws | B < Z n Ws} ∪ {Ws | ε / (2 * s) ≤ |W n Ws|}) ?_).trans
    ((measure_union_le _ _).trans ((add_le_add h1 h2).trans (ENNReal.add_halves δ).le))
  intro Ws hw
  have hw' : ε ≤ |Y n Ws| := hw
  by_contra hc
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_lt, not_le] at hc
  obtain ⟨hZB, hWs⟩ := hc
  have h3 := h n Ws s hs0
  have h4 : Z n Ws / s ≤ ε / 2 := by
    rw [div_le_iff₀ hs0, hs]
    have : ε / 2 * (2 * (|B| + 1) / ε) = |B| + 1 := by field_simp
    rw [this]
    linarith [le_abs_self B]
  have h5 : s * |W n Ws| < ε / 2 := by
    calc s * |W n Ws| < s * (ε / (2 * s)) := mul_lt_mul_of_pos_left hWs hs0
      _ = ε / 2 := by field_simp
  linarith

section Det

variable {t : ℕ} {g : (Fin t → ℝ) → ℝ} {B L : ℝ}

/-- At truncation level s, the squared change of a bounded Lipschitz map under a change of the factors of a product
    is at most the squared changes of the factors, where both are below s, and the squares of the factors else. -/
lemma sq_sub_le_trunc (hB : ∀ x, |g x| ≤ B) (hL : ∀ x y, |g x - g y| ≤ L * ‖x - y‖)
    (x y x' y' : Fin t → ℝ) {s : ℝ} (hs : 0 < s) :
    (g (fun r => x r * y r) - g (fun r => x' r * y' r)) ^ 2
      ≤ 2 * L ^ 2 * s * ∑ r, ((x r - x' r) ^ 2 + (y r - y' r) ^ 2) + 4 * B ^ 2 / s * ∑ r, (y r ^ 2 + x' r ^ 2) := by
  have hB0 : 0 ≤ B := (abs_nonneg _).trans (hB 0)
  have hA : 0 ≤ 2 * L ^ 2 * s * ∑ r, ((x r - x' r) ^ 2 + (y r - y' r) ^ 2) :=
    mul_nonneg (by positivity) (sum_nonneg fun r _ => by positivity)
  have hC : 0 ≤ 4 * B ^ 2 / s * ∑ r, (y r ^ 2 + x' r ^ 2) :=
    mul_nonneg (by positivity) (sum_nonneg fun r _ => by positivity)
  by_cases h : ∀ r, y r ^ 2 ≤ s ∧ x' r ^ 2 ≤ s
  · have h1 : (g (fun r => x r * y r) - g (fun r => x' r * y' r)) ^ 2
        ≤ L ^ 2 * ‖(fun r => x r * y r) - fun r => x' r * y' r‖ ^ 2 := by
      rw [← sq_abs, ← mul_pow]
      exact pow_le_pow_left₀ (abs_nonneg _) (hL _ _) 2
    have h2 := norm_sq_le_sum_sq ((fun r => x r * y r) - fun r => x' r * y' r)
    have h3 : ∀ r, ((fun r => x r * y r) - fun r => x' r * y' r) r ^ 2
        ≤ 2 * s * ((x r - x' r) ^ 2 + (y r - y' r) ^ 2) := fun r => by
      simp only [Pi.sub_apply]
      have e1 : x r * y r - x' r * y' r = (x r - x' r) * y r + x' r * (y r - y' r) := by ring
      have e2 : ((x r - x' r) * y r + x' r * (y r - y' r)) ^ 2
          ≤ 2 * ((x r - x' r) ^ 2 * y r ^ 2) + 2 * (x' r ^ 2 * (y r - y' r) ^ 2) := by
        nlinarith [sq_nonneg ((x r - x' r) * y r - x' r * (y r - y' r))]
      have e3 : (x r - x' r) ^ 2 * y r ^ 2 ≤ (x r - x' r) ^ 2 * s :=
        mul_le_mul_of_nonneg_left (h r).1 (sq_nonneg _)
      have e4 : x' r ^ 2 * (y r - y' r) ^ 2 ≤ s * (y r - y' r) ^ 2 :=
        mul_le_mul_of_nonneg_right (h r).2 (sq_nonneg _)
      rw [e1]
      nlinarith
    have h4 := sum_le_sum fun r (_ : r ∈ univ) => h3 r
    rw [← mul_sum] at h4
    calc _ ≤ L ^ 2 * ‖(fun r => x r * y r) - fun r => x' r * y' r‖ ^ 2 := h1
      _ ≤ L ^ 2 * (2 * s * ∑ r, ((x r - x' r) ^ 2 + (y r - y' r) ^ 2)) :=
          mul_le_mul_of_nonneg_left (h2.trans h4) (sq_nonneg L)
      _ = 2 * L ^ 2 * s * ∑ r, ((x r - x' r) ^ 2 + (y r - y' r) ^ 2) := by ring
      _ ≤ _ := le_add_of_nonneg_right hC
  · push Not at h
    obtain ⟨r0, hr0⟩ := h
    have hr : s < y r0 ^ 2 + x' r0 ^ 2 := by
      by_cases hy : y r0 ^ 2 ≤ s
      · linarith [hr0 hy, sq_nonneg (y r0)]
      · push Not at hy
        linarith [sq_nonneg (x' r0)]
    have h5 : s < ∑ r, (y r ^ 2 + x' r ^ 2) :=
      hr.trans_le (single_le_sum (f := fun r => y r ^ 2 + x' r ^ 2) (fun r _ => by positivity) (mem_univ r0))
    have h6 : (g (fun r => x r * y r) - g (fun r => x' r * y' r)) ^ 2 ≤ 4 * B ^ 2 := by
      have := (abs_sub _ _).trans (add_le_add (hB (fun r => x r * y r)) (hB fun r => x' r * y' r))
      rw [← sq_abs]
      nlinarith [abs_nonneg (g (fun r => x r * y r) - g fun r => x' r * y' r)]
    have h7 : 4 * B ^ 2 ≤ 4 * B ^ 2 / s * ∑ r, (y r ^ 2 + x' r ^ 2) := by
      rw [div_mul_eq_mul_div, le_div_iff₀ hs]
      exact mul_le_mul_of_nonneg_left h5.le (by positivity)
    linarith

end Det

/-- **A bounded Lipschitz map of products of close vectors is close**: with X_r, X'_r and Y_r, Y'_r close and the second
    versions bounded in mean square, g(X_r Y_r) and g(X'_r Y'_r) are close for g bounded and Lipschitz in the sup
    norm (no boundedness of the factors). -/
lemma close_lip_bdd_mul {t : ℕ} {X X' Y Y' : Fin t → RVec M} (hX : ∀ r, Close (X r) (X' r))
    (hY : ∀ r, Close (Y r) (Y' r)) (hX' : ∀ r, MsBdd (X' r)) (hY' : ∀ r, MsBdd (Y' r)) {g : (Fin t → ℝ) → ℝ}
    {B L : ℝ} (hB : ∀ x, |g x| ≤ B) (hL : ∀ x y, |g x - g y| ≤ L * ‖x - y‖) :
    Close (fun n Ws i => g fun r => X r n Ws i * Y r n Ws i) (fun n Ws i => g fun r => X' r n Ws i * Y' r n Ws i) := by
  have hB0 : 0 ≤ B := (abs_nonneg _).trans (hB 0)
  have hYb : ∀ r, BddInProb (M := M) fun n Ws => ms (Y r n Ws) := fun r => by
    have hd : BddInProb (M := M) fun n Ws => ms (fun i => Y r n Ws i - Y' r n Ws i) :=
      bddInProb_of_tendsto 0 fun ε hε => toZero_of_le (fun n Ws => by rw [sub_zero]) (msToZero_iff.1 (hY r)) ε hε
    refine bddInProb_of_le (fun n Ws => ?_) (bddInProb_add (bddInProb_const_mul hd (a := 2) zero_le_two)
      (bddInProb_const_mul (hY' r) (a := 2) zero_le_two))
    have := ms_add_le' (fun i => Y r n Ws i - Y' r n Ws i) (Y' r n Ws)
    simpa only [sub_add_cancel] using this
  rw [Close, msToZero_iff]
  refine toZero_of_trunc
    (W := fun n Ws => 2 * L ^ 2 * ∑ r, (ms (fun i => X r n Ws i - X' r n Ws i)
      + ms (fun i => Y r n Ws i - Y' r n Ws i)))
    (Z := fun n Ws => 4 * B ^ 2 * ∑ r, (ms (Y r n Ws) + ms (X' r n Ws)))
    (toZero_const_mul (toZero_sum univ fun r _ => toZero_add (msToZero_iff.1 (hX r)) (msToZero_iff.1 (hY r))) _)
    (bddInProb_const_mul (bddInProb_sum univ fun r _ => bddInProb_add (hYb r) (hX' r)) (by positivity))
    fun n Ws s hs => ?_
  rw [abs_of_nonneg (ms_nonneg _),
    abs_of_nonneg (mul_nonneg (by positivity) (sum_nonneg fun r _ => add_nonneg (ms_nonneg _) (ms_nonneg _)))]
  have hsum := sum_le_sum fun i (_ : i ∈ (univ : Finset (Fin n))) => sq_sub_le_trunc hB hL
    (fun r => X r n Ws i) (fun r => Y r n Ws i) (fun r => X' r n Ws i) (fun r => Y' r n Ws i) hs
  rw [sum_add_distrib, ← mul_sum, ← mul_sum, sum_comm, sum_comm (f := fun i r => Y r n Ws i ^ 2 + X' r n Ws i ^ 2)]
    at hsum
  simp only [sum_add_distrib] at hsum
  simp only [ms, ← sum_div, ← add_div, sum_add_distrib]
  calc _ ≤ _ := div_le_div_of_nonneg_right hsum (Nat.cast_nonneg n)
    _ = _ := by ring

end TensorEngine.Programs.InProb
