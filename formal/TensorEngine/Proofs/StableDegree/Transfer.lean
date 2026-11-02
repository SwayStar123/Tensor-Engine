/- Degree p > 1 test functions (round 4): the transfer of degree-p averages between two arrays whose columns are
   close in mean square, under empirical uniform integrability of the (p+1)-th powers of the row norms
   (`TailUI`). Mean-square closeness controls no higher moment of the difference, and no hypothesis weaker than
   TailUI (for both arrays) can do it: a single spike of size n^(1/(p+1)) changes (1/n) Σ ‖G_i‖^(p+1) by Θ(1)
   and ms by n^(2/(p+1) − 1) → 0 when p ≥ 2.

   Proof: f = f ∘ clip_R + (f − f ∘ clip_R); the clipped part is Lipschitz, so mean-square closeness controls it
   (|avg f(c_R g') − avg f(c_R g)| ≤ K_R (1/n) Σ ‖g_i − g'_i‖ ≤ K_R √Δ); the rest is bounded by the empirical
   tails (`tail_bound`). -/
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.Chebyshev
import TensorEngine.Proofs.Programs.Stability.Transfer
import TensorEngine.Proofs.StableDegree.Clip

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.StableDeg

open Limits (PseudoLipschitz)
open Stab (ms MsToZero)

variable {M k : ℕ}

/-! ### Deterministic estimates -/

/-- |(1/n) Σ x_i − (1/n) Σ y_i| ≤ (1/n) Σ w_i when |x_i − y_i| ≤ w_i. -/
lemma abs_avg_sub_le {n : ℕ} (x y w : Fin n → ℝ) (h : ∀ i, |x i - y i| ≤ w i) :
    |(∑ i, x i) / n - (∑ i, y i) / n| ≤ (∑ i, w i) / n := by
  rw [← sub_div, abs_div, Nat.abs_cast, ← sum_sub_distrib]
  exact div_le_div_of_nonneg_right ((abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => h i)) (Nat.cast_nonneg n)

section Det

variable {f : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ}

/-- The clipped part of an average moves by at most K_R times the mean row distance, and the rest is in the tails. -/
lemma avg_diff_le_tail (hf : PseudoLipschitz f L p) {R : ℝ} (hR : 1 ≤ R) {n : ℕ} (g g' : Fin n → Fin k → ℝ) :
    |(∑ i, f (g' i)) / n - (∑ i, f (g i)) / n|
      ≤ |L| * (1 + 2 * R) ^ p * ((∑ i, ‖g i - g' i‖) / n)
        + |L| * 3 ^ p * (tailPow (p + 1) (R ^ (p + 1)) g + tailPow (p + 1) (R ^ (p + 1)) g') := by
  have hR0 : 0 ≤ R := by linarith
  set c : ℝ := |L| * 3 ^ p with hc
  set K : ℝ := |L| * (1 + 2 * R) ^ p with hK
  have hpt : ∀ i, |f (g' i) - f (g i)|
      ≤ c * (if R < ‖g i‖ then ‖g i‖ ^ (p + 1) else 0) + K * ‖g i - g' i‖
        + c * (if R < ‖g' i‖ then ‖g' i‖ ^ (p + 1) else 0) := by
    intro i
    have h1 := tail_bound hf hR (g i)
    have h2 := tail_bound hf hR (g' i)
    have h3 := lipschitz_clip hf hR0 (g' i) (g i)
    rw [norm_sub_rev (g' i) (g i)] at h3
    have e : ∀ (b : Prop) [Decidable b] (a : ℝ), (if b then |L| * 3 ^ p * a else 0) = c * (if b then a else 0) := by
      intro b _ a
      split_ifs <;> simp [hc]
    have h1' : |f (g i) - f (clip R (g i))| ≤ c * (if R < ‖g i‖ then ‖g i‖ ^ (p + 1) else 0) := by
      rw [← e]; exact h1
    have h2' : |f (g' i) - f (clip R (g' i))| ≤ c * (if R < ‖g' i‖ then ‖g' i‖ ^ (p + 1) else 0) := by
      rw [← e]; exact h2
    have htri : |f (g' i) - f (g i)| ≤ |f (g' i) - f (clip R (g' i))| + |f (clip R (g' i)) - f (clip R (g i))|
        + |f (g i) - f (clip R (g i))| := by
      have := abs_sub_le (f (g' i)) (f (clip R (g' i))) (f (g i))
      have h4 := abs_sub_le (f (clip R (g' i))) (f (clip R (g i))) (f (g i))
      rw [abs_sub_comm (f (clip R (g i))) (f (g i))] at h4
      linarith
    linarith
  have hsum := abs_avg_sub_le (fun i => f (g' i)) (fun i => f (g i))
    (fun i => c * (if R < ‖g i‖ then ‖g i‖ ^ (p + 1) else 0) + K * ‖g i - g' i‖
        + c * (if R < ‖g' i‖ then ‖g' i‖ ^ (p + 1) else 0)) hpt
  refine hsum.trans (le_of_eq ?_)
  have hq : p + 1 ≠ 0 := Nat.succ_ne_zero p
  rw [tailPow_pow_eq hq hR0, tailPow_pow_eq hq hR0]
  simp only [sum_add_distrib, ← mul_sum]
  ring

/-- The mean squared row distance is at most the sum of the column mean squares. -/
lemma avg_normSq_le {n : ℕ} (g g' : Fin n → Fin k → ℝ) :
    (∑ i, ‖g i - g' i‖ ^ 2) / n ≤ ∑ s, ms (fun i => g i s - g' i s) := by
  rcases Nat.eq_zero_or_pos n with hn | hn
  · subst hn
    simpa using sum_nonneg fun s _ => Stab.ms_nonneg (n := 0) (fun i => g i s - g' i s)
  have hN : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have h1 : ∑ i, ‖g i - g' i‖ ^ 2 ≤ ∑ i, ∑ s, (g i s - g' i s) ^ 2 :=
    sum_le_sum fun i _ => Stab.norm_sq_le_sum_sq (g i - g' i)
  rw [sum_comm] at h1
  rw [div_le_iff₀ hN]
  refine h1.trans (le_of_eq ?_)
  simp only [Stab.ms, ← sum_div]
  rw [div_mul_cancel₀ _ hN.ne']

/-- (1/n) Σ ‖d_i‖ squared is at most the sum of the column mean squares. -/
lemma avg_norm_sq_le {n : ℕ} (g g' : Fin n → Fin k → ℝ) :
    ((∑ i, ‖g i - g' i‖) / n) ^ 2 ≤ ∑ s, ms (fun i => g i s - g' i s) := by
  rcases Nat.eq_zero_or_pos n with hn | hn
  · subst hn
    simp only [Finset.univ_eq_empty, sum_empty, Nat.cast_zero, div_zero, ne_eq, OfNat.ofNat_ne_zero,
      not_false_eq_true, zero_pow]
    exact sum_nonneg fun s _ => Stab.ms_nonneg _
  have hN : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have h1 : (∑ i, ‖g i - g' i‖) ^ 2 ≤ n * ∑ i, ‖g i - g' i‖ ^ 2 := by
    have := sq_sum_le_card_mul_sum_sq (s := (univ : Finset (Fin n))) (f := fun i => ‖g i - g' i‖)
    simpa using this
  have h2 : ∑ i, ‖g i - g' i‖ ^ 2 ≤ n * ∑ s, ms (fun i => g i s - g' i s) := by
    rw [← div_le_iff₀' hN]
    exact avg_normSq_le g g'
  rw [div_pow, div_le_iff₀ (by positivity)]
  nlinarith [h1, h2, hN]

end Det

/-! ### The transfer theorem -/

lemma tendsto_tail_anti (q : ℕ) {G : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin k → ℝ} {η R R' : ℝ} (h : R ≤ R')
    (hG : Tendsto (fun n => matsLaw M n {Ws | η ≤ tailPow q R (G n Ws)}) atTop (𝓝 0)) :
    Tendsto (fun n => matsLaw M n {Ws | η ≤ tailPow q R' (G n Ws)}) atTop (𝓝 0) :=
  Stab.tendsto_measure_zero_of_subset' (fun n Ws (hw : η ≤ tailPow q R' (G n Ws)) =>
    (show η ≤ tailPow q R (G n Ws) from hw.trans (tailPow_anti q h _))) hG

/-- **Degree-p transfer.** Two width-indexed arrays whose columns are close in mean square in probability, both
    with empirically uniformly integrable (p+1)-th powers of the row norms, have the same degree-p averages up to
    o(1) in probability. -/
theorem avg_transfer_deg {K : ℕ} (G G' : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin K → ℝ)
    (hd : ∀ s : Fin K, MsToZero (fun n Ws i => G n Ws i s - G' n Ws i s)) (p : ℕ)
    (hG : TailUI (p + 1) G) (hG' : TailUI (p + 1) G') {f : (Fin K → ℝ) → ℝ} {L : ℝ}
    (hf : PseudoLipschitz f L p) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw M n
      {Ws | ε ≤ |(∑ i, f (G' n Ws i)) / n - (∑ i, f (G n Ws i)) / n|}) atTop (𝓝 0) := by
  intro ε hε
  set c : ℝ := |L| * 3 ^ p with hc
  have hc0 : 0 ≤ c := by positivity
  set η : ℝ := ε / (4 * (c + 1)) with hη
  have hη0 : 0 < η := by positivity
  obtain ⟨R1, h1⟩ := hG η hη0
  obtain ⟨R2, h2⟩ := hG' η hη0
  set R : ℝ := max 1 (max R1 R2) with hRdef
  have hR1 : 1 ≤ R := le_max_left _ _
  have hRq : R ≤ R ^ (p + 1) := le_self_pow₀ hR1 (Nat.succ_ne_zero p)
  have hRG : R1 ≤ R ^ (p + 1) := ((le_max_left _ _).trans (le_max_right _ _)).trans hRq
  have hRG' : R2 ≤ R ^ (p + 1) := ((le_max_right _ _).trans (le_max_right _ _)).trans hRq
  set K : ℝ := |L| * (1 + 2 * R) ^ p with hK
  have hK0 : 0 ≤ K := by positivity
  set τ : ℝ := ε / (2 * (K + 1)) with hτ
  have hτ0 : 0 < τ := by positivity
  have hΔ := Stab.sum_msToZero (V := fun s n Ws i => G n Ws i s - G' n Ws i s) hd (τ ^ 2) (by positivity)
  refine Stab.tendsto_measure_zero_of_subset (A := fun n => {Ws | η ≤ tailPow (p + 1) (R ^ (p + 1)) (G n Ws)})
    (B := fun n => {Ws | η ≤ tailPow (p + 1) (R ^ (p + 1)) (G' n Ws)} ∪
      {Ws | τ ^ 2 ≤ ∑ s, ms (fun i => G n Ws i s - G' n Ws i s)}) (fun n Ws hw => ?_)
    (tendsto_tail_anti _ hRG h1)
    (Stab.tendsto_measure_zero_of_subset (A := fun n => {Ws | η ≤ tailPow (p + 1) (R ^ (p + 1)) (G' n Ws)})
      (B := fun n => {Ws | τ ^ 2 ≤ ∑ s, ms (fun i => G n Ws i s - G' n Ws i s)}) (fun n Ws hw => hw)
      (tendsto_tail_anti _ hRG' h2) hΔ)
  have hw' : ε ≤ |(∑ i, f (G' n Ws i)) / n - (∑ i, f (G n Ws i)) / n| := hw
  by_contra hcon
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at hcon
  obtain ⟨hA, hB, hC⟩ := hcon
  have hdet := avg_diff_le_tail hf hR1 (G n Ws) (G' n Ws)
  have hS := avg_norm_sq_le (G n Ws) (G' n Ws)
  set S := (∑ i, ‖G n Ws i - G' n Ws i‖) / n with hS_def
  have hS0 : 0 ≤ S := div_nonneg (sum_nonneg fun _ _ => norm_nonneg _) (Nat.cast_nonneg n)
  have hSτ : S < τ := by
    by_contra h
    have h := not_lt.1 h
    nlinarith [hS, hC, mul_self_le_mul_self hτ0.le h]
  have h5 : K * S ≤ K * τ := mul_le_mul_of_nonneg_left hSτ.le hK0
  have h6 : K * τ < ε / 2 := by
    rw [hτ, mul_div_assoc', div_lt_div_iff₀ (by positivity) (by positivity)]
    nlinarith
  have h7 : c * (tailPow (p + 1) (R ^ (p + 1)) (G n Ws) + tailPow (p + 1) (R ^ (p + 1)) (G' n Ws))
      ≤ c * (2 * η) := mul_le_mul_of_nonneg_left (by linarith) hc0
  have h8 : c * (2 * η) < ε / 2 := by
    have e : c * (2 * η) = ε / 2 * (c / (c + 1)) := by
      rw [hη]
      field_simp
      ring
    have hlt : c / (c + 1) < 1 := by
      rw [div_lt_one (by positivity)]
      linarith
    rw [e]
    exact mul_lt_of_lt_one_right (by positivity) hlt
  linarith

end TensorEngine.Programs.StableDeg
