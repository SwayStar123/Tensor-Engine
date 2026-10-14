/- Stability of outer averages: if two families of rows are close in mean square (each coordinate), the outer
   averages (1/n) Σ_j Q(R_i, R_j) of a Lipschitz-type outer nonlinearity Q are close (`close_outer`). The bound is
   deterministic: ms(y − y') ≤ N(ΔR) · 3 (L² N(R)² + L² N(R) N(R') + B²), N = (1/n) Σ_i ‖·_i‖², so only mean
   squares bounded in probability are needed (no fourth moments). -/
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.InProb.Vec

open MeasureTheory ProbabilityTheory Filter Finset Topology

noncomputable section

namespace TensorEngine.Programs.InProb

open Stab

variable {M : ℕ}

lemma bddInProb_sum {ι : Type*} (S : Finset ι) {Y : ι → RV M} (h : ∀ i ∈ S, BddInProb (Y i)) :
    BddInProb fun n Ws => ∑ i ∈ S, Y i n Ws := by
  classical
  induction S using Finset.induction_on with
  | empty => simpa using bddInProb_const (M := M) 0
  | insert j S hj ih =>
      simp_rw [Finset.sum_insert hj]
      exact bddInProb_add (h j (mem_insert_self j S)) (ih fun i hi => h i (mem_insert_of_mem hi))

/-- The Lipschitz-type bound of an outer nonlinearity. -/
def OuterLipT {D : ℕ} (Q : (Fin D → ℝ) → (Fin D → ℝ) → ℝ) (L B : ℝ) : Prop :=
  ∀ u u' w w', |Q u w - Q u' w'| ≤ L * ‖u - u'‖ * ‖w‖ ^ 2 + L * ‖u'‖ * ‖w - w'‖ * ‖w‖ + B * ‖w - w'‖

section Det

variable {n D : ℕ}

/-- (1/n) Σ_i ‖R_i‖². -/
def nsq (R : Fin n → Fin D → ℝ) : ℝ := (∑ i, ‖R i‖ ^ 2) / n

lemma nsq_nonneg (R : Fin n → Fin D → ℝ) : 0 ≤ nsq R :=
  div_nonneg (sum_nonneg fun _ _ => sq_nonneg _) (Nat.cast_nonneg n)

lemma nsq_le (R : Fin n → Fin D → ℝ) : nsq R ≤ ∑ d, ms (fun i => R i d) := by
  unfold nsq ms
  rw [← sum_div, sum_comm]
  exact div_le_div_of_nonneg_right (sum_le_sum fun i _ => norm_sq_le_sum_sq (R i)) (Nat.cast_nonneg n)

lemma nsq_sub_le (R R' : Fin n → Fin D → ℝ) : nsq R ≤ 2 * nsq (fun i => R i - R' i) + 2 * nsq R' := by
  unfold nsq
  rw [mul_div_assoc', mul_div_assoc', ← add_div, mul_sum, mul_sum, ← sum_add_distrib]
  refine div_le_div_of_nonneg_right (sum_le_sum fun i _ => ?_) (Nat.cast_nonneg n)
  have h := norm_add_le (R i - R' i) (R' i)
  rw [sub_add_cancel] at h
  have h0 := norm_nonneg (R i)
  nlinarith [sq_nonneg (‖R i - R' i‖ - ‖R' i‖), norm_nonneg (R i - R' i), norm_nonneg (R' i)]

lemma ms_norm (R : Fin n → Fin D → ℝ) : ms (fun i => ‖R i‖) = nsq R := rfl

/-- The deterministic bound. -/
lemma outer_ms_le (Q : (Fin D → ℝ) → (Fin D → ℝ) → ℝ) {L B : ℝ} (hL : 0 ≤ L) (hB : 0 ≤ B) (hQ : OuterLipT Q L B)
    (R R' : Fin n → Fin D → ℝ) :
    ms (fun i => (∑ j, Q (R i) (R j)) / n - (∑ j, Q (R' i) (R' j)) / n)
      ≤ nsq (fun i => R i - R' i) * (3 * (L ^ 2 * nsq R ^ 2 + L ^ 2 * (nsq R * nsq R') + B ^ 2)) := by
  set Nd := nsq (fun i => R i - R' i)
  set E1 := (∑ j, ‖R j - R' j‖ * ‖R j‖) / n
  set E2 := (∑ j, ‖R j - R' j‖) / n
  have hpt : ∀ i, |(∑ j, Q (R i) (R j)) / n - (∑ j, Q (R' i) (R' j)) / n|
      ≤ |L * ‖R i - R' i‖ * nsq R + L * ‖R' i‖ * E1 + B * E2| := by
    intro i
    refine le_trans ?_ (le_abs_self _)
    rcases Nat.eq_zero_or_pos n with hn | hn
    · subst hn; simp [nsq, E1, E2]
    have hnp : (0 : ℝ) < n := Nat.cast_pos.2 hn
    rw [← sub_div, ← sum_sub_distrib, abs_div, abs_of_pos hnp]
    have hs : (∑ j, |Q (R i) (R j) - Q (R' i) (R' j)|) ≤ ∑ j, (L * ‖R i - R' i‖ * ‖R j‖ ^ 2
        + L * ‖R' i‖ * (‖R j - R' j‖ * ‖R j‖) + B * ‖R j - R' j‖) := sum_le_sum fun j _ => by
      have := hQ (R i) (R' i) (R j) (R' j); linarith
    calc |∑ j, (Q (R i) (R j) - Q (R' i) (R' j))| / n ≤ (∑ j, |Q (R i) (R j) - Q (R' i) (R' j)|) / n :=
          div_le_div_of_nonneg_right (abs_sum_le_sum_abs _ _) hnp.le
      _ ≤ (∑ j, (L * ‖R i - R' i‖ * ‖R j‖ ^ 2 + L * ‖R' i‖ * (‖R j - R' j‖ * ‖R j‖) + B * ‖R j - R' j‖)) / n :=
          div_le_div_of_nonneg_right hs hnp.le
      _ = _ := by
          simp only [nsq, E1, E2, sum_add_distrib, ← mul_sum, add_div, mul_div_assoc]
  refine (ms_le_of_abs_le hpt).trans ?_
  refine (ms_add3_le (fun i => L * ‖R i - R' i‖ * nsq R) (fun i => L * ‖R' i‖ * E1) (fun _ => B * E2)).trans ?_
  have ha : ms (fun i => L * ‖R i - R' i‖ * nsq R) = L ^ 2 * nsq R ^ 2 * Nd := by
    rw [show (fun i => L * ‖R i - R' i‖ * nsq R) = fun i => (L * nsq R) * ‖R i - R' i‖ from funext fun i => by ring,
      ms_const_mul, ms_norm]; ring
  have hb : ms (fun i => L * ‖R' i‖ * E1) = L ^ 2 * E1 ^ 2 * nsq R' := by
    rw [show (fun i => L * ‖R' i‖ * E1) = fun i => (L * E1) * ‖R' i‖ from funext fun i => by ring,
      ms_const_mul, ms_norm]; ring
  have hE1 : E1 ^ 2 ≤ Nd * nsq R := avg_mul_sq_le (fun j => ‖R j - R' j‖) (fun j => ‖R j‖)
  have hE2 : E2 ^ 2 ≤ Nd := avg_sq_le (fun j => ‖R j - R' j‖)
  have hc : ms (fun _ : Fin n => B * E2) ≤ B ^ 2 * Nd := by
    rcases Nat.eq_zero_or_pos n with hn | hn
    · subst hn; simp [ms, Nd, nsq]
    have : ms (fun _ : Fin n => B * E2) = (B * E2) ^ 2 := by
      unfold ms; simp; field_simp
    rw [this, mul_pow]; exact mul_le_mul_of_nonneg_left hE2 (sq_nonneg B)
  have hR' := nsq_nonneg R'
  have hR := nsq_nonneg R
  have hNd := nsq_nonneg (fun i => R i - R' i)
  rw [ha, hb]
  have : L ^ 2 * E1 ^ 2 * nsq R' ≤ L ^ 2 * (Nd * nsq R) * nsq R' :=
    mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hE1 (sq_nonneg L)) hR'
  nlinarith

end Det

/-- **Outer averages of close rows are close.** -/
theorem close_outer {D : ℕ} {R R' : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin D → ℝ}
    {Q : (Fin D → ℝ) → (Fin D → ℝ) → ℝ} {L B : ℝ} (hL : 0 ≤ L) (hB : 0 ≤ B) (hQ : OuterLipT Q L B)
    (hR : ∀ d, Close (fun n Ws i => R n Ws i d) (fun n Ws i => R' n Ws i d))
    (hR' : ∀ d, MsBdd (fun n Ws i => R' n Ws i d)) :
    Close (fun n Ws i => (∑ j, Q (R n Ws i) (R n Ws j)) / n) (fun n Ws i => (∑ j, Q (R' n Ws i) (R' n Ws j)) / n) := by
  have hNd : ToZero (M := M) fun n Ws => nsq (fun i => R n Ws i - R' n Ws i) := by
    refine toZero_of_le (fun n Ws => ?_) (toZero_sum_ms (X := fun d n Ws i => R n Ws i d)
      (X' := fun d n Ws i => R' n Ws i d) hR)
    rw [abs_of_nonneg (nsq_nonneg _)]
    exact (nsq_le _).trans (le_abs_self _)
  have hNR' : BddInProb (M := M) fun n Ws => nsq (R' n Ws) :=
    bddInProb_of_le (fun n Ws => nsq_le _) (bddInProb_sum _ fun d _ => hR' d)
  have hNdB : BddInProb (M := M) fun n Ws => nsq (fun i => R n Ws i - R' n Ws i) :=
    bddInProb_of_tendsto 0 fun ε hε => toZero_of_le (fun n Ws => by rw [sub_zero]) hNd ε hε
  have hNR : BddInProb (M := M) fun n Ws => nsq (R n Ws) :=
    bddInProb_of_le (fun n Ws => nsq_sub_le _ (R' n Ws))
      (bddInProb_add (bddInProb_const_mul hNdB (by norm_num)) (bddInProb_const_mul hNR' (by norm_num)))
  have hZ : BddInProb (M := M) fun n Ws => 3 * (L ^ 2 * nsq (R n Ws) ^ 2 + L ^ 2 * (nsq (R n Ws) * nsq (R' n Ws))
      + B ^ 2) := by
    refine bddInProb_const_mul (bddInProb_add (bddInProb_add (bddInProb_const_mul
      (bddInProb_pow hNR (fun n Ws => nsq_nonneg _) 2) (sq_nonneg L)) (bddInProb_const_mul
        (bddInProb_mul hNR hNR' (fun n Ws => nsq_nonneg _) (fun n Ws => nsq_nonneg _)) (sq_nonneg L)))
      (bddInProb_const _)) (by norm_num)
  rw [Close, msToZero_iff]
  refine toZero_of_le_mul hNd hZ fun n Ws => ?_
  rw [abs_of_nonneg (ms_nonneg _), abs_of_nonneg (nsq_nonneg _)]
  exact outer_ms_le Q hL hB hQ (R n Ws) (R' n Ws)

end TensorEngine.Programs.InProb
