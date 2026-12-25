/- The alignment claims: the second moment of a batch-mean update splits into signal and noise participation ranks,
   the inputs' participation rank lies in [1, n], the tested sample's own term separates from the fresh ones,
   and a first-moment EMA averages noise like a batch (1 + b1) / (1 - b1) larger. -/
import TensorEngine.Generated.Alignment
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.Chebyshev
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
open Matrix

namespace TensorEngine.Alignment

/-- Testing against a rank-one second moment is the quadratic form. -/
lemma trace_mul_vecMulVec {n : ℕ} (A : Matrix (Fin n) (Fin n) ℝ) (μ : Fin n → ℝ) :
    (A * vecMulVec μ μ).trace = μ ⬝ᵥ (A *ᵥ μ) := by
  simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, vecMulVec_apply, dotProduct, mulVec, Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  ring

theorem update_alignment_decomposition : update_alignment_decomposition_identity := by
  intro n B μ Sg M P N a c φ
  refine ⟨?_, ?_, ?_⟩
  · rw [Matrix.mul_add, trace_add, Matrix.mul_smul, trace_smul, trace_mul_vecMulVec, smul_eq_mul,
      one_div_mul_eq_div]
  · rw [trace_add, trace_smul, trace_vecMulVec, smul_eq_mul, one_div_mul_eq_div]
  · rintro ⟨hn, hB, hP, hN, ha, hc⟩
    have hPN : 0 < P + N / B := by positivity
    have hφ : 1 - φ = (N / B) / (P + N / B) := by
      rw [eq_div_iff hPN.ne', sub_mul, one_mul, div_mul_cancel₀ P hPN.ne', add_sub_cancel_left]
    have hs : φ / ((n : ℝ) * P / a) = a / ((n : ℝ) * (P + N / B)) := by
      simp only [φ]
      field_simp
    have hnoise : (1 - φ) / ((n : ℝ) * N / c) = (c / B) / ((n : ℝ) * (P + N / B)) := by
      rw [hφ]
      field_simp
    rw [hs, hnoise, add_div]

theorem input_participation_rank : input_participation_rank_identity := by
  intro n lam hn hnonneg hsum
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  -- Cauchy-Schwarz against the all-ones vector
  have hlower : (n : ℝ) ^ 2 ≤ n * ∑ i, lam i ^ 2 := by
    have h := sq_sum_le_card_mul_sum_sq (s := Finset.univ) (f := lam)
    rwa [hsum, Finset.card_univ, Fintype.card_fin] at h
  have hupper : ∑ i, lam i ^ 2 ≤ (n : ℝ) ^ 2 := by
    have h := Finset.sum_sq_le_sq_sum_of_nonneg (s := Finset.univ) (f := lam) fun i _ => hnonneg i
    rwa [hsum] at h
  have hpos : 0 < ∑ i, lam i ^ 2 :=
    pos_of_mul_pos_right (lt_of_lt_of_le (by positivity) hlower) hn'.le
  refine ⟨by rw [hsum, sq], ?_, ?_⟩
  · rwa [one_le_div hpos]
  · rw [div_le_iff₀ hpos, sq]
    rw [sq] at hlower
    exact hlower.trans_eq (by rw [Finset.mul_sum])

theorem in_batch_self_term : in_batch_self_term_identity := by
  intro B n d x c
  -- exchange the feature and batch sums
  have hswap : ∑ j, (∑ b, d b * x b j) * x c j = ∑ b, d b * ∑ j, x b j * x c j := by
    simp only [Finset.sum_mul, Finset.mul_sum, mul_assoc]
    exact Finset.sum_comm
  -- split the tested sample off the batch sum
  have hsplit : ∑ b, d b * ∑ j, x b j * x c j
      = d c * ∑ j, x c j ^ 2 + ∑ b, if b = c then 0 else d b * ∑ j, x b j * x c j := by
    rw [← Finset.sum_erase_add _ _ (Finset.mem_univ c), add_comm]
    congr 1
    · simp only [sq]
    · rw [← Finset.sum_erase Finset.univ (a := c)
        (f := fun b => if b = c then 0 else d b * ∑ j, x b j * x c j) (ite_eq_left rfl)]
      exact Finset.sum_congr rfl fun b hb => (ite_eq_right (Finset.ne_of_mem_erase hb)).symm
  simp only [div_mul_eq_mul_div]
  rw [← Finset.sum_div, hswap, hsplit, add_div]

theorem normalised_linear_action : normalised_linear_action_identity := by
  intro b1 σ2 S h0 hstep ⟨hb0, hb1⟩
  have hplus : (1 + b1) ≠ 0 := by linarith
  have hminus : (1 - b1) ≠ 0 := by linarith
  refine ⟨fun t => ?_, fun B hB => ?_⟩
  · induction t with
    | zero => simp [h0]
    | succ t ih =>
      rw [hstep, ih, Nat.mul_succ, pow_add]
      field_simp
      ring
  · have hB' : B ≠ 0 := hB.ne'
    field_simp

end TensorEngine.Alignment
