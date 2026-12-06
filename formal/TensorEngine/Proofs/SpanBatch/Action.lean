/- A span update acts through the empirical scalar products of its factors. -/
import TensorEngine.Proofs.SpanBatch.Defs
import TensorEngine.Proofs.Programs.Muon.Exec

noncomputable section

open Finset Matrix

namespace TensorEngine.Programs.GenX.SpanBatch

lemma decay_succ (c : ℕ → ℝ) {s t : ℕ} (h : s ≤ t) :
    decay c s (t + 1) = c t * decay c s t := by
  simp [decay, Nat.Ico_succ_right_eq_insert_Ico h]

@[simp] lemma decay_self (c : ℕ → ℝ) (t : ℕ) : decay c t t = 1 := by simp [decay]

lemma decay_sum (c : ℕ → ℝ) (t : ℕ) (f : ℕ → ℝ) :
    (∑ w : Fin (t + 1), decay c (w + 1) (t + 1) * f w)
      = c t * (∑ w : Fin t, decay c (w + 1) t * f w) + f t := by
  rw [Fin.sum_univ_castSucc, Finset.mul_sum]
  simp only [Fin.val_castSucc, Fin.val_last, decay_self, one_mul]
  congr 1
  refine Finset.sum_congr rfl fun w _ => ?_
  rw [decay_succ c (Nat.succ_le_of_lt w.isLt)]
  ring

/-- Apply a low-rank correction divided by √n and then contract at the network scale. -/
lemma contract {n N : ℕ} (A B : Fin n → Fin N → ℝ) (R : Fin N → Fin N → ℝ)
    (x : Fin n → ℝ) (i : Fin n) :
    (∑ j, ((∑ p, ∑ q, R p q * A i p * B j q) / Real.sqrt n) * x j) * (1 / Real.sqrt n)
      = ∑ p, (∑ q, R p q * ((∑ j, B j q * x j) / n)) * A i p := by
  have hn : (0 : ℝ) < n := by exact_mod_cast Fin.pos i
  have hg (j : Fin n) :
      (∑ p, ∑ q, R p q * A i p * B j q) = (Matrix.of A * Matrix.of R * (Matrix.of B)ᵀ) i j := by
    simp only [Matrix.mul_apply, Matrix.of_apply, Matrix.transpose_apply, Finset.sum_mul]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun p _ => Finset.sum_congr rfl fun q _ => by ring
  simp_rw [hg, div_eq_mul_inv, mul_right_comm _ (Real.sqrt n)⁻¹, ← Finset.sum_mul]
  rw [Muon.apply_core]
  simp only [Matrix.of_apply]
  have hs' : (Real.sqrt n)⁻¹ * (Real.sqrt n)⁻¹ = (n : ℝ)⁻¹ := by
    rw [← mul_inv, Real.mul_self_sqrt hn.le]
  rw [mul_assoc, one_mul, hs']
  rw [Finset.sum_mul]
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [mul_right_comm, Finset.sum_mul]
  exact congrArg (· * A i p) (Finset.sum_congr rfl fun q _ => by ring)

end TensorEngine.Programs.GenX.SpanBatch
