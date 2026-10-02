/- The numeric constant of the continued-fraction truncation bound (`Chain.cf_error`) for the algorithm's depth
   N = 300: ((N+1)/2) Π_{i<N} c_i / D_N(1)² ≤ 10^{-18} (actual value ≈ 1.9e-19), where c_i = (N−i)/2 and D_N(1) is
   the sequence D_0 = 1, D_1 = 1, D_{j+2} = D_{j+1} + c_j D_j. Checked by the kernel on exact rationals
   (`decide +kernel`: kernel evaluation of the 300-step recursion; no `native_decide`, no extra axiom), then
   transported to the real sequences by induction. -/
import TensorEngine.Proofs.ErfBridge.Chain

namespace TensorEngine.ErfBridge

open TensorEngine.Ops

/-- (E_j, E_{j+1}, Π_{i<j} c_i) at t = p = 1, N = 300, in exact rationals. -/
def qstate : ℕ → ℚ × ℚ × ℚ
  | 0 => (1, 1, 1)
  | j + 1 =>
    ((qstate j).2.1, 1 * (qstate j).2.1 + (((300 - j : ℕ) : ℚ) / 2) * (qstate j).1,
      (qstate j).2.2 * (((300 - j : ℕ) : ℚ) / 2))

theorem qstate_cast (j : ℕ) :
    ((qstate j).1 : ℝ) = Eseq 1 300 j ∧ ((qstate j).2.1 : ℝ) = Eseq 1 300 (j + 1) ∧
      ((qstate j).2.2 : ℝ) = ∏ i ∈ Finset.range j, cc 300 i := by
  induction j with
  | zero => simp [qstate, Eseq, Dq]
  | succ j ih =>
    obtain ⟨h1, h2, h3⟩ := ih
    refine ⟨by simpa [qstate] using h2, ?_, ?_⟩
    · have e : Eseq 1 300 (j + 1 + 1) = 1 * Eseq 1 300 (j + 1) + cc 300 j * Eseq 1 300 j := rfl
      rw [e]
      simp only [qstate]
      push_cast
      rw [h2, h1]
      unfold cc
      ring
    · rw [Finset.prod_range_succ]
      simp only [qstate]
      push_cast
      rw [h3]
      unfold cc
      ring

/-- The constant, in exact rationals, below 10^{-18}. -/
theorem qstate_bound : ((300 + 1 : ℚ) / 2) * (qstate 300).2.2 ≤ (1 / 10 ^ 18) * ((qstate 300).1) ^ 2 := by
  decide +kernel

/-- ((N+1)/2) Π c_i / D_N(1)² ≤ 10^{-18} for N = 300. -/
theorem cf_const_bound :
    (((300 : ℕ) : ℝ) + 1) / 2 * (∏ i ∈ Finset.range 300, cc 300 i) / (Eseq 1 300 300) ^ 2 ≤ 1 / 10 ^ 18 := by
  obtain ⟨h1, -, h3⟩ := qstate_cast 300
  have hq : ((((300 + 1 : ℚ) / 2) * (qstate 300).2.2 : ℚ) : ℝ) ≤
      ((((1 : ℚ) / 10 ^ 18) * ((qstate 300).1) ^ 2 : ℚ) : ℝ) := Rat.cast_le.mpr qstate_bound
  push_cast at hq
  rw [h3, h1] at hq
  have hE : 0 < Eseq 1 300 300 := (Dq_pos one_pos one_pos 300 300).1
  rw [div_le_iff₀ (pow_pos hE 2)]
  push_cast at hq ⊢
  linarith

end TensorEngine.ErfBridge
