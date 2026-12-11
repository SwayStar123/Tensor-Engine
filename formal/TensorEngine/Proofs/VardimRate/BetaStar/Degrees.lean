-- owner: S-G9
import Mathlib.Algebra.Order.Ring.Unbundled.Rat
import Mathlib.Order.Lattice.Nat

namespace TensorEngine.VardimReal.BetaStar

/-- The degree arithmetic for the normalized H error and the cross term (2.8)–(2.10). -/
theorem remainder_degree_slack (p t s : ℕ) (hs : s < t) :
    (p + 1) * (p + 1) ^ (s / 2) ≤ (p + 1) ^ ((t + 1) / 2) ∧
    1 + p * (p + 1) ^ (s / 2) ≤ (p + 1) ^ ((t + 1) / 2) := by
  have hpow : s / 2 + 1 ≤ (t + 1) / 2 := by omega
  have hp := Nat.pow_le_pow_right (Nat.succ_pos p) hpow
  rw [pow_succ'] at hp
  refine ⟨hp, ?_⟩
  apply le_trans _ hp
  change _ ≤ (p + 1) * (p + 1) ^ (s / 2)
  rw [Nat.add_mul, one_mul, Nat.add_comm 1]
  exact Nat.add_le_add_left (Nat.one_le_pow' _ _) _

end TensorEngine.VardimReal.BetaStar
