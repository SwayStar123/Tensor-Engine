/- T2 Proposition 5: the max-plus recurrence x_{k+1} = x_k ⊔ b ⊔ A ⊗ x_k over WithBot ℚ with no positive closed walk
   is constant from step N on. -/
import Mathlib.Algebra.Order.Monoid.Unbundled.WithTop
import Mathlib.Algebra.Order.Ring.Rat
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Finset.Lattice.Fold

namespace TensorEngine.OrderAttainment

/-- Unrolled, x_k v is the max over walks of length ≤ k ending in x_0 and of length < k ending in b. A walk of N or
    more edges repeats a vertex; cutting the closed sub-walk (weight ≤ 0) does not lower it, so for k ≥ N the walks
    of length k + 1 add nothing. -/
theorem maxplus_stabilises {N : ℕ} (A : Fin N → Fin N → WithBot ℚ) (b : Fin N → WithBot ℚ)
    (hcyc : ∀ (m : ℕ) (c : Fin (m + 2) → Fin N), c 0 = c (Fin.last (m + 1)) →
      ∑ i : Fin (m + 1), A (c i.castSucc) (c i.succ) ≤ 0)
    (x : ℕ → Fin N → WithBot ℚ)
    (hx : ∀ k v, x (k + 1) v = x k v ⊔ b v ⊔ (Finset.univ.sup fun w => A v w + x k w)) :
    ∀ k, N ≤ k → x (k + 1) = x k := by
  sorry

end TensorEngine.OrderAttainment
