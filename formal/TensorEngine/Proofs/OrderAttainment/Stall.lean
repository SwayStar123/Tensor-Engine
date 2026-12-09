/- T2 Theorems 7 and 8: a stall (y below the steady point xs, y ≠ xs, post-fixed on D) forces a closed walk through the
   deficit set D = {y < xs}: a zero-weight, deficit-constant cycle for a max-plus linear map, a cycle of active
   positive slopes for a tropical polynomial. -/
import Mathlib.Algebra.Order.Monoid.Unbundled.WithTop
import Mathlib.Algebra.Order.Ring.Rat
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Finset.Lattice.Fold
import Mathlib.Data.Fintype.Pigeonhole

namespace TensorEngine.OrderAttainment

/-- A relation under which every point of D has a successor in D closes a walk in D (iterate a chosen successor
    N + 1 times from v0; two iterates coincide by pigeonhole). -/
theorem exists_closed_walk {N : ℕ} (D : Fin N → Prop) (R : Fin N → Fin N → Prop) (v0 : Fin N) (h0 : D v0)
    (hR : ∀ v, D v → ∃ w, D w ∧ R v w) :
    ∃ (m : ℕ) (c : Fin (m + 2) → Fin N), c 0 = c (Fin.last (m + 1)) ∧ (∀ i, D (c i)) ∧
      ∀ i : Fin (m + 1), R (c i.castSucc) (c i.succ) := by
  sorry

/-- Theorem 7: for v ∈ D, b_v < xs_v (else Φ_v(y) ≥ b_v > y_v), so some edge is tight at xs; then
    A_vw + y_w ≤ y_v gives δ_w ≥ δ_v > 0, so w ∈ D. Along the closed walk (`exists_closed_walk`) δ is nondecreasing
    backwards, hence constant; the tight edges telescope to weight 0 and are tight at y too; y ≥ U1 puts D in
    {U1 < xs}. -/
theorem stall_zero_cycle {N : ℕ} (A : Fin N → Fin N → WithBot ℚ) (b U1 : Fin N → WithBot ℚ) (xs y : Fin N → ℚ)
    (hfix : ∀ v, y v < xs v → (b v ⊔ Finset.univ.sup fun w => A v w + (xs w : WithBot ℚ)) = (xs v : WithBot ℚ))
    (hpost : ∀ v, y v < xs v → (b v ⊔ Finset.univ.sup fun w => A v w + (y w : WithBot ℚ)) ≤ (y v : WithBot ℚ))
    (hU1 : ∀ v, U1 v ≤ (y v : WithBot ℚ)) (hle : y ≤ xs) (hne : y ≠ xs) :
    ∃ (m : ℕ) (c : Fin (m + 2) → Fin N) (δ : ℚ), 0 < δ ∧ c 0 = c (Fin.last (m + 1)) ∧
      (∀ i, U1 (c i) < (xs (c i) : WithBot ℚ) ∧ xs (c i) - y (c i) = δ) ∧
      (∀ i : Fin (m + 1),
        A (c i.castSucc) (c i.succ) + (xs (c i.succ) : WithBot ℚ) = (xs (c i.castSucc) : WithBot ℚ) ∧
          A (c i.castSucc) (c i.succ) + (y (c i.succ) : WithBot ℚ) = (y (c i.castSucc) : WithBot ℚ)) ∧
      ∑ i : Fin (m + 1), A (c i.castSucc) (c i.succ) = 0 := by
  sorry

/-- Theorem 8: for v ∈ D take the piece p active at xs; a_p · y + bb_p ≤ Φ y v ≤ y_v and a_p · xs + bb_p = xs_v give
    a_p · (xs − y) ≥ xs_v − y_v > 0, so a_p w > 0 for some w ∈ D; close the walk with `exists_closed_walk`. -/
theorem stall_active_cycle {N P : ℕ} (a : Fin N → Fin (P + 1) → Fin N → ℕ) (bb : Fin N → Fin (P + 1) → ℚ)
    (Φ : (Fin N → ℚ) → Fin N → ℚ)
    (hΦ : ∀ x v, Φ x v = Finset.univ.sup' ⟨0, Finset.mem_univ _⟩ fun p => ∑ w, (a v p w : ℚ) * x w + bb v p)
    (xs y : Fin N → ℚ) (hfix : ∀ v, y v < xs v → Φ xs v = xs v) (hpost : ∀ v, y v < xs v → Φ y v ≤ y v)
    (hle : y ≤ xs) (hne : y ≠ xs) :
    ∃ (m : ℕ) (c : Fin (m + 2) → Fin N), c 0 = c (Fin.last (m + 1)) ∧
      ∀ i : Fin (m + 1), y (c i.castSucc) < xs (c i.castSucc) ∧
        ∃ p, Φ xs (c i.castSucc) = ∑ w, (a (c i.castSucc) p w : ℚ) * xs w + bb (c i.castSucc) p ∧
          0 < a (c i.castSucc) p (c i.succ) := by
  sorry

end TensorEngine.OrderAttainment
