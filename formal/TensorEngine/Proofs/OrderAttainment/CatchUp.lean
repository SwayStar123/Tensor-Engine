/- T2 Lemma 3 (catch-up): an inflationary lower bracket run with Ψ_k ≤ Φ, equal to Φ from step K on, stops at the
   upper bracket's fixed point once it is stationary at some j ≥ K. -/
import Mathlib.Order.Lattice
import Mathlib.Order.Monotone.Basic

namespace TensorEngine.OrderAttainment

/-- (1) L_k ≤ U_k by induction (Ψ_k(L_k) ≤ Φ(L_k) ≤ Φ(U_k)); (2) U_k ≤ U_m for all k (nondecreasing, stationary
    from m); (3) U_k ≤ L_j by induction, since U_{k+1} ≤ L_j ⊔ Φ(L_j) = L_j ⊔ Ψ_j(L_j) = L_{j+1} = L_j. -/
theorem catch_up {X : Type*} [SemilatticeSup X] (Φ : X → X) (hΦ : Monotone Φ) (Ψ : ℕ → X → X) (K : ℕ)
    (hΨ : ∀ k x, Ψ k x ≤ Φ x) (hK : ∀ k, K ≤ k → Ψ k = Φ) (U L : ℕ → X) (h0 : L 0 = U 0)
    (hU : ∀ k, U (k + 1) = U k ⊔ Φ (U k)) (hL : ∀ k, L (k + 1) = L k ⊔ Ψ k (L k)) (m j : ℕ)
    (hm : U (m + 1) = U m) (hj : K ≤ j) (hj' : L (j + 1) = L j) : L j = U m := by
  sorry

end TensorEngine.OrderAttainment
