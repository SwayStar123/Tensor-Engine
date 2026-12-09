/- T2 Lemma 3 (catch-up): an inflationary lower bracket run with Ψ_k ≤ Φ, equal to Φ from step K on, stops at the
   upper bracket's fixed point once it is stationary at some j ≥ K. -/
import Mathlib.Order.Lattice

namespace TensorEngine.OrderAttainment

/-- (1) L_k ≤ U_k by induction (Ψ_k(L_k) ≤ Φ(L_k) ≤ Φ(U_k)); (2) U_k ≤ U_m for all k (nondecreasing, stationary
    from m); (3) U_k ≤ L_j by induction, since U_{k+1} ≤ L_j ⊔ Φ(L_j) = L_j ⊔ Ψ_j(L_j) = L_{j+1} = L_j. -/
theorem catch_up {X : Type*} [SemilatticeSup X] (Φ : X → X) (hΦ : Monotone Φ) (Ψ : ℕ → X → X) (K : ℕ)
    (hΨ : ∀ k x, Ψ k x ≤ Φ x) (hK : ∀ k, K ≤ k → Ψ k = Φ) (U L : ℕ → X) (h0 : L 0 = U 0)
    (hU : ∀ k, U (k + 1) = U k ⊔ Φ (U k)) (hL : ∀ k, L (k + 1) = L k ⊔ Ψ k (L k)) (m j : ℕ)
    (hm : U (m + 1) = U m) (hj : K ≤ j) (hj' : L (j + 1) = L j) : L j = U m := by
  have hLU : ∀ k, L k ≤ U k := by
    intro k
    induction k with
    | zero => exact le_of_eq h0
    | succ k ih =>
      calc
        L (k + 1) = L k ⊔ Ψ k (L k) := hL k
        _ ≤ U k ⊔ Φ (U k) := sup_le_sup ih (le_trans (hΨ k (L k)) (hΦ ih))
        _ = U (k + 1) := (hU k).symm
  have hU_mono : Monotone U := monotone_nat_of_le_succ fun k => by
    rw [hU k]
    exact le_sup_left
  have hL_mono : Monotone L := monotone_nat_of_le_succ fun k => by
    rw [hL k]
    exact le_sup_left
  have hU_le : ∀ y : X, U 0 ≤ y → y ⊔ Φ y = y → ∀ k, U k ≤ y := by
    intro y hy0 hy k
    induction k with
    | zero => exact hy0
    | succ k ih =>
      calc
        U (k + 1) = U k ⊔ Φ (U k) := hU k
        _ ≤ y ⊔ Φ y := sup_le_sup ih (hΦ ih)
        _ = y := hy
  have hUm_fix : U m ⊔ Φ (U m) = U m := (hU m).symm.trans hm
  have hUj_le_Um : U j ≤ U m := hU_le (U m) (hU_mono (Nat.zero_le m)) hUm_fix j
  have hLj_le_Um : L j ≤ U m := le_trans (hLU j) hUj_le_Um
  have hU0_le_Lj : U 0 ≤ L j := by
    rw [← h0]
    exact hL_mono (Nat.zero_le j)
  have hLj_fix : L j ⊔ Φ (L j) = L j :=
    calc
      L j ⊔ Φ (L j) = L j ⊔ Ψ j (L j) := by rw [hK j hj]
      _ = L (j + 1) := (hL j).symm
      _ = L j := hj'
  have hUm_le_Lj : U m ≤ L j := hU_le (L j) hU0_le_Lj hLj_fix m
  exact le_antisymm hLj_le_Um hUm_le_Lj

end TensorEngine.OrderAttainment
