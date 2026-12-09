/- T2 Proposition 5: the max-plus recurrence x_{k+1} = x_k ⊔ b ⊔ A ⊗ x_k over WithBot ℚ with no positive closed walk
   is constant from step N on. -/
import Mathlib.Algebra.Order.Monoid.Unbundled.WithTop
import Mathlib.Algebra.Order.Ring.Rat
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Finset.Lattice.Fold

namespace TensorEngine.OrderAttainment

private theorem shorten_walk_step {N : ℕ} (A : Fin N → Fin N → WithBot ℚ)
    (hcyc : ∀ (m : ℕ) (c : Fin (m + 2) → Fin N), c 0 = c (Fin.last (m + 1)) →
      ∑ i : Fin (m + 1), A (c i.castSucc) (c i.succ) ≤ 0)
    {L : ℕ} (hNL : N ≤ L) (p : Fin (L + 1) → Fin N) :
    ∃ L' < L, ∃ q : Fin (L' + 1) → Fin N,
      q 0 = p 0 ∧ q (Fin.last L') = p (Fin.last L) ∧
      ∑ i : Fin L, A (p i.castSucc) (p i.succ) ≤ ∑ i : Fin L', A (q i.castSucc) (q i.succ) := by
  have hcard : Fintype.card (Fin N) < Fintype.card (Fin (L + 1)) := by
    rw [Fintype.card_fin, Fintype.card_fin]
    exact Nat.lt_succ_of_le hNL
  have hnotinj : ¬ Function.Injective p := Fintype.not_injective_of_card_lt p hcard
  have hrep : ∃ a b : Fin (L + 1), a < b ∧ p a = p b := by
    by_contra h
    apply hnotinj
    intro a b hab
    rcases lt_trichotomy a b with hlt | heq | hgt
    · exact False.elim (h ⟨a, b, hlt, hab⟩)
    · exact heq
    · exact False.elim (h ⟨b, a, hgt, hab.symm⟩)
  obtain ⟨a, b, hab, hpab⟩ := hrep
  have hab_val : a.val < b.val := Fin.val_fin_lt.mpr hab
  have hb_le : b.val ≤ L := by have := b.isLt; omega
  let k₁ : ℕ := a.val
  let m : ℕ := b.val - a.val - 1
  let k₂ : ℕ := L - b.val
  have hk₁m : k₁ + (m + 1) = b.val := by
    dsimp [k₁, m]
    omega
  have hL : k₁ + (m + 1) + k₂ = L := by
    dsimp [k₁, m, k₂]
    omega
  have hL'_lt : k₁ + k₂ < L := by
    omega
  let c : Fin (m + 2) → Fin N := fun i => p ⟨k₁ + i.val, by have := i.isLt; omega⟩
  have hc0 : c 0 = p a := by
    exact congrArg p (Fin.ext (Nat.add_zero a.val))
  have hclast : c (Fin.last (m + 1)) = p b := by
    dsimp [c]
    refine congrArg p (Fin.ext ?_)
    change k₁ + (Fin.last (m + 1)).val = b.val
    rw [Fin.val_last]
    exact hk₁m
  have hcyc_le : ∑ i : Fin (m + 1), A (c i.castSucc) (c i.succ) ≤ 0 :=
    hcyc m c (hc0.trans (hpab.trans hclast.symm))
  let S₁ : WithBot ℚ :=
    ∑ i : Fin k₁, A (p ⟨i.val, by have := i.isLt; omega⟩)
                    (p ⟨i.val + 1, by have := i.isLt; omega⟩)
  let S₂ : WithBot ℚ :=
    ∑ i : Fin k₂, A (p ⟨k₁ + (m + 1) + i.val, by have := i.isLt; omega⟩)
                    (p ⟨k₁ + (m + 1) + i.val + 1, by have := i.isLt; omega⟩)
  have hsum_p :
      ∑ i : Fin L, A (p i.castSucc) (p i.succ) =
        S₁ + (∑ i : Fin (m + 1), A (c i.castSucc) (c i.succ)) + S₂ := by
    dsimp [S₁, S₂]
    rw [← Fin.sum_congr' (fun i : Fin L => A (p i.castSucc) (p i.succ)) hL]
    rw [Fin.sum_univ_add, Fin.sum_univ_add]
    refine congrArg₂ (· + ·) (congrArg₂ (· + ·) ?_ ?_) ?_
    · refine Finset.sum_congr rfl fun i _ => ?_
      exact congr (congrArg A (congrArg p (Fin.ext rfl))) (congrArg p (Fin.ext rfl))
    · refine Finset.sum_congr rfl fun i _ => ?_
      dsimp [c]
      refine congr (congrArg A (congrArg p (Fin.ext rfl))) (congrArg p (Fin.ext ?_))
      change k₁ + i.val + 1 = k₁ + (i.val + 1)
      omega
    · refine Finset.sum_congr rfl fun i _ => ?_
      exact congr (congrArg A (congrArg p (Fin.ext rfl))) (congrArg p (Fin.ext rfl))
  let q : Fin (k₁ + k₂ + 1) → Fin N := fun j =>
    if h : j.val < k₁ then
      p ⟨j.val, by omega⟩
    else
      p ⟨j.val + (m + 1), by have := j.isLt; omega⟩
  have hq_ge : ∀ (j : Fin (k₁ + k₂ + 1)) (hj : k₁ ≤ j.val),
      q j = p ⟨j.val + (m + 1), by have := j.isLt; omega⟩ := fun j hj => by
    dsimp [q]
    split
    · next h => exact False.elim ((not_lt.mpr hj) h)
    · rfl
  have hq_le : ∀ (j : Fin (k₁ + k₂ + 1)) (hj : j.val ≤ k₁),
      q j = p ⟨j.val, by omega⟩ := fun j hj => by
    dsimp [q]
    split
    · rfl
    · next h =>
      have heq : j.val = k₁ := by omega
      have h1 : (⟨j.val + (m + 1), by have := j.isLt; omega⟩ : Fin (L + 1)) = b :=
        Fin.ext (by change j.val + (m + 1) = b.val; rw [heq, hk₁m])
      have h2 : (⟨j.val, by omega⟩ : Fin (L + 1)) = a :=
        Fin.ext (by change j.val = a.val; exact heq)
      rw [h1, h2]
      exact hpab.symm
  have hq0 : q 0 = p 0 := by
    have h0le : (0 : Fin (k₁ + k₂ + 1)).val ≤ k₁ := by
      rw [Fin.val_zero]
      exact Nat.zero_le k₁
    rw [hq_le 0 h0le]
    refine congrArg p (Fin.ext ?_)
    change (0 : Fin (k₁ + k₂ + 1)).val = (0 : Fin (L + 1)).val
    simp only [Fin.val_zero]
  have hqlast : q (Fin.last (k₁ + k₂)) = p (Fin.last L) := by
    have hge : k₁ ≤ (Fin.last (k₁ + k₂)).val := by
      rw [Fin.val_last]
      exact Nat.le_add_right k₁ k₂
    rw [hq_ge (Fin.last (k₁ + k₂)) hge]
    refine congrArg p (Fin.ext ?_)
    change (Fin.last (k₁ + k₂)).val + (m + 1) = (Fin.last L).val
    simp only [Fin.val_last]
    omega
  have hsum_q :
      ∑ i : Fin (k₁ + k₂), A (q i.castSucc) (q i.succ) = S₁ + S₂ := by
    dsimp [S₁, S₂]
    rw [Fin.sum_univ_add]
    refine congrArg₂ (· + ·) ?_ ?_
    · refine Finset.sum_congr rfl fun i _ => ?_
      have hi1 : ((Fin.castAdd k₂ i).castSucc).val ≤ k₁ := by
        change i.val ≤ k₁
        exact Nat.le_of_lt i.isLt
      have hi2 : ((Fin.castAdd k₂ i).succ).val ≤ k₁ := by
        change i.val + 1 ≤ k₁
        exact Nat.succ_le_of_lt i.isLt
      rw [hq_le _ hi1, hq_le _ hi2]
      exact congr (congrArg A (congrArg p (Fin.ext rfl))) (congrArg p (Fin.ext rfl))
    · refine Finset.sum_congr rfl fun i _ => ?_
      have hi1 : k₁ ≤ ((Fin.natAdd k₁ i).castSucc).val := by
        change k₁ ≤ k₁ + i.val
        exact Nat.le_add_right k₁ i.val
      have hi2 : k₁ ≤ ((Fin.natAdd k₁ i).succ).val := by
        change k₁ ≤ k₁ + i.val + 1
        omega
      rw [hq_ge _ hi1, hq_ge _ hi2]
      refine congr (congrArg A (congrArg p (Fin.ext ?_))) (congrArg p (Fin.ext ?_))
      · change k₁ + i.val + (m + 1) = k₁ + (m + 1) + i.val
        omega
      · change k₁ + i.val + 1 + (m + 1) = k₁ + (m + 1) + i.val + 1
        omega
  have hwt :
      ∑ i : Fin L, A (p i.castSucc) (p i.succ) ≤
        ∑ i : Fin (k₁ + k₂), A (q i.castSucc) (q i.succ) := by
    rw [hsum_p, hsum_q]
    calc
      S₁ + (∑ i : Fin (m + 1), A (c i.castSucc) (c i.succ)) + S₂
        ≤ S₁ + 0 + S₂ := add_le_add (add_le_add le_rfl hcyc_le) le_rfl
      _ = S₁ + S₂ := by rw [add_zero]
  exact ⟨k₁ + k₂, hL'_lt, q, hq0, hqlast, hwt⟩

private theorem shorten_walk {N : ℕ} (A : Fin N → Fin N → WithBot ℚ)
    (hcyc : ∀ (m : ℕ) (c : Fin (m + 2) → Fin N), c 0 = c (Fin.last (m + 1)) →
      ∑ i : Fin (m + 1), A (c i.castSucc) (c i.succ) ≤ 0) :
    ∀ (L : ℕ) (p : Fin (L + 1) → Fin N),
      ∃ L' < N, ∃ q : Fin (L' + 1) → Fin N,
        q 0 = p 0 ∧ q (Fin.last L') = p (Fin.last L) ∧
        ∑ i : Fin L, A (p i.castSucc) (p i.succ) ≤ ∑ i : Fin L', A (q i.castSucc) (q i.succ) := by
  intro L
  induction L using Nat.strong_induction_on with
  | _ L ih =>
    intro p
    by_cases hLN : L < N
    · exact ⟨L, hLN, p, rfl, rfl, le_rfl⟩
    · have hNL : N ≤ L := not_lt.mp hLN
      obtain ⟨L₁, hL₁, p₁, hp₁0, hp₁last, hp₁wt⟩ := shorten_walk_step A hcyc hNL p
      obtain ⟨L', hL', q, hq0, hqlast, hqwt⟩ := ih L₁ hL₁ p₁
      exact ⟨L', hL', q, hq0.trans hp₁0, hqlast.trans hp₁last, le_trans hp₁wt hqwt⟩

private theorem walk_le_iter {N : ℕ} (A : Fin N → Fin N → WithBot ℚ)
    (y : ℕ → Fin N → WithBot ℚ)
    (hy : ∀ k v, y (k + 1) v = y k v ⊔ (Finset.univ.sup fun w => A v w + y k w)) :
    ∀ (L : ℕ) (p : Fin (L + 1) → Fin N),
      (∑ i : Fin L, A (p i.castSucc) (p i.succ)) + y 0 (p (Fin.last L)) ≤ y L (p 0) := by
  intro L
  induction L with
  | zero =>
    intro p
    rw [Fin.sum_univ_zero, zero_add]
    have hlast : Fin.last 0 = (0 : Fin 1) := Fin.ext (by simp)
    rw [hlast]
  | succ L ih =>
    intro p
    let p' : Fin (L + 1) → Fin N := fun j => p j.succ
    rw [Fin.sum_univ_succ, add_assoc]
    have h0 : (0 : Fin (L + 1)).castSucc = (0 : Fin (L + 2)) := Fin.ext (by simp)
    have hlast : p (Fin.last (L + 1)) = p' (Fin.last L) :=
      congrArg p (Fin.ext (by simp))
    have hsum :
        ∑ i : Fin L, A (p i.succ.castSucc) (p i.succ.succ) =
          ∑ i : Fin L, A (p' i.castSucc) (p' i.succ) := by
      refine Finset.sum_congr rfl fun i _ => ?_
      exact congr (congrArg A (congrArg p (Fin.ext (by simp)))) rfl
    rw [h0, hsum, hlast]
    calc
      A (p 0) (p' 0) + ((∑ i : Fin L, A (p' i.castSucc) (p' i.succ)) + y 0 (p' (Fin.last L)))
        ≤ A (p 0) (p' 0) + y L (p' 0) := add_le_add le_rfl (ih p')
      _ ≤ Finset.univ.sup (fun w => A (p 0) w + y L w) :=
          Finset.le_sup (f := fun w => A (p 0) w + y L w) (Finset.mem_univ (p' 0))
      _ ≤ y L (p 0) ⊔ (Finset.univ.sup fun w => A (p 0) w + y L w) := le_sup_right
      _ = y (L + 1) (p 0) := (hy L (p 0)).symm

private theorem iter_le_walk {N : ℕ} (A : Fin N → Fin N → WithBot ℚ)
    (y : ℕ → Fin N → WithBot ℚ)
    (hy : ∀ k v, y (k + 1) v = y k v ⊔ (Finset.univ.sup fun w => A v w + y k w)) :
    ∀ (k : ℕ) (v : Fin N),
      ∃ (L : ℕ) (p : Fin (L + 1) → Fin N),
        p 0 = v ∧
        y k v ≤ (∑ i : Fin L, A (p i.castSucc) (p i.succ)) + y 0 (p (Fin.last L)) := by
  intro k
  induction k with
  | zero =>
    intro v
    refine ⟨0, fun _ => v, rfl, ?_⟩
    rw [Fin.sum_univ_zero, zero_add]
  | succ k ih =>
    intro v
    have hne : (Finset.univ : Finset (Fin N)).Nonempty := ⟨v, Finset.mem_univ v⟩
    obtain ⟨w, _, hw⟩ :=
      Finset.exists_mem_eq_sup (Finset.univ : Finset (Fin N)) hne (fun w => A v w + y k w)
    have hstep : y (k + 1) v = y k v ⊔ (A v w + y k w) := by
      rw [hy k v, hw]
    rcases le_total (y k v) (A v w + y k w) with hle | hle
    · have heq : y (k + 1) v = A v w + y k w := by
        rw [hstep, sup_eq_right.mpr hle]
      obtain ⟨L, p, hp0, hp_le⟩ := ih w
      refine ⟨L + 1, Fin.cons (α := fun _ => Fin N) v p, rfl, ?_⟩
      have hlast : Fin.cons (α := fun _ => Fin N) v p (Fin.last (L + 1)) = p (Fin.last L) := by
        have hfl : Fin.last (L + 1) = (Fin.last L).succ := Fin.ext (by simp)
        rw [hfl, Fin.cons_succ]
      have hsum :
          ∑ i : Fin (L + 1), A (Fin.cons (α := fun _ => Fin N) v p i.castSucc) (Fin.cons (α := fun _ => Fin N) v p i.succ) =
            A v w + ∑ i : Fin L, A (p i.castSucc) (p i.succ) := by
        rw [Fin.sum_univ_succ]
        have hhead : A (Fin.cons (α := fun _ => Fin N) v p (0 : Fin (L + 1)).castSucc)
                       (Fin.cons (α := fun _ => Fin N) v p (0 : Fin (L + 1)).succ) = A v w := by
          have h0 : (0 : Fin (L + 1)).castSucc = (0 : Fin (L + 2)) := Fin.ext (by simp)
          rw [h0, Fin.cons_zero, Fin.cons_succ, hp0]
        have htail :
            ∑ i : Fin L, A (Fin.cons (α := fun _ => Fin N) v p i.succ.castSucc) (Fin.cons (α := fun _ => Fin N) v p i.succ.succ) =
              ∑ i : Fin L, A (p i.castSucc) (p i.succ) := by
          refine Finset.sum_congr rfl fun i _ => ?_
          have hcs : i.succ.castSucc = i.castSucc.succ := Fin.ext (by simp)
          rw [hcs, Fin.cons_succ, Fin.cons_succ]
        rw [hhead, htail]
      rw [heq, hsum, hlast, add_assoc]
      exact add_le_add le_rfl hp_le
    · have heq : y (k + 1) v = y k v := by
        rw [hstep, sup_eq_left.mpr hle]
      rw [heq]
      exact ih v

/-- Unrolled, x_k v is the max over walks of length ≤ k ending in x_0 and of length < k ending in b. A walk of N or
    more edges repeats a vertex; cutting the closed sub-walk (weight ≤ 0) does not lower it, so for k ≥ N the walks
    of length k + 1 add nothing. -/
theorem maxplus_stabilises {N : ℕ} (A : Fin N → Fin N → WithBot ℚ) (b : Fin N → WithBot ℚ)
    (hcyc : ∀ (m : ℕ) (c : Fin (m + 2) → Fin N), c 0 = c (Fin.last (m + 1)) →
      ∑ i : Fin (m + 1), A (c i.castSucc) (c i.succ) ≤ 0)
    (x : ℕ → Fin N → WithBot ℚ)
    (hx : ∀ k v, x (k + 1) v = x k v ⊔ b v ⊔ (Finset.univ.sup fun w => A v w + x k w)) :
    ∀ k, N ≤ k → x (k + 1) = x k := by
  cases N with
  | zero =>
    intro k _
    funext v
    exact v.elim0
  | succ M =>
    have hx_mono : ∀ v, Monotone (fun k => x k v) := fun v =>
      monotone_nat_of_le_succ fun k => by
        rw [hx k v]
        exact le_trans le_sup_left le_sup_left
    have hb_le : ∀ v, b v ≤ x 1 v := fun v => by
      rw [← Nat.zero_add 1, hx 0 v]
      exact le_trans le_sup_right le_sup_left
    let y : ℕ → Fin (M + 1) → WithBot ℚ := fun k => x (k + 1)
    have hy : ∀ k v, y (k + 1) v = y k v ⊔ (Finset.univ.sup fun w => A v w + y k w) := by
      intro k v
      have h1k : 1 ≤ k + 1 := Nat.succ_le_succ (Nat.zero_le k)
      have hbv : b v ≤ x (k + 1) v := le_trans (hb_le v) (hx_mono v h1k)
      change x (k + 1 + 1) v = x (k + 1) v ⊔ (Finset.univ.sup fun w => A v w + x (k + 1) w)
      rw [hx (k + 1) v, sup_eq_left.mpr hbv]
    have hy_mono : ∀ v, Monotone (fun k => y k v) := fun v =>
      monotone_nat_of_le_succ fun k => by
        rw [hy k v]
        exact le_sup_left
    have hstab_base : x (M + 1 + 1) = x (M + 1) := by
      funext v
      apply le_antisymm
      · obtain ⟨L, p, hp0, hp_le⟩ := iter_le_walk A y hy (M + 1) v
        obtain ⟨L', hL', q, hq0, hqlast, hqwt⟩ := shorten_walk A hcyc L p
        have hL'_le : L' ≤ M := by omega
        calc
          x (M + 1 + 1) v = y (M + 1) v := rfl
          _ ≤ (∑ i : Fin L, A (p i.castSucc) (p i.succ)) + y 0 (p (Fin.last L)) := hp_le
          _ ≤ (∑ i : Fin L', A (q i.castSucc) (q i.succ)) + y 0 (q (Fin.last L')) := by
            rw [hqlast]
            exact add_le_add hqwt le_rfl
          _ ≤ y L' (q 0) := walk_le_iter A y hy L' q
          _ = y L' v := by rw [hq0, hp0]
          _ ≤ y M v := hy_mono v hL'_le
          _ = x (M + 1) v := rfl
      · exact hx_mono v (Nat.le_succ (M + 1))
    intro k hk
    induction k, hk using Nat.le_induction with
    | base => exact hstab_base
    | succ k _ ih =>
      funext v
      calc
        x (k + 1 + 1) v
          = x (k + 1) v ⊔ b v ⊔ (Finset.univ.sup fun w => A v w + x (k + 1) w) := hx (k + 1) v
        _ = x k v ⊔ b v ⊔ (Finset.univ.sup fun w => A v w + x k w) := by rw [ih]
        _ = x (k + 1) v := (hx k v).symm

end TensorEngine.OrderAttainment
