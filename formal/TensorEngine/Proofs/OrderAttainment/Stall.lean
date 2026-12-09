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
  let step : {v : Fin N // D v} → {v : Fin N // D v} := fun x =>
    ⟨Classical.choose (hR x.1 x.2), (Classical.choose_spec (hR x.1 x.2)).1⟩
  let u : ℕ → {v : Fin N // D v} :=
    @Nat.rec (fun _ => {v : Fin N // D v}) ⟨v0, h0⟩ (fun _ x => step x)
  have hu_step : ∀ k : ℕ, R (u k).1 (u (k + 1)).1 := fun k =>
    (Classical.choose_spec (hR (u k).1 (u k).2)).2
  let f : Fin (N + 1) → Fin N := fun i => (u i.val).1
  have hcard : Fintype.card (Fin N) < Fintype.card (Fin (N + 1)) := by
    rw [Fintype.card_fin, Fintype.card_fin]
    exact Nat.lt_succ_self N
  obtain ⟨i, j, hij, hfij⟩ := Fintype.exists_ne_map_eq_of_card_lt f hcard
  have hrep : ∃ a b : Fin (N + 1), a < b ∧ f a = f b := by
    rcases lt_trichotomy i j with hlt | heq | hgt
    · exact ⟨i, j, hlt, hfij⟩
    · exact False.elim (hij heq)
    · exact ⟨j, i, hgt, hfij.symm⟩
  obtain ⟨a, b, hab, hfab⟩ := hrep
  have hab_val : a.val < b.val := Fin.val_fin_lt.mpr hab
  let m : ℕ := b.val - a.val - 1
  have hm : a.val + (m + 1) = b.val := by
    dsimp only [m]
    omega
  let c : Fin (m + 2) → Fin N := fun k => (u (a.val + k.val)).1
  have hc_closed : c 0 = c (Fin.last (m + 1)) := by
    change (u (a.val + (0 : Fin (m + 2)).val)).1 = (u (a.val + (Fin.last (m + 1)).val)).1
    rw [Fin.val_zero, Nat.add_zero, Fin.val_last, hm]
    exact hfab
  have hcD : ∀ k : Fin (m + 2), D (c k) := fun k => (u (a.val + k.val)).2
  have hcR : ∀ k : Fin (m + 1), R (c k.castSucc) (c k.succ) := by
    intro k
    change R (u (a.val + k.castSucc.val)).1 (u (a.val + k.succ.val)).1
    rw [Fin.val_castSucc, Fin.val_succ, ← Nat.add_assoc]
    exact hu_step (a.val + k.val)
  exact ⟨m, c, hc_closed, hcD, hcR⟩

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
  have hv0 : ∃ v0 : Fin N, y v0 < xs v0 := by
    by_contra h
    apply hne
    funext v
    have hge : xs v ≤ y v := not_lt.mp fun hlt => h ⟨v, hlt⟩
    exact le_antisymm (hle v) hge
  obtain ⟨v0, h0⟩ := hv0
  have hA_val : ∀ v w : Fin N,
      A v w + (xs w : WithBot ℚ) = (xs v : WithBot ℚ) →
      A v w = ((xs v - xs w : ℚ) : WithBot ℚ) := by
    intro v w hAw
    obtain ⟨a, b', ha, hb', hab⟩ := WithBot.add_eq_coe.mp hAw
    have hb_eq : b' = xs w := WithBot.coe_eq_coe.mp hb'
    rw [hb_eq] at hab
    have ha_eq : a = xs v - xs w := eq_sub_of_add_eq hab
    rw [← ha, ha_eq]
  have hdef_le : ∀ v w : Fin N, y v < xs v →
      A v w + (xs w : WithBot ℚ) = (xs v : WithBot ℚ) →
      xs v - y v ≤ xs w - y w := by
    intro v w hv hAw
    have hA : A v w = ((xs v - xs w : ℚ) : WithBot ℚ) := hA_val v w hAw
    have hAy_le : A v w + (y w : WithBot ℚ) ≤ (y v : WithBot ℚ) := by
      calc
        A v w + (y w : WithBot ℚ)
          ≤ Finset.univ.sup (fun u => A v u + (y u : WithBot ℚ)) :=
            Finset.le_sup (f := fun u => A v u + (y u : WithBot ℚ)) (Finset.mem_univ w)
        _ ≤ b v ⊔ Finset.univ.sup (fun u => A v u + (y u : WithBot ℚ)) := le_sup_right
        _ ≤ (y v : WithBot ℚ) := hpost v hv
    rw [hA, ← WithBot.coe_add, WithBot.coe_le_coe] at hAy_le
    have h2 : xs v - xs w ≤ y v - y w := le_sub_iff_add_le.mpr hAy_le
    have h1 : xs v + y w ≤ y v + xs w := sub_le_sub_iff.mp h2
    rw [sub_le_sub_iff, add_comm (xs w) (y v)]
    exact h1
  let D : Fin N → Prop := fun v => y v < xs v
  let R : Fin N → Fin N → Prop := fun v w => A v w + (xs w : WithBot ℚ) = (xs v : WithBot ℚ)
  have hR : ∀ v, D v → ∃ w, D w ∧ R v w := by
    intro v hv
    have hb_lt : b v < (xs v : WithBot ℚ) :=
      lt_of_le_of_lt (le_trans le_sup_left (hpost v hv)) (WithBot.coe_lt_coe.mpr hv)
    have hsup_eq : (Finset.univ.sup fun w => A v w + (xs w : WithBot ℚ)) = (xs v : WithBot ℚ) := by
      have hfv := hfix v hv
      rcases le_total (b v) (Finset.univ.sup fun w => A v w + (xs w : WithBot ℚ)) with hle' | hle'
      · rw [sup_eq_right.mpr hle'] at hfv
        exact hfv
      · rw [sup_eq_left.mpr hle'] at hfv
        exact False.elim ((ne_of_lt hb_lt) hfv)
    obtain ⟨w, _, hw⟩ :=
      Finset.exists_mem_eq_sup (Finset.univ : Finset (Fin N)) ⟨v, Finset.mem_univ v⟩
        (fun w => A v w + (xs w : WithBot ℚ))
    have hAw : A v w + (xs w : WithBot ℚ) = (xs v : WithBot ℚ) := hw.symm.trans hsup_eq
    have hdw : y w < xs w := sub_pos.mp (lt_of_lt_of_le (sub_pos.mpr hv) (hdef_le v w hv hAw))
    exact ⟨w, hdw, hAw⟩
  obtain ⟨m, c, hc_closed, hcD, hcR⟩ := exists_closed_walk D R v0 h0 hR
  let d : Fin (m + 2) → ℚ := fun i => xs (c i) - y (c i)
  have hd_step : ∀ i : Fin (m + 1), d i.castSucc ≤ d i.succ :=
    fun i => hdef_le (c i.castSucc) (c i.succ) (hcD i.castSucc) (hcR i)
  have hd_mono_add : ∀ (k : ℕ) (i : Fin (m + 2)) (hk : i.val + k < m + 2),
      d i ≤ d ⟨i.val + k, hk⟩ := by
    intro k
    induction k with
    | zero =>
      intro i hk
      have heq : (⟨i.val + 0, hk⟩ : Fin (m + 2)) = i := Fin.ext (by simp)
      rw [heq]
    | succ k ih =>
      intro i hk
      have hk1 : i.val + k < m + 1 := by omega
      have hk0 : i.val + k < m + 2 := by omega
      have h1 : d i ≤ d ⟨i.val + k, hk0⟩ := ih i hk0
      have h2 : d ⟨i.val + k, hk0⟩ ≤ d ⟨i.val + (k + 1), hk⟩ := by
        have hstep := hd_step ⟨i.val + k, hk1⟩
        have hcs : (⟨i.val + k, hk1⟩ : Fin (m + 1)).castSucc = ⟨i.val + k, hk0⟩ :=
          Fin.ext (by simp)
        have hsc : (⟨i.val + k, hk1⟩ : Fin (m + 1)).succ = ⟨i.val + (k + 1), hk⟩ :=
          Fin.ext (by simp only [Fin.val_succ]; omega)
        rw [hcs, hsc] at hstep
        exact hstep
      exact le_trans h1 h2
  let δ : ℚ := d 0
  have hδ_pos : 0 < δ := sub_pos.mpr (hcD 0)
  have hd_closed : d 0 = d (Fin.last (m + 1)) := by
    change xs (c 0) - y (c 0) = xs (c (Fin.last (m + 1))) - y (c (Fin.last (m + 1)))
    rw [hc_closed]
  have hd_eq : ∀ i : Fin (m + 2), xs (c i) - y (c i) = δ := by
    intro i
    have hge : d 0 ≤ d i := by
      have hlt : (0 : Fin (m + 2)).val + i.val < m + 2 := by
        rw [Fin.val_zero, Nat.zero_add]
        exact i.isLt
      have h1 := hd_mono_add i.val 0 hlt
      have heq : (⟨(0 : Fin (m + 2)).val + i.val, hlt⟩ : Fin (m + 2)) = i := by
        refine Fin.ext ?_
        change (0 : Fin (m + 2)).val + i.val = i.val
        rw [Fin.val_zero, Nat.zero_add]
      rw [heq] at h1
      exact h1
    have hle' : d i ≤ d (Fin.last (m + 1)) := by
      have hlt : i.val + (m + 1 - i.val) < m + 2 := by
        have := i.isLt
        omega
      have h1 := hd_mono_add (m + 1 - i.val) i hlt
      have heq : (⟨i.val + (m + 1 - i.val), hlt⟩ : Fin (m + 2)) = Fin.last (m + 1) := by
        refine Fin.ext ?_
        change i.val + (m + 1 - i.val) = (Fin.last (m + 1)).val
        rw [Fin.val_last]
        have := i.isLt
        omega
      rw [heq] at h1
      exact h1
    rw [← hd_closed] at hle'
    exact le_antisymm hle' hge
  have hAy_eq : ∀ i : Fin (m + 1),
      A (c i.castSucc) (c i.succ) + (y (c i.succ) : WithBot ℚ) = (y (c i.castSucc) : WithBot ℚ) := by
    intro i
    have hA : A (c i.castSucc) (c i.succ) =
        ((xs (c i.castSucc) - xs (c i.succ) : ℚ) : WithBot ℚ) :=
      hA_val (c i.castSucc) (c i.succ) (hcR i)
    have hdiff : xs (c i.castSucc) - y (c i.castSucc) = xs (c i.succ) - y (c i.succ) :=
      (hd_eq i.castSucc).trans (hd_eq i.succ).symm
    have hsub : xs (c i.castSucc) - xs (c i.succ) = y (c i.castSucc) - y (c i.succ) :=
      sub_eq_sub_iff_sub_eq_sub.mp hdiff
    have hrat : xs (c i.castSucc) - xs (c i.succ) + y (c i.succ) = y (c i.castSucc) := by
      rw [hsub, sub_add_cancel]
    rw [hA, ← WithBot.coe_add, hrat]
  have htelescope : ∀ (k : ℕ) (f : Fin (k + 1) → ℚ),
      ∑ i : Fin k, (f i.castSucc - f i.succ) = f 0 - f (Fin.last k) := by
    intro k
    induction k with
    | zero =>
      intro f
      rw [Fin.sum_univ_zero]
      have hlast : Fin.last 0 = (0 : Fin 1) := Fin.ext (by simp)
      rw [hlast, sub_self]
    | succ k ih =>
      intro f
      let g : Fin (k + 1) → ℚ := fun j => f j.succ
      rw [Fin.sum_univ_succ]
      have h0' : (0 : Fin (k + 1)).castSucc = (0 : Fin (k + 2)) := Fin.ext (by simp)
      have htail :
          ∑ i : Fin k, (f i.succ.castSucc - f i.succ.succ) =
            ∑ i : Fin k, (g i.castSucc - g i.succ) := by
        refine Finset.sum_congr rfl fun i _ => ?_
        have hcs : i.succ.castSucc = i.castSucc.succ := Fin.ext (by simp)
        dsimp only [g]
        rw [hcs]
      have hlast : f (Fin.last (k + 1)) = g (Fin.last k) :=
        congrArg f (Fin.ext (by simp))
      rw [h0', htail, ih g, hlast]
      exact sub_add_sub_cancel (f 0) (g 0) (g (Fin.last k))
  have hcoe_sum : ∀ (k : ℕ) (f : Fin k → ℚ),
      ∑ i : Fin k, (f i : WithBot ℚ) = ((∑ i : Fin k, f i : ℚ) : WithBot ℚ) := by
    intro k
    induction k with
    | zero =>
      intro f
      calc
        ∑ i : Fin 0, (f i : WithBot ℚ) = 0 := Fin.sum_univ_zero _
        _ = ((0 : ℚ) : WithBot ℚ) := WithBot.coe_zero.symm
        _ = ((∑ i : Fin 0, f i : ℚ) : WithBot ℚ) := by rw [Fin.sum_univ_zero]
    | succ k ih =>
      intro f
      calc
        ∑ i : Fin (k + 1), (f i : WithBot ℚ)
          = (f 0 : WithBot ℚ) + ∑ i : Fin k, (f i.succ : WithBot ℚ) := Fin.sum_univ_succ _
        _ = (f 0 : WithBot ℚ) + ((∑ i : Fin k, f i.succ : ℚ) : WithBot ℚ) := by
            rw [ih (fun i => f i.succ)]
        _ = ((f 0 + ∑ i : Fin k, f i.succ : ℚ) : WithBot ℚ) := (WithBot.coe_add _ _).symm
        _ = ((∑ i : Fin (k + 1), f i : ℚ) : WithBot ℚ) := by rw [Fin.sum_univ_succ]
  have hsum_zero : ∑ i : Fin (m + 1), A (c i.castSucc) (c i.succ) = 0 := by
    calc
      ∑ i : Fin (m + 1), A (c i.castSucc) (c i.succ)
        = ∑ i : Fin (m + 1), ((xs (c i.castSucc) - xs (c i.succ) : ℚ) : WithBot ℚ) :=
          Finset.sum_congr rfl fun i _ => hA_val (c i.castSucc) (c i.succ) (hcR i)
      _ = ((∑ i : Fin (m + 1), (xs (c i.castSucc) - xs (c i.succ)) : ℚ) : WithBot ℚ) :=
          hcoe_sum (m + 1) (fun i => xs (c i.castSucc) - xs (c i.succ))
      _ = ((xs (c 0) - xs (c (Fin.last (m + 1))) : ℚ) : WithBot ℚ) := by
          rw [htelescope (m + 1) (fun i => xs (c i))]
      _ = ((xs (c (Fin.last (m + 1))) - xs (c (Fin.last (m + 1))) : ℚ) : WithBot ℚ) := by
          rw [hc_closed]
      _ = ((0 : ℚ) : WithBot ℚ) := by rw [sub_self]
      _ = 0 := WithBot.coe_zero
  exact ⟨m, c, δ, hδ_pos, hc_closed,
    fun i => ⟨lt_of_le_of_lt (hU1 (c i)) (WithBot.coe_lt_coe.mpr (hcD i)), hd_eq i⟩,
    fun i => ⟨hcR i, hAy_eq i⟩,
    hsum_zero⟩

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
  have hv0 : ∃ v0 : Fin N, y v0 < xs v0 := by
    by_contra h
    apply hne
    funext v
    have hge : xs v ≤ y v := not_lt.mp fun hlt => h ⟨v, hlt⟩
    exact le_antisymm (hle v) hge
  obtain ⟨v0, h0⟩ := hv0
  let D : Fin N → Prop := fun v => y v < xs v
  let R : Fin N → Fin N → Prop := fun v w =>
    ∃ p, Φ xs v = ∑ u, (a v p u : ℚ) * xs u + bb v p ∧ 0 < a v p w
  have hR : ∀ v, D v → ∃ w, D w ∧ R v w := by
    intro v hv
    have hneP : (Finset.univ : Finset (Fin (P + 1))).Nonempty := ⟨0, Finset.mem_univ 0⟩
    obtain ⟨p, _, hp⟩ :=
      Finset.exists_mem_eq_sup' hneP (fun q => ∑ u, (a v q u : ℚ) * xs u + bb v q)
    have hp_eq : Φ xs v = ∑ u, (a v p u : ℚ) * xs u + bb v p := (hΦ xs v).trans hp
    have hxs_eq : ∑ u, (a v p u : ℚ) * xs u + bb v p = xs v := hp_eq.symm.trans (hfix v hv)
    have hy_le : ∑ u, (a v p u : ℚ) * y u + bb v p ≤ y v := by
      calc
        ∑ u, (a v p u : ℚ) * y u + bb v p
          ≤ Finset.univ.sup' hneP (fun q => ∑ u, (a v q u : ℚ) * y u + bb v q) :=
            Finset.le_sup' (fun q => ∑ u, (a v q u : ℚ) * y u + bb v q) (Finset.mem_univ p)
        _ = Φ y v := (hΦ y v).symm
        _ ≤ y v := hpost v hv
    have hsum_eq :
        ∑ u, (a v p u : ℚ) * (xs u - y u) =
          (∑ u, (a v p u : ℚ) * xs u + bb v p) - (∑ u, (a v p u : ℚ) * y u + bb v p) := by
      calc
        ∑ u, (a v p u : ℚ) * (xs u - y u)
          = ∑ u, ((a v p u : ℚ) * xs u - (a v p u : ℚ) * y u) := by
            refine Finset.sum_congr rfl fun u _ => ?_
            exact mul_sub (a v p u : ℚ) (xs u) (y u)
        _ = (∑ u, (a v p u : ℚ) * xs u) - (∑ u, (a v p u : ℚ) * y u) :=
            Finset.sum_sub_distrib (fun u => (a v p u : ℚ) * xs u) (fun u => (a v p u : ℚ) * y u)
        _ = (∑ u, (a v p u : ℚ) * xs u + bb v p) - (∑ u, (a v p u : ℚ) * y u + bb v p) :=
            (add_sub_add_right_eq_sub (∑ u, (a v p u : ℚ) * xs u)
              (∑ u, (a v p u : ℚ) * y u) (bb v p)).symm
    have hsum_pos : 0 < ∑ u, (a v p u : ℚ) * (xs u - y u) := by
      have hsub_ge : xs v - y v ≤ ∑ u, (a v p u : ℚ) * (xs u - y u) := by
        rw [hsum_eq, hxs_eq]
        exact sub_le_sub_left hy_le (xs v)
      exact lt_of_lt_of_le (sub_pos.mpr hv) hsub_ge
    have hex : ∃ w : Fin N, y w < xs w ∧ 0 < a v p w := by
      by_contra hnone
      have hzero : ∑ u : Fin N, (a v p u : ℚ) * (xs u - y u) = 0 := by
        refine Finset.sum_eq_zero fun u _ => ?_
        by_cases ha : a v p u = 0
        · rw [ha, Nat.cast_zero, zero_mul]
        · have hapos : 0 < a v p u := Nat.pos_of_ne_zero ha
          have hge : xs u ≤ y u := not_lt.mp fun hlt => hnone ⟨u, hlt, hapos⟩
          have heq : xs u = y u := le_antisymm hge (hle u)
          rw [heq, sub_self, mul_zero]
      rw [hzero] at hsum_pos
      exact lt_irrefl (0 : ℚ) hsum_pos
    obtain ⟨w, hdw, hapos⟩ := hex
    exact ⟨w, hdw, p, hp_eq, hapos⟩
  obtain ⟨m, c, hc_closed, hcD, hcR⟩ := exists_closed_walk D R v0 h0 hR
  exact ⟨m, c, hc_closed, fun i => ⟨hcD i.castSucc, hcR i⟩⟩

end TensorEngine.OrderAttainment
