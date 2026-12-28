/- The Dobrushin contraction, CHAIN's contraction certificate for stochastic-matrix steps: a kernel P whose rows sum
   to 1 contracts the oscillation (the seminorm modulo constants) by δ(P) = max_{i,k} Σ_j (P_ij - P_kj)_+, which is
   1 - (min pairwise row overlap) and the best such constant; an overlap or entry floor bounds it. A recurrence
   S_{t+1} = A_t S_t + w_t is then a chain in oscillation with ρ_t = δ(A_t) (`stochastic_chain`). The Sinkhorn
   sensitivity proofs read `dobrushin`; `stochastic_chain` is not yet read by the engine. -/
import TensorEngine.Proofs.ChainBound
import Mathlib.Algebra.Order.BigOperators.Group.Finset

namespace TensorEngine.Chain

open Finset

section tv

variable {κ : Type*} [Fintype κ]

private theorem sum_posPart_eq (p q : κ → ℝ) (h : ∑ j, p j = ∑ j, q j) :
    ∑ j, max (p j - q j) 0 = ∑ j, max (q j - p j) 0 := by
  have hz : ∑ j, (p j - q j) = 0 := by simp [h]
  have he (j : κ) : p j - q j = max (p j - q j) 0 - max (q j - p j) 0 := by
    rcases le_total (p j) (q j) with hj | hj <;> simp [hj]
  rw [← sub_eq_zero, ← sum_sub_distrib, ← sum_congr rfl (fun j _ ↦ he j), hz]

/-- Two weight vectors of total 1 whose positive variation is at most t move an expectation of a function of
    oscillation at most D by at most t D. -/
theorem expectation_tv (p q : κ → ℝ) (t D : ℝ) (hs : ∑ j, p j = 1) (ht : ∑ j, q j = 1)
    (htv : ∑ j, max (p j - q j) 0 ≤ t) (v : κ → ℝ) (hv : ∀ j l, |v j - v l| ≤ D) :
    |∑ j, p j * v j - ∑ j, q j * v j| ≤ t * D := by
  classical
  by_cases hκ : Nonempty κ
  · obtain ⟨l, -, hl⟩ := exists_min_image univ v univ_nonempty
    have hD : 0 ≤ D := (abs_nonneg (v l - v l)).trans (hv l l)
    let w := fun j ↦ v j - v l
    have hw0 : ∀ j, 0 ≤ w j := fun j ↦ sub_nonneg.mpr (hl j (mem_univ j))
    have hwD : ∀ j, w j ≤ D := fun j ↦ by have := hv j l; rwa [abs_of_nonneg (hw0 j)] at this
    let u := fun j ↦ max (p j - q j) 0
    let z := fun j ↦ max (q j - p j) 0
    have he : ∑ j, p j * v j - ∑ j, q j * v j = ∑ j, (u j - z j) * w j := by
      have hsplit (j : κ) : (u j - z j) * w j = (p j - q j) * v j - (p j - q j) * v l := by
        dsimp [u, z, w]
        rcases le_total (p j) (q j) with hj | hj <;> simp [hj] <;> ring
      rw [sum_congr rfl fun j _ => hsplit j, sum_sub_distrib, ← sum_mul, sum_sub_distrib, hs, ht, sub_self,
        zero_mul, sub_zero, ← sum_sub_distrib]
      exact sum_congr rfl fun j _ => by ring
    have hu : ∑ j, u j ≤ t := htv
    have hz : ∑ j, z j ≤ t := (sum_posPart_eq p q (hs.trans ht.symm)) ▸ htv
    have hu0 (j : κ) : 0 ≤ u j := le_max_right _ _
    have hz0 (j : κ) : 0 ≤ z j := le_max_right _ _
    rw [he, abs_le]
    constructor
    · calc -(t * D) ≤ -((∑ j, z j) * D) := neg_le_neg (mul_le_mul_of_nonneg_right hz hD)
        _ = ∑ j, -(z j * D) := by rw [sum_neg_distrib, sum_mul]
        _ ≤ ∑ j, (u j - z j) * w j := sum_le_sum fun j _ ↦ by
            nlinarith [mul_nonneg (hu0 j) (hw0 j), mul_le_mul_of_nonneg_left (hwD j) (hz0 j)]
    · calc ∑ j, (u j - z j) * w j ≤ ∑ j, u j * D := sum_le_sum fun j _ ↦ by
            nlinarith [mul_nonneg (hz0 j) (hw0 j), mul_le_mul_of_nonneg_left (hwD j) (hu0 j)]
        _ = (∑ j, u j) * D := by rw [sum_mul]
        _ ≤ t * D := mul_le_mul_of_nonneg_right hu hD
  · simp [not_nonempty_iff.mp hκ] at hs

end tv

variable {I J : Type*} [Fintype I] [Fintype J]

/-- (P x)_i = Σ_j P_ij x_j. -/
noncomputable def act (P : I → J → ℝ) (x : J → ℝ) (i : I) : ℝ := ∑ j, P i j * x j

variable [Nonempty I]

private noncomputable def pairMax (f : I → I → ℝ) : ℝ := univ.sup' univ_nonempty fun p : I × I => f p.1 p.2

private theorem pairMax_le_iff {f : I → I → ℝ} {b : ℝ} : pairMax f ≤ b ↔ ∀ i k, f i k ≤ b :=
  ⟨fun h i k => (le_sup' (fun p : I × I => f p.1 p.2) (mem_univ (i, k))).trans h,
    fun h => sup'_le _ _ fun p _ => h p.1 p.2⟩

/-- The oscillation max_{i,k} |x_i - x_k|. -/
noncomputable def osc (x : I → ℝ) : ℝ := pairMax fun i k => |x i - x k|

/-- The Dobrushin coefficient max_{i,k} Σ_j (P_ij - P_kj)_+. -/
noncomputable def delta (P : I → J → ℝ) : ℝ := pairMax fun i k => ∑ j, max (P i j - P k j) 0

theorem osc_le_iff {x : I → ℝ} {D : ℝ} : osc x ≤ D ↔ ∀ i k, |x i - x k| ≤ D := pairMax_le_iff

theorem delta_le_iff {P : I → J → ℝ} {τ : ℝ} : delta P ≤ τ ↔ ∀ i k, ∑ j, max (P i j - P k j) 0 ≤ τ :=
  pairMax_le_iff

theorem osc_nonneg (x : I → ℝ) : 0 ≤ osc x :=
  (abs_nonneg _).trans (osc_le_iff.mp le_rfl (Classical.arbitrary I) (Classical.arbitrary I))

theorem delta_nonneg (P : I → J → ℝ) : 0 ≤ delta P :=
  (sum_nonneg fun _ _ => le_max_right _ _).trans
    (delta_le_iff.mp le_rfl (Classical.arbitrary I) (Classical.arbitrary I))

theorem osc_add_le (x y : I → ℝ) : osc (x + y) ≤ osc x + osc y :=
  osc_le_iff.mpr fun i k => by
    simpa only [Pi.add_apply, add_sub_add_comm] using (abs_add_le _ _).trans
      (add_le_add (osc_le_iff.mp le_rfl i k) (osc_le_iff.mp le_rfl i k))

variable {P : I → J → ℝ}

/-- δ(P) = 1 - min_{i,k} Σ_j min(P_ij, P_kj) for rows summing to 1. -/
theorem delta_le_overlap_iff (hs : ∀ i, ∑ j, P i j = 1) {α : ℝ} :
    delta P ≤ 1 - α ↔ ∀ i k, α ≤ ∑ j, min (P i j) (P k j) := by
  have tv (i k : I) : ∑ j, max (P i j - P k j) 0 = 1 - ∑ j, min (P i j) (P k j) := by
    rw [← hs i, ← sum_sub_distrib]
    refine sum_congr rfl fun j _ => ?_
    rcases le_total (P i j) (P k j) with h | h
    · rw [min_eq_left h, max_eq_right (sub_nonpos.mpr h), sub_self]
    · rw [min_eq_right h, max_eq_left (sub_nonneg.mpr h)]
  simp only [delta_le_iff, tv]
  exact forall_congr' fun i => forall_congr' fun k => by constructor <;> intro h <;> linarith

/-- A stochastic kernel has δ ≤ 1. -/
theorem delta_le_one (h0 : ∀ i j, 0 ≤ P i j) (hs : ∀ i, ∑ j, P i j = 1) : delta P ≤ 1 := by
  simpa using (delta_le_overlap_iff hs (α := 0)).mpr fun i k => sum_nonneg fun j _ => le_min (h0 i j) (h0 k j)

/-- An entry floor α / |J| gives δ ≤ 1 - α. -/
theorem delta_le_of_entry [Nonempty J] (hs : ∀ i, ∑ j, P i j = 1) {α : ℝ}
    (hf : ∀ i j, α / Fintype.card J ≤ P i j) : delta P ≤ 1 - α := by
  refine (delta_le_overlap_iff hs).mpr fun i k => ?_
  have hn : (Fintype.card J : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  calc α = ∑ _j : J, α / Fintype.card J := by rw [sum_const, card_univ, nsmul_eq_mul]; field_simp
    _ ≤ _ := sum_le_sum fun j _ => le_min (hf i j) (hf k j)

/-- **Dobrushin**: osc (P x) ≤ δ(P) osc x. -/
theorem dobrushin [Nonempty J] (hs : ∀ i, ∑ j, P i j = 1) (x : J → ℝ) : osc (act P x) ≤ delta P * osc x :=
  osc_le_iff.mpr fun i k =>
    expectation_tv _ _ _ _ (hs i) (hs k) (delta_le_iff.mp le_rfl i k) x (osc_le_iff.mp le_rfl)

/-- δ(P) is the least such constant. -/
theorem delta_optimal [Nonempty J] {τ : ℝ} (hτ : 0 ≤ τ) (h : ∀ x, osc (act P x) ≤ τ * osc x) : delta P ≤ τ := by
  classical
  refine delta_le_iff.mpr fun i k => ?_
  let x : J → ℝ := fun j => if P k j ≤ P i j then 1 else 0
  have hx : osc x ≤ 1 := osc_le_iff.mpr fun j l => by dsimp [x]; split_ifs <;> norm_num
  calc ∑ j, max (P i j - P k j) 0 = act P x i - act P x k := by
        rw [act, act, ← sum_sub_distrib]
        refine sum_congr rfl fun j _ => ?_
        by_cases hj : P k j ≤ P i j
        · simp [x, hj]
        · simp [x, hj, max_eq_right (sub_nonpos.mpr (le_of_not_ge hj))]
    _ ≤ τ * osc x := (le_abs_self _).trans (osc_le_iff.mp (h x) i k)
    _ ≤ τ := mul_le_of_le_one_right hτ hx

/-- A chain's forcings in oscillation: the start, then each write. -/
noncomputable def charges (x : I → ℝ) (w : ℕ → I → ℝ) (t : ℕ) : ℝ := if t = 0 then osc x else osc (w (t - 1))

/-- **The stochastic chain**: S_{t+1} = A_t S_t + w_t with rows of A_t summing to 1 accumulates oscillation at most
    `response` with ρ_t = δ(A_t). -/
theorem stochastic_chain {A : ℕ → I → I → ℝ} {S w : ℕ → I → ℝ} (hA : ∀ t i, ∑ j, A t i j = 1)
    (hS : ∀ t, S (t + 1) = act (A t) (S t) + w t) (T : ℕ) :
    osc (S T) ≤ response (fun t => delta (A t)) (charges (S 0) w) T :=
  chain_bound (e := fun t => osc (S t)) (fun t => delta_nonneg (A t)) (by simp [charges]) (T := T) (fun t _ => by
    simp only [charges, Nat.add_one_ne_zero, ite_false, Nat.add_sub_cancel, hS]
    exact (osc_add_le _ _).trans (add_le_add_left (dobrushin (hA t) (S t)) _))

end TensorEngine.Chain
