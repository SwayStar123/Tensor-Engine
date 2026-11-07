import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.Calculus.LocalExtr.Basic
import Mathlib.Topology.MetricSpace.Bounded
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.FunProp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
/-! Balanced scaling for the Sinkhorn fixed point. -/

namespace TensorEngine.SinkhornSensitivity

open scoped BigOperators Topology
open Finset Set Filter

variable {n : ℕ}

private noncomputable def objective (A : Fin n → Fin n → ℝ) (x : Fin n → ℝ) : ℝ :=
  ∑ j, Real.log (∑ i, A i j * Real.exp (x i)) - ∑ i, x i

private lemma sum_pos [Nonempty (Fin n)] (A : Fin n → Fin n → ℝ) (hA : ∀ i j, 0 < A i j)
    (x : Fin n → ℝ) (j : Fin n) : 0 < ∑ i, A i j * Real.exp (x i) := by
  exact Finset.sum_pos (fun i _ => mul_pos (hA i j) (Real.exp_pos _)) Finset.univ_nonempty

private lemma continuous_objective [Nonempty (Fin n)] (A : Fin n → Fin n → ℝ) (hA : ∀ i j, 0 < A i j) :
    Continuous (objective A) := by
  unfold objective
  apply Continuous.sub
  · apply continuous_finsetSum
    intro j _
    apply Continuous.log
    · fun_prop
    · intro x
      exact (sum_pos A hA x j).ne'
  · fun_prop

private lemma objective_lower_bound (A : Fin n → Fin n → ℝ) (hA : ∀ i j, 0 < A i j)
    (x : Fin n → ℝ) (k : Fin n) :
    (n : ℝ) * x k + ∑ j, Real.log (A k j) - ∑ i, x i ≤ objective A x := by
  unfold objective
  apply sub_le_sub_right
  calc
    (n : ℝ) * x k + ∑ j, Real.log (A k j) =
        ∑ j, Real.log (A k j * Real.exp (x k)) := by
          simp_rw [Real.log_mul (ne_of_gt (hA k _)) (Real.exp_ne_zero _), Real.log_exp]
          simp [Finset.sum_add_distrib, nsmul_eq_mul]
          ring
    _ ≤ ∑ j, Real.log (∑ i, A i j * Real.exp (x i)) := by
      apply Finset.sum_le_sum
      intro j _
      exact Real.log_le_log (mul_pos (hA k j) (Real.exp_pos _)) <|
        Finset.single_le_sum
          (fun i _ => mul_nonneg (hA i j).le (Real.exp_pos _).le) (Finset.mem_univ k)

private lemma gauge_bounded_sublevel {n : ℕ} (hn : 1 ≤ n) (A : Fin n → Fin n → ℝ)
    (hA : ∀ i j, 0 < A i j) (C : ℝ) :
    Bornology.IsBounded {x : Fin n → ℝ | x ⟨0, hn⟩ = 0 ∧ objective A x ≤ C} := by
  let _ : Nonempty (Fin n) := ⟨⟨0, hn⟩⟩
  let b : Fin n → ℝ := fun k => ∑ j, Real.log (A k j)
  let U : ℝ := ∑ k, |C - b k|
  let R : ℝ := U + |b ⟨0, hn⟩ - C| + (n : ℝ) * U
  have hU : 0 ≤ U := Finset.sum_nonneg fun _ _ => abs_nonneg _
  have hR : 0 ≤ R := by dsimp [R]; positivity
  rw [Metric.isBounded_iff_subset_closedBall (0 : Fin n → ℝ)]
  refine ⟨R, fun x hx => ?_⟩
  rw [Metric.mem_closedBall, dist_pi_le_iff hR]
  intro i
  rcases Finset.exists_max_image Finset.univ x Finset.univ_nonempty with ⟨k, -, hk⟩
  have hkmax (l : Fin n) : x l ≤ x k := hk l (Finset.mem_univ l)
  have hxk0 : 0 ≤ x k := by simpa [hx.1] using hkmax ⟨0, hn⟩
  have hsum : ∑ l, x l + x k ≤ (n : ℝ) * x k := by
    have he := Finset.sum_erase_add (s := Finset.univ) x (Finset.mem_univ ⟨0, hn⟩)
    have hb := Finset.sum_le_card_nsmul (Finset.univ.erase ⟨0, hn⟩) x (x k)
      (fun l _ => hkmax l)
    rw [hx.1, add_zero] at he
    have hcard : ((Finset.univ.erase (⟨0, hn⟩ : Fin n)).card : ℝ) = (n : ℝ) - 1 := by
      rw [Finset.card_erase_of_mem (Finset.mem_univ _), Finset.card_fin, Nat.cast_sub hn]
      norm_num
    rw [nsmul_eq_mul, hcard] at hb
    rw [← he]
    linarith
  have hxk : x k ≤ C - b k := by
    have h := (objective_lower_bound A hA x k).trans hx.2
    dsimp [b]
    linarith
  have hCkU : C - b k ≤ U := by
    calc C - b k ≤ |C - b k| := le_abs_self _
      _ ≤ U := Finset.single_le_sum (fun l _ => abs_nonneg (C - b l)) (Finset.mem_univ k)
  have hiU : x i ≤ U := (hkmax i).trans (hxk.trans hCkU)
  have hsum_lower : b ⟨0, hn⟩ - C ≤ ∑ l, x l := by
    have h := (objective_lower_bound A hA x ⟨0, hn⟩).trans hx.2
    rw [hx.1] at h
    dsimp [b]
    linarith
  have hrest : ∑ l ∈ Finset.univ.erase i, x l ≤ (n : ℝ) * U := by
    calc
      ∑ l ∈ Finset.univ.erase i, x l ≤ ∑ _l ∈ Finset.univ.erase i, U :=
        Finset.sum_le_sum fun l _ => (hkmax l).trans (hxk.trans hCkU)
      _ ≤ (n : ℝ) * U := by
        rw [Finset.sum_const, nsmul_eq_mul]
        exact mul_le_mul_of_nonneg_right (by simp) hU
  have hilow : b ⟨0, hn⟩ - C - (n : ℝ) * U ≤ x i := by
    rw [← Finset.sum_erase_add _ _ (Finset.mem_univ i)] at hsum_lower
    linarith
  rw [Real.dist_eq]
  simp only [Pi.zero_apply, sub_zero]
  rw [abs_le]
  constructor
  · dsimp [R]
    linarith [neg_abs_le (b ⟨0, hn⟩ - C)]
  · dsimp [R]
    have hnU : 0 ≤ (n : ℝ) * U := mul_nonneg (Nat.cast_nonneg _) hU
    linarith [abs_nonneg (b ⟨0, hn⟩ - C)]

private lemma hasDerivAt_objective_coordinate [Nonempty (Fin n)]
    (A : Fin n → Fin n → ℝ) (hA : ∀ i j, 0 < A i j) (x : Fin n → ℝ) (i : Fin n) :
    HasDerivAt (fun t => objective A (fun k => x k + if k = i then t else 0))
      (∑ j, A i j * Real.exp (x i) / (∑ k, A k j * Real.exp (x k)) - 1) 0 := by
  unfold objective
  have inner (j : Fin n) : HasDerivAt
      (fun t => ∑ k, A k j * Real.exp (x k + if k = i then t else 0))
      (A i j * Real.exp (x i)) 0 := by
    have hs := HasDerivAt.sum (𝕜 := ℝ) (u := Finset.univ) (fun k _ => show
        HasDerivAt (fun t => A k j * Real.exp (x k + if k = i then t else 0))
          (if k = i then A k j * Real.exp (x k) else 0) 0 by
      split_ifs with hki
      · subst k
        convert ((Real.hasDerivAt_exp (x i + 0)).comp 0
          ((hasDerivAt_id (x := 0)).const_add (x i))).const_mul (A i j) using 1 <;> simp
      · simpa using hasDerivAt_const (x := 0) (c := A k j * Real.exp (x k)))
    have hs' := hs.congr_of_eventuallyEq (f₁ := fun t =>
        ∑ k, A k j * Real.exp (x k + if k = i then t else 0)) (by
      filter_upwards [] with t
      simp only [Finset.sum_apply])
    simpa using hs'
  have hlogs := HasDerivAt.sum (𝕜 := ℝ) (u := Finset.univ) (fun j _ =>
    (inner j).log (by simpa using (sum_pos A hA x j).ne'))
  have hlinear : HasDerivAt (fun t => ∑ k, (x k + if k = i then t else 0)) 1 0 := by
    have hs := HasDerivAt.sum (𝕜 := ℝ) (u := Finset.univ) (fun k _ => show
        HasDerivAt (fun t => x k + if k = i then t else 0) (if k = i then 1 else 0) 0 by
      split_ifs with hki
      · exact (hasDerivAt_id (x := 0)).const_add (x k)
      · simpa using hasDerivAt_const (x := 0) (c := x k))
    have hs' := hs.congr_of_eventuallyEq (f₁ := fun t =>
        ∑ k, (x k + if k = i then t else 0)) (by
      filter_upwards [] with t
      simp only [Finset.sum_apply])
    simpa using hs'
  have h := hlogs.sub hlinear
  have h' := h.congr_of_eventuallyEq (f₁ := fun t =>
      (∑ j, Real.log (∑ k, A k j * Real.exp (x k + if k = i then t else 0))) -
      ∑ k, (x k + if k = i then t else 0)) (by
    filter_upwards [] with t
    simp only [Finset.sum_apply, Pi.sub_apply])
  simpa using h'

/-- A strictly positive square matrix has a positive diagonal scaling with prescribed row and column sums. -/
theorem balanced_scaling {n : ℕ} (hn : 1 ≤ n) (A : Fin n → Fin n → ℝ)
    (hA : ∀ i j, 0 < A i j) (c : ℝ) (hc : 0 < c) :
    ∃ p q : Fin n → ℝ, (∀ i, 0 < p i) ∧ (∀ j, 0 < q j) ∧
      (∀ i, ∑ j, A i j / (p i * q j) = c) ∧
      (∀ j, ∑ i, A i j / (p i * q j) = c) := by
  let _ : Nonempty (Fin n) := ⟨⟨0, hn⟩⟩
  let z : Fin n := ⟨0, hn⟩
  let C := objective A (0 : Fin n → ℝ)
  let S : Set (Fin n → ℝ) := {x | x z = 0 ∧ objective A x ≤ C}
  have hSclosed : IsClosed S := by
    apply IsClosed.inter
    · exact isClosed_eq (continuous_apply z) continuous_const
    · exact isClosed_le (continuous_objective A hA) continuous_const
  have hScompact : IsCompact S := Metric.isCompact_iff_isClosed_bounded.2
    ⟨hSclosed, gauge_bounded_sublevel hn A hA C⟩
  have hSnonempty : S.Nonempty := by
    refine ⟨0, ?_⟩
    exact ⟨rfl, le_rfl⟩
  obtain ⟨x, hxS, hxmin⟩ := hScompact.exists_isMinOn hSnonempty
    (continuous_objective A hA).continuousOn
  have hxglobal : ∀ y : Fin n → ℝ, y z = 0 → objective A x ≤ objective A y := by
    intro y hy
    by_cases h : objective A y ≤ C
    · exact hxmin ⟨hy, h⟩
    · exact hxS.2.trans (le_of_not_ge h)
  have hrow_ne (i : Fin n) (hi : i ≠ z) :
      ∑ j, A i j * Real.exp (x i) / (∑ k, A k j * Real.exp (x k)) = 1 := by
    let g : ℝ → ℝ := fun t => objective A (fun k => x k + if k = i then t else 0)
    have hgmin : IsLocalMin g 0 := by
      filter_upwards [] with t
      dsimp [g]
      simpa using hxglobal (fun k => x k + if k = i then t else 0) (by
        simpa [Ne.symm hi] using hxS.1)
    have hd := hasDerivAt_objective_coordinate A hA x i
    have := hgmin.hasDerivAt_eq_zero hd
    linarith
  let q : Fin n → ℝ := fun j => ∑ i, A i j * Real.exp (x i)
  have hq (j : Fin n) : 0 < q j := sum_pos A hA x j
  have hrowsum : ∀ i, ∑ j, A i j * Real.exp (x i) / q j = 1 := by
    intro i
    by_cases hi : i = z
    · have htotal : ∑ i, ∑ j, A i j * Real.exp (x i) / q j = n := by
        rw [Finset.sum_comm]
        calc
          _ = ∑ _j : Fin n, (1 : ℝ) := by
            apply Finset.sum_congr rfl
            intro j _
            rw [← Finset.sum_div]
            dsimp [q]
            exact div_self (ne_of_gt (sum_pos A hA x j))
          _ = n := by simp
      have hothers : ∑ i ∈ Finset.univ.erase z,
          (∑ j, A i j * Real.exp (x i) / q j) = n - 1 := by
        calc
          _ = ∑ _i ∈ Finset.univ.erase z, (1 : ℝ) := by
            apply Finset.sum_congr rfl
            intro k hk
            exact hrow_ne k (Finset.ne_of_mem_erase hk)
          _ = n - 1 := by simp [z, Nat.cast_sub hn]
      subst i
      rw [← Finset.sum_erase_add _ _ (Finset.mem_univ z)] at htotal
      linarith
    · exact hrow_ne i hi
  refine ⟨fun i => Real.exp (-x i) / c, q, ?_, hq, ?_, ?_⟩
  · intro i
    positivity
  · intro i
    have he (j : Fin n) : A i j / ((Real.exp (-x i) / c) * q j) =
        c * (A i j * Real.exp (x i) / q j) := by
      field_simp [Real.exp_ne_zero, hc.ne', (hq j).ne']
      calc
        A i j = A i j * 1 := by ring
        _ = A i j * (Real.exp (-x i) * Real.exp (x i)) := by rw [← Real.exp_add]; simp
        _ = A i j * Real.exp (-x i) * Real.exp (x i) := by ring
    simp_rw [he, ← Finset.mul_sum]
    rw [hrowsum i, mul_one]
  · intro j
    have he (i : Fin n) : A i j / ((Real.exp (-x i) / c) * q j) =
        c / q j * (A i j * Real.exp (x i)) := by
      field_simp [Real.exp_ne_zero, hc.ne', (hq j).ne']
      calc
        A i j = A i j * 1 := by ring
        _ = A i j * (Real.exp (-x i) * Real.exp (x i)) := by rw [← Real.exp_add]; simp
        _ = A i j * Real.exp (-x i) * Real.exp (x i) := by ring
    simp_rw [he, ← Finset.mul_sum]
    dsimp [q]
    field_simp [hc.ne', (sum_pos A hA x j).ne']


end TensorEngine.SinkhornSensitivity
