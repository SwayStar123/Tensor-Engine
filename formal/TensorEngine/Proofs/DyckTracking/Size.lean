/- The size ρ = Λ/π of a profile: refocusing mass over the smallest positive pivot of the prefix. -/
import TensorEngine.Proofs.DyckTracking.Regression

open Finset Real
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback.VarDim Programs VardimReal.Forward

variable {C : Type} [DecidableEq C] {M L : ℕ} (U : Usage C M L)

/-- One plus the refocusing sums of the first k returns. -/
def refocusMass (k : ℕ) (n : PosProfile C) : ℝ :=
  1 + ∑ j ∈ range k, ∑ t ∈ range j, U.refocusSum n j t

/-- One plus the number of refocusing trees ending before `k` times the nonnegative radius. -/
def massCap (k : ℕ) (R : ℝ) : ℝ :=
  1 + ∑ j ∈ range k, ∑ t ∈ range j, Fintype.card (Refocusing U j t) * max R 0

/-- The smallest positive pivot among the first k, capped at one. -/
def pivotFloor (k : ℕ) (n : PosProfile C) : ℝ :=
  (insert 1 (((range k).filter fun j => 0 < pivot U n j).image (pivot U n))).min' (insert_nonempty _ _)

/-- Refocus mass (sum over trees) over the pivot floor (cap at one): P483's `Λ/π` up to polynomial factors. -/
def size (k : ℕ) (n : PosProfile C) : ℝ := refocusMass U k n / pivotFloor U k n

variable {U} {k j : ℕ} {n : PosProfile C}

omit [DecidableEq C] in
lemma one_le_refocusMass : 1 ≤ refocusMass U k n :=
  le_add_of_nonneg_right (sum_nonneg fun _ _ => sum_nonneg fun _ _ => refocus_nonneg U _ _ _)

lemma pivotFloor_pos : 0 < pivotFloor U k n := by
  unfold pivotFloor
  rw [lt_min'_iff]
  intro x hx
  rcases mem_insert.mp hx with rfl | hx
  · exact one_pos
  · obtain ⟨j, hj, rfl⟩ := mem_image.mp hx
    exact (mem_filter.mp hj).2

lemma pivotFloor_le_one : pivotFloor U k n ≤ 1 :=
  min'_le _ _ (mem_insert_self _ _)

lemma pivotFloor_le_pivot (hj : j < k) (hp : 0 < pivot U n j) : pivotFloor U k n ≤ pivot U n j :=
  min'_le _ _ (mem_insert_of_mem (mem_image_of_mem _ (mem_filter.mpr ⟨mem_range.mpr hj, hp⟩)))

lemma one_le_size : 1 ≤ size U k n := by
  rw [size, le_div_iff₀ pivotFloor_pos, one_mul]
  exact pivotFloor_le_one.trans one_le_refocusMass

lemma refocusMass_le_size : refocusMass U k n ≤ size U k n := by
  rw [size, le_div_iff₀ pivotFloor_pos]
  exact mul_le_of_le_one_right (zero_le_one.trans one_le_refocusMass) pivotFloor_le_one

lemma inv_pivotFloor_le_size : (pivotFloor U k n)⁻¹ ≤ size U k n := by
  rw [size, inv_eq_one_div]
  exact div_le_div_of_nonneg_right one_le_refocusMass pivotFloor_pos.le

lemma inv_sqrt_pivotFloor_le_size : (√(pivotFloor U k n))⁻¹ ≤ size U k n := by
  have hp := pivotFloor_pos (U := U) (k := k) (n := n)
  have hs : pivotFloor U k n ≤ √(pivotFloor U k n) :=
    Real.le_sqrt_of_sq_le (by nlinarith [pivotFloor_le_one (U := U) (k := k) (n := n)])
  exact (inv_anti₀ hp hs).trans inv_pivotFloor_le_size

lemma one_le_size_mul_pivot (hj : j < k) (hp : 0 < pivot U n j) : 1 ≤ size U k n * pivot U n j := by
  rw [size, div_mul_eq_mul_div, le_div_iff₀ pivotFloor_pos, one_mul]
  exact (pivotFloor_le_pivot hj hp).trans (le_mul_of_one_le_left hp.le one_le_refocusMass)

omit [DecidableEq C] in
lemma refocusSum_le_mass {t : ℕ} (hk : j < k) (ht : t < j) : U.refocusSum n j t ≤ refocusMass U k n := by
  have h1 : U.refocusSum n j t ≤ ∑ t ∈ range j, U.refocusSum n j t :=
    single_le_sum (f := fun t => U.refocusSum n j t) (fun _ _ => refocus_nonneg U _ _ _) (mem_range.mpr ht)
  have h2 : ∑ t ∈ range j, U.refocusSum n j t ≤ ∑ j ∈ range k, ∑ t ∈ range j, U.refocusSum n j t :=
    single_le_sum (f := fun j => ∑ t ∈ range j, U.refocusSum n j t)
      (fun _ _ => sum_nonneg fun _ _ => refocus_nonneg U _ _ _) (mem_range.mpr hk)
  exact (h1.trans h2).trans (le_add_of_nonneg_left zero_le_one)

lemma refocusSum_le_size {t : ℕ} (hk : j < k) (ht : t < j) : U.refocusSum n j t ≤ size U k n :=
  (refocusSum_le_mass hk ht).trans refocusMass_le_size

lemma refocusMass_mono {k' : ℕ} (hk : k ≤ k') : refocusMass U k n ≤ refocusMass U k' n :=
  add_le_add le_rfl (sum_le_sum_of_subset_of_nonneg (range_mono hk)
    fun _ _ _ => sum_nonneg fun _ _ => refocus_nonneg U _ _ _)

lemma size_mono {k' : ℕ} (hk : k ≤ k') : size U k n ≤ size U k' n := by
  have hf : pivotFloor U k' n ≤ pivotFloor U k n := by
    unfold pivotFloor
    refine le_min' _ _ _ fun x hx => min'_le _ _ ?_
    rcases mem_insert.mp hx with rfl | hx
    · exact mem_insert_self _ _
    · obtain ⟨j, hj, rfl⟩ := mem_image.mp hx
      obtain ⟨hj, hp⟩ := mem_filter.mp hj
      exact mem_insert_of_mem (mem_image_of_mem _ (mem_filter.mpr ⟨mem_range.mpr
        ((mem_range.mp hj).trans_le hk), hp⟩))
  exact div_le_div₀ (zero_le_one.trans one_le_refocusMass) (refocusMass_mono hk) pivotFloor_pos hf

lemma pivotFloor_succ {δ : ℝ} (hδ : 0 < pivot U n k → δ ≤ pivot U n k) :
    min (pivotFloor U k n) δ ≤ pivotFloor U (k+1) n := by
  unfold pivotFloor
  refine le_min' _ _ _ fun x hx => ?_
  rcases mem_insert.mp hx with rfl | hx
  · exact (min_le_left _ _).trans pivotFloor_le_one
  · obtain ⟨j, hj, rfl⟩ := mem_image.mp hx
    obtain ⟨hj, hp⟩ := mem_filter.mp hj
    rcases Nat.lt_succ_iff_lt_or_eq.mp (mem_range.mp hj) with hj | rfl
    · exact (min_le_left _ _).trans (pivotFloor_le_pivot hj hp)
    · exact (min_le_right _ _).trans (hδ hp)

end TensorEngine.DyckTracking
