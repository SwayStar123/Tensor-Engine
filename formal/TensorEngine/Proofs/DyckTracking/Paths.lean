/- The finite horizon is essential: the matrix and orientation streams have an arbitrary infinite padding. -/
import TensorEngine.Proofs.DyckRegion.PathSum

open Finset Real
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback.VarDim Programs VardimReal VardimReal.Forward

variable {C : Type} {M k K : ℕ} (U : Usage C M)

/-- Simplicity on the executed prefix, not on the unused padding. -/
def simplePrefix (K : ℕ) := Set.InjOn (cls U.skeleton.mat U.skeleton.tr) (Set.Iio K)

/-- The region tests every refocusing tree ending before the horizon. -/
def DyckRegion (K : ℕ) (R : ℝ) : Set (PosProfile C) :=
  {n | ∀ k < K, ∀ t, ∀ T : Refocusing U k t, T.monomial U n ≤ R}

/-- Weight transferred to j by integrating coordinate k. -/
def transfer (n : PosProfile C) (k j : ℕ) : ℝ :=
  ∑ r ∈ U.partners k, if j ∈ U.reads r then U.refocusSum n k r else 0

def budget (n : PosProfile C) (k t : ℕ) (w : ℕ → ℝ) : ℝ :=
  ∑ j ∈ range k, U.pathWeight n t j * w j

lemma refocus_nonneg (n : PosProfile C) (k t) : 0 ≤ U.refocusSum n k t := by
  refine sum_nonneg fun T _ => List.prod_nonneg fun x hx => ?_
  obtain ⟨_,_,rfl⟩ := List.mem_map.mp hx
  exact sqrt_nonneg _

lemma path_nonneg (n : PosProfile C) (t j) : 0 ≤ U.pathWeight n t j := by
  induction j using Nat.strong_induction_on with
  | _ j ih =>
    rw [Usage.pathWeight_rec]
    refine add_nonneg (by split <;> simp) (sum_nonneg fun r hr => mul_nonneg (refocus_nonneg _ _ _ _)
      (sum_nonneg fun v hv => ih v ((U.causal _ _ hv).1.trans (U.mem_partners.mp hr).1)))

lemma budget_nonneg (n : PosProfile C) (k t) {w : ℕ → ℝ} (hw : ∀ i, 0 ≤ w i) :
    0 ≤ budget U n k t w :=
  sum_nonneg fun i _ => mul_nonneg (path_nonneg _ _ _ _) (hw i)

lemma budget_mono (n : PosProfile C) (k t) {w w' : ℕ → ℝ} (h : ∀ j, w j ≤ w' j) :
    budget U n k t w ≤ budget U n k t w' :=
  sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (h j) (path_nonneg _ _ _ _)

lemma budget_step (n : PosProfile C) {t : ℕ} (ht : t < k) (w : ℕ → ℝ) :
    budget U n k t (fun j => w j + transfer U n k j * w k) = budget U n (k+1) t w := by
  have he : ∑ j ∈ range k, U.pathWeight n t j * transfer U n k j = U.pathWeight n t k := by
    rw [U.pathWeight_rec n t k, ite_eq_right ht.ne', zero_add]
    simp only [transfer, mul_sum]
    rw [sum_comm]
    apply sum_congr rfl
    intro r hr
    have hsub : U.reads r ⊆ range k :=
      fun j hj => mem_range.mpr ((U.causal r j hj).1.trans (U.mem_partners.mp hr).1)
    rw [← sum_subset hsub]
    · refine sum_congr rfl fun j hj => ?_
      rw [ite_eq_left hj, mul_comm]
    · intro j _ hj
      simp [hj]
  unfold budget
  simp only [sum_range_succ, mul_add, sum_add_distrib, ← mul_assoc, ← sum_mul, he]

lemma budget_last (n : PosProfile C) (k : ℕ) {w : ℕ → ℝ} (hw : ∀ i, 0 ≤ w i) :
    w k ≤ budget U n (k+1) k w := by
  rw [budget, sum_range_succ, U.pathWeight_rec n k k, ite_eq_left rfl]
  refine le_add_of_nonneg_of_le (budget_nonneg U n k k hw) (le_mul_of_one_le_left (hw _) ?_)
  exact le_add_of_nonneg_right (sum_nonneg fun i _ => mul_nonneg (refocus_nonneg _ _ _ _)
    (sum_nonneg fun _ _ => path_nonneg _ _ _ _))

lemma le_budget (n : PosProfile C) {k t : ℕ} (ht : t < k) {w : ℕ → ℝ} (hw : ∀ i, 0 ≤ w i) :
    w t ≤ budget U n k t w :=
  (budget_last U n t hw).trans (sum_le_sum_of_subset_of_nonneg (range_mono ht)
    fun j _ _ => mul_nonneg (path_nonneg _ _ _ _) (hw j))

lemma partner_unique (h : simplePrefix U K) (hk : k < K) {t : ℕ} (ht : U.Opp t k) :
    U.partners k = {t} := by
  ext j
  rw [U.mem_partners, mem_singleton]
  exact ⟨fun hj => h (hj.1.trans hk) (ht.1.trans hk) (hj.2.trans ht.2.symm), fun he => he.symm ▸ ht⟩

lemma partner_first (h : simplePrefix U K) (hk : k < K) {t : ℕ} (ht : U.Opp t k) :
    U.partners t = ∅ := by
  refine eq_empty_of_forall_notMem fun j hj => ?_
  have h' := U.mem_partners.mp hj
  obtain ⟨hm,ht'⟩ := (cls_eq_opp_iff _ _).mp ht.2
  obtain ⟨hm',ht''⟩ := (cls_eq_opp_iff _ _).mp h'.2
  have hjk := h'.1.trans ht.1
  apply hjk.ne
  apply h (hjk.trans hk) hk
  refine (cls_eq_iff _ _).mpr ⟨hm'.trans hm, ?_⟩
  exact Bool.eq_iff_iff.mpr (by grind)

end TensorEngine.DyckTracking
