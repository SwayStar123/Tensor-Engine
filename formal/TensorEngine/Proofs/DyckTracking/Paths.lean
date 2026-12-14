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

/-- The region tests every refocusing tree ending before the horizon; at `R = ⊤` it is every profile. -/
def DyckRegion (K : ℕ) (R : WithTop ℝ) : Set (PosProfile C) :=
  {n | ∀ k < K, ∀ t, ∀ T : Refocusing U k t, ((T.monomial U n : ℝ) : WithTop ℝ) ≤ R}

/-- Weight `s k r` passed to every read of the partner `r` of coordinate `k`. -/
def transferWith (s : ℕ → ℕ → ℝ) (k j : ℕ) : ℝ :=
  ∑ r ∈ U.partners k, if j ∈ U.reads r then s k r else 0

/-- Weight transferred to j by integrating coordinate k. -/
def transfer (n : PosProfile C) : ℕ → ℕ → ℝ := transferWith U (U.refocusSum n)

/-- Path weight to `t` through the transition weights `bw`: one at `t`, plus what earlier coordinates pass on. -/
def pathW (bw : ℕ → ℕ → ℝ) (t : ℕ) : ℕ → ℝ
  | k => (if k = t then 1 else 0) + ∑ j : Fin k, pathW bw t j * bw k j

lemma pathW_rec (bw : ℕ → ℕ → ℝ) (t k : ℕ) :
    pathW bw t k = (if k = t then 1 else 0) + ∑ j ∈ range k, pathW bw t j * bw k j := by
  rw [pathW, Fin.sum_univ_eq_sum_range fun j => pathW bw t j * bw k j]

/-- The budget of weights `w` at prefix `k` for first use `t`, through the transition weights `bw`. -/
def wbudget (bw : ℕ → ℕ → ℝ) (k t : ℕ) (w : ℕ → ℝ) : ℝ :=
  ∑ j ∈ range k, pathW bw t j * w j

section Generic

variable {bw : ℕ → ℕ → ℝ} {t k : ℕ}

lemma pathW_nonneg (hb : ∀ k' ≤ k, ∀ j, 0 ≤ bw k' j) : 0 ≤ pathW bw t k := by
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    rw [pathW_rec]
    exact add_nonneg (by split <;> simp) (sum_nonneg fun j hj => mul_nonneg
      (ih j (mem_range.mp hj) fun k' hk' => hb k' (hk'.trans (mem_range.mp hj).le)) (hb k le_rfl j))

lemma wbudget_nonneg (hb : ∀ k' < k, ∀ j, 0 ≤ bw k' j) {w : ℕ → ℝ} (hw : ∀ i, 0 ≤ w i) :
    0 ≤ wbudget bw k t w :=
  sum_nonneg fun i hi => mul_nonneg (pathW_nonneg fun k' hk' => hb k' (hk'.trans_lt (mem_range.mp hi))) (hw i)

lemma wbudget_mono (hb : ∀ k' < k, ∀ j, 0 ≤ bw k' j) {w w' : ℕ → ℝ} (h : ∀ j, w j ≤ w' j) :
    wbudget bw k t w ≤ wbudget bw k t w' :=
  sum_le_sum fun j hj => mul_le_mul_of_nonneg_left (h j)
    (pathW_nonneg fun k' hk' => hb k' (hk'.trans_lt (mem_range.mp hj)))

lemma wbudget_step (ht : t < k) (w : ℕ → ℝ) :
    wbudget bw k t (fun j => w j + bw k j * w k) = wbudget bw (k+1) t w := by
  have he : ∑ j ∈ range k, pathW bw t j * bw k j = pathW bw t k := by
    rw [pathW_rec bw t k, ite_eq_right ht.ne', zero_add]
  unfold wbudget
  simp only [mul_add, sum_add_distrib]
  rw [sum_range_succ _ k, ← he, sum_mul]
  simp only [mul_assoc]

lemma wbudget_last (hb : ∀ k' ≤ k, ∀ j, 0 ≤ bw k' j) {w : ℕ → ℝ} (hw : ∀ i, 0 ≤ w i) :
    w k ≤ wbudget bw (k+1) k w := by
  have h0 : 0 ≤ wbudget bw k k w := wbudget_nonneg (fun k' hk' => hb k' hk'.le) hw
  have h1 : 1 ≤ pathW bw k k := by
    rw [pathW_rec, ite_eq_left rfl]
    exact le_add_of_nonneg_right (sum_nonneg fun j hj => mul_nonneg
      (pathW_nonneg fun k' hk' => hb k' (hk'.trans (mem_range.mp hj).le)) (hb k le_rfl j))
  rw [wbudget, sum_range_succ]
  exact le_add_of_nonneg_of_le h0 (le_mul_of_one_le_left (hw _) h1)

lemma le_wbudget (hb : ∀ k' < k, ∀ j, 0 ≤ bw k' j) (ht : t < k) {w : ℕ → ℝ} (hw : ∀ i, 0 ≤ w i) :
    w t ≤ wbudget bw k t w :=
  (wbudget_last (fun k' hk' => hb k' (hk'.trans_lt ht)) hw).trans
    (sum_le_sum_of_subset_of_nonneg (range_mono ht) fun j hj _ => mul_nonneg
      (pathW_nonneg fun k' hk' => hb k' (hk'.trans_lt (mem_range.mp hj))) (hw j))

end Generic

lemma refocus_nonneg (n : PosProfile C) (k t) : 0 ≤ U.refocusSum n k t := by
  refine sum_nonneg fun T _ => List.prod_nonneg fun x hx => ?_
  obtain ⟨_,_,rfl⟩ := List.mem_map.mp hx
  exact sqrt_nonneg _

lemma transferWith_nonneg {s : ℕ → ℕ → ℝ} (hs : ∀ k r, 0 ≤ s k r) (k j : ℕ) : 0 ≤ transferWith U s k j :=
  sum_nonneg fun r _ => by split <;> simp [hs]

lemma transfer_nonneg (n : PosProfile C) (k j : ℕ) : 0 ≤ transfer U n k j :=
  transferWith_nonneg U (refocus_nonneg U n) k j

/-- The one-step weight passed to `j` equals the path weights read through the partners. -/
lemma transfer_pathWeight (n : PosProfile C) (t k : ℕ) :
    ∑ j ∈ range k, U.pathWeight n t j * transfer U n k j =
      ∑ r ∈ U.partners k, U.refocusSum n k r * ∑ w ∈ U.reads r, U.pathWeight n t w := by
  simp only [transfer, transferWith, mul_sum]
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

/-- The population path weights are the path weights through `transfer`. -/
lemma pathW_transfer (n : PosProfile C) (t : ℕ) : pathW (transfer U n) t = U.pathWeight n t := by
  funext k
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    rw [pathW_rec, U.pathWeight_rec, ← transfer_pathWeight]
    exact congrArg _ (sum_congr rfl fun j hj => by rw [ih j (mem_range.mp hj)])

/-- The population budget: the generic budget through `transfer`. -/
abbrev budget (n : PosProfile C) : ℕ → ℕ → (ℕ → ℝ) → ℝ := wbudget (transfer U n)

lemma budget_eq (n : PosProfile C) (k t : ℕ) (w : ℕ → ℝ) :
    budget U n k t w = ∑ j ∈ range k, U.pathWeight n t j * w j := by
  rw [budget, wbudget, pathW_transfer]

lemma path_nonneg (n : PosProfile C) (t j) : 0 ≤ U.pathWeight n t j :=
  pathW_transfer U n t ▸ pathW_nonneg fun _ _ _ => transfer_nonneg U n _ _

lemma budget_nonneg (n : PosProfile C) (k t) {w : ℕ → ℝ} (hw : ∀ i, 0 ≤ w i) : 0 ≤ budget U n k t w :=
  wbudget_nonneg (fun _ _ _ => transfer_nonneg U n _ _) hw

lemma budget_step (n : PosProfile C) {t : ℕ} (ht : t < k) (w : ℕ → ℝ) :
    budget U n k t (fun j => w j + transfer U n k j * w k) = budget U n (k+1) t w :=
  wbudget_step ht w

lemma budget_last (n : PosProfile C) (k : ℕ) {w : ℕ → ℝ} (hw : ∀ i, 0 ≤ w i) : w k ≤ budget U n (k+1) k w :=
  wbudget_last (fun _ _ _ => transfer_nonneg U n _ _) hw

/-- An opposite pair shares classes crosswise. -/
lemma opp_classes {C : Type} {M t k : ℕ} {U : Usage C M} (h : U.Opp t k) :
    U.skeleton.inputClass t = U.skeleton.outputClass k ∧ U.skeleton.outputClass t = U.skeleton.inputClass k := by
  obtain ⟨hm, ht⟩ := (cls_eq_opp_iff _ _).mp h.2
  cases h₁ : U.skeleton.tr t <;> cases h₂ : U.skeleton.tr k <;> simp_all [inputClass_eq, outputClass_eq]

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
