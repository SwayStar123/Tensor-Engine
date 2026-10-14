/- Semantics of the model's exponent vectors (`TensorEngine/Rules/Exp.lean`): coordinates (`Exp.get`) of every
   operation, and the real exponent of a vector along a ray of growth.

   A scale family grows every axis a as N^(r a) (rates r a ≥ 0); an exponent vector e then has the real exponent
   `val A r e = Σ_{a ∈ A} e.get a * r a` over a finite set A of axes (any A containing the axes in play; the lemmas
   hold for every A). Everything is proved from `get_build` (the coordinates of a canonical vector), never from the
   list structure. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Finset.Basic
import Mathlib.Data.String.Basic
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import Mathlib.Algebra.Order.Archimedean.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import TensorEngine.Rules.Exp

namespace TensorEngine.Rules

namespace Exp

theorem get_nil (a : String) : get [] a = 0 := rfl

theorem get_cons (p : String × Rat) (e : Exp) (a : String) :
    get (p :: e) a = if p.1 = a then p.2 else get e a := by
  unfold get
  by_cases h : p.1 = a <;> simp [h]

/-- The coordinates of a filtered list: the key lemma behind `get_build`. -/
theorem get_filterMap (L : List String) (v : String → Rat) (x : String) :
    get (L.filterMap fun a => if v a == 0 then none else some (a, v a)) x = if x ∈ L then v x else 0 := by
  induction L with
  | nil => simp [get_nil]
  | cons a L ih =>
    by_cases hv : v a = 0
    · simp only [List.filterMap_cons, hv, beq_self_eq_true, ite_true, ih, List.mem_cons]
      by_cases hx : x = a
      · subst hx; simp [hv]
      · simp [hx]
    · have : (v a == 0) = false := by simpa using hv
      simp only [List.filterMap_cons, this, Bool.false_eq_true, ite_false, get_cons, ih, List.mem_cons]
      by_cases hx : a = x
      · subst hx; simp
      · simp [hx, Ne.symm hx]

theorem perm_insertSorted (a : String) : ∀ l : List String, (insertSorted a l).Perm (a :: l)
  | [] => List.Perm.refl _
  | b :: bs => by
    unfold insertSorted
    split
    · exact ((perm_insertSorted a bs).cons b).trans (List.Perm.swap a b bs)
    · exact List.Perm.refl _

theorem perm_isort : ∀ l : List String, (isort l).Perm l
  | [] => List.Perm.refl _
  | a :: as => (perm_insertSorted a (isort as)).trans ((perm_isort as).cons a)

theorem sorted_insertSorted (a : String) :
    ∀ l : List String, l.Pairwise (· ≤ ·) → (insertSorted a l).Pairwise (· ≤ ·)
  | [] => fun _ => List.pairwise_singleton _ a
  | b :: bs => fun h => by
    unfold insertSorted
    split
    · rename_i hba
      have hba' : b < a := by simpa using hba
      refine List.pairwise_cons.2 ⟨?_, sorted_insertSorted a bs h.of_cons⟩
      intro c hc
      rcases List.mem_cons.mp ((perm_insertSorted a bs).subset hc) with rfl | hc
      · exact le_of_lt hba'
      · exact (List.pairwise_cons.1 h).1 c hc
    · rename_i hba
      have hab : a ≤ b := not_lt.1 (fun h' => hba (decide_eq_true h'))
      refine List.pairwise_cons.2 ⟨?_, h⟩
      intro c hc
      rcases List.mem_cons.mp hc with rfl | hc
      · exact hab
      · exact le_trans hab ((List.pairwise_cons.1 h).1 c hc)

theorem sorted_isort : ∀ l : List String, (isort l).Pairwise (· ≤ ·)
  | [] => List.Pairwise.nil
  | a :: as => sorted_insertSorted a _ (sorted_isort as)

/-- The kernel-reducible sort equals the previous merge sort (both sort the same duplicate-free list by `≤`). -/
theorem sortAxes_eq_merge (L : List String) : sortAxes L = sortAxesMerge L := by
  unfold sortAxes sortAxesMerge
  have hm := List.pairwise_mergeSort (le := fun a b : String => !decide (b < a))
    (fun a b c hab hbc => by
      simp only [Bool.not_eq_eq_eq_not, Bool.not_true, decide_eq_false_iff_not, not_lt] at *
      exact le_trans hab hbc)
    (fun a b => by
      by_cases h : b < a
      · simp [h, le_of_lt h, not_lt.2 (le_of_lt h)]
      · simp [h])
    L.eraseDups
  refine List.Perm.eq_of_pairwise' (r := (· ≤ ·)) (sorted_isort _) ?_
    ((perm_isort _).trans (List.mergeSort_perm _ _).symm)
  exact hm.imp fun {a b} h => not_lt.1 fun h' => by rw [decide_eq_true h'] at h; exact absurd h (by decide)

theorem mem_sortAxes (L : List String) (x : String) : x ∈ sortAxes L ↔ x ∈ L := by
  unfold sortAxes
  rw [(perm_isort _).mem_iff, List.mem_eraseDups]

theorem get_build (L : List String) (f : String → Rat) (x : String) :
    get (build L f) x = if x ∈ L then f x else 0 := by
  unfold build
  rw [get_filterMap]
  simp only [mem_sortAxes]

theorem get_eq_zero_of_not_mem (e : Exp) (x : String) (h : x ∉ e.axes) : get e x = 0 := by
  induction e with
  | nil => rfl
  | cons p e ih =>
    simp only [axes, List.map_cons, List.mem_cons, not_or] at h
    rw [get_cons]; simp only [show ¬ p.1 = x from Ne.symm h.1, ↓reduceIte]
    exact ih h.2

theorem get_combine (op : Rat → Rat → Rat) (h0 : op 0 0 = 0) (e g : Exp) (x : String) :
    get (combine op e g) x = op (get e x) (get g x) := by
  unfold combine
  rw [get_build]
  split_ifs with hx
  · rfl
  · simp only [List.mem_append, not_or] at hx
    rw [get_eq_zero_of_not_mem e x hx.1, get_eq_zero_of_not_mem g x hx.2, h0]

@[simp] theorem get_one (x : String) : get one x = 0 := rfl

@[simp] theorem get_add (e g : Exp) (x : String) : get (add e g) x = get e x + get g x :=
  get_combine _ (by simp) e g x

@[simp] theorem get_sub (e g : Exp) (x : String) : get (sub e g) x = get e x - get g x :=
  get_combine _ (by simp) e g x

@[simp] theorem get_max (e g : Exp) (x : String) : get (Exp.max e g) x = Max.max (get e x) (get g x) := by
  unfold Exp.max
  rw [get_combine _ (by simp)]
  split_ifs with h
  · exact (max_eq_right h).symm
  · exact (max_eq_left (le_of_lt (not_le.mp h))).symm

@[simp] theorem get_min (e g : Exp) (x : String) : get (Exp.min e g) x = Min.min (get e x) (get g x) := by
  unfold Exp.min
  rw [get_combine _ (by simp)]
  split_ifs with h
  · exact (min_eq_left h).symm
  · exact (min_eq_right (le_of_lt (not_le.mp h))).symm

@[simp] theorem get_smul (k : Rat) (e : Exp) (x : String) : get (smul k e) x = k * get e x := by
  unfold smul
  rw [get_build]
  split_ifs with hx
  · rfl
  · rw [get_eq_zero_of_not_mem e x hx, mul_zero]

@[simp] theorem get_neg (e : Exp) (x : String) : get (neg e) x = - get e x := by
  simp [neg]

theorem le_true_iff (e g : Exp) : e.le g = true ↔ ∀ x, get e x ≤ get g x := by
  unfold le
  rw [List.all_eq_true]
  constructor
  · intro h x
    by_cases hx : x ∈ e.axes ++ g.axes
    · simpa using h x hx
    · simp only [List.mem_append, not_or] at hx
      rw [get_eq_zero_of_not_mem e x hx.1, get_eq_zero_of_not_mem g x hx.2]
  · intro h x _
    simpa using h x

/-- Every term of a list is below its `maxList` on every axis. -/
theorem le_maxList {ts : List Exp} {m : Exp} (h : maxList ts = some m) :
    ∀ t ∈ ts, ∀ x, get t x ≤ get m x := by
  cases ts with
  | nil => simp [maxList] at h
  | cons e es =>
    simp only [maxList, Option.some.injEq] at h
    subst h
    have key : ∀ (es : List Exp) (acc : Exp), (∀ x, get acc x ≤ get (es.foldl Exp.max acc) x) ∧
        ∀ t ∈ es, ∀ x, get t x ≤ get (es.foldl Exp.max acc) x := by
      intro es
      induction es with
      | nil => simp
      | cons f fs ih =>
        intro acc
        simp only [List.foldl_cons, List.mem_cons, forall_eq_or_imp]
        obtain ⟨h1, h2⟩ := ih (Exp.max acc f)
        refine ⟨fun x => le_trans ?_ (h1 x), fun x => le_trans ?_ (h1 x), h2⟩
        · rw [get_max]; exact le_max_left _ _
        · rw [get_max]; exact le_max_right _ _
    intro t ht x
    simp only [List.mem_cons] at ht
    rcases ht with rfl | ht
    · exact (key es t).1 x
    · exact (key es e).2 t ht x

/-- The real exponent of `e` along rates `r` over the axes `A`. -/
noncomputable def val (A : Finset String) (r : String → ℝ) (e : Exp) : ℝ := ∑ a ∈ A, (get e a : ℝ) * r a

variable (A : Finset String) (r : String → ℝ)

@[simp] theorem val_one : val A r one = 0 := by simp [val]

@[simp] theorem val_add (e g : Exp) : val A r (add e g) = val A r e + val A r g := by
  simp [val, add_mul, Finset.sum_add_distrib]

@[simp] theorem val_sub (e g : Exp) : val A r (sub e g) = val A r e - val A r g := by
  simp [val, sub_mul, Finset.sum_sub_distrib]

@[simp] theorem val_smul (k : Rat) (e : Exp) : val A r (smul k e) = k * val A r e := by
  simp [val, Finset.mul_sum, mul_assoc]

@[simp] theorem val_neg (e : Exp) : val A r (neg e) = - val A r e := by
  simp [neg]

theorem val_mono (hr : ∀ a, 0 ≤ r a) {e g : Exp} (h : ∀ x, get e x ≤ get g x) : val A r e ≤ val A r g := by
  unfold val
  refine Finset.sum_le_sum fun a _ => mul_le_mul_of_nonneg_right ?_ (hr a)
  exact_mod_cast h a

theorem val_le_max_left (hr : ∀ a, 0 ≤ r a) (e g : Exp) : val A r e ≤ val A r (Exp.max e g) :=
  val_mono A r hr fun x => by rw [get_max]; exact le_max_left _ _

theorem val_le_max_right (hr : ∀ a, 0 ≤ r a) (e g : Exp) : val A r g ≤ val A r (Exp.max e g) :=
  val_mono A r hr fun x => by rw [get_max]; exact le_max_right _ _

theorem val_le_maxList (hr : ∀ a, 0 ≤ r a) {ts : List Exp} {m : Exp} (h : maxList ts = some m) :
    ∀ t ∈ ts, val A r t ≤ val A r m :=
  fun t ht => val_mono A r hr (le_maxList h t ht)

end Exp

end TensorEngine.Rules
