/- The count arithmetic the read analysis's certainty rests on (`Proofs/Core/Reads.lean` gives the model). -/
import Mathlib.Algebra.Order.BigOperators.GroupWithZero.List
import Mathlib.Algebra.Order.BigOperators.Group.List
import Mathlib.Algebra.Order.Ring.Int
import TensorEngine.Proofs.Core.Reads

namespace TensorEngine.Core.Reads

/-! ### The count arithmetic -/

/-- Count induction also reaches the expressions stored in argument lists. -/
theorem countInd {P : CExpr → Prop}
    (step : ∀ e, (∀ a, sizeOf a < sizeOf e → P a) → P e) (e : CExpr) : P e :=
  step e fun a _ => countInd step a
termination_by sizeOf e

private theorem not_free_iff (e : CExpr) : e.free = false ↔ ∀ i, i ∉ e.leaves := by
  simp [CExpr.free, List.isEmpty_iff, List.eq_nil_iff_forall_not_mem]

private theorem free_list_iff (as : List CExpr) :
    ((as.flatMap CExpr.leaves).eraseDups.isEmpty = true) ↔ ∀ a ∈ as, a.free = false := by
  simp only [List.isEmpty_iff, List.eq_nil_iff_forall_not_mem, List.mem_eraseDups,
    List.mem_flatMap, not_free_iff]
  exact ⟨fun h a ha i hi => h i ⟨a, ha, hi⟩, fun h i ⟨a, ha, hi⟩ => h a ha i hi⟩

private theorem add_not_free (as : List CExpr) :
    (CExpr.add as).free = false ↔ ∀ a ∈ as, a.free = false := by
  simpa [CExpr.free, CExpr.leaves] using free_list_iff as

private theorem mul_not_free (as : List CExpr) :
    (CExpr.mul as).free = false ↔ ∀ a ∈ as, a.free = false := by
  simpa [CExpr.free, CExpr.leaves] using free_list_iff as

private theorem div_not_free (a b : CExpr) :
    (CExpr.floordiv a b).free = false ↔ a.free = false ∧ b.free = false := by
  simp only [not_free_iff, CExpr.leaves, List.mem_eraseDups, List.mem_append, not_or]
  exact forall_and

private theorem slice_free (s : CExpr) (a b c : Option Int) :
    (CExpr.slice s a b c).free = s.free := by simp [CExpr.free, CExpr.leaves]

private theorem mapM_some_map {α β : Type} {l : List α} {f : α → Option β} {g : α → β}
    (h : ∀ a ∈ l, f a = some (g a)) : l.mapM f = some (l.map g) := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    rw [List.mapM_cons, h a (by simp), ih (fun x hx => h x (by simp [hx]))]
    rfl

private theorem mapM_some_forall₂ {α β : Type} {l : List α} {f : α → Option β}
    {vs : List β} (h : l.mapM f = some vs) : List.Forall₂ (fun a v => f a = some v) l vs := by
  induction l generalizing vs with
  | nil =>
    have : [] = vs := Option.some.inj h
    subst vs
    exact .nil
  | cons a l ih =>
    rw [List.mapM_cons] at h
    cases ha : f a with
    | none => simp [ha] at h
    | some v =>
      cases hl : l.mapM f with
      | none => simp [ha, hl] at h
      | some vl =>
        have : v :: vl = vs := by simpa [ha, hl] using h
        subst vs
        exact .cons ha (ih hl)

private theorem mapM_value_of_exact {as : List CExpr} {ρ : String → Int} {vs : List Int}
    (h : as.mapM CExpr.exact = some vs)
    (ih : ∀ a ∈ as, ∀ {v}, a.exact = some v → a.valueWith ρ = v) :
    as.map (CExpr.valueWith ρ) = vs := by
  have hh := mapM_some_forall₂ h
  clear h
  induction hh with
  | nil => rfl
  | @cons a v as vs ha _ ht =>
    simp [ih a (by simp) ha, ht (fun x hx => ih x (by simp [hx]))]

private theorem exact_value {e : CExpr} {v : Int} (h : e.exact = some v) (ρ : String → Int) :
    e.valueWith ρ = v := by
  induction e using countInd generalizing v with
  | step e ih =>
    cases e with
    | const | dim | leaf | other => simp_all [CExpr.exact, CExpr.valueWith]
    | add as | mul as | max as | min as =>
      have recList : ∀ {vs}, as.mapM CExpr.exact = some vs → as.map (CExpr.valueWith ρ) = vs :=
        fun hm => mapM_value_of_exact hm fun a ha _ hv =>
          ih a (by have := List.sizeOf_lt_of_mem ha; simp; omega) hv
      cases hm : as.mapM CExpr.exact with
      | none => simp [CExpr.exact, hm] at h
      | some vs =>
        simp only [CExpr.valueWith, recList hm]
        first
        | simpa [CExpr.exact, hm] using h
        | cases vs
          · simp [CExpr.exact, hm] at h
          · simpa [CExpr.exact, hm] using h
    | floordiv a b =>
      simp only [CExpr.exact] at h
      split at h <;> rename_i ha hb
      · simp only [Option.some.injEq] at h
        simpa [CExpr.valueWith, ih a (by simp; omega) ha, ih b (by simp) hb] using h
      · simp_all
    | slice e a b c =>
      simp only [CExpr.exact] at h
      cases he : e.exact with
      | none => simp [he] at h
      | some x =>
        simpa [he, CExpr.valueWith, ih e (by simp; omega) he] using h

private theorem add_class {as : List CExpr} (h : (CExpr.add as).inClass = true) :
    ∀ a ∈ as, a.inClass = true := by simpa [CExpr.inClass, List.all_eq_true] using h

private theorem mul_class {as : List CExpr} (h : (CExpr.mul as).inClass = true) :
    (as.filter CExpr.free).length ≤ 1 ∧ ∀ a ∈ as,
      (a.free = true → a.inClass = true) ∧ (a.free = false → ∃ v, a.exact = some v ∧ 0 ≤ v) := by
  simp only [CExpr.inClass, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_map,
    forall_exists_index, and_imp, forall_apply_eq_imp_iff₂] at h
  refine ⟨h.1, fun a ha => ?_⟩
  have hh := h.2 a ha
  cases hf : a.free with
  | false => cases he : a.exact <;> simp_all
  | true => simpa [hf] using hh

private theorem div_class {a b : CExpr} (h : (CExpr.floordiv a b).inClass = true) :
    a.inClass = true ∧ b.free = false ∧ ∃ v, b.exact = some v ∧ 0 < v := by
  cases hb : b.exact <;> simp_all [CExpr.inClass]

private theorem slice_class {s : CExpr} {a b c : Option Int}
    (h : (CExpr.slice s a b c).inClass = true) :
    s.inClass = true ∧ c.all (0 < ·) = true ∧
      (∀ x y, a = some x → b = some y → x < 0 → y < 0) := by
  unfold CExpr.inClass at h
  simp only [Bool.and_eq_true] at h
  obtain ⟨⟨hc, hab⟩, hs⟩ := h
  refine ⟨hs, hc, ?_⟩
  rintro x y rfl rfl hx
  change (!(decide (x < 0) && decide (0 ≤ y))) = true at hab
  simpa [hx] using hab

private theorem exact_of_closed_class {e : CExpr} (h : e.inClass = true) (hf : e.free = false) (ρ : String → Int) :
    e.exact = some (e.valueWith ρ) := by
  induction e using countInd with
  | step e ih =>
    cases e with
    | const | dim => simp [CExpr.exact, CExpr.valueWith]
    | leaf => simp [CExpr.free, CExpr.leaves] at hf
    | max | min | other => simp [CExpr.inClass] at h
    | add as =>
      simp only [CExpr.exact, CExpr.valueWith]
      rw [mapM_some_map fun a ha => ih a (by have := List.sizeOf_lt_of_mem ha; simp; omega)
        (add_class h a ha) (add_not_free as |>.mp hf a ha)]
      rfl
    | mul as =>
      simp only [CExpr.exact, CExpr.valueWith]
      rw [mapM_some_map fun a ha => ?_]
      · rfl
      · obtain ⟨v, hv, _⟩ := (mul_class h).2 a ha |>.2 (mul_not_free as |>.mp hf a ha)
        rw [hv, exact_value hv ρ]
    | floordiv a b =>
      obtain ⟨ha, _, v, hv, _⟩ := div_class h
      simp [CExpr.exact, CExpr.valueWith, hv, exact_value hv ρ,
        ih a (by simp; omega) ha ((div_not_free a b).mp hf).1]
    | slice s a b c =>
      simp [CExpr.exact, CExpr.valueWith,
        ih s (by simp; omega) (slice_class h).1 (by rwa [slice_free] at hf)]

theorem eval_of_inClass {e : CExpr} (h : e.inClass = true) (ρ : String → Int) : e.eval ρ = some (e.valueWith ρ) := by
  induction e using countInd with
  | step e ih =>
    rw [CExpr.eval.eq_def]
    cases hf : e.free
    · simpa [hf] using exact_of_closed_class h hf ρ
    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    cases e with
    | const | dim => simp [CExpr.free, CExpr.leaves] at hf
    | leaf => simp [CExpr.valueWith]
    | max | min | other => simp [CExpr.inClass] at h
    | add as =>
      dsimp only
      rw [mapM_some_map fun a ha => ih a (by have := List.sizeOf_lt_of_mem ha; simp; omega) (add_class h a ha)]
      simp [CExpr.valueWith]
    | mul as =>
      dsimp only
      rw [mapM_some_map (g := CExpr.valueWith ρ)]
      · simp [CExpr.valueWith]
      intro a ha
      obtain ⟨ha', hex⟩ := (mul_class h).2 a ha
      cases hfa : a.free
      · obtain ⟨v, hv, _⟩ := hex hfa
        simp [CExpr.eval.eq_def, hfa, hv, exact_value hv ρ]
      · exact ih a (by have := List.sizeOf_lt_of_mem ha; simp; omega) (ha' hfa)
    | floordiv a b =>
      obtain ⟨ha, hb, v, hv, _⟩ := div_class h
      have eb : b.eval ρ = some v := by simp [CExpr.eval.eq_def, hb, hv]
      simp [CExpr.valueWith, ih a (by simp; omega) ha, eb, exact_value hv ρ]
    | slice s a b c =>
      simp [CExpr.valueWith, ih s (by simp; omega) (slice_class h).1]

/-- For a positive step, clamping determines the nonnegative distance to the stop. -/
private def sliceGap (n : Int) (a b : Option Int) : Int :=
  let len := max n 0
  let clamp (k : Int) := if k < 0 then max (k + len) 0 else min k len
  max 0 ((b.map clamp).getD len - (a.map clamp).getD 0)

private def sliceStep (c : Option Int) : Int :=
  match c with | some 0 | none => 1 | some s => s

private theorem sliceStep_of_pos (c : Option Int) (hs : 0 < c.getD 1) :
    sliceStep c = c.getD 1 := by
  unfold sliceStep
  split <;> simp_all

private theorem sliceLen_of_pos (n : Int) (a b c : Option Int) (hc : c.all (0 < ·) = true) :
    sliceLen n a b c = (sliceGap n a b + c.getD 1 - 1) / c.getD 1 := by
  have hs : 0 < c.getD 1 := by
    cases c with
    | none => decide
    | some s => simpa using hc
  have hi : indices n a b c =
      ((a.map (fun k => if k < 0 then max (k + max n 0) 0 else min k (max n 0))).getD 0,
       (b.map (fun k => if k < 0 then max (k + max n 0) 0 else min k (max n 0))).getD (max n 0),
       c.getD 1) := by
    unfold indices
    dsimp only
    change (if 0 < sliceStep c then (_, _, sliceStep c) else (_, _, sliceStep c)) = _
    rw [sliceStep_of_pos c hs, ite_eq_left hs]
  simp only [sliceLen, hi, ite_eq_left hs, sliceGap]
  generalize (b.map (fun k => if k < 0 then max (k + max n 0) 0 else min k (max n 0))).getD
      (max n 0) -
    (a.map (fun k => if k < 0 then max (k + max n 0) 0 else min k (max n 0))).getD 0 = d
  clear hi
  generalize c.getD 1 = k at hs ⊢
  by_cases hd : 0 ≤ d
  · rw [max_eq_right hd, max_eq_right (Int.ediv_nonneg (by omega) (by omega))]
  · rw [max_eq_left (by omega : d ≤ 0)]
    have hk : (0 + k - 1) / k = 0 := Int.ediv_eq_zero_of_lt (by omega) (by omega)
    rw [hk, max_eq_left]
    have := Int.ediv_le_ediv hs (show d + k - 1 ≤ 0 + k - 1 by omega)
    omega

private theorem sliceGap_mono {n m : Int} (hnm : n ≤ m) {a b : Option Int}
    (hab : ∀ x y, a = some x → b = some y → x < 0 → y < 0) :
    sliceGap n a b ≤ sliceGap m a b := by
  have hlen : max n 0 ≤ max m 0 := max_le_max hnm le_rfl
  have hN : 0 ≤ max n 0 := le_max_right _ _
  unfold sliceGap
  dsimp only
  generalize max n 0 = N at hlen hN ⊢
  generalize max m 0 = M at hlen ⊢
  have hM : 0 ≤ M := hN.trans hlen
  cases a with
  | none =>
    cases b with
    | none => simp; omega
    | some y => by_cases hy : y < 0 <;> simp [hy] <;> omega
  | some x =>
    cases b with
    | none => by_cases hx : x < 0 <;> simp [hx] <;> omega
    | some y =>
      by_cases hx : x < 0
      · have hy := hab x y rfl rfl hx
        simp [hx, hy]
        omega
      · by_cases hy : y < 0 <;> simp [hx, hy] <;> omega

private theorem sliceLen_mono {n m : Int} (hnm : n ≤ m) {a b c : Option Int}
    (hc : c.all (0 < ·) = true)
    (hab : ∀ x y, a = some x → b = some y → x < 0 → y < 0) :
    sliceLen n a b c ≤ sliceLen m a b c := by
  rw [sliceLen_of_pos n a b c hc, sliceLen_of_pos m a b c hc]
  have hs : 0 < c.getD 1 := by
    cases c with
    | none => decide
    | some s => simpa using hc
  have := sliceGap_mono hnm hab
  exact Int.ediv_le_ediv hs (by omega)

private theorem filter_free_tail_nil {as : List CExpr} {a : CExpr}
    (hf : a.free = true) (hle : ((a :: as).filter CExpr.free).length ≤ 1) :
    as.filter CExpr.free = [] := by
  apply List.length_eq_zero_iff.mp
  simp only [List.filter_cons, hf, ite_true, List.length_cons] at hle
  omega

private theorem prod_map_mono {as : List CExpr} {f g : CExpr → Int}
    (hle : ∀ a ∈ as, f a ≤ g a)
    (hfix : ∀ a ∈ as, a.free = false → f a = g a ∧ 0 ≤ f a)
    (hfree : (as.filter CExpr.free).length ≤ 1) :
    (as.map f).prod ≤ (as.map g).prod := by
  induction as with
  | nil => simp
  | cons a as ih =>
    simp only [List.map_cons, List.prod_cons]
    have htail := fun x hx => hfix x (List.mem_cons_of_mem a hx)
    cases hf : a.free with
    | false =>
      obtain ⟨he, hn⟩ := hfix a (by simp) hf
      rw [← he]
      apply mul_le_mul_of_nonneg_left _ hn
      exact ih (fun x hx => hle x (by simp [hx])) htail (by simpa [List.filter_cons, hf] using hfree)
    | true =>
      have hclosed : ∀ x ∈ as, x.free = false := by
        simpa [List.filter_eq_nil_iff] using filter_free_tail_nil hf hfree
      have he : as.map f = as.map g := List.map_inj_left.mpr fun x hx => (htail x hx (hclosed x hx)).1
      rw [← he]
      apply mul_le_mul_of_nonneg_right (hle a (by simp))
      apply List.prod_nonneg
      simpa only [List.mem_map, forall_exists_index, and_imp, forall_apply_eq_imp_iff₂] using
        (fun x hx => (htail x hx (hclosed x hx)).2)

/-- An expression of the class is nondecreasing in every free count. -/
theorem valueWith_mono {e : CExpr} (h : e.inClass = true) {ρ ρ' : String → Int} (hle : ∀ i, ρ i ≤ ρ' i) :
    e.valueWith ρ ≤ e.valueWith ρ' := by
  induction e using countInd with
  | step e ih =>
    cases e with
    | const | dim => simp [CExpr.valueWith]
    | leaf i => simpa [CExpr.valueWith] using hle i
    | min | max | other => simp [CExpr.inClass] at h
    | add as =>
      simp only [CExpr.valueWith]
      exact List.sum_le_sum fun a ha =>
        ih a (by have := List.sizeOf_lt_of_mem ha; simp; omega) (add_class h a ha)
    | mul as =>
      obtain ⟨hfree, hargs⟩ := mul_class h
      simp only [CExpr.valueWith, ← List.prod_eq_foldl]
      refine prod_map_mono (fun a ha => ?_) (fun a ha hf => ?_) hfree
      · cases hf : a.free
        · obtain ⟨_, hv, _⟩ := (hargs a ha).2 hf
          rw [exact_value hv ρ, exact_value hv ρ']
        · exact ih a (by have := List.sizeOf_lt_of_mem ha; simp; omega) ((hargs a ha).1 hf)
      · obtain ⟨_, hv, hn⟩ := (hargs a ha).2 hf
        rw [exact_value hv ρ, exact_value hv ρ']
        exact ⟨rfl, hn⟩
    | floordiv a b =>
      obtain ⟨ha, _, v, hv, hp⟩ := div_class h
      simp only [CExpr.valueWith, exact_value hv ρ, exact_value hv ρ', Int.fdiv_eq_ediv,
        Or.inl (le_of_lt hp), ↓reduceIte, sub_zero]
      exact Int.ediv_le_ediv hp (ih a (by simp; omega) ha)
    | slice s a b c =>
      obtain ⟨hs, hc, hab⟩ := slice_class h
      simpa only [CExpr.valueWith] using
        (sliceLen_mono (a := a) (b := b) (ih s (by simp; omega) hs) hc hab)

private theorem foldl_map_mono {α : Type} (op : Int → Int → Int)
    (hop : ∀ {a b c d}, a ≤ b → c ≤ d → op a c ≤ op b d)
    {f g : α → Int} {as : List α} {x y : Int} (hxy : x ≤ y)
    (h : ∀ a ∈ as, f a ≤ g a) : (as.map f).foldl op x ≤ (as.map g).foldl op y := by
  induction as generalizing x y with
  | nil => exact hxy
  | cons a as ih =>
    simp only [List.map_cons, List.foldl_cons]
    exact ih (hop hxy (h a (by simp))) (fun b hb => h b (by simp [hb]))

private theorem productFloor_spec {as : List CExpr} {m : CExpr} (h : productFloor as = some m) :
    m = .min (as.filter (·.free)) ∧ (∃ a ∈ as, a.free = true) ∧ (∀ a ∈ as, a.free = true → a.inClass = true) ∧
      ∀ a ∈ as, a.free = false → ∃ v, a.exact = some v ∧ 1 ≤ v := by
  unfold productFloor at h
  dsimp only at h
  split at h
  · rename_i hc
    simp only [Option.some.injEq] at h
    simp only [Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, Bool.or_eq_true] at hc
    obtain ⟨⟨hlen, hcls⟩, hfix⟩ := hc
    refine ⟨h.symm, ?_, fun a ha hf => hcls a (List.mem_filter.2 ⟨ha, hf⟩), fun a ha hf => ?_⟩
    · obtain ⟨a, ha⟩ := List.exists_mem_of_length_pos (show 0 < (as.filter (·.free)).length by omega)
      exact ⟨a, (List.mem_filter.1 ha).1, (List.mem_filter.1 ha).2⟩
    · rcases hfix a ha with h1 | h1
      · simp [hf] at h1
      · cases hx : a.exact with
        | none => simp [hx] at h1
        | some v => exact ⟨v, rfl, by simpa [hx] using h1⟩
  · simp at h

private theorem foldl_min_le {l : List Int} {x : Int} : l.foldl min x ≤ x ∧ ∀ y ∈ l, l.foldl min x ≤ y := by
  induction l generalizing x with
  | nil => simp
  | cons b l ih =>
    obtain ⟨h1, h2⟩ := ih (x := min x b)
    exact ⟨h1.trans (min_le_left _ _), fun y hy => by
      rcases List.mem_cons.1 hy with rfl | hy
      · exact h1.trans (min_le_right _ _)
      · exact h2 y hy⟩

private theorem valueWith_min_le {fs : List CExpr} {ρ : String → Int} {a : CExpr} (ha : a ∈ fs) :
    (CExpr.min fs).valueWith ρ ≤ a.valueWith ρ := by
  cases fs with
  | nil => simp at ha
  | cons b fs =>
    simp only [CExpr.valueWith, List.map_cons]
    rcases List.mem_cons.1 ha with rfl | ha
    · exact foldl_min_le.1
    · exact foldl_min_le.2 _ (List.mem_map_of_mem ha)

private theorem foldl_mul_prod (l : List Int) (x : Int) : l.foldl (· * ·) x = x * l.prod := by
  induction l generalizing x with
  | nil => simp
  | cons b l ih => simp [ih, mul_assoc]

private theorem le_prod_of_one_le {l : List Int} (h : ∀ y ∈ l, 1 ≤ y) : 1 ≤ l.prod ∧ ∀ y ∈ l, y ≤ l.prod := by
  induction l with
  | nil => simp
  | cons b l ih =>
    obtain ⟨h1, h2⟩ := ih fun y hy => h y (List.mem_cons_of_mem _ hy)
    have hb := h b List.mem_cons_self
    simp only [List.prod_cons]
    refine ⟨one_le_mul_of_one_le_of_one_le hb h1, fun y hy => ?_⟩
    rcases List.mem_cons.1 hy with rfl | hy
    · exact le_mul_of_one_le_right (by omega) h1
    · exact (h2 y hy).trans (le_mul_of_one_le_left (by omega) hb)

/-- A nonnegative product whose fixed factors are at least 1 is at least one of its free factors. -/
private theorem free_le_prod {as : List CExpr} {f : CExpr → Int} (h0 : ∃ a ∈ as, a.free = true)
    (hfix : ∀ a ∈ as, a.free = false → 1 ≤ f a) (hP : 0 ≤ (as.map f).prod) :
    ∃ a ∈ as, a.free = true ∧ f a ≤ (as.map f).prod := by
  by_cases hz : ∃ a ∈ as, a.free = true ∧ f a ≤ 0
  · obtain ⟨a, ha, hf, hle⟩ := hz
    exact ⟨a, ha, hf, hle.trans hP⟩
  · obtain ⟨a, ha, hf⟩ := h0
    have hall : ∀ y ∈ as.map f, 1 ≤ y := by
      intro y hy
      obtain ⟨b, hb, rfl⟩ := List.mem_map.1 hy
      cases hbf : b.free
      · exact hfix b hb hbf
      · by_contra hlt
        exact hz ⟨b, hb, hbf, by omega⟩
    exact ⟨a, ha, hf, (le_prod_of_one_le hall).2 _ (List.mem_map_of_mem ha)⟩

/-- `lower` of any expression is nondecreasing in every free count. -/
theorem lower_mono (e : CExpr) {ρ ρ' : String → Int} (hle : ∀ i, ρ i ≤ ρ' i) :
    (lower e).valueWith ρ ≤ (lower e).valueWith ρ' := by
  have hb (a : CExpr) : (bound a).valueWith ρ ≤ (bound a).valueWith ρ' := by
    unfold bound
    split
    · exact valueWith_mono ‹_› hle
    · simp [CExpr.valueWith]
  induction e using countInd with
  | step e ih =>
    cases e with
    | max as | min as =>
      cases as with
      | nil => simp [lower, CExpr.valueWith]
      | cons a as =>
        simp only [lower, CExpr.valueWith, List.map_cons, List.map_map]
        apply foldl_map_mono _ (by intros; first | apply max_le_max <;> assumption | apply min_le_min <;> assumption)
        · exact ih a (by simp; omega)
        · intro b hmem
          apply ih b
          have := List.sizeOf_lt_of_mem hmem
          simp
          omega
    | mul as =>
      cases hp : productFloor as with
      | none => simpa [lower, hp] using hb _
      | some m =>
        obtain ⟨rfl, -, hcls, -⟩ := productFloor_spec hp
        simp only [lower, hp, Option.getD_some]
        have hmono : ∀ a ∈ as.filter (·.free), a.valueWith ρ ≤ a.valueWith ρ' := fun a ha =>
          valueWith_mono (hcls a (List.mem_filter.1 ha).1 (List.mem_filter.1 ha).2) hle
        cases hfs : as.filter (·.free) with
        | nil => simp [CExpr.valueWith]
        | cons a fs =>
          rw [hfs] at hmono
          simp only [CExpr.valueWith, List.map_cons]
          exact foldl_map_mono _ (fun h1 h2 => min_le_min h1 h2) (hmono a List.mem_cons_self)
            (fun b hb => hmono b (List.mem_cons_of_mem _ hb))
    | const | dim | leaf | add | floordiv | slice | other => simpa [lower] using hb _

/-- `lower` of a span is at most the extent it stands for. -/
theorem lower_le_extent {sh : Shape} {e : CExpr} (he : (Span.expr e).Plain) {n : Nat} (h : sh.Has (.expr e) n) :
    (lower e).valueWith sh.ρ ≤ n := by
  have hb : (bound e).valueWith sh.ρ ≤ n := by
    unfold bound
    split
    · have hEq := sh.agrees e _ (eval_of_inClass ‹_› sh.ρ)
      exact hEq.symm.trans h.symm |>.le
    · simp [CExpr.valueWith]
  cases e with
  | max | min => simp [Span.Plain, Span.plain] at he
  | mul as =>
    cases hp : productFloor as with
    | none => simpa [lower, hp] using hb
    | some m =>
      obtain ⟨rfl, hfree, hcls, hfix⟩ := productFloor_spec hp
      simp only [lower, hp, Option.getD_some]
      have hev : ∀ a ∈ as, a.eval sh.ρ = some (a.valueWith sh.ρ) := fun a ha => by
        cases hf : a.free
        · obtain ⟨v, hv, -⟩ := hfix a ha hf
          unfold CExpr.eval
          simp [hf, hv, exact_value hv]
        · exact eval_of_inClass (hcls a ha hf) _
      have hmfree : (CExpr.mul as).free = true := by
        obtain ⟨a, ha, hf⟩ := hfree
        cases hm : (CExpr.mul as).free
        · simp [(mul_not_free as).1 hm a ha] at hf
        · rfl
      have hval : (CExpr.mul as).eval sh.ρ = some (as.map (CExpr.valueWith sh.ρ)).prod := by
        simp [CExpr.eval, hmfree, mapM_some_map hev, foldl_mul_prod]
      have hn : (n : Int) = (as.map (CExpr.valueWith sh.ρ)).prod := h.trans (sh.agrees _ _ hval)
      obtain ⟨a, ha, hf, hle⟩ := free_le_prod hfree (fun a ha hf => by
        obtain ⟨v, hv, h1⟩ := hfix a ha hf
        rwa [exact_value hv]) (hn ▸ Int.natCast_nonneg n)
      exact (valueWith_min_le (List.mem_filter.2 ⟨ha, hf⟩)).trans (hle.trans hn.symm.le)
  | const | dim | leaf | add | floordiv | slice | other => simpa [lower] using hb

private theorem sliceGap_stable {a b : Option Int} {N n : Int}
    (hN : 0 ≤ N) (hn : N ≤ n)
    (ha : ∀ x, a = some x → -N ≤ x ∧ x ≤ N)
    (hb : ∀ y, b = some y → -N ≤ y ∧ y ≤ N)
    (hfinite : (b.all (· < 0) && a.all (0 ≤ ·)) = false)
    (hab : ∀ x y, a = some x → b = some y → x < 0 → y < 0) :
    sliceGap n a b = sliceGap N a b := by
  have hn0 := hN.trans hn
  simp only [sliceGap, max_eq_left hN, max_eq_left hn0]
  cases a with
  | none =>
    cases b with
    | none => simp at hfinite
    | some y =>
      have hy := hb y rfl
      have hy0 : 0 ≤ y := by simpa using hfinite
      simp [not_lt.mpr hy0, min_eq_left hy.2, min_eq_left (hy.2.trans hn)]
  | some x =>
    have hx := ha x rfl
    cases b with
    | none =>
      have hx0 : x < 0 := by simpa using hfinite
      simp [hx0]
      omega
    | some y =>
      have hy := hb y rfl
      by_cases hx0 : x < 0
      · have hy0 := hab x y rfl rfl hx0
        simp [hx0, hy0]
        omega
      · have hy0 : 0 ≤ y := by simpa [not_lt.mp hx0] using hfinite
        simp [hx0, not_lt.mpr hy0, min_eq_left hx.2, min_eq_left (hx.2.trans hn),
          min_eq_left hy.2, min_eq_left (hy.2.trans hn)]

private theorem sliceLen_le_saturation (a b c : Option Int) (n : Int)
    (hc : c.all (0 < ·) = true)
    (hab : ∀ x y, a = some x → b = some y → x < 0 → y < 0)
    (hfinite : (b.all (· < 0) && a.all (0 ≤ ·)) = false) :
    let N : Int := 1 + (([a, b].filterMap id).map Int.natAbs).foldl Nat.max 0
    sliceLen n a b c ≤ sliceLen N a b c := by
  dsimp only
  set N : Int := 1 + (([a, b].filterMap id).map Int.natAbs).foldl Nat.max 0 with hN
  by_cases hn : n ≤ N
  · exact sliceLen_mono hn hc hab
  · have hlo : N ≤ n := by omega
    have hpos : 0 ≤ N := by rw [hN]; omega
    have bounds (x : Int) (hx : x.natAbs ≤ (([a, b].filterMap id).map Int.natAbs).foldl Nat.max 0) :
        -N ≤ x ∧ x ≤ N := by
      have hxp := Int.le_natAbs (a := x)
      have hxn : -x ≤ (x.natAbs : Int) := by simpa using Int.le_natAbs (a := -x)
      rw [hN]
      omega
    have ha : ∀ x, a = some x → -N ≤ x ∧ x ≤ N := by
      rintro x rfl
      apply bounds
      cases b
      · simp
      · simp
    have hb : ∀ y, b = some y → -N ≤ y ∧ y ≤ N := by
      rintro y rfl
      apply bounds
      cases a
      · simp
      · simp
    rw [sliceLen_of_pos n a b c hc, sliceLen_of_pos N a b c hc,
      sliceGap_stable hpos hlo ha hb hfinite hab]

private theorem limit_add_inf (ls : List Lim) : ls.foldl Lim.add .inf = .inf := by
  induction ls with
  | nil => rfl
  | cons l ls ih => cases l <;> exact ih

private theorem sum_le_fold_limit {as : List CExpr} {f : CExpr → Int} {k L : Int}
    (hle : ∀ a ∈ as, ∀ n, a.limit = .fin n → f a ≤ n)
    (hL : (as.map CExpr.limit).foldl Lim.add (.fin k) = .fin L) : k + (as.map f).sum ≤ L := by
  induction as generalizing k with
  | nil => simpa [Lim.fin.injEq] using (show k = L from Lim.fin.inj hL).le
  | cons a as ih =>
    cases ha : a.limit with
    | inf => simp [ha, Lim.add, limit_add_inf] at hL
    | fin n =>
      have hsum := ih (fun b hb => hle b (by simp [hb]))
        (by simpa [ha, Lim.add] using hL : (as.map CExpr.limit).foldl Lim.add (.fin (k + n)) = .fin L)
      have := hle a (by simp) n ha
      simp only [List.map_cons, List.sum_cons]
      omega

/-- Separate the fixed coefficient from the sole possible free factor. -/
private theorem prod_separate_free {as : List CExpr} (f : CExpr → Int)
    (hle : (as.filter CExpr.free).length ≤ 1) :
    (as.map f).prod = ((as.filter (!·.free)).map f).prod * ((as.find? CExpr.free).map f).getD 1 := by
  induction as with
  | nil => simp
  | cons a as ih =>
    cases hf : a.free with
    | false =>
      simp only [List.filter_cons, hf, Bool.false_eq_true, ite_false] at hle
      simpa [List.filter_cons, List.find?_cons, hf, mul_assoc] using congrArg (f a * ·) (ih hle)
    | true =>
      have hnone : ∀ b ∈ as, b.free = false := by
        simpa [List.filter_eq_nil_iff] using filter_free_tail_nil hf hle
      have hall : as.filter (!·.free) = as := List.filter_eq_self.mpr fun b hb => by simp [hnone b hb]
      simp [hf, hall, mul_comm]

/-- An expression of the class never exceeds its limit. -/
theorem valueWith_le_limit {e : CExpr} (h : e.inClass = true) {L : Int} (hL : e.limit = .fin L)
    (ρ : String → Int) : e.valueWith ρ ≤ L := by
  induction e using countInd generalizing L with
  | step e ih =>
    rw [CExpr.limit.eq_def] at hL
    cases hf : e.free
    · have hEq := exact_of_closed_class h hf ρ
      have hv : e.valueWith ρ = e.value 1 := (exact_value hEq (fun _ => 1)).symm
      have hEqL : e.value 1 = L := by simpa [hf] using hL
      exact (hv.trans hEqL).le
    simp only [hf, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hL
    cases e with
    | const | dim | leaf => simp at hL
    | max | min | other => simp [CExpr.inClass] at h
    | add as =>
      dsimp only at hL
      simpa only [CExpr.valueWith, zero_add] using sum_le_fold_limit (k := 0)
        (fun a ha n hl => ih a (by have := List.sizeOf_lt_of_mem ha; simp; omega) (add_class h a ha) hl) hL
    | mul as =>
      obtain ⟨hfree, hargs⟩ := mul_class h
      dsimp only at hL
      simp only [List.find?_map, Option.map_map, Function.comp_def] at hL
      set k := ((as.filter (!·.free)).map (CExpr.value 1)).prod with hk
      rw [← List.prod_eq_foldl, ← hk] at hL
      have hconst : ((as.filter (!·.free)).map (CExpr.valueWith ρ)).prod = k := by
        rw [hk]
        congr 1
        apply List.map_inj_left.mpr
        intro a ha
        obtain ⟨hm, hf⟩ := List.mem_filter.mp ha
        obtain ⟨v, hv, _⟩ := (hargs a hm).2 (by simpa using hf)
        exact (exact_value hv ρ).trans (exact_value hv (fun _ => 1)).symm
      have hkn : 0 ≤ k := by
        rw [← hconst]
        apply List.prod_nonneg
        intro v hv
        obtain ⟨a, ha, rfl⟩ := List.mem_map.mp hv
        obtain ⟨hm, hf⟩ := List.mem_filter.mp ha
        obtain ⟨u, hu, hn⟩ := (hargs a hm).2 (by simpa using hf)
        simpa [exact_value hu ρ] using hn
      rw [CExpr.valueWith, ← List.prod_eq_foldl, prod_separate_free _ hfree, hconst]
      by_cases hk0 : k = 0
      · simp [hk0] at hL ⊢
        omega
      · simp only [beq_iff_eq, hk0, ite_false] at hL
        cases hfind : as.find? CExpr.free with
        | none => simp [hfind] at hL
        | some a =>
          cases ha : a.limit with
          | inf => simp [hfind, ha] at hL
          | fin n =>
            have hEq : k * n = L := by simpa [hfind, ha] using hL
            have hm := List.mem_of_find?_eq_some hfind
            have hfa := List.find?_some hfind
            rw [Option.map_some, Option.getD_some, ← hEq]
            exact mul_le_mul_of_nonneg_left
              (ih a (by have := List.sizeOf_lt_of_mem hm; simp; omega) ((hargs a hm).1 hfa) ha) hkn
    | floordiv a b =>
      obtain ⟨ha, _, v, hv, hp⟩ := div_class h
      cases hl : a.limit with
      | inf => simp [hl] at hL
      | fin n =>
        have hEq : n.fdiv v = L := by simpa [hl, CExpr.value, exact_value hv (fun _ => 1)] using hL
        simp only [CExpr.valueWith, exact_value hv ρ, ← hEq, Int.fdiv_eq_ediv,
          Or.inl (le_of_lt hp), ↓reduceIte, sub_zero]
        exact Int.ediv_le_ediv hp (ih a (by simp; omega) ha hl)
    | slice s a b c =>
      obtain ⟨hs, hc, hab⟩ := slice_class h
      cases hl : s.limit with
      | fin n =>
        have hEq : sliceLen n a b c = L := by simpa [hl] using hL
        simpa only [CExpr.valueWith, ← hEq] using
          sliceLen_mono (ih s (by simp; omega) hs hl) hc hab
      | inf =>
        dsimp only at hL
        rw [hl] at hL
        dsimp only at hL
        split at hL
        · contradiction
        · rename_i hfinite
          have hEq := Lim.fin.inj hL
          rw [CExpr.valueWith, ← hEq]
          exact sliceLen_le_saturation a b c _ hc hab (Bool.eq_false_iff.mpr hfinite)

/-- `atLeast` at floors `fl` holds at every shape whose free counts are at least their floors. -/
theorem floorCmp_atLeast {ev : Bool} {fl : Floors} {e : CExpr} {c : Int} (h : (floorCmp ev fl).atLeast e c = true)
    {ρ : String → Int} (hF : AtLeast fl ρ) : c ≤ (lower e).valueWith ρ := by
  change decide (c ≤ (lower e).valueWith (fun i => (fl i : Int))) = true at h
  exact (of_decide_eq_true h).trans (lower_mono e hF)

private theorem valueWith_congr {e : CExpr} {ρ σ : String → Int}
    (h : ∀ i ∈ e.leaves, ρ i = σ i) : e.valueWith ρ = e.valueWith σ := by
  induction e using countInd with
  | step e ih =>
    cases e with
    | const | dim | other => simp [CExpr.valueWith]
    | leaf i => simpa [CExpr.valueWith] using h i (by simp [CExpr.leaves])
    | add as | mul as | max as | min as =>
      have hm : as.map (CExpr.valueWith ρ) = as.map (CExpr.valueWith σ) := by
        apply List.map_inj_left.mpr
        intro a ha
        apply ih a (by have := List.sizeOf_lt_of_mem ha; simp; omega)
        intro i hi
        exact h i (by simpa [CExpr.leaves, List.mem_flatMap] using ⟨a, ha, hi⟩)
      simp only [CExpr.valueWith, hm]
    | floordiv a b =>
      have ha := ih a (by simp; omega) fun i hi => h i (by simp [CExpr.leaves, hi])
      have hb := ih b (by simp) fun i hi => h i (by simp [CExpr.leaves, hi])
      simp only [CExpr.valueWith, ha, hb]
    | slice s a b c =>
      have hh : ∀ i ∈ s.leaves, ρ i = σ i := by simpa only [CExpr.leaves] using h
      simp only [CExpr.valueWith, ih s (by simp; omega) hh]

private theorem firstAbove_spec {f : Int → Int} {b x y : Int} {fuel : Nat}
    (h : firstAbove f b x fuel = some y) : x ≤ y ∧ b < f y := by
  induction fuel generalizing x with
  | zero => simp [firstAbove] at h
  | succ fuel ih =>
    rw [firstAbove] at h
    split at h
    · obtain rfl := Option.some.inj h
      exact ⟨le_rfl, ‹_›⟩
    · obtain ⟨hxy, hy⟩ := ih h
      exact ⟨by omega, hy⟩

private theorem floor_lookup_single_le {ρ : String → Int} {fl : Floors} (hF : AtLeast fl ρ)
    (l : String) {v : Int} (hv : v ≤ ρ l) (i : String) :
    ([(l, v)].lookup i).getD (fl i : Int) ≤ ρ i := by
  by_cases hi : i = l
  · subst i
    simpa [List.lookup_cons] using hv
  · have hbe : (i == l) = false := beq_eq_false_iff_ne.mpr hi
    simpa [List.lookup_cons, hbe] using hF i

private theorem mem_range_between {lo hi v : Int} (hlo : lo ≤ v) (hhi : v < hi) :
    v ∈ (List.range (hi - lo).toNat).map (fun j : Nat => (j : Int) + lo) := by
  exact List.mem_map.mpr ⟨(v - lo).toNat, List.mem_range.mpr (by omega), by omega⟩

private theorem mem_assignments {ranges : List (List Int)} {vs : List Int}
    (h : List.Forall₂ (· ∈ ·) vs ranges) :
    vs ∈ ranges.foldr (fun r acc => r.flatMap fun v => acc.map (v :: ·)) [[]] := by
  induction h with
  | nil => simp
  | @cons v r vs ranges hv _ ih =>
    exact List.mem_flatMap.mpr ⟨v, hv, List.mem_map.mpr ⟨vs, ih, rfl⟩⟩

private theorem lookup_zip_map {ls : List String} {i : String} (hi : i ∈ ls) (ρ : String → Int) :
    (ls.zip (ls.map ρ)).lookup i = some (ρ i) := by
  induction ls with
  | nil => simp at hi
  | cons l ls ih =>
    by_cases h : i = l
    · subst i
      simp
    · have htail : i ∈ ls := by simpa [h] using hi
      have hbe : (i == l) = false := beq_eq_false_iff_ne.mpr h
      simpa [List.lookup_cons, hbe] using ih htail

private theorem valuesAt_complete {fl : Floors} {e : CExpr} {b : Int} {vs : List Int}
    (h : valuesAt fl e b = some vs) {ρ : String → Int} (hF : AtLeast fl ρ) (hb : e.valueWith ρ ≤ b) :
    e.valueWith ρ ∈ vs := by
  let at_ (assigned : List (String × Int)) : Int :=
    e.valueWith fun i => (assigned.lookup i).getD (fl i)
  let stop (l : String) := firstAbove (fun v => at_ [(l, v)]) b (fl l) (valuesSearched + 1)
  unfold valuesAt at h
  split at h
  · contradiction
  · rename_i hc
    have hclass : e.inClass = true := by simpa using hc
    change (match e.leaves.mapM stop with
      | none => none
      | some ends =>
        let ranges := (e.leaves.zip ends).map fun (l, hi) =>
          (List.range (hi - fl l).toNat).map fun (j : Nat) => (j : Int) + fl l
        if (ranges.map List.length).foldl (· * ·) 1 > valuesSearched then none else
        let assigns := ranges.foldr (fun r acc => r.flatMap fun v => acc.map (v :: ·)) [[]]
        some ((assigns.map fun xs => at_ (e.leaves.zip xs)).filter (· ≤ b)).eraseDups) = some vs at h
    split at h
    · contradiction
    · rename_i ends hEnds
      have hh := mapM_some_forall₂ hEnds
      -- At or above this stop, the single raised leaf already takes the value above b.
      have hstop (l : String) (hi : Int) (he : stop l = some hi) : ρ l < hi := by
        have hOver := (firstAbove_spec he).2
        by_contra! hle
        have hMono := valueWith_mono hclass (floor_lookup_single_le hF l hle)
        change at_ [(l, hi)] ≤ e.valueWith ρ at hMono
        omega
      set ranges := (e.leaves.zip ends).map fun (l, hi) =>
        (List.range (hi - fl l).toNat).map fun (j : Nat) => (j : Int) + fl l
      have hranges : List.Forall₂ (· ∈ ·) (e.leaves.map ρ) ranges := by
        subst ranges
        clear h hEnds
        generalize e.leaves = ls at hh ⊢
        induction hh with
        | nil => exact .nil
        | @cons l hi ls ends he _ ih =>
          exact .cons (mem_range_between (hF l) (hstop l hi he)) ih
      dsimp only at h
      split at h
      · contradiction
      · rw [← Option.some.inj h, List.mem_eraseDups, List.mem_filter]
        refine ⟨List.mem_map.mpr ⟨e.leaves.map ρ, mem_assignments hranges, ?_⟩, decide_eq_true hb⟩
        apply valueWith_congr
        intro i hi
        simp [lookup_zip_map hi ρ]

/-- `values` at floors `fl` lists every value at most `b` the expression takes there. -/
theorem floorCmp_values {ev : Bool} {fl : Floors} {e : CExpr} {b : Int} {vs : List Int}
    (h : (floorCmp ev fl).values e b = some vs) {ρ : String → Int} (hF : AtLeast fl ρ) (hb : e.valueWith ρ ≤ b) :
    e.valueWith ρ ∈ vs := by
  change (if !e.inClass then none else
    if ev && decide (e.limit.minInt (b + 1) ≤ e.valueWith (fun i => (fl i : Int))) then
      some (if e.limit.le b then match e.limit with | .fin n => [n] | .inf => [] else [])
    else valuesAt fl e b) = some vs at h
  split at h
  · contradiction
  · rename_i hc
    have hclass : e.inClass = true := by simpa using hc
    split at h
    · rename_i htest
      have hlo := of_decide_eq_true (Bool.and_eq_true_iff.mp htest).2
      have hmono := valueWith_mono hclass hF
      cases hl : e.limit with
      | inf =>
        simp only [hl, Lim.minInt] at hlo
        omega
      | fin L =>
        have hhi := valueWith_le_limit hclass hl ρ
        have hmin : min L (b + 1) ≤ e.valueWith ρ := by
          exact (show min L (b + 1) ≤ _ by simpa only [hl, Lim.minInt] using hlo).trans hmono
        by_cases hLb : L ≤ b
        · have hv : e.valueWith ρ = L := by omega
          simp [hl, Lim.le, hLb] at h
          subst vs
          simp [hv]
        · omega
    · exact valuesAt_complete h hF hb

theorem atLeastAt_sound {F : Nat} {e : CExpr} {c : Int} (h : atLeastAt F e c = true) {sh : Shape}
    (hF : AtLeast (fun _ => F) sh.ρ) (he : (Span.expr e).Plain) {n : Nat} (hn : sh.Has (.expr e) n) : c ≤ n := by
  exact (floorCmp_atLeast (ev := false) (fl := fun _ => F) h hF).trans (lower_le_extent he hn)

end TensorEngine.Core.Reads
