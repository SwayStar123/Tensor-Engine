/- Soundness of the constancy decision (`Core/Constancy.lean`).

   The model. Nodes take real values in order (`values`): an atom node any value (`Model.a`), an activation node a
   fixed function of its argument (`Model.φ`), a power a fixed real (`Model.ρ`), every other node its kind's
   arithmetic. A model is admissible (`Admissible`) where each node's value lies in its declared range and each
   activation takes its flat pieces' values there (and is nonnegative where declared). Trusted: that the nodes are the
   graph's ops entry by entry and these declarations hold of them.

   Theorems: `hull_sound` (each node's value lies in its hull) and `constant_sound` (a node read constant takes one
   value over every admissible model sharing the powers, whatever the atoms and activations: so whatever the inputs and
   parameters upstream of them, and its total derivative in any of them is zero in exact arithmetic). Not covered:
   the engine's step from a constant tensor to a zero parameter gradient (`constancy.cut_uses`' path walk). -/
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Data.List.GetD
import TensorEngine.Core.Constancy

noncomputable section

namespace TensorEngine.Core.Constancy

/-! ### Intervals -/

/-- `x` lies in `a`. -/
def MemI (x : ℝ) (a : Ival) : Prop := (∀ l, a.lo = some l → (l : ℝ) ≤ x) ∧ (∀ h, a.hi = some h → x ≤ (h : ℝ))

/-- `x` lies in the branch (never in an empty one). -/
def MemB (x : ℝ) : Branch → Prop
  | none => False
  | some a => MemI x a

lemma memI_top (x : ℝ) : MemI x top := ⟨by simp [top], by simp [top]⟩

lemma memI_point (q : Rat) : MemI (q : ℝ) (point q) := ⟨by simp [point], by simp [point]⟩

lemma memI_nonneg {x : ℝ} (h : 0 ≤ x) : MemI x ⟨some 0, none⟩ := ⟨by simpa using h, by simp⟩

lemma memI_nonpos {x : ℝ} (h : x ≤ 0) : MemI x ⟨none, some 0⟩ := ⟨by simp, by simpa using h⟩

lemma memI_neg {x : ℝ} {a : Ival} (h : MemI x a) : MemI (-x) a.neg := by
  refine ⟨fun l hl => ?_, fun u hu => ?_⟩
  · obtain ⟨v, hv, rfl⟩ := Option.map_eq_some_iff.mp hl
    have := h.2 v hv
    push_cast
    linarith
  · obtain ⟨v, hv, rfl⟩ := Option.map_eq_some_iff.mp hu
    have := h.1 v hv
    push_cast
    linarith

lemma addEnd_some {a b : Option Rat} {c : Rat} (h : addEnd a b = some c) :
    ∃ p q, a = some p ∧ b = some q ∧ c = p + q := by
  match a, b, h with
  | some p, some q, h => exact ⟨p, q, rfl, rfl, (Option.some.inj h).symm⟩

lemma memI_add {x y : ℝ} {a b : Ival} (ha : MemI x a) (hb : MemI y b) : MemI (x + y) (a.add b) := by
  refine ⟨fun l hl => ?_, fun u hu => ?_⟩
  · obtain ⟨p, q, hp, hq, rfl⟩ := addEnd_some hl
    have := ha.1 p hp
    have := hb.1 q hq
    push_cast
    linarith
  · obtain ⟨p, q, hp, hq, rfl⟩ := addEnd_some hu
    have := ha.2 p hp
    have := hb.2 q hq
    push_cast
    linarith

lemma Ival.nonneg_mem {x : ℝ} {a : Ival} (h : a.nonneg = true) (hx : MemI x a) : 0 ≤ x := by
  unfold Ival.nonneg at h
  match hl : a.lo, h with
  | some l, h =>
    have := hx.1 l hl
    have : (0 : ℝ) ≤ l := by exact_mod_cast of_decide_eq_true (by simpa [hl] using h)
    linarith

lemma Ival.nonpos_mem {x : ℝ} {a : Ival} (h : a.nonpos = true) (hx : MemI x a) : x ≤ 0 := by
  unfold Ival.nonpos at h
  match hu : a.hi, h with
  | some u, h =>
    have := hx.2 u hu
    have : (u : ℝ) ≤ 0 := by exact_mod_cast of_decide_eq_true (by simpa [hu] using h)
    linarith

lemma Ival.isZero_mem {x : ℝ} {a : Ival} (h : a.isZero = true) (hx : MemI x a) : x = 0 := by
  simp only [Ival.isZero, Bool.and_eq_true, beq_iff_eq] at h
  have h1 := hx.1 0 h.1
  have h2 := hx.2 0 h.2
  push_cast at h1 h2
  linarith

/-- x y lies between the least and the greatest corner product. -/
lemma mul_between {x y p q r s : ℝ} (hx : p ≤ x ∧ x ≤ q) (hy : r ≤ y ∧ y ≤ s) :
    min (min (p * r) (p * s)) (min (q * r) (q * s)) ≤ x * y ∧
      x * y ≤ max (max (p * r) (p * s)) (max (q * r) (q * s)) := by
  have lin : ∀ {c d z w : ℝ}, c ≤ z → z ≤ d → min (c * w) (d * w) ≤ z * w ∧ z * w ≤ max (c * w) (d * w) :=
    fun {c d z w} h1 h2 => by
      rcases le_total 0 w with hw | hw
      · exact ⟨(min_le_left _ _).trans (mul_le_mul_of_nonneg_right h1 hw),
          (mul_le_mul_of_nonneg_right h2 hw).trans (le_max_right _ _)⟩
      · exact ⟨(min_le_right _ _).trans (mul_le_mul_of_nonpos_right h2 hw),
          (mul_le_mul_of_nonpos_right h1 hw).trans (le_max_left _ _)⟩
  have hx' := lin (w := y) hx.1 hx.2
  have hp := lin (w := p) hy.1 hy.2
  have hq := lin (w := q) hy.1 hy.2
  simp only [mul_comm _ p, mul_comm _ q] at hp hq
  constructor
  · refine le_trans ?_ hx'.1
    rcases min_choice (p * y) (q * y) with h | h <;> rw [h]
    · exact (min_le_left _ _).trans hp.1
    · exact (min_le_right _ _).trans hq.1
  · refine le_trans hx'.2 ?_
    rcases max_choice (p * y) (q * y) with h | h <;> rw [h]
    · exact hp.2.trans (le_max_left _ _)
    · exact hq.2.trans (le_max_right _ _)

lemma memI_mul {x y : ℝ} {a b : Ival} (ha : MemI x a) (hb : MemI y b) : MemI (x * y) (a.mul b) := by
  unfold Ival.mul
  by_cases hz : a.isZero || b.isZero
  · simp only [hz, ↓reduceIte]
    rcases Bool.or_eq_true_iff.mp hz with h | h
    · simpa [Ival.isZero_mem h ha] using memI_point 0
    · simpa [Ival.isZero_mem h hb] using memI_point 0
  simp only [Bool.not_eq_true] at hz
  simp only [hz, Bool.false_eq_true, ↓reduceIte]
  have signs : MemI (x * y) (if (a.nonneg && b.nonneg) || (a.nonpos && b.nonpos) then ⟨some 0, none⟩
      else if (a.nonneg && b.nonpos) || (a.nonpos && b.nonneg) then ⟨none, some 0⟩ else top) := by
    split_ifs with h1 h2
    · simp only [Bool.or_eq_true, Bool.and_eq_true] at h1
      rcases h1 with ⟨h, h'⟩ | ⟨h, h'⟩
      · exact memI_nonneg (mul_nonneg (Ival.nonneg_mem h ha) (Ival.nonneg_mem h' hb))
      · exact memI_nonneg (mul_nonneg_of_nonpos_of_nonpos (Ival.nonpos_mem h ha) (Ival.nonpos_mem h' hb))
    · simp only [Bool.or_eq_true, Bool.and_eq_true] at h2
      rcases h2 with ⟨h, h'⟩ | ⟨h, h'⟩
      · exact memI_nonpos (mul_nonpos_of_nonneg_of_nonpos (Ival.nonneg_mem h ha) (Ival.nonpos_mem h' hb))
      · exact memI_nonpos (mul_nonpos_of_nonpos_of_nonneg (Ival.nonpos_mem h ha) (Ival.nonneg_mem h' hb))
    · exact memI_top _
  obtain ⟨alo, ahi⟩ := a
  obtain ⟨blo, bhi⟩ := b
  match alo, ahi, blo, bhi, ha, hb, signs with
  | some p, some q, some r, some s, ha, hb, _ =>
    have hx : (p : ℝ) ≤ x ∧ x ≤ q := ⟨ha.1 p rfl, ha.2 q rfl⟩
    have hy : (r : ℝ) ≤ y ∧ y ≤ s := ⟨hb.1 r rfl, hb.2 s rfl⟩
    have hm := mul_between hx hy
    refine ⟨fun l hl => ?_, fun u hu => ?_⟩
    · simp only [Option.some.injEq] at hl
      subst hl
      simp only [List.foldl, Rat.cast_min, Rat.cast_mul]
      refine le_trans ?_ hm.1
      simp only [le_min_iff, min_le_iff, le_refl, true_or, or_true, and_self]
    · simp only [Option.some.injEq] at hu
      subst hu
      simp only [List.foldl, Rat.cast_max, Rat.cast_mul]
      refine hm.2.trans (max_le (max_le ?_ ?_) (max_le ?_ ?_)) <;> simp only [le_max_iff, le_refl, true_or, or_true]
  | none, _, _, _, _, _, h => exact h
  | some _, none, _, _, _, _, h => exact h
  | some _, some _, none, _, _, _, h => exact h
  | some _, some _, some _, none, _, _, h => exact h

lemma maxEnd_le {x : ℝ} {a b : Option Rat} (ha : ∀ l, a = some l → (l : ℝ) ≤ x)
    (hb : ∀ l, b = some l → (l : ℝ) ≤ x) : ∀ l, maxEnd a b = some l → (l : ℝ) ≤ x := by
  intro l hl
  match a, b, hl with
  | some p, some q, hl =>
    simp only [maxEnd, Option.some.injEq] at hl
    subst hl
    push_cast
    exact max_le (ha p rfl) (hb q rfl)
  | some p, none, hl => simp only [maxEnd, Option.some.injEq] at hl; exact hl ▸ ha p rfl
  | none, some q, hl => simp only [maxEnd, Option.some.injEq] at hl; exact hl ▸ hb q rfl

lemma le_minEnd {x : ℝ} {a b : Option Rat} (ha : ∀ u, a = some u → x ≤ (u : ℝ))
    (hb : ∀ u, b = some u → x ≤ (u : ℝ)) : ∀ u, minEnd a b = some u → x ≤ (u : ℝ) := by
  intro u hu
  match a, b, hu with
  | some p, some q, hu =>
    simp only [minEnd, Option.some.injEq] at hu
    subst hu
    push_cast
    exact le_min (ha p rfl) (hb q rfl)
  | some p, none, hu => simp only [minEnd, Option.some.injEq] at hu; exact hu ▸ ha p rfl
  | none, some q, hu => simp only [minEnd, Option.some.injEq] at hu; exact hu ▸ hb q rfl

lemma memB_meet {x : ℝ} {a b : Ival} (ha : MemI x a) (hb : MemI x b) : MemB x (meet a b) := by
  have lo := maxEnd_le ha.1 hb.1
  have hi := le_minEnd ha.2 hb.2
  unfold meet
  dsimp only
  split
  · next l h hl hh =>
    split_ifs with hlt
    · have := lo l hl
      have := hi h hh
      have : (h : ℝ) < l := by exact_mod_cast hlt
      linarith
    · exact ⟨lo, hi⟩
  · exact ⟨lo, hi⟩

lemma memB_meetB {x : ℝ} {a : Branch} {b : Ival} (ha : MemB x a) (hb : MemI x b) : MemB x (meetB a b) := by
  match a, ha with
  | some a, ha => exact memB_meet ha hb

lemma memI_join {x : ℝ} {a b : Ival} (h : MemI x a ∨ MemI x b) : MemI x (a.join b) := by
  refine ⟨fun l hl => ?_, fun u hu => ?_⟩
  · simp only [Ival.join] at hl
    split_ifs at hl with h0
    simp only [Bool.or_eq_true, Option.isNone_iff_eq_none, not_or] at h0
    obtain ⟨p, hp⟩ := Option.ne_none_iff_exists'.mp h0.1
    obtain ⟨q, hq⟩ := Option.ne_none_iff_exists'.mp h0.2
    rw [hp, hq] at hl
    simp only [minEnd, Option.some.injEq] at hl
    subst hl
    push_cast
    rcases h with h | h
    · exact (min_le_left _ _).trans (h.1 p hp)
    · exact (min_le_right _ _).trans (h.1 q hq)
  · simp only [Ival.join] at hu
    split_ifs at hu with h0
    simp only [Bool.or_eq_true, Option.isNone_iff_eq_none, not_or] at h0
    obtain ⟨p, hp⟩ := Option.ne_none_iff_exists'.mp h0.1
    obtain ⟨q, hq⟩ := Option.ne_none_iff_exists'.mp h0.2
    rw [hp, hq] at hu
    simp only [maxEnd, Option.some.injEq] at hu
    subst hu
    push_cast
    rcases h with h | h
    · exact (h.2 p hp).trans (le_max_left _ _)
    · exact (h.2 q hq).trans (le_max_right _ _)

lemma memB_join {x : ℝ} {a b : Branch} (h : MemB x a ∨ MemB x b) : MemB x (join a b) := by
  match a, b, h with
  | none, _, .inr h => exact h
  | some _, none, .inl h => exact h
  | some _, some _, h => exact memI_join h

lemma Ival.point?_mem {x : ℝ} {a : Ival} {p : Rat} (h : a.point? = some p) (hx : MemI x a) : x = p := by
  unfold Ival.point? at h
  split at h
  · next l u hl hu =>
    split_ifs at h with hlu
    simp only [Option.some.injEq] at h
    subst h hlu
    exact le_antisymm (hx.2 _ hu) (hx.1 _ hl)
  · simp at h

/-! ### Activations -/

/-- `x` lies on the flat piece. -/
def Flat.On (f : Flat) (x : ℝ) : Prop :=
  (∀ l, f.lo = some l → (l : ℝ) < x ∨ (f.loIn = true ∧ (l : ℝ) = x)) ∧
    (∀ u, f.hi = some u → x < (u : ℝ) ∨ (f.hiIn = true ∧ x = (u : ℝ)))

lemma Flat.covers_on {f : Flat} {a : Ival} {x : ℝ} (h : f.covers a = true) (hx : MemI x a) : f.On x := by
  simp only [Flat.covers, Bool.and_eq_true] at h
  obtain ⟨h1, h2⟩ := h
  refine ⟨fun l hl => ?_, fun u hu => ?_⟩
  · rw [hl] at h1
    match hlo : a.lo, h1 with
    | some y, h1 =>
      simp only [Bool.or_eq_true, decide_eq_true_eq, Bool.and_eq_true, beq_iff_eq] at h1
      have hy := hx.1 y hlo
      rcases h1 with h1 | ⟨hin, rfl⟩
      · exact Or.inl (lt_of_lt_of_le (by exact_mod_cast h1) hy)
      · rcases hy.lt_or_eq with h | h
        · exact Or.inl h
        · exact Or.inr ⟨hin, h⟩
    | none, h1 => simp at h1
  · rw [hu] at h2
    match hhi : a.hi, h2 with
    | some y, h2 =>
      simp only [Bool.or_eq_true, decide_eq_true_eq, Bool.and_eq_true, beq_iff_eq] at h2
      have hy := hx.2 y hhi
      rcases h2 with h2 | ⟨hin, rfl⟩
      · exact Or.inl (lt_of_le_of_lt hy (by exact_mod_cast h2))
      · rcases hy.lt_or_eq with h | h
        · exact Or.inl h
        · exact Or.inr ⟨hin, h⟩
    | none, h2 => simp at h2

/-- φ takes each flat piece's value on it, and is nonnegative where declared. -/
def ActOk (φ : ℝ → ℝ) (nonneg : Bool) (fs : List Flat) : Prop :=
  (∀ f ∈ fs, ∀ x, f.On x → φ x = f.value) ∧ (nonneg = true → ∀ x, 0 ≤ φ x)

lemma memI_activation {φ : ℝ → ℝ} {nn : Bool} {fs : List Flat} (hφ : ActOk φ nn fs) {x : ℝ} {a : Ival}
    (hx : MemI x a) : MemI (φ x) (activation nn fs a) := by
  unfold activation
  cases hf : fs.find? (·.covers a) with
  | some f =>
    simp only
    have hc := List.find?_some hf
    rw [hφ.1 f (List.mem_of_find?_eq_some hf) x (Flat.covers_on hc hx)]
    exact memI_point _
  | none =>
    simp only
    cases nn
    · exact memI_top _
    · exact memI_nonneg (hφ.2 rfl x)

/-! ### Forms -/

/-- The model: atom values, each activation node's function, each power's value. -/
structure Model where
  a : ℕ → ℝ
  φ : ℕ → ℝ → ℝ
  ρ : String → ℝ

def keyVal (vs : List ℝ) : Option ℕ → ℝ
  | none => 1
  | some i => vs.getD i 0

def termVal (M : Model) (vs : List ℝ) (t : Key × Rat) : ℝ := (t.2 : ℝ) * (t.1.2.map M.ρ).prod * keyVal vs t.1.1

def evalForm (M : Model) (vs : List ℝ) (f : Form) : ℝ := (f.map (termVal M vs)).sum

lemma evalForm_insert (M : Model) (vs : List ℝ) (x : Key × Rat) (f : Form) :
    evalForm M vs (insertTerm x f) = termVal M vs x + evalForm M vs f := by
  induction f with
  | nil => simp [insertTerm, evalForm]
  | cons y ys ih =>
    unfold insertTerm
    split_ifs with h
    · simp only [evalForm, List.map_cons, List.sum_cons, termVal, h] at *
      push_cast
      ring
    · simp only [evalForm, List.map_cons, List.sum_cons] at *
      rw [ih]
      ring

lemma evalForm_filter (M : Model) (vs : List ℝ) (f : Form) :
    evalForm M vs (f.filter (·.2 != 0)) = evalForm M vs f := by
  induction f with
  | nil => rfl
  | cons y ys ih =>
    by_cases h : y.2 = 0
    · simp [h, evalForm, termVal] at *
      exact ih
    · simp [h, evalForm] at *
      rw [ih]

lemma evalForm_add (M : Model) (vs : List ℝ) (f g : Form) :
    evalForm M vs (f.add g) = evalForm M vs f + evalForm M vs g := by
  unfold Form.add
  rw [evalForm_filter]
  induction g with
  | nil => simp [evalForm]
  | cons y ys ih =>
    simp only [List.foldr_cons, evalForm_insert, ih]
    simp only [evalForm, List.map_cons, List.sum_cons]
    ring

lemma evalForm_scale (M : Model) (vs : List ℝ) (q : Rat) (ps : List String) (f : Form) :
    evalForm M vs (f.scale q ps) = q * (ps.map M.ρ).prod * evalForm M vs f := by
  unfold Form.scale
  split_ifs with hq
  · simp [hq, evalForm]
  · simp only [evalForm, List.map_map]
    rw [← List.sum_map_mul_left]
    congr 1
    apply List.map_congr_left
    intro t _
    simp only [Function.comp, termVal]
    rw [((List.mergeSort_perm _ _).map M.ρ).prod_eq, List.map_append, List.prod_append]
    push_cast
    ring

/-- Every key names a node below `n`. -/
def Below (n : ℕ) (f : Form) : Prop := ∀ t ∈ f, ∀ i, t.1.1 = some i → i < n

lemma below_insert {n : ℕ} {x : Key × Rat} {f : Form} (hx : ∀ i, x.1.1 = some i → i < n) (hf : Below n f) :
    Below n (insertTerm x f) := by
  induction f with
  | nil => simpa [insertTerm, Below] using hx
  | cons y ys ih =>
    unfold insertTerm
    split_ifs with h
    · intro t ht i hi
      rcases List.mem_cons.mp ht with rfl | ht
      · exact hx i hi
      · exact hf t (List.mem_cons_of_mem _ ht) i hi
    · intro t ht i hi
      rcases List.mem_cons.mp ht with rfl | ht
      · exact hf _ List.mem_cons_self i hi
      · exact ih (fun t ht => hf t (List.mem_cons_of_mem _ ht)) t ht i hi

lemma below_add {n : ℕ} {f g : Form} (hf : Below n f) (hg : Below n g) : Below n (f.add g) := by
  have key : Below n (g.foldr insertTerm f) := by
    induction g with
    | nil => exact hf
    | cons y ys ih =>
      exact below_insert (hg y List.mem_cons_self) (ih fun t ht => hg t (List.mem_cons_of_mem _ ht))
  exact fun t ht => key t (List.mem_of_mem_filter ht)

lemma below_scale {n : ℕ} {f : Form} (q : Rat) (ps : List String) (hf : Below n f) : Below n (f.scale q ps) := by
  unfold Form.scale
  split_ifs
  · simp [Below]
  · intro t ht i hi
    obtain ⟨s, hs, rfl⟩ := List.mem_map.mp ht
    exact hf s hs i hi

lemma below_mono {n m : ℕ} {f : Form} (h : n ≤ m) (hf : Below n f) : Below m f :=
  fun t ht i hi => lt_of_lt_of_le (hf t ht i hi) h

lemma keyVal_append {vs : List ℝ} {k : Option ℕ} (x : ℝ) (hk : ∀ i, k = some i → i < vs.length) :
    keyVal (vs ++ [x]) k = keyVal vs k := by
  match k with
  | none => rfl
  | some i => simp only [keyVal]; exact List.getD_append _ _ _ _ (hk i rfl)

lemma evalForm_append {M : Model} {vs : List ℝ} {f : Form} (x : ℝ) (hf : Below vs.length f) :
    evalForm M (vs ++ [x]) f = evalForm M vs f := by
  unfold evalForm
  congr 1
  apply List.map_congr_left
  intro t ht
  simp only [termVal, keyVal_append x (hf t ht)]

lemma evalForm_fixed {M M' : Model} {vs vs' : List ℝ} {f : Form} (hf : f.fixed = true) (hρ : M.ρ = M'.ρ) :
    evalForm M vs f = evalForm M' vs' f := by
  unfold evalForm
  congr 1
  apply List.map_congr_left
  intro t ht
  have := List.all_eq_true.mp hf t ht
  simp only [Option.isNone_iff_eq_none] at this
  simp [termVal, keyVal, this, hρ]

/-! ### The nodes' values -/

/-- Node `k`'s value from the values of the nodes before it. -/
def stepVal (M : Model) (vs : List ℝ) (k : ℕ) (n : Node) : ℝ :=
  match n.kind with
  | .atom => M.a k
  | .const q => q
  | .scale q ps i => q * (ps.map M.ρ).prod * vs.getD i 0
  | .add i j => vs.getD i 0 + vs.getD j 0
  | .sub i j => vs.getD i 0 - vs.getD j 0
  | .mul i j => vs.getD i 0 * vs.getD j 0
  | .neg i => -vs.getD i 0
  | .act _ _ i => M.φ k (vs.getD i 0)
  | .exp i => Real.exp (vs.getD i 0)

def values (M : Model) (ns : List Node) : List ℝ := ns.foldl (fun acc n => acc ++ [stepVal M acc acc.length n]) []

def blank : Node := ⟨.atom, top⟩

/-- Each node's value lies in its declared range, and each activation takes its declared pieces' values. -/
def Admissible (M : Model) (ns : List Node) : Prop :=
  ∀ k < ns.length, MemI ((values M ns).getD k 0) (ns.getD k blank).range ∧
    ∀ nn fs i, (ns.getD k blank).kind = .act nn fs i → ActOk (M.φ k) nn fs

lemma length_push {β : Type} (f : List β → Node → β) (ns : List Node) (init : List β) :
    (ns.foldl (fun acc n => acc ++ [f acc n]) init).length = init.length + ns.length := by
  induction ns generalizing init with
  | nil => simp
  | cons n ns ih => simp [ih]; omega

lemma push_append {β : Type} (f : List β → Node → β) (ns : List Node) (n : Node) :
    (ns ++ [n]).foldl (fun acc n => acc ++ [f acc n]) [] =
      ns.foldl (fun acc n => acc ++ [f acc n]) [] ++ [f (ns.foldl (fun acc n => acc ++ [f acc n]) []) n] := by
  simp [List.foldl_append]

lemma length_values (M : Model) (ns : List Node) : (values M ns).length = ns.length := by
  simp [values, length_push]

lemma length_analyse (ns : List Node) : (analyse ns).length = ns.length := by
  simp [analyse, length_push]

lemma values_append (M : Model) (ns : List Node) (n : Node) :
    values M (ns ++ [n]) = values M ns ++ [stepVal M (values M ns) ns.length n] := by
  have := push_append (fun acc n => stepVal M acc acc.length n) ns n
  rw [values, this, ← values, length_values]

lemma analyse_append (ns : List Node) (n : Node) :
    analyse (ns ++ [n]) = analyse ns ++ [step (analyse ns) ns.length n] := by
  have := push_append (fun acc n => step acc acc.length n) ns n
  rw [analyse, this, ← analyse, length_analyse]

lemma getD_last {α : Type} (l : List α) (x d : α) : (l ++ [x]).getD l.length d = x := by
  simp

/-! ### The invariant -/

/-- What the analysis claims of node `k`, over the values `vs`. -/
def Holds (M : Model) (vs : List ℝ) (k : ℕ) (I : Info) : Prop :=
  vs.getD k 0 = evalForm M vs I.form ∧
    (∀ f, I.expo = some f → vs.getD k 0 = Real.exp (evalForm M vs f)) ∧
    match I.root with
    | none => MemB (vs.getD k 0) I.pos ∧ MemB (vs.getD k 0) I.neg
    | some r => (0 ≤ vs.getD r 0 → MemB (vs.getD k 0) I.pos) ∧ (vs.getD r 0 ≤ 0 → MemB (vs.getD k 0) I.neg)

/-- The claims read no node after `k`. -/
def Scoped (k : ℕ) (I : Info) : Prop :=
  Below (k + 1) I.form ∧ (∀ f, I.expo = some f → Below (k + 1) f) ∧ ∀ r, I.root = some r → r ≤ k

lemma holds_hull {M : Model} {vs : List ℝ} {k : ℕ} {I : Info} (h : Holds M vs k I) :
    MemB (vs.getD k 0) I.hull := by
  obtain ⟨-, -, h⟩ := h
  unfold Info.hull
  match hr : I.root, h with
  | none, h => exact memB_join (Or.inl h.1)
  | some r, h =>
    rcases le_total 0 (vs.getD r 0) with h0 | h0
    · exact memB_join (Or.inl (h.1 h0))
    · exact memB_join (Or.inr (h.2 h0))

lemma holds_append {M : Model} {vs : List ℝ} {k : ℕ} {I : Info} (x : ℝ) (hk : k < vs.length)
    (hs : Scoped k I) (h : Holds M vs k I) : Holds M (vs ++ [x]) k I := by
  have hb : k + 1 ≤ vs.length := hk
  have get : ∀ i, i < vs.length → (vs ++ [x]).getD i 0 = vs.getD i 0 := fun i hi => List.getD_append _ _ _ _ hi
  obtain ⟨h1, h2, h3⟩ := h
  refine ⟨?_, fun f hf => ?_, ?_⟩
  · rw [get k hk, evalForm_append x (below_mono hb hs.1), h1]
  · rw [get k hk, evalForm_append x (below_mono hb (hs.2.1 f hf)), h2 f hf]
  · match hr : I.root, h3 with
    | none, h3 => rw [get k hk]; exact h3
    | some r, h3 =>
      dsimp only at h3 ⊢
      rw [get k hk, get r (lt_of_le_of_lt (hs.2.2 r hr) hk)]
      exact h3

/-- The rooted branches of an input. -/
lemma rooted_sound {M : Model} {vs : List ℝ} {r i : ℕ} {I : Info} (h : Holds M vs i I) :
    (0 ≤ vs.getD r 0 → MemB (vs.getD i 0) (rooted r i I).1) ∧
      (vs.getD r 0 ≤ 0 → MemB (vs.getD i 0) (rooted r i I).2) := by
  have hull := holds_hull h
  unfold rooted
  split_ifs with h1 h2
  · obtain ⟨-, -, h3⟩ := h
    simp only [h1] at h3
    exact h3
  · subst h2
    exact ⟨fun h0 => memB_meetB hull (memI_nonneg h0), fun h0 => memB_meetB hull (memI_nonpos h0)⟩
  · exact ⟨fun _ => hull, fun _ => hull⟩

lemma pickRoot_mem {xs : List (ℕ × Info)} {r : ℕ} (h : pickRoot xs = some r) :
    ∃ x ∈ xs, r = x.2.root.getD x.1 := by
  unfold pickRoot at h
  split at h
  · next r' rs hm =>
    split_ifs at h
    simp only [Option.some.injEq] at h
    subst h
    have : r' ∈ (xs.filter fun x => (x.2.hull.bind Ival.point?).isNone).map fun x => x.2.root.getD x.1 := by
      rw [hm]; exact List.mem_cons_self
    obtain ⟨x, hx, rfl⟩ := List.mem_map.mp this
    exact ⟨x, List.mem_of_mem_filter hx, rfl⟩
  · simp at h

/-- The interval map holds of the node's value, given its inputs' values in `bs`. -/
lemma ival_sound {M : Model} {vs : List ℝ} {k : ℕ} {n : Node} {bs : List Branch}
    (hb : List.Forall₂ (fun i b => MemB (vs.getD i 0) b) n.kind.args bs)
    (hact : ∀ nn fs i, n.kind = .act nn fs i → ActOk (M.φ k) nn fs) :
    MemB (stepVal M vs k n) (n.kind.ival bs) := by
  have one : ∀ {i}, List.Forall₂ (fun i b => MemB (vs.getD i 0) b) [i] bs →
      ∃ a, bs = [some a] ∧ MemI (vs.getD i 0) a := fun h => by
    cases h with
    | cons h t =>
      cases t
      rename_i b
      cases b with
      | none => exact h.elim
      | some a => exact ⟨a, rfl, h⟩
  have two : ∀ {i j}, List.Forall₂ (fun i b => MemB (vs.getD i 0) b) [i, j] bs →
      ∃ a c, bs = [some a, some c] ∧ MemI (vs.getD i 0) a ∧ MemI (vs.getD j 0) c := fun h => by
    cases h with
    | cons h t =>
      cases t with
      | cons h' t' =>
        cases t'
        rename_i b c
        cases b with
        | none => exact h.elim
        | some a =>
          cases c with
          | none => exact h'.elim
          | some c => exact ⟨a, c, rfl, h, h'⟩
  obtain ⟨kind, range⟩ := n
  cases kind with
  | atom => exact memI_top _
  | const q => exact memI_point q
  | scale q ps i =>
    obtain ⟨a, rfl, ha⟩ := one hb
    cases ps with
    | nil => simpa [stepVal, Kind.ival, lift1, MemB, mul_comm] using memI_mul ha (memI_point q)
    | cons _ _ => exact memI_top _
  | add i j =>
    obtain ⟨a, c, rfl, ha, hc⟩ := two hb
    exact memI_add ha hc
  | sub i j =>
    obtain ⟨a, c, rfl, ha, hc⟩ := two hb
    simpa [stepVal, Kind.ival, lift2, MemB, sub_eq_add_neg] using memI_add ha (memI_neg hc)
  | mul i j =>
    obtain ⟨a, c, rfl, ha, hc⟩ := two hb
    exact memI_mul ha hc
  | neg i =>
    obtain ⟨a, rfl, ha⟩ := one hb
    exact memI_neg ha
  | act nn fs i =>
    obtain ⟨a, rfl, ha⟩ := one hb
    exact memI_activation (hact _ _ _ rfl) ha
  | exp i =>
    obtain ⟨a, rfl, ha⟩ := one hb
    exact memI_nonneg (Real.exp_pos _).le

lemma forall₂_map {α β : Type} {R : α → β → Prop} {l : List α} {f : α → β} (h : ∀ a ∈ l, R a (f a)) :
    List.Forall₂ R l (l.map f) := by
  induction l with
  | nil => exact .nil
  | cons a l ih => exact .cons (h a List.mem_cons_self) (ih fun b hb => h b (List.mem_cons_of_mem _ hb))

lemma map_map_fst {xs : List ℕ} {g : ℕ → Info} {h : ℕ × Info → Branch × Branch} :
    ((xs.map fun i => (i, g i)).map h).map (·.1) = xs.map fun i => (h (i, g i)).1 := by
  simp

lemma map_map_snd {xs : List ℕ} {g : ℕ → Info} {h : ℕ × Info → Branch × Branch} :
    ((xs.map fun i => (i, g i)).map h).map (·.2) = xs.map fun i => (h (i, g i)).2 := by
  simp

lemma step_form (infos : List Info) (k : ℕ) (n : Node) : (step infos k n).form = stepForm infos k n.kind := by
  unfold step
  dsimp only
  split <;> rfl

lemma step_expo (infos : List Info) (k : ℕ) (n : Node) : (step infos k n).expo = stepExpo infos n.kind := by
  unfold step
  dsimp only
  split <;> rfl

/-- The new node's claims, from those of the nodes before it. -/
lemma step_holds {M : Model} {vs : List ℝ} {infos : List Info} {n : Node}
    (hprev : ∀ i < vs.length, Holds M vs i (get infos i) ∧ Scoped i (get infos i))
    (hargs : ∀ i ∈ n.kind.args, i < vs.length)
    (hrange : MemI (stepVal M vs vs.length n) n.range)
    (hact : ∀ nn fs i, n.kind = .act nn fs i → ActOk (M.φ vs.length) nn fs) :
    Holds M (vs ++ [stepVal M vs vs.length n]) vs.length (step infos vs.length n) ∧
      Scoped vs.length (step infos vs.length n) := by
  set m := vs.length
  set x := stepVal M vs m n
  have get' : ∀ i, i < m → (vs ++ [x]).getD i 0 = vs.getD i 0 := fun i hi => List.getD_append _ _ _ _ hi
  have last : (vs ++ [x]).getD m 0 = x := getD_last vs x 0
  have eval : ∀ i, i < m → evalForm M (vs ++ [x]) (get infos i).form = vs.getD i 0 := fun i hi => by
    rw [evalForm_append x (below_mono hi (hprev i hi).2.1), ← (hprev i hi).1.1]
  have self : evalForm M (vs ++ [x]) [((some m, []), 1)] = x := by
    simp only [evalForm, termVal, keyVal, List.map_cons, List.map_nil, List.prod_nil, List.sum_cons,
      List.sum_nil, last]
    simp
  have below : ∀ i, i < m → Below m (get infos i).form := fun i hi => below_mono hi (hprev i hi).2.1
  have belowSelf : Below (m + 1) [((some m, []), 1)] := by simp [Below]
  have arg1 : ∀ {i}, i ∈ n.kind.args → i < m := fun h => hargs _ h
  obtain ⟨kind, range⟩ := n
  have hform : x = evalForm M (vs ++ [x]) (stepForm infos m kind) ∧ Below (m + 1) (stepForm infos m kind) := by
    cases kind with
    | atom | mul _ _ | act _ _ _ | exp _ => exact ⟨self.symm, belowSelf⟩
    | const q =>
      by_cases hq : q = 0
      · simp [stepForm, x, stepVal, hq, evalForm, Below]
      · simp [stepForm, x, stepVal, hq, evalForm, termVal, keyVal, Below]
    | scale q ps i =>
      have hi := arg1 (i := i) (by simp [Kind.args])
      exact ⟨by rw [stepForm, evalForm_scale, eval i hi]; rfl,
        below_mono (Nat.le_succ m) (below_scale _ _ (below i hi))⟩
    | add i j =>
      have hi := arg1 (i := i) (by simp [Kind.args])
      have hj := arg1 (i := j) (by simp [Kind.args])
      exact ⟨by rw [stepForm, evalForm_add, eval i hi, eval j hj]; rfl,
        below_mono (Nat.le_succ m) (below_add (below i hi) (below j hj))⟩
    | sub i j =>
      have hi := arg1 (i := i) (by simp [Kind.args])
      have hj := arg1 (i := j) (by simp [Kind.args])
      exact ⟨by rw [stepForm, evalForm_add, evalForm_scale, eval i hi, eval j hj]; simp [x, stepVal]; ring,
        below_mono (Nat.le_succ m) (below_add (below i hi) (below_scale _ _ (below j hj)))⟩
    | neg i =>
      have hi := arg1 (i := i) (by simp [Kind.args])
      exact ⟨by rw [stepForm, evalForm_scale, eval i hi]; simp [x, stepVal],
        below_mono (Nat.le_succ m) (below_scale _ _ (below i hi))⟩
  have hexpo : ∀ f, stepExpo infos kind = some f → x = Real.exp (evalForm M (vs ++ [x]) f) ∧ Below (m + 1) f := by
    intro f hf
    cases kind with
    | exp i =>
      have hi := arg1 (i := i) (by simp [Kind.args])
      simp only [stepExpo, Option.some.injEq] at hf
      subst hf
      exact ⟨by rw [eval i hi]; rfl, below_mono (Nat.le_succ m) (below i hi)⟩
    | mul i j =>
      have hi := arg1 (i := i) (by simp [Kind.args])
      have hj := arg1 (i := j) (by simp [Kind.args])
      simp only [stepExpo] at hf
      split at hf
      · next f' g hf' hg =>
        simp only [Option.some.injEq] at hf
        subst hf
        have ef := (hprev i hi).1.2.1 f' hf'
        have eg := (hprev j hj).1.2.1 g hg
        have bf := below_mono hi ((hprev i hi).2.2.1 f' hf')
        have bg := below_mono hj ((hprev j hj).2.2.1 g hg)
        refine ⟨?_, below_mono (Nat.le_succ m) (below_add bf bg)⟩
        rw [evalForm_add, evalForm_append x bf, evalForm_append x bg, Real.exp_add, ← ef, ← eg]
        rfl
      · simp at hf
    | atom | const _ | scale _ _ _ | add _ _ | sub _ _ | neg _ | act _ _ _ => simp [stepExpo] at hf
  have hmem : ∀ i ∈ kind.args, Holds M vs i (get infos i) := fun i hi => (hprev i (arg1 hi)).1
  have hrng : match (step infos m ⟨kind, range⟩).root with
      | none => MemB x (step infos m ⟨kind, range⟩).pos ∧ MemB x (step infos m ⟨kind, range⟩).neg
      | some r => (0 ≤ (vs ++ [x]).getD r 0 → MemB x (step infos m ⟨kind, range⟩).pos) ∧
          ((vs ++ [x]).getD r 0 ≤ 0 → MemB x (step infos m ⟨kind, range⟩).neg) ∧ r < m := by
    unfold step
    dsimp only
    cases hr : pickRoot (kind.args.map fun i => (i, get infos i)) with
    | some r =>
      dsimp only
      obtain ⟨y, hy, rfl⟩ := pickRoot_mem hr
      obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hy
      have hrm : (get infos i).root.getD i < m := by
        cases hroot : (get infos i).root with
        | none => simpa using arg1 hi
        | some r' => simpa using lt_of_le_of_lt ((hprev i (arg1 hi)).2.2.2 r' hroot) (arg1 hi)
      refine ⟨fun h0 => ?_, fun h0 => ?_, hrm⟩
      · rw [get' _ hrm] at h0
        refine memB_meetB ?_ hrange
        rw [map_map_fst]
        exact ival_sound (forall₂_map fun j hj => (rooted_sound (hmem j hj)).1 h0) hact
      · rw [get' _ hrm] at h0
        refine memB_meetB ?_ hrange
        rw [map_map_snd]
        exact ival_sound (forall₂_map fun j hj => (rooted_sound (hmem j hj)).2 h0) hact
    | none =>
      dsimp only
      have hb : MemB x (meetB (kind.ival ((kind.args.map fun i => (i, get infos i)).map (·.2.hull))) range) := by
        refine memB_meetB ?_ hrange
        rw [List.map_map]
        exact ival_sound (forall₂_map fun j hj => holds_hull (hmem j hj)) hact
      exact ⟨hb, hb⟩
  refine ⟨⟨by rw [last, step_form]; exact hform.1, fun f hf => ?_, ?_⟩,
    by rw [step_form]; exact hform.2, fun f hf => ?_, fun r hr => ?_⟩
  · rw [step_expo] at hf
    rw [last]
    exact (hexpo f hf).1
  · rw [last]
    match hr : (step infos m ⟨kind, range⟩).root, hrng with
    | none, h => exact h
    | some r, h => exact ⟨h.1, h.2.1⟩
  · rw [step_expo] at hf
    exact (hexpo f hf).2
  · rw [hr] at hrng
    exact hrng.2.2.le

/-- The claims of every node. -/
lemma good {M : Model} : ∀ {ns : List Node}, wellFormed ns = true → Admissible M ns →
    ∀ k < ns.length, Holds M (values M ns) k (get (analyse ns) k) ∧ Scoped k (get (analyse ns) k) := by
  intro ns
  induction ns using List.reverseRecOn with
  | nil => simp
  | append_singleton ns n ih =>
    intro hw hM
    have hwf : ∀ k < (ns ++ [n]).length, ∀ i ∈ ((ns ++ [n]).getD k blank).kind.args, i < k := by
      intro k hk i hi
      have := List.all_eq_true.mp hw k (List.mem_range.mpr hk)
      exact of_decide_eq_true (List.all_eq_true.mp this i hi)
    have nodes : ∀ k < ns.length, (ns ++ [n]).getD k blank = ns.getD k blank :=
      fun k hk => List.getD_append _ _ _ _ hk
    have vals : ∀ k < ns.length, (values M (ns ++ [n])).getD k 0 = (values M ns).getD k 0 := fun k hk => by
      rw [values_append]
      exact List.getD_append _ _ _ _ (by rwa [length_values])
    have hw' : wellFormed ns = true := by
      refine List.all_eq_true.mpr fun k hk => ?_
      have hk := List.mem_range.mp hk
      refine List.all_eq_true.mpr fun i hi => decide_eq_true ?_
      exact hwf k (by simp; omega) i (by rw [nodes k hk]; exact hi)
    have hM' : Admissible M ns := fun k hk => by
      obtain ⟨h1, h2⟩ := hM k (by simp; omega)
      rw [vals k hk, nodes k hk] at h1
      exact ⟨h1, fun nn fs i h => h2 nn fs i (by rw [nodes k hk]; exact h)⟩
    have prev := ih hw' hM'
    have hl : ns.length = (values M ns).length := (length_values M ns).symm
    have lastN : (ns ++ [n]).getD ns.length blank = n := getD_last ns n blank
    obtain ⟨hrange, hact⟩ := hM ns.length (by simp)
    have e : (values M ns ++ [stepVal M (values M ns) ns.length n]).getD ns.length 0 =
        stepVal M (values M ns) ns.length n := by
      rw [hl]
      exact getD_last _ _ _
    rw [values_append, e, lastN] at hrange
    rw [lastN] at hact
    have new := step_holds (infos := analyse ns)
      (fun i hi => prev i (by rwa [hl])) (fun i hi => by have := hwf ns.length (by simp) i (by rw [lastN]; exact hi); omega)
      (by rw [← hl]; exact hrange) (by rw [← hl]; exact hact)
    rw [← hl] at new
    intro k hk
    rw [values_append, analyse_append]
    rcases Nat.lt_or_ge k ns.length with hk' | hk'
    · have : get (analyse ns ++ [step (analyse ns) ns.length n]) k = get (analyse ns) k :=
        List.getD_append _ _ _ _ (by rwa [length_analyse])
      rw [this]
      exact ⟨holds_append _ (by rwa [length_values]) (prev k hk').2 (prev k hk').1, (prev k hk').2⟩
    · have : k = ns.length := by simp at hk; omega
      subst this
      have : get (analyse ns ++ [step (analyse ns) ns.length n]) ns.length = step (analyse ns) ns.length n := by
        unfold get
        rw [List.getD_append_right _ _ _ _ (by rw [length_analyse])]
        simp [length_analyse]
      rw [this]
      exact new

/-! ### Soundness -/

/-- Each node's value lies in its hull. -/
theorem hull_sound {M : Model} {ns : List Node} (hw : wellFormed ns = true) (hM : Admissible M ns) {k : ℕ}
    (hk : k < ns.length) : MemB ((values M ns).getD k 0) (get (analyse ns) k).hull :=
  holds_hull (good hw hM k hk).1

/-- The point a pinned node takes, from its claims alone. -/
lemma pinned_value {M : Model} {vs : List ℝ} {k : ℕ} {I : Info} (h : Holds M vs k I) (hc : I.pinned = true) :
    vs.getD k 0 = ((I.pos.bind Ival.point?).getD ((I.neg.bind Ival.point?).getD 0) : ℚ) := by
  obtain ⟨-, -, h3⟩ := h
  have branch : MemB (vs.getD k 0) I.pos ∨ MemB (vs.getD k 0) I.neg := by
    match hr : I.root, h3 with
    | none, h3 => exact Or.inl h3.1
    | some r, h3 =>
      rcases le_total 0 (vs.getD r 0) with h0 | h0
      · exact Or.inl (h3.1 h0)
      · exact Or.inr (h3.2 h0)
  unfold Info.pinned at hc
  match hp : I.pos, hn : I.neg, hc, branch with
  | some a, some b, hc, branch =>
    simp only [Bool.and_eq_true, beq_iff_eq, Option.isSome_iff_exists] at hc
    obtain ⟨⟨p, hpa⟩, hab⟩ := hc
    simp only [Option.bind_some, hpa, Option.getD_some]
    rcases branch with hx | hx
    · exact Ival.point?_mem hpa hx
    · exact Ival.point?_mem (hab ▸ hpa) hx
  | some a, none, hc, branch =>
    obtain ⟨p, hpa⟩ := Option.isSome_iff_exists.mp hc
    simp only [Option.bind_some, hpa, Option.getD_some]
    rcases branch with hx | hx
    · exact Ival.point?_mem hpa hx
    · exact hx.elim
  | none, some b, hc, branch =>
    obtain ⟨p, hpb⟩ := Option.isSome_iff_exists.mp hc
    simp only [Option.bind_none, Option.bind_some, hpb, Option.getD_none, Option.getD_some]
    rcases branch with hx | hx
    · exact hx.elim
    · exact Ival.point?_mem hpb hx

/-- A node read constant takes one value in every admissible model with the same powers, whatever its atoms and
    activations: so whatever the inputs and parameters upstream, and its total derivative in them is zero. -/
theorem constant_sound {M M' : Model} {ns : List Node} (hw : wellFormed ns = true) (hM : Admissible M ns)
    (hM' : Admissible M' ns) (hρ : M.ρ = M'.ρ) {k : ℕ} (hk : k < ns.length)
    (hc : (get (analyse ns) k).constant = true) : (values M ns).getD k 0 = (values M' ns).getD k 0 := by
  obtain ⟨⟨e, ex, -⟩, -⟩ := good hw hM k hk
  obtain ⟨⟨e', ex', -⟩, -⟩ := good hw hM' k hk
  unfold Info.constant at hc
  simp only [Bool.or_eq_true] at hc
  rcases hc with (hc | hc) | hc
  · rw [e, e', evalForm_fixed hc hρ]
  · cases hf : (get (analyse ns) k).expo with
    | none => simp [hf] at hc
    | some f =>
      simp only [hf, Option.any_some] at hc
      rw [ex f hf, ex' f hf, evalForm_fixed hc hρ]
  · rw [pinned_value (good hw hM k hk).1 hc, pinned_value (good hw hM' k hk).1 hc]

end TensorEngine.Core.Constancy
