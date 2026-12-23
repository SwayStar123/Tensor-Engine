/- The exact-real enclosures contain each in-box value of TermEval. -/
import TensorEngine.Core.Range
import TensorEngine.Proofs.Core.TermEval

namespace TensorEngine.Core.Term

open Finset TensorEngine.Ops

namespace Bound

def Holds (b : Bound) (x : ℝ) : Prop :=
  match b with
  | none => True
  | some (l,s) => (l : ℝ) ≤ x ∧ (s → (l : ℝ) < x)

variable {a b : Bound} {x y : ℝ}

lemma Holds.nn (h : Holds a x) (ok : a.nn) : 0 ≤ x := by
  obtain ⟨⟨l,s⟩, rfl, p⟩ := (Option.any_eq_true _ _).1 ok
  exact le_trans (by exact_mod_cast of_decide_eq_true p) h.1

lemma Holds.pos (h : Holds a x) (ok : a.pos) : 0 < x := by
  obtain ⟨⟨l,s⟩, rfl, p⟩ := (Option.any_eq_true _ _).1 ok
  rcases of_decide_eq_true p with h' | ⟨e, hs⟩
  · exact lt_of_lt_of_le (by exact_mod_cast h') h.1
  · change (0 : ℚ) = l at e
    subst l
    simpa using h.2 hs

lemma Holds.limit (h : Holds a x) : Holds a.limit x := by
  rcases a with _ | ⟨l,s⟩
  · trivial
  simp only [Bound.limit]
  split
  · exact h
  split
  · next hl =>
    have p : 0 < x := lt_of_lt_of_le (by exact_mod_cast hl) h.1
    simp [strict,Holds,p,p.le]
  · trivial

lemma Holds.plus (h : Holds a x) (g : Holds b y) : Holds (a.plus b) (x+y) := by
  rcases a with _ | ⟨l,s⟩ <;> rcases b with _ | ⟨r,t⟩ <;>
    simp [plus, Holds] at h g ⊢
  exact ⟨add_le_add h.1 g.1, fun p => p.elim
    (fun hs => add_lt_add_of_lt_of_le (h.2 hs) g.1)
    (fun ht => add_lt_add_of_le_of_lt h.1 (g.2 ht))⟩

lemma Holds.weaker (h : Holds a x ∨ Holds b x) : Holds (a.weaker b) x := by
  rcases a with _ | ⟨l,s⟩ <;> rcases b with _ | ⟨r,t⟩ <;>
    simp [weaker, Holds] at h ⊢
  rcases h with h | h
  · exact ⟨Or.inl h.1, fun hs _ => Or.inl (h.2 hs)⟩
  · exact ⟨Or.inr h.1, fun _ ht => Or.inr (h.2 ht)⟩

lemma times_sound {l r : ℚ} {s t : Bool} (hl : 0 ≤ l) (hr : 0 ≤ r)
    (h : Holds (some (l,s)) x) (g : Holds (some (r,t)) y) :
    Holds (times l s r t) (x*y) := by
  have ha : 0 ≤ (l : ℝ) := by exact_mod_cast hl
  have hb : 0 ≤ (r : ℝ) := by exact_mod_cast hr
  have hy := hb.trans g.1
  simp only [times, Holds, Rat.cast_mul, Bool.or_eq_true, Bool.and_eq_true, bne_iff_ne]
  refine ⟨mul_le_mul h.1 g.1 hb (ha.trans h.1), ?_⟩
  rintro (⟨hs,ht⟩ | ⟨ht,hl'⟩)
  · have py : 0 < y := ht.elim (fun p => hb.trans_lt (g.2 p))
      (fun p => lt_of_lt_of_le (by exact_mod_cast (lt_of_le_of_ne hr (Ne.symm p))) g.1)
    exact (mul_le_mul_of_nonneg_left g.1 ha).trans_lt (mul_lt_mul_of_pos_right (h.2 hs) py)
  · have pl : 0 < (l : ℝ) := by exact_mod_cast lt_of_le_of_ne hl (Ne.symm hl')
    exact (mul_lt_mul_of_pos_left (g.2 ht) pl).trans_le (mul_le_mul_of_nonneg_right h.1 hy)

end Bound

namespace Span

def Mem (a : Span) (x : ℝ) : Prop := a.lo.Holds x ∧ a.hi.Holds (-x)

variable {a b : Span} {x y : ℝ}

lemma top (x : ℝ) : Mem {} x := ⟨trivial,trivial⟩

lemma exactPoint (q : ℚ) : Mem (point q) q := by
  simp only [Mem, point]
  constructor <;> apply Bound.Holds.limit <;> simp [Bound.closed, Bound.Holds]

lemma Mem.neg (h : Mem a x) : Mem a.neg (-x) := ⟨h.2, by simpa [Span.neg] using h.1⟩

lemma Mem.add (h : Mem a x) (g : Mem b y) : Mem (a.add b) (x+y) :=
  ⟨(h.1.plus g.1).limit, by simpa only [neg_add, Span.add] using (h.2.plus g.2).limit⟩

lemma Mem.half (h : Mem a x) (hx : 0 ≤ x) {b : Bound} (g : b.Holds y) :
    (a.half b).Holds (x*y) := by
  rcases b with _ | ⟨r,t⟩
  · trivial
  simp only [Span.half, Option.bind_eq_bind, Option.bind_some]
  split
  next hr =>
    have ha := h.1
    cases he : a.lo with
    | none => exact Bound.times_sound le_rfl hr (by simpa [Bound.Holds] using hx) g
    | some p =>
      obtain ⟨l,s⟩ := p
      rw [he] at ha
      apply Bound.times_sound (le_max_right l 0) hr _ g
      simp only [Bound.Holds, Rat.cast_max, Rat.cast_zero, max_le_iff, Bool.and_eq_true, decide_eq_true_eq]
      refine ⟨⟨ha.1,hx⟩, fun ⟨hs,hl⟩ => ?_⟩
      rw [max_eq_left (by exact_mod_cast hl : 0 ≤ (l : ℝ))]
      exact ha.2 hs
  next hr =>
    have ha := h.2
    cases he : a.hi with
    | none => trivial
    | some p =>
      obtain ⟨u,s⟩ := p
      rw [he] at ha
      have nr : 0 < -(r : ℝ) := neg_pos.mpr (by exact_mod_cast (lt_of_not_ge hr))
      have h' := mul_le_mul_of_nonneg_right ha.1 nr.le
      rw [neg_mul_neg] at h'
      have right := mul_le_mul_of_nonneg_left g.1 hx
      change Bound.Holds (some (u * -r, s || (t && decide (u < 0)))) (x*y)
      simp only [Bound.Holds, Rat.cast_mul, Rat.cast_neg, Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq]
      refine ⟨h'.trans right, ?_⟩
      rintro (hs | ⟨ht,hu⟩)
      · have lt := mul_lt_mul_of_pos_right (ha.2 hs) nr
        rw [neg_mul_neg] at lt
        exact lt.trans_le right
      · by_cases eq : x = 0
        · subst x
          rw [zero_mul]
          exact mul_neg_of_neg_of_pos (by exact_mod_cast hu) nr
        · exact h'.trans_lt (mul_lt_mul_of_pos_left (g.2 ht) (hx.lt_of_ne (Ne.symm eq)))

lemma Mem.lower (h : Mem a x) (g : Mem b y) : (a.lower b).Holds (x*y) := by
  have p := fun hx => h.half hx g.1
  have q : x ≤ 0 → (a.neg.half b.hi).Holds (x*y) :=
    fun hx => by simpa using h.neg.half (neg_nonneg.2 hx) g.2
  unfold Span.lower
  split
  · next ha => exact p (h.1.nn ha)
  split
  · next ha => exact q (neg_nonneg.1 (h.2.nn ha))
  exact Bound.Holds.weaker ((le_total 0 x).imp p q)

lemma Mem.zero (h : Mem a x) (p : a.zero) : x = 0 := by
  obtain ⟨pl,pu⟩ := Bool.and_eq_true_iff.mp p
  exact le_antisymm (neg_nonneg.mp (h.2.nn pu)) (h.1.nn pl)

lemma Mem.mul (h : Mem a x) (g : Mem b y) : Mem (a.mul b) (x*y) := by
  unfold Span.mul
  split
  · next p =>
    rw [mul_eq_zero.mpr ((Bool.or_eq_true_iff.mp p).imp h.zero g.zero)]
    simpa using exactPoint 0
  · exact ⟨(h.lower g).limit, by simpa using (h.lower g.neg).limit⟩

lemma Mem.invPos (h : Mem a x) (ok : a.lo.pos) : Mem a.invPos (1/x) := by
  have hx := h.1.pos ok
  constructor
  · change Bound.Holds (match a.hi with | none => _ | some (u,s) => _) _
    have g := h.2
    cases he : a.hi with
    | none => simpa [Bound.Holds, Bound.strict] using And.intro hx.le hx
    | some p =>
      obtain ⟨u,s⟩ := p
      rw [he] at g
      have ux : x ≤ -(u : ℝ) := by linarith [g.1]
      simp only [Bound.Holds, Rat.cast_div, Rat.cast_one, Rat.cast_neg]
      exact ⟨one_div_le_one_div_of_le hx ux, fun hs =>
        one_div_lt_one_div_of_lt hx (by linarith [g.2 hs])⟩
  · have g := h.1
    simp only [Span.invPos]
    cases he : a.lo with
    | none => trivial
    | some p =>
      obtain ⟨l,s⟩ := p
      rw [he] at g
      simp only [Option.bind_some]
      split
      · next hl =>
        have p : 0 < (l : ℝ) := by exact_mod_cast hl
        simp only [Bound.Holds, Rat.cast_neg, Rat.cast_div, Rat.cast_one, neg_le_neg_iff, neg_lt_neg_iff]
        exact ⟨one_div_le_one_div_of_le p g.1, fun hs => one_div_lt_one_div_of_lt p (g.2 hs)⟩
      · trivial

lemma Mem.div (h : Mem a x) (g : Mem b y) : Mem (a.div b) (x/y) := by
  unfold Span.div
  split
  · next p => simpa [div_eq_mul_inv] using h.mul (g.invPos p)
  split
  · next p => simpa [div_eq_mul_inv] using h.neg.mul (g.neg.invPos p)
  exact top _


lemma unary_sound {x : ℝ} {a : Span} (f : Fn) (h : a.Mem x) : (unary f a).Mem (f.apply [x]) := by
  cases f <;> try exact top _
  case identity => exact h
  case neg => exact h.neg
  case sq =>
    simp only [unary, Fn.apply]
    split
    · exact h.mul h
    · exact ⟨by simpa [Bound.closed, Bound.Holds] using mul_self_nonneg x, (h.mul h).2⟩
  case exp =>
    have p := Real.exp_pos x
    simp only [unary, Mem, Fn.apply, exp_real]
    constructor
    · simpa [Bound.strict, Bound.Holds] using And.intro p.le p
    split
    · next q =>
      have le := Real.exp_le_one_iff.mpr (neg_nonneg.mp (h.2.nn q))
      simpa [Bound.closed, Bound.Holds] using le
    · trivial
  case sigmoid =>
    have p := Real.sigmoid_pos x
    have q := Real.sigmoid_lt_one x
    simp [unary, Fn.apply, Mem, sigmoid_real, Bound.strict, Bound.Holds, p.le, p, q.le, q]
  case tanh =>
    obtain ⟨p,q⟩ := abs_lt.mp (Real.abs_tanh_lt_one x)
    simp [unary, Fn.apply, Mem, Bound.strict, Bound.Holds, p.le, p, q.le, q]
  case abs =>
    simp [unary, nonneg, Mem, Fn.apply, Bound.closed, Bound.Holds]
    split <;> linarith
  case sin =>
    simpa [unary, Fn.apply, Mem, Bound.closed, Bound.Holds] using abs_le.mp (Real.abs_sin_le_one x)
  case cos =>
    simpa [unary, Fn.apply, Mem, Bound.closed, Bound.Holds] using abs_le.mp (Real.abs_cos_le_one x)
  all_goals simp [unary, nonneg, Fn.apply, Mem, Bound.closed, Bound.Holds, Real.sqrt_nonneg]

lemma binary_sound {x y : ℝ} {a b : Span} (f : Fn) (h : a.Mem x) (g : b.Mem y)
    {d : Bool} (hd : d → x ≤ y) : (binary f a b d).Mem (f.apply [x,y]) := by
  cases f <;> try exact top _
  case add => exact h.add g
  case sub =>
    have p := h.add g.neg
    simp only [binary, Fn.apply, sub_eq_add_neg]
    split
    · next q =>
      have le := hd (Bool.and_eq_true_iff.mp q).1
      exact ⟨p.1, by simp [Bound.closed, Bound.Holds, le]⟩
    · exact p
  case mul => exact h.mul g
  case div => exact h.div g

end Span

lemma Fn.undoes_sound {f g : Fn} {b : Span} {y : ℝ} (h : f.undoes g b) (hy : b.Mem y) :
    f.apply [g.apply [y]] = y := by
  cases f <;> cases g <;> simp only [Fn.undoes, Bool.false_eq_true] at h
  · simpa [Fn.apply, Num.log] using Real.exp_log (hy.1.pos h)
  · simp [Fn.apply, Num.log]

namespace Valued

variable {t : Valued} {e : Env ℝ}

/-- No row reply, including a zero product, can use a leaf with a missing source. -/
theorem rowReady_leaf (ok : t.rowReady) {n : Nat} (hn : n < t.term.nodes.size)
    {ls : List Nat} (leaf : t.nd n = .leaf ls) :
    t.val n = .param ∨ t.val n = .factor ∨ t.val n = .buffer ∨ ∃ q, t.val n = .lit q := by
  simp only [rowReady, Bool.and_eq_true, List.all_eq_true, List.mem_range] at ok
  have h := ok.2 n hn
  cases v : t.val n <;> simp [nodeOk, leaf, v] at h ⊢

/-- Reductions are nonempty. Recorded literal label extents must agree with the environment. -/
structure Sized (t : Valued) (e : Env ℝ) : Prop where
  pos : ∀ l, 0 < e.ext l
  exact : ∀ l n, t.extent l = some n → e.ext l = n

def Inside (e : Env ℝ) (c : Coord) := ∀ l, c l < e.ext l

lemma Inside.inBox {ls : List Nat} {c d : Coord} (hc : Inside e c) (hd : InBox e.ext ls c d) :
    Inside e d := by
  intro l
  by_cases h : l ∈ ls
  · exact hd.2 l h
  · rw [hd.1 l h]
    exact hc l

lemma count_eq (ext : Nat → Nat) (ls : List Nat) : count ext ls = (ls.map ext).prod := by
  unfold count
  rw [← List.prod_eq_foldl]

lemma Sized.count_pos (sz : t.Sized e) (ls : List Nat) : 0 < count e.ext ls := by
  rw [count_eq]
  exact List.prod_pos (by simpa using fun l (_ : l ∈ ls) => sz.pos l)

lemma Sized.cardinal_eq (sz : t.Sized e) (ls : List Nat) {k : Nat} (h : t.cardinal ls = some k) :
    count e.ext ls = k := by
  rw [count_eq]
  obtain ⟨ks, hk, rfl⟩ := Option.map_eq_some_iff.mp h
  congr 1
  clear h
  induction ls generalizing ks with
  | nil => simpa using hk
  | cons l ls ih =>
    cases hl : t.extent l <;> simp [List.mapM_cons, hl] at hk
    cases hks : ls.mapM t.extent <;> simp [hks] at hk
    subst ks
    rw [List.map_cons, sz.exact l _ hl, ih _ hks]

lemma boxSum_const (ext : Nat → Nat) (ls : List Nat) (x : ℝ) (c : Coord) :
    boxSum ext ls (fun _ => x) c = x * count ext ls := by
  induction ls generalizing c with
  | nil => simp [count_eq]
  | cons l ls ih =>
    rw [boxSum_cons]
    simp [ih, count_eq]
    ring

lemma boxSum_bound (sz : t.Sized e) {b : Bound} {f : Tensor ℝ} (h : ∀ c, Inside e c → b.Holds (f c))
    (ls : List Nat) {c : Coord} (hc : Inside e c) :
    b.Holds (boxSum e.ext ls f c / count e.ext ls) := by
  rcases b with _ | ⟨q,s⟩
  · trivial
  have pos : 0 < (count e.ext ls : ℝ) := by exact_mod_cast sz.count_pos ls
  simp only [Bound.Holds, le_div_iff₀ pos, lt_div_iff₀ pos] at *
  rw [← boxSum_const e.ext ls (q : ℝ) c]
  clear pos
  induction ls generalizing c with
  | nil => exact h c hc
  | cons l ls ih =>
    have p (k : ℕ) (hk : k ∈ range (e.ext l)) : Inside e (c.set l k) := by
      intro m
      by_cases hm : m = l
      · simpa [hm] using mem_range.mp hk
      · simpa [Coord.set_ne c k hm] using hc m
    rw [boxSum_cons, boxSum_cons]
    exact ⟨sum_le_sum fun k hk => (ih (p k hk)).1, fun hs =>
      sum_lt_sum_of_nonempty (nonempty_range_iff.mpr (sz.pos l).ne') fun k hk => (ih (p k hk)).2 hs⟩

lemma mean_mem (sz : t.Sized e) {a : Span} {f : Tensor ℝ} (h : ∀ c, Inside e c → a.Mem (f c))
    (ls : List Nat) {c : Coord} (hc : Inside e c) :
    a.Mem (boxSum e.ext ls f c / count e.ext ls) := by
  refine ⟨boxSum_bound sz (fun d hd => (h d hd).1) ls hc, ?_⟩
  have eq : boxSum e.ext ls (fun d => -f d) c = -boxSum e.ext ls f c := by
    clear hc
    induction ls generalizing c with
    | nil => rfl
    | cons l ls ih => simp only [boxSum_cons, ih, sum_neg_distrib]
  rw [← neg_div, ← eq]
  exact boxSum_bound sz (fun d hd => (h d hd).2) ls hc

lemma sum_mem (sz : t.Sized e) {a : Span} {f : Tensor ℝ} (h : ∀ c, Inside e c → a.Mem (f c))
    (ls : List Nat) {c : Coord} (hc : Inside e c) :
    (a.total (t.cardinal ls)).Mem (boxSum e.ext ls f c) := by
  have p := sz.count_pos ls
  have q : Span.Mem ((t.cardinal ls).elim {lo := Bound.closed 1} (fun k => Span.point k)) (count e.ext ls : ℝ) := by
    cases hc : t.cardinal ls with
    | none =>
      simpa [Option.elim, Span.Mem, Bound.closed, Bound.Holds] using
        (show (1 : ℝ) ≤ count e.ext ls by exact_mod_cast p)
    | some k =>
      rw [sz.cardinal_eq ls hc]
      simpa using Span.exactPoint k
  simpa [Span.total, div_mul_cancel₀ _ (by exact_mod_cast p.ne' : (count e.ext ls : ℝ) ≠ 0)] using (mean_mem sz h ls hc).mul q


lemma boxSum_ge {f : Tensor ℝ} (hf : ∀ c, Inside e c → 0 < f c) (ls : List Nat)
    {c : Coord} (hc : Inside e c) : f c ≤ boxSum e.ext ls f c := by
  induction ls generalizing c with
  | nil => exact le_rfl
  | cons l ls ih =>
    rw [boxSum_cons]
    have h : c.set l (c l) = c := by
      funext i
      by_cases hi : i = l <;> simp [Coord.set_apply, hi]
    refine (ih hc).trans ?_
    conv_lhs => rw [← h]
    apply single_le_sum (f := fun k => boxSum e.ext ls f (c.set l k)) _ (mem_range.mpr (hc l))
    intro k hk
    have hc' : Inside e (c.set l k) := by
      intro i
      by_cases hi : i = l
      · simpa [hi] using mem_range.mp hk
      · simpa [Coord.set_ne c k hi] using hc i
    exact (hf _ hc').le.trans (ih hc')

lemma massOf_spec (ht : t.evaluable) {n : Nat} (hn : n < t.term.nodes.size) {a : Nat} {ls : List Nat}
    (h : t.massOf n = some (a, ls)) :
    a < n ∧ ∀ e : Env ℝ, t.v e n = fun d => t.v e a d / boxSum e.ext ls (t.v e a) d := by
  unfold massOf at h
  split at h <;> try contradiction
  next _ name a' b hd =>
    split at h <;> try contradiction
    next hf =>
      split at h <;> try contradiction
      next _ over u _ hb =>
        split at h <;> try contradiction
        next hw =>
          simp only [Option.ite_none_right_eq_some, Option.some.injEq, Prod.mk.injEq] at h
          obtain ⟨⟨rfl, -⟩, rfl, rfl⟩ := h
          have ops := (t.evaluable_node ht hn).2.1
          simp [hd, Node.operands] at ops
          refine ⟨ops.1, fun e => ?_⟩
          rw [t.v_fix ht e hn]
          simp only [step, hd, hf, List.map, Fn.apply]
          rw [t.v_fix ht e (ops.2.trans hn)]
          simp [step, hb, hw]

/-- A normalized measure is a simplex along its labels. -/
lemma mass_sound (ht : t.evaluable) {n : Nat} (hn : n < t.term.nodes.size) {a : Nat} {ls : List Nat}
    (h : t.massOf n = some (a, ls)) (hp : ∀ d, Inside e d → 0 < t.v e a d) {c : Coord} (hc : Inside e c) :
    0 < t.v e n c ∧ t.v e n c ≤ 1 ∧ boxSum e.ext ls (t.v e n) c = 1 := by
  obtain ⟨ha, eq⟩ := t.massOf_spec ht hn h
  have hu := boxSum_ge hp ls hc
  have p := (hp c hc).trans_le hu
  rw [eq e]
  refine ⟨div_pos (hp _ hc) p, (div_le_one p).2 hu, ?_⟩
  rw [boxSum_congr e.ext ls c (g := fun d => t.v e a d / boxSum e.ext ls (t.v e a) c) ?_,
    boxSum_div, div_self p.ne']
  intro d h _
  rw [boxSum_reads e.ext ls (t.v_reads ht e (ha.trans hn)) d c (fun l hl => h l hl.2)]

lemma sumSpan_congr (ht : t.evaluable) {a : Nat} (ha : a < t.term.nodes.size) {r r' : Nat → Span}
    (h : ∀ i ≤ a, r i = r' i) (over : List Nat) : t.sumSpan r over a = t.sumSpan r' over a := by
  unfold sumSpan
  split
  · next u ls hm => rw [h u (t.massOf_spec ht ha hm).1.le, h a le_rfl]
  · rw [h a le_rfl]

lemma unarySpan_congr (ht : t.evaluable) {a : Nat} (ha : a < t.term.nodes.size) {r r' : Nat → Span}
    (h : ∀ i ≤ a, r i = r' i) (f : Fn) : t.unarySpan r f a = t.unarySpan r' f a := by
  unfold unarySpan
  split
  · next _ name b hd =>
    have hb : b < a := (t.evaluable_node ht ha).2.1 b (by simp [hd, Node.operands])
    rw [h b hb.le, h a le_rfl]
  · rw [h a le_rfl]

lemma enclose_fix (ht : t.evaluable) {n : Nat} (hn : n < t.term.nodes.size) :
    t.ranges.getD n {} = t.enclose (t.ranges.getD · {}) n := by
  refine build_eq _ t.enclose _ (fun m hm f g h => ?_) hn
  have ops := (t.evaluable_node ht hm).2.1
  unfold enclose
  cases hd : t.nd m <;> simp only [hd, Node.operands] at ops ⊢ <;> try rfl
  case stop ls a => exact h _ (ops _ (by simp))
  case red ls over a b =>
    have ha := ops a (by simp)
    rw [t.sumSpan_congr ht (ha.trans hm) (r := fun i => (f i).span) (r' := fun i => (g i).span)
      (fun i hi => by rw [h i (lt_of_le_of_lt hi ha)]), h _ ha]
  case co ls name args =>
    split
    · next fn a _ =>
      have ha := ops a (by simp)
      rw [t.unarySpan_congr ht (ha.trans hm) (r := fun i => (f i).span) (r' := fun i => (g i).span)
        (fun i hi => by rw [h i (lt_of_le_of_lt hi ha)])]
    all_goals simp_all
  case ein ls args =>
    congr 2
    clear hd
    induction args with
    | nil => rfl
    | cons a as ih =>
      rw [List.foldr_cons, List.foldr_cons, h _ (ops a (by simp)), ih (fun i hi => ops i (by simp [hi]))]

lemma prod_mem {args : List Nat} {f : Nat → ℝ} {a : Nat → Span}
    (h : ∀ i ∈ args, (a i).Mem (f i)) :
    (args.foldr (fun i z => (a i).mul z) (Span.point 1)).Mem (prodList (args.map f)) := by
  rw [prodList_eq]
  induction args with
  | nil => simpa using Span.exactPoint 1
  | cons i is ih =>
    rw [List.map_cons, List.prod_cons, List.foldr_cons]
    exact (h i (by simp)).mul (ih fun j hj => h j (by simp [hj]))

lemma sumSpan_sound (ht : t.evaluable) (sz : t.Sized e) {a : Nat} (ha : a < t.term.nodes.size)
    {r : Nat → Span} (H : ∀ i ≤ a, ∀ c, Inside e c → (r i).Mem (t.v e i c)) (over : List Nat)
    {c : Coord} (hc : Inside e c) : (t.sumSpan r over a).Mem (boxSum e.ext over (t.v e a) c) := by
  unfold sumSpan
  split
  · next u ls hm =>
    split
    · next hb =>
      simp only [Bool.and_eq_true, beq_iff_eq] at hb
      obtain ⟨rfl, pos⟩ := hb
      have hu := (t.massOf_spec ht ha hm).1
      rw [(t.mass_sound ht ha hm (fun d h => (H u hu.le d h).1.pos pos) hc).2.2]
      simpa using Span.exactPoint 1
    · exact sum_mem sz (fun d h => H a le_rfl d h) over hc
  · exact sum_mem sz (fun d h => H a le_rfl d h) over hc

lemma unarySpan_sound (ht : t.evaluable) {a : Nat} (ha : a < t.term.nodes.size) {r : Nat → Span}
    (H : ∀ i ≤ a, ∀ c, Inside e c → (r i).Mem (t.v e i c)) (f : Fn) {c : Coord} (hc : Inside e c) :
    (t.unarySpan r f a).Mem (f.apply [t.v e a c]) := by
  unfold unarySpan
  split
  · next _ name b hd =>
    split
    · next hu =>
      obtain ⟨g, hg, hgu⟩ := (Option.any_eq_true _ _).1 hu
      have hb : b < a := (t.evaluable_node ht ha).2.1 b (by simp [hd, Node.operands])
      have hv : t.v e a c = g.apply [t.v e b c] := by
        rw [t.v_fix ht e ha]
        simp [step, hd, hg]
      rw [hv, Fn.undoes_sound hgu (H b hb.le c hc)]
      exact H b hb.le c hc
    · exact Span.unary_sound f (H a le_rfl c hc)
  · exact Span.unary_sound f (H a le_rfl c hc)

lemma enclosure_sound (ht : t.evaluable) (sz : t.Sized e) {n : Nat} (hn : n < t.term.nodes.size) :
    ∀ c, Inside e c → (t.ranges.getD n {}).span.Mem (t.v e n c) ∧
      ∀ a, (t.ranges.getD n {}).above = some a → t.v e a c ≤ t.v e n c := by
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    intro c hc
    obtain ⟨hok,ops,-⟩ := t.evaluable_node ht hn
    have H := fun i hi => ih i (ops i hi) ((ops i hi).trans hn)
    have R : ∀ i < n, ∀ c, Inside e c → (t.ranges.getD i {}).span.Mem (t.v e i c) :=
      fun i hi c hc => (ih i hi (hi.trans hn) c hc).1
    rw [enclose_fix ht hn, t.v_fix ht e hn]
    unfold enclose step
    cases hd : t.nd n <;> simp only [hd, Node.operands] at H ⊢
    all_goals try exact ⟨Span.top _, by simp⟩
    case leaf =>
      cases t.val n <;> try exact ⟨Span.top _, by simp⟩
      simp only [ofRat_real]
      exact ⟨Span.exactPoint _, by simp⟩
    case stop ls a => exact H a (by simp) c hc
    case co ls name args =>
      obtain ⟨f,hf,-⟩ := t.co_ok hok hd
      rw [hf]
      rcases args with _ | ⟨a, _ | ⟨b, _ | ⟨j,js⟩⟩⟩
      · exact ⟨Span.top _, by simp⟩
      · have ha := ops a (by simp [hd, Node.operands])
        exact ⟨t.unarySpan_sound ht (ha.trans hn) (fun i hi => R i (lt_of_le_of_lt hi ha)) f hc, by simp⟩
      · have hb := H b (by simp) c hc
        exact ⟨Span.binary_sound f (H a (by simp) c hc).1 hb.1
          (fun h => hb.2 a (by simpa using h)), by simp⟩
      · exact ⟨Span.top _, by simp⟩
    case red ls over a b =>
      obtain ⟨w, hw,-⟩ := t.red_ok hok hd
      have ha := fun d h => (H a (by simp) d h).1
      rw [hw]
      cases w
      · have hlt := ops a (by simp [hd, Node.operands])
        exact ⟨t.sumSpan_sound ht sz (hlt.trans hn) (fun i hi => R i (lt_of_le_of_lt hi hlt)) over hc, by simp⟩
      · simp only [ofNat_real]
        exact ⟨mean_mem sz ha over hc, by simp⟩
      · obtain ⟨d,hbox,eq⟩ := boxMax_attained e.ext over (t.v e a) c (fun l _ => sz.pos l)
        constructor
        · simp only [eq]
          exact ha d (hc.inBox hbox)
        · intro i hi
          cases Option.some.inj hi
          exact le_boxMax _ _ _ ⟨fun _ _ => rfl, fun l _ => hc l⟩
    case ein ls args =>
      exact ⟨sum_mem sz (fun d hd => prod_mem (fun i hi => (H i hi d hd).1)) _ hc, by simp⟩

theorem range_sound (ht : t.evaluable) (sz : t.Sized e) {n : Nat} (hn : n < t.term.nodes.size)
    {c : Coord} (hc : Inside e c) : (t.rangeAt n).Mem (t.v e n c) :=
  (enclosure_sound ht sz hn c hc).1

theorem domain_sound (ht : t.evaluable) (sz : t.Sized e) {n : Nat} (hn : n < t.term.nodes.size)
    (h : t.domain t.ranges n) {c : Coord} (hc : Inside e c)
    {ls name args} (node : t.nd n = .co ls name args) :
    match Fn.ofName name, args with
    | some .log, [a] | some .rsqrt, [a] => 0 < t.v e a c
    | some .sqrt, [a] => 0 ≤ t.v e a c
    | some .div, [_,b] => t.v e b c ≠ 0
    | _, _ => True := by
  have ops := (t.evaluable_node ht hn).2.1
  simp only [node, Node.operands] at ops
  have mem := fun i hi => range_sound ht sz ((ops i hi).trans hn) hc
  simp only [domain, node] at h
  split <;> try trivial
  all_goals simp_all only [List.mem_cons, List.not_mem_nil, or_false, Bool.or_eq_true]
  all_goals try exact (mem _ rfl).1.pos h
  all_goals try exact (mem _ rfl).1.nn h
  · rcases h with hp | hp
    · exact ((mem _ (Or.inr rfl)).1.pos hp).ne'
    · exact ne_of_lt (neg_pos.mp ((mem _ (Or.inr rfl)).2.pos hp))

end Valued
end TensorEngine.Core.Term
