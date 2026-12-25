/- Soundness of the shape guard prover (`Core/Guard.lean`): a formula `always` accepts is evaluated by Python without
   raising and holds at every integer extents ≥ 2 (`always_sound`), its terms read exactly (a floor, ceiling, Python
   modulus, floor quotient and root, max and min of rationals). -/
import Mathlib.Data.Rat.Floor
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import TensorEngine.Core.Guard

namespace TensorEngine.Core.Guard

/-- What a formula says of the extents `x`. -/
def Formula.Holds (x : Nat → Int) : Formula → Prop
  | .top => True
  | .rel .le a b => a.eval x ≤ b.eval x
  | .rel .lt a b => a.eval x < b.eval x
  | .rel .eq a b => a.eval x = b.eval x
  | .rel .ne a b => a.eval x ≠ b.eval x
  | .and p q => p.Holds x ∧ q.Holds x
  | .or p q => p.Holds x ∨ q.Holds x

/-- Python evaluates the term at the extents `x` without raising: no divisor 0, no modulus 0, no root of a negative. -/
def Expr.Defined (x : Nat → Int) : Expr → Prop
  | .const _ | .var _ => True
  | .add a b | .mul a b | .max a b | .min a b => a.Defined x ∧ b.Defined x
  | .pow a _ | .floor a | .ceil a => a.Defined x
  | .mod a d => d ≠ 0 ∧ a.Defined x
  | .fdiv a b => b.eval x ≠ 0 ∧ a.Defined x ∧ b.Defined x
  | .root a n => 1 ≤ n ∧ 0 ≤ a.eval x ∧ a.Defined x

/-- Every term of the formula is `Defined`, under either side of an `or` too. -/
def Formula.Defined (x : Nat → Int) : Formula → Prop
  | .top => True
  | .rel _ a b => a.Defined x ∧ b.Defined x
  | .and p q | .or p q => p.Defined x ∧ q.Defined x

variable (m : Nat → Nat)

/-! ### Monomials and polynomials -/

private theorem mono_foldr (v : Mono) (init : Rat) :
    v.foldr (fun i acc => (m i : Rat) * acc) init = Mono.eval m v * init := by
  induction v generalizing init with
  | nil => simp [Mono.eval]
  | cons i v ih => simp only [Mono.eval, List.foldr_cons] at ih ⊢; rw [ih init, ih 1]; ring

private theorem mono_append (u v : Mono) : Mono.eval m (u ++ v) = Mono.eval m u * Mono.eval m v := by
  simp only [Mono.eval, List.foldr_append]; exact mono_foldr m u _

private theorem mono_cons (i : Nat) (v : Mono) : Mono.eval m (i :: v) = m i * Mono.eval m v := rfl

private theorem mono_perm {u v : Mono} (h : u.Perm v) : Mono.eval m u = Mono.eval m v := by
  induction h with
  | nil => rfl
  | cons i _ ih => rw [mono_cons, mono_cons, ih]
  | swap i j v => rw [mono_cons, mono_cons, mono_cons, mono_cons]; ring
  | trans _ _ ih₁ ih₂ => rw [ih₁, ih₂]

private theorem mono_nonneg (v : Mono) : 0 ≤ Mono.eval m v := by
  induction v with
  | nil => simp [Mono.eval]
  | cons i v ih => rw [mono_cons]; exact mul_nonneg (by positivity) ih

private theorem mono_int (v : Mono) : ∃ z : Int, Mono.eval m v = z := by
  induction v with
  | nil => exact ⟨1, by simp [Mono.eval]⟩
  | cons i v ih =>
    obtain ⟨z, hz⟩ := ih
    exact ⟨m i * z, by rw [mono_cons, hz]; push_cast; ring⟩

private theorem eval_nil : Poly.eval m [] = 0 := rfl

private theorem eval_cons (t : Mono × Rat) (p : Poly) : Poly.eval m (t :: p) = t.2 * t.1.eval m + p.eval m := rfl

private theorem eval_append (p q : Poly) : Poly.eval m (p ++ q) = Poly.eval m p + Poly.eval m q := by
  induction p with
  | nil => simp [eval_nil]
  | cons t p ih => rw [List.cons_append, eval_cons, eval_cons, ih]; ring

private theorem eval_scale (c : Rat) (p : Poly) : Poly.eval m (p.scale c) = c * Poly.eval m p := by
  induction p with
  | nil => simp [Poly.scale, eval_nil]
  | cons t p ih =>
    simp only [Poly.scale, List.map_cons] at ih ⊢
    rw [eval_cons, eval_cons, ih]; ring

private theorem eval_map_mul (s : Mono × Rat) (q : Poly) :
    Poly.eval m (q.map fun t => ((s.1 ++ t.1).mergeSort, s.2 * t.2)) = s.2 * Mono.eval m s.1 * Poly.eval m q := by
  induction q with
  | nil => simp [eval_nil]
  | cons t q ih =>
    rw [List.map_cons, eval_cons, eval_cons, ih, mono_perm m (List.mergeSort_perm _ _), mono_append]
    ring

private theorem eval_mul (p q : Poly) : Poly.eval m (p.mul q) = Poly.eval m p * Poly.eval m q := by
  induction p with
  | nil => simp [Poly.mul, eval_nil]
  | cons s p ih =>
    simp only [Poly.mul, List.flatMap_cons] at ih ⊢
    rw [eval_append, ih, eval_cons, eval_map_mul]
    ring

private theorem eval_pow (p : Poly) (n : Nat) : Poly.eval m (p.pow n) = Poly.eval m p ^ n := by
  induction n with
  | zero => simp [Poly.pow, eval_cons, eval_nil, Mono.eval]
  | succ n ih => rw [Poly.pow, eval_mul, ih, pow_succ]

private theorem eval_insert (t : Mono × Rat) (p : Poly) :
    Poly.eval m (Poly.insert t p) = t.2 * Mono.eval m t.1 + Poly.eval m p := by
  induction p with
  | nil => simp [Poly.insert, eval_cons, eval_nil]
  | cons s p ih =>
    unfold Poly.insert
    split_ifs with h
    · have h' : s.1 = t.1 := by simpa using h
      rw [eval_cons, eval_cons]; simp only; rw [h']; ring
    · rw [eval_cons, eval_cons, ih]; ring

private theorem eval_filter_nonzero (p : Poly) : Poly.eval m (p.filter (·.2 != 0)) = Poly.eval m p := by
  induction p with
  | nil => rfl
  | cons t p ih =>
    by_cases h : t.2 = 0
    · rw [List.filter_cons_of_neg (by simp [h]), ih, eval_cons, h]; ring
    · rw [List.filter_cons_of_pos (by simp [h]), eval_cons, eval_cons, ih]

private theorem eval_collect (p : Poly) : Poly.eval m p.collect = Poly.eval m p := by
  rw [Poly.collect, eval_filter_nonzero]
  induction p with
  | nil => rfl
  | cons t p ih => rw [List.foldr_cons, eval_insert, ih, eval_cons]

private theorem nonneg_sound {p : Poly} (h : p.nonneg = true) : 0 ≤ Poly.eval m p := by
  induction p with
  | nil => exact le_refl _
  | cons t p ih =>
    simp only [Poly.nonneg, List.all_cons, Bool.and_eq_true, decide_eq_true_eq] at h
    rw [eval_cons]
    exact add_nonneg (mul_nonneg h.1 (mono_nonneg m _)) (ih h.2)

private theorem pos_sound {p : Poly} (h : p.pos = true) : 0 < Poly.eval m p := by
  simp only [Poly.pos, Bool.and_eq_true, List.any_eq_true, decide_eq_true_eq] at h
  obtain ⟨hn, t, ht, he, hc⟩ := h
  induction p with
  | nil => simp at ht
  | cons s p ih =>
    simp only [Poly.nonneg, List.all_cons, Bool.and_eq_true, decide_eq_true_eq] at hn
    rw [eval_cons]
    rcases List.mem_cons.mp ht with rfl | ht
    · have : t.1 = [] := List.isEmpty_iff.mp he
      rw [this]
      have := nonneg_sound m hn.2
      simp only [Mono.eval, List.foldr_nil, mul_one]
      linarith
    · have := ih hn.2 ht
      have := mul_nonneg hn.1 (mono_nonneg m s.1)
      linarith

private theorem eval_split (p : Poly) (f : Mono × Rat → Bool) :
    Poly.eval m p = Poly.eval m (p.filter f) + Poly.eval m (p.filter (fun t => !f t)) := by
  induction p with
  | nil => simp [eval_nil]
  | cons t p ih =>
    by_cases h : f t
    · rw [List.filter_cons_of_pos h, List.filter_cons_of_neg (by simp [h]), eval_cons, eval_cons, ih]; ring
    · rw [List.filter_cons_of_neg h, List.filter_cons_of_pos (by simp [h]), eval_cons, eval_cons, ih]; ring

private theorem eval_constants (p : Poly) (h : ∀ t ∈ p, t.1.isEmpty = true) :
    Poly.eval m p = p.foldr (fun t acc => t.2 + acc) 0 := by
  induction p with
  | nil => rfl
  | cons t p ih =>
    rw [eval_cons, List.foldr_cons, ih (fun s hs => h s (List.mem_cons_of_mem _ hs)),
      List.isEmpty_iff.mp (h t List.mem_cons_self)]
    simp [Mono.eval]

private theorem eval_integral (p : Poly) (h : ∀ t ∈ p, t.2.den = 1) : ∃ z : Int, Poly.eval m p = z := by
  induction p with
  | nil => exact ⟨0, by simp [eval_nil]⟩
  | cons t p ih =>
    obtain ⟨z, hz⟩ := ih (fun s hs => h s (List.mem_cons_of_mem _ hs))
    obtain ⟨w, hw⟩ := mono_int m t.1
    have ht := Rat.coe_int_num_of_den_eq_one (h t List.mem_cons_self)
    refine ⟨t.2.num * w + z, ?_⟩
    rw [eval_cons, hz, hw]
    conv_lhs => rw [← ht]
    push_cast; ring

private theorem floorPoly_sound {p q : Poly} (h : floorPoly p = .ok q) :
    Poly.eval m q = (((Poly.eval m p).floor : Int) : Rat) := by
  unfold floorPoly at h
  split at h
  · cases h
  · cases h
  · rename_i hnone
    cases h
    have hall := List.find?_eq_none.mp hnone
    obtain ⟨z, hz⟩ := eval_integral m (p.filter (!·.1.isEmpty)) (fun t ht => by
      have ⟨hp, hf⟩ := List.mem_filter.mp ht
      have := hall t hp
      simp only [Bool.not_eq_true', Bool.and_eq_true, bne_iff_ne, ne_eq, not_and, not_not] at this hf
      simpa using this (by simpa using hf))
    have hc := eval_constants m (p.filter (·.1.isEmpty)) (fun t ht => (List.mem_filter.mp ht).2)
    rw [eval_split m p (·.1.isEmpty), hc, eval_append, hz, eval_cons, eval_nil, Rat.floor_add_intCast]
    simp only [Mono.eval, List.foldr_nil, mul_one, add_zero]
    push_cast
    ring

/-! ### Translation -/

/-- The natural base + j is atom atoms[j] at the extents, a root r of a with r ^ n ≤ a. -/
def Atoms (σ : Subst) (base : Nat) (atoms : List Expr) (m : Nat → Nat) : Prop :=
  ∀ j (h : j < atoms.length), ((σ.at m (base + j) : Int) : Rat) = atoms[j].eval (σ.at m) ∧
    ∀ a n, atoms[j] = .root a n → ((σ.at m (base + j) : Int) : Rat) ^ n ≤ a.eval (σ.at m)

private theorem eval_varPoly (σ : Subst) (i : Nat) : Poly.eval m (varPoly σ i) = ((σ.at m i : Int) : Rat) := by
  simp [varPoly, eval_cons, eval_nil, Mono.eval, Subst.at]

private theorem position_sound {e : Expr} :
    ∀ {atoms : List Expr} {j : Nat}, position e atoms = some j → ∃ h : j < atoms.length, atoms[j] = e := by
  intro atoms
  induction atoms with
  | nil => intro j h; simp [position] at h
  | cons t ts ih =>
    intro j h
    unfold position at h
    split_ifs at h with ht
    · cases h; exact ⟨by simp, by simpa using ht⟩
    · obtain ⟨k, hk, rfl⟩ := Option.map_eq_some_iff.mp h
      obtain ⟨hl, he⟩ := ih hk
      exact ⟨by simp; omega, by simpa using he⟩

private theorem quotient_sound {a b q : Poly} (h : quotient a b = .ok q) :
    Poly.eval m q = (((Poly.eval m a / Poly.eval m b).floor : Int) : Rat) := by
  simp only [quotient] at h
  split at h
  · rename_i k hk
    cases h
    have hb := List.find?_some hk
    simp only [Bool.and_eq_true, bounds] at hb
    have hlo := nonneg_sound m hb.1
    have hhi := nonneg_sound m hb.2
    simp only [eval_collect, eval_append, eval_scale, eval_cons, eval_nil, Mono.eval, List.foldr_nil] at hlo hhi
    have hpos : 0 < Poly.eval m b := by nlinarith
    have hfl : (Poly.eval m a / Poly.eval m b).floor = k := by
      rw [Rat.floor_def, ← Rat.floor_def', Int.floor_eq_iff]
      constructor
      · rw [le_div_iff₀ hpos]; linarith
      · rw [div_lt_iff₀ hpos]; linarith
    simp [eval_cons, eval_nil, Mono.eval, hfl]
  · cases h

private theorem translate_sound (σ : Subst) (base : Nat) (atoms : List Expr) (ha : Atoms σ base atoms m) :
    ∀ (e : Expr) (p : Poly), translate σ base atoms e = .ok p → Poly.eval m p = e.eval (σ.at m) := by
  intro e
  induction e with
  | const q => intro p h; cases h; simp [eval_cons, eval_nil, Mono.eval, Expr.eval]
  | var i => intro p h; cases h; rw [eval_varPoly]; rfl
  | fdiv a b iha ihb =>
    intro p h
    simp only [translate] at h
    split at h
    · rename_i j hj
      cases h
      obtain ⟨hl, he⟩ := position_sound hj
      rw [eval_varPoly, (ha j hl).1, he]
    · simp only [bind, Except.bind] at h
      split at h <;> try cases h
      rename_i pa hpa
      split at h <;> try cases h
      rename_i pb hpb
      rw [quotient_sound m h, eval_collect, eval_collect, iha _ hpa, ihb _ hpb]; rfl
  | root a n _ =>
    intro p h
    simp only [translate] at h
    split at h
    · rename_i j hj
      cases h
      obtain ⟨hl, he⟩ := position_sound hj
      rw [eval_varPoly, (ha j hl).1, he]
    · cases h
  | add a b iha ihb =>
    intro p h
    simp only [translate, bind, Except.bind, pure, Except.pure] at h
    split at h <;> try cases h
    rename_i pa hpa
    split at h <;> try cases h
    rename_i pb hb
    rw [eval_append, iha _ hpa, ihb _ hb]; rfl
  | mul a b iha ihb =>
    intro p h
    simp only [translate, bind, Except.bind, pure, Except.pure] at h
    split at h <;> try cases h
    rename_i pa hpa
    split at h <;> try cases h
    rename_i pb hb
    rw [eval_mul, iha _ hpa, ihb _ hb]; rfl
  | pow a n iha =>
    intro p h
    simp only [translate, bind, Except.bind, pure, Except.pure, throw, throwThe, MonadExceptOf.throw] at h
    split at h
    · cases h
    · split at h <;> try cases h
      rename_i pa hpa
      rw [eval_collect, eval_pow, iha _ hpa]; rfl
  | floor a iha =>
    intro p h
    simp only [translate, bind, Except.bind] at h
    split at h <;> try cases h
    rename_i pa hpa
    rw [floorPoly_sound m h, eval_collect, iha _ hpa]; rfl
  | ceil a iha =>
    intro p h
    simp only [translate, bind, Except.bind, pure, Except.pure] at h
    split at h <;> try cases h
    rename_i pa hpa
    split at h <;> try cases h
    rename_i pf hf
    rw [eval_scale, floorPoly_sound m hf, eval_collect, eval_scale, iha _ hpa, Expr.eval,
      Rat.ceil_eq_neg_floor_neg]
    simp only [neg_one_mul, Int.cast_neg]
  | mod a d iha =>
    intro p h
    simp only [translate, bind, Except.bind, pure, Except.pure, throw, throwThe, MonadExceptOf.throw] at h
    split at h
    · cases h
    · split at h <;> try cases h
      rename_i pa hpa
      split at h <;> try cases h
      rename_i pf hf
      rw [eval_append, eval_scale, floorPoly_sound m hf, eval_collect, eval_scale, iha _ hpa, Expr.eval]
      simp only [mul_one, div_eq_inv_mul]
      ring
  | max a b iha ihb =>
    intro p h
    simp only [translate, bind, Except.bind, pure, Except.pure] at h
    split at h <;> try cases h
    rename_i pa hpa
    split at h <;> try cases h
    rename_i pb hb
    have hd := eval_collect m (pa ++ pb.scale (-1))
    rw [eval_append, eval_scale, iha _ hpa, ihb _ hb] at hd
    split_ifs at h with h1 h2
    · cases h
      have := nonneg_sound m h1
      rw [iha _ hpa, Expr.eval, max_eq_left (by linarith)]
    · cases h
      have := nonneg_sound m h2
      rw [eval_scale] at this
      rw [ihb _ hb, Expr.eval, max_eq_right (by linarith)]
  | min a b iha ihb =>
    intro p h
    simp only [translate, bind, Except.bind, pure, Except.pure] at h
    split at h <;> try cases h
    rename_i pa hpa
    split at h <;> try cases h
    rename_i pb hb
    have hd := eval_collect m (pa ++ pb.scale (-1))
    rw [eval_append, eval_scale, iha _ hpa, ihb _ hb] at hd
    split_ifs at h with h1 h2
    · cases h
      have := nonneg_sound m h1
      rw [ihb _ hb, Expr.eval, min_eq_right (by linarith)]
    · cases h
      have := nonneg_sound m h2
      rw [eval_scale] at this
      rw [iha _ hpa, Expr.eval, min_eq_left (by linarith)]

private theorem difference_sound {σ : Subst} {base : Nat} {atoms : List Expr} (ha : Atoms σ base atoms m)
    {a b : Expr} {d : Poly} (h : difference σ base atoms a b = .ok d) :
    Poly.eval m d = b.eval (σ.at m) - a.eval (σ.at m) := by
  simp only [difference, bind, Except.bind, pure, Except.pure] at h
  split at h <;> try cases h
  rename_i pb hb
  split at h <;> try cases h
  rename_i pa hpa
  rw [eval_collect, eval_append, eval_scale, translate_sound m σ base atoms ha _ _ hb,
    translate_sound m σ base atoms ha _ _ hpa]
  ring

private theorem facts_sound {σ : Subst} {base : Nat} {atoms : List Expr} (ha : Atoms σ base atoms m) :
    ∀ h ∈ facts σ base atoms, 0 ≤ Poly.eval m h := by
  intro h hh
  simp only [facts, List.mem_filterMap, List.mem_range] at hh
  obtain ⟨j, hj, hs⟩ := hh
  rw [List.getElem?_eq_getElem hj] at hs
  have hat := ha j hj
  generalize atoms[j] = t at hs hat
  cases t <;> simp only [reduceCtorEq] at hs
  rename_i a n
  split at hs
  · rename_i p hp
    cases hs
    rw [eval_collect, eval_append, eval_scale, eval_pow, eval_varPoly, translate_sound m σ base atoms ha _ _ hp]
    linarith [hat.2 a n rfl]
  · cases hs

private theorem lowered_le {hs : List Poly} (hh : ∀ h ∈ hs, 0 ≤ Poly.eval m h) (d : Poly) :
    ∀ e ∈ lowered hs d, Poly.eval m e ≤ Poly.eval m d := by
  intro e he
  simp only [lowered, List.mem_cons, List.mem_map] at he
  rcases he with rfl | ⟨h, hmem, rfl⟩
  · exact le_rfl
  · rw [eval_collect, eval_append, eval_scale]
    linarith [hh h hmem]

private theorem check_sound (σ : Subst) (base : Nat) (atoms : List Expr) (ha : Atoms σ base atoms m) :
    ∀ f : Formula, check σ base atoms f = .ok () → f.Holds (σ.at m) := by
  intro f
  induction f with
  | top => intro; trivial
  | rel r a b =>
    intro h
    simp only [check, bind, Except.bind] at h
    split at h
    · cases h
    · rename_i d hd
      have hv := difference_sound m ha hd
      have hl := lowered_le m (facts_sound m ha)
      split_ifs at h with hp
      cases r <;> simp only [Bool.or_eq_true, List.isEmpty_iff, List.any_eq_true] at hp <;> simp only [Formula.Holds]
      · obtain ⟨e, he, hp⟩ := hp
        linarith [nonneg_sound m hp, hl d e he]
      · obtain ⟨e, he, hp⟩ := hp
        linarith [pos_sound m hp, hl d e he]
      · rw [hp, eval_nil] at hv; linarith
      · rcases hp with ⟨e, he, hp⟩ | ⟨e, he, hp⟩
        · have := pos_sound m hp
          have := hl d e he
          intro
          linarith
        · have := pos_sound m hp
          have := hl _ e he
          rw [eval_scale] at this
          intro
          linarith
  | and p q ihp ihq =>
    intro h
    simp only [check, bind, Except.bind] at h
    split at h
    · cases h
    · rename_i hp
      exact ⟨ihp hp, ihq h⟩
  | or p q ihp ihq =>
    intro h
    simp only [check] at h
    split at h
    · rename_i hp; exact Or.inl (ihp hp)
    · split at h
      · rename_i hq; exact Or.inr (ihq hq)
      · cases h

/-! ### The search -/

private theorem residue_at (σ : Subst) (i d : Nat) :
    (σ.residue i d (m i % d)).at (Function.update m i (m i / d)) = σ.at m := by
  funext j
  by_cases hj : j = i
  · subst hj
    simp only [Subst.at, Subst.residue, ite_true, Function.update_self]
    have := Nat.div_add_mod (m j) d
    have : ((m j : Nat) : Int) = d * (m j / d : Nat) + (m j % d : Nat) := by exact_mod_cast this.symm
    rw [this]; push_cast; ring
  · simp [Subst.at, Subst.residue, hj]

private theorem zero_at (σ : Subst) (i : Nat) (h0 : m i = 0) : (σ.zero i).at m = σ.at m := by
  funext j
  by_cases hj : j = i
  · subst hj; simp [Subst.at, Subst.zero, h0]
  · simp [Subst.at, Subst.zero, hj]

private theorem succ_at (σ : Subst) (i k : Nat) (hk : m i = k + 1) :
    (σ.succ i).at (Function.update m i k) = σ.at m := by
  funext j
  by_cases hj : j = i
  · subst hj; simp only [Subst.at, Subst.succ, ite_true, Function.update_self, hk]; push_cast; ring
  · simp [Subst.at, Subst.succ, hj]

private theorem fix_at (σ : Subst) (i r : Nat) (hr : m i = r) : (σ.fix i r).at m = σ.at m := by
  funext j
  by_cases hj : j = i
  · subst hj; simp only [Subst.at, Subst.fix, ite_true, hr]; push_cast; ring
  · simp [Subst.at, Subst.fix, hj]

private theorem lift_at (σ : Subst) (i t : Nat) (ht : t ≤ m i) :
    (σ.lift i t).at (Function.update m i (m i - t)) = σ.at m := by
  funext j
  by_cases hj : j = i
  · subst hj
    simp only [Subst.at, Subst.lift, ite_true, Function.update_self]
    rw [Nat.cast_sub ht]
    push_cast; ring
  · simp [Subst.at, Subst.lift, hj]

private theorem prove_sound (f : Formula) (base : Nat) (atoms : List Expr) :
    ∀ fuel budget σ, prove f base atoms fuel budget σ = true → ∀ m, Atoms σ base atoms m → f.Holds (σ.at m) := by
  intro fuel
  induction fuel with
  | zero => intro _ _ h; simp [prove] at h
  | succ fuel ih =>
    intro budget σ h m ha
    simp only [prove] at h
    split at h
    · rename_i hc; exact check_sound m σ base atoms ha f hc
    · rename_i i d _
      simp only [Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range] at h
      have hd : 0 < d := by omega
      have hσ := residue_at m σ i d
      have := ih _ _ (h.2 (m i % d) (Nat.mod_lt _ hd)) (Function.update m i (m i / d)) (by
        intro j hj; rw [hσ]; exact ha j hj)
      rwa [hσ] at this
    · rename_i i _
      simp only [Bool.and_eq_true, decide_eq_true_eq] at h
      rcases hm : m i with _ | k
      · have hσ := zero_at m σ i hm
        have := ih _ _ h.1.2 m (by intro j hj; rw [hσ]; exact ha j hj)
        rwa [hσ] at this
      · have hσ := succ_at m σ i k hm
        have := ih _ _ h.2 (Function.update m i k) (by intro j hj; rw [hσ]; exact ha j hj)
        rwa [hσ] at this
    · rename_i i t _
      simp only [Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range] at h
      by_cases hm : m i < t
      · have hσ := fix_at m σ i (m i) rfl
        have := ih _ _ (h.1.2 (m i) hm) m (by intro j hj; rw [hσ]; exact ha j hj)
        rwa [hσ] at this
      · have hσ := lift_at m σ i t (by omega)
        have := ih _ _ h.2 (Function.update m i (m i - t)) (by intro j hj; rw [hσ]; exact ha j hj)
        rwa [hσ] at this
    · cases h

/-! ### Extents below the span -/

/-- Every extent index below n. -/
def Expr.Below (n : Nat) : Expr → Prop
  | .const _ => True
  | .var i => i < n
  | .add a b | .mul a b | .max a b | .min a b | .fdiv a b => a.Below n ∧ b.Below n
  | .pow a _ | .floor a | .ceil a | .mod a _ | .root a _ => a.Below n

def Formula.Below (n : Nat) : Formula → Prop
  | .top => True
  | .rel _ a b => a.Below n ∧ b.Below n
  | .and p q | .or p q => p.Below n ∧ q.Below n

private theorem Expr.below_mono {n n' : Nat} (hn : n ≤ n') : ∀ e : Expr, e.Below n → e.Below n' := by
  intro e
  induction e <;> simp only [Expr.Below] at * <;> first | omega | trivial | tauto

private theorem Expr.below_span : ∀ e : Expr, e.Below e.span := by
  intro e
  induction e with
  | const => trivial
  | var i => simp [Expr.Below, Expr.span]
  | add a b iha ihb | mul a b iha ihb | max a b iha ihb | min a b iha ihb | fdiv a b iha ihb =>
    exact ⟨Expr.below_mono (Nat.le_max_left _ _) a iha, Expr.below_mono (Nat.le_max_right _ _) b ihb⟩
  | pow a _ iha | floor a iha | ceil a iha | mod a _ iha | root a _ iha => exact iha

private theorem Formula.below_span : ∀ f : Formula, f.Below f.span := by
  intro f
  induction f with
  | top => trivial
  | rel _ a b =>
    exact ⟨Expr.below_mono (Nat.le_max_left _ _) a (Expr.below_span a),
      Expr.below_mono (Nat.le_max_right _ _) b (Expr.below_span b)⟩
  | and p q ihp ihq | or p q ihp ihq =>
    exact ⟨Formula.below_mono' (Nat.le_max_left _ _) p ihp, Formula.below_mono' (Nat.le_max_right _ _) q ihq⟩
where
  Formula.below_mono' {n n' : Nat} (hn : n ≤ n') : ∀ f : Formula, f.Below n → f.Below n' := by
    intro f
    induction f with
    | top => intro; trivial
    | rel _ a b => intro h; exact ⟨Expr.below_mono hn a h.1, Expr.below_mono hn b h.2⟩
    | and p q ihp ihq | or p q ihp ihq => intro h; exact ⟨ihp h.1, ihq h.2⟩

private theorem Expr.quotients_below {n : Nat} :
    ∀ e : Expr, e.Below n → ∀ t ∈ e.quotients, t.Below n := by
  intro e
  induction e with
  | const | var => intro _ t ht; simp [Expr.quotients] at ht
  | fdiv a b iha ihb =>
    intro h t ht
    simp only [Expr.quotients, List.mem_cons, List.mem_append] at ht
    rcases ht with rfl | ht | ht
    · exact h
    · exact iha h.1 t ht
    · exact ihb h.2 t ht
  | root a n iha =>
    intro h t ht
    simp only [Expr.quotients, List.mem_cons] at ht
    rcases ht with rfl | ht
    · exact h
    · exact iha h t ht
  | add a b iha ihb | mul a b iha ihb | max a b iha ihb | min a b iha ihb =>
    intro h t ht
    simp only [Expr.quotients, List.mem_append] at ht
    rcases ht with ht | ht
    · exact iha h.1 t ht
    · exact ihb h.2 t ht
  | pow a _ iha | floor a iha | ceil a iha | mod a _ iha => intro h t ht; exact iha h t ht

private theorem Formula.quotients_below {n : Nat} :
    ∀ f : Formula, f.Below n → ∀ t ∈ f.quotients, t.Below n := by
  intro f
  induction f with
  | top => intro _ t ht; simp [Formula.quotients] at ht
  | rel _ a b =>
    intro h t ht
    simp only [Formula.quotients, List.mem_append] at ht
    rcases ht with ht | ht
    · exact Expr.quotients_below a h.1 t ht
    · exact Expr.quotients_below b h.2 t ht
  | and p q ihp ihq | or p q ihp ihq =>
    intro h t ht
    simp only [Formula.quotients, List.mem_append] at ht
    rcases ht with ht | ht
    · exact ihp h.1 t ht
    · exact ihq h.2 t ht

private theorem Expr.eval_congr {n : Nat} {x y : Nat → Int} (hxy : ∀ i < n, x i = y i) :
    ∀ e : Expr, e.Below n → e.eval x = e.eval y := by
  intro e
  induction e <;> intro h <;> simp only [Expr.Below] at h <;> simp only [Expr.eval, *]

private theorem Formula.holds_congr {n : Nat} {x y : Nat → Int} (hxy : ∀ i < n, x i = y i) :
    ∀ f : Formula, f.Below n → (f.Holds x ↔ f.Holds y) := by
  intro f
  induction f with
  | top => intro; exact Iff.rfl
  | rel r a b =>
    intro h
    cases r <;> simp only [Formula.Holds, Expr.eval_congr hxy a h.1, Expr.eval_congr hxy b h.2]
  | and p q ihp ihq => intro h; simp only [Formula.Holds, ihp h.1, ihq h.2]
  | or p q ihp ihq => intro h; simp only [Formula.Holds, ihp h.1, ihq h.2]

private theorem rootBelow_spec (q : Rat) (n : Nat) :
    ∀ k, rootBelow q n k = 0 ∨ ((rootBelow q n k : Nat) : Rat) ^ n ≤ q := by
  intro k
  induction k with
  | zero => exact Or.inl rfl
  | succ k ih =>
    simp only [rootBelow]
    split_ifs with h
    · exact Or.inr h
    · exact ih

private theorem rootBelow_ge (q : Rat) (n j : Nat) (hj : 1 ≤ j) (hq : ((j : Nat) : Rat) ^ n ≤ q) :
    ∀ k, j ≤ k → j ≤ rootBelow q n k := by
  intro k
  induction k with
  | zero => intro; omega
  | succ k ih =>
    intro hk
    simp only [rootBelow]
    split_ifs with h
    · exact hk
    · rcases Nat.eq_or_lt_of_le hk with rfl | hk
      · exact absurd hq h
      · exact ih (by omega)

/-- A root is a natural r, r ^ n ≤ a where a ≥ 0, and at least k where a ≥ k ^ n. -/
private theorem root_eval (a : Expr) (n k : Nat) (x : Nat → Int) :
    ∃ r : Nat, (Expr.root a n).eval x = r ∧ (1 ≤ n → 0 ≤ a.eval x → (r : Rat) ^ n ≤ a.eval x) ∧
      (1 ≤ n → ((k ^ n : Nat) : Rat) ≤ a.eval x → k ≤ r) := by
  refine ⟨_, rfl, fun hn h0 => ?_, fun hn h => ?_⟩
  · rcases rootBelow_spec (a.eval x) n (a.eval x).floor.toNat with h | h
    · rw [h]; simp [zero_pow (by omega : n ≠ 0), h0]
    · exact h
  · rcases Nat.eq_zero_or_pos k with rfl | hk1
    · exact Nat.zero_le _
    have hk : k ≤ (a.eval x).floor.toNat := by
      have : ((k ^ n : Nat) : Int) ≤ (a.eval x).floor := by
        rw [Rat.floor_def, ← Rat.floor_def']
        exact Int.le_floor.mpr (by exact_mod_cast h)
      have := Nat.le_self_pow (by omega : n ≠ 0) k
      omega
    exact rootBelow_ge _ n k hk1 (by exact_mod_cast h) _ hk

private theorem Expr.natural_sound {x : Nat → Int} (hx : ∀ i, 0 ≤ x i) :
    ∀ e : Expr, e.natural = true → 0 ≤ e.eval x := by
  intro e
  induction e with
  | const q => intro h; simpa [Expr.natural, Expr.eval] using h
  | var i => intro; simp only [Expr.eval]; exact_mod_cast hx i
  | root a n => intro; simp only [Expr.eval]; positivity
  | add a b iha ihb =>
    intro h; simp only [Expr.natural, Bool.and_eq_true] at h; simp only [Expr.eval]; linarith [iha h.1, ihb h.2]
  | mul a b iha ihb =>
    intro h; simp only [Expr.natural, Bool.and_eq_true] at h; exact mul_nonneg (iha h.1) (ihb h.2)
  | fdiv a b iha ihb =>
    intro h
    simp only [Expr.natural, Bool.and_eq_true] at h
    simp only [Expr.eval]
    rw [Rat.floor_def, ← Rat.floor_def']
    exact_mod_cast Int.floor_nonneg.mpr (div_nonneg (iha h.1) (ihb h.2))
  | min a b iha ihb =>
    intro h; simp only [Expr.natural, Bool.and_eq_true] at h; exact le_min (iha h.1) (ihb h.2)
  | max a b iha ihb =>
    intro h
    simp only [Expr.natural, Bool.or_eq_true] at h
    rcases h with h | h
    · exact le_trans (iha h) (le_max_left _ _)
    · exact le_trans (ihb h) (le_max_right _ _)
  | pow a n iha => intro h; exact pow_nonneg (iha h) n
  | floor a iha =>
    intro h
    simp only [Expr.eval]
    rw [Rat.floor_def, ← Rat.floor_def']
    exact_mod_cast Int.floor_nonneg.mpr (iha h)
  | ceil a iha =>
    intro h
    simp only [Expr.eval]
    have := @Rat.le_ceil (a.eval x)
    have := iha h
    exact_mod_cast (show (0 : Rat) ≤ ((a.eval x).ceil : Rat) by linarith)
  | mod a d => intro h; simp [Expr.natural] at h

private theorem lower_spec (base : Nat) (atoms : List Expr) (low : Nat → Int) (t : Expr) :
    ∀ k, lower base atoms low t k = 0 ∨ bound base atoms low t (lower base atoms low t k) = true := by
  intro k
  induction k with
  | zero => exact Or.inl rfl
  | succ k ih =>
    simp only [lower]
    split_ifs with h
    · exact Or.inr h
    · exact ih

private theorem lookup_cons (j : Nat) (v : Int) (l : List (Nat × Int)) (i : Nat) :
    lookup ((j, v) :: l) i = if j = i then v else lookup l i := by
  by_cases h : j = i <;> simp [lookup, h]

/-- A guard `always` accepts is defined and holds at every integer extents ≥ 2. -/
theorem always_sound {f : Formula} (h : always f = true) (x : Nat → Int) (hx : ∀ i, 2 ≤ x i) :
    f.Defined x ∧ f.Holds x := by
  simp only [always, Bool.or_eq_true, Bool.and_eq_true, List.all_eq_true] at h
  set base := f.span
  set atoms := f.quotients
  have hbelow : f.Below base := Formula.below_span f
  -- under lows `low`, the naturals: x_i - 2 for an extent, an atom's value less its low for base + j
  let mOf : (Nat → Int) → Nat → Nat := fun low i =>
    if i < base then (x i - 2).toNat
    else if hj : i - base < atoms.length then ((atoms[i - base].eval x).floor - low (i - base)).toNat else 0
  have hy : ∀ low low' : Nat → Int, ∀ i < base, (start base low').at (mOf low) i = x i := by
    intro low low' i hi
    simp only [Subst.at, start, hi, ite_true, mOf]
    rw [Int.toNat_of_nonneg (by linarith [hx i])]
    push_cast; ring
  have hholds : ∀ g : Formula, holds base g = true → g.Below base → g.Holds x := fun g hg hgb =>
    (Formula.holds_congr (hy (fun _ => 0) _) g hgb).mp
      (prove_sound g base [] _ _ _ hg _ (fun j hj => absurd hj (by simp)))
  have hnonneg : ∀ a : Expr, nonneg base a = true → a.Below base → 0 ≤ a.eval x := by
    intro a ha hb
    simp only [nonneg, Bool.or_eq_true] at ha
    rcases ha with ha | ha
    · exact Expr.natural_sound (fun i => by linarith [hx i]) a ha
    · simpa [Formula.Holds, Expr.eval] using hholds _ ha ⟨trivial, hb⟩
  -- Python raises at no extents, each divisor proved at least 1 by `one`
  have hsafeE : ∀ one : Expr → Bool, (∀ b, one b = true → b.Below base → 1 ≤ b.eval x) →
      ∀ e : Expr, e.safe base one = true → e.Below base → e.Defined x := by
    intro one hone e
    induction e with
    | const | var => intros; trivial
    | add a b iha ihb | mul a b iha ihb | max a b iha ihb | min a b iha ihb =>
      intro hs hb
      simp only [Expr.safe, Bool.and_eq_true] at hs
      exact ⟨iha hs.1 hb.1, ihb hs.2 hb.2⟩
    | pow a _ iha | floor a iha | ceil a iha => exact iha
    | mod a d iha =>
      intro hs hb
      simp only [Expr.safe, Bool.and_eq_true, bne_iff_ne, ne_eq] at hs
      exact ⟨hs.1, iha hs.2 hb⟩
    | fdiv a b iha ihb =>
      intro hs hb
      simp only [Expr.safe, Bool.and_eq_true] at hs
      exact ⟨by linarith [hone b hs.2 hb.2], iha hs.1.1 hb.1, ihb hs.1.2 hb.2⟩
    | root a n iha =>
      intro hs hb
      simp only [Expr.safe, Bool.and_eq_true, decide_eq_true_eq] at hs
      exact ⟨hs.1.1, hnonneg a hs.2 hb, iha hs.1.2 hb⟩
  have hsafeF : ∀ one : Expr → Bool, (∀ b, one b = true → b.Below base → 1 ≤ b.eval x) →
      ∀ g : Formula, g.safe base one = true → g.Below base → g.Defined x := by
    intro one hone g
    induction g with
    | top => intros; trivial
    | rel _ a b =>
      intro hs hb
      simp only [Formula.safe, Bool.and_eq_true] at hs
      exact ⟨hsafeE one hone a hs.1 hb.1, hsafeE one hone b hs.2 hb.2⟩
    | and p q ihp ihq | or p q ihp ihq =>
      intro hs hb
      simp only [Formula.safe, Bool.and_eq_true] at hs
      exact ⟨ihp hs.1 hb.1, ihq hs.2 hb.2⟩
  rcases h with ⟨⟨hatoms, hsafe⟩, hf⟩ | ⟨hsafe, hf⟩
  swap
  · refine ⟨hsafeF _ (fun b hb hbb => ?_) f hsafe hbelow, hholds f hf hbelow⟩
    simpa [Formula.Holds, Expr.eval] using hholds _ hb ⟨trivial, hbb⟩
  have hbelow_atom : ∀ j (hj : j < atoms.length), atoms[j].Below base := fun j hj =>
    Formula.quotients_below f hbelow _ (List.getElem_mem hj)
  -- each atom is an integer at least 0
  have hint : ∀ j (hj : j < atoms.length), 0 ≤ (atoms[j].eval x).floor ∧
      ((atoms[j].eval x).floor : Rat) = atoms[j].eval x := by
    intro j hj
    have hb := hbelow_atom j hj
    have hj' := hatoms _ (List.getElem_mem hj)
    generalize atoms[j] = t at hb hj' ⊢
    cases t <;> simp only [Bool.false_eq_true] at hj'
    · rename_i a b
      simp only [Bool.and_eq_true] at hj'
      have ha0 := hnonneg a hj'.1 hb.1
      have hb0 := hnonneg b hj'.2 hb.2
      simp only [Expr.eval, Rat.floor_intCast, and_true]
      rw [Rat.floor_def, ← Rat.floor_def']
      exact Int.floor_nonneg.mpr (div_nonneg ha0 hb0)
    · rename_i a n
      obtain ⟨r, hr, -, -⟩ := root_eval a n 0 x
      rw [hr, show ((r : Nat) : Rat) = ((r : Int) : Rat) by push_cast; rfl, Rat.floor_intCast]
      exact ⟨by omega, rfl⟩
  -- under lows each atom is at least, the atoms are those naturals and what is proved holds at x
  have hunder : ∀ low : Nat → Int, (∀ j (hj : j < atoms.length), low j ≤ (atoms[j].eval x).floor) →
      Atoms (start base low) base atoms (mOf low) := by
    intro low hl j hj
    have hbj := hbelow_atom j hj
    have hatom := hatoms _ (List.getElem_mem hj)
    have hval : (((start base low).at (mOf low) (base + j) : Int) : Rat) = atoms[j].eval x := by
      simp only [Subst.at, start, show ¬ base + j < base by omega, ite_false, mOf, Nat.add_sub_cancel_left, hj,
        dite_true]
      rw [Int.toNat_of_nonneg (by linarith [hl j hj])]
      push_cast
      rw [(hint j hj).2]
      ring
    rw [Expr.eval_congr (hy low low) _ hbj, hval]
    refine ⟨rfl, fun a n ht => ?_⟩
    rw [ht] at hbj hatom
    rw [ht, Expr.eval_congr (hy low low) a hbj]
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hatom
    have h0 := hnonneg a hatom.2 hbj
    obtain ⟨r, hr, hpow, -⟩ := root_eval a n 0 x
    rw [hr]
    exact hpow hatom.1 h0
  have hproves : ∀ low : Nat → Int, (∀ j (hj : j < atoms.length), low j ≤ (atoms[j].eval x).floor) →
      ∀ g : Formula, proves base atoms low g = true → g.Below base → g.Holds x := fun low hl g hg hgb =>
    (Formula.holds_congr (hy low low) g hgb).mp (prove_sound g base atoms _ _ _ hg _ (hunder low hl))
  -- an atom is at least the low proved under lows it is at least
  have hlower : ∀ low : Nat → Int, (∀ j (hj : j < atoms.length), low j ≤ (atoms[j].eval x).floor) →
      ∀ j (hj : j < atoms.length) k, (lower base atoms low atoms[j] k : Int) ≤ (atoms[j].eval x).floor := by
    intro low hl j hj k
    rcases lower_spec base atoms low atoms[j] k with h0 | hk
    · rw [h0]
      exact_mod_cast (hint j hj).1
    generalize lower base atoms low atoms[j] k = L at hk ⊢
    have hb := hbelow_atom j hj
    generalize atoms[j] = t at hb hk ⊢
    cases t <;> simp only [bound, Bool.false_eq_true, Bool.and_eq_true, decide_eq_true_eq] at hk
    · rename_i a b
      have hba := hproves low hl _ hk.1 ⟨⟨trivial, hb.2⟩, hb.1⟩
      have h1 := hproves low hl _ hk.2 ⟨trivial, hb.2⟩
      simp only [Formula.Holds, Expr.eval] at hba h1
      simp only [Expr.eval, Rat.floor_intCast]
      rw [Rat.floor_def, ← Rat.floor_def']
      exact Int.le_floor.mpr (by push_cast; rw [le_div_iff₀ (by linarith)]; linarith)
    · rename_i a n
      have h1 := hproves low hl _ hk.2 ⟨trivial, hb⟩
      simp only [Formula.Holds, Expr.eval] at h1
      obtain ⟨r, hr, -, hkr⟩ := root_eval a n L x
      rw [hr, show ((r : Nat) : Rat) = ((r : Int) : Rat) by push_cast; rfl, Rat.floor_intCast]
      exact_mod_cast hkr hk.1 h1
  -- the lows found, each proved under those before it
  have hlows : ∀ js : List Nat, ∀ j (hj : j < atoms.length),
      lookup (lows base atoms js) j ≤ (atoms[j].eval x).floor := by
    intro js
    induction js with
    | nil => intro j hj; simpa [lows, lookup] using (hint j hj).1
    | cons i js ih =>
      intro j hj
      simp only [lows, lookup_cons]
      split_ifs with hij
      · subst hij
        rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hj, Option.getD_some]
        exact hlower _ ih i hj _
      · exact ih j hj
  refine ⟨hsafeF _ (fun b hb hbb => ?_) f hsafe hbelow, hproves _ (hlows _) f hf hbelow⟩
  simpa [Formula.Holds, Expr.eval] using hproves _ (hlows _) _ hb ⟨trivial, hbb⟩

end TensorEngine.Core.Guard
