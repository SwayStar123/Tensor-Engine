import TensorEngine.Proofs.Core.ChartEval
import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import Mathlib.Analysis.Calculus.Deriv.Inverse
import Mathlib.Topology.Order.LeftRightNhds

/-! Reverse differentiation of the decoded, indexed chart program. -/
namespace TensorEngine.Core.Chart
noncomputable section

variable {α : Type} {a : Algebra α} {v : Nat → α} {p : Array Code} {i j k : Nat}

lemma table_push (a : Algebra α) (p : Array Code) (c : Code) :
    table a (p.push c).toList = (table a p.toList).push (step a (table a p.toList) c) := by
  simp [table, List.foldl_append]

/-- Every slot, including intermediates used only for the pullback, has a denotation. -/
def Runs (a : Algebra α) (v : Nat → α) (p : Array Code) :=
  ∀ i, i < p.size → (table a p.toList)[i]?.join = some (v i)

def Reads (a : Algebra α) (v : Nat → α) (k : Nat) : Code → Prop
  | .input => a.input = v k
  | .const q => a.const q = v k
  | .unary op i => i < k ∧ a.unary op (v i) = some (v k)
  | .binary op i j => i < k ∧ j < k ∧ a.binary op (v i) (v j) = some (v k)

lemma Runs.push {c : Code} (h : Runs a v (p.push c)) :
    Runs a v p ∧ Reads a v p.size c := by
  simp only [Runs, table_push, Array.size_push, Array.getElem?_push, table_size,
    Array.length_toList] at h
  have hp : Runs a v p := by
    intro i hi
    simpa only [ite_eq_right hi.ne] using h i (by omega)
  have he : step a (table a p.toList) c = some (v p.size) := by
    simpa using h p.size (by omega)
  have get (i : Nat) (x : α) (e : (table a p.toList)[i]?.join = some x) :
      i < p.size ∧ v i = x := by
    by_cases hi : i < p.size
    · exact ⟨hi, Option.some.inj ((hp i hi).symm.trans e)⟩
    rw [Array.getElem?_eq_none (by simpa using Nat.le_of_not_gt hi)] at e
    contradiction
  refine ⟨hp, ?_⟩
  cases c <;> simp only [Reads, step, Option.some.injEq, Option.bind_eq_some_iff] at he ⊢
  · exact he
  · exact he
  · obtain ⟨x,hx,e⟩ := he
    obtain ⟨hi,rfl⟩ := get _ _ hx
    exact ⟨hi,e⟩
  · obtain ⟨x,hx,y,hy,e⟩ := he
    obtain ⟨hi,rfl⟩ := get _ _ hx
    obtain ⟨hj,rfl⟩ := get _ _ hy
    exact ⟨hi,hj,e⟩

lemma Runs.read (h : Runs a v p) {c : Code} (he : p[i]? = some c) : Reads a v i c := by
  obtain ⟨cs⟩ := p
  induction cs using List.reverseRecOn with
  | nil => simp at he
  | append_singleton cs d ih =>
    have eq : Array.mk (cs ++ [d]) = cs.toArray.push d := by
      have e : (cs.toArray.push d).toList = cs ++ [d] := by simp
      rw [← e]
    rw [eq] at h he
    rw [Array.getElem?_push] at he
    split at he
    · subst i
      cases he
      exact h.push.2
    exact ih h.push.1 he

lemma Runs.last (h : Runs a v p) (hne : 0 < p.size) :
    eval a p.toList = some (v (p.size - 1)) := by
  change (table a p.toList).back?.join = _
  rw [Array.back?_eq_getElem?, table_size, Array.length_toList]
  exact h _ (by omega)

lemma runs_of_all [Inhabited α] {cs : List Code} (ha : (table a cs).all Option.isSome) :
    Runs a (fun i => (table a cs)[i]?.join.getD default) cs.toArray := by
  intro i hi
  simp only [List.size_toArray] at hi
  have ht : i < (table a cs).size := by simpa
  have h := Array.all_eq_true.mp ha i ht
  simp only [Array.getElem?_eq_getElem ht, Option.join_some]
  cases e : (table a cs)[i] <;> simp [e] at *

lemma runs_real {cs : List Code} (ha : (table calculus cs).all Option.isSome) :
    ∃ v, Runs reals v cs.toArray := by
  let _ : Inhabited Summary := ⟨calculus.input⟩
  have hx := runs_of_all ha
  refine ⟨fun i => (table reals cs)[i]?.join.getD default, ?_⟩
  intro i hi
  obtain ⟨f,hf,_⟩ := table_sound cs i _ (by simpa using hx i hi)
  simp [hf]

variable {f : Nat → Fn}

def Factor.real (v : Nat → Fn) : Factor → Option Fn
  | .ref i => some (v i)
  | .lit q => some fun _ => q
  | .one op a => (a.real v).bind (realUnary op)
  | .two op a b => (a.real v).bind fun x => (b.real v).bind (realBinary op x)

lemma Factor.sound (a : Factor) (h : Runs reals f (a.emit p).1) :
    Runs reals f p ∧ a.real f = some (f (a.emit p).2) := by
  induction a generalizing p with
  | ref i => exact ⟨h, rfl⟩
  | lit q => exact ⟨h.push.1, congrArg some h.push.2⟩
  | one op a ih =>
    simp only [emit] at h ⊢
    obtain ⟨hp,he⟩ := ih h.push.1
    rw [real, he]
    exact ⟨hp, h.push.2.2⟩
  | two op a b ia ib =>
    simp only [emit] at h ⊢
    obtain ⟨hu,hb⟩ := ib h.push.1
    obtain ⟨hp,ha⟩ := ia hu
    rw [real, ha, hb]
    exact ⟨hp, h.push.2.2.2⟩

lemma power_eq {x y : Fn} {q : Rat} (h : realUnary (.power q) x = some y) :
    y = (fun z => x z ^ (q:ℝ)) ∧ (q < 0 → ∀ z, x z ≠ 0) := by
  simp only [realUnary, inverse, power] at h
  split at h
  · split at h
    next hn =>
      simp only [Option.bind_some] at h
      split at h
      next hp =>
        cases h
        refine ⟨?_, fun _ => hn⟩
        funext z
        have hx := inv_nonneg.mp (hp z)
        rw [Rat.cast_neg, Real.inv_rpow hx, Real.rpow_neg hx, inv_inv]
      contradiction
    contradiction
  next hq =>
    split at h
    · cases h
      exact ⟨rfl, fun hn => (hq hn).elim⟩
    contradiction

set_option maxHeartbeats 600000 in
lemma localSlope_sound {op : Unary} {a : Factor} {y m : Fn} {z : ℝ}
    (hy : realUnary op (f i) = some y) (hk : f k = y)
    (he : localSlope op i k = some a) (hm : a.real f = some m)
    (hd : DifferentiableAt ℝ (f i) z) :
    HasDerivAt y (m z * deriv (f i) z) z := by
  have h := hd.hasDerivAt
  cases op <;> simp only [localSlope, Option.some.injEq, reduceCtorEq] at he <;> try contradiction
  all_goals subst a
  case power q =>
    simp only [Factor.real, Option.bind_some, realBinary, Option.bind_eq_some_iff,
      Option.some.injEq] at hm
    obtain ⟨u,hu,rfl⟩ := hm
    obtain ⟨rfl,_⟩ := power_eq hy
    obtain ⟨rfl,hn⟩ := power_eq hu
    have H : f i z ≠ 0 ∨ 1 ≤ (q : ℝ) := by
      by_cases hq : q < 1
      · exact Or.inl (hn (sub_neg.mpr hq) z)
      exact Or.inr (by exact_mod_cast not_lt.mp hq)
    simp only [Rat.cast_sub, Rat.cast_one]
    exact (h.rpow_const H).congr_deriv (by ring)
  case inv =>
    simp only [realUnary, inverse] at hy
    split at hy
    next hn =>
      cases hy
      simp only [Factor.real, hk, realUnary, Option.bind_some, Option.some.injEq] at hm
      subst m
      exact (h.inv (hn z)).congr_deriv (by simp [div_eq_mul_inv, inv_pow, mul_comm])
    contradiction
  all_goals
    cases hy
    simp only [Factor.real, hk, realUnary, realBinary, Option.bind_some, Option.some.injEq] at hm
    subst m
    simp only [Function.comp_apply, Rat.cast_neg, Rat.cast_one, Rat.cast_natCast]
  case neg => exact h.neg.congr_deriv (by ring)
  case natPow n => exact h.pow n
  case exp => exact (Real.hasDerivAt_exp _).comp z h
  case sin => exact (Real.hasDerivAt_sin _).comp z h
  case cos => exact (Real.hasDerivAt_cos _).comp z h
  case tanh => exact (hasDerivAt_tanh' _).comp z h
  case sigmoid => exact (Real.hasDerivAt_sigmoid _).comp z h
  case silu =>
    exact (h.mul ((Real.hasDerivAt_sigmoid _).comp z h)).congr_deriv
      (by simp only [Function.comp_apply]; ring)

variable {veto : Bool}

lemma pullFactor_true {op : Unary} {a : Factor} (h : pullFactor veto op i k = some a) :
    pullFactor true op i k = some a := by
  unfold pullFactor at *
  cases veto
  · simp only [Bool.false_and, Bool.false_eq_true, ite_false] at h
    split_ifs with hr
    · split at hr
      · simp [localSlope] at h
      · contradiction
    · exact h
  · exact h

lemma pullFactor_sound {op : Unary} {a : Factor} {y m : Fn} {z : ℝ}
    (hy : realUnary op (f i) = some y) (hk : f k = y)
    (he : pullFactor veto op i k = some a) (hm : a.real f = some m)
    (hd : DifferentiableAt ℝ (f i) z)
    (hr : veto → op = .rect true → f i z ≠ 0) :
    HasDerivAt y (m z * deriv (f i) z) z := by
  unfold pullFactor at he
  split_ifs at he
  next h =>
    obtain ⟨hv,hop⟩ := Bool.and_eq_true_iff.mp h
    have eq : op = .rect true := by
      split at hop
      · rfl
      contradiction
    have hn := hr hv eq
    subst op
    cases he
    cases hy
    cases hm
    exact (Interval.abs_deriv hn).comp z hd.hasDerivAt
  exact localSlope_sound hy hk he hm hd

open scoped Topology

/-- Only a tie with unequal velocities can obstruct ordinary differentiation. -/
def crossings (f : Nat → Fn) : Code → Set ℝ
  | .binary (.extreme _) i j =>
    {z | f i z = f j z ∧ DifferentiableAt ℝ (f i) z ∧ DifferentiableAt ℝ (f j) z ∧
          deriv (f i) z ≠ deriv (f j) z}
  | _ => ∅

open Filter in
lemma crossings_countable (f : Nat → Fn) (c : Code) : (crossings f c).Countable := by
  unfold crossings
  split
  next b i j =>
    apply (countable_setOfPred_isolated_right_within (s := {z | f i z = f j z})).mono
    rintro z ⟨eq,hi,hj,ne⟩
    refine ⟨eq, ?_⟩
    have H := (hi.hasDerivAt.sub hj.hasDerivAt).eventually_ne (c := 0) (sub_ne_zero.mpr ne)
    apply empty_mem_iff_bot.mp
    have H' := H.filter_mono (nhdsWithin_mono z (show
        {x | f i x = f j x} ∩ Set.Ioi z ⊆ {z}ᶜ from fun _ h => ne_of_gt h.2))
    filter_upwards [H', self_mem_nhdsWithin] with x hx hx'
    exact (hx (sub_eq_zero.mpr hx'.1)).elim
  exact Set.countable_empty

/-- Forward-mode selection, defined also at crossings (not necessarily a classical derivative). -/
def selectSlope (upper : Bool) (x y dx dy : ℝ) :=
  if x < y then (if upper then dy else dx)
  else if y < x then (if upper then dx else dy)
  else (dx + dy) / 2

lemma extreme_deriv {x y : Fn} {dx dy z : ℝ} (b : Bool)
    (hx : HasDerivAt x dx z) (hy : HasDerivAt y dy z) (tie : x z = y z → dx = dy) :
    HasDerivAt (fun w => extreme b (x w) (y w)) (selectSlope b (x z) (y z) dx dy) z := by
  rcases lt_trichotomy (x z) (y z) with h|h|h
  · have H := hx.continuousAt.eventually_lt hy.continuousAt h
    cases b
    · simp only [selectSlope, ite_eq_left h, Bool.false_eq_true, ite_false]
      exact hx.congr_of_eventuallyEq (H.mono fun _ hw => min_eq_left hw.le)
    · simp only [selectSlope, ite_eq_left h, ite_true]
      exact hy.congr_of_eventuallyEq (H.mono fun _ hw => max_eq_right hw.le)
  · obtain rfl := tie h
    have e : selectSlope b (x z) (y z) dx dx = dx := by
      simp [selectSlope, h]
    rw [e, hasDerivAt_iff_isLittleO, Asymptotics.isLittleO_iff]
    intro ε hε
    filter_upwards [hx.isLittleO.def hε, hy.isLittleO.def hε] with w hw hw'
    have hwz : extreme b (x z) (y z) = y z := by simp [extreme, h]
    have sel : extreme b (x w) (y w) = x w ∨ extreme b (x w) (y w) = y w := by
      cases b
      · exact min_choice ..
      · exact max_choice ..
    rw [hwz]
    rcases sel with he|he
    · rw [he, ← h]
      exact hw
    · rw [he]
      exact hw'
  · have H := hy.continuousAt.eventually_lt hx.continuousAt h
    cases b
    · simp only [selectSlope, ite_eq_right (not_lt.mpr h.le), ite_eq_left h, Bool.false_eq_true, ite_false]
      exact hy.congr_of_eventuallyEq (H.mono fun _ hw => min_eq_right hw.le)
    · simp only [selectSlope, ite_eq_right (not_lt.mpr h.le), ite_eq_left h, ite_true]
      exact hx.congr_of_eventuallyEq (H.mono fun _ hw => max_eq_left hw.le)

def binarySlope (op : Binary) (x y w dx dy : ℝ) : ℝ :=
  match op with
  | .add => dx + dy
  | .sub => dx - dy
  | .mul => y * dx + x * dy
  | .div => y⁻¹ * dx + (-w * y⁻¹) * dy
  | .extreme b => selectSlope b x y dx dy
  | .share | .maskMul => 0 -- rejected by partials

lemma partials_sound {op : Binary} {a b : Factor} {l r : Fn} {z : ℝ}
    (hy : realBinary op (f i) (f j) = some (f k)) (hp : partials op i j k = some (a,b))
    (hl : a.real f = some l) (hr : b.real f = some r) (dx dy : ℝ) :
    binarySlope op (f i z) (f j z) (f k z) dx dy = l z * dx + r z * dy ∧
    (z ∉ crossings f (.binary op i j) → HasDerivAt (f i) dx z → HasDerivAt (f j) dy z →
      HasDerivAt (f k) (binarySlope op (f i z) (f j z) (f k z) dx dy) z) := by
  cases op
  case share => contradiction
  case maskMul => contradiction
  case extreme upper =>
    simp only [realBinary, Option.some.injEq] at hy
    rw [← hy]
    refine ⟨?_, fun hn hi hj => extreme_deriv upper hi hj (fun he => ?_)⟩
    · cases upper <;> cases hp <;> cases hl <;> cases hr <;>
        simp only [binarySlope, selectSlope, share, Real.sign, sub_pos, sub_neg,
          Bool.false_eq_true, ite_false, ite_true] <;> split_ifs <;> first | ring1 | linarith
    by_contra h
    exact hn ⟨he, hi.differentiableAt, hj.differentiableAt, by rwa [hi.deriv,hj.deriv]⟩
  case div =>
    cases hp
    simp only [realBinary, inverse] at hy
    split at hy
    next hn =>
      simp only [Option.map_some, Option.some.injEq] at hy
      simp only [Factor.real, realUnary, realBinary, inverse, ite_eq_left hn, Option.bind_some,
        Option.map_some, Option.some.injEq, ← hy, Rat.cast_one] at hl hr
      rw [← hy, ← hl, ← hr]
      refine ⟨by simp [binarySlope], fun _ hi hj => ?_⟩
      apply (hi.mul (hj.inv (hn z))).congr_deriv
      simp [binarySlope, div_eq_mul_inv]
      ring
    contradiction
  all_goals
    cases hp
    simp only [realBinary, Factor.real, Option.some.injEq, Rat.cast_neg, Rat.cast_one] at hy hl hr
    rw [← hy, ← hl, ← hr]
    refine ⟨by simp [binarySlope] <;> ring, fun _ hi hj => ?_⟩
  · exact hi.add hj
  · exact hi.sub hj
  · apply (hi.mul hj).congr_deriv
    simp [binarySlope]
    ring

/-- Slot velocities on the primal DAG. Closed slots have zero velocity. -/
def tangent (v : List Code) (l : Nat → Bool) (f : Nat → Fn) (z : ℝ) (k : Nat) : ℝ :=
  let read := fun i => if _h : i < k then tangent v l f z i else 0
  if l k then
    match v[k]?.map Code.pullback with
    | some .input => 1
    | some (.unary op i) =>
      ((pullFactor true op i k).bind (·.real f) |>.getD 0) z * read i
    | some (.binary op i j) => binarySlope op (f i z) (f j z) (f k z) (read i) (read j)
    | _ => 0
  else 0
termination_by k

def Tape.weight (t : Tape) (f : Nat → Fn) (z : ℝ) (i : Nat) :=
  ((t.bars[i]?.join).map (fun r => f r z)).getD 0

def velocity (w : Nat → ℝ) : Nat → ℝ
  | 0 => 1
  | i+1 => w i

def Tape.mass (t : Tape) (w : Nat → ℝ) (f : Nat → Fn) (z : ℝ) (k : Nat) :=
  ∑ i ∈ Finset.range (k+1), t.weight f z i * velocity w i

lemma Tape.mass_succ (t : Tape) (w : Nat → ℝ) (f : Nat → Fn) (z : ℝ) (k : Nat) :
    t.mass w f z (k+1) = t.mass w f z k + t.weight f z (k+1) * w k := by
  rw [mass, Finset.sum_range_succ]
  rfl

variable {t u : Tape} {z : ℝ}

@[simp] lemma Tape.size_send (t : Tape) (i : Nat) (a : Factor) :
    (t.send i a).bars.size = t.bars.size := by simp [send]

lemma Tape.send_sound {a : Factor} (h : Runs reals f (t.send i a).program) :
    Runs reals f t.program ∧ ∃ x, a.real f = some x ∧
    ∀ w z k, i ≤ k → k < t.bars.size →
      (t.send i a).mass w f z k = t.mass w f z k + x z * velocity w i := by
  let e := match t.bars[i]?.join with
    | none => a
    | some j => Factor.two .add (.ref j) a
  obtain ⟨hp,he⟩ := e.sound (p := t.program) h
  have H : ∃ x, a.real f = some x ∧ ∀ z, f (e.emit t.program).2 z = t.weight f z i + x z := by
    unfold e at he ⊢
    cases hj : t.bars[i]?.join with
    | none =>
      simp [hj] at he
      exact ⟨_,he,by simp [weight, hj]⟩
    | some j =>
      simp only [hj, Factor.real, Option.bind_some, Option.bind_eq_some_iff, realBinary,
        Option.some.injEq] at he
      obtain ⟨x,hx,hx'⟩ := he
      refine ⟨x,hx,fun z => ?_⟩
      simp only [weight,hj,Option.map_some,Option.getD_some]
      exact congrFun hx'.symm z
  obtain ⟨x,hx,hv⟩ := H
  refine ⟨hp,x,hx,fun w z k hi hk => ?_⟩
  have weight_eq (j : Nat) : (t.send i a).weight f z j =
      t.weight f z j + (if j = i then x z else 0) := by
    change ((((t.bars.setIfInBounds i (some (e.emit t.program).2))[j]?).join.map
      (fun r => f r z)).getD 0) = _
    by_cases hj : j = i
    · subst j
      simp [Array.getElem?_setIfInBounds_self_of_lt (hi.trans_lt hk),hv]
    simp [Array.getElem?_setIfInBounds_ne (Ne.symm hj), hj, weight]
  simp only [mass, weight_eq, add_mul, Finset.sum_add_distrib, ite_mul, zero_mul,
    Finset.sum_ite_eq', Finset.mem_range, Nat.lt_succ_of_le hi, ite_true]

lemma Tape.pull_before {c : Code} (h : t.pull k c veto = some u) (hu : Runs reals f u.program) :
    Runs reals f t.program ∧ u.bars.size = t.bars.size := by
  obtain ⟨r,_,he⟩ := Option.bind_eq_some_iff.mp h
  cases c <;> simp only [bind, Option.bind_eq_some_iff, pure, Option.some.injEq] at he
  · subst u
    exact ⟨(send_sound hu).1, by simp⟩
  · subst u
    exact ⟨hu, rfl⟩
  · obtain ⟨a,_,rfl⟩ := he
    exact ⟨(send_sound hu).1, by simp⟩
  · obtain ⟨⟨a,b⟩,_,rfl⟩ := he
    exact ⟨(send_sound (send_sound hu).1).1, by simp⟩

variable {l : Nat → Bool}

/-- Off transverse ties; with the precision veto also off the kinks of |·|. -/
def Regular (veto : Bool) (v : List Code) (f : Nat → Fn) (z : ℝ) :=
  (∀ c ∈ v, z ∉ crossings f c) ∧
    (veto → ∀ k i : Nat, v[k]? = some (Code.unary (.rect true) i) → f i z ≠ 0)

lemma regular_countable (v : List Code) (f : Nat → Fn) : {z | ¬Regular false v f z}.Countable := by
  apply (v.finite_toSet.countable.biUnion (fun c _ => crossings_countable f c)).mono
  intro z hz
  by_contra hn
  exact hz ⟨fun c h hc => hn (Set.mem_iUnion₂.mpr ⟨c,h,hc⟩), by simp⟩

lemma pullback_rect {c : Code} (h : c.pullback = Code.unary (.rect true) i) :
    c = Code.unary (.rect true) i := by
  cases c <;> try exact h
  case unary op j => cases op <;> first | exact h | simp [Code.pullback] at h

lemma cotangent_eq (op : Binary) (x y : Fn) :
    realBinary (cotangentOp op) x y = some (fun z => x z * y z) := by
  cases op <;> simp [realBinary, cotangentOp, maskMul_eq]

lemma leftAction_eq {op : Binary} {a b : Factor} (r : Nat) (f : Nat → Fn)
    (hp : partials op i j k = some (a,b)) :
    (leftAction op r j a).real f =
      (a.real f).bind (fun m => some fun z => f r z * m z) := by
  cases op
  case div =>
    cases hp
    simp only [leftAction, Factor.real, realBinary, Option.bind_some, inverse]
    split <;> simp
  all_goals simp only [leftAction, Factor.real, Option.bind_some, cotangent_eq]

lemma unaryCotangent_eq (op : Unary) (x y : Fn) :
    realBinary (unaryCotangentOp op) x y = some (fun z => x z * y z) := by
  cases op <;> try rfl
  case natPow n => cases n <;> simp [realBinary, unaryCotangentOp, maskMul_eq]

lemma Reads.pullback {c : Code} (h : Reads reals f k c) : Reads reals f k c.pullback := by
  cases c <;> try exact h
  case unary op i =>
    cases op <;> try exact h
    exact ⟨h.1, h.1, h.2⟩

lemma crossings_pullback (f : Nat → Fn) (c : Code) : crossings f c.pullback = crossings f c := by
  cases c <;> try rfl
  case unary op i => cases op <;> rfl

lemma Tape.pull_sound {c : Code} {v : List Code}
    (h : t.pull k c veto = some u) (hu : Runs reals f u.program)
    (hs : k < t.bars.size) (hc : Reads reals f k c) (heq : v[k]?.map Code.pullback = some c)
    (regular : Regular veto v f z →
      z ∉ crossings f c ∧ (veto → ∀ i, c = .unary (.rect true) i → f i z ≠ 0)) (hl : l k)
    (hd : ∀ i, i < k → Regular veto v f z → HasDerivAt (f i) (tangent v l f z i) z) :
    (Regular veto v f z → HasDerivAt (f k) (tangent v l f z k) z) ∧
    u.mass (tangent v l f z) f z k = t.mass (tangent v l f z) f z (k+1) := by
  obtain ⟨r,hr,he⟩ := Option.bind_eq_some_iff.mp h
  rw [mass_succ, show t.weight f z (k+1) = f r z by simp [weight, hr]]
  rw [tangent]
  cases c <;> simp only [bind, Option.bind_eq_some_iff, pure, Option.some.injEq] at he <;>
    simp only [Reads, reals] at hc <;> simp only [hl, ite_true, heq]
  case input =>
    subst u
    obtain ⟨_,x,hx,hx'⟩ := send_sound hu
    cases hx
    rw [hx' _ z k (Nat.zero_le _) hs, ← hc]
    exact ⟨fun _ => hasDerivAt_id z, by simp [velocity]⟩
  case const q =>
    subst u
    rw [← hc]
    exact ⟨fun _ => hasDerivAt_const _ _, by simp⟩
  case unary op i =>
    obtain ⟨a,ha,rfl⟩ := he
    obtain ⟨_,x,hx,hx'⟩ := send_sound hu
    simp only [Factor.real, Option.bind_some, unaryCotangent_eq, Option.bind_eq_some_iff,
      Option.some.injEq] at hx
    obtain ⟨m,hm,rfl⟩ := hx
    rw [hx' _ z k hc.1 hs, velocity]
    simp only [pullFactor_true ha, Option.bind_some, hm, Option.getD_some, dite_eq_left hc.1]
    refine ⟨fun hz => ?_, by ring⟩
    have hi := hd i hc.1 hz
    exact (pullFactor_sound hc.2 rfl ha hm hi.differentiableAt
      (fun hv eq => (regular hz).2 hv i (by rw [eq]))).congr_deriv (by rw [hi.deriv])
  case binary op i j =>
    obtain ⟨⟨a,b⟩,hp',rfl⟩ := he
    obtain ⟨hp,y,hy,hy'⟩ := send_sound hu
    obtain ⟨_,x,hx,hx'⟩ := send_sound hp
    rw [leftAction_eq r f hp'] at hx
    simp only [Option.bind_eq_some_iff, Option.some.injEq] at hx
    simp only [Factor.real, Option.bind_some, cotangent_eq, Option.bind_eq_some_iff,
      Option.some.injEq] at hy
    obtain ⟨l',hl',rfl⟩ := hx
    obtain ⟨r',hr',rfl⟩ := hy
    have H := partials_sound (z := z) hc.2.2 hp' hl' hr' (tangent v l f z i) (tangent v l f z j)
    rw [hy' _ z k hc.2.1 (by simpa), hx' _ z k hc.1 hs, velocity, velocity]
    simp only [dite_eq_left hc.1, dite_eq_left hc.2.1]
    refine ⟨fun hz => H.2 (regular hz).1 (hd i hc.1 hz) (hd j hc.2.1 hz), ?_⟩
    rw [H.1]
    ring

lemma unary_closed {op : Unary} {x y : Fn} (h : realUnary op x = some y)
    (hx : ∀ a b, x a = x b) : ∀ a b, y a = y b := by
  intro a b
  cases op
  case power q => rw [(power_eq h).1]; simp [hx a b]
  case inv =>
    simp only [realUnary, inverse] at h
    split at h
    · cases h; simp only [hx a b]
    contradiction
  all_goals cases h; simp [hx a b]

lemma binary_closed {op : Binary} {x y w : Fn} (h : realBinary op x y = some w)
    (hx : ∀ a b, x a = x b) (hy : ∀ a b, y a = y b) : ∀ a b, w a = w b := by
  intro a b
  cases op
  case div =>
    simp only [realBinary, inverse] at h
    split at h
    · cases h; simp only [hx a b, hy a b]
    contradiction
  all_goals cases h; simp only [hx a b, hy a b]

def Smooth (veto : Bool) (v : List Code) (f : Nat → Fn) (l : Nat → Bool) (z : ℝ) (k : Nat) :=
  ∀ i, i < k → (Regular veto v f z → HasDerivAt (f i) (tangent v l f z i) z) ∧
    (l i = false → ∀ a b, f i a = f i b)

lemma inactive {c : Code} (hl : Reads activity l k c) (hf : Reads reals f k c)
    (ha : l k = false) (hd : ∀ i, i < k → l i = false → ∀ a b, f i a = f i b) :
    ∀ a b, f k a = f k b := by
  cases c <;> simp only [Reads, reals, activity, ha, Option.some.injEq, Bool.or_eq_false_iff] at hl hf
  · contradiction
  · rw [← hf]; exact fun _ _ => rfl
  · exact unary_closed hf.2 (hd _ hl.1 hl.2)
  · exact binary_closed hf.2.2 (hd _ hl.1 hl.2.2.1) (hd _ hl.2.1 hl.2.2.2)

/-- The invariant at a cut pairs each pending cotangent with that slot's real velocity. -/
lemma sweep_sound {v cs : List Code} (hv : Runs activity l v.toArray)
    (hp : ∀ j c, cs[j]? = some c → v[k+j]? = some c)
    (hn : k + cs.length = v.length)
    (he : sweep veto (table activity v) cs k (seed v) = some t)
    (ht : Runs reals f t.program) :
    Runs reals f (seed v).program ∧ t.bars.size = v.length+1 ∧
    (Smooth veto v f l z k → Smooth veto v f l z v.length ∧
      t.mass (tangent v l f z) f z k = (seed v).mass (tangent v l f z) f z v.length) := by
  induction cs generalizing k t with
  | nil =>
    simp [sweep] at he
    subst t
    simp at hn
    subst k
    exact ⟨ht,by simp [seed], fun h => ⟨h,rfl⟩⟩
  | cons c cs ih =>
    have hk : k < v.length := by simp at hn; omega
    have e : v[k]? = some c := hp 0 c rfl
    have hl := hv.read (i := k) (c := c) (by simpa)
    have ha := hv k (by simpa)
    rw [List.toList_toArray] at ha
    have step : ∃ u, sweep veto (table activity v) cs (k+1) (seed v) = some u ∧
        (if l k then u.pull k c.pullback veto else some u) = some t := by
      unfold sweep at *
      rw [List.zipIdx_cons, List.foldr_cons] at he
      simpa only [ha, bind, Option.bind_some, pure, Option.bind_eq_some_iff] using he
    obtain ⟨u,hu,hs⟩ := step
    have before : Runs reals f u.program ∧ t.bars.size = u.bars.size := by
      split at hs
      · exact Tape.pull_before hs ht
      cases hs
      exact ⟨ht,rfl⟩
    obtain ⟨hseed,hsize,H⟩ := ih (k:=k+1) (fun j d hj => by
      simpa [Nat.add_assoc, Nat.add_comm 1] using hp (j+1) d hj)
      (by simp at hn; omega) hu before.1
    have hf := hseed.push.1.read (i:=k) (c:=c) (by simpa)
    refine ⟨hseed,before.2.trans hsize,fun hd => ?_⟩
    have next : ((Regular veto v f z → HasDerivAt (f k) (tangent v l f z k) z) ∧
        (l k = false → ∀ a b, f k a = f k b)) ∧
        t.mass (tangent v l f z) f z k = u.mass (tangent v l f z) f z (k+1) := by
      split at hs
      next h =>
        have reg (hz : Regular veto v f z) : z ∉ crossings f c.pullback ∧
            (veto → ∀ i, c.pullback = .unary (.rect true) i → f i z ≠ 0) := by
          rw [crossings_pullback]
          exact ⟨hz.1 _ (List.mem_of_getElem? e), fun hv i hi => hz.2 hv k i (by rw [e, pullback_rect hi])⟩
        obtain ⟨hd',hm⟩ := Tape.pull_sound hs ht (by omega) hf.pullback (by simp [e]) reg h
          (fun i hi => (hd i hi).1)
        exact ⟨⟨hd', by simp [h]⟩,hm⟩
      next h =>
        cases hs
        have hc := inactive hl hf (by simpa using h) (fun i hi => (hd i hi).2)
        have eq : f k = fun _ => f k z := funext (fun a => hc a z)
        have hz : tangent v l f z k = 0 := by
          rw [tangent]
          simp [h]
        rw [Tape.mass_succ, hz]
        refine ⟨⟨fun _ => ?_, fun _ => hc⟩, by simp⟩
        rw [eq]
        exact hasDerivAt_const _ _
    obtain ⟨hlast,hm⟩ := H (fun i hi => by
      rcases Nat.lt_succ_iff.mp hi |>.eq_or_lt with rfl|h
      · exact next.1
      · exact hd i h)
    exact ⟨hlast,next.2.trans hm⟩

lemma seed_mass (w : Nat → ℝ) {v : List Code} (hn : 0 < v.length) (h : Runs reals f (seed v).program) :
    (seed v).mass w f z v.length = w (v.length - 1) := by
  have one : (fun _ : ℝ => (1:ℝ)) = f v.length := by
    simpa [Reads,reals] using h.push.2
  unfold Tape.mass
  rw [Finset.sum_eq_single_of_mem v.length (Finset.mem_range.mpr (Nat.lt_succ_self _))]
  · have vel : velocity w v.length = w (v.length - 1) := by
      cases e : v.length with
      | zero => omega
      | succ => rfl
    simp only [vel, Tape.weight, seed, Array.getElem?_push, Array.size_replicate]
    simp [← one]
  intro i hi hne
  have hlt : i < v.length := by simp at hi; omega
  simp [Tape.weight, seed, Array.getElem?_push,hne,hlt]

/-- Reverse accumulation agrees with the forward selection everywhere and is the
    ordinary derivative wherever `Regular` holds. -/
theorem reverseSlope_sound {v d : List Code} (hn : 0 < v.length)
    (hl : (table activity v).all Option.isSome) (he : reverseSlope v veto = some d)
    (hd : (table calculus d).all Option.isSome) :
    ∃ f l y, Runs reals f v.toArray ∧ Runs activity l v.toArray ∧
      eval reals v = some (f (v.length-1)) ∧ eval reals d = some y ∧
      ∀ z, y z = tangent v l f z (v.length-1) ∧
        (Regular veto v f z → HasDerivAt (f (v.length-1)) (y z) z) := by
  simp only [reverseSlope, bind, Option.bind_eq_some_iff, pure, Option.some.injEq] at he
  obtain ⟨t,ht,r,hr,rfl⟩ := he
  obtain ⟨f,hf⟩ := runs_real hd
  rw [Array.toArray_toList] at hf
  have eq : (fun z => f r z ^ 1) = f t.program.size := Option.some.inj hf.push.2.2
  have H (z : ℝ) := sweep_sound (z:=z) (runs_of_all hl)
    (fun j c hj => by simpa using hj) (by simp) ht hf.push.1
  have hx := (H 0).1.push.1.last (by simpa)
  have hy := hf.last (by simp)
  simp only [Array.size_push, Nat.add_sub_cancel, ← eq, pow_one] at hy
  refine ⟨f, _, f r, (H 0).1.push.1, runs_of_all hl, by simpa using hx, hy, fun z => ?_⟩
  obtain ⟨hs,_,h⟩ := H z
  obtain ⟨smooth,mass⟩ := h (by simp [Smooth])
  rw [seed_mass _ hn hs] at mass
  simp [Tape.mass, Tape.weight, hr, velocity] at mass
  refine ⟨mass, ?_⟩
  rw [mass]
  exact (smooth _ (by omega)).1

/-- Sign reflection preserves values and cotangents in absolute value. -/
theorem reflection {x y : Fn} (h : realUnary .neg x = some y) (a b g : ℝ) :
    |y a| = |x a| ∧ |y a - y b| = |x a - x b| ∧
    |g * deriv (fun z : ℝ => -z) (x a)| = |g| := by
  cases h
  simp
  rw [show -x a + x b = -(x a - x b) by ring, abs_neg]

end
end TensorEngine.Core.Chart
