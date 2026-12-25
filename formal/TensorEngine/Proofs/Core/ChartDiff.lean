import TensorEngine.Proofs.Core.ChartEval
import Mathlib.Analysis.SpecialFunctions.Pow.Deriv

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
  case asinh =>
    cases hy
    simp only [Factor.real, Option.bind_some, realUnary, realBinary, show (-1/2 : Rat) < 0 by norm_num,
      if_true] at hm
    rw [inverse, if_pos (fun z => by positivity)] at hm
    simp only [Option.bind_some, Chart.power] at hm
    rw [if_pos (fun z => by positivity)] at hm
    cases hm
    refine ((Real.hasDerivAt_arsinh _).comp z h).congr_deriv ?_
    rw [Real.sqrt_eq_rpow, ← Real.inv_rpow (by positivity)]
    norm_num
  case atan =>
    cases hy
    simp only [Factor.real, Option.bind_some, realUnary, realBinary] at hm
    rw [inverse, if_pos (fun z => by positivity)] at hm
    simp only [Option.map_some, Option.some.injEq] at hm
    subst m
    exact ((Real.hasDerivAt_arctan' _).comp z h).congr_deriv (by simp)
  case log =>
    simp only [realUnary] at hy
    split at hy
    next hp =>
      cases hy
      simp only [Factor.real, Option.bind_some, realBinary] at hm
      rw [inverse, if_pos (fun z => (hp z).ne')] at hm
      simp only [Option.map_some, Option.some.injEq] at hm
      subst m
      exact ((Real.hasDerivAt_log (hp z).ne').comp z h).congr_deriv (by simp)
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
  case erf => exact (Interval.hasDerivAt_erf _).comp z h
  case erfSlope => exact ((Interval.hasDerivAt_erf1 _).comp z h).congr_deriv (by ring)
  case silu =>
    exact (h.mul ((Real.hasDerivAt_sigmoid _).comp z h)).congr_deriv
      (by simp only [Function.comp_apply]; ring)

lemma partials_sound {op : Binary} {l r : Fn} {z : ℝ}
    (hy : realBinary op (f i) (f j) = some (f k))
    (hl : (partials op i j k).1.real f = some l) (hr : (partials op i j k).2.real f = some r)
    (hi : DifferentiableAt ℝ (f i) z) (hj : DifferentiableAt ℝ (f j) z) :
    HasDerivAt (f k) (l z * deriv (f i) z + r z * deriv (f j) z) z := by
  have a := hi.hasDerivAt
  have b := hj.hasDerivAt
  cases op
  case div =>
    simp only [realBinary, inverse] at hy
    split at hy
    next hn =>
      simp only [Option.map_some, Option.some.injEq] at hy
      simp only [partials, Factor.real, realUnary, realBinary, inverse, ite_eq_left hn,
        Option.bind_some, Option.map_some, Option.some.injEq, ← hy, Rat.cast_one] at hl hr
      rw [← hy, ← hl, ← hr]
      exact (a.mul (b.inv (hn z))).congr_deriv (by simp only [div_eq_mul_inv, Pi.inv_apply]; ring)
    contradiction
  all_goals
    simp only [realBinary, partials, Factor.real, Option.some.injEq, Rat.cast_neg, Rat.cast_one] at hy hl hr
    rw [← hy, ← hl, ← hr]
  · exact (a.add b).congr_deriv (by ring)
  · exact (a.sub b).congr_deriv (by ring)
  · exact (a.mul b).congr_deriv (by ring)


def Tape.weight (t : Tape) (f : Nat → Fn) (z : ℝ) (i : Nat) :=
  ((t.bars[i]?.join).map (fun r => f r z)).getD 0

def velocity (f : Nat → Fn) (z : ℝ) : Nat → ℝ
  | 0 => 1
  | i+1 => deriv (f i) z

def Tape.mass (t : Tape) (f : Nat → Fn) (z : ℝ) (k : Nat) :=
  ∑ i ∈ Finset.range (k+1), t.weight f z i * velocity f z i

lemma Tape.mass_succ (t : Tape) (f : Nat → Fn) (z : ℝ) (k : Nat) :
    t.mass f z (k+1) = t.mass f z k + t.weight f z (k+1) * deriv (f k) z := by
  rw [mass, Finset.sum_range_succ]
  rfl

variable {t u : Tape} {z : ℝ}

@[simp] lemma Tape.size_send (t : Tape) (i : Nat) (a : Factor) :
    (t.send i a).bars.size = t.bars.size := by simp [send]

lemma Tape.send_sound {a : Factor} (h : Runs reals f (t.send i a).program) :
    Runs reals f t.program ∧ ∃ x, a.real f = some x ∧
    ∀ z k, i ≤ k → k < t.bars.size →
      (t.send i a).mass f z k = t.mass f z k + x z * velocity f z i := by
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
  refine ⟨hp,x,hx,fun z k hi hk => ?_⟩
  have w (j : Nat) : (t.send i a).weight f z j =
      t.weight f z j + (if j = i then x z else 0) := by
    change ((((t.bars.setIfInBounds i (some (e.emit t.program).2))[j]?).join.map
      (fun r => f r z)).getD 0) = _
    by_cases hj : j = i
    · subst j
      simp [Array.getElem?_setIfInBounds_self_of_lt (hi.trans_lt hk),hv]
    simp [Array.getElem?_setIfInBounds_ne (Ne.symm hj), hj, weight]
  simp only [mass, w, add_mul, Finset.sum_add_distrib, ite_mul, zero_mul,
    Finset.sum_ite_eq', Finset.mem_range, Nat.lt_succ_of_le hi, ite_true]

lemma Tape.pull_before {c : Code} (h : t.pull k c = some u) (hu : Runs reals f u.program) :
    Runs reals f t.program ∧ u.bars.size = t.bars.size := by
  obtain ⟨r,_,he⟩ := Option.bind_eq_some_iff.mp h
  cases c <;> simp only [bind, Option.bind_eq_some_iff, pure, Option.some.injEq] at he
  · subst u
    exact ⟨(send_sound hu).1, by simp⟩
  · subst u
    exact ⟨hu, rfl⟩
  · obtain ⟨a,_,rfl⟩ := he
    exact ⟨(send_sound hu).1, by simp⟩
  · subst u
    exact ⟨(send_sound (send_sound hu).1).1, by simp⟩

lemma Tape.pull_sound {c : Code} (h : t.pull k c = some u) (hu : Runs reals f u.program)
    (hs : k < t.bars.size) (hc : Reads reals f k c)
    (hd : ∀ i, i < k → DifferentiableAt ℝ (f i) z) :
    DifferentiableAt ℝ (f k) z ∧ u.mass f z k = t.mass f z (k+1) := by
  obtain ⟨r,hr,he⟩ := Option.bind_eq_some_iff.mp h
  rw [mass_succ, show t.weight f z (k+1) = f r z by simp [weight, hr]]
  cases c <;> simp only [bind, Option.bind_eq_some_iff, pure, Option.some.injEq] at he <;>
    simp only [Reads, reals] at hc
  case input =>
    subst u
    obtain ⟨_,x,hx,hx'⟩ := send_sound hu
    cases hx
    rw [hx' z k (Nat.zero_le _) hs, ← hc]
    simp [velocity]
  case const q =>
    subst u
    rw [← hc]
    simp
  case unary op i =>
    obtain ⟨a,ha,rfl⟩ := he
    obtain ⟨_,x,hx,hx'⟩ := send_sound hu
    simp only [Factor.real, Option.bind_some, realBinary, Option.bind_eq_some_iff,
      Option.some.injEq] at hx
    obtain ⟨m,hm,rfl⟩ := hx
    have H := localSlope_sound hc.2 rfl ha hm (hd i hc.1)
    rw [hx' z k hc.1 hs, H.deriv, velocity]
    exact ⟨H.differentiableAt, by ring⟩
  case binary op i j =>
    subst u
    obtain ⟨hp,y,hy,hy'⟩ := send_sound hu
    obtain ⟨_,x,hx,hx'⟩ := send_sound hp
    simp only [Factor.real, Option.bind_some, realBinary, Option.bind_eq_some_iff,
      Option.some.injEq] at hx hy
    obtain ⟨l,hl,rfl⟩ := hx
    obtain ⟨r',hr',rfl⟩ := hy
    have H := partials_sound hc.2.2 hl hr' (hd i hc.1) (hd j hc.2.1)
    rw [hy' z k hc.2.1 (by simpa), hx' z k hc.1 hs, H.deriv, velocity, velocity]
    exact ⟨H.differentiableAt, by ring⟩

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
  case log =>
    simp only [realUnary] at h
    split at h
    · cases h; simp only [Function.comp_apply, hx a b]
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

variable {l : Nat → Bool}

def Smooth (f : Nat → Fn) (l : Nat → Bool) (z : ℝ) (k : Nat) :=
  ∀ i, i < k → DifferentiableAt ℝ (f i) z ∧ (l i = false → ∀ a b, f i a = f i b)

lemma inactive {c : Code} (hl : Reads activity l k c) (hf : Reads reals f k c)
    (ha : l k = false) (hd : Smooth f l z k) : ∀ a b, f k a = f k b := by
  cases c <;> simp only [Reads, reals, activity, ha, Option.some.injEq, Bool.or_eq_false_iff] at hl hf
  · contradiction
  · rw [← hf]; exact fun _ _ => rfl
  · exact unary_closed hf.2 ((hd _ hl.1).2 hl.2)
  · exact binary_closed hf.2.2 ((hd _ hl.1).2 hl.2.2.1) ((hd _ hl.2.1).2 hl.2.2.2)

/-- The invariant at a cut pairs each pending cotangent with that slot's real velocity. -/
lemma sweep_sound {v cs : List Code} (hv : Runs activity l v.toArray)
    (hp : ∀ j c, cs[j]? = some c → v[k+j]? = some c)
    (hn : k + cs.length = v.length)
    (he : sweep (table activity v) cs k (seed v) = some t)
    (ht : Runs reals f t.program) :
    Runs reals f (seed v).program ∧ t.bars.size = v.length+1 ∧
    (Smooth f l z k → Smooth f l z v.length ∧ t.mass f z k = (seed v).mass f z v.length) := by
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
    have step : ∃ u, sweep (table activity v) cs (k+1) (seed v) = some u ∧
        (if l k then u.pull k c else some u) = some t := by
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
    have next : (DifferentiableAt ℝ (f k) z ∧ (l k = false → ∀ a b, f k a = f k b)) ∧
        t.mass f z k = u.mass f z (k+1) := by
      split at hs
      next h =>
        obtain ⟨hd',hm⟩ := Tape.pull_sound hs ht (by omega) hf (fun i hi => (hd i hi).1)
        exact ⟨⟨hd', by simp [h]⟩,hm⟩
      next h =>
        cases hs
        have hc := inactive hl hf (by simpa using h) hd
        have eq : f k = fun _ => f k z := funext (fun a => hc a z)
        refine ⟨⟨by rw [eq]; exact differentiableAt_const _, fun _ => hc⟩,?_⟩
        rw [Tape.mass_succ,eq]
        simp
    obtain ⟨hlast,hm⟩ := H (fun i hi => by
      rcases Nat.lt_succ_iff.mp hi |>.eq_or_lt with rfl|h
      · exact next.1
      · exact hd i h)
    exact ⟨hlast,next.2.trans hm⟩

lemma seed_mass {v : List Code} (hn : 0 < v.length) (h : Runs reals f (seed v).program) :
    (seed v).mass f z v.length = deriv (f (v.length - 1)) z := by
  have one : (fun _ : ℝ => (1:ℝ)) = f v.length := by
    simpa [Reads,reals] using h.push.2
  unfold Tape.mass
  rw [Finset.sum_eq_single_of_mem v.length (Finset.mem_range.mpr (Nat.lt_succ_self _))]
  · have vel : velocity f z v.length = deriv (f (v.length - 1)) z := by
      cases e : v.length with
      | zero => omega
      | succ => rfl
    simp only [vel, Tape.weight, seed, Array.getElem?_push, Array.size_replicate]
    simp [← one]
  intro i hi hne
  have hlt : i < v.length := by simp at hi; omega
  simp [Tape.weight, seed, Array.getElem?_push,hne,hlt]

theorem derivative_sound {v d : List Code} (hn : 0 < v.length)
    (hl : (table activity v).all Option.isSome) (he : derivative v = some d)
    (hd : (table calculus d).all Option.isSome) :
    ∃ x y, eval reals v = some x ∧ eval reals d = some y ∧ ∀ z, HasDerivAt x (y z) z := by
  simp only [derivative, bind, Option.bind_eq_some_iff, pure, Option.some.injEq] at he
  obtain ⟨t,ht,r,hr,rfl⟩ := he
  obtain ⟨f,hf⟩ := runs_real hd
  rw [Array.toArray_toList] at hf
  have eq : (fun z => f r z ^ 1) = f t.program.size := Option.some.inj hf.push.2.2
  have H (z : ℝ) := sweep_sound (z:=z) (runs_of_all hl)
    (fun j c hj => by simpa using hj) (by simp) ht hf.push.1
  have hx := (H 0).1.push.1.last (by simpa)
  have hy := hf.last (by simp)
  simp only [Array.size_push, Nat.add_sub_cancel, ← eq, pow_one] at hy
  refine ⟨f (v.length-1), f r, by simpa using hx, hy, ?_⟩
  intro z
  obtain ⟨hs,_,h⟩ := H z
  obtain ⟨smooth,mass⟩ := h (by simp [Smooth])
  rw [seed_mass hn hs] at mass
  simp [Tape.mass, Tape.weight, hr, velocity] at mass
  rw [mass]
  exact (smooth _ (by omega)).1.hasDerivAt

/-- Sign reflection preserves values and cotangents in absolute value. -/
theorem reflection {x y : Fn} (h : realUnary .neg x = some y) (a b g : ℝ) :
    |y a| = |x a| ∧ |y a - y b| = |x a - x b| ∧
    |g * deriv (fun z : ℝ => -z) (x a)| = |g| := by
  cases h
  simp
  rw [show -x a + x b = -(x a - x b) by ring, abs_neg]

end
end TensorEngine.Core.Chart
