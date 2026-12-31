import TensorEngine.Proofs.Core.ChartEval
import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import Mathlib.Analysis.Calculus.Deriv.Inverse
import Mathlib.Topology.Order.LeftRightNhds

/-! Reverse differentiation of the decoded, indexed chart program. -/
namespace TensorEngine.Core.Chart
noncomputable section
open Ops
open scoped Classical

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

lemma Runs.snoc {c : Code} (h : Runs a v p) (hc : Reads a v p.size c) : Runs a v (p.push c) := by
  intro i hi
  rw [Array.size_push] at hi
  rw [Array.toList_push, show (p.toList ++ [c]) = (p.push c).toList by simp, table_push,
    Array.getElem?_push, table_size, Array.length_toList]
  split
  · subst i
    have get (j : Nat) (hj : j < p.size) := h j hj
    cases c <;> simp only [Reads] at hc <;> simp only [step, Option.join_some]
    · rw [hc]
    · rw [hc]
    · rw [get _ hc.1]
      exact hc.2
    · rw [get _ hc.1, get _ hc.2.1]
      exact hc.2.2
  exact h i (by omega)

lemma by_push {P : Array Code → Prop} (nil : P #[]) (push : ∀ p c, P p → P (p.push c))
    (p : Array Code) : P p := by
  obtain ⟨cs⟩ := p
  induction cs using List.reverseRecOn with
  | nil => exact nil
  | append_singleton cs c ih =>
    have e : Array.mk (cs ++ [c]) = cs.toArray.push c := by
      rw [← show (cs.toArray.push c).toList = cs ++ [c] by simp]
    exact e ▸ push _ c ih

lemma Runs.read (h : Runs a v p) {c : Code} (he : p[i]? = some c) : Reads a v i c := by
  induction p using by_push with
  | nil => simp at he
  | push p d ih =>
    rw [Array.getElem?_push] at he
    split at he
    · subst i
      cases he
      exact h.push.2
    exact ih h.push.1 he

/-- A run is preserved by any map of algebras. -/
lemma Runs.map {β : Type} {b : Algebra β} (m : α → β) (input : m a.input = b.input)
    (const : ∀ q, m (a.const q) = b.const q)
    (unary : ∀ op x y, a.unary op x = some y → b.unary op (m x) = some (m y))
    (binary : ∀ op x y z, a.binary op x y = some z → b.binary op (m x) (m y) = some (m z))
    (h : Runs a v p) : Runs b (fun i => m (v i)) p := by
  induction p using by_push with
  | nil => exact fun i hi => by simp at hi
  | push p c ih =>
    obtain ⟨hp,hc⟩ := h.push
    refine (ih hp).snoc ?_
    cases c <;> simp only [Reads] at hc ⊢
    · rw [← hc, input]
    · rw [← hc, const]
    · exact ⟨hc.1, unary _ _ _ hc.2⟩
    · exact ⟨hc.1, hc.2.1, binary _ _ _ _ hc.2.2⟩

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

/-- Real arithmetic reading the input instruction as `g`. -/
def realsWith (g : Fn) : Algebra Fn := { reals with input := g }

lemma runs_real {cs : List Code} (ha : (table calculus cs).all Option.isSome) :
    ∃ v, Runs reals v cs.toArray := by
  let _ : Inhabited Summary := ⟨calculus.input⟩
  have hx := runs_of_all ha
  refine ⟨fun i => (table reals cs)[i]?.join.getD default, ?_⟩
  intro i hi
  obtain ⟨f,hf,_⟩ := table_sound cs i _ (by simpa using hx i hi)
  simp [hf]

/-! The same instructions on a single number: each primitive with its domain. -/

def opDom : Unary → ℝ → Prop
  | .inv, u => u ≠ 0
  | .power q, u => 0 ≤ u ∧ (q < 0 → u ≠ 0)
  | _, _ => True

def opVal : Unary → ℝ → ℝ
  | .sign, u => Real.sign u
  | .neg, u => -u
  | .selfMul, u => u * u
  | .rect b, u => rect b u
  | .natPow n, u => u ^ n
  | .inv, u => u⁻¹
  | .power q, u => u ^ (q:ℝ)
  | .exp, u => Real.exp u
  | .tanh, u => Real.tanh u
  | .sigmoid, u => Real.sigmoid u
  | .silu, u => u * Real.sigmoid u
  | .gelu, u => u * normCdf u
  | .softplus, u => soft u
  | .sin, u => Real.sin u
  | .cos, u => Real.cos u

def binDom : Binary → ℝ → Prop
  | .div, w => w ≠ 0
  | _, _ => True

def binVal : Binary → ℝ → ℝ → ℝ
  | .add, u, w => u + w
  | .sub, u, w => u - w
  | .mul, u, w => u * w
  | .div, u, w => u * w⁻¹
  | .extreme b, u, w => extreme b u w
  | .share, u, w => share (u - w)
  | .maskMul, u, w => maskMul u w

/-- The program as written at the input `z`; `none` outside a primitive's domain. -/
def atReal (z : ℝ) : Algebra ℝ :=
  ⟨z, fun q => q, fun op u => if opDom op u then some (opVal op u) else none,
    fun op u w => if binDom op w then some (binVal op u w) else none⟩

/-- Functions of the input with every domain asked only at `z`. -/
def defined (g : Fn) (z : ℝ) : Algebra Fn :=
  ⟨g, fun q _ => q,
    fun op f => if opDom op (f z) then some (fun t => opVal op (f t)) else none,
    fun op f h => if binDom op (h z) then some (fun t => binVal op (f t) (h t)) else none⟩

/-- The total extension (`0⁻¹ = 0`, real powers of negatives), equal to the program where defined. -/
def extend : Algebra Fn :=
  ⟨id, fun q _ => q, fun op f => some (fun t => opVal op (f t)),
    fun op f h => some (fun t => binVal op (f t) (h t))⟩

private lemma guarded {α} {c : Prop} [Decidable c] {x y : α}
    (h : (if c then some x else none) = some y) : c ∧ x = y := by
  split at h
  · exact ⟨‹c›, Option.some.inj h⟩
  contradiction

lemma power_eq {x y : Fn} {q : Rat} (h : realUnary (.power q) x = some y) :
    y = (fun z => x z ^ (q:ℝ)) ∧ (∀ z, 0 ≤ x z) ∧ (q < 0 → ∀ z, x z ≠ 0) := by
  simp only [realUnary, inverse, power] at h
  split at h
  · split at h
    next hn =>
      simp only [Option.bind_some] at h
      split at h
      next hp =>
        cases h
        have hx (z) := inv_nonneg.mp (hp z)
        refine ⟨?_, hx, fun _ => hn⟩
        funext z
        rw [Rat.cast_neg, Real.inv_rpow (hx z), Real.rpow_neg (hx z), inv_inv]
      contradiction
    contradiction
  next hq =>
    split at h
    next hp =>
      cases h
      exact ⟨rfl, hp, fun hn => (hq hn).elim⟩
    contradiction

lemma realUnary_at {op : Unary} {f y : Fn} (h : realUnary op f = some y) (z : ℝ) :
    (defined f z).unary op f = some y := by
  have key : opDom op (f z) ∧ y = fun t => opVal op (f t) := by
    cases op
    case power q =>
      obtain ⟨e,hp,hn⟩ := power_eq h
      exact ⟨⟨hp z, fun hq => hn hq z⟩, e⟩
    case inv =>
      simp only [realUnary, inverse] at h
      obtain ⟨hn,rfl⟩ := guarded h
      exact ⟨hn z, rfl⟩
    all_goals
      cases h
      exact ⟨trivial, rfl⟩
  exact (ite_eq_left key.1).trans (congrArg some key.2.symm)

lemma realBinary_at {op : Binary} {f h y : Fn} (e : realBinary op f h = some y) (g : Fn) (z : ℝ) :
    (defined g z).binary op f h = some y := by
  have key : binDom op (h z) ∧ y = fun t => binVal op (f t) (h t) := by
    cases op
    case div =>
      simp only [realBinary, inverse] at e
      obtain ⟨u,hu,rfl⟩ := Option.map_eq_some_iff.mp e
      obtain ⟨hn,rfl⟩ := guarded hu
      exact ⟨hn z, rfl⟩
    all_goals
      cases e
      exact ⟨trivial, rfl⟩
  exact (ite_eq_left key.1).trans (congrArg some key.2.symm)

variable {f R : Nat → Fn} {g : Fn} {z : ℝ}

/-- A globally defined run is defined at every point. -/
lemma runs_defined (h : Runs (realsWith g) f p) (z : ℝ) : Runs (defined g z) f p :=
  h.map (a := realsWith g) (b := Chart.defined g z) id rfl (fun _ => rfl) (fun _ _ _ e => realUnary_at e z)
    (fun _ _ _ _ e => realBinary_at e g z)

lemma runs_atReal (h : Runs (Chart.defined g z) f p) (hz : g z = z) :
    Runs (atReal z) (fun i => f i z) p := by
  refine h.map (a := Chart.defined g z) (b := Chart.atReal z) (fun x => x z) hz (fun _ => rfl) (fun op x y e => ?_)
    (fun op x w y e => ?_)
  all_goals
    obtain ⟨c,rfl⟩ := guarded e
    exact ite_eq_left c

lemma runs_total (h : Runs (Chart.defined g z) f p) (hg : g = id) : Runs extend f p := by
  refine h.map (a := Chart.defined g z) (b := Chart.extend) id hg (fun _ => rfl) (fun _ _ _ e => ?_) (fun _ _ _ _ e => ?_)
  all_goals exact congrArg some (guarded e).2

lemma runs_extend {a : Algebra α} (h : Runs a v p) : ∃ R, Runs extend R p := by
  let _ : Inhabited Fn := ⟨id⟩
  refine ⟨_, runs_of_all (a := extend) (cs := p.toList) ?_⟩
  induction p using by_push with
  | nil => simp [table]
  | push p c ih =>
    obtain ⟨hp,hc⟩ := h.push
    have all := ih hp
    have get (i : Nat) (hi : i < p.size) : ∃ y, (table extend p.toList)[i]?.join = some y :=
      ⟨_, runs_of_all all i (by simpa)⟩
    rw [table_push, Array.all_push, all]
    cases c with
    | input => rfl
    | const q => rfl
    | unary op i =>
      obtain ⟨y,e⟩ := get i hc.1
      simp only [step, e, Option.bind_some]
      rfl
    | binary op i j =>
      obtain ⟨y,e⟩ := get i hc.1
      obtain ⟨w,e'⟩ := get j hc.2.1
      simp only [step, e, e', Option.bind_some]
      rfl

/-- Where the reading `g` of the input is the identity, the program as written has the values
    and domains of the run on `g`. -/
lemma runs_unread (h : Runs (Chart.defined g z) f p) (hr : Runs Chart.extend R p) (hz : g z = z) :
    (∀ i, i < p.size → R i z = f i z) ∧ Runs (Chart.defined id z) R p := by
  induction p using by_push with
  | nil => exact ⟨fun i hi => by simp at hi, fun i hi => by simp at hi⟩
  | push p c ih =>
    obtain ⟨hp,hc⟩ := h.push
    obtain ⟨rp,rc⟩ := hr.push
    obtain ⟨eq,run⟩ := ih hp rp
    have key : Reads (Chart.defined id z) R p.size c ∧ R p.size z = f p.size z := by
      cases c <;> simp only [Reads, Chart.defined, Chart.extend, Option.some.injEq] at hc rc ⊢
      · exact ⟨rc, by rw [← rc, ← hc]; exact hz.symm⟩
      · exact ⟨rc, by rw [← rc, ← hc]⟩
      · obtain ⟨dom,e⟩ := guarded hc.2
        rw [← eq _ hc.1] at dom
        refine ⟨⟨rc.1, (ite_eq_left dom).trans (congrArg some rc.2)⟩, ?_⟩
        rw [← rc.2, ← e]
        simp only [eq _ hc.1]
      · obtain ⟨dom,e⟩ := guarded hc.2.2
        rw [← eq _ hc.2.1] at dom
        refine ⟨⟨rc.1, rc.2.1, (ite_eq_left dom).trans (congrArg some rc.2.2)⟩, ?_⟩
        rw [← rc.2.2, ← e]
        simp only [eq _ hc.1, eq _ hc.2.1]
    refine ⟨fun i hi => ?_, run.snoc key.1⟩
    rcases Nat.lt_succ_iff.mp (by simpa using hi) |>.eq_or_lt with rfl|hi
    · exact key.2
    exact eq i hi

def Factor.real (v : Nat → Fn) : Factor → Fn
  | .ref i => v i
  | .lit q => fun _ => q
  | .one op a => fun t => opVal op (a.real v t)
  | .two op a b => fun t => binVal op (a.real v t) (b.real v t)

def Factor.Dom (v : Nat → Fn) (z : ℝ) : Factor → Prop
  | .ref _ | .lit _ => True
  | .one op a => a.Dom v z ∧ opDom op (a.real v z)
  | .two op a b => a.Dom v z ∧ b.Dom v z ∧ binDom op (b.real v z)

lemma Factor.sound (a : Factor) (h : Runs (defined g z) f (a.emit p).1) :
    Runs (defined g z) f p ∧ a.real f = f (a.emit p).2 ∧ a.Dom f z := by
  induction a generalizing p with
  | ref i => exact ⟨h, rfl, trivial⟩
  | lit q => exact ⟨h.push.1, h.push.2, trivial⟩
  | one op a ih =>
    simp only [emit] at h ⊢
    obtain ⟨hp,he,hd⟩ := ih h.push.1
    obtain ⟨dom,e⟩ := guarded h.push.2.2
    rw [real, Dom, he]
    exact ⟨hp, e, hd, dom⟩
  | two op a b ia ib =>
    simp only [emit] at h ⊢
    obtain ⟨hu,hb,db⟩ := ib h.push.1
    obtain ⟨hp,ha,da⟩ := ia hu
    obtain ⟨dom,e⟩ := guarded h.push.2.2.2
    rw [real, Dom, ha, hb]
    exact ⟨hp, e, da, db, dom⟩

set_option maxHeartbeats 600000 in
lemma localSlope_sound {op : Unary} {a : Factor} {z : ℝ}
    (hy : opDom op (f i z)) (hk : f k = fun t => opVal op (f i t))
    (he : localSlope op i k = some a) (ha : a.Dom f z)
    (hd : DifferentiableAt ℝ (f i) z) :
    HasDerivAt (fun t => opVal op (f i t)) (a.real f z * deriv (f i) z) z := by
  have h := hd.hasDerivAt
  cases op <;> simp only [localSlope, Option.some.injEq, reduceCtorEq] at he <;> try contradiction
  all_goals subst a
  all_goals simp only [Factor.real, hk, opVal, binVal, Rat.cast_neg, Rat.cast_one, Rat.cast_natCast]
  case power q =>
    have H : f i z ≠ 0 ∨ 1 ≤ (q : ℝ) := by
      by_cases hq : q < 1
      · exact Or.inl (ha.2.1.2.2 (sub_neg.mpr hq))
      exact Or.inr (by exact_mod_cast not_lt.mp hq)
    simp only [Rat.cast_sub, Rat.cast_one]
    exact (h.rpow_const H).congr_deriv (by ring)
  case inv => exact (h.inv hy).congr_deriv (by simp [div_eq_mul_inv, inv_pow, mul_comm])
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

lemma pullFactor_sound {op : Unary} {a : Factor} {z : ℝ}
    (hy : opDom op (f i z)) (hk : f k = fun t => opVal op (f i t))
    (he : pullFactor veto op i k = some a) (ha : a.Dom f z)
    (hd : DifferentiableAt ℝ (f i) z)
    (hr : veto → op = .rect true → f i z ≠ 0) :
    HasDerivAt (fun t => opVal op (f i t)) (a.real f z * deriv (f i) z) z := by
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
    exact (Interval.abs_deriv hn).comp z hd.hasDerivAt
  exact localSlope_sound hy hk he ha hd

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

lemma partials_sound {op : Binary} {a b : Factor} {z : ℝ}
    (hy : binDom op (f j z)) (hk : f k = fun t => binVal op (f i t) (f j t))
    (hp : partials op i j k = some (a,b)) (dx dy : ℝ) :
    binarySlope op (f i z) (f j z) (f k z) dx dy = a.real f z * dx + b.real f z * dy ∧
    (z ∉ crossings f (.binary op i j) → HasDerivAt (f i) dx z → HasDerivAt (f j) dy z →
      HasDerivAt (f k) (binarySlope op (f i z) (f j z) (f k z) dx dy) z) := by
  cases op
  case share => contradiction
  case maskMul => contradiction
  case extreme upper =>
    rw [hk]
    refine ⟨?_, fun hn hi hj => extreme_deriv upper hi hj (fun he => ?_)⟩
    · cases upper <;> cases hp <;>
        simp only [binarySlope, selectSlope, Factor.real, binVal, share, Real.sign, sub_pos, sub_neg,
          Bool.false_eq_true, ite_false, ite_true] <;> split_ifs <;> first | ring1 | linarith
    by_contra h
    exact hn ⟨he, hi.differentiableAt, hj.differentiableAt, by rwa [hi.deriv,hj.deriv]⟩
  case div =>
    cases hp
    refine ⟨by simp only [binarySlope, Factor.real, binVal, opVal, hk]; push_cast; ring,
      fun _ hi hj => ?_⟩
    rw [hk]
    apply (hi.mul (hj.inv hy)).congr_deriv
    simp only [binarySlope, binVal, Pi.inv_apply]
    ring
  all_goals
    cases hp
    rw [hk]
    refine ⟨by simp [binarySlope, Factor.real] <;> ring, fun _ hi hj => ?_⟩
  · exact hi.add hj
  · exact hi.sub hj
  · apply (hi.mul hj).congr_deriv
    simp only [binarySlope]
    ring

/-- Slot velocities on the primal DAG. Closed slots have zero velocity. -/
def tangent (v : List Code) (l : Nat → Bool) (f : Nat → Fn) (z : ℝ) (k : Nat) : ℝ :=
  let read := fun i => if _h : i < k then tangent v l f z i else 0
  if l k then
    match v[k]?.map Code.pullback with
    | some .input => 1
    | some (.unary op i) =>
      ((pullFactor true op i k).map (Factor.real f) |>.getD 0) z * read i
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

variable {t u : Tape}

@[simp] lemma Tape.size_send (t : Tape) (i : Nat) (a : Factor) :
    (t.send i a).bars.size = t.bars.size := by simp [send]

lemma Factor.before (x : Factor) {a : Algebra α} (h : Runs a v (x.emit p).1) : Runs a v p := by
  induction x generalizing p with
  | ref i => exact h
  | lit q => exact h.push.1
  | one op x ih => exact ih h.push.1
  | two op x y ix iy => exact ix (iy h.push.1)

lemma Tape.send_before {a : Algebra α} {x : Factor} (h : Runs a v (t.send i x).program) :
    Runs a v t.program := Factor.before _ h

lemma Tape.pull_before {a : Algebra α} {c : Code} (h : t.pull k c veto = some u) (hu : Runs a v u.program) :
    Runs a v t.program ∧ u.bars.size = t.bars.size := by
  obtain ⟨r,_,he⟩ := Option.bind_eq_some_iff.mp h
  cases c <;> simp only [bind, Option.bind_eq_some_iff, pure, Option.some.injEq] at he
  · subst u
    exact ⟨send_before hu, by simp⟩
  · subst u
    exact ⟨hu, rfl⟩
  · obtain ⟨x,_,rfl⟩ := he
    exact ⟨send_before hu, by simp⟩
  · obtain ⟨⟨x,y⟩,_,rfl⟩ := he
    exact ⟨send_before (send_before hu), by simp⟩

lemma sweep_before {a : Algebra α} {live : Array (Option Bool)} {cs : List Code} {seed : Tape}
    (he : sweep veto live cs k seed = some t) (ht : Runs a v t.program) :
    Runs a v seed.program ∧ t.bars.size = seed.bars.size := by
  induction cs generalizing k t with
  | nil =>
    obtain rfl : seed = t := by simpa [sweep] using he
    exact ⟨ht,rfl⟩
  | cons c cs ih =>
    unfold sweep at he ih
    rw [List.zipIdx_cons, List.foldr_cons] at he
    simp only [bind, pure, Option.bind_eq_some_iff] at he
    obtain ⟨u,hu,b,_,hs⟩ := he
    have before : Runs a v u.program ∧ t.bars.size = u.bars.size := by
      split at hs
      · exact Tape.pull_before hs ht
      cases hs
      exact ⟨ht,rfl⟩
    have H := ih hu before.1
    exact ⟨H.1, before.2.trans H.2⟩

lemma reverseSlope_before {a : Algebra α} {p d : List Code} (he : reverseSlope p veto = some d)
    (h : Runs a v d.toArray) : Runs a v p.toArray := by
  simp only [reverseSlope, bind, Option.bind_eq_some_iff, pure, Option.some.injEq] at he
  obtain ⟨t,ht,r,_,rfl⟩ := he
  rw [Array.toArray_toList] at h
  exact (sweep_before ht h.push.1).1.push.1

lemma Tape.send_sound {a : Factor} (h : Runs (defined g z) f (t.send i a).program) :
    Runs (defined g z) f t.program ∧ a.Dom f z ∧
    ∀ w k, i ≤ k → k < t.bars.size →
      (t.send i a).mass w f z k = t.mass w f z k + a.real f z * velocity w i := by
  let e := match t.bars[i]?.join with
    | none => a
    | some j => Factor.two .add (.ref j) a
  obtain ⟨hp,he,hd⟩ := e.sound (p := t.program) h
  have H : a.Dom f z ∧ f (e.emit t.program).2 z = t.weight f z i + a.real f z := by
    rw [← he]
    unfold e at hd ⊢
    cases hj : t.bars[i]?.join with
    | none =>
      simp only [hj] at hd
      exact ⟨hd, by simp [weight, hj]⟩
    | some j =>
      simp only [hj, Factor.Dom] at hd
      exact ⟨hd.2.1, by simp [weight, hj, Factor.real, binVal]⟩
  refine ⟨hp,H.1,fun w k hi hk => ?_⟩
  have weight_eq (j : Nat) : (t.send i a).weight f z j =
      t.weight f z j + (if j = i then a.real f z else 0) := by
    change ((((t.bars.setIfInBounds i (some (e.emit t.program).2))[j]?).join.map
      (fun r => f r z)).getD 0) = _
    by_cases hj : j = i
    · subst j
      simp [Array.getElem?_setIfInBounds_self_of_lt (hi.trans_lt hk),H.2]
    simp [Array.getElem?_setIfInBounds_ne (Ne.symm hj), hj, weight]
  simp only [mass, weight_eq, add_mul, Finset.sum_add_distrib, ite_mul, zero_mul,
    Finset.sum_ite_eq', Finset.mem_range, Nat.lt_succ_of_le hi, ite_true]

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

lemma cotangent_eq (op : Binary) (x y : ℝ) : binVal (cotangentOp op) x y = x * y := by
  cases op <;> simp [binVal, cotangentOp, maskMul_eq]

lemma unaryCotangent_eq (op : Unary) (x y : ℝ) : binVal (unaryCotangentOp op) x y = x * y := by
  cases op <;> try rfl
  case natPow n => cases n <;> simp [binVal, unaryCotangentOp, maskMul_eq]

lemma leftAction_eq {op : Binary} {a b : Factor} (r : Nat) (f : Nat → Fn) (t : ℝ)
    (hp : partials op i j k = some (a,b)) :
    (leftAction op r j a).real f t = f r t * a.real f t := by
  cases op
  case div =>
    cases hp
    simp [leftAction, Factor.real, binVal]
  all_goals simp only [leftAction, Factor.real, cotangent_eq]

lemma Reads.pullback {c : Code} (h : Reads (defined g z) f k c) :
    Reads (defined g z) f k c.pullback := by
  cases c <;> try exact h
  case unary op i =>
    cases op <;> try exact h
    obtain ⟨dom,e⟩ := guarded h.2
    exact ⟨h.1, h.1, (ite_eq_left trivial).trans (congrArg some e)⟩

lemma crossings_pullback (f : Nat → Fn) (c : Code) : crossings f c.pullback = crossings f c := by
  cases c <;> try rfl
  case unary op i => cases op <;> rfl

lemma Tape.pull_sound {c : Code} {v : List Code}
    (h : t.pull k c veto = some u) (hu : Runs (defined g z) f u.program)
    (hs : k < t.bars.size) (hc : Reads (defined g z) f k c) (heq : v[k]?.map Code.pullback = some c)
    (regular : Regular veto v f z →
      z ∉ crossings f c ∧ (veto → ∀ i, c = .unary (.rect true) i → f i z ≠ 0)) (hl : l k)
    (hg : HasDerivAt g 1 z)
    (hd : ∀ i, i < k → Regular veto v f z → HasDerivAt (f i) (tangent v l f z i) z) :
    (Regular veto v f z → HasDerivAt (f k) (tangent v l f z k) z) ∧
    u.mass (tangent v l f z) f z k = t.mass (tangent v l f z) f z (k+1) := by
  obtain ⟨r,hr,he⟩ := Option.bind_eq_some_iff.mp h
  rw [mass_succ, show t.weight f z (k+1) = f r z by simp [weight, hr]]
  rw [tangent]
  cases c <;> simp only [bind, Option.bind_eq_some_iff, pure, Option.some.injEq] at he <;>
    simp only [Reads, defined] at hc <;> simp only [hl, ite_true, heq]
  case input =>
    subst u
    obtain ⟨_,_,hx⟩ := send_sound hu
    rw [hx _ k (Nat.zero_le _) hs, ← hc]
    exact ⟨fun _ => hg, by simp [velocity, Factor.real]⟩
  case const q =>
    subst u
    rw [← hc]
    exact ⟨fun _ => hasDerivAt_const _ _, by simp⟩
  case unary op i =>
    obtain ⟨a,ha,rfl⟩ := he
    obtain ⟨_,dom,hx⟩ := send_sound hu
    obtain ⟨own,e⟩ := guarded hc.2
    rw [hx _ k hc.1 hs, velocity]
    simp only [pullFactor_true ha, Option.map_some, Option.getD_some, dite_eq_left hc.1]
    refine ⟨fun hz => ?_, by simp only [Factor.real, unaryCotangent_eq]; ring⟩
    have hi := hd i hc.1 hz
    have H := pullFactor_sound own e.symm ha dom.2.1 hi.differentiableAt
      (fun hv eq => (regular hz).2 hv i (by rw [eq]))
    rw [hi.deriv] at H
    rw [← e]
    exact H
  case binary op i j =>
    obtain ⟨⟨a,b⟩,hp',rfl⟩ := he
    obtain ⟨hp,_,hy⟩ := send_sound hu
    obtain ⟨_,_,hx⟩ := send_sound hp
    obtain ⟨own,e⟩ := guarded hc.2.2
    have H := partials_sound (z := z) own e.symm hp' (tangent v l f z i) (tangent v l f z j)
    rw [hy _ k hc.2.1 (by simpa), hx _ k hc.1 hs, velocity, velocity]
    simp only [dite_eq_left hc.1, dite_eq_left hc.2.1]
    refine ⟨fun hz => H.2 (regular hz).1 (hd i hc.1 hz) (hd j hc.2.1 hz), ?_⟩
    rw [H.1, leftAction_eq r f z hp']
    simp only [Factor.real, cotangent_eq]
    ring

def Smooth (veto : Bool) (v : List Code) (f : Nat → Fn) (l : Nat → Bool) (z : ℝ) (k : Nat) :=
  ∀ i, i < k → (Regular veto v f z → HasDerivAt (f i) (tangent v l f z i) z) ∧
    (l i = false → ∀ a b, f i a = f i b)

lemma inactive {c : Code} (hl : Reads activity l k c) (hf : Reads (defined g z) f k c)
    (ha : l k = false) (hd : ∀ i, i < k → l i = false → ∀ a b, f i a = f i b) :
    ∀ a b, f k a = f k b := by
  intro a b
  cases c <;> simp only [Reads, defined, activity, ha, Option.some.injEq, Bool.or_eq_false_iff] at hl hf
  · contradiction
  · rw [← hf]
  · rw [← (guarded hf.2).2]
    simp only [hd _ hl.1 hl.2 a b]
  · rw [← (guarded hf.2.2).2]
    simp only [hd _ hl.1 hl.2.2.1 a b, hd _ hl.2.1 hl.2.2.2 a b]

/-- The invariant at a cut pairs each pending cotangent with that slot's real velocity. -/
lemma sweep_sound {v cs : List Code} (hv : Runs activity l v.toArray)
    (hp : ∀ j c, cs[j]? = some c → v[k+j]? = some c)
    (hn : k + cs.length = v.length)
    (he : sweep veto (table activity v) cs k (seed v) = some t)
    (ht : Runs (defined g z) f t.program) (hg : HasDerivAt g 1 z) :
    Smooth veto v f l z k → Smooth veto v f l z v.length ∧
      t.mass (tangent v l f z) f z k = (seed v).mass (tangent v l f z) f z v.length := by
  induction cs generalizing k t with
  | nil =>
    simp [sweep] at he
    subst t
    simp at hn
    subst k
    exact fun h => ⟨h,rfl⟩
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
    have before : Runs (defined g z) f u.program := by
      split at hs
      · exact (Tape.pull_before hs ht).1
      cases hs
      exact ht
    have prior := sweep_before hu before
    have hsize : u.bars.size = v.length+1 := prior.2.trans (by simp [seed])
    have H := ih (k:=k+1) (fun j d hj => by
      simpa [Nat.add_assoc, Nat.add_comm 1] using hp (j+1) d hj)
      (by simp at hn; omega) hu before
    have hf := prior.1.push.1.read (i:=k) (c:=c) (by simpa)
    intro hd
    have next : ((Regular veto v f z → HasDerivAt (f k) (tangent v l f z k) z) ∧
        (l k = false → ∀ a b, f k a = f k b)) ∧
        t.mass (tangent v l f z) f z k = u.mass (tangent v l f z) f z (k+1) := by
      split at hs
      next h =>
        have reg (hz : Regular veto v f z) : z ∉ crossings f c.pullback ∧
            (veto → ∀ i, c.pullback = .unary (.rect true) i → f i z ≠ 0) := by
          rw [crossings_pullback]
          exact ⟨hz.1 _ (List.mem_of_getElem? e), fun hv i hi => hz.2 hv k i (by rw [e, pullback_rect hi])⟩
        obtain ⟨hd',hm⟩ := Tape.pull_sound hs ht (by omega) hf.pullback (by simp [e]) reg h hg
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

lemma seed_mass (w : Nat → ℝ) {v : List Code} (hn : 0 < v.length)
    (h : Runs (defined g z) f (seed v).program) :
    (seed v).mass w f z v.length = w (v.length - 1) := by
  have one : (fun _ : ℝ => (1:ℝ)) = f v.length := by
    simpa [Reads,defined] using h.push.2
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

/-- At a point where the run is defined and the input has unit slope, the reverse tape is the
    forward selection, and the derivative wherever `Regular` holds. -/
theorem reverseSlope_sound {v d : List Code} (hn : 0 < v.length)
    (hl : Runs activity l v.toArray) (he : reverseSlope v veto = some d)
    (hf : Runs (defined g z) f d.toArray) (hg : HasDerivAt g 1 z) :
    f (d.length - 1) z = tangent v l f z (v.length - 1) ∧
      (Regular veto v f z → HasDerivAt (f (v.length - 1)) (f (d.length - 1) z) z) := by
  simp only [reverseSlope, bind, Option.bind_eq_some_iff, pure, Option.some.injEq] at he
  obtain ⟨t,ht,r,hr,rfl⟩ := he
  rw [Array.toArray_toList] at hf
  have eq : f r = f t.program.size := by simpa [opVal] using (guarded hf.push.2.2).2
  have hs := (sweep_before ht hf.push.1).1
  obtain ⟨smooth,mass⟩ := sweep_sound hl (fun j c hj => by simpa using hj) (by simp) ht hf.push.1 hg
    (by simp [Smooth])
  rw [seed_mass _ hn hs] at mass
  simp [Tape.mass, Tape.weight, hr, velocity] at mass
  simp only [Array.length_toList, Array.size_push, Nat.add_sub_cancel, ← eq]
  exact ⟨mass, fun hz => mass ▸ (smooth _ (by omega)).1 hz⟩

/-- Sign reflection preserves values and cotangents in absolute value. -/
theorem reflection {x y : Fn} (h : realUnary .neg x = some y) (a b g : ℝ) :
    |y a| = |x a| ∧ |y a - y b| = |x a - x b| ∧
    |g * deriv (fun z : ℝ => -z) (x a)| = |g| := by
  cases h
  simp
  rw [show -x a + x b = -(x a - x b) by ring, abs_neg]

end
end TensorEngine.Core.Chart
