/- The reverse affine program in Core/SignedReads, evaluated without summaries:
   for arbitrary boundary cotangents (in particular, dot products with the loss
   gradients), pair each with the reindexed perturbation and add. -/
import Mathlib.Basic.Real.Basic
import Mathlib.Data.List.Induction
import Mathlib.Tactic.Ring
import TensorEngine.Core.SignedReads

namespace TensorEngine.Core.SignedReads

/-- Distances from both ends of an axis: reversal swaps them at every length. -/
abbrev Entry := Nat × Nat
abbrev Coord := List Entry
abbrev Variation := Coord → ℝ
abbrev Cotangent := Variation → ℝ

variable (move : Nat → Entry → Entry)

/-- In the value sweep a leaf is an arbitrary value at each coordinate. In the
    reverse sweep it is an arbitrary pairing with a perturbation. -/
def Domain : Bool → Type
  | true => Coord
  | false => Variation

def transport : (f : Bool) → (Coord → Coord) → Domain f → Domain f
  | true, p => p
  | false, p => fun d => d ∘ p

variable (fwd : Bool) (seed : Nat → Domain fwd → ℝ)

def rotate (s : Int) (x : Entry) : Entry :=
  let n := x.1 + x.2 + 1
  let i := ((Int.ofNat x.1 - s) % Int.ofNat n).toNat
  (i, n - 1 - i)

/-- At a declared period only coordinates of that size occur; extend by
    identity elsewhere. Period zero leaves the size free. -/
def rotateAt (n : Nat) (s : ℤ) (x : Entry) : Entry :=
  if n = 0 ∨ n = x.1 + x.2 + 1 then rotate s x else x

def action : Unary → Entry → Entry
  | .reverse => Prod.swap
  | .roll n s => rotateAt n s
  | .opaqueMap j => move j

def coordinate (x : Coord) (a : Axis) : Entry :=
  a.via.foldr (action move) ((a.slot.bind (x[·]?)).getD 0)

def index (p : Projection) (x : Coord) : Coord := p.map (coordinate move x)

/-- Adjacent coordinates, row major. Each digit stores distances to both ends;
    its radix is the sum of those distances plus one. -/
def appendDigit (a d : Entry) : Entry :=
  let n := d.1 + d.2 + 1
  (a.1 * n + d.1, a.2 * n + d.2)

/-- A declared one-entry dimension has only coordinate (0,0). Every
    other extent can vary freely. -/
def address (ds : Digits) (v : Nat → Entry) (a : Entry) : Entry :=
  ds.foldl (fun p d => appendDigit p (if d.2 = 1 then 0 else v d.1)) a

private theorem squeeze (ds : Digits) (v : Nat → Entry) (a : Entry) :
    address ds v a = (digits ds).foldl (fun p d => appendDigit p (v d.1)) a := by
  unfold address digits
  induction ds generalizing a with
  | nil => rfl
  | cons d ds ih =>
    by_cases h : d.2 = 1
    · simp [h, show ∀ p : Entry, appendDigit p 0 = p by simp [appendDigit], ih]
    · simp [h, ih]

/-- Direct interpretation: on the affected label apply the gather, discard
    the dropped singleton, and look up every other coordinate by its label. -/
def sample (e : Edge) (x : Coord) : Coord :=
  let atLabel := fun l => (((e.output.idxOf? l).bind (x[·]?)).getD (0 : Entry))
  e.input.map fun l =>
    match e.rule with
    | .radix k ds => if l = k then address ds atLabel 0 else atLabel l
    | .drop k => if l = k then 0 else atLabel l
    | .gather k t r =>
      let y := (t.map atLabel).getD 0
      if l = k then match r with
        | .slice none none (some (-1)) => y.swap
        | .roll n s => rotateAt n s y
        | _ => move e.consumer y
      else atLabel l
    | _ => atLabel l

/-- A direct use receives the common rule multiplier and the product of its
    per-fan gains. Other storage transforms can act arbitrarily. -/
def Binding.apply (b : Binding) (common : ℝ) (gain : Nat → ℝ) (other v : ℝ) : ℝ :=
  if b.detached then 0
  else if b.mapped ∨ b.view ∨ b.differential ∨ b.folded ∨ b.leaves ≠ 1 ∨ b.stored ≠ b.placed then other
  else common * (b.fan.map gain).prod * v

theorem Binding.direct_sound {b : Binding} (ok : b.direct) (common : ℝ)
    (gain : Nat → ℝ) (other v : ℝ) : b.apply common gain other v = common * v := by
  simp [Binding.direct, and_assoc] at ok
  obtain ⟨hs,hf,hl,hr,hd,hm,hv,hx⟩ := ok
  simp [Binding.apply, hs,hf,hl,hr,hd,hm,hv,hx]

def applyRule (e : Edge) (v : ℝ) : ℝ :=
  match e.rule with
  | .storage b => b.apply 1 (fun _ => 1) 0 v -- perturbation after the common multiplier
  | .neg => -v
  | .sub i => if i = 0 then v else -v
  | .mul q => q * v
  | _ => v

private theorem local_action (e : Edge) (ok : e.supported) (v : ℝ) : applyRule e v = e.slope * v := by
  cases h : e.rule <;> simp [applyRule, Edge.slope, h]
  · split <;> simp
  · simp [Edge.supported, h] at ok
    rw [Binding.direct_sound ok, one_mul]

private theorem local_index (e : Edge) (ok : e.supported) : sample move e = index move e.axes := by
  funext x
  simp only [sample, index, Edge.axes, List.map_map]
  apply List.map_congr_left
  intro l _
  cases h : e.rule <;> simp [Edge.axis, coordinate, h]
  · rename_i k ds
    simp [Edge.supported, h] at ok
    obtain ⟨d,hd⟩ := List.length_eq_one_iff.mp ok
    by_cases he : l = k <;> simp [he, squeeze, hd, appendDigit]
  · split <;> rfl
  · rename_i k t r
    by_cases he : l = k
    · simp [he, Index.symbol]
      split <;> cases t <;> simp_all [action]
    · simp [he]

/-- Direct interpretation, without collection. An instruction sums its complete
    signed inputs, including constant sources, or the pullbacks of all consumers. -/
def send (values : Array (Domain fwd → ℝ)) (g : Domain fwd → ℝ) (e : Edge) : Domain fwd → ℝ :=
  fun d => g d + applyRule e ((values[e.consumer]?.getD 0) (transport fwd (sample move e) d))

def read (values : Array (Domain fwd → ℝ)) : Node → (Domain fwd → ℝ)
  | none => seed values.size
  | some es => es.foldl (send move fwd values) 0

def evaluate (ns : List Node) : Array (Domain fwd → ℝ) :=
  ns.foldl (fun a n => a.push (read move fwd seed a n)) #[]

private theorem rotate_zero (x : Entry) : rotate 0 x = x := by
  apply Prod.ext <;> simp only [rotate, Int.ofNat_eq_natCast, sub_zero, Nat.cast_add, Nat.cast_one,
    Int.emod_eq_of_lt (by omega : (0 : ℤ) ≤ ↑x.1) (by omega : (x.1 : ℤ) < x.1+x.2+1)] <;> omega

private theorem rotate_size (s : ℤ) (x : Entry) :
    (rotate s x).1 + (rotate s x).2 + 1 = x.1 + x.2 + 1 := by
  let n : ℤ := x.1 + x.2 + 1
  have hi := Int.emod_lt_of_pos ((x.1 : ℤ) - s) (show 0 < n by unfold n; omega)
  unfold n at *
  simp only [rotate, Int.ofNat_eq_natCast, Nat.cast_add, Nat.cast_one]
  omega

private theorem rotate_add (s t : ℤ) (x : Entry) : rotate (s+t) x = rotate s (rotate t x) := by
  let n : ℤ := x.1 + x.2 + 1
  have hn : 0 < n := by unfold n; omega
  have lo := Int.emod_nonneg ((x.1 : ℤ) - t) (by omega : n ≠ 0)
  have first : ((rotate t x).1 : ℤ) = ((x.1 : ℤ) - t) % n := by
    unfold n at *
    simp only [rotate, Int.ofNat_eq_natCast, Nat.cast_add, Nat.cast_one]
    omega
  have eq : ((x.1 : ℤ) - (s + t)) % n = (((x.1 : ℤ) - t) % n - s) % n := by
    rw [show (x.1 : ℤ) - (s+t) = x.1 - t - s by omega, Int.emod_sub_emod]
  conv_lhs => unfold rotate
  conv_rhs => rw [rotate, rotate_size]
  simp only [Int.ofNat_eq_natCast, first, Nat.cast_add, Nat.cast_one]
  rw [eq]

private theorem rotate_reverse (s : ℤ) (x : Entry) :
    rotate (-s) x.swap = (rotate s x).swap := by
  let n : ℤ := x.1 + x.2 + 1
  have hn : 0 < n := by unfold n; omega
  have lo := Int.emod_nonneg ((x.1 : ℤ) - s) (by omega : n ≠ 0)
  have hi := Int.emod_lt_of_pos ((x.1 : ℤ) - s) hn
  have eq : ((x.2 : ℤ) - -s) % n = n - 1 - ((x.1 : ℤ) - s) % n := by
    rw [show (x.2 : ℤ) - -s = n - 1 - (x.1 - s) by unfold n; omega]
    calc
      _ = (n - 1 - ((x.1 : ℤ) - s) % n) % n := by
        rw [Int.sub_emod_emod]
      _ = _ := Int.emod_eq_of_lt (by omega) (by omega)
  simp only [rotate, Prod.swap, Prod.mk.injEq, Nat.add_comm x.2 x.1, Int.ofNat_eq_natCast, Nat.cast_add, Nat.cast_one]
  unfold n at *
  omega

private theorem rotateAt_mod (n : Nat) (s : ℤ) (x : Entry) :
    rotateAt n (s % n) x = rotateAt n s x := by
  unfold rotateAt
  split
  · rename_i h
    rcases h with rfl | rfl
    · simp
    · simp only [rotate, Int.ofNat_eq_natCast, Int.sub_emod_emod]
  · rfl

private theorem rotateAt_add (n : Nat) (s t : ℤ) (x : Entry) :
    rotateAt n (s+t) x = rotateAt n s (rotateAt n t x) := by
  by_cases h : n = 0 ∨ n = x.1 + x.2 + 1 <;> simp [rotateAt, h, rotate_add, rotate_size]

private theorem rotateAt_reverse (n : Nat) (s : ℤ) (x : Entry) :
    rotateAt n (-s) x.swap = (rotateAt n s x).swap := by
  simp only [rotateAt, rotate_reverse, Prod.fst_swap, Prod.snd_swap, Nat.add_comm x.2 x.1]
  split <;> rfl

private theorem reflect_ok (xs : List Unary) (x : Entry) :
    (reflect xs).foldr (action move) x = (xs.foldr (action move) x).swap := by
  cases xs with
  | nil => rfl
  | cons u us => cases u <;> rfl

private theorem shift_ok (n : Nat) (s : ℤ) (xs : List Unary) (x : Entry) :
    (shift n s xs).foldr (action move) x = rotateAt n s (xs.foldr (action move) x) := by
  rw [← rotateAt_mod n s]
  unfold shift
  dsimp only
  split
  · rename_i h
    simp [h, rotateAt, rotate_zero]
  · rfl

private theorem pushed (u : Unary) (xs : List Unary) (x : Entry) :
    (push u xs).foldr (action move) x = action move u (xs.foldr (action move) x) := by
  unfold push
  split
  · rw [shift_ok, reflect_ok, rotateAt_reverse]
    rfl
  · rw [reflect_ok]
    rfl
  · split
    · subst_vars
      rw [shift_ok, rotateAt_add]
      rfl
    · rw [shift_ok]
      rfl
  · rw [shift_ok]
    rfl
  · rfl

private theorem chained (a b : List Unary) (x : Entry) :
    (chain a b).foldr (action move) x = a.foldr (action move) (b.foldr (action move) x) := by
  unfold chain
  induction a with
  | nil => rfl
  | cons u us ih => rw [List.foldr_cons, pushed, ih, List.foldr_cons]

private theorem compose (p q : Projection) :
    index move (q.map (Axis.through p)) = index move q ∘ index move p := by
  funext x
  simp only [Function.comp_apply, index, List.map_map]
  apply List.map_congr_left
  intro a _
  rcases a with ⟨_ | i, via⟩
  · simp [Axis.through, coordinate, chained]
  · simp [Axis.through, coordinate, chained, List.getElem?_map]
    cases p[i]? <;> rfl

private def atKey (d : Domain fwd) (k : Key) :=
  seed k.1 (k.2.elim d (fun p => transport fwd (index move p) d))

private def total (d : Domain fwd) (f : Form) :=
  (f.map fun t => (t.2 : ℝ) * atKey move fwd seed d t.1).sum

private theorem collected (d : Domain fwd) (t : Piece) (f : Form) :
    total move fwd seed d (collect t f) = t.2 * atKey move fwd seed d t.1 + total move fwd seed d f := by
  induction f with
  | nil =>
    by_cases h : t.2 = 0 <;> simp [collect, h, total]
  | cons x xs ih =>
    rw [collect]
    split
    · rename_i h
      rw [h]
      split
      · rename_i hc
        have hc' : (t.2 : ℝ) + x.2 = 0 := by exact_mod_cast hc
        simp only [total, List.map_cons, List.sum_cons]
        rw [← add_assoc, ← add_mul, hc', zero_mul, zero_add]
      · simp only [total, List.map_cons, List.sum_cons, Rat.cast_add]
        ring
    · simp only [total, List.map_cons, List.sum_cons] at ih ⊢
      rw [ih]
      ring

private theorem pulled (d : Domain fwd) (e : Edge) (t : Piece) :
    atKey move fwd seed d (pull fwd e t).1 = atKey move fwd seed (transport fwd (index move e.axes) d) t.1 := by
  rcases t with ⟨⟨j, _ | p⟩, c⟩
  · rfl
  · cases fwd <;> simp [pull, atKey, Option.elim, compose, transport] <;> rfl

private theorem accumulated (d : Domain fwd) (e : Edge) (f g : Form) :
    total move fwd seed d (g.foldl (fun s t => collect (pull fwd e t) s) f) =
      total move fwd seed d f + e.slope * total move fwd seed (transport fwd (index move e.axes) d) g := by
  induction g generalizing f with
  | nil => simp [total]
  | cons t ts ih =>
    rw [List.foldl_cons, ih, collected, pulled]
    simp only [total, List.map_cons, List.sum_cons, pull, Rat.cast_mul]
    ring

private def Represents (a : State) (v : Array (Domain fwd → ℝ)) :=
  a.size = v.size ∧ ∀ (i : Nat) f, a[i]? = some f → v[i]? = some (fun d => total move fwd seed d f)

private theorem extends_total {a v} (h : Represents move fwd seed a v) (es : List Edge)
    (acc : Option Form) (g : Domain fwd → ℝ) (ha : ∀ f, acc = some f → g = fun d => total move fwd seed d f)
    (out : Form) (ho : es.foldl (extend fwd a) acc = some out) :
    es.foldl (send move fwd v) g = fun d => total move fwd seed d out := by
  induction es generalizing acc g with
  | nil => exact ha out ho
  | cons e es ih =>
    rw [List.foldl_cons] at ho ⊢
    refine ih _ _ (fun f hf => ?_) ho
    cases acc with
    | none => simp [extend] at hf
    | some u =>
      rw [ha u rfl]
      cases he : a[e.consumer]? with
      | none => simp [extend, he] at hf
      | some z =>
        by_cases ok : e.supported = true
        · simp only [extend, he, Option.bind_eq_bind, Option.bind, Option.pure_def, guard,
            ok, Bool.and_true] at hf
          split at hf <;> simp at hf
          subst f
          funext d
          rw [accumulated]
          simp [send, local_action e ok, local_index move e ok, h.2 _ _ he]
        · simp [extend, he, ok, guard] at hf

/-- Use the direct value of each node as the interpretation of its own symbol.
    This extra freedom is only used after an opaque or over-budget transition. -/
private theorem invariant (ns : List Node) (actual : Nat → Domain fwd → ℝ)
    (bind : ∀ i g, (evaluate move fwd seed ns)[i]? = some g → actual i = g) :
    Represents move fwd actual (sweep fwd ns) (evaluate move fwd seed ns) := by
  induction ns using List.reverseRecOn with
  | nil => simp [Represents, sweep, evaluate]
  | append_singleton ns n ih =>
    rw [show sweep fwd (ns ++ [n]) = (sweep fwd ns).push (step fwd (sweep fwd ns) n) by
      simp [sweep]]
    have eq : evaluate move fwd seed (ns ++ [n]) =
        (evaluate move fwd seed ns).push (read move fwd seed (evaluate move fwd seed ns) n) := by
      simp [evaluate]
    rw [eq] at bind ⊢
    have prev := ih (fun i g h => by
      apply bind
      rw [Array.getElem?_push]
      split
      · rename_i hi
        simp [hi] at h
      · exact h)
    refine ⟨by simp [prev.1], ?_⟩
    intro i f h
    rw [Array.getElem?_push] at h ⊢
    rw [← prev.1]
    split at h
    · rename_i hi
      rw [ite_eq_left hi]
      simp only [Option.some.injEq] at h
      subst f
      congr 1
      have fresh := bind i _ (by rw [Array.getElem?_push, ← prev.1, ite_eq_left hi])
      cases n with
      | none =>
        rw [step]
        simp [total, atKey, ← hi, fresh]
      | some es =>
        rw [step, Option.bind_some]
        cases hs : es.foldl (extend fwd (sweep fwd ns)) (some []) with
        | none => simp [total, atKey, ← hi, fresh]
        | some z => exact extends_total move fwd actual prev es (some []) 0 (by simp [total]; rfl) z hs
    · rename_i hi
      rw [ite_eq_right hi]
      exact prev.2 _ _ h

private theorem zeros_sound {ns : List Node} {i : Nat} (h : (zeros fwd ns)[i]? = some true) :
    (evaluate move fwd seed ns)[i]? = some 0 := by
  have zero : (sweep fwd ns)[i]? = some [] := by
    cases he : (sweep fwd ns)[i]? <;> simp [zeros, Array.getElem?_map, he] at h
    exact congrArg some h
  let actual := fun j : Nat => (evaluate move fwd seed ns)[j]?.getD 0
  have inv := invariant move fwd seed ns actual (fun j g hg => by simp [actual, hg])
  rw [inv.2 _ _ zero]
  rfl

/-- At every flagged tensor all consumer pullbacks sum to zero. -/
theorem cancelled_sound (boundary : Nat → Cotangent) {ns : List Node} {i : Nat}
    (h : (zeros false ns)[i]? = some true) : (evaluate move false boundary ns)[i]? = some 0 :=
  zeros_sound move false boundary h

/-- A forward zero holds at every output coordinate for all independent
    operand arrays. A common scalar source can in particular be set to one. -/
theorem value_sound (inputs : Nat → Variation) {ns : List Node} {i : Nat}
    (h : (zeros true ns)[i]? = some true) : (evaluate move true inputs ns)[i]? = some 0 :=
  zeros_sound move true inputs h

example : zeros true [none, some [⟨0, [0,1], [1,0], .copy⟩],
    some [⟨0, [0,1], [0,1], .add⟩, ⟨1, [0,1], [1,0], .sub 1⟩]] =
    #[false, false, true] := by decide +kernel

-- A split we cannot simplify still has a value. Both directions may
-- cancel two references to that value, but not one reference on its own.
example : [true, false].map (fun dir => zeros dir [none,
    some [⟨0, [0,1], [2], .radix 2 [(0,2), (1,4)]⟩],
    some [⟨1, [0,1], [0,1], .add⟩, ⟨1, [0,1], [0,1], .sub 1⟩]]) =
    [#[false, false, true], #[false, false, true]] := by decide +kernel

-- A two-axis antisymmetric cotangent survives at the sum, but not at the
-- copy constant along both axes. Both paths use the same boundary.
example : zeros false [none,
    some [⟨0, [0,1], [0,1], .add⟩, ⟨0, [0,1], [1,0], .sub 1⟩],
    some [⟨1, [0,1], [], .copy⟩]] = #[false, false, true] := by decide +kernel

/-- An extended entry: undefined, a hidden logit, or an ordinary real. -/
abbrev Entries := Coord → Option (Option ℝ)
def RealEntries (x : Entries) : Prop := ∀ a, ∃ v, x a = some (some v)
def Defined (x : Entries) : Prop := ∀ a, x a ≠ none

/-- Local primitive contracts, not assumed facts about whole paths. Parameters
    and graph inputs are real. Mask introduction may hide coordinates; a
    normalized row needs the scalar guard (including nonempty support). -/
structure Contract (s : Site) (x : Nat → Entries) (y : Entries) : Prop where
  plain : s.dataOK → s.safe → s.sentinel = false →
    (∀ j ∈ s.inputs, RealEntries (x j)) → RealEntries y
  hide : s.dataOK → s.masked → (∀ j ∈ s.inputs, RealEntries (x j)) → Defined y
  normalize : s.dataOK → s.row → s.safe → (∀ j ∈ s.inputs, Defined (x j)) → RealEntries y

/-- The bit for each site certifies that site's value, irrespective of errors in other cones. -/
theorem accepts_sound {ns : Array Site} (x : Nat → Entries)
    (step : ∀ i < ns.size, Contract ns[i]! x (x i)) {i : Nat}
    (ok : (accepts ns ns.size)[i]? = some true) :
    Defined (x i) ∧ (ns[i]!.masked = false ∨ ns[i]!.boundary → RealEntries (x i)) := by
  suffices ∀ n ≤ ns.size, (accepts ns n).size = n ∧ ∀ j, (accepts ns n)[j]? = some true →
      Defined (x j) ∧ (ns[j]!.masked = false ∨ ns[j]!.boundary → RealEntries (x j)) from
    (this _ le_rfl).2 i ok
  intro n
  induction n with
  | zero => simp [accepts]
  | succ n ih =>
    intro hn
    obtain ⟨size, ih⟩ := ih (Nat.le_of_succ_le hn)
    rw [show accepts ns (n+1) = (accepts ns n).push (ns[n]!.allowed ns (accepts ns n)) by
      simp [accepts, List.range_succ]]
    refine ⟨by simp [size], ?_⟩
    intro j h
    rw [Array.getElem?_push, size] at h
    split at h
    case isFalse => exact ih j h
    subst j
    simp only [Option.some.injEq, Site.allowed, List.all_eq_true, Bool.and_eq_true, Bool.or_eq_true,
      Bool.not_eq_true', decide_eq_true_eq] at h
    obtain ⟨⟨⟨clean, bound⟩, law⟩, links⟩ := h
    have inputs (no : ns[n]!.row = false) : ∀ j ∈ ns[n]!.inputs, RealEntries (x j) := by
      intro j hj
      obtain ⟨lt, read⟩ := links j hj
      exact (ih j lt).2 (.inl (read.resolve_left (by simp [no])))
    split at law
    · rename_i mask
      simp only [Bool.and_eq_true, Bool.not_eq_true'] at law
      exact ⟨(step n hn).hide clean mask (inputs law.2), by simp [mask] at bound; simp [mask, bound]⟩
    · simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true'] at law
      have real : RealEntries (x n) := by
        cases row : ns[n]!.row with
        | false => exact (step n hn).plain clean law.1 (by simpa [row] using law.2) (inputs row)
        | true =>
          apply (step n hn).normalize clean row law.1
          intro j hj
          have lt := (links j hj).1
          exact (ih j lt).1
      refine ⟨?_, fun _ => real⟩
      intro a
      obtain ⟨v, h⟩ := real a
      simp [h]

example : accepts #[⟨[], true, true, true, false, false, false⟩,
    ⟨[0], true, false, false, true, true, true⟩] 2 = #[true, true] := by decide +kernel
example : accepts #[⟨[], true, true, true, false, false, false⟩,
    ⟨[0], true, false, false, false, true, true⟩,
    ⟨[1], true, false, false, false, true, true⟩,
    ⟨[], true, false, false, false, true, true⟩] 4 = #[true, false, false, true] := by decide +kernel

end TensorEngine.Core.SignedReads
