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

variable (move : Nat → Entry → Entry) (seed : Nat → Cotangent)

def rotate (s : Int) (x : Entry) : Entry :=
  let n := x.1 + x.2 + 1
  let i := ((Int.ofNat x.1 - s) % Int.ofNat n).toNat
  (i, n - 1 - i)

def action : Unary → Entry → Entry
  | .reverse => Prod.swap
  | .roll s => rotate s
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
        | .roll s => rotate s y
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

/-- A signed copy sends its consumer's cotangent back along its coordinate map.
    The scalar comes outside by linearity; repeated coordinates count with multiplicity. -/
def send (values : Array Cotangent) (g : Cotangent) (e : Edge) : Cotangent :=
  fun d => g d + applyRule e ((values[e.consumer]?.getD 0) (d ∘ sample move e))

def read (values : Array Cotangent) : Node → Cotangent
  | none => seed values.size
  | some es => es.foldl (send move values) 0

def vjp (ns : List Node) : Array Cotangent :=
  ns.foldl (fun a n => a.push (read move seed a n)) #[]

private theorem chained (a b : List Unary) (x : Entry) :
    (chain a b).foldr (action move) x = a.foldr (action move) (b.foldr (action move) x) := by
  unfold chain
  split
  · simp [action]
  · rw [List.foldr_append]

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

private def atKey (d : Variation) (k : Key) :=
  seed k.1 (d ∘ k.2.elim id (index move))

private def total (d : Variation) (f : Form) :=
  (f.map fun t => (t.2 : ℝ) * atKey move seed d t.1).sum

private theorem collected (d : Variation) (t : Piece) (f : Form) :
    total move seed d (collect t f) = t.2 * atKey move seed d t.1 + total move seed d f := by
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

private theorem pulled (d : Variation) (e : Edge) (t : Piece) :
    atKey move seed d (pull e t).1 = atKey move seed (d ∘ index move e.axes) t.1 := by
  rcases t with ⟨⟨j, _ | p⟩, c⟩
  · rfl
  · simp [pull, atKey, compose, Function.comp_assoc]

private theorem accumulated (d : Variation) (e : Edge) (f g : Form) :
    total move seed d (g.foldl (fun s t => collect (pull e t) s) f) =
      total move seed d f + e.slope * total move seed (d ∘ index move e.axes) g := by
  induction g generalizing f with
  | nil => simp [total]
  | cons t ts ih =>
    rw [List.foldl_cons, ih, collected, pulled]
    simp only [total, List.map_cons, List.sum_cons, pull, Rat.cast_mul]
    ring

private def Represents (a : State) (v : Array Cotangent) :=
  a.size = v.size ∧ ∀ (i : Nat) f, a[i]? = some (some f) → v[i]? = some (fun d => total move seed d f)

private theorem extends_total {a v} (h : Represents move seed a v) (es : List Edge)
    (acc : Option Form) (g : Cotangent) (ha : ∀ f, acc = some f → g = fun d => total move seed d f)
    (out : Form) (ho : es.foldl (extend a) acc = some out) :
    es.foldl (send move v) g = fun d => total move seed d out := by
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
      | some o =>
        cases o with
        | none => simp [extend, he] at hf
        | some z =>
          by_cases ok : e.supported = true
          · simp only [extend, he, Option.join, id, Option.bind_eq_bind, Option.bind, Option.pure_def, guard,
              ok, Bool.and_true] at hf
            split at hf <;> simp at hf
            subst f
            funext d
            rw [accumulated]
            simp [send, local_action e ok, local_index move e ok, h.2 _ _ he]
          · simp [extend, he, ok, guard] at hf

private theorem invariant (ns : List Node) :
    Represents move seed (sweep ns) (vjp move seed ns) := by
  induction ns using List.reverseRecOn with
  | nil => simp [Represents, sweep, vjp]
  | append_singleton ns n ih =>
    simp only [sweep, vjp, List.foldl_append, List.foldl_cons, List.foldl_nil] at *
    refine ⟨by simp [ih.1], ?_⟩
    intro i f h
    rw [Array.getElem?_push] at h ⊢
    rw [← ih.1]
    split at h
    · rename_i hi
      rw [ite_eq_left hi]
      simp only [Option.some.injEq] at h
      congr 1
      cases n with
      | none =>
        rw [step, Option.some.injEq] at h
        subst f
        funext d
        rw [read, ih.1]
        simp [total, atKey]
      | some es => exact extends_total move seed ih es (some []) 0 (by simp [total]; rfl) f h
    · rename_i hi
      rw [ite_eq_right hi]
      exact ih.2 _ _ h

/-- At every flagged tensor, the actual sum of all consumer pullbacks annihilates
    every perturbation. No independence, noncancellation or width limit. -/
theorem cancelled_sound {ns : List Node} {i : Nat} (h : (cancelled ns)[i]? = some true) :
    (vjp move seed ns)[i]? = some 0 := by
  have zero : (sweep ns)[i]? = some (some []) := by
    cases he : (sweep ns)[i]? <;> simp [cancelled, Array.getElem?_map, he] at h
    exact congrArg some h
  rw [(invariant move seed ns).2 _ _ zero]
  rfl

-- A two-axis antisymmetric cotangent survives at the sum, but not at the
-- copy constant along both axes. Both paths use the same boundary.
example : cancelled [none,
    some [⟨0, [0,1], [0,1], .add⟩, ⟨0, [0,1], [1,0], .sub 1⟩],
    some [⟨1, [0,1], [], .copy⟩]] = #[false, false, true] := by decide +kernel

end TensorEngine.Core.SignedReads
