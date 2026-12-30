/- The reverse affine program in Core/SignedReads, evaluated without summaries:
   for arbitrary boundary cotangents (in particular, dot products with the loss
   gradients), pair each with the reindexed perturbation and add. -/
import Mathlib.Basic.Real.Basic
import Mathlib.Data.List.Induction
import Mathlib.Tactic.Ring
import TensorEngine.Core.SignedReads

namespace TensorEngine.Core.SignedReads

abbrev Coord := List Nat
abbrev Variation := Coord → ℝ
abbrev Cotangent := Variation → ℝ

variable (move : Nat → Nat → Nat) (seed : Nat → Cotangent)

def coordinate (x : Coord) (a : Axis) : Nat :=
  a.via.foldl (fun u i => move i u) ((a.slot.bind (x[·]?)).getD 0)

def index (p : Projection) (x : Coord) : Coord := p.map (coordinate move x)

/-- A signed copy sends its consumer's cotangent back along its coordinate map.
    The scalar comes outside by linearity; repeated coordinates count with multiplicity. -/
def send (values : Array Cotangent) (g : Cotangent) (e : Edge) : Cotangent :=
  fun d => g d + e.slope * (values[e.consumer]?.getD 0) (d ∘ index move e.axes)

def read (values : Array Cotangent) : Node → Cotangent
  | none => seed values.size
  | some es => es.foldl (send move values) 0

def vjp (ns : List Node) : Array Cotangent :=
  ns.foldl (fun a n => a.push (read move seed a n)) #[]

private theorem compose (p q : Projection) :
    index move (q.map (Axis.through p)) = index move q ∘ index move p := by
  funext x
  simp only [Function.comp_apply, index, List.map_map]
  apply List.map_congr_left
  intro a _
  rcases a with ⟨_ | i, via⟩
  · rfl
  · simp [Axis.through, coordinate, List.foldl_append, List.getElem?_map]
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
          simp only [extend, he, Option.join, id, Option.bind_eq_bind, Option.bind, Option.pure_def, guard] at hf
          split at hf <;> simp at hf
          subst f
          funext d
          rw [accumulated]
          simp [send, h.2 _ _ he]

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
    some [⟨0, [⟨some 0, []⟩, ⟨some 1, []⟩], 1⟩, ⟨0, [⟨some 1, []⟩, ⟨some 0, []⟩], -1⟩],
    some [⟨1, [{}, {}], 1⟩]] = #[false, false, true] := by decide +kernel

end TensorEngine.Core.SignedReads
