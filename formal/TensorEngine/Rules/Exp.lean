/- Exponent vectors: the Lean model of `tensor_engine/exponents.py`'s `Mono` (Lean core only, no Mathlib, so the
   `rulecheck` executable links without Mathlib's object code; `Rat` is core's, the same type as Mathlib's `ℚ`).

   An `Exp` is a list of (axis, exponent) pairs, sorted by axis with no zero exponent: the same canonical form as
   `Mono.powers` (Python sorts the axis names by code point, as `String`'s `<` does). So `=` on `Exp` (decidable,
   structural) is equality of monomials, and printing is deterministic. Every operation goes through
   `Exp.build`, which rebuilds the canonical form from a coordinate function, so the soundness proofs only
   need `get_build` (the coordinates of a built vector), never the list structure.

   The engine's scales are piecewise monomials (`exponents.Envelope`, max of mins over the rays of axis growth rates).
   On one axis (a ray, `Graph.along`) every scale is one monomial and `max` / `min` below are exact, so the model is
   compared with the engine ray by ray (`tests/test_rulecheck_differential.py`); on several axes they are componentwise,
   which bounds the engine's from above (`max`) on every ray. -/

namespace TensorEngine.Rules

/-- A monomial in the scaling axes: `[("depth", -1), ("width", 1/2)]` is width^(1/2) depth^(-1). -/
abbrev Exp := List (String × Rat)

namespace Exp

/-- The exponent of one axis (0 if absent): `Mono.get`. -/
def get (e : Exp) (a : String) : Rat :=
  match e.find? (fun p => p.1 == a) with
  | some p => p.2
  | none => 0

def axes (e : Exp) : List String := e.map (·.1)

/-- Insert into a sorted list (structural recursion, so the kernel evaluates it). -/
def insertSorted (a : String) : List String → List String
  | [] => [a]
  | b :: bs => if decide (b < a) then b :: insertSorted a bs else a :: b :: bs

/-- Insertion sort by `<` (structural recursion: `decide` / `rfl` evaluate exponent vectors in proofs). -/
def isort : List String → List String
  | [] => []
  | a :: as => insertSorted a (isort as)

/-- Sorted, duplicate-free axis list. -/
def sortAxes (axes : List String) : List String := isort axes.eraseDups

/-- The previous definition (merge sort, well-founded recursion, which the kernel does not unfold); equal to
    `sortAxes` (`Proofs/RuleCheck/Exp.lean`, `sortAxes_eq_merge`). -/
def sortAxesMerge (axes : List String) : List String :=
  (axes.eraseDups).mergeSort (fun a b => !decide (b < a))

/-- The canonical vector with coordinates `f` on `axes` (zero coordinates dropped). -/
def build (axes : List String) (f : String → Rat) : Exp :=
  (sortAxes axes).filterMap fun a => if f a == 0 then none else some (a, f a)

/-- Pointwise combination over the union of the axes: `Mono._combine`. -/
def combine (op : Rat → Rat → Rat) (e g : Exp) : Exp :=
  build (e.axes ++ g.axes) fun a => op (e.get a) (g.get a)

def one : Exp := []

def add (e g : Exp) : Exp := combine (· + ·) e g
def sub (e g : Exp) : Exp := combine (· - ·) e g
/-- Componentwise max: `exponents.mono_max` on one axis, an upper bound of it on several. -/
def max (e g : Exp) : Exp := combine (fun x y => if x ≤ y then y else x) e g
/-- Componentwise min: `exponents.mono_min` on one axis. -/
def min (e g : Exp) : Exp := combine (fun x y => if x ≤ y then x else y) e g
/-- `Mono.__mul__` by a rational. -/
def smul (k : Rat) (e : Exp) : Exp := build e.axes fun a => k * e.get a
def neg (e : Exp) : Exp := smul (-1) e

instance : Add Exp := ⟨add⟩
instance : Sub Exp := ⟨sub⟩

/-- `Mono.le`: componentwise `≤` (over the union of the axes; exact for monomials on the whole cone). -/
def le (e g : Exp) : Bool := (e.axes ++ g.axes).all fun a => decide (e.get a ≤ g.get a)

/-- `exponents.mono_max` of a list on one axis (componentwise on several), `none` if empty. -/
def maxList : List Exp → Option Exp
  | [] => none
  | e :: es => some (es.foldl max e)

/-- Canonical form of an arbitrary pair list (later pairs of a repeated axis win, as in `Mono.from_dict`). -/
def normalize (pairs : List (String × Rat)) : Exp :=
  build (pairs.map (·.1)) fun a => match pairs.reverse.find? (fun p => p.1 == a) with
    | some p => p.2
    | none => 0

def ratToString (q : Rat) : String := if q.den = 1 then toString q.num else s!"{q.num}/{q.den}"

/-- Printed form (protocol of `RuleCheckExe.lean`): `width:1/2,depth:-1`, and `1` for the empty monomial. -/
def toStr (e : Exp) : String :=
  if e.isEmpty then "1" else ",".intercalate (e.map fun (a, q) => s!"{a}:{ratToString q}")

end Exp

end TensorEngine.Rules
