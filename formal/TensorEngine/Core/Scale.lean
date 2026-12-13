/- The verified core's scales (Lean core only: compiled into the `tecore` shared library, `tensor_engine/core.py`).

   A scale is `exponents.Envelope`'s form: the max over groups of the min of each group's monomials (`Exp`), read on
   the rays of nonnegative axis growth rates. `max`, `min`, `add`, `neg`, `smul` and `sub` build the exact results. `le`
   decides the order exactly, every answer carrying a checked witness: a ray where it fails, or a Gordan certificate
   for each case the search refutes. The simplex proposing them (`propose`) is untrusted.
   Soundness: `Proofs/Core/Scale.lean`. -/
import TensorEngine.Rules.Exp

namespace TensorEngine.Core

open TensorEngine.Rules

/-- Max over groups of the min over each group's monomials. -/
abbrev Scale := List (List Exp)

/-- Axis growth rates, read as a vector (`Exp.get`). -/
abbrev Ray := Exp

namespace Scale

/-- Nonempty, every group nonempty: the forms `exponents` builds. -/
def wf (s : Scale) : Bool := !s.isEmpty && s.all (!·.isEmpty)

def axes (s : Scale) : List String := Exp.sortAxes (s.flatMap fun g => g.flatMap Exp.axes)

/-- `Mono.at` over the axes `L`. -/
def dotOn (L : List String) (w : Ray) (m : Exp) : Rat := (L.map fun a => m.get a * w.get a).sum

def minOn (L : List String) (w : Ray) : List Exp → Rat
  | [] => 0
  | [m] => dotOn L w m
  | m :: n :: g => Min.min (dotOn L w m) (minOn L w (n :: g))

/-- `Envelope.at` over the axes `L`. -/
def atOn (L : List String) (w : Ray) : Scale → Rat
  | [] => 0
  | [g] => minOn L w g
  | g :: h :: s => Max.max (minOn L w g) (atOn L w (h :: s))

/-- The exact max of two scales. -/
def max (f g : Scale) : Scale := f ++ g

/-- The exact sum: max_i min F_i + max_j min H_j = max_{i,j} min_{m ∈ F_i, h ∈ H_j} (m + h). -/
def add (f g : Scale) : Scale := f.flatMap fun F => g.map fun H => F.flatMap fun m => H.map (Exp.add m)

/-- The exact min: min(max_i min F_i, max_j min G_j) = max_{i,j} min(F_i ∪ G_j). -/
def min (f g : Scale) : Scale := f.flatMap fun F => g.map fun G => F ++ G

/-- -max_i min G_i = min_i max_j (-g_ij): each group's negated monomials as singleton groups, folded by `min`. -/
def neg : Scale → Scale
  | [] => []
  | [G] => G.map fun m => [Exp.neg m]
  | G :: H :: s => min (G.map fun m => [Exp.neg m]) (neg (H :: s))

/-- `k > 0` times a scale: every monomial scaled. -/
def scaleBy (k : Rat) (f : Scale) : Scale := f.map fun G => G.map (Exp.smul k)

/-- `k` times a scale (a negative `k` flips it through `neg`; zero is `[[Exp.one]]`). -/
def smul (k : Rat) (f : Scale) : Scale :=
  if k = 0 then [[Exp.one]] else if 0 < k then scaleBy k f else scaleBy (-k) (neg f)

/-- The exact difference. -/
def sub (f g : Scale) : Scale := add f (neg g)

/-- `Σ y_i rows_i`. -/
def combo (rows : List Exp) (y : List Rat) : Exp :=
  (rows.zip y).foldl (fun acc (r, k) => Exp.add acc (Exp.smul k r)) Exp.one

/-- A Gordan certificate that no ray is positive on every row: `y ≥ 0`, `y ≠ 0`, `Σ y_i rows_i ≤ 0`. -/
def certifies (rows : List Exp) (y : List Rat) : Bool :=
  y.length == rows.length && y.all (0 ≤ ·) && y.any (0 < ·) && (combo rows y).all fun p => p.2 ≤ 0

inductive Found where
  | ray (w : Ray)
  | cert (y : List Rat)

/-- Integer rows over the sorted axes, scaled by the common denominator. -/
private def intRows (rows : List Exp) (axes : List String) : Array (Array Int) :=
  let scale := rows.foldl (fun s r => r.foldl (fun s p => Nat.lcm s p.2.den) s) 1
  rows.toArray.map fun r => axes.toArray.map fun a => let p := r.get a; p.num * ((scale / p.den : Nat) : Int)

/-- The untrusted proposal (`exponents._positive_ray`, Bland's rule in fraction-free integers): a ray positive on
    every row or a certificate, `none` when the pivot budget runs out or the tableau gives neither. -/
def propose (rows : List Exp) (fuel : Nat := 100000) : Option Found := Id.run do
  if rows.isEmpty then return some (.ray [])
  if let some i := rows.findIdx? (·.isEmpty) then
    return some (.cert ((List.range rows.length).map fun k => if k = i then 1 else 0))
  let axes := Exp.sortAxes (rows.flatMap Exp.axes)
  let n := axes.length
  let m := rows.length
  let ints := intRows rows axes
  let shift : Int := Max.max 1 (1 - ints.foldl (fun lo row => row.foldl Min.min lo) (ints[0]![0]!))
  let mut table : Array (Array Int) := (Array.range n).map fun j =>
    (Array.range m).map (fun i => ints[i]![j]! + shift) ++ (Array.range n).map (fun k => if k = j then 1 else 0) ++ #[1]
  table := table.push (Array.replicate m (-1) ++ Array.replicate (n + 1) 0)
  let mut basis := (Array.range n).map (· + m)
  let mut divisor : Int := 1
  let mut optimal := false
  for _ in [0:fuel] do
    match (List.range (m + n)).find? fun j => table[n]![j]! < 0 with
    | none =>
      optimal := true
      break
    | some enter =>
      let mut leave : Option Nat := none
      let mut num : Int := 0
      let mut den : Int := 1
      for i in [0:n] do
        let a := table[i]![enter]!
        if a > 0 then
          let gap := table[i]![m + n]! * den - num * a
          let better := match leave with
            | none => true
            | some l => gap < 0 || (gap == 0 && basis[i]! < basis[l]!)
          if better then
            leave := some i
            num := table[i]![m + n]!
            den := a
      let some l := leave | return none
      let pivotRow := table[l]!
      let pivot := pivotRow[enter]!
      table := table.mapIdx fun i row =>
        if i == l then row else
          let factor := row[enter]!
          row.zipWith (fun x y => (x * pivot - factor * y) / divisor) pivotRow
      divisor := pivot
      basis := basis.set! l enter
  if !optimal then return none
  let duals := (List.range n).map fun j => table[n]![m + j]!
  let total := duals.foldl (· + ·) 0
  let w : Ray := (axes.zip duals).filterMap fun (a, x) => if x == 0 then none else some (a, mkRat x total.toNat)
  if total > 0 && rows.all fun r => 0 < dotOn axes w r then return some (.ray w)
  let y := (List.range m).map fun i =>
    match (List.range n).find? fun k => basis[k]! == i with
    | some k => ((table[k]![m + n]! : Int) : Rat)
    | none => 0
  return some (.cert y)

/-- `k` on each argument in turn, until one answers a ray or fails. -/
def firstSome {α : Type} (k : α → Except String (Option Ray)) : List α → Except String (Option Ray)
  | [] => .ok none
  | a :: as => match k a with
    | .ok none => firstSome k as
    | r => r

/-- A term above any member of F is never strictly below min F. -/
def searchOptions (F H : List Exp) := H.filter fun h => !F.any (Exp.le · h)

/-- A ray, if any, positive on `rows` and on `m - h` for every `m` of `F` and a choice of `h` in each group: where
    `min F` exceeds every group's min. `none` only with a checked certificate for every case. -/
def search (F : List Exp) : List (List Exp) → List Exp → Except String (Option Ray)
  | [], rows => match propose rows with
    | some (.ray w) => .ok (some w)
    | some (.cert y) => if certifies rows y then .ok none else .error "a certificate failed its check"
    | none => .error "the ray search found neither a ray nor a certificate"
  | H :: Hs, rows =>
    let pruned := match propose rows with
      | some (.cert y) => certifies rows y
      | _ => false
    if pruned then .ok none else
      firstSome (fun h => search F Hs (rows ++ F.map fun m => Exp.sub m h)) (searchOptions F H)

/-- A ray where `f > g` (`exponents.witness`), checked on the axes of both, or `none`, certified. -/
def violation (f g : Scale) : Except String (Option Ray) := do
  if !(f.wf && g.wf) then throw "a scale with no group or an empty group"
  let L := Exp.sortAxes (f.axes ++ g.axes)
  match ← firstSome (fun F => search F g []) f with
  | none => pure none
  | some w =>
    if w.all (0 ≤ ·.2) && atOn L w g < atOn L w f then pure (some w) else throw "a ray failed its check"

/-- `Envelope.le`: at most `g` on every ray. -/
def le (f g : Scale) : Except String Bool := (violation f g).map Option.isNone

end Scale

end TensorEngine.Core
