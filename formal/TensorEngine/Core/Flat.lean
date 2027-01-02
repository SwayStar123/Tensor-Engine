/- Flat monomials: `exponents.Mono` over axes interned per request (ids in name order), as one `Array Int` of triples
   `axis, num, den`: no per-entry object, and every operation one linear pass. `wf` is the canonical form: ids strictly
   increasing, `0 < den`, `num ≠ 0`, `num / den` reduced. Lean core only (`Core/FlatNormal.lean` computes on them;
   soundness: `Proofs/Core/Flat.lean`). -/
namespace TensorEngine.Core.Flat

/-- A monomial: triples `axis, num, den`. -/
abbrev Mono := Array Int

namespace Mono

/-- The triples from triple `i` on are canonical, with ids above `last`. -/
def wfFrom (m : Mono) (last : Int) (i : Nat) : Bool :=
  if h : i + 2 < m.size then
    last < m[i] && m[i+1] != 0 && 0 < m[i+2] && Nat.gcd m[i+1].natAbs m[i+2].natAbs == 1 && wfFrom m m[i] (i + 3)
  else i == m.size
termination_by m.size - i

/-- Canonical: nonnegative ids strictly increasing, nonzero reduced fractions over positive denominators. -/
def wf (m : Mono) : Bool := wfFrom m (-1) 0

/-- `n₁ / d₁ + n₂ / d₂`, reduced (`0 < d₁`, `0 < d₂`). -/
@[inline] def addFrac (n₁ d₁ n₂ d₂ : Int) : Int × Int :=
  if d₁ == 1 && d₂ == 1 then (n₁ + n₂, 1) else
  let n := n₁ * d₂ + n₂ * d₁
  let d := d₁ * d₂
  let g : Int := Nat.gcd n.natAbs d.natAbs
  if g == 1 then (n, d) else (n / g, d / g)

/-- `out`, then the merge of `a` from triple `i` with `sign * b` from triple `j` (`exponents._combine`). -/
def mergeFrom (sign : Int) (a b : Mono) (i j : Nat) (out : Mono) : Mono :=
  if ha : i + 2 < a.size then
    if hb : j + 2 < b.size then
      if a[i] < b[j] then mergeFrom sign a b (i + 3) j (((out.push a[i]).push a[i+1]).push a[i+2])
      else if b[j] < a[i] then mergeFrom sign a b i (j + 3) (((out.push b[j]).push (sign * b[j+1])).push b[j+2])
      else
        let (n, d) := addFrac a[i+1] a[i+2] (sign * b[j+1]) b[j+2]
        mergeFrom sign a b (i + 3) (j + 3) (if n == 0 then out else ((out.push a[i]).push n).push d)
    else mergeFrom sign a b (i + 3) j (((out.push a[i]).push a[i+1]).push a[i+2])
  else if hb : j + 2 < b.size then
    mergeFrom sign a b i (j + 3) (((out.push b[j]).push (sign * b[j+1])).push b[j+2])
  else out
termination_by (a.size - i) + (b.size - j)

def add (a b : Mono) : Mono := mergeFrom 1 a b 0 0 (Array.emptyWithCapacity (a.size + b.size))

def sub (a b : Mono) : Mono := mergeFrom (-1) a b 0 0 (Array.emptyWithCapacity (a.size + b.size))

/-- `k * m` for an integer `k ≠ 0`, each fraction reduced. -/
def smulFrom (k : Int) (m : Mono) (i : Nat) (out : Mono) : Mono :=
  if h : i + 2 < m.size then
    let n := k * m[i+1]
    let g : Int := Nat.gcd n.natAbs m[i+2].natAbs
    smulFrom k m (i + 3) (((out.push m[i]).push (n / g)).push (m[i+2] / g))
  else out
termination_by m.size - i

def smul (k : Int) (m : Mono) : Mono := if k == 0 then #[] else smulFrom k m 0 (Array.emptyWithCapacity m.size)

/-- `Mono._powers_le` from triples `i`, `j`: every axis's exponent in `a` at most its exponent in `b` (absent: 0). -/
def leFrom (a b : Mono) (i j : Nat) : Bool :=
  if ha : i + 2 < a.size then
    if hb : j + 2 < b.size then
      if a[i] < b[j] then a[i+1] ≤ 0 && leFrom a b (i + 3) j
      else if b[j] < a[i] then 0 ≤ b[j+1] && leFrom a b i (j + 3)
      else a[i+1] * b[j+2] ≤ b[j+1] * a[i+2] && leFrom a b (i + 3) (j + 3)
    else a[i+1] ≤ 0 && leFrom a b (i + 3) j
  else if hb : j + 2 < b.size then 0 ≤ b[j+1] && leFrom a b i (j + 3)
  else true
termination_by (a.size - i) + (b.size - j)

def le (a b : Mono) : Bool := leFrom a b 0 0

/-- Python's order on `Mono._powers` (`exponents._sorted`): triples by id, then exponent; a prefix first. -/
def cmpFrom (a b : Mono) (i : Nat) : Ordering :=
  if ha : i + 2 < a.size then
    if hb : i + 2 < b.size then
      if a[i] < b[i] then .lt else if b[i] < a[i] then .gt else
      let x := a[i+1] * b[i+2]
      let y := b[i+1] * a[i+2]
      if x < y then .lt else if y < x then .gt else cmpFrom a b (i + 3)
    else .gt
  else if i + 2 < b.size then .lt else .eq
termination_by a.size - i

def cmp (a b : Mono) : Ordering := cmpFrom a b 0

/-- The exponent of axis `x` (0 if absent). -/
def getFrom (m : Mono) (x : Int) (i : Nat) : Rat :=
  if h : i + 2 < m.size then if m[i] == x then (m[i+1] : Rat) / (m[i+2] : Rat) else getFrom m x (i + 3)
  else 0
termination_by m.size - i

def get (m : Mono) (x : Int) : Rat := getFrom m x 0

/-- `Mono.at`: `Σ num / den * w axis` over the triples from `i` on, `w` read by `get`. -/
def dotFrom (w m : Mono) (i : Nat) : Rat :=
  if h : i + 2 < m.size then (m[i+1] : Rat) / (m[i+2] : Rat) * get w m[i] + dotFrom w m (i + 3) else 0
termination_by m.size - i

def dot (w m : Mono) : Rat := dotFrom w m 0

/-- Every exponent from triple `i` on is at most 0 (over a positive denominator). -/
def nonposFrom (m : Mono) (i : Nat) : Bool :=
  if h : i + 2 < m.size then m[i+1] ≤ 0 && 0 < m[i+2] && nonposFrom m (i + 3) else true
termination_by m.size - i

def nonpos (m : Mono) : Bool := nonposFrom m 0

/-- Every exponent from triple `i` on is at least 0 (over a positive denominator). -/
def nonnegFrom (m : Mono) (i : Nat) : Bool :=
  if h : i + 2 < m.size then 0 ≤ m[i+1] && 0 < m[i+2] && nonnegFrom m (i + 3) else true
termination_by m.size - i

def nonneg (m : Mono) : Bool := nonnegFrom m 0

/-- The axis ids, in order. -/
def axesFrom (m : Mono) (i : Nat) (out : Array Int) : Array Int :=
  if h : i + 2 < m.size then axesFrom m (i + 3) (out.push m[i]) else out
termination_by m.size - i

def axes (m : Mono) : Array Int := axesFrom m 0 #[]

/-- The canonical monomial of the given values on strictly increasing axes (zeros dropped). -/
def ofValues (xs : List (Int × Rat)) : Mono :=
  xs.foldl (init := #[]) fun out (x, q) => if q == 0 then out else ((out.push x).push q.num).push q.den

end Mono

/-! ## The cone decision (`exponents._positive_ray`) -/

/-- A ray (nonnegative exponents on the axes it lists) or a Gordan certificate (one weight per row). -/
inductive Found where
  | ray (w : Mono)
  | cert (y : Array Int)

/-- `Σ y_i rows_i`. -/
def combo (rows : List Mono) (y : List Int) : Mono :=
  (rows.zip y).foldl (fun acc (row, k) => Mono.add acc (Mono.smul k row)) #[]

/-- A Gordan certificate that no ray is positive on every row: `y ≥ 0`, `y ≠ 0`, `Σ y_i rows_i ≤ 0` entrywise. -/
def certifies (rows : List Mono) (y : List Int) : Bool :=
  y.length == rows.length && y.all (0 ≤ ·) && y.any (0 < ·) && Mono.nonpos (combo rows y)

/-- A nonnegative ray positive on every row. -/
def positiveOn (rows : List Mono) (w : Mono) : Bool := Mono.nonneg w && rows.all fun row => 0 < Mono.dot w row

/-- Sorted distinct axis ids of the rows. -/
def rowAxes (rows : List Mono) : Array Int :=
  let ids := rows.foldl (fun acc r => acc ++ Mono.axes r) #[]
  (ids.qsort (· < ·)).foldl (fun out x => if out.back? == some x then out else out.push x) #[]

/-- Bland's rule in fraction-free integers (`exponents._positive_ray`, the same tableau and pivots): a ray positive
    on every row or a certificate; `none` when the tableau gives neither or is unbounded. Untrusted: `positive`
    checks its answer. -/
def propose (rows : Array Mono) : Option Found := Id.run do
  let axes := rowAxes rows.toList
  let n := axes.size
  let m := rows.size
  let top := axes.foldl (fun t x => max t x.toNat) 0
  let column : Array Nat := axes.size.fold (init := Array.replicate (top + 1) 0) fun j _ col => col.set! axes[j]!.toNat j
  let scale : Nat := rows.foldl (fun s r => (List.range (r.size / 3)).foldl (fun s k => Nat.lcm s r[3 * k + 2]!.toNat) s) 1
  let ints : Array (Array Int) := rows.map fun r => Id.run do
    let mut row := Array.replicate n (0 : Int)
    for k in [0:r.size / 3] do
      row := row.set! (column[r[3 * k]!.toNat]!) (r[3 * k + 1]! * ((scale / r[3 * k + 2]!.toNat : Nat) : Int))
    return row
  let low := ints.foldl (fun lo row => row.foldl min lo) (ints[0]![0]!)
  let shift : Int := max 1 (1 - low)
  let mut table : Array (Array Int) := (Array.range n).map fun j =>
    (Array.range m).map (fun i => ints[i]![j]! + shift) ++ (Array.range n).map (fun k => if k = j then 1 else 0) ++ #[1]
  table := table.push (Array.replicate m (-1) ++ Array.replicate (n + 1) 0)
  let mut basis := (Array.range n).map (· + m)
  let mut divisor : Int := 1
  let mut optimal := false
  for _ in [0:100000] do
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
  if total > 0 && ints.all fun row => 0 < (List.range n).foldl (fun s j => s + row[j]! * duals[j]!) (0 : Int) then
    return some (.ray (Mono.ofValues ((axes.toList.zip duals).map fun (x, d) => (x, mkRat d total.toNat))))
  return some (.cert ((Array.range m).map fun i =>
    match (List.range n).find? fun k => basis[k]! == i with
    | some k => table[k]![m + n]!
    | none => 0))

/-- `exponents._positive_ray`, checked: a ray positive on every row, `none` with a checked certificate (or a zero
    row), an error where the simplex gives neither or an answer fails its check. -/
def positive (rows : List Mono) : Except String (Option Mono) :=
  if rows.any (·.isEmpty) then .ok none
  else if rows.isEmpty then .ok (some #[])
  else match propose rows.toArray with
    | some (.ray w) => if positiveOn rows w then .ok (some w) else .error "a ray failed its check"
    | some (.cert y) => if certifies rows y.toList then .ok none else .error "a certificate failed its check"
    | none => .error "the ray search found neither a ray nor a certificate"

end TensorEngine.Core.Flat
