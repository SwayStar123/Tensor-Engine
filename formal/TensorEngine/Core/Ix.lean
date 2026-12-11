/- AX's seven index instructions: each data-movement op is one, mapping an output coordinate to the input coordinate it
   reads (or a fill), with its output extents as `Ext` expressions of its operands'. Index maps and extent theorems:
   `Proofs/Core/Ix.lean`. -/
import TensorEngine.Core.Ext

namespace TensorEngine.Core.Ix

open TensorEngine.Core.Ext

/-- Windows along one axis of extent `v`, over the frame `v` padded by `lo` before and `hi` after (a negative pad crops:
    a slice from `start` pads `-start`): window `o`, tap `t < kernel` reads `stride·o + dilation·t - lo`, a fill outside
    `[0, v)`. A window is an output iff it fits the frame. -/
structure Window where
  lo : Ext
  hi : Ext
  stride : Nat
  dilation : Nat
  kernel : Nat
  deriving Repr, Inhabited, DecidableEq

def Window.wf (w : Window) : Bool := w.stride > 0 && w.dilation > 0 && w.kernel > 0

/-- The window count `max(⌊(v + lo + hi - dilation·(kernel - 1) - 1) / stride⌋ + 1, 0)`: never negative. -/
def Window.ext (w : Window) (v : Ext) : Ext :=
  .max (.add (.fdiv (Ext.sub (.add (.add v w.lo) w.hi) (.lit (w.dilation * (w.kernel - 1) + 1 : Nat))) w.stride) (.lit 1))
    (.lit 0)

/-- `perm π`: output axis `i` is input axis `π[i]`. `bc a e`: a new axis `a` of extent `e`, every coordinate reading
    the same input. `drop a`: axis `a`, of extent 1, removed. `radix outs`: a row-major reshape to `outs` (equal
    products, certified per build). `aff a w`: axis `a` becomes `[windows, taps]`. `mod a n s`: axis `a` gets extent
    `n`, coordinate `c` reading `(c - s) mod v` (roll: `n = v`; tile: `n = r·v`). `cat a`: the operands joined along
    `a`, equal elsewhere. `gat a n`: axis `a` gets extent `n`, coordinate `c` reading `ids[c]`. -/
inductive Ix where
  | perm (π : List Nat)
  | bc (a : Nat) (e : Ext)
  | drop (a : Nat)
  | radix (outs : List Ext)
  | aff (a : Nat) (w : Window)
  | mod (a : Nat) (n : Ext) (shift : Int)
  | cat (a : Nat)
  | gat (a : Nat) (n : Ext)
  deriving Repr, Inhabited, DecidableEq

def isPerm (π : List Nat) (r : Nat) : Bool := π.length == r && (List.range r).all π.contains

/-- The output extents from the operands' (one operand except for `cat`); `none` where the instruction does not apply. -/
def Ix.outExts : Ix → List (List Ext) → Option (List Ext)
  | .perm π, [xs] => if isPerm π xs.length then some (π.map fun i => xs.getD i (.lit 1)) else none
  | .bc a e, [xs] => if a ≤ xs.length then some (xs.insertIdx a e) else none
  | .drop a, [xs] => if xs[a]? == some (.lit 1) then some (xs.eraseIdx a) else none
  | .radix outs, [_] => some outs
  | .aff a w, [xs] => match xs[a]? with
    | some v => if w.wf then some (xs.take a ++ [w.ext v, .lit w.kernel] ++ xs.drop (a + 1)) else none
    | none => none
  | .mod a n _, [xs] | .gat a n, [xs] => if a < xs.length then some (xs.set a n) else none
  | .cat a, x :: xs =>
    if a < x.length && (x :: xs).all fun y => y.length == x.length && (y.set a (.lit 0)) == (x.set a (.lit 0)) then
      some (x.set a (Ext.sum ((x :: xs).map fun y => y.getD a (.lit 0))))
    else none
  | _, _ => none

/-- The extents at a build: each extent's value at `ρ`. -/
def dom (ρ : String → Int) (es : List Ext) : List Nat := es.map fun e => (e.eval ρ).toNat

/-- Row-major flat index of a coordinate in a box of extents, and its inverse. -/
def flatten : List Nat → List Nat → Nat
  | _ :: es, c :: cs => c * es.prod + flatten es cs
  | _, _ => 0

def unflatten : List Nat → Nat → List Nat
  | [], _ => []
  | _ :: es, n => n / es.prod :: unflatten es (n % es.prod)

/-- Which operand and which coordinate along it the position `k` of a concatenated axis falls in, from the operands'
    extents along it. -/
def catPick : List Nat → Nat → Option (Nat × Nat)
  | [], _ => none
  | n :: ns, k => if k < n then some (0, k) else (catPick ns (k - n)).map fun (i, j) => (i + 1, j)

/-- What output coordinate `c` reads at a build: `(operand, input coordinate)`, `none` for a fill. `ins` are the
    operands' extents, `ids` the index tensor of a `gat`. -/
def Ix.eval (ρ : String → Int) (ids : List Nat) : Ix → List (List Nat) → List Nat → Option (Nat × List Nat)
  | .perm π, _, c => some (0, (List.range π.length).map fun j => c.getD (π.idxOf j) 0)
  | .bc a _, _, c => some (0, c.eraseIdx a)
  | .drop a, _, c => some (0, c.insertIdx a 0)
  | .radix outs, [xs], c => some (0, unflatten xs (flatten (dom ρ outs) c))
  | .aff a w, [xs], c =>
    let p : Int := w.stride * c.getD a 0 + w.dilation * c.getD (a + 1) 0 - w.lo.eval ρ
    if 0 ≤ p ∧ p < xs.getD a 0 then some (0, c.take a ++ p.toNat :: c.drop (a + 2)) else none
  | .mod a _ s, [xs], c =>
    some (0, c.set a ((((c.getD a 0 : Nat) : Int) - s) % (xs.getD a 0 : Nat)).toNat)
  | .cat a, ins, c => (catPick (ins.map (·.getD a 0)) (c.getD a 0)).map fun (i, j) => (i, c.set a j)
  | .gat a _, _, c => some (0, c.set a (ids.getD (c.getD a 0) 0))
  | _, _, _ => none

end TensorEngine.Core.Ix
