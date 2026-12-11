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
  lo : Int
  hi : Int
  stride : Nat
  dilation : Nat
  kernel : Nat
  deriving Repr, Inhabited, DecidableEq

def Window.wf (w : Window) : Bool := w.stride > 0 && w.dilation > 0 && w.kernel > 0

/-- The window count `⌊(v + lo + hi - dilation·(kernel - 1) - 1) / stride⌋ + 1`. -/
def Window.ext (w : Window) (v : Ext) : Ext :=
  .add (.fdiv (Ext.sub (.add v (.lit (w.lo + w.hi))) (.lit (w.dilation * (w.kernel - 1) + 1 : Nat))) w.stride) (.lit 1)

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

end TensorEngine.Core.Ix
