/- Translate the Gaussian instead of the inner program. A block of outer cells shares
   one enclosure of exp(-δ²/2) ∫ g(z - δ, m + δ) φ(z) exp(zδ) dz as a polynomial in δ.
   The moving algebra checks that δ cancels in g. Soundness: Proofs/Core/Shift.lean. -/
import TensorEngine.Core.Nest
import TensorEngine.Core.Series

namespace TensorEngine.Core.Interval.Nest

namespace Series

def density (z : Series) : Series :=
  scale pdfC (exp (scale IJ.half.neg (mul z z)))

def tilt := exp [Ival.zero, Ival.zero, IJ.half.neg]

def line (m v : Ival) : Series → Line
  | [] => ⟨.zero, .zero⟩
  | a :: p =>
    let L := line m v p
    ⟨a.add (m.mul L.c), L.c.add (v.mul L.d)⟩

end Series

def segment (g : Inner) (box : List Ival) (M : Ival) (G : Nat) (a b : Int) : Option Series := do
  let W := grid G (b - a) (b - a)
  let z := [grid G a a, W]
  let A ← (← output (movingOps z M box) g.p g.k)
  let K ← A.stationary
  let f := Series.cut Series.degree (Series.mul K (Series.density z))
  return Series.scale W (Series.moments z 0 f Series.order)

def expansion (g : Inner) (bs : List (Rat × Rat)) (G : Nat) (start width : Int)
    (pts : List Int) : Check Series := do
  let c ← requireSome "no uniform bound" (g.uniform bs)
  let a :: ps := pts | throw "missing Gaussian grid"
  let b := ps.getLastD a
  if ¬(0 ≤ width ∧ width ≤ Ival.pow2 G ∧ max (-a) b * width ≤ 6 * Ival.pow2 (G + G)) then
    throw "translated block exceeds the series radius"
  let l ← requireSome "invalid left Gaussian cutoff or tail exponent" (gaussianTail G c (-a))
  let r ← requireSome "invalid translated Gaussian cutoff or tail exponent" (gaussianTail G c (b - width))
  let f := fun x y => requireSome "unsupported operation or uncancelled shift"
    (segment g (ratBox bs) (grid G start start) G x y)
  let S ← walk "translated Gaussian" f Series.plus [] a ps
  return Series.plus [⟨-(l + r), l + r⟩] (Series.mul Series.tilt S)

/-- On one whole block, integrate the outer program as a series in the unit coordinate. -/
def polynomial (q : Request) (G : Nat) (a b : Int) (Ps : List Series) : Option Ival := do
  let W := grid G (b - a) (b - a)
  let box := ratBox q.box
  let means := Ps.map (Series.horner [W])
  let X := [grid G a a, W]
  let ops := { movingOps X .zero box with
    var := Moving.fixed X
    param := fun i => Moving.fixed (nth [.zero] (means ++ box.map (fun x => [x])) i) }
  let A ← (← output ops q.outer q.k)
  return W.mul (Series.integral 0 (← A.stationary))

def shiftCell (q : Request) (G : Nat) (start : Int) (Ps : List Series) (a b : Int) : Check Ival :=
  let S := grid G start start
  let As := Ps.map (Series.line ((mid G a b).sub S) ((grid G a b).sub S))
  requireSome "no outer enclosure or slope" (window q G a b As)

abbrev Expansion := Inner → List (Rat × Rat) → Nat → Int → Int → List Int → Check Series

def shiftRule (expand : Expansion) (q : Request) (G : Nat) : Rule := fun start b => do
  let stop := b.stops.getLastD start
  let Ps ← q.ins.mapM fun g => expand g q.box G start (stop - start) b.pts
  return fun l r =>
    if l = start ∧ r = stop then
      match polynomial q G l r Ps with
      | some I => .ok I
      | none => shiftCell q G start Ps l r
    else shiftCell q G start Ps l r

def translatedWith (expand : Expansion) (q : Request) (G : Nat) : Int → List Block → Check Ival :=
  integrateWith q G G (shiftRule expand q G)

def translated := translatedWith expansion

end TensorEngine.Core.Interval.Nest
