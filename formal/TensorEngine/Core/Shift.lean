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

def shiftCell (q : Request) (G : Nat) (start : Int) (Ps : List Series) (a b : Int) : Check Ival :=
  let S := grid G start start
  let As := Ps.map (Series.line ((mid G a b).sub S) ((grid G a b).sub S))
  requireSome "no outer enclosure or slope" (window q G a b As)

def shiftRule (q : Request) (G : Nat) : Rule := fun start b => do
  let width := b.stops.getLastD start - start
  let Ps ← q.ins.mapM fun g => expansion g q.box G start width b.pts
  return shiftCell q G start Ps

def translated (q : Request) (G : Nat) : Int → List Block → Check Ival :=
  integrateWith q G G (shiftRule q G)

end TensorEngine.Core.Interval.Nest
