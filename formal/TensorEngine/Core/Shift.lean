/- Translate the Gaussian instead of the inner program. A block of outer cells shares
   one enclosure of exp(-δ²/2) ∫ g(z - δ, m + δ) φ(z) exp(zδ) dz as a polynomial in δ.
   The moving algebra checks that δ cancels in g. -/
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

/-- Accumulate a partition, refusing empty or reversed cells. -/
def walk {α : Type} (f : Int → Int → Option α) (add : α → α → α) :
    α → Int → List Int → Option α
  | acc, _, [] => some acc
  | acc, a, b :: ps => do
    guard (a < b)
    let L ← f a b
    walk f add (add acc L) b ps

structure Block where
  pts : List Int
  stops : List Int

def expansion (g : Inner) (bs : List (Rat × Rat)) (G : Nat) (start width : Int)
    (pts : List Int) : Option Series := do
  let c ← g.uniform bs
  let a :: ps ← some pts | none
  let b := ps.getLastD a
  guard (0 ≤ width ∧ width ≤ Ival.pow2 G ∧ max (-a) b * width ≤ 6 * Ival.pow2 (G + G))
  let l ← gaussianTail G c (-a)
  let r ← gaussianTail G c (b - width)
  let P ← walk (segment g (ratBox bs) (grid G start start) G) Series.plus [] a ps
  return Series.plus [⟨-(l + r), l + r⟩] (Series.mul Series.tilt P)

def shiftCell (q : Request) (G : Nat) (start : Int) (Ps : List Series) (a b : Int) : Option Ival :=
  let S := grid G start start
  let As := Ps.map (Series.line ((mid G a b).sub S) ((grid G a b).sub S))
  window q G a b As

def blocks (q : Request) (G : Nat) : Ival → Int → List Block → Option (Ival × Int)
  | acc, a, [] => some (acc, a)
  | acc, a, b :: ps => do
    let stop := b.stops.getLastD a
    let Ps ← q.ins.mapM fun g => expansion g q.box G a (stop - a) b.pts
    let C ← walk (shiftCell q G a Ps) Ival.add acc a b.stops
    blocks q G C stop ps

def translated (q : Request) (G : Nat) (a : Int) (ps : List Block) : Option Ival := do
  guard (G < P ∧ q.ins.all (fun g => (g.uniform q.box).isSome))
  let (C, b) ← blocks q G Ival.zero a ps
  let l ← tail q false ((a : Rat) / 2 ^ G)
  let u ← tail q true ((b : Rat) / 2 ^ G)
  return (l.add C).add u

end TensorEngine.Core.Interval.Nest
