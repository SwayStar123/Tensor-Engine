/- Nested quadrature. A Gaussian program reads x = Z and parameters (ratio · v) :: θ.
   The outer program reads x = v and parameters (inner means) ++ θ.
   Soundness: Proofs/Core/Nest.lean. -/
import TensorEngine.Core.Envelope
import TensorEngine.Core.Gauss

namespace TensorEngine.Core.Interval.Nest

structure Inner where
  p : List Instr
  k : Nat
  uniformSlope : Rat
  left : Rat
  right : Rat
  /-- The program's first parameter is `ratio` times the outer variable. -/
  ratio : Rat

structure Request where
  box : List (Rat × Rat)
  ins : List Inner
  outer : List Instr
  k : Nat
  left : Rat
  right : Rat

def vBound : Bound := .affine { c := 0, v := 1 }
def zBound : Bound := .affine { c := 0, z := 1 }

def boxes (bs : List (Rat × Rat)) : List Bound :=
  bs.map fun (l, h) => { lo := some { c := l }, hi := some { c := h } }

/-- The program's bound with its first parameter `k` times the outer variable. -/
def Inner.check (g : Inner) (bs : List (Rat × Rat)) (k t : Rat) (r : Bool) : Option Bound :=
  output (bounds t r (nth {} (.affine { c := 0, v := k } :: boxes bs)) zBound) g.p g.k

def Inner.uniform (g : Inner) (bs : List (Rat × Rat)) : Option Rat := do
  let a ← (← g.check bs 1 g.uniformSlope false).cap
  guard (a.z = 0 ∧ a.v = 0)
  return a.c

/-- Refuse an enormous positive exponent before constructing the tail integer. -/
def maxTailExponent : Rat := 4096

/-- Combine exponents before rounding; a large uniform bound need not cost tail precision. -/
def gaussianTail (G : Nat) (c : Rat) (n : Int) : Option Int :=
  if 0 ≤ n then
    let x := c - ((n : Rat) / 2 ^ G)^2 / 2
    if x ≤ maxTailExponent then some (Ival.exp (Ival.ofRat x x)).hi else none
  else none

def Inner.tail (g : Inner) (bs : List (Rat × Rat)) (r : Bool) : Option Bound :=
  (g.check bs g.ratio (if r then g.right else g.left) r).map Bound.avg

/-- The absolute integral on one half-line, from a global exponential majorant. -/
def tail (q : Request) (r : Bool) (x : Rat) : Option Ival := do
  let gs ← q.ins.mapM (·.tail q.box r)
  let o := bounds (if r then q.right else q.left) r (nth {} (gs ++ boxes q.box)) vBound
  let a ← (← output o q.outer q.k).cap
  let rate := if r then -a.v else a.v
  guard (0 < rate)
  let e := a.c + a.v * x
  guard (e ≤ maxTailExponent)
  let u := ((Ival.exp (Ival.ofRat e e)).mul (Ival.ofRat rate⁻¹ rate⁻¹)).hi
  return ⟨-u, u⟩

/-- One z grid shared by all the outer cells ending at stops. -/
structure Block where
  pts : List Int
  stops : List Int

abbrev Check := Except String
abbrev Cell := Int → Int → Check Ival
abbrev Rule := Int → Block → Check Cell

def requireSome {α : Type} (msg : String) : Option α → Check α
  | none => .error msg
  | some a => .ok a

/-- Accumulate a partition, adding context only on a refusal. -/
def walk {α : Type} (axis : String) (f : Int → Int → Check α) (add : α → α → α) :
    α → Int → List Int → Check α
  | acc, _, [] => .ok acc
  | acc, a, b :: ps =>
    if a < b then
      match f a b with
      | .ok L => walk axis f add (add acc L) b ps
      | .error msg => .error s!"{axis} [{a}, {b}]: {msg}"
    else .error s!"{axis} points are not strictly increasing: {a}, {b}"

def lastStop : Int → List Block → Int
  | a, [] => a
  | a, b :: ps => lastStop (b.stops.getLastD a) ps

def blocks (rule : Rule) : Ival → Int → List Block → Check Ival
  | acc, _, [] => .ok acc
  | acc, a, b :: ps => do
    let f ← rule a b
    let C ← walk "outer" f Ival.add acc a b.stops
    blocks rule C (b.stops.getLastD a) ps

/-- Sum of stops × z-points × inner programs, counting an absent dimension as one. -/
def work (q : Request) (ps : List Block) : Nat :=
  max 1 q.ins.length * ps.foldl (fun cost p => cost + p.stops.length * max 1 p.pts.length) 0

def workLimit : Nat := 2 ^ 24

def integrateWith (q : Request) (G Z : Nat) (rule : Rule) (a : Int) (ps : List Block) : Check Ival := do
  let b := lastStop a ps
  if P ≤ G ∨ P ≤ Z then throw s!"grid exponents must be below {P}"
  if ¬(a < 0 ∧ 0 < b) then throw "outer points must straddle zero"
  if ps.any (·.stops.isEmpty) then throw "empty outer block"
  if workLimit < work q ps then throw s!"nested grid work exceeds {workLimit}"
  if !q.ins.all (fun g => (g.uniform q.box).isSome) then
    throw "inner program lacks a certified domain or uniform bound"
  let l ← requireSome "no certified domain or representable left tail bound" (tail q false ((a : Rat) / 2 ^ G))
  let u ← requireSome "no certified domain or representable right tail bound" (tail q true ((b : Rat) / 2 ^ G))
  let C ← blocks rule Ival.zero a ps
  return (l.add C).add u

def grid (G : Nat) (a b : Int) : Ival :=
  ⟨a * Ival.pow2 (P - G), b * Ival.pow2 (P - G)⟩

def mid (G : Nat) (a b : Int) : Ival :=
  let m := (a + b) * Ival.pow2 (P - G - 1)
  ⟨m, m⟩

/-- A family of lines c + d·(v-m), one through each value to be enclosed. -/
structure Line where
  c : Ival
  d : Ival

def Line.jet (A : Line) (H : Ival) : IJ := ⟨A.c.add (A.d.mul H), A.d, Ival.zero⟩

def jets (X : IJ) (ps : List IJ) : Ops IJ :=
  { jetIOps [] X.v with var := X, param := nth (IJ.const Ival.zero) ps }

def variableJet (V : Ival) : IJ := ⟨V, Ival.one, Ival.zero⟩

/-- Where derivative propagation loses precision (e.g. a saturated exponential),
    enclose the whole cell as a constant instead. -/
def piece (g : Inner) (box : List Ival) (V M : Ival) (G : Nat) (a b : Int) : Option Line := do
  let Z := grid G a b
  let D ← output (jets (.const Z) (variableJet V :: box.map IJ.const)) g.p g.k
  if (D.v.hi - D.v.lo) * Ival.pow2 (P + 1) < D.d1.mag * (V.hi - V.lo) then
    let [C] ← cellInt G (V :: box) g.p [g.k] a b | none
    return ⟨C, Ival.zero⟩
  else
    let [C] ← cellInt G (M :: box) g.p [g.k] a b | none
    let B ← output (ivalOps [pdfC] Z) pdf 6
    return ⟨C, flatOf G (b - a) (D.d1.mul B)⟩

def Line.add (A B : Line) : Line := ⟨A.c.add B.c, A.d.add B.d⟩

def inner (g : Inner) (bs : List (Rat × Rat)) (V M : Ival) (G : Nat) (pts : List Int) : Check Line := do
  let n ← requireSome "no uniform bound" (g.uniform bs)
  let a :: rest := pts | throw "missing Gaussian grid"
  let l ← requireSome "invalid left Gaussian cutoff or tail exponent" (gaussianTail G n (-a))
  let u ← requireSome "invalid right Gaussian cutoff or tail exponent" (gaussianTail G n (rest.getLastD a))
  let t := l + u
  let f := fun x y => requireSome "no Gaussian enclosure or slope" (piece g (ratBox bs) V M G x y)
  walk "Gaussian" f Line.add ⟨⟨-t, t⟩, Ival.zero⟩ a rest

/-- Subtract a constant slope (its linear term integrates to zero), then integrate the residual. -/
def centered (C D H : Ival) : Ival :=
  let m := (D.lo + D.hi) >>> 1
  C.add ((D.sub ⟨m, m⟩).mul H)

def window (q : Request) (G : Nat) (a b : Int) (As : List Line) : Option Ival := do
  let V := grid G a b
  let M := mid G a b
  let H := V.sub M
  let box := ratBox q.box
  let C ← output (ivalOps (As.map Line.c ++ box) M) q.outer q.k
  let D ← output (jets (variableJet V) (As.map (·.jet H) ++ box.map IJ.const)) q.outer q.k
  return flatOf G (b - a) (centered C D.d1 H)

def cell (q : Request) (G Z : Nat) (pts : List Int) (a b : Int) : Check Ival := do
  let As ← q.ins.mapM fun g =>
    if g.ratio = 1 then inner g q.box (grid G a b) (mid G a b) Z pts
    else throw "a ratio other than 1 needs nest-shift"
  requireSome "no outer enclosure or slope" (window q G a b As)

def integrate (q : Request) (G Z : Nat) : Int → List Block → Check Ival :=
  integrateWith q G Z (fun _ p => .ok (cell q G Z p.pts))

end TensorEngine.Core.Interval.Nest
