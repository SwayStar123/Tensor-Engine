/- Nested quadrature. A Gaussian program reads x = Z and parameters v :: θ.
   The outer program reads x = v and parameters (inner means) ++ θ.
   Soundness: Proofs/Core/Gauss.lean. -/
import TensorEngine.Core.Envelope
import TensorEngine.Core.Gauss

namespace TensorEngine.Core.Interval.Nest

structure Inner where
  p : List Instr
  k : Nat
  uniformSlope : Rat
  left : Rat
  right : Rat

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

def Inner.check (g : Inner) (bs : List (Rat × Rat)) (t : Rat) (r : Bool) : Option Bound :=
  output (bounds t r (nth {} (vBound :: boxes bs)) zBound) g.p g.k

def Inner.uniform (g : Inner) (bs : List (Rat × Rat)) : Option Rat := do
  let a ← (← g.check bs g.uniformSlope false).cap
  guard (a.z = 0 ∧ a.v = 0)
  return a.c

/-- Combine exponents before rounding; a large uniform bound need not cost tail precision. -/
def gaussianTail (G : Nat) (c : Rat) (n : Int) : Option Int :=
  if 0 ≤ n then
    let x := c - ((n : Rat) / 2 ^ G)^2 / 2
    some (Ival.exp (Ival.ofRat x x)).hi
  else none

def Inner.tail (g : Inner) (bs : List (Rat × Rat)) (r : Bool) : Option Bound :=
  (g.check bs (if r then g.right else g.left) r).map Bound.avg

/-- The absolute integral on one half-line, from a global exponential majorant. -/
def tail (q : Request) (r : Bool) (x : Rat) : Option Ival := do
  let gs ← q.ins.mapM (·.tail q.box r)
  let o := bounds (if r then q.right else q.left) r (nth {} (gs ++ boxes q.box)) vBound
  let a ← (← output o q.outer q.k).cap
  let rate := if r then -a.v else a.v
  guard (0 < rate)
  let e := a.c + a.v * x
  let u := ((Ival.exp (Ival.ofRat e e)).mul (Ival.ofRat rate⁻¹ rate⁻¹)).hi
  return ⟨-u, u⟩

/-- One grid of z points per outer cell. -/
structure Panel where
  stop : Int
  pts : List Int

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

/-- Midpoint-in-v Gaussian quadrature, plus the v-slope integrated with flat cells in z. -/
def innerCells (g : Inner) (box : List Ival) (V M : Ival) (G : Nat) :
    Line → Int → List Int → Option Line
  | acc, _, [] => some acc
  | acc, a, b :: pts => do
    guard (a < b)
    let L ← piece g box V M G a b
    innerCells g box V M G ⟨acc.c.add L.c, acc.d.add L.d⟩ b pts

def inner (g : Inner) (bs : List (Rat × Rat)) (V M : Ival) (G : Nat) (pts : List Int) : Option Line := do
  let n ← g.uniform bs
  let a :: rest ← some pts | none
  let l ← gaussianTail G n (-a)
  let u ← gaussianTail G n (rest.getLastD a)
  let t : Int := l + u
  innerCells g (ratBox bs) V M G ⟨⟨-t, t⟩, Ival.zero⟩ a rest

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

def cell (q : Request) (G Z : Nat) (a : Int) (b : Panel) : Option Ival := do
  let V := grid G a b.stop
  let M := mid G a b.stop
  let As ← q.ins.mapM (fun g => inner g q.box V M Z b.pts)
  window q G a b.stop As

def cells (q : Request) (G Z : Nat) : Ival → Int → List Panel → Option Ival
  | acc, _, [] => some acc
  | acc, a, b :: ps => do
    guard (a < b.stop)
    let C ← cell q G Z a b
    cells q G Z (acc.add C) b.stop ps

def integrate (q : Request) (G Z : Nat) (a : Int) (ps : List Panel) : Option Ival := do
  if G < P ∧ Z < P ∧ q.ins.all (fun g => (g.uniform q.box).isSome) then
    let l ← tail q false ((a : Rat) / 2 ^ G)
    let u ← tail q true (((ps.map Panel.stop).getLastD a : Rat) / (2 ^ G : Rat))
    let C ← cells q G Z Ival.zero a ps
    return (l.add C).add u
  else none

end TensorEngine.Core.Interval.Nest
