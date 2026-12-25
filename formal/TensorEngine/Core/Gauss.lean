/- Certified Gaussian expectations: enclosures of E g(Z), Z ~ N(0, 1), for several slots g of a program at var = Z,
   every parameter in a box, the program run once per cell. The checker multiplies by the density itself; per dyadic
   cell it takes the midpoint and the flat rule (`Core/Cell.lean`), intersected when both apply, and beyond the end
   points a Chernoff bound from a growth bound |g(z)| ≤ M e^{μ|z|} computed from the program.
   Soundness: `Proofs/Core/Gauss.lean` (`expectMany_sound`). Lean core only. -/
import TensorEngine.Core.Cell

namespace TensorEngine.Core.Interval

/-- An enclosure of 1/√(2π). -/
def pdfC : Ival := Ival.inv (Ival.sqrt (Ival.mul (Ival.ofInt 2) Ival.pi))

/-- The standard normal density e^{−z²/2}·c, slot 6, with c = 1/√(2π) its parameter (enclosed by `pdfC`). -/
def pdf : List Instr := [.var, .sq 0, .rat (-1 / 2), .mul 1 2, .exp 3, .param 0, .mul 4 5]

/-- The common part of two enclosures of one number. -/
def Ival.meet (I J : Ival) : Ival := ⟨max I.lo J.lo, min I.hi J.hi⟩

/-- Slots ks times the density, over X. -/
def densAt (box : List Ival) (p : List Instr) (ks : List Nat) (X : Ival) : Option (List Ival) :=
  match (ivalOps box X).outs p ks, (ivalOps [pdfC] X).outs pdf [6] with
  | some As, some [B] => some (As.map (·.mul B))
  | _, _ => none

/-- The jets of slots ks times the density, over X. -/
def densJet (box : List Ival) (p : List Instr) (ks : List Nat) (X : Ival) : Option (List IJ) :=
  match (jetIOps box X).outs p ks, (jetIOps [pdfC] X).outs pdf [6] with
  | some As, some [B] => some (As.map ((jetIOps box X).mul · B))
  | _, _ => none

/-- Enclosures of ∫ g φ over [a, b]·2^−G for the slots ks: the flat rule (from the jet's value enclosure when there
    is one) and the midpoint rule, intersected when both apply. -/
def cellInt (G : Nat) (box : List Ival) (p : List Instr) (ks : List Nat) (a b : Int) : Option (List Ival) :=
  let X : Ival := ⟨a * Ival.pow2 (P - G), b * Ival.pow2 (P - G)⟩
  let m := (a + b) * Ival.pow2 (P - G - 1)
  match densJet box p ks X with
  | some Cs =>
    match densAt box p ks ⟨m, m⟩ with
    | some Vs => some (List.zipWith (fun C V => (flatOf G (b - a) C.v).meet (midOf G (b - a) V C)) Cs Vs)
    | none => some (Cs.map fun C => flatOf G (b - a) C.v)
  | none => (densAt box p ks X).map (·.map (flatOf G (b - a)))

/-- A box of rational ranges [lo, hi], each enclosed outward. -/
def ratBox (bs : List (Rat × Rat)) : List Ival := bs.map fun b => Ival.ofRat b.1 b.2

/-- `accs` (one per slot of ks) plus the cell enclosures over the consecutive points a, pts. -/
def cellsInt (G : Nat) (box : List Ival) (p : List Instr) (ks : List Nat) :
    List Ival → Int → List Int → Except String (List Ival)
  | accs, _, [] => .ok accs
  | accs, a, b :: pts =>
    if a < b then
      match cellInt G box p ks a b with
      | some Is => cellsInt G box p ks (List.zipWith Ival.add accs Is) b pts
      | none => .error s!"no enclosure on the cell [{a}, {b}]·2^-{G}"
    else .error "the points are not strictly increasing"

/-- Uniform bounds, in units of 2^−P: |f| ≤ M exp(μ |z|), |f| ≤ c + r |z|, lo ≤ f ≤ up,
    f ≥ m exp(−u |z|) with m positive. The enclosure cst permits ordinary interval evaluation. -/
structure Grow where
  bound : Option (Nat × Nat)
  aff : Option (Nat × Nat)
  cst : Option Ival := none
  lo : Option Int := none
  up : Option Int := none
  low : Option (Nat × Nat) := none

namespace Grow

/-- Drop a lower bound that rounded down to zero. -/
def lower (I : Ival) (u : Nat) : Option (Nat × Nat) :=
  if 0 < I.lo then some (I.lo.toNat, u) else none

/-- A growth bound is affine when μ = 0. -/
def ofBound (b : Option (Nat × Nat)) (lo up : Option Int := none) (low : Option (Nat × Nat) := none) : Grow :=
  { bound := b, aff := b.bind fun a => bif a.2 == 0 then some (a.1, 0) else none, lo, up, low }

/-- A slot enclosed by I for every z. -/
def ofIval (I : Ival) : Grow :=
  ⟨some (I.mag.toNat, 0), some (I.mag.toNat, 0), some I, some I.lo, some I.hi, lower I 0⟩

/-- A slot within [−1, 1] for every z. -/
def unit : Grow := ofIval ⟨-Ival.pow2 P, Ival.pow2 P⟩

/-- A unary operation: f on enclosures, else `other`. -/
def lift1 (f : Ival → Ival) (A other : Grow) : Grow :=
  match A.cst with
  | some I => ofIval (f I)
  | none => other

/-- A binary operation: f on enclosures, b on growth bounds, a on affine bounds. -/
def lift2 (f : Ival → Ival → Ival) (b : Nat × Nat → Nat × Nat → Nat × Nat)
    (a : Nat × Nat → Nat × Nat → Option (Nat × Nat)) (A B : Grow)
    (lo up : Option Int := none) (low : Option (Nat × Nat) := none) : Grow :=
  match A.cst, B.cst with
  | some I, some J => ofIval (f I J)
  | _, _ => { bound := A.bound.bind fun u => B.bound.map (b u), aff := A.aff.bind fun u => B.aff.bind (a u),
              lo, up, low }

/-- A product is monotone in both nonnegative factors. -/
def mulLo (A B : Grow) : Option Int :=
  A.lo.bind fun i => B.lo.bind fun j =>
    if 0 ≤ i ∧ 0 ≤ j then some (Ival.mul ⟨i, i⟩ ⟨j, j⟩).lo else none

/-- Prefer a positive constant floor (zero decay) over a decaying lower envelope. -/
def positive (A : Grow) : Option (Nat × Nat) :=
  match A.lo with
  | some i => if 0 < i then some (i.toNat, 0) else A.low
  | none => A.low

/-- A growth bound of exp from an upper bound of its argument, else from an affine one. -/
def expBound (A : Grow) : Option (Nat × Nat) :=
  match A.up with
  | some t => some ((Ival.exp ⟨t, t⟩).hi.toNat, 0)
  | none => A.aff.map fun a => ((Ival.exp ⟨a.1, a.1⟩).hi.toNat, a.2)

/-- C e^{−c − r|z|}, a positive lower bound of C·exp from the argument's affine bound (c, r). -/
def expLow (C : Ival) (A : Grow) : Option (Nat × Nat) :=
  A.aff.bind fun a => lower (C.mul (Ival.exp ⟨-a.1, -a.1⟩)) a.2

end Grow

/-- m·n·2^−P rounded up. -/
def mulUp (m n : Nat) : Nat := Ival.ceShiftN P (m * n)

/-- (c₁ + r₁t)(c₂ + r₂t) when r₁r₂ = 0. -/
def affMul (u v : Nat × Nat) : Option (Nat × Nat) :=
  bif u.2 == 0 || v.2 == 0 then some (mulUp u.1 v.1, mulUp u.1 v.2 + mulUp v.1 u.2) else none

/-- Growth bounds of the slots for parameters in `box`, from the bound `v` of |z|. -/
def growOps (box : List Ival) (v : Nat × Nat) : Ops Grow where
  rat q := .ofIval (Ival.ofRat q q)
  pi := .ofIval Ival.pi
  param i := .ofIval (nth Ival.zero box i)
  var := { bound := some v, aff := some (0, Nat.pow 2 P) }
  add A B := A.lift2 Ival.add (fun a b => (a.1 + b.1, max a.2 b.2)) (fun a b => some (a.1 + b.1, a.2 + b.2)) B
    (A.lo.bind fun i => B.lo.map (i + ·)) (A.up.bind fun i => B.up.map (i + ·))
    (A.low.bind fun a => B.low.map fun b => (a.1 + b.1, max a.2 b.2))
  sub A B := A.lift2 Ival.sub (fun a b => (a.1 + b.1, max a.2 b.2)) (fun a b => some (a.1 + b.1, a.2 + b.2)) B
    (A.lo.bind fun i => B.up.map (i - ·)) (A.up.bind fun i => B.lo.map (i - ·))
  mul A B := A.lift2 Ival.mul (fun a b => (mulUp a.1 b.1, a.2 + b.2)) affMul B (A.mulLo B)
    (low := A.low.bind fun a => B.low.bind fun b =>
      Grow.lower (Ival.mul ⟨a.1, a.1⟩ ⟨b.1, b.1⟩) (a.2 + b.2))
  neg A := A.lift1 Ival.neg { bound := A.bound, aff := A.aff, lo := A.up.map (-·), up := A.lo.map (-·) }
  sq A := A.lift1 Ival.sq (.ofBound (A.bound.map fun a => (mulUp a.1 a.1, 2 * a.2)) (some 0))
  inv A := match A.cst with
    | some I => bif I.invOk then some (.ofIval I.inv) else none
    | none => A.positive.map fun a => .ofBound (some ((Ival.inv ⟨a.1, a.1⟩).hi.toNat, a.2)) (some 0)
  -- Real.sqrt reads a negative argument as 0.
  sqrt A := some (A.lift1 Ival.sqrt (.ofBound
    (A.bound.map fun a => ((Ival.sqrt ⟨a.1, a.1⟩).hi.toNat, (a.2 + 1) / 2))
    (some 0) (A.up.map fun t => (Ival.sqrt ⟨t, t⟩).hi)
    (A.low.bind fun a => Grow.lower (Ival.sqrt ⟨a.1, a.1⟩) ((a.2 + 1) / 2))))
  exp A := A.lift1 Ival.exp (.ofBound A.expBound (some 0) none (A.expLow Ival.one))
  log1p A := match A.cst with
    | some I => I.log1p.map Grow.ofIval
    | none => do
      -- at u ≥ l > −1: log(1 + l) ≤ log(1 + u) ≤ u
      let l ← A.lo
      let L ← Ival.log1p ⟨l, l⟩
      return .ofBound (A.bound.map fun a => (a.1 + (-L.lo).toNat, a.2)) (some L.lo)
  tanh A := A.lift1 Ival.tanh .unit
  erf A := A.lift1 Ival.erf .unit
  sin A := some (A.lift1 Ival.sin .unit)
  softplus A := some (A.lift1 Ival.softplus {
    bound := A.bound.map fun a => (a.1 + Nat.pow 2 P, a.2)
    aff := A.aff.map fun a => (a.1 + Nat.pow 2 P, a.2)
    low := A.expLow Ival.zero.softplus })
  abs A := some (A.lift1 Ival.abs { bound := A.bound, aff := A.aff, lo := some 0 })
  -- |atan| < π/2 < 2
  atan A := some (A.lift1 Ival.atan (.ofIval ⟨-Ival.pow2 (P + 1), Ival.pow2 (P + 1)⟩))
  sign A := some (A.lift1 Ival.sign .unit)

/-- The bound |z| ≤ c e^{|z|/c − 1} at c = n·2^−G > 0: (c/e, 1/c), rounded up. -/
def varGrow (G n : Nat) : Nat × Nat :=
  ((Ival.mul ⟨n * Ival.pow2 (P - G), n * Ival.pow2 (P - G)⟩ (Ival.exp (Ival.ofInt (-1)))).hi.toNat,
    (Ival.cdiv (Ival.pow2 (P + G)) n).toNat)

/-- A bound of ∫_b^∞ M e^{μz} φ(z) dz at b = n·2^−G: M e^{μb − b²/2} when μ ≤ b (Chernoff). -/
def tailUp (G M mu : Nat) (n : Int) : Option Nat :=
  if (mu : Int) * Ival.pow2 G ≤ n * Ival.pow2 P then
    let B : Ival := ⟨n * Ival.pow2 (P - G), n * Ival.pow2 (P - G)⟩
    some (mulUp M (Ival.exp (Ival.sub (Ival.mul ⟨mu, mu⟩ B) (Ival.mul IJ.half (Ival.sq B)))).hi.toNat)
  else none

/-- The two tails' bound beyond a·2^−G and z·2^−G from a slot's growth bound. -/
def tailsOf (G : Nat) (a z : Int) : Grow → Except String Nat
  | ⟨some (M, mu), _, _, _, _, _⟩ =>
    match tailUp G M mu (-a), tailUp G M mu z with
    | some l, some r => .ok (l + r)
    | _, _ => .error "an end point is inside the growth bound's Chernoff range"
  | _ => .error "no growth bound for the integrand"

/-- An enclosure of E g(Z) for each slot g of ks, over the cells [n_i, n_(i+1)]·2^−G of `pts` (straddling 0) and
    the two tails beyond them, the growth bound's scale c the nearer end; the program runs once per cell. -/
def expectMany (p : List Instr) (ks : List Nat) (box : List Ival) (G : Nat) (pts : List Int) :
    Except String (List Ival) :=
  if P ≤ G then .error s!"the grid exponent must be below {P}" else
  match pts with
  | a :: b :: rest =>
    let z := rest.getLastD b
    if a < 0 ∧ 0 < z then
      match (growOps box (varGrow G (min (-a) z).toNat)).outs p ks with
      | some Gs => do
        let ts ← Gs.mapM (tailsOf G a z)
        let Ss ← cellsInt G box p ks (ks.map fun _ => Ival.zero) a (b :: rest)
        pure (List.zipWith (fun (S : Ival) (t : Nat) => ⟨S.lo - t, S.hi + t⟩) Ss ts)
      | none => .error "no growth bound for the integrand"
    else .error "the points must straddle 0"
  | _ => .error "at least two points"

end TensorEngine.Core.Interval
