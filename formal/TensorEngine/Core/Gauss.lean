/- A certified Gaussian expectation: an enclosure of E g(Z), Z ~ N(0, 1), for slot k of a program at var = Z, every
   parameter in a box. The checker multiplies by the density itself; per dyadic cell it takes the midpoint and the
   flat rule (`Core/Cell.lean`), intersected when both apply, and beyond the end points a Chernoff bound from a growth
   bound |g(z)| ≤ M e^{μ|z|} it computes from the program (exp from an affine bound of its argument). Soundness:
   `Proofs/Core/Gauss.lean` (`expect_sound`); `expectMany` encloses several slots at once, each equal to its `expect`
   (`Proofs/Core/GaussMany.lean`). Lean core only. -/
import TensorEngine.Core.Cell

namespace TensorEngine.Core.Interval

/-- An enclosure of 1/√(2π). -/
def pdfC : Ival := Ival.inv (Ival.sqrt (Ival.mul (Ival.ofInt 2) Ival.pi))

/-- The standard normal density e^{−z²/2}·c, slot 6, with c = 1/√(2π) its parameter (enclosed by `pdfC`). -/
def pdf : List Instr := [.var, .sq 0, .rat (-1 / 2), .mul 1 2, .exp 3, .param 0, .mul 4 5]

/-- The common part of two enclosures of one number. -/
def Ival.meet (I J : Ival) : Ival := ⟨max I.lo J.lo, min I.hi J.hi⟩

/-- Slot k times the density, over X. -/
def densAt (box : List Ival) (p : List Instr) (k : Nat) (X : Ival) : Option Ival :=
  match (ivalOps box X).outs p [k], (ivalOps [pdfC] X).outs pdf [6] with
  | some [A], some [B] => some (A.mul B)
  | _, _ => none

/-- The jet of slot k times the density, over X. -/
def densJet (box : List Ival) (p : List Instr) (k : Nat) (X : Ival) : Option IJ :=
  match (jetIOps box X).outs p [k], (jetIOps [pdfC] X).outs pdf [6] with
  | some [A], some [B] => some ((jetIOps box X).mul A B)
  | _, _ => none

/-- An enclosure of ∫ g φ over [a, b]·2^−G: the flat rule (from the jet's value enclosure when there is one) and
    the midpoint rule, intersected when both apply. -/
def cellInt (G : Nat) (box : List Ival) (p : List Instr) (k : Nat) (a b : Int) : Option Ival :=
  let X : Ival := ⟨a * Ival.pow2 (P - G), b * Ival.pow2 (P - G)⟩
  let m := (a + b) * Ival.pow2 (P - G - 1)
  match densJet box p k X with
  | some C =>
    match densAt box p k ⟨m, m⟩ with
    | some V => some ((flatOf G (b - a) C.v).meet (midOf G (b - a) V C))
    | none => some (flatOf G (b - a) C.v)
  | none => (densAt box p k X).map (flatOf G (b - a))

/-- `acc` plus the cell enclosures over the consecutive points a, pts. -/
def cellsInt (G : Nat) (box : List Ival) (p : List Instr) (k : Nat) : Ival → Int → List Int → Except String Ival
  | acc, _, [] => .ok acc
  | acc, a, b :: pts =>
    if a < b then
      match cellInt G box p k a b with
      | some I => cellsInt G box p k (acc.add I) b pts
      | none => .error s!"no enclosure on the cell [{a}, {b}]·2^-{G}"
    else .error "the points are not strictly increasing"

/-- For every z: a growth bound |slot(z)| ≤ M e^{μ|z|} (`bound` = (M, μ)), an affine bound |slot(z)| ≤ c + r|z|
    (`aff` = (c, r)), all ·2^−P, and an enclosure when the slot does not depend on z. -/
structure Grow where
  bound : Option (Nat × Nat)
  aff : Option (Nat × Nat)
  cst : Option Ival

namespace Grow

/-- A growth bound, affine (M, 0) when μ = 0. -/
def ofBound (b : Option (Nat × Nat)) : Grow := ⟨b, b.bind fun a => bif a.2 == 0 then some (a.1, 0) else none, none⟩

/-- A slot enclosed by I for every z. -/
def ofIval (I : Ival) : Grow := ⟨some (I.mag.toNat, 0), some (I.mag.toNat, 0), some I⟩

/-- A unary operation: f on enclosures, b to a growth bound. -/
def lift1 (f : Ival → Ival) (b : Grow → Option (Nat × Nat)) (A : Grow) : Grow :=
  match A.cst with
  | some I => ofIval (f I)
  | none => ofBound (b A)

/-- A binary operation: f on enclosures, b on growth bounds, a on affine bounds. -/
def lift2 (f : Ival → Ival → Ival) (b : Nat × Nat → Nat × Nat → Nat × Nat)
    (a : Nat × Nat → Nat × Nat → Option (Nat × Nat)) (A B : Grow) : Grow :=
  match A.cst, B.cst with
  | some I, some J => ofIval (f I J)
  | _, _ => ⟨A.bound.bind fun u => B.bound.map (b u), A.aff.bind fun u => B.aff.bind (a u), none⟩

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
  var := ⟨some v, some (0, Nat.pow 2 P), none⟩
  add := .lift2 Ival.add (fun a b => (a.1 + b.1, max a.2 b.2)) fun a b => some (a.1 + b.1, a.2 + b.2)
  sub := .lift2 Ival.sub (fun a b => (a.1 + b.1, max a.2 b.2)) fun a b => some (a.1 + b.1, a.2 + b.2)
  mul := .lift2 Ival.mul (fun a b => (mulUp a.1 b.1, a.2 + b.2)) affMul
  -- not lift1: |−a| = |a| keeps the affine bound
  neg A := match A.cst with
    | some I => .ofIval I.neg
    | none => A
  sq := .lift1 Ival.sq fun A => A.bound.map fun a => (mulUp a.1 a.1, 2 * a.2)
  inv A := match A.cst with
    | some I => bif I.invOk then some (.ofIval I.inv) else none
    | none => none
  -- No refusal: this bounds Real.sqrt, which reads a negative argument as 0.
  sqrt A := some (A.lift1 Ival.sqrt fun B => B.bound.map fun a => ((Ival.sqrt ⟨a.1, a.1⟩).hi.toNat, (a.2 + 1) / 2))
  -- e^{c + r|z|} = e^c e^{r|z|}
  exp := .lift1 Ival.exp fun A => A.aff.map fun a => ((Ival.exp ⟨a.1, a.1⟩).hi.toNat, a.2)
  tanh := .lift1 Ival.tanh fun _ => some (Nat.pow 2 P, 0)
  erf := .lift1 Ival.erf fun _ => some (Nat.pow 2 P, 0)
  sin A := some (A.lift1 Ival.sin fun _ => some (Nat.pow 2 P, 0))
  -- not lift1: |softplus a| ≤ |a| + 1 keeps the affine bound
  softplus A := some <| match A.cst with
    | some I => .ofIval I.softplus
    | none => ⟨A.bound.map fun a => (a.1 + Nat.pow 2 P, a.2), A.aff.map fun a => (a.1 + Nat.pow 2 P, a.2), none⟩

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

/-- An enclosure of E g(Z), g = slot k of p, over the cells [n_i, n_(i+1)]·2^−G of `pts` (straddling 0) and the
    two tails beyond them, the growth bound's scale c the nearer end. -/
def expect (p : List Instr) (k : Nat) (box : List Ival) (G : Nat) (pts : List Int) : Except String Ival :=
  if P ≤ G then .error s!"the grid exponent must be below {P}" else
  match pts with
  | a :: b :: rest =>
    let z := rest.getLastD b
    if a < 0 ∧ 0 < z then
      match (growOps box (varGrow G (min (-a) z).toNat)).outs p [k] with
      | some [⟨some (M, mu), _, _⟩] =>
        match tailUp G M mu (-a), tailUp G M mu z with
        | some l, some r => (cellsInt G box p k Ival.zero a (b :: rest)).map fun S => ⟨S.lo - (l + r), S.hi + (l + r)⟩
        | _, _ => .error "an end point is inside the growth bound's Chernoff range"
      | _ => .error "no growth bound for the integrand"
    else .error "the points must straddle 0"
  | _ => .error "at least two points"

/-! ### Several slots at once: one run of the program per cell (`Proofs/Core/GaussMany.lean`: `expectMany_sound`) -/

/-- `densAt` for the slots ks. -/
def densAts (box : List Ival) (p : List Instr) (ks : List Nat) (X : Ival) : Option (List Ival) :=
  match (ivalOps box X).outs p ks, (ivalOps [pdfC] X).outs pdf [6] with
  | some As, some [B] => some (As.map (·.mul B))
  | _, _ => none

/-- `densJet` for the slots ks. -/
def densJets (box : List Ival) (p : List Instr) (ks : List Nat) (X : Ival) : Option (List IJ) :=
  match (jetIOps box X).outs p ks, (jetIOps [pdfC] X).outs pdf [6] with
  | some As, some [B] => some (As.map ((jetIOps box X).mul · B))
  | _, _ => none

/-- `cellInt` for the slots ks. -/
def cellIntMany (G : Nat) (box : List Ival) (p : List Instr) (ks : List Nat) (a b : Int) : Option (List Ival) :=
  let X : Ival := ⟨a * Ival.pow2 (P - G), b * Ival.pow2 (P - G)⟩
  let m := (a + b) * Ival.pow2 (P - G - 1)
  match densJets box p ks X with
  | some Cs =>
    match densAts box p ks ⟨m, m⟩ with
    | some Vs => some (List.zipWith (fun C V => (flatOf G (b - a) C.v).meet (midOf G (b - a) V C)) Cs Vs)
    | none => some (Cs.map fun C => flatOf G (b - a) C.v)
  | none => (densAts box p ks X).map (·.map (flatOf G (b - a)))

/-- `cellsInt` for the slots ks, `accs` one accumulator per slot. -/
def cellsIntMany (G : Nat) (box : List Ival) (p : List Instr) (ks : List Nat) :
    List Ival → Int → List Int → Except String (List Ival)
  | accs, _, [] => .ok accs
  | accs, a, b :: pts =>
    if a < b then
      match cellIntMany G box p ks a b with
      | some Is => cellsIntMany G box p ks (List.zipWith Ival.add accs Is) b pts
      | none => .error s!"no enclosure on the cell [{a}, {b}]·2^-{G}"
    else .error "the points are not strictly increasing"

/-- The two tails' bound beyond a·2^−G and z·2^−G from a slot's growth bound. -/
def tailsOf (G : Nat) (a z : Int) : Grow → Except String Nat
  | ⟨some (M, mu), _, _⟩ =>
    match tailUp G M mu (-a), tailUp G M mu z with
    | some l, some r => .ok (l + r)
    | _, _ => .error "an end point is inside the growth bound's Chernoff range"
  | _ => .error "no growth bound for the integrand"

/-- `expect` for the slots ks of one program over the same cells, the program run once per cell. -/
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
        let Ss ← cellsIntMany G box p ks (ks.map fun _ => Ival.zero) a (b :: rest)
        pure (List.zipWith (fun (S : Ival) (t : Nat) => ⟨S.lo - t, S.hi + t⟩) Ss ts)
      | none => .error "no growth bound for the integrand"
    else .error "the points must straddle 0"
  | _ => .error "at least two points"

end TensorEngine.Core.Interval
