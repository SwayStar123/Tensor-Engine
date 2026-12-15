/- A certified zero set on [−8, 8] for slot k of a program (no parameters): none, or one simple zero at 0. Per dyadic
   cell the value enclosure excludes 0, or the cell straddles 0 and its derivative enclosure (the interval 2-jet)
   excludes 0 (g strictly monotone there); the zero at 0 by point evaluation. Soundness:
   `Proofs/Core/Vanish.lean` (`vanish_none`, `vanish_simple`). Lean core only. -/
import TensorEngine.Core.Program

namespace TensorEngine.Core.Interval

/-- What the checker certifies about the slot's zeros on [−8, 8]. -/
inductive Vanish
  | none
  | simple
  | undecided
  deriving DecidableEq

/-- The cell [a, b]·2^−G. -/
def gridCell (G : Nat) (a b : Int) : Ival := ⟨a * Ival.pow2 (P - G), b * Ival.pow2 (P - G)⟩

/-- How the cell is certified: `some false` its value enclosure excludes 0, `some true` it straddles 0 and its
    derivative enclosure excludes 0, `none` neither. -/
def zeroCell (G : Nat) (p : List Instr) (k : Nat) (a b : Int) : Option Bool :=
  match (ivalOps [] (gridCell G a b)).outs p [k] with
  | some [A] => bif A.invOk then some false else slopeCell
  | _ => slopeCell
where
  slopeCell : Option Bool :=
    if a < 0 ∧ 0 < b then
      match (jetIOps [] (gridCell G a b)).outs p [k] with
      | some [J] => bif J.d1.invOk then some true else none
      | _ => none
    else none

/-- The cells over the consecutive points a, pts: `none` where one is undecided, else whether one needed its slope. -/
def zeroCells (G : Nat) (p : List Instr) (k : Nat) : Int → List Int → Option Bool
  | _, [] => some false
  | a, b :: pts => (zeroCell G p k a b).bind fun s => (zeroCells G p k b pts).map (s || ·)

/-- The verdict over the cells [n_i, n_(i+1)]·2^−G of `pts`, which must reach −8 and 8. -/
def vanish (p : List Instr) (k : Nat) (G : Nat) (pts : List Int) : Except String Vanish :=
  if P < G then .error s!"the grid exponent must be at most {P}" else
  match pts with
  | a :: b :: rest =>
    if a ≤ -8 * Ival.pow2 G ∧ 8 * Ival.pow2 G ≤ rest.getLastD b then
      match zeroCells G p k a (b :: rest) with
      | some false => .ok .none
      | some true =>
        match (ivalOps [] Ival.zero).outs p [k] with
        | some [Z] => .ok (bif Z.lo == 0 && Z.hi == 0 then .simple else .undecided)
        | _ => .ok .undecided
      | none => .ok .undecided
    else .error "the points must reach -8 and 8"
  | _ => .error "at least two points"

end TensorEngine.Core.Interval
