/- Exact multiplier facts. A finite recorded source may have mixed signs yet be bounded
   away from zero. That suffices for scale bounds, NOT for cancellation or division by sign. -/
import TensorEngine.Core.Scalar

namespace TensorEngine.Core.Scalar

structure Multiplier where
  base : Rat
  lo : Rat
  hi : Rat
  minAbs : Rat
  divides : Bool

def Multiplier.known (m : Multiplier) := decide (m.base ≠ 0 ∧ 0 < m.minAbs)

def Multiplier.sign (m : Multiplier) : Sign :=
  if m.divides && !(decide (0 < m.minAbs)) then {}
  else
    let a := rowSign m.base m.base
    let b := rowSign m.lo m.hi
    { a.mul b with
      pos := (a.pos && b.pos) || (a.neg && b.neg)
      neg := (a.neg && b.pos) || (a.pos && b.neg) }

/-- Growth is the certified comparison 1 ≤ count * factor, not the sign of the base. -/
def scaled (m : Multiplier) (x : Sign) (growth : Bool) : Sign :=
  { x.mul m.sign with pos := x.pos && m.sign.pos && growth }

def carriesStrict (m : Multiplier) := m.known && m.sign.nonzero

def strictImage (positiveImage floored : Bool) := positiveImage || floored

def evenPart (plus minus : Rat) := decide (plus + minus ≠ 0)

/-- At a symmetric input the image and its reflection have equal means. A scalar
    translation adds to that mean. Never round an intermediate cancellation. -/
def shiftedMean (reflection : Bool) (x c : Rat) := (if reflection then x / 2 else x) + c

/-- Potential discontinuities on active paths. Selection of the whole axis has no
    boundary. For max, a bound on the eligible count suffices; unknown counts are unbounded. -/
inductive Hazard
  | image (flats breaks : Nat)
  | selection (every : Bool)
  | maximum (capacity : Option Nat)
  | clamp

def Hazard.dead : Hazard → Bool
  | .image n _ => n != 0
  | .selection every => !every
  | .maximum cap => !(cap.any (· ≤ 1))
  | .clamp => false

def Hazard.kink : Hazard → Bool
  | .image _ n => n != 0
  | .clamp => true
  | h => h.dead

def hazards (xs : List Hazard) := (xs.any Hazard.dead, xs.any Hazard.kink)

end TensorEngine.Core.Scalar
