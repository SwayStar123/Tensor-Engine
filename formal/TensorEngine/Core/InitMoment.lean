/- Init readings (defn/init.py). The encoder supplies the stochastic hypotheses:
   flip/slice evidence, the projection's summed scale, and the transport claim. -/
import TensorEngine.Core.Protocol

namespace TensorEngine.Core.InitMoment

inductive Kept where
  | unknown | whole | share
  deriving DecidableEq

/-- An orthogonal write cannot decrease the transported second moment. Only
    nonnegative coefficients supply the spread invariant for iteration. -/
def retain (centred exact bounded nonnegative : Bool) : Kept :=
  if !centred then .unknown
  else if exact then .whole
  else if bounded && nonnegative then .share
  else .unknown

/-- A random projection supplies a floor conditional on its input norm. Each
    axis of a row must index a different slice, and a lookup must be unpadded. -/
def projected (row slices : List Nat) (independent lookup padded : Bool) : Bool :=
  independent && !(lookup && padded) && row.all (slices.contains ·)

/-- Along a carried axis C the same matrix acts on every input. Distinct
    entries are justified only with uncorrelated inputs and C ≤ fan-in. -/
structure Axis where
  carried : Bool
  fits : Bool
  correlated : Bool

def apart (a : Axis) : Bool := !a.carried || (a.fits && !a.correlated)

inductive NormRead where
  | none | nested | all
  deriving DecidableEq

/-- A one-hot vector has fixed norm. A growing fan averages its input's
    coordinates but not the common random scales they already read. -/
def normRead (lookup grows : Bool) : NormRead :=
  if lookup then .none else if grows then .nested else .all

inductive Coupling where
  | carry | scale | centre | cancel
  deriving DecidableEq

/-- Dropping a norm-only read needs one common scale over the group and
    a homogeneous divisor: a positive floor prevents that cancellation. -/
def coupling (features fixed grows centred common homogeneous : Bool) : Coupling :=
  if !features then .carry
  else if fixed then if centred then .centre else .scale
  else if grows && common && homogeneous then .cancel else .carry

inductive Level where
  | unknown | positive | certain

/-- Without conditional probabilities two positive-probability events can be disjoint. -/
def combine (conditional : Bool) : Level → Level → Level
  | .unknown, _ | _, .unknown => .unknown
  | .certain, x | x, .certain => x
  | .positive, .positive => if conditional then .positive else .unknown

open Protocol in
def run : Parser String := do
  let bit := fun b : Bool => if b then "1" else "0"
  let result ← match ← token with
    | "events" => do
      let conditional ← flag
      let levels ← repeatP (do
        match ← token with
        | "_" => pure Level.unknown
        | "+" => pure Level.positive
        | "1" => pure Level.certain
        | t => throw s!"unknown floor {t}") (← nat)
      pure <| match levels.foldl (combine conditional) .certain with
      | .unknown => "_"
      | .positive => "+"
      | .certain => "1"
    | "write" => do
      pure <| match retain (← flag) (← flag) (← flag) (← flag) with
      | .unknown => "_"
      | .whole => "whole"
      | .share => "share"
    | "row" => do pure (bit (projected (← ids) (← ids) (← flag) (← flag) (← flag)))
    | "radial" => do
      pure <| match coupling (← flag) (← flag) (← flag) (← flag) (← flag) (← flag) with
      | .carry => "carry"
      | .scale => "scale"
      | .centre => "centre"
      | .cancel => "cancel"
    | "projection" => do
      let lookup ← flag
      let grows ← flag
      let axes ← repeatP (Axis.mk <$> flag <*> flag <*> flag) (← nat)
      let read := match normRead lookup grows with
        | .none => "-"
        | .nested => "nested"
        | .all => "all"
      pure (read ++ ":" ++ String.join (axes.map (bit ∘ apart)))
    | t => throw s!"unknown init reading {t}"
  if !(← get).isEmpty then throw "trailing input"
  return result

end TensorEngine.Core.InitMoment
