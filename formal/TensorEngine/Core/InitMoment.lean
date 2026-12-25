/- Init readings (defn/init.py). Label ids, effective starts, slot parity, slicing and
   the stochastic premises stated in provenance.PROJECTION_MOMENTS are inputs. -/
import TensorEngine.Core.Protocol

namespace TensorEngine.Core.InitMoment

inductive Level where
  | unknown | positive | certain
  deriving DecidableEq

def combine (conditional : Bool) : Level → Level → Level
  | .unknown, _ | _, .unknown => .unknown
  | .certain, x | x, .certain => x
  | .positive, .positive => if conditional then .positive else .unknown

structure Draw where
  zero : Bool
  symmetric : Bool
  mapped : Bool
  tied : Bool
  depthTied : Bool
  streamed : Bool
  upstream : Bool

def Draw.fresh (d : Draw) : Bool :=
  !d.zero && d.symmetric && !d.mapped && !d.upstream && !d.depthTied && !(d.tied && d.streamed)

/-- A flip odd on one side and absent (even) on the other. -/
def opposite (oddA seenA oddB seenB : List Nat) : Bool :=
  oddA.any (fun k => !seenB.contains k) || oddB.any (fun k => !seenA.contains k)

/-- For carried coordinates, either no shared source and zero mean,
    or a local odd flip on an unshared source. -/
def uncorrelated (meanZero : Bool) (reads own shared : List Nat) : Bool :=
  (shared.isEmpty && meanZero) || own.any (fun k => reads.contains k && !shared.contains k)

/-- Every varying index must be sliced and must index an independent output,
    not a batch of potentially different input variances. -/
def projected (row slices outputs : List Nat) (zero independent mapped lookup padded grows : Bool)
    (input : Level) : Level :=
  if !zero && independent && !mapped && !(lookup && padded) &&
      row.all (fun k => slices.contains k && outputs.contains k) then
    combine true (if lookup then .certain else input) (if grows then .certain else .positive)
  else .unknown

structure Axis where
  label : Nat
  fits : Bool
  correlated : Bool

def apart (stored carried : List Nat) (a : Axis) : Bool :=
  stored.contains a.label || (carried.contains a.label && a.fits && !a.correlated)

inductive NormRead where
  | none | nested | all
  deriving DecidableEq

/-- Only use the stated conditional LLN on a fan with a growing, non-copy
    index. A repeated scalar is one observation regardless of its extent. -/
def normRead (lookup : Bool) (growing repeated : List Nat) : NormRead :=
  if lookup then .none
  else if growing.any (fun k => !repeated.contains k) then .nested else .all

structure Reading where
  norm : NormRead
  axes : List Bool
  parity : Bool
  reuse : Bool

def projection (lookup pretrained transposed forward backward : Bool)
    (growing repeated stored carried : List Nat) (axes : List Axis) : Reading :=
  let n := normRead lookup growing repeated
  ⟨n, axes.map (apart stored carried), decide (n ≠ .all) && !growing.isEmpty && !pretrained,
   if transposed then forward else backward⟩

/-- The suffix of the table after untracked leading (gathered) rows.
    No unlinked index in that suffix may be interpreted as a coordinate. -/
def shift (links : List (List Nat)) : Option (List Nat) :=
  (links.dropWhile (·.isEmpty)).mapM fun xs => match xs with
    | [k] => some k
    | _ => none

inductive Coupling where
  | carry | scale | centre | cancel
  deriving DecidableEq

def coupling (features fixed grows centred homogeneous : Bool) (d : Draw)
    (reduced rows : List Nat) : Coupling :=
  if !features then .carry
  else if fixed then if centred then .centre else .scale
  else if grows && d.fresh && reduced.all (rows.contains ·) && homogeneous then .cancel
  else .carry

/-- The order on Piece.coupled: own, scaled, norm-only, centred.
    None removes a norm-only read; fixed groups never remove one. -/
def transfer (action : Coupling) (piece : Nat) : Option Nat :=
  match action with
  | .carry => some piece
  | .scale => some (max 1 piece)
  | .centre => some (max 3 piece)
  | .cancel => if piece = 2 then none else some piece

inductive Write where
  | unknown | zero | odd
  deriving DecidableEq

def leaf (d : Draw) (linear odd : Bool) : Write :=
  if d.zero && !d.mapped && linear then .zero
  else if d.fresh && !d.tied && odd then .odd else .unknown

/-- One sign flip or a joint flip through a sum. The second list is the
    support of all operands that must stay fixed, including sibling terms. -/
def conditioned (w : Write) (flips reads : List Nat) : Write :=
  if flips.any (reads.contains ·) then .unknown else w

def addWrite : Write → Write → Write
  | .unknown, _ | _, .unknown => .unknown
  | .zero, .zero => .zero
  | _, _ => .odd

def pass (oddSlots : List Nat) (i : Nat) (w : Write) : Write :=
  if oddSlots == [i] then w else .unknown

inductive Kept where
  | unknown | whole | share
  deriving DecidableEq

def retain (w : Write) (exact bounded nonnegative : Bool) : Kept :=
  if w = .unknown then .unknown
  else if exact then .whole
  else if bounded && nonnegative then .share
  else .unknown

/-- A sum of writes, each kept whole against the state on its own: the cross moment is linear in the write. -/
def terms (ks : List Kept) : Kept :=
  if !ks.isEmpty && ks.all (· = .whole) then .whole else .unknown

inductive Mix where
  | unknown | exact | atLeast
  deriving DecidableEq

/-- A mixture sum_e w_e v_e over k entries. Uniform weights: the entries' sum over k, exactly. Weights summing
    to one over zero-mean uncorrelated entries alike given the weights: at least their mean square over k. -/
def mixture (uniform normalised uncorrelated alike : Bool) : Mix :=
  if uniform then .exact
  else if normalised && uncorrelated && alike then .atLeast
  else .unknown

def spread (copies : Bool) (axis : Nat) (steps : List (Kept × Nat)) : Bool :=
  copies || (!steps.isEmpty && steps.all (fun s => decide (s.1 = .share) && s.2 == axis))

/-- The retention functions supply lower bounds (STREAM_MEAN_RETENTION).
    Compare their product to 1/2 without rounding it up. -/
def budget (blocks : Nat) (rates : List Rat) : Bool :=
  rates.all (fun r => decide (0 ≤ r ∧ r ≤ 1)) && decide (1/2 ≤ rates.prod ^ blocks)

open Protocol

def bit (b : Bool) := if b then "1" else "0"

def level : Parser Level := do
  match ← token with
  | "_" => pure .unknown
  | "+" => pure .positive
  | "1" => pure .certain
  | _ => throw "unknown floor"

def Level.code : Level → String
  | .unknown => "_"
  | .positive => "+"
  | .certain => "1"

def draw : Parser Draw := Draw.mk <$> flag <*> flag <*> flag <*> flag <*> flag <*> flag <*> flag

def write : Parser Write := do
  match ← token with
  | "_" => pure .unknown
  | "z" => pure .zero
  | "o" => pure .odd
  | _ => throw "unknown write"

def Write.code : Write → String
  | .unknown => "_"
  | .zero => "z"
  | .odd => "o"

def kept : Parser Kept := do
  match ← token with
  | "whole" => pure .whole
  | "share" => pure .share
  | "_" => pure .unknown
  | _ => throw "unknown retention"

def run : Parser String := do
  let result ← match ← token with
    | "events" => do
      let conditional ← flag
      let levels ← repeatP level (← nat)
      pure (levels.foldl (combine conditional) .certain).code
    | "opposite" => do pure (bit (opposite (← ids) (← ids) (← ids) (← ids)))
    | "uncorrelated" => do pure (bit (uncorrelated (← flag) (← ids) (← ids) (← ids)))
    | "fresh" => do pure (bit (← draw).fresh)
    | "leaf" => do pure (leaf (← draw) (← flag) (← flag)).code
    | "given" => do pure (conditioned (← write) (← ids) (← ids)).code
    | "sum" => do pure (addWrite (← write) (← write)).code
    | "pass" => do pure (pass (← ids) (← nat) (← write)).code
    | "spread" => do
      let copies ← flag
      let axis ← nat
      pure (bit (spread copies axis (← repeatP (Prod.mk <$> kept <*> nat) (← nat))))
    | "budget" => do pure (bit (budget (← nat) (← repeatP rat (← nat))))
    | "write" => do
      pure <| match retain (← write) (← flag) (← flag) (← flag) with
      | .unknown => "_"
      | .whole => "whole"
      | .share => "share"
    | "terms" => do
      pure <| match terms (← repeatP kept (← nat)) with
      | .whole => "whole"
      | _ => "_"
    | "mixture" => do
      pure <| match mixture (← flag) (← flag) (← flag) (← flag) with
      | .exact => "exact"
      | .atLeast => "least"
      | .unknown => "_"
    | "row" => do
      pure (projected (← ids) (← ids) (← ids) (← flag) (← flag) (← flag) (← flag) (← flag)
        (← flag) (← level)).code
    | "radial" => do
      let action := coupling (← flag) (← flag) (← flag) (← flag) (← flag) (← draw) (← ids) (← ids)
      pure (" ".intercalate ((List.range 4).map fun i =>
        ((transfer action i).map toString).getD "_"))
    | "shift" => do
      match shift (← repeatP ids (← nat)) with
      | none => pure "_"
      | some ks => pure ("+" ++ " ".intercalate (ks.map toString))
    | "projection" => do
      let r := projection (← flag) (← flag) (← flag) (← flag) (← flag)
        (← ids) (← ids) (← ids) (← ids) (← repeatP (Axis.mk <$> nat <*> flag <*> flag) (← nat))
      let read := match r.norm with
        | .none => "-"
        | .nested => "nested"
        | .all => "all"
      pure (read ++ ":" ++ bit r.parity ++ bit r.reuse ++ ":" ++ String.join (r.axes.map bit))
    | t => throw s!"unknown init reading {t}"
  if !(← get).isEmpty then throw "trailing input"
  return result

end TensorEngine.Core.InitMoment
