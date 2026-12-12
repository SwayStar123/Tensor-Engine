/- Random forward independence at a parameter use (`assumptions.RANDOM_FORWARD_INDEPENDENCE`, `VANISHING_Z_DOT`;
   `Core/CertData.lean` drops them at a use it decides). On graph-ordered ops: the use's parameter is a sign-symmetric
   draw at each of its uses, no op its first input depends on reads it (`Coherence.clean`), and that input is not
   grown: no exactly zero op reaches it through inputs or a stream entry's block output (`grown`, checked closed).
   Trusted: the op lines' `draw`, `layers`, `zero` and `writes`. Lean core only. -/
import TensorEngine.Core.Coherence

namespace TensorEngine.Core.Independence

open Coherence

/-- The premises the decision discharges at a use. -/
def premises : List String := ["random forward independence", "vanishing Z-dot"]

/-- Op `n` is grown given the grown tensors `gs`: exactly zero, reading one, or a stream entry whose block output is
    one. -/
def hit (gs : List String) (n : Node) : Bool := n.zero || n.ins.any gs.contains || n.writes.any gs.contains

/-- One pass in graph order, adding each newly hit output. -/
def step (ns : List Node) (gs : List String) : List String :=
  ns.foldl (fun acc n => if hit acc n && !acc.contains n.out then acc ++ [n.out] else acc) gs

/-- Passes until one adds nothing, at most `fuel`. -/
def sweep (ns : List Node) : Nat → List String → List String
  | 0, gs => gs
  | fuel + 1, gs => let next := step ns gs; if next.length == gs.length then gs else sweep ns fuel next

/-- `gs` holds every output of an op it hits. -/
def closed (ns : List Node) (gs : List String) : Bool := ns.all fun n => !hit gs n || gs.contains n.out

/-- The grown tensors (none: the sweep did not close). -/
def grown (ns : List Node) : Option (List String) :=
  let gs := sweep ns (ns.length + 1) []
  if closed ns gs then some gs else none

/-- Op `j`'s first input is independent of its parameter, a draw, and not grown (`gs`). -/
def independentAt (ns : List Node) (gs : List String) (j : Nat) : Bool :=
  match ns[j]? with
  | some n => match n.param, n.ins[0]? with
    | some p, some x => ns.all (fun m => m.param != some p || m.draw) && clean ns j p [x] && !gs.contains x
    | _, _ => false
  | none => false

/-- Each op's decision: none off graph order or where the sweep does not close. -/
def decide (ns : List Node) : List Bool :=
  match ordered ns, grown ns with
  | true, some gs => (List.range ns.length).map (independentAt ns gs)
  | _, _ => ns.map fun _ => false

end TensorEngine.Core.Independence
