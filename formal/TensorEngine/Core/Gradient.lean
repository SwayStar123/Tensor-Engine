/- The update-attainment decision of a certificate's ops (`Core/Attained.lean` builds its nodes; `Proofs/Core/Gradient.lean`
   proves a parameter it shows attained is reached along the nodes' edges). A parameter's update is attained
   (`solve.unattained_gradients`' strong set) where one of its uses lies on a chain of attained gradient edges from a
   loss input or an output the gradient route reads (`gradNode`'s `grad`): each edge an input the op sends a gradient
   to, outside a bounded copy sum and where the broadcast pullback passes it (`Rules.passes`), whose backward rule
   reads only attained claims there. Trusted: the nodes' fields (`gradNode`) except `grad` (`gradNode_route_sound`).
   Lean core only. -/
import TensorEngine.Rules.Exp

namespace TensorEngine.Core.Gradient

open TensorEngine.Rules

variable {α : Type}

/-- A group of `e` entries grows: some exponent is positive and none negative, so it has three entries from some scale on (`positivity.STRUCTURAL`'s `two entries`, `three centred entries`). -/
def grows (e : Exp) : Bool := e.any (fun p => decide (0 < p.2)) && e.all (fun p => decide (0 ≤ p.2))

/-- What the decision reads of an op: the tensors its rules read, its output, its parameter, whether its output is a
    loss input, whether its output's gradient is shown attained directly (the gradient route), per input whether its
    gradient edge is attained, and whether it attains its parameter's update from an attained output gradient, each
    with the premises (`α`) it reads. -/
structure Node (α : Type) where
  ins : List String
  out : String
  param : Option String
  loss : Bool
  grad : Option (List α)
  pass : List (Option (List α))
  attains : Option (List α)

/-- The path to an input extends the selected path to this output. -/
def Node.passed (n : Node α) (via : List α) : List (String × List α) :=
  (n.ins.zip n.pass).filterMap fun (t, edge) => edge.map fun ps => (t, via ++ ps)

/-- Keep one complete witness at each read: a seed (a loss input, else a direct gradient) before the first attained
    path. -/
def attained (ns : List (Node α)) : List (String × List α) :=
  ns.reverse.foldl (fun ts n => match ts.lookup n.out with
    | some via => ts ++ n.passed via
    | none => ts) (ns.filterMap fun n => if n.loss then some (n.out, []) else n.grad.map (n.out, ·))

/-- Witness premises from a loss to one use of `p`, including that use's own reading. -/
def updateAttained (ns : List (Node α)) (p : String) : Option (List α) :=
  let ts := attained ns
  ns.findSome? fun n => do
    guard (n.param == some p)
    let use ← n.attains
    let via ← ts.lookup n.out
    pure (via ++ use)

end TensorEngine.Core.Gradient
