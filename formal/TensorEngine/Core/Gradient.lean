/- The update-attainment decision of a certificate's ops (`Core/Attained.lean` builds its nodes; `Proofs/Core/Gradient.lean`
   proves a parameter it shows attained is reached along the nodes' edges). A parameter's update is attained
   (`solve.unattained_gradients`' strong set) where one of its uses lies on a chain of attained gradient edges from a
   loss input or an output the gradient route reads (`gradNode`'s `grad`): each edge an input the op sends a gradient
   to, outside a bounded copy sum, whose backward rule reads only attained claims there. An attained term of a gradient
   summing several (a tensor's consumers, a parameter's uses: `terms`, `uses`) attains the sum only on its premise
   that the terms do not cancel (`summed`). Trusted: the nodes' fields (`gradNode`) except `grad`
   (`gradNode_route_sound`). Lean core only. -/
import TensorEngine.Rules.Exp

namespace TensorEngine.Core.Gradient

open TensorEngine.Rules

variable {α : Type}

/-- A group of `e` entries grows: some exponent is positive and none negative, so it has three entries from some scale on (`positivity.STRUCTURAL`'s `two entries`, `three centred entries`). -/
def grows (e : Exp) : Bool := e.any (fun p => decide (0 < p.2)) && e.all (fun p => decide (0 ≤ p.2))

/-- What the decision reads of an op: the tensors its rules read, its output, its parameter, whether its output is a
    loss input, whether its output's gradient is shown attained directly (the gradient route), per input whether its
    gradient edge is attained, and whether it attains its parameter's update from an attained output gradient, each
    with the premises (`α`) it reads; per input whether it sends a gradient there at all (`sends`) and whether it
    passes its parameter one (`live`). -/
structure Node (α : Type) where
  ins : List String
  out : String
  param : Option String
  loss : Bool
  grad : Option (List α)
  pass : List (Option (List α))
  attains : Option (List α)
  sends : List Bool
  live : Bool

/-- The outputs whose gradient may be nonzero: loss inputs, direct gradients, and inputs a node sends a gradient to
    from such an output (ops in graph order). -/
def reached (ns : List (Node α)) : List String :=
  ns.reverse.foldl (fun ts n => if ts.contains n.out then ts ++ (n.ins.zip n.sends).filterMap fun (t, s) =>
    if s then some t else none else ts) (ns.filterMap fun n => if n.loss || n.grad.isSome then some n.out else none)

/-- The terms tensor `t`'s gradient sums: its loss seed and each slot a node with a reached output sends one to. -/
def terms (ns : List (Node α)) (t : String) : Nat :=
  let live := reached ns
  (ns.map fun n => (if n.loss && n.out == t then 1 else 0) +
    if live.contains n.out then ((n.ins.zip n.sends).filter fun (u, s) => s && u == t).length else 0).sum

/-- The uses with a reached output passing parameter `p` a gradient: the terms its gradient sums. -/
def uses (ns : List (Node α)) (p : String) : Nat :=
  let live := reached ns
  (ns.filter fun n => n.param == some p && n.live && live.contains n.out).length

/-- The premises one attained term of a gradient summing `count` terms needs to attain the sum: none for one term,
    else `sum`'s, that the terms do not cancel (none: not stated). -/
def summed (count : Nat) (sum : Option (List α)) : Option (List α) :=
  if count ≤ 1 then some [] else sum

/-- The path to an input extends the selected path to this output, with the input's sum premise (`sum`). -/
def Node.passed (n : Node α) (via : List α) (sum : String → Option (List α)) : List (String × List α) :=
  (n.ins.zip n.pass).filterMap fun (t, edge) => do pure (t, via ++ (← edge) ++ (← sum t))

/-- Keep one complete witness at each read: a seed (a loss input, else a direct gradient) before the first attained
    path. `sum t`: the premise that tensor `t`'s gradient terms do not cancel, where stated. -/
def attained (sum : String → Option (List α)) (ns : List (Node α)) : List (String × List α) :=
  let sumAt := fun t => summed (terms ns t) (sum t)
  ns.reverse.foldl (fun ts n => match ts.lookup n.out with
    | some via => ts ++ n.passed via sumAt
    | none => ts) (ns.filterMap fun n =>
      ((if n.loss then sumAt n.out else none).map (n.out, ·)).orElse fun _ => n.grad.map (n.out, ·))

/-- Witness premises from a loss to one use of `p`, including that use's own reading and, for a parameter with several
    uses, `useSum p`: that its uses' gradient terms do not cancel. -/
def updateAttained (sum useSum : String → Option (List α)) (ns : List (Node α)) (p : String) : Option (List α) :=
  let ts := attained sum ns
  ns.findSome? fun n => do
    guard (n.param == some p)
    let use ← n.attains
    let via ← ts.lookup n.out
    let shared ← summed (uses ns p) (useSum p)
    pure (via ++ use ++ shared)

end TensorEngine.Core.Gradient
