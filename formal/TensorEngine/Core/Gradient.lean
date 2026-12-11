/- The update-attainment decision of a certificate's ops (`Core/Attained.lean` builds its nodes; `Proofs/Core/Gradient.lean`
   proves a parameter it shows attained is reached along the nodes' edges). A parameter's update is attained
   (`solve.unattained_gradients`' strong set) where one of its uses lies on a chain of attained gradient edges from a
   loss input: each edge an input the op sends a gradient to, outside a bounded copy sum, whose backward rule reads
   only attained claims there. Trusted: the nodes' fields (`gradNode`). Lean core only. -/

namespace TensorEngine.Core.Gradient

/-- What the decision reads of an op: the tensors its rules read, its output, its parameter, whether its output is a
    loss input, per input whether its gradient edge is attained, and whether it attains its parameter's update from an
    attained output gradient. -/
structure Node where
  ins : List String
  out : String
  param : Option String
  loss : Bool
  pass : List Bool
  attains : Bool

/-- The inputs an attained gradient at `n`'s output reaches. -/
def Node.passed (n : Node) : List String :=
  (n.ins.zip n.pass).filterMap fun (t, b) => if b then some t else none

/-- The tensors whose gradient is attained: the loss inputs, then, over the ops in reverse, each attained output's
    passed inputs. -/
def attained (ns : List Node) : List String :=
  ns.reverse.foldl (fun ts n => if ts.contains n.out then ts ++ n.passed else ts)
    (ns.filterMap fun n => if n.loss then some n.out else none)

/-- Parameter `p`'s update is attained: some use of it attains it from an attained output gradient. -/
def updateAttained (ns : List Node) (p : String) : Bool :=
  let ts := attained ns
  ns.any fun n => n.param == some p && n.attains && ts.contains n.out

end TensorEngine.Core.Gradient
