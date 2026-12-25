/- What a term's program adds: whether two terms of its inputs or parameter meet outside a product (they may cancel),
   and whether it is the bare sum the uncorrelated-addends rule reads (`Cert.uncorrelatedSum`). -/
import TensorEngine.Core.ScalarTerm

namespace TensorEngine.Core.Scalar

/-- Per node, whether it reads an input or the parameter. -/
def Program.dependent (p : Program) : Array Bool :=
  p.nodes.foldl (init := #[]) fun st n => st.push <| match n.op with
    | .input .. | .param .. => true
    | _ => n.args.any (st.getD · true)

/-- Some node joins two input- or parameter-dependent terms other than by a product, a contraction or a
    concatenation: a sum in any form (a difference, an interpolation, a weighted or nested sum, x - mean x), whose
    terms may cancel. -/
def Program.joins (p : Program) : Bool :=
  let dep := p.dependent
  p.nodes.any fun n => match n.op with
    | .co "mul" | .co "div" | .sharedMul | .ein | .cat => false
    | _ => ((n.args.filter (dep.getD · true)).length > 1 : Bool)

/-- The program is one `add` of distinct inputs and the parameter, each in the output's coordinates (the parameter in
    any of them): constant unit weights, each term its own addend. -/
def Program.addends (p : Program) : Bool :=
  let nodes := p.nodes.toArray
  let out := p.labels.getD (nodes.size - 1) []
  match nodes[nodes.size - 1]? with
  | some ⟨.co "add", args⟩ => args.length > 1 && args.eraseDups.length == args.length && args.all fun i =>
      match nodes[i]? with
      | some ⟨.input .., _⟩ => p.labels.getD i [] == out
      | some ⟨.param .., _⟩ => true
      | _ => false
  | _ => false

end TensorEngine.Core.Scalar
