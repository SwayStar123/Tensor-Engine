/- Structural coverage of an input member by a selected output member. A whole additive
   reduction can free the member coordinate; failure of point locality alone cannot. -/
import TensorEngine.Core.Term

namespace TensorEngine.Core.Term.Member

/-- An edge to an operand, with true precisely for a full additive binding of l.
    The member query encodes an ungrouped mean as a sum (its divisor is constant). -/
def edges (t : Term) (l : Nat) : Node → List (Nat × Bool)
  | .co _ f args =>
    if ["add", "sub", "mul", "div", "sq", "sqrt", "rsqrt", "neg", "exp"].contains f
    then args.map (·, false) else []
  | .red _ over a true => [(a, over.contains l && (node t a).labels.contains l)]
  | .ein ls args => args.map fun a => (a, !ls.contains l && (node t a).labels.contains l)
  | _ => []

/-- A path to input i, crossing a whole binding unless a user has already freed l. -/
def reaches (t : Term) (i l : Nat) : Nat → Nat → Bool → Bool
  | 0, _, _ => false
  | fuel + 1, n, freed => match node t n with
    | .input j ls => i == j && ls.contains l && freed
    | other => (edges t l other).any fun (a, bind) =>
        a < n && reaches t i l fuel a (freed || bind)

/-- Do not infer exposure through a possible mask or data-dependent choice. -/
def covers (t : Term) (i l : Nat) : Bool :=
  t.nodes.all (fun n => match n with
    | .sel .. | .pred .. | .co _ "where" _ | .masked | .draw _ | .table .. => false
    | _ => true) && reaches t i l t.nodes.size t.root false

end TensorEngine.Core.Term.Member
