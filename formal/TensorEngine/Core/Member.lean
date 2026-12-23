/- Structural coverage of an input member by a selected output member. A whole additive
   reduction can free the member coordinate; failure of point locality alone cannot. -/
import TensorEngine.Core.Term

namespace TensorEngine.Core.Term.Member

/-- An edge to an operand, with true precisely for a full additive binding of l.
    The member query encodes an ungrouped mean as a sum (its divisor is constant). -/
def edges (t : Term) (l : Nat) : Node → List (Nat × Bool)
  | .co _ f args =>
    if ["add", "sub", "mul", "div", "sq", "sqrt", "sqrt0", "clamp", "rsqrt", "neg", "exp"].contains f
    then args.map (·, false) else []
  | .red _ over a true => [(a, over.contains l && (node t a).labels.contains l)]
  | .ein ls args => args.map fun a => (a, !ls.contains l && (node t a).labels.contains l)
  | _ => []

/-- Each DAG node has two entries, before and after a whole binding frees l.
    Store the answers, not thunks: shared numerators otherwise duplicate the search. -/
abbrev Paths := Array (Bool × Bool)

def reaches (paths : Paths) (n : Nat) (freed : Bool) : Bool :=
  let pair := paths[n]?.getD (false, false)
  if freed then pair.2 else pair.1

def next (t : Term) (i l : Nat) (paths : Paths) (freed : Bool) : Bool :=
  match node t paths.size with
  | .input j ls => i == j && ls.contains l && freed
  | other => (edges t l other).any fun (a, bind) => reaches paths a (freed || bind)

def extend (t : Term) (i l : Nat) (paths : Paths) : Paths :=
  paths.push (next t i l paths false, next t i l paths true)

def table (t : Term) (i l : Nat) : Nat → Paths
  | 0 => #[]
  | k + 1 => extend t i l (table t i l k)

/-- Do not infer exposure through a possible mask or data-dependent choice. -/
def covers (t : Term) (i l : Nat) : Bool :=
  t.nodes.all (fun n => match n with
    | .sel .. | .pred .. | .co _ "where" _ | .masked | .draw _ | .table .. => false
    | _ => true) && reaches (table t i l t.nodes.size) t.root false

end TensorEngine.Core.Term.Member
