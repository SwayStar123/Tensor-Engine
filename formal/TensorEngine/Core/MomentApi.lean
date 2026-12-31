/- The Gaussian half-line moment op's protocol (`Core/Api.lean` dispatches `moment` here; `Core/Moment.lean` decides).

   `moment <term>` answers `<mid> <k> <num_0> <den_0> … <num_(k-1)> <den_(k-1)>`: `mid` is 1 when the term's value at 0
   is the mean of its one-sided limits (its moments then hold at variance 0 too), then the moment list `m` of
   E t(Z) = Σ m_j τ^j κ_j, Z ~ N(0, τ²). A term is prefix: `var`, `const <num> <den>`, `relu`, `abs`,
   `leaky <num> <den>`, `reluD`, `sign`, `add <t> <t>`, `mul <t> <t>`, `neg <t>` or `pow <t> <n>`. -/
import TensorEngine.Core.Moment
import TensorEngine.Core.Protocol

namespace TensorEngine.Core.MomentApi

open TensorEngine.Core.Protocol TensorEngine.Core.Moment

/-- A term, from a token budget that bounds its depth. -/
def term : Nat → Parser Term
  | 0 => throw "a term is too deep"
  | fuel + 1 => do
    match ← token with
    | "var" => pure .var
    | "const" => .const <$> rat
    | "relu" => pure .relu
    | "abs" => pure .abs
    | "leaky" => .leaky <$> rat
    | "reluD" => pure .reluD
    | "sign" => pure .sign
    | "add" => .add <$> term fuel <*> term fuel
    | "mul" => .mul <$> term fuel <*> term fuel
    | "neg" => .neg <$> term fuel
    | "pow" => .pow <$> term fuel <*> nat
    | t => throw s!"expected a term, got '{t}'"

/-- The answer for a term. -/
def reply (t : Term) : String :=
  let m := moments t
  " ".intercalate ((if t.norm.mid then "1" else "0") :: toString m.length ::
    m.flatMap fun q => [toString q.num, toString q.den])

def run : Parser String := do
  let op ← token
  if op != "moment" then throw s!"unknown op '{op}'"
  let t ← term (← get).length.succ
  if !(← get).isEmpty then throw "trailing input"
  pure (reply t)

end TensorEngine.Core.MomentApi
