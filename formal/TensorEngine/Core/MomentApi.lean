/- The Gaussian half-line moment op's protocol (`Core/Api.lean` dispatches `moment` here; `Core/Moment.lean` decides).

   `moment <term>` answers `<mid> <k> <num_0> <den_0> … <num_(k-1)> <den_(k-1)>`: `mid` is 1 when the term's value at 0
   is the mean of its one-sided limits (its moments then hold at variance 0 too), then the moment list `m` of
   E t(Z) = Σ m_j τ^j κ_j, Z ~ N(0, τ²). A term is prefix: `var`, `const <num> <den>`, `relu`, `abs`,
   `leaky <num> <den>`, `reluD`, `sign`, `add <t> <t>`, `mul <t> <t>`, `neg <t>` or `pow <t> <n>`. Numbers are
   canonical decimal, fractions reduced with positive denominator (`Proofs/Core/MomentApi.lean`, `run_ok_iff`). -/
import TensorEngine.Core.Moment
import TensorEngine.Core.Protocol

namespace TensorEngine.Core.MomentApi

open TensorEngine.Core.Protocol TensorEngine.Core.Moment

/-- Prefix tokens before a suffix, linear even for left-nested terms. -/
def emit : Term → List String → List String
  | .var, ts => "var" :: ts
  | .const q, ts => "const" :: toString q.num :: toString q.den :: ts
  | .relu, ts => "relu" :: ts
  | .abs, ts => "abs" :: ts
  | .leaky q, ts => "leaky" :: toString q.num :: toString q.den :: ts
  | .reluD, ts => "reluD" :: ts
  | .sign, ts => "sign" :: ts
  | .add a b, ts => "add" :: emit a (emit b ts)
  | .mul a b, ts => "mul" :: emit a (emit b ts)
  | .neg a, ts => "neg" :: emit a ts
  | .pow a n, ts => "pow" :: emit a (toString n :: ts)

/-- The request sent by `core.half_line_moments`. -/
def encode (t : Term) : List String := "moment" :: emit t []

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

/-- The reply format read by Python, applied to the decider's results. -/
def printed (mid : Bool) (m : List Rat) : String :=
  " ".intercalate ((if mid then "1" else "0") :: toString m.length ::
    m.flatMap fun q => [toString q.num, toString q.den])

def run : Parser String := do
  let ts ← get
  let op ← token
  if op != "moment" then throw s!"unknown op '{op}'"
  let t ← term ts.length
  if !(← get).isEmpty then throw "trailing input"
  -- `rat` and `nat` alone also read e.g. 2/4 and 01.
  if ts != encode t then throw "noncanonical number"
  pure (printed t.norm.mid (moments t))

end TensorEngine.Core.MomentApi
