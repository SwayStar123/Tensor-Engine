/- PROTOTYPE (docs/research/core_derive_scope.md), not for merge: the rulecheck model of `solve._propagate` iterated
   to its streams' fixed point (`Rules/Sweep.lean`), reached through the core library to time it against Python.
   `rulecheck <query>`: the `rulecheck` answer. `sweep-bench <k> <query>`: one parse, `k` evaluations (timing). -/
import TensorEngine.Core.AlgebraBench
import TensorEngine.Rules.Protocol

namespace TensorEngine.Core.SweepBench

open TensorEngine.Rules TensorEngine.Rules.Protocol

def fields (line : String) : Fields :=
  ((line.splitOn " ").filter (· ≠ "")).drop 1 |>.map fun t => match t.splitOn "=" with
    | k :: rest => (k, "=".intercalate rest)
    | [] => ("", "")

/-- The sweep query's evaluation `k` times on one parse; the summed sweep counts (so no run is dead code). -/
def bench (k : Nat) (line : String) : Except String String := do
  let f := fields line
  let enc := str f "ops" "-"
  let ops ← if enc == "-" then pure [] else (enc.splitOn ",").mapM parseGOp
  let nIn ← match (str f "n_in" "0").toNat? with
    | some n => pure n
    | none => throw "bad n_in"
  let cap ← match (str f "cap" (toString MAX_STREAM_ITERATIONS)).toNat? with
    | some n => pure n
    | none => throw "bad cap"
  let mut total := 0
  for i in [0:k] do
    match evaluateStreams (bool f "strict") ops (inputVals nIn) (if i == k + 1 then 0 else cap) [] 0 with
    | some (_, _, _, n) => total := total + n
    | none => throw "sweep failed"
  return s!"sweeps={total}"

def answer : List String → Except String String
  | ["rulecheck", line] => .ok (evalLine line)
  | ["sweep-bench", k, line] => match k.toNat? with
    | some n => bench n line
    | none => .error "bad count"
  | "algebra-bench" :: rest => AlgebraBench.answer rest
  | _ => .error "usage: rulecheck <query> | sweep-bench <k> <query> | algebra-bench <mode> <k> <lines>"

end TensorEngine.Core.SweepBench
