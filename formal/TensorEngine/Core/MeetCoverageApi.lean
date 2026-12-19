import TensorEngine.Core.MeetCoverage
import TensorEngine.Core.TermEvalApi

namespace TensorEngine.Core.Term.MeetCoverage
open TensorEngine.Core.Protocol

/-- Node operands are the Term wire's, plus first-winner eligibility / differential edges.
    Movement and callback internals may be opaque: no coordinate preservation is consumed. -/
def parse : Parser Program := do
  let ports ← nat
  let keys ← nat
  let effective ← flag
  let features ← repeatP flag (← nat)
  let ns ← repeatP (do
    let n ← ReadsApi.node
    let v ← Val.parse
    let resources ← ids
    pure (n, v, resources, ← ids)) (← nat)
  let t : Term := ⟨#[], (ns.map (·.1)).toArray, ← nat, []⟩
  return ⟨⟨t, (ns.map (·.2.1)).toArray⟩, keys, ports, (ns.map (·.2.2.1)).toArray,
    (ns.map (·.2.2.2)).toArray, features.toArray, effective⟩

def render (s : Site) : String :=
  let mix := match s.mixture with
    | none => "-"
    | some r => s!"{r.axis},{r.value},{r.weight},{r.logits}"
  let mode := match s.horizon with
    | .none => "-"
    | .layer => "L"
    | .memory => if s.effective then "E" else "M"
  let over := ",".intercalate (s.over.map toString)
  s!"{s.sources}:{s.feature.toNat}:{s.position.toNat}:{mode}:{mix}:{over}"

def query : Parser String := do
  let some r := analyse (← parse) | return "?"
  let ps := fun (xs : List (Nat × Nat)) => " ".intercalate (xs.map fun (i,j) => s!"{i},{j}")
  return "|".intercalate [ps r.possible, ps r.across, s!"{r.along},{r.layers},{r.means}",
    " ".intercalate (r.sites.toList.map render)]


/-- Standalone first-pass test entry point, before Queries imports this parser. -/
@[export te_meet_call]
def request (s : String) : String :=
  match (do
      unless (← Protocol.token) == "reads.coverage" do throw "unknown request"
      let reply ← query
      unless (← get).isEmpty do throw "trailing data"
      return reply : Protocol.Parser String).run' (Protocol.tokens s) with
  | .ok r => "ok " ++ r
  | .error e => "error " ++ e
end TensorEngine.Core.Term.MeetCoverage
