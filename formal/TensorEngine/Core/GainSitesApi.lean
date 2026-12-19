import TensorEngine.Core.GainSites
import TensorEngine.Core.TermEvalApi

namespace TensorEngine.Core.GainSites
open Term Protocol

def axes (ls : List Nat) := ",".intercalate (ls.map toString)

def describe (r : Row) : String :=
  let f := match r.forward with
    | none => "-"
    | some (.product ls _) => "p:" ++ axes ls
    | some (.reduce ls _ m) => (if m then "m:" else "s:") ++ axes ls
  let edges := r.sends.map fun e =>
    let k := match e.pull with
      | .product _ => "p"
      | .deriv .. => "d"
      | .scatter .. => "x"
      | .winners => "w"
      | .broadcast .. => "b"
    s!"{k}{e.target}:{axes e.over}"
  "/".intercalate (f :: edges)

def lead : Parser Lead := return ⟨← rat, ← rat⟩

def query : Parser String := do
  let task ← token
  if task == "exposure" then
    let some k := independent (← flag) (← repeatP ids (← nat)) | return "?"
    return toString k
  if task == "gain" then
    let gs ← repeatP (do
      let g := gainPower (← rat) (← rat)
      pure s!"{g.num}/{g.den}") (← nat)
    return ",".intercalate gs
  let t ← Valued.parse
  if task == "loop" then
    let some r := loop t | return "?"
    let output := (r.read.map toString).getD "-"
    let rows := " ".intercalate ((trace t).toList.map describe)
    return s!"{r.state} {r.step} {output} {r.carry} {r.write}|{rows}"
  if task == "mix" then
    let i ← nat
    if !admitted t then return "?"
    let some r := mix t i | return "?"
    return s!"{r.held}:{axes r.over}"
  if task == "own" then
    let s : Source := ⟨(← repeatP lead (← nat)).toArray, ← lead⟩
    if !admitted t then return "?"
    let some r := own t s | return "?"
    return s!"{r.power.num} {r.power.den} {r.coeff.num} {r.coeff.den}"
  unless task == "sites" do throw "unknown task"
  if !admitted t then return "?"
  return " ".intercalate ((trace t).toList.map describe)

@[export te_gain_call]
def request (s : String) : String :=
  match (do
      unless (← Protocol.token) == "gain.sites" do throw "unknown request"
      let reply ← query
      unless (← get).isEmpty do throw "trailing data"
      return reply : Protocol.Parser String).run' (Protocol.tokens s) with
  | .ok r => "ok " ++ r
  | .error e => "error " ++ e

end TensorEngine.Core.GainSites
