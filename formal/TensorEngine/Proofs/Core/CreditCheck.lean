/- `#check_credits`: every entry of the credit table the verified core reads (`Generated/Credit.lean`,
   `Core/Credit.lean`) names theorems that exist, each stating exactly its claim's generated statement and using only
   `propext`, `Classical.choice` and `Quot.sound`. Run by the package root (`TensorEngine.lean`), which imports every
   claim's proofs. -/
import Lean
import TensorEngine.Generated.Credit

namespace TensorEngine.Core.CreditCheck

open Lean Elab Command

def standardAxioms : List Name := [``propext, ``Classical.choice, ``Quot.sound]

/-- Why `thm` is no proof of `statement` from the standard axioms (`none`: it is one). -/
def fault (thm statement : Name) : CommandElabM (Option String) := do
  let some info := (← getEnv).find? thm | return some s!"no declaration {thm}"
  let .thmInfo _ := info | return some s!"{thm} is not a theorem"
  if !info.type.isConstOf statement then return some s!"{thm} does not state {statement}"
  let axioms ← collectAxioms thm
  return (axioms.find? (!standardAxioms.contains ·)).map fun a => s!"{thm} uses the axiom {a}"

elab "#check_credits" : command => do
  for c in Generated.credits do
    for (thm, statement) in c.theorems do
      if let some why ← fault thm.toName statement.toName then
        throwError "credit table, {c.claim}: {why}"

end TensorEngine.Core.CreditCheck
