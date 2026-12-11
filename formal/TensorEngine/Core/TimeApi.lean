/- The onset recurrence's ops (`Core/Api.lean` dispatches `time.*` here; `Core/TimeStep.lean` computes).

   Tokens as in `Core/Api.lean` (a scale: `Core/ScaleCodec.lean`; every scale here must be well formed). `_` is none
   for an optional int, rational or scale. A step description is `<degree num den> <damped> <matched 0|1> <mu> <sized>
   <eps>`, a parameter `<step description> <onset> <stepping 0|1> <moved>`, the parameters `<n> (<name> <parameter>)…`
   with distinct names. A key is `<name> <copy 0|1>`; readings, or a state's grown or history orders, are `<n> (<key>
   <scale>)…`, an absent key none.

   Ops: `time.class <K> <parameters> <readings>…` (the readings of steps 1 … K+1) answers `true` / `false`
   (`staircaseClass`); `time.round <k> <parameters> <readings> <grown> <history>` answers the state after step `k`
   (`round`), its grown, history and update orders in that encoding, a key with no order left out. -/
import TensorEngine.Core.ScaleCodec
import TensorEngine.Core.TimeStep

namespace TensorEngine.Core.TimeApi

open TensorEngine.Core.Protocol TensorEngine.Core.Time TensorEngine.Core.ScaleCodec

def optional {α : Type} (p : Parser α) : Parser (Option α) := do
  match ← get with
  | "_" :: ts => set ts; pure none
  | _ => some <$> p

def wfScale : Parser Scale := do
  let s ← scale
  if s.wf then pure s else throw "a malformed scale"

def name : Parser String := do StateT.lift (unescape (← token))

def stepDesc : Parser StepDesc := do
  let degree ← rat
  let damped ← optional rat
  let matched ← flag
  let mu ← wfScale
  let sized ← wfScale
  let eps ← optional wfScale
  pure { degree, damped, matched, mu, sized, eps }

def param : Parser Param := do
  let desc ← stepDesc
  let onset ← optional nat
  let stepping ← flag
  let moved ← optional nat
  pure { desc, onset, stepping, moved }

def params : Parser (List (String × Param)) := do
  let table ← repeatP (do pure (← name, ← param)) (← nat)
  if (table.map (·.1)).eraseDups.length != table.length then throw "a repeated parameter"
  pure table

def key (names : List String) : Parser Key := do
  let n ← name
  if !names.contains n then throw s!"unknown parameter '{n}'"
  match ← token with
  | "0" => pure (n, 0)
  | "1" => pure (n, 1)
  | t => throw s!"expected a copy 0 or 1, got '{t}'"

def orders (names : List String) : Parser (Key → Option Scale) := do
  let entries ← repeatP (do pure (← key names, ← wfScale)) (← nat)
  if (entries.map (·.1)).eraseDups.length != entries.length then throw "a repeated key"
  pure fun q => (entries.find? (·.1 == q)).map (·.2)

def showOrders (names : List String) (f : Key → Option Scale) : String :=
  let entries := (copies names).filterMap fun q => (f q).map (q, ·)
  " ".intercalate (toString entries.length :: entries.flatMap fun (q, s) => [escape q.1, toString q.2.val, showScale s])

def showState (names : List String) (x : State) : String :=
  " ".intercalate [showOrders names x.grown, showOrders names x.history, showOrders names x.update]

def run : Parser String := do
  let op ← token
  let answer ← match op with
    | "time.class" => do
      let K ← nat
      let table ← params
      let names := table.map (·.1)
      let steps ← repeatP (orders names) (K + 1)
      let rs := fun k => if 1 ≤ k then steps.getD (k - 1) fun _ => none else fun _ => none
      StateT.lift ((staircaseClass (fun n => (table.lookup n).getD default) names K rs).map toString)
    | "time.round" => do
      let k ← nat
      let table ← params
      let names := table.map (·.1)
      let r ← orders names
      let grown ← orders names
      let history ← orders names
      StateT.lift ((round (fun n => (table.lookup n).getD default) names k r ⟨grown, history, fun _ => none⟩).map
        (showState names))
    | _ => throw s!"unknown op '{op}'"
  if !(← get).isEmpty then throw "trailing input"
  pure answer

end TensorEngine.Core.TimeApi
