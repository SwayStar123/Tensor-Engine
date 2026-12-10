/- The draw ops' protocol (`Core/Api.lean` dispatches `draws.*` here; `tensor_engine/draws.py` writes them).

   A bit is `0` / `1`, a count `<k> (<num> <den>)…` (its exponents). A graph is `<n> <node>…`; a node
   `<k> <draw>… <random> <zero> <op>`; an op `_` or `o <count> <k> <arg>… <k> <slot>… <sum> <affine> <zeroSum>
   <zeroAffine> <param>`; a parameter `_` or `p <draw> <drawn> <mapped> <linear> <count> <random> <zero>`; a term
   `v <node>` (its value) or `w <node>` (its op's parameter term). Ops, each answering `true` / `false`:
   `draws.apart <streamed> <k> (<k> <source>…)…`, `draws.private <graph> <node> <k> <reader>…`,
   `draws.fresh <graph> <gaussian> <k> (<k> <term>…)…`. -/
import TensorEngine.Core.Draws
import TensorEngine.Core.Protocol

namespace TensorEngine.Core.DrawsApi

open TensorEngine.Core.Protocol TensorEngine.Core.Draws

def bit : Parser Bool := do
  match ← token with
  | "0" => pure false
  | "1" => pure true
  | t => throw s!"expected 0 or 1, got '{t}'"

def nats : Parser (List Nat) := do repeatP nat (← nat)

def count : Parser (List Rat) := do
  repeatP (do
    let num ← int
    let den ← nat
    if den == 0 then throw "a zero denominator"
    pure (mkRat num den)) (← nat)

def param : Parser (Option Param) := do
  match ← token with
  | "_" => pure none
  | "p" => do
    let draw ← nat
    let drawn ← bit
    let mapped ← bit
    let linear ← bit
    let dims ← count
    let random ← bit
    pure (some ⟨draw, drawn, mapped, linear, dims, random, ← bit⟩)
  | t => throw s!"expected a parameter, got '{t}'"

def op : Parser (Option Op) := do
  match ← token with
  | "_" => pure none
  | "o" => do
    let c ← count
    let args ← nats
    let linear ← nats
    let sum ← bit
    let affine ← bit
    let zeroSum ← bit
    let zeroAffine ← bit
    pure (some ⟨c, args, linear, sum, affine, zeroSum, zeroAffine, ← param⟩)
  | t => throw s!"expected an op, got '{t}'"

def node : Parser Node := do
  let reads ← nats
  let random ← bit
  let zero ← bit
  pure ⟨reads, random, zero, ← op⟩

def graph : Parser Graph := do pure (← repeatP node (← nat)).toArray

def term : Parser Term := do
  match ← token with
  | "v" => (Term.mk · false) <$> nat
  | "w" => (Term.mk · true) <$> nat
  | t => throw s!"expected a term, got '{t}'"

def run : Parser String := do
  let answer ← match ← token with
    | "draws.apart" => do
      let s ← nat
      pure (apart s [] (← repeatP nats (← nat)))
    | "draws.private" => do
      let g ← graph
      let k ← nat
      pure (isPrivate g k (← nats))
    | "draws.fresh" => do
      let g ← graph
      let gaussian ← bit
      pure (freshSum g gaussian (← repeatP (do repeatP term (← nat)) (← nat)))
    | t => throw s!"unknown op '{t}'"
  if !(← get).isEmpty then throw "trailing input"
  pure (toString answer)

end TensorEngine.Core.DrawsApi
