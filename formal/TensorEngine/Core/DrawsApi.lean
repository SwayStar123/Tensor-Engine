/- The draw decisions' protocol (`Core/Api.lean` dispatches `draws.*` here; `tensor_engine/draws.py` writes them).

   Tokens: ids (sources, dims) are tokens without whitespace; a rational is `<num> <den>`, a bit `0` / `1`, an id
   list `<k> <id>…`. A frame dim is `<id> <base | _> <fixed>`; a frame `<k> <dim>… <block lo> <block hi> <gathered
   ids> <layout ids>`; a piece `<frame> <k> (<lo> <hi>)… <k> (<lo> <hi>)… <own> <via> <coupled 0-3> <k> <axis>…
   <k> <repeat>…` (region, image), its via `_` or `<k> (<id> <odd>)…`; a lineage `<k> (<source> <k> <piece>…)…`.

   Ops, each answering `true` / `false`: `draws.distinct <lineage> <k> (<extent | _>)… <k> <axis>… <k> <free>…
   <zero mean> <pretrained ids> <undetermined ids>`; `draws.copies <lineage> <k> <axis>… <undetermined ids>`;
   `draws.disjoint <lineage> <lineage> <undetermined ids>`; `draws.fresh <param> <k> <ids>… <undetermined ids>`. -/
import TensorEngine.Core.Draws
import TensorEngine.Core.ReadsApi

namespace TensorEngine.Core.DrawsApi

open TensorEngine.Core.Protocol TensorEngine.Core.Draws
open TensorEngine.Core.ReadsApi (bit rat)

def ids : Parser (List String) := do repeatP token (← nat)

def optNat : Parser (Option Nat) := do
  match ← get with
  | "_" :: ts => set ts; pure none
  | _ => some <$> nat

def iv : Parser Iv := do
  let lo ← rat
  pure (lo, ← rat)

def fdim : Parser FDim := do
  let id ← token
  let base ← optNat
  if base == some 0 then throw "a zero base size"
  pure ⟨id, base, ← bit⟩

def frame : Parser Frame := do
  let dims ← repeatP fdim (← nat)
  let block ← iv
  let gathered ← ids
  pure ⟨dims, block, gathered, ← ids⟩

def via : Parser (Option (List (String × Bool))) := do
  match ← get with
  | "_" :: ts => set ts; pure none
  | _ => some <$> repeatP (do let s ← token; pure (s, ← bit)) (← nat)

def coupling : Parser Coupling := do
  match ← nat with
  | 0 => pure .none
  | 1 => pure .scaled
  | 2 => pure .normed
  | 3 => pure .centred
  | n => throw s!"expected a coupling 0-3, got {n}"

def piece : Parser Piece := do
  let F ← frame
  let region ← repeatP iv (← nat)
  let image ← repeatP iv (← nat)
  let own ← bit
  let v ← via
  let c ← coupling
  let axes ← repeatP nat (← nat)
  pure ⟨F, region, image, own, v, c, axes, ← repeatP nat (← nat)⟩

def lineage : Parser Lineage := do repeatP (do let s ← token; pure (s, ← repeatP piece (← nat))) (← nat)

def op : Parser Bool := do
  match ← token with
  | "draws.distinct" =>
      let L ← lineage
      let ns ← repeatP optNat (← nat)
      let axes ← repeatP nat (← nat)
      let free ← repeatP nat (← nat)
      let zeroMean ← bit
      let pretrained ← ids
      pure (distinct L ns axes free zeroMean pretrained (← ids))
  | "draws.copies" => do
      let L ← lineage
      let axes ← repeatP nat (← nat)
      pure (copies L axes (← ids))
  | "draws.disjoint" => do
      let La ← lineage
      let Lb ← lineage
      pure (disjoint La Lb (← ids))
  | "draws.fresh" => do
      let param ← token
      let inputs ← repeatP ids (← nat)
      pure (fresh param inputs (← ids))
  | t => throw s!"unknown op '{t}'"

def run : Parser String := do
  let answer ← op
  if !(← get).isEmpty then throw "trailing input"
  pure (toString answer)

end TensorEngine.Core.DrawsApi
