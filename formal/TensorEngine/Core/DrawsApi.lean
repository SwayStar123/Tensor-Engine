/- The draw decisions' protocol (`Core/Api.lean` dispatches `draws.*` here; `tensor_engine/draws.py` writes them).

   Tokens: ids (sources, dims) are tokens without whitespace; a rational is `<num> <den>`, a bit `0` / `1`, an id
   list `<k> <id>…`. A frame dim is `<id> <base | _> <fixed>`; a frame `<k> <dim>… <block lo> <block hi> <gathered
   ids> <layout ids>`; a piece `<frame> <k> (<lo> <hi>)… <k> (<lo> <hi>)… <own> <via> <coupled 0-3> <k> <axis>…
   <k> <repeat>…` (region, image), its via `_` or `<k> (<id> <odd>)…`; a lineage `<k> (<source> <k> <piece>…)…`.

   Ops, each answering `true` / `false`: `draws.distinct <lineage> <k> (<extent | _>)… <k> <axis>… <k> <free>…
   <zero mean> <pretrained ids> <undetermined ids>`; `draws.copies <lineage> <k> <axis>… <undetermined ids>`;
   `draws.disjoint <by uses> <lineage> <lineage> <undetermined ids>`; `draws.fresh <param> <k> <ids | _>…
   <undetermined ids>`. A lineage (an input's ids) not recorded is `_`: the op answers `false`. -/
import TensorEngine.Core.Draws
import TensorEngine.Core.ReadsApi

namespace TensorEngine.Core.DrawsApi

open TensorEngine.Core.Protocol TensorEngine.Core.Draws
open TensorEngine.Core.ReadsApi (bit rat)

def ids : Parser (List String) := do repeatP token (← nat)

/-- A value, or `_`: none (unknown, not recorded). -/
def recorded {α : Type} (p : Parser α) : Parser (Option α) := do
  match ← get with
  | "_" :: ts => set ts; pure none
  | _ => some <$> p

def iv : Parser Iv := do
  let lo ← rat
  pure (lo, ← rat)

def fdim : Parser FDim := do
  let id ← token
  let base ← recorded nat
  if base == some 0 then throw "a zero base size"
  pure ⟨id, base, ← bit⟩

def frame : Parser Frame := do
  let dims ← repeatP fdim (← nat)
  let block ← iv
  let gathered ← ids
  pure ⟨dims, block, gathered, ← ids⟩

def via : Parser (Option (List (String × Bool))) :=
  recorded do repeatP (do let s ← token; pure (s, ← bit)) (← nat)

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
      let L ← recorded lineage
      let ns ← repeatP (recorded nat) (← nat)
      let axes ← repeatP nat (← nat)
      let free ← repeatP nat (← nat)
      let zeroMean ← bit
      let pretrained ← ids
      let und ← ids
      pure (L.any (distinct · ns axes free zeroMean pretrained und))
  | "draws.copies" => do
      let L ← recorded lineage
      let axes ← repeatP nat (← nat)
      let und ← ids
      pure (L.any (copies · axes und))
  | "draws.disjoint" => do
      let byUses ← bit
      let La ← recorded lineage
      let Lb ← recorded lineage
      let und ← ids
      pure (match La, Lb with
        | some La, some Lb => disjoint byUses La Lb und
        | _, _ => false)
  | "draws.fresh" => do
      let param ← token
      let inputs ← repeatP (recorded ids) (← nat)
      let und ← ids
      pure (match inputs.mapM id with
        | some inputs => fresh param inputs und
        | none => false)
  | t => throw s!"unknown op '{t}'"

def run : Parser String := do
  let answer ← op
  if !(← get).isEmpty then throw "trailing input"
  pure (toString answer)

end TensorEngine.Core.DrawsApi
