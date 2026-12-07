/- The mean-zero op's protocol (`Core/Api.lean` dispatches `meanzero.*` here, `tensor_engine/write_parity.py` writes
   it).

   `meanzero.certify <k> <node>… <target> <k> <node index>… <k> (<k> <key>…)…`: the graph, the target, the
   conditioning nodes and the candidate key sets; answers `zero`, `odd <k> <key>…` or `none` (`certify`). A node is
   `k <key>`, `z`, `t` or `o <k> <input>… <k> <position>… <k> (<k> <position>…)… <total 0|1>`; a key is a token
   without whitespace. -/
import TensorEngine.Core.MeanZero
import TensorEngine.Core.Protocol

namespace TensorEngine.Core.MeanZeroApi

open TensorEngine.Core.Protocol TensorEngine.Core.MeanZero

def nats : Parser (List Nat) := do repeatP nat (← nat)

def node : Parser Node := do
  match ← token with
  | "k" => .key <$> token
  | "z" => pure .zero
  | "t" => pure .top
  | "o" =>
      let ins ← nats
      let odd ← nats
      let joint ← repeatP nats (← nat)
      match ← token with
      | "0" => pure (.op ins odd joint false)
      | "1" => pure (.op ins odd joint true)
      | t => throw s!"expected 0 or 1, got '{t}'"
  | t => throw s!"expected a node, got '{t}'"

def run : Parser String := do
  match ← token with
  | "meanzero.certify" =>
      let g ← repeatP node (← nat)
      let t ← nat
      let cs ← nats
      let ks ← repeatP (do repeatP token (← nat)) (← nat)
      if !(← get).isEmpty then throw "trailing input"
      pure (match certify g t cs ks with
        | .zero => "zero"
        | .odd ks => s!"odd {ks.length} {" ".intercalate ks}"
        | .none => "none")
  | t => throw s!"unknown op '{t}'"

end TensorEngine.Core.MeanZeroApi
