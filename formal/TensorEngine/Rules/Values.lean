/- A tensor's value in `solve.evaluate`'s sweep (forward scale and change per channel) and the streams'
   accumulated changes. Lean core only. -/
import TensorEngine.Rules.Exp

namespace TensorEngine.Rules

/-- A tensor's value in the sweep: forward scale and change per channel (shared, local, prop, prop_grown; `none`: no
    change). -/
abbrev ChangeVal := Exp × Option Exp × Option Exp × Option Exp × Option Exp

/-- A stream's accumulated change per propagated channel (prop, prop_grown; `none`: no change). -/
abbrev StreamVal := Option Exp × Option Exp

/-- The streams' accumulated changes, by stream name, in insertion order (a Python dict). -/
abbrev Streams := List (String × StreamVal)

/-- `d.get(k)` as presence: `some v` if the key is present. -/
def Streams.find (S : Streams) (k : String) : Option StreamVal := (S.find? (·.1 == k)).map (·.2)

/-- `d[k] = v`: replace in place, or append. -/
def Streams.set (S : Streams) (k : String) (v : StreamVal) : Streams :=
  if S.any (·.1 == k) then S.map fun kv => if kv.1 == k then (k, v) else kv else S ++ [(k, v)]

def MAX_STREAM_ITERATIONS : Nat := 20

/-- The graph's inputs' values: scale `1`, no change. -/
def inputVals (n : Nat) : List ChangeVal := List.replicate n (Exp.one, none, none, none, none)

end TensorEngine.Rules
