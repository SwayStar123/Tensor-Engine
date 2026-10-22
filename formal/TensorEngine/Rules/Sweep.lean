/- `solve.evaluate`'s propagation over a whole graph: `solve._propagate` (one forward sweep: each op's forward scale
   and its change per channel; a stream op's change is its stream's accumulated change S) and the loop around it that
   iterates S to a fixed point (at most `MAX_STREAM_ITERATIONS` = 20 sweeps). Lean core only (run by `rulecheck`'s
   `sweep` query, compared with solve by `tests/test_rulecheck_differential.py`).

   Tensors are numbered: the graph's inputs first (scale `1`, no change), then the ops' outputs in order. -/
import TensorEngine.Rules.Model

namespace TensorEngine.Rules

/-- A tensor's value in the sweep: forward scale and change per channel (shared, local, prop, prop_grown). -/
abbrev ChangeVal := Exp × Option Exp × Option Exp × Option Exp × Option Exp

/-- One op of a graph: the op, its input tensors' indices, its parameter's scales (zero-init and grown as
    `evaluate` sets them), its context (assumptions, resolved multiplier, exact input scale) and, for a stream op
    (`stream`, `residual`), the name of its stream (`graph.stream_of(out)`). -/
structure GOp where
  op : OpInfo
  inputs : List Nat
  p : Option ParamScales
  ctx : Ctx
  stream : Option String := none

/-- The streams' accumulated changes, by stream name, in insertion order (a Python dict; the value may be `None`). -/
abbrev Streams := List (String × (Option Exp × Option Exp))

/-- `d.get(k)` as presence: `some v` if the key is present (v may be `none`). -/
def Streams.find (S : Streams) (k : String) : Option (Option Exp × Option Exp) := (S.find? (·.1 == k)).map (·.2)

/-- `d[k] = v`: replace in place, or append. -/
def Streams.set (S : Streams) (k : String) (v : Option Exp × Option Exp) : Streams :=
  if S.any (·.1 == k) then S.map fun kv => if kv.1 == k then (k, v) else kv else S ++ [(k, v)]

/-- One op's forward terms' max and its four channels' delta terms (`_delta_terms`), on its inputs' values.
    `strict`: fail when a rule records a violated `require_le` (solve records an issue and goes on; the soundness
    theorems are about strict runs). -/
def nodeRun (strict : Bool) (op : OpInfo) (p : Option ParamScales) (ctx : Ctx) (vs : List ChangeVal) :
    Option (Exp × List Exp × List Exp × List Exp × List Exp) :=
  let xs := vs.map (·.1)
  match (forward op xs p ctx).run {}, (deltaChannels op xs (vs.map (·.2.1)) (vs.map (·.2.2.1))
      (vs.map (·.2.2.2.1)) (vs.map (·.2.2.2.2)) p ctx).run {} with
  | .ok (fts, fe), .ok ((tS, tL, tP, tG), de) =>
    if !strict || (fe.requires.all (fun b => b.1.le b.2) && de.requires.all (fun b => b.1.le b.2)) then
      (Exp.maxList fts).map fun f => (f, tS, tL, tP, tG)
    else none
  | _, _ => none

/-- One op of `_propagate`, given the previous sweep's streams `S`: a non-stream op's change is each channel's max;
    a stream op separately accumulates its init-map and grown-map terms and reads the preceding sweep's values. -/
def sweepOp (strict : Bool) (S : Streams) (st : List ChangeVal × Streams) (o : GOp) :
    Option (List ChangeVal × Streams) := do
  let (env, updated) := st
  let vs ← o.inputs.mapM (env[·]?)
  let (f, tS, tL, tP, tG) ← nodeRun strict o.op o.p o.ctx vs
  match o.stream with
  | none => pure (env ++ [(f, Exp.maxList tS, Exp.maxList tL, Exp.maxList tP, Exp.maxList tG)], updated)
  | some s =>
    let previous := (S.find s).getD (none, none)
    let current := (updated.find s).getD (none, none)
    let p := Exp.maxList (tP ++ previous.1.toList ++ current.1.toList)
    let g := Exp.maxList (tG ++ tS ++ tL ++ previous.2.toList ++ current.2.toList)
    let selected := (S.find s).getD (p, g)
    pure (env ++ [(f, none, none, selected.1, selected.2)], updated.set s (p, g))

/-- `_propagate`: one sweep over the ops from the inputs' values, given the previous streams `S`; returns every
    tensor's value and the updated streams. -/
def sweep (strict : Bool) (ops : List GOp) (env : List ChangeVal) (S : Streams) :
    Option (List ChangeVal × Streams) :=
  ops.foldlM (sweepOp strict S) (env, S)

/-- `evaluate`'s loop: sweep until the streams stop changing, at most `fuel` sweeps. Returns the last sweep's values,
    the streams (the fixed point, or after `fuel` sweeps the last update), whether it converged, and the number of
    sweeps. -/
def evaluateStreams (strict : Bool) (ops : List GOp) (env : List ChangeVal) : Nat → Streams → Nat →
    Option (List ChangeVal × Streams × Bool × Nat)
  | 0, S, k => some (env, S, false, k)
  | fuel + 1, S, k => do
    let (vals, U) ← sweep strict ops env S
    if U == S then pure (vals, S, true, k + 1)
    else if fuel == 0 then pure (vals, U, false, k + 1)
    else evaluateStreams strict ops env fuel U (k + 1)

def MAX_STREAM_ITERATIONS : Nat := 20

/-- The graph's inputs' values: scale `1`, no change. -/
def inputVals (n : Nat) : List ChangeVal := List.replicate n (Exp.one, none, none, none, none)

end TensorEngine.Rules
