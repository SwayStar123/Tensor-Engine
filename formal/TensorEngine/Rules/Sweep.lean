/- `solve.evaluate`'s propagation over a whole graph: each op's forward scale and its change per channel.
   A stream op's change is its stream's accumulated change S. The loop
   iterates S to a fixed point (at most `MAX_STREAM_ITERATIONS` sweeps, passed in). The copies' deviations a
   hyper_residual reads are solve's, passed per op in the query, not derived here. Lean core only (run by `rulecheck`'s
   `sweep` query, compared with solve by `tests/test_rulecheck_differential.py`).

   Tensors are numbered: the graph's inputs first (scale `1`, no change), then the ops' outputs in order. -/
import TensorEngine.Rules.Graph
import TensorEngine.Rules.Model
import TensorEngine.Rules.Values

namespace TensorEngine.Rules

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

/-- A stream's new value (`_propagate`): its init-map (prop) candidates are the op's prop terms and the stream's prop
    value in `prev` (the previous sweep) and `cur` (this sweep so far); its grown-map (prop_grown) candidates are the
    op's prop_grown, shared and local terms and the two prop_grown values. -/
def streamUpdate (tS tL tP tG : List Exp) (prev cur : Option StreamVal) : StreamVal :=
  let chan (v : Option StreamVal) (c : StreamVal → Option Exp) : List Exp := (v.bind c).toList
  (Exp.maxList (tP ++ chan prev (·.1) ++ chan cur (·.1)),
    Exp.maxList (tG ++ tS ++ tL ++ chan prev (·.2) ++ chan cur (·.2)))

/-- One op of `_propagate`, given the previous sweep's streams `S`: a non-stream op's change is each channel's
    max; a stream op folds its terms into its stream's new value (`streamUpdate`), and its change is
    `S.get(stream, new value)` in the two propagated channels (none in shared and local). -/
def sweepOp (strict : Bool) (S : Streams) (st : List ChangeVal × Streams) (o : GOp) :
    Option (List ChangeVal × Streams) := do
  let (env, updated) := st
  let vs ← o.inputs.mapM (env[·]?)
  let (f, tS, tL, tP, tG) ← nodeRun strict o.op o.p o.ctx vs
  match o.stream with
  | none => pure (env ++ [(f, Exp.maxList tS, Exp.maxList tL, Exp.maxList tP, Exp.maxList tG)], updated)
  | some s =>
    let u := streamUpdate tS tL tP tG (S.find s) (updated.find s)
    let pv := (S.find s).getD u
    pure (env ++ [(f, none, none, pv.1, pv.2)], updated.set s u)

/-- `_propagate`: one sweep over the ops from the inputs' values, given the previous streams `S`; returns every
    tensor's value and the updated streams. -/
def sweep (strict : Bool) (ops : List GOp) (env : List ChangeVal) (S : Streams) :
    Option (List ChangeVal × Streams) :=
  ops.foldlM (sweepOp strict S) (env, S)

/-- `evaluate`'s loop: sweep until the streams stop changing, at most `fuel` sweeps. Returns the last sweep's values,
    the streams (the fixed point, or after `fuel` sweeps the last update), whether it converged, and the number of
    sweeps. -/
def iterateStreams {α : Type} (step : Streams → Option (List α × Streams)) (env : List α) : Nat → Streams → Nat →
    Option (List α × Streams × Bool × Nat)
  | 0, S, k => some (env, S, false, k)
  | fuel + 1, S, k => do
    let (vals, U) ← step S
    if U == S then pure (vals, S, true, k + 1)
    else if fuel == 0 then pure (vals, U, false, k + 1)
    else iterateStreams step env fuel U (k + 1)

abbrev evaluateStreams (strict : Bool) (ops : List GOp) (env : List ChangeVal) :=
  iterateStreams (sweep strict ops env) env

/-- `sweepOp` with the extra coefficient channel alongside the four change channels. -/
def sweepOpWithForwardDirection (strict : Bool) (S : Streams) (st : List (ChangeVal × Option Exp) × Streams)
    (o : GOp) : Option (List (ChangeVal × Option Exp) × Streams) := do
  let (vals, updated) := st
  let vs ← o.inputs.mapM (vals[·]?)
  let xs := vs.map (·.1.1)
  let run := deltaWithForwardDirection o.op xs (vs.map (·.1.2.1)) (vs.map (·.1.2.2.1))
    (vs.map (·.1.2.2.2.1)) (vs.map (·.1.2.2.2.2)) (vs.map (·.2)) o.p o.ctx
  match (forward o.op xs o.p o.ctx).run {}, run.run {} with
  | .ok (fts, fe), .ok ((tS, tL, tP, tG, tF), de) =>
    if strict && !(fe.requires.all (fun b => b.1.le b.2) && de.requires.all (fun b => b.1.le b.2)) then none
    else do
      let f ← Exp.maxList fts
      match o.stream with
      | none => pure (vals ++ [((f, Exp.maxList tS, Exp.maxList tL, Exp.maxList tP, Exp.maxList tG),
          Exp.maxList tF)], updated)
      | some s =>
        let u := streamUpdate tS tL tP (tG ++ tF) (S.find s) (updated.find s)
        let pv := (S.find s).getD u
        pure (vals ++ [((f, none, none, pv.1, pv.2), none)], updated.set s u)
  | _, _ => none

/-- The executable sweep keeps the extra coefficient channel alongside the four change channels. -/
def sweepWithForwardDirection (strict : Bool) (ops : List GOp) (env : List (ChangeVal × Option Exp))
    (S : Streams) : Option (List (ChangeVal × Option Exp) × Streams) :=
  ops.foldlM (sweepOpWithForwardDirection strict S) (env, S)

end TensorEngine.Rules
