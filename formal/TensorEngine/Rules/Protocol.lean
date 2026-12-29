/- Dispatch for `rulecheck`. Query and reply syntax: `Rules/Query.lean`. -/
import TensorEngine.Rules.AttnHeadDim
import TensorEngine.Rules.Backward
import TensorEngine.Rules.Claims.BroadcastBackwardSum
import TensorEngine.Rules.Fields
import TensorEngine.Rules.ExamplesParallel
import TensorEngine.Rules.ParamActivation
import TensorEngine.Rules.PreNormStack
import TensorEngine.Rules.Query
import TensorEngine.Rules.Sweep

namespace TensorEngine.Rules.Protocol

open TensorEngine.Rules

def parseGOp (enc : String) : Except String GOp := do
  let f := parseFields (((← pctDecode enc).splitOn " ").filter (· ≠ ""))
  let ins := str f "in" "-"
  let inputs ← if ins == "-" then pure [] else (ins.splitOn ".").mapM fun t => match t.toNat? with
    | some n => pure n
    | none => throw s!"bad input index '{t}'"
  let stream := str f "stream" "_"
  return { op := ← opInfo f, inputs, p := ← params f, ctx := ← context f,
           stream := if stream == "_" then none else some stream }

def showVal (v : ChangeVal) : String :=
  s!"{v.1.toStr}~{showOpt v.2.1}~{showOpt v.2.2.1}~{showOpt v.2.2.2.1}~{showOpt v.2.2.2.2}"

def showStreams (S : Streams) : String :=
  if S.isEmpty then "-" else "|".intercalate (S.map fun (k, v) => s!"{k}>{showOpt v.1}~{showOpt v.2}")

def answerSweep (f : Fields) : Except String String := do
  let name := str f "name" "-"
  let (ops, nIn) ← if name == "mlp2_relu_adam" then pure (Mlp2.ops, 1)
    else if name == "attn_plain_adam" then pure (Attn.ops, 1)
    else if name == "deep_adam" then pure (Deep.ops, 1)
    else if name == "mlp2_relu_muon" then pure (MlpMuon.ops, 1)
    else if name == "mlp2_relu_muon_rank" then pure (MlpMuon.opsRank, 1)
    else if name == "ngpt_sphere" then pure (Ngpt.ops, 1)
    else if name == "slow_stream" then pure (SlowStream.ops (-5), 1)
    else if name == "cat_norm_adam" then pure (CatNorm.ops, 1)
    else if name == "parallel_block_adam" then pure (Parallel.ops, 1)
    else if name == "attn_head_dim_adam" then pure (AttnHd.ops, 1)
    else if name == "prenorm_stack_adam" then pure (PreNorm.ops, 1)
    else if name == "prenorm_stack_half_adam" then pure (PreNorm.opsHalf, 1) else do
    let enc := str f "ops" "-"
    let ops ← if enc == "-" then pure [] else (enc.splitOn ",").mapM parseGOp
    let nIn ← match (str f "n_in" "0").toNat? with
      | some n => pure n
      | none => throw "bad n_in"
    pure (ops, nIn)
  let cap ← match lookupField f "cap" with
    | none => pure MAX_STREAM_ITERATIONS
    | some c => match c.toNat? with
      | some n => pure n
      | none => throw "bad cap"
  match evaluateStreams (bool f "strict") ops (inputVals nIn) cap [] 0 with
  | some (vals, S, conv, k) =>
    if let some index := lookupField f "node" then
      let i ← match index.toNat? with
        | some i => pure i
        | none => throw "bad node index"
      let o ← match ops[i]? with
        | some o => pure o
        | none => throw "node index out of range"
      let vs ← o.inputs.mapM fun j => match vals[j]? with
        | some v => pure v
        | none => throw "node input out of range"
      let xs := vs.map (·.1)
      let (terms, _) ← (forward o.op xs o.p o.ctx).run {}
      let eff ← match o.op.keys with
        | none => pure none
        | some keys => do
          let (e, _) ← (acrossEffectiveCount o.op o.ctx.assumptions keys).run {}
          pure (some e)
      let ins := ".".intercalate (o.inputs.map toString)
      return s!"ok in={ins} xs={showOptList (xs.map some)} mean_collision={showOpt o.op.meanCollision} effective_count={showOpt eff} terms={showOptList (terms.map some)}"
    let vs := if vals.isEmpty then "-" else ";".intercalate (vals.map showVal)
    return s!"ok iters={k} conv={if conv then 1 else 0} vals={vs} streams={showStreams S}"
  | none => throw "a rule failed"

/-- The term's peer broadcasts sum each local cotangent over the copies of that input. -/
def pullback (copies : List (Option Exp)) (a : Assumptions)
    (localRule : RuleM (List (Option Exp))) : RuleM (List (Option Exp)) := do
  let gs ← localRule
  if copies.isEmpty then return gs
  if copies.length != gs.length then throw "wrong number of broadcast multiplicities"
  (gs.zip copies).mapM fun
    | (some g, some n) => do
      let terms ← Claims.BROADCAST_BACKWARD_SUM.exponent [("copies", n), ("mean", g), ("noise", g)]
      need terms[if a.gradientScale == "training" then 0 else 1]? "broadcast gradient" >>= fun v => pure (some v)
    | (g, _) => pure g

/-- Execute the cold binder's reads on one owner frame. Absence and a stored None
    differ. Enumeration reads the domain, not the values. -/
def loadOperands (f : Fields) : Except String String := do
  let store := f.filterMap fun (name, value) =>
    if name.startsWith "at." then some ((name.drop 3).toString, value) else none
  let keys := (str f "load").splitOn "|"
  let results ← keys.mapM fun k => do
    if k.isEmpty then throw "missing operand address"
    if k == "*" then return ",".intercalate (store.map Prod.fst)
    return str store k "_"
  return "ok operands=" ++ "|".intercalate results

def answer (fn : String) (f : Fields) : Except String String := do
  if fn == "binding" then return ← loadOperands f
  let ctx ← context f
  let a := ctx.assumptions
  if fn == "forward" then
    return runRule (some' (forward (← opInfo f) (← list f "xs") (← params f) ctx))
  if fn == "delta" then
    return runRule (some' (delta (← opInfo f) (← list f "xs") (← optList f "dxs") (← params f) ctx))
  if fn == "delta_terms" then
    -- the four channels' terms, separated by `_`
    let m := deltaChannels (← opInfo f) (← list f "xs") (← optList f "dxs_s") (← optList f "dxs_l")
      (← optList f "dxs_p") (← optList f "dxs_g") (← params f) ctx
    return match m.run {} with
      | .ok ((tS, tL, tP, tG), _) =>
        let terms := tS.map some ++ [none] ++ tL.map some ++ [none] ++ tP.map some ++ [none] ++ tG.map some
        s!"ok terms={showOptList terms} req=- emit=-"
      | .error e => s!"error {e}"
  if fn == "backward" then
    return runRule (pullback (← optList f "peer_copies") a
      (backward (← opInfo f) (← list f "xs") (← mono f "g") (← params f) ctx.factor a))
  if fn == "param_activation" then
    let op ← opInfo f
    let xs ← list f "xs"
    return runRule ((fun e => [some e]) <$> paramActivation op xs a (ctx.factor.getD Exp.one))
  if fn == "sum_gains" then
    return runRule (some' (sumGains (← mono f "size") (str f "how") (← mono f "diluted")))
  if fn == "update_gains" then
    return runRule (some' (updateGains (← mono f "fi") (← mono f "fo") (str f "how") (← mono f "positions")
      (← rankField f "rank")))
  if fn == "propagation_gain" then
    return runRule ((fun e => [some e]) <$> propagationGain (← mono f "fi") (← mono f "fo") (← opt f "share"))
  if fn == "value_change_gains" then
    return runRule (some' (valueChangeGains (← mono f "size") a))
  if fn == "effective_count" then
    return runRule ((fun e => [some e]) <$> effectiveCount (← mono f "size") (str f "how") (← mono f "diluted"))
  if fn == "init_gain" then
    return runRule (pure [some (initGain (← mono f "size"))])
  if fn == "eval_regime" then
    let env : Env := { op := ← opInfo f, xs := ← list f "xs", p := none, ctx := ← context f }
    return runRule (some' (eval env (.regime (.input 0) (.input 1) (bool f "saturates") "input")))
  if fn == "sweep" || fn == "sweep_builtin" then
    return ← answerSweep f
  if fn == "prune" then
    return runRule (pure ((prune (← list f "terms")).map some))
  if fn == "flags" then
    let env : Env := { op := ← opInfo f, xs := [], p := ← params f, ctx }
    let shown ← ((str f "names").splitOn "|").mapM fun n => do
      return s!"{n}:{if env.flag (← flagOf n) then 1 else 0}"
    return s!"ok flags={"|".intercalate shown}"
  throw s!"unknown function '{fn}'"

/-- One answer line for one query line. -/
def evalLine (line : String) : String :=
  match (line.splitOn " ").filter (· ≠ "") with
  | [] => "error empty query"
  | fn :: toks =>
    let fields : Fields := toks.map fun t => match t.splitOn "=" with
      | k :: rest => (k, "=".intercalate rest)
      | [] => ("", "")
    match answer fn fields with
    | .ok s => s
    | .error e => s!"error {e}"

end TensorEngine.Rules.Protocol
