/- Text protocol of the `rulecheck` executable (`formal/RuleCheckExe.lean`): one query per stdin line, one answer
   line per query. Used by `tests/test_rulecheck_differential.py`.

   Query: `<function> key=value key=value ...` (keys in any order; absent keys take the defaults below).
   Values:
     mono      `width:1/2,depth:-1` (axis:rational pairs, sorted or not), `1` for the empty monomial
     opt       a mono, or `_` for None
     rank      a mono (a cap R), `=` and a mono (an exact rank r, `assumptions.ExactRank`), or `_` for None
     list      `;`-separated monos, `-` for the empty list (optList: items may be `_`)
     bool      `0` / `1`;  str: a token without spaces
     boolList  `;`-separated bools, `-` for the empty list
     devList   `;`-separated items, each `_` (absent), `exact` (exact copies) or a mono; `-` for the empty list
   Functions and the keys they read (besides the op, parameter, context and assumption keys below):
     forward            xs                     -> rules.forward(op, xs, p, ctx)
     delta              xs dxs (optList)       -> rules.delta(op, xs, dxs, p, ctx)
     delta_terms        xs dxs_s dxs_l dxs_p dxs_g  -> solve._delta_terms (the four channels' terms (shared, local,
                                                  prop, prop_grown), `_`-separated; req and emit are not reported)
     backward           xs g                   -> rules.backward(op, xs, g, p, factor, assumptions)
     backward_claims    xs g                   -> the same call, each claim whose exponent reading it evaluates
                                                  (`claims.core.claims_used`) emitted on `claim:<name>`, in order
     param_activation   xs                     -> rules.param_activation(op, xs, assumptions, factor or ONE)
     sum_gains          size how diluted       -> rules.sum_gains(size, how, diluted)
     update_gains       fi fo how positions rank (rank)  -> rules.update_gains(fi, fo, how, positions, rank)
     propagation_gain   fi fo share (opt)      -> [rules.propagation_gain(fi, fo, share)]
     effective_count    size how diluted       -> [rules._effective_count(size, how, diluted)]
     init_gain          size                   -> [rules.init_gain(size)]
     eval_regime        xs saturates           -> evaluate Regime with xs[0] as operand and xs[1] as gain
     prune              terms                  -> rules._prune(terms)
     flags              names                  -> each named `rulelang.FLAGS` entry (camel case, `|`-separated) as
                                                  the rules read it: `ok flags=<name>:<0|1>|...`
     sweep              n_in strict ops        -> solve.evaluate's propagation (`Sweep.lean`): `ops` is the ops'
                                                  field strings (the keys above plus `in`: the operands' tensor
                                                  indices, `rules.operands`: the inputs, then a further tensor a
                                                  delta reads, which forward rules never read (chosen by
                                                  Python's `rules.ranking_tensor` walk, not checked here),
                                                  `.`-separated or `-`, `stream`: the stream's name or `_`), each
                                                  percent-encoded, `,`-separated (`-`: none); `n_in` graph inputs;
                                                  `strict=1`: fail on a violated `require_le`; `cap`: the
                                                  number of sweeps (solve's `MAX_STREAM_ITERATIONS`, default
                                                  `Rules.MAX_STREAM_ITERATIONS` = 20).
                                                  Answer: `ok iters=<sweeps> conv=<0|1> vals=<f~s~l~p~g;...>
                                                  streams=<name>opt~opt|...|->` (a stream's prop and prop_grown
                                                  changes) or `error <message>`.
     sweep_builtin      name strict (cap)      -> the same for a graph defined in Lean (`Rules/Examples.lean`):
                                                  name `mlp2_relu_adam` (`Mlp2.ops`, one input) or
                                                  `attn_plain_adam` (`Attn.ops`, one input) or `deep_adam`
                                                  (`Deep.ops`, one input), or (`Rules/ExamplesMore.lean`)
                                                  `mlp2_relu_muon` (`MlpMuon.ops`), `mlp2_relu_muon_rank`
                                                  (`MlpMuon.opsRank`), `ngpt_sphere` (`Ngpt.ops`),
                                                  `slow_stream` (`SlowStream.ops (-5)`), `cat_norm_adam`
                                                  (`CatNorm.ops`), `parallel_block_adam` (`Parallel.ops`,
                                                  `Rules/ExamplesParallel.lean`), `attn_head_dim_adam` (`AttnHd.ops`,
                                                  `Rules/AttnHeadDim.lean`), or (`Rules/PreNormStack.lean`)
                                                  `prenorm_stack_adam` (`PreNorm.ops`), `prenorm_stack_half_adam`
                                                  (`PreNorm.opsHalf`), one input each
     Optional `node` on either sweep returns that operation's actual input indices/scales, collision floor,
     effective count and forward terms instead of the final envelopes (zero-based operation index).
   Op keys (`OpInfo`; opt: a mono or `_` absent; bool: `1` / `0`):
     kind, fn (attrs["fn"], `-` none), oname (op.output.name), outsize (op.output.size), insizes (list: each input's
     size), infeat (optList: each input's last dim's size, `_` without dims), same (bool: inputs[0] is inputs[1]);
     pname (the parameter's name, `_` none), pin / pout (its fan_in / fan_out, `1` without one), selects (bool:
     input 0 is a one-hot graph input, so a linear map of it is a column lookup), read_share (opt:
     `linear.read_share`, a lookup row's share of the uses), mean_collision (opt: the certified shared lookup's
     mean-square floor), transpose (bool);
     positions, action_positions, backward_action_positions, keys, queries, depth, size, top, memory, defect
     (opt: the attribute's mono); over (opt: total_size(attrs["over"])), rows (opt: attrs["rows"]'s size), block,
     kernel (opt: attrs["block"] / attrs["kernel"]'s size), copy_axis (attrs["copy_axis"].name, `-` none) and copy_axis_size (opt:
     its size), stack_depth (opt: `vocabulary._stack_depth`, `_` if input 0 is no stream), norm_kind (`-` none), per
     (`coordinate` or `example`, `-` none), slots (attrs["slots"] joined by `|`, `-` none); normalized, normalize,
     batched, erase (bool: the attribute), inserts_constant (bool, computed for an op with a transform: its padding inserts
     a nonzero constant); fixed_sums (boolList, sent for an op with a copy axis, `-` otherwise: per input, whether its
     producer fixes its sums over the copy axis exactly, `vocabulary.fixes_sums`); targets (opt:
     total_size(attrs["targets"]));
     group (opt: the parameter's matrix count, `_` without one); support, support_over (opt: the active routed
     blocks; attrs["support_over"].size); for an op with a parameter and a route, routed_group (`0` no route, `1`
     routed over the parameter's group, `2` over another dim: `vocabulary._active_members` raises) and routed_output
     (opt: `vocabulary._routed_output`, the routed dim's size where the route is over the map's output);
     member_values (bool: a route whose values are a member-private matrix use), private_input (bool: a routed
     linear / grouped use whose input is member-private), selects_all (bool: a route selecting every member at every
     size), whole_pairs (bool: the pair counts are the unrestricted scores' own), axes_match (bool: the kernel
     sums no positions beyond a contracted axis's derived extent), zero_gain (bool: a norm's constant_gain is 0),
     subgaussian_input (bool: `act.subgaussian_read`), nonpositive_input (bool: `act.nonpositive_read`).
     floor_bound (bool: `primitives.base.floor_bound`).
   Parameter keys: p (bool: ParamScales present), sigma, mu, grown (opt).
   Context keys: channel (`shared`, `local`, `prop`, `prop_grown`, `deviation`, or a noise channel `noise`,
     `example_noise`), factor (opt: ctx.factor(op), or the `factor` argument), exact (opt: ctx.exact(op, xs[0])),
     deviation_axis (`ctx.deviation_axis`, the axis a `deviation`-channel call propagates along, `-` none: read only by
     `DeviatingAlong`) and deviations (devList, sent for an op with a copy axis, `-` otherwise: per input i,
     `ctx.deviation(inputs[i], attrs["copy_axis"])` in any channel: read by `Deviation` and `OnCopies`).
   Assumption keys: ua (update_alignment), st (structures: `name>how|name>how`, `-` empty), pr (propagation shares:
     `use>share|use>share`, a share a mono or `_` (no built part), `-` empty), prd (the default share, a mono or `_`,
     absent: the whole change built, `1`),
     aa (activation_alignment), gs (gradient_scale), dt (depth-tied output names), cc (common-copy output names),
     vi (value_independence), dc (depth_coherence), ur (update_ranks: `name>rank|...`, `-` empty), ic (init_coherent:
     `name>dim~mono;...|...`, the dims each is coherent along, percent-encoded, with their sizes, `-` empty, `_` None),
     bm (broadcast_means: `use>mono-or-_>0-or-1` (exponent, `_` exactly zero; training only), `-` empty), hs
     (held_selection: `1` held, else `0`), rme (route_margin_exponent, a rational).
   Answer: `ok terms=<optList> req=<expr<=bound;...|-> emit=<channel>mono;...|->` (the result, the
     `ctx.require_le` calls and the `ctx.emit` calls in order), or `error <message>` (Python raised). -/
import TensorEngine.Rules.AttnHeadDim
import TensorEngine.Rules.Backward
import TensorEngine.Rules.ExamplesParallel
import TensorEngine.Rules.ParamActivation
import TensorEngine.Rules.PreNormStack
import TensorEngine.Rules.Sweep

namespace TensorEngine.Rules.Protocol

open TensorEngine.Rules

abbrev Fields := List (String × String)

def parseRatTok (s : String) : Except String Rat :=
  match parseRat s with
  | some q => pure q
  | none => throw s!"bad rational '{s}'"

def parseMono (s : String) : Except String Exp := do
  if s == "1" then return Exp.one
  let pairs ← (s.splitOn ",").mapM fun item => do
    match item.splitOn ":" with
    | [a, q] => pure (a, ← parseRatTok q)
    | _ => throw s!"bad monomial item '{item}' in '{s}'"
  return Exp.normalize pairs

def parseOpt (s : String) : Except String (Option Exp) :=
  if s == "_" then pure none else some <$> parseMono s

def parseList (s : String) : Except String (List Exp) :=
  if s == "-" then pure [] else (s.splitOn ";").mapM parseMono

def parseOptList (s : String) : Except String (List (Option Exp)) :=
  if s == "-" then pure [] else (s.splitOn ";").mapM parseOpt

def lookupField (f : Fields) (k : String) : Option String := (f.find? (·.1 == k)).map (·.2)

def str (f : Fields) (k : String) (d : String := "") : String := (lookupField f k).getD d
def bool (f : Fields) (k : String) : Bool := str f k "0" == "1"
def nat (f : Fields) (k : String) : Except String Nat :=
  match (str f k "0").toNat? with
  | some n => pure n
  | none => throw s!"bad natural '{str f k}'"
def mono (f : Fields) (k : String) : Except String Exp :=
  match lookupField f k with
  | some s => parseMono s
  | none => pure Exp.one
def opt (f : Fields) (k : String) : Except String (Option Exp) :=
  match lookupField f k with
  | some s => parseOpt s
  | none => pure none
def list (f : Fields) (k : String) : Except String (List Exp) :=
  match lookupField f k with
  | some s => parseList s
  | none => pure []
def optList (f : Fields) (k : String) : Except String (List (Option Exp)) :=
  match lookupField f k with
  | some s => parseOptList s
  | none => pure []

def boolList (f : Fields) (k : String) : Except String (List Bool) :=
  match lookupField f k with
  | none | some "-" => pure []
  | some s => (s.splitOn ";").mapM fun b =>
    if b == "1" then pure true else if b == "0" then pure false else throw s!"bad bool '{b}' in '{s}'"

/-- A `devList` item: `_` absent, `exact` exact copies, or a mono. -/
def parseDeviation (s : String) : Except String (Option (Option Exp)) :=
  if s == "exact" then pure (some none) else (·.map some) <$> parseOpt s

def parseStructure (item : String) : Except String (String × String) :=
  match item.splitOn ">" with
  | [n, h] => pure (n, h)
  | _ => throw s!"bad structure '{item}'"

/-- A rank value: a cap mono, or `=` and the exact rank's mono. -/
def parseRankSetting (s : String) : Except String RankSetting :=
  if s.startsWith "=" then .exact <$> parseMono (s.drop 1).toString else .cap <$> parseMono s

def rankField (f : Fields) (k : String) : Except String (Option RankSetting) :=
  match lookupField f k with
  | some s => if s == "_" then pure none else some <$> parseRankSetting s
  | none => pure none

def parseRank (item : String) : Except String (String × RankSetting) :=
  match item.splitOn ">" with
  | [n, m] => do pure (n, ← parseRankSetting m)
  | _ => throw s!"bad update rank '{item}'"

/-- `name>mean>trainingOnly` (a mean is a mono or `_`: exactly zero). -/
def parseBroadcastMean (item : String) : Except String (String × Option Exp × Bool) :=
  match item.splitOn ">" with
  | [n, m, t] => do pure (n, ← parseOpt m, t == "1")
  | _ => throw s!"bad broadcast mean '{item}'"

/-- `name>mono` (`Assumptions.across_overlaps`' overlap). -/
def parseNamed (what item : String) : Except String (String × Exp) := do
  match item.splitOn ">" with
  | [n, m] => match ← parseOpt m with
    | some e => pure (n, e)
    | none => throw s!"bad {what} '{item}'"
  | _ => throw s!"bad {what} '{item}'"

/-- `name>share` (a share is a mono or `_`: no part built; names are percent-encoded by the caller if needed). -/
def parseShare (item : String) : Except String (String × Option Exp) :=
  match item.splitOn ">" with
  | [n, m] => do pure (n, ← parseOpt m)
  | _ => throw s!"bad propagation share '{item}'"

def hexDigit (c : Char) : Option Nat :=
  if '0' ≤ c && c ≤ '9' then some (c.toNat - '0'.toNat)
  else if 'a' ≤ c && c ≤ 'f' then some (c.toNat - 'a'.toNat + 10)
  else if 'A' ≤ c && c ≤ 'F' then some (c.toNat - 'A'.toNat + 10)
  else none

/-- Undo Python's `urllib.parse.quote` (UTF-8 bytes as `%XX`). -/
def pctDecode (s : String) : Except String String := do
  let rec go : List Char → List UInt8 → Except String (List UInt8)
    | [], acc => pure acc.reverse
    | '%' :: a :: b :: rest, acc => match hexDigit a, hexDigit b with
      | some x, some y => go rest ((16 * x + y).toUInt8 :: acc)
      | _, _ => throw s!"bad escape in '{s}'"
    | c :: rest, acc => go rest ((String.singleton c).toUTF8.toList.reverse ++ acc)
  let bytes ← go s.toList []
  match String.fromUTF8? (ByteArray.mk bytes.toArray) with
  | some t => pure t
  | none => throw s!"bad UTF-8 in '{s}'"

/-- `name>dim~mono;dim~mono` (`init_coherent`: an op's coherent dims, each percent-encoded, with its size). -/
def parseCoherent (item : String) : Except String (String × List (String × Exp)) := do
  let [n, ds] := item.splitOn ">" | throw s!"bad init coherent '{item}'"
  pure (n, ← (ds.splitOn ";").mapM fun d => do
    let [name, m] := d.splitOn "~" | throw s!"bad init coherent dim '{d}'"
    pure (← pctDecode name, ← parseMono m))

def assumptions (f : Fields) : Except String Assumptions := do
  let st := str f "st" "-"
  let structures ← if st == "-" then pure [] else (st.splitOn "|").mapM parseStructure
  let ur := str f "ur" "-"
  let updateRanks ← if ur == "-" then pure [] else (ur.splitOn "|").mapM parseRank
  let ic := str f "ic" "_"
  let initCoherent ← if ic == "_" then pure none else if ic == "-" then pure (some [])
    else some <$> (ic.splitOn "|").mapM parseCoherent
  let ao := str f "ao" "-"
  let acrossOverlaps ← if ao == "-" then pure [] else (ao.splitOn "|").mapM (parseNamed "across overlap")
  let dt := str f "dt" "-"
  let depthTied := if dt == "-" then [] else dt.splitOn "|"
  let cc := str f "cc" "_"
  let copyCommon := if cc == "_" then none else if cc == "-" then some [] else some (cc.splitOn "|")
  let bm := str f "bm" "-"
  let broadcastMeans ← if bm == "-" then pure [] else (bm.splitOn "|").mapM parseBroadcastMean
  let pr := str f "pr" "-"
  let shares ← if pr == "-" then pure [] else (pr.splitOn "|").mapM parseShare
  let default ← match lookupField f "prd" with
    | some d => parseOpt d
    | none => pure (some Exp.one)
  return { updateAlignment := str f "ua" "aligned", structures, propagation := { shares, default },
           activationAlignment := str f "aa" "aligned", gradientScale := str f "gs" "training",
           valueIndependence := str f "vi" "1", depthCoherence := str f "dc" "aligned", updateRanks, initCoherent,
           acrossOverlaps, depthTied, copyCommon,
           broadcastMeans, heldSelection := str f "hs" "0" == "1", routeMarginExponent := str f "rme" "1" }

def opInfo (f : Fields) : Except String OpInfo := do
  let pname := str f "pname" "_"
  let routedGroup ← nat f "routed_group"
  if 2 < routedGroup then throw s!"bad grouped routing '{routedGroup}'"
  return { kind := str f "kind", fn := str f "fn", paramName := if pname == "_" then none else some pname,
           paramFanIn := ← mono f "pin", paramFanOut := ← mono f "pout", transpose := bool f "transpose",
           positions := ← opt f "positions", actionPositions := ← opt f "action_positions",
           backwardActionPositions := ← opt f "backward_action_positions",
           normKind := str f "norm_kind", zeroGain := bool f "zero_gain", over := ← opt f "over",
           keys := ← opt f "keys", queries := ← opt f "queries", size := ← opt f "size", top := ← opt f "top",
           rows := ← opt f "rows", depth := ← opt f "depth", stackDepth := ← opt f "stack_depth",
           block := ← opt f "block", targets := ← opt f "targets",
           kernel := ← opt f "kernel", group := ← opt f "group", support := ← opt f "support",
           supportOver := ← opt f "support_over",
           batched := bool f "batched", routedGroup, routedOutput := ← opt f "routed_output",
           normalized := bool f "normalized", normalize := bool f "normalize",
           memberValues := bool f "member_values", privateInput := bool f "private_input",
           selectsAll := bool f "selects_all", wholePairs := bool f "whole_pairs",
           axesMatch := bool f "axes_match",
           subgaussianInput := bool f "subgaussian_input", nonpositiveInput := bool f "nonpositive_input",
           floorBound := bool f "floor_bound",
           insertsConstant := bool f "inserts_constant", sameInputs := bool f "same",
           inputSizes := ← list f "insizes", inFeatures := ← optList f "infeat",
           outputSize := ← mono f "outsize", outputName := str f "oname", per := str f "per" "coordinate",
           selects := bool f "selects", readShare := ← opt f "read_share", meanCollision := ← opt f "mean_collision",
           slots := let s := str f "slots" "-"; if s == "-" then [] else s.splitOn "|",
           memory := ← opt f "memory", erase := bool f "erase",
           copyAxis := (let axis := str f "copy_axis" "-"; if axis == "-" then "" else axis),
           copyAxisSize := ← opt f "copy_axis_size", fixedSums := ← boolList f "fixed_sums",
           defect := ← opt f "defect", sinkKeys := ← opt f "sink_keys",
           sinkNoise := ← opt f "sink_noise", sinkMean := ← opt f "sink_mean" }

def params (f : Fields) : Except String (Option ParamScales) := do
  if !bool f "p" then return none
  return some { sigma := ← opt f "sigma", mu := ← opt f "mu", grown := ← opt f "grown" }

def context (f : Fields) : Except String Ctx := do
  let deviationAxis := str f "deviation_axis" "-"
  let deviations ← match lookupField f "deviations" with
    | none | some "-" => pure []
    | some s => (s.splitOn ";").mapM parseDeviation
  return { assumptions := ← assumptions f, channel := str f "channel" "shared", factor := ← opt f "factor",
           exact := ← opt f "exact", deviationAxis := if deviationAxis == "-" then "" else deviationAxis,
           deviations }

/-- A `Flag` by its constructor's name (`rulelang.lean.camel` of its `FLAGS` key). -/
def flagOf : String → Except String Flag
  | "hasParam" => pure .hasParam | "zeroGain" => pure .zeroGain | "ownsParam" => pure .ownsParam
  | "sameInputs" => pure .sameInputs
  | "factorUnknown" => pure .factorUnknown | "initCoherent" => pure .initCoherent
  | "coherentAverage" => pure .coherentAverage | "depthTied" => pure .depthTied | "selects" => pure .selects
  | "transpose" => pure .transpose | "normalized" => pure .normalized | "erase" => pure .erase
  | "normalize" => pure .normalize | "batched" => pure .batched | "copyCommon" => pure .copyCommon
  | "insertsConstant" => pure .insertsConstant | "privateInput" => pure .privateInput
  | "memberValues" => pure .memberValues | "heldSelection" => pure .heldSelection | "selectsAll" => pure .selectsAll
  | "wholePairs" => pure .wholePairs | "axesMatch" => pure .axesMatch
  | "subgaussianInput" => pure .subgaussianInput | "nonpositiveInput" => pure .nonpositiveInput
  | "floorBound" => pure .floorBound
  | n => throw s!"unknown flag '{n}'"

def showOpt : Option Exp → String
  | some e => e.toStr
  | none => "_"

def showOptList (xs : List (Option Exp)) : String :=
  if xs.isEmpty then "-" else ";".intercalate (xs.map showOpt)

def showEffects (s : Effects) : String :=
  let req := if s.requires.isEmpty then "-"
    else ";".intercalate (s.requires.map fun (e, b) => s!"{e.toStr}<={b.toStr}")
  let em := if s.emits.isEmpty then "-" else ";".intercalate (s.emits.map fun (c, e) => s!"{c}>{e.toStr}")
  s!"req={req} emit={em}"

def runRule (m : RuleM (List (Option Exp))) : String :=
  match m.run {} with
  | .ok (out, s) => s!"ok terms={showOptList out} {showEffects s}"
  | .error e => s!"error {e}"

def some' (m : RuleM (List Exp)) : RuleM (List (Option Exp)) := (·.map some) <$> m

def parseFields (toks : List String) : Fields :=
  toks.map fun t => match t.splitOn "=" with
    | k :: rest => (k, "=".intercalate rest)
    | [] => ("", "")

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

mutual
/-- `e` with an `emit` on `claim:<name>` before each node that evaluates a claim's exponent reading (`claimTerms`,
    `claimComponents`): `eval` of it records the claims `eval` of `e` reads, and returns the same terms. -/
def markClaims : Expr → Expr
  | .each first body => .each first (markClaims body)
  | .sum a b => .sum (markClaims a) (markClaims b)
  | .sub a b => .sub (markClaims a) (markClaims b)
  | .scale c name term e => .scale c name term (markClaims e)
  | .times e r => .times (markClaims e) r
  | .cat a b => .cat (markClaims a) (markClaims b)
  | .maxOf e => .maxOf (markClaims e)
  | .prune e => .prune (markClaims e)
  | .effectiveCount size how => .effectiveCount (markClaims size) how
  | .saturate a b => .saturate (markClaims a) (markClaims b)
  | .orElse a b => .orElse (markClaims a) (markClaims b)
  | .claim c args present => .seq (.emit s!"claim:{c.name}" .unit) (.claim c (markArgs args) present)
  | .term e i count => .term (markClaims e) i count
  | .ite c a b => .ite (markCond c) (markClaims a) (markClaims b)
  | .case s cases => .case s (markCases cases)
  | .need e what => .need (markClaims e) what
  | .letE name value body => .letE name (markClaims value) (markClaims body)
  | .require e bound => .require (markClaims e) (markClaims bound)
  | .regime operand gain saturates => .regime (markClaims operand) (markClaims gain) saturates
  | .emit channel e => .emit channel (markClaims e)
  | .deviation input axis otherwise => .deviation input axis (markClaims otherwise)
  | .acting parts init grown decorrelates => .acting (markParts parts) init grown decorrelates
  | .actingClaim c args init grown decorrelates =>
    .seq (.emit s!"claim:{c.name}" .unit) (.actingClaim c (markArgs args) init grown decorrelates)
  | .seq effect next => .seq (markClaims effect) (markClaims next)
  | .updateGains fi fo how positions rank part =>
    .updateGains (markClaims fi) (markClaims fo) how (markClaims positions) (markClaims rank) part
  | .sumGains size how => .sumGains (markClaims size) how
  | .propagationGain fi fo share part => .propagationGain (markClaims fi) (markClaims fo) (markClaims share) part
  | e => e

def markArgs : Args → Args
  | .nil => .nil
  | .cons name e rest => .cons name (markClaims e) (markArgs rest)

def markParts : Parts → Parts
  | .nil => .nil
  | .cons e rest => .cons (markClaims e) (markParts rest)

def markCases : Cases → Cases
  | .nil => .nil
  | .cons values e rest => .cons values (markClaims e) (markCases rest)

def markCond : Cond → Cond
  | .absent e => .absent (markClaims e)
  | .le a b => .le (markClaims a) (markClaims b)
  | .not c => .not (markCond c)
  | .and a b => .and (markCond a) (markCond b)
  | .or a b => .or (markCond a) (markCond b)
  | c => c
end

def answer (fn : String) (f : Fields) : Except String String := do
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
    return runRule (backward (← opInfo f) (← list f "xs") (← mono f "g") (← params f) ctx.factor a)
  if fn == "backward_claims" then
    let op ← opInfo f
    let some rs := Gen.backwardRules op.kind | throw s!"NotImplementedError {op.kind}"
    let marked := match rs.backward with
      | .each e => Backward.each (markClaims e)
      | .inputs es => Backward.inputs (es.map markClaims)
    return runRule ({ rs with backward := marked }.runBackward op (← list f "xs") (← mono f "g") (← params f)
      ctx.factor a)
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
    return runRule (some' (eval env (.regime (.input 0) (.input 1) (bool f "saturates"))))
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
