/- The rulecheck protocol's fields (`Rules/Query.lean`'s header gives their syntax): parsed into the rule model's
   op, parameter, context and assumptions. Shared by the `rulecheck` executable and the verified core's derivation
   certificates (`Core/Cert.lean`). Lean core only. -/
import TensorEngine.Rules.Op
import TensorEngine.Rules.Parse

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

/-- `"_"` has no separator but `_`. -/
theorem split_bar (sep : String) (hs : String.Pos.Raw.get sep 0 ≠ '_') : "_".splitOn sep = ["_"] := by
  have h1 : String.Pos.Raw.atEnd "_" 0 = false := by decide
  have h2 : String.Pos.Raw.get "_" 0 = '_' := by decide
  have h3 : String.Pos.Raw.next "_" 0 = ⟨1⟩ := by decide
  have h4 : String.Pos.Raw.atEnd "_" ⟨1⟩ = true := by decide
  have h5 : String.Pos.Raw.extract "_" 0 ⟨1⟩ = "_" := by decide
  simp only [String.splitOn]
  split
  · rfl
  rw [String.splitOnAux]
  simp only [h1, h2, Bool.false_eq_true, ↓reduceIte, h3]
  have hb : ('_' == String.Pos.Raw.get sep 0) = false := beq_false_of_ne (Ne.symm hs)
  have h6 : String.Pos.Raw.unoffsetBy (0 : String.Pos.Raw) 0 = 0 := by decide
  rw [hb, h6, h3]
  simp only [Bool.false_eq_true, ↓reduceIte]
  rw [String.splitOnAux]
  simp [h4, h5]

/-- An absent monomial (`str`'s default `_`) does not parse. -/
theorem parseMono_bar : (parseMono "_").toOption = none := by
  have hc : "_".splitOn "," = ["_"] := split_bar "," (by decide)
  have hd : "_".splitOn ":" = ["_"] := split_bar ":" (by decide)
  simp [parseMono, hc, hd, throw, throwThe, MonadExceptOf.throw]
  rfl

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

/-- Decode a protocol token (`%_` for empty, `%XX` for UTF-8 bytes). -/
def pctDecode (s : String) : Except String String := do
  if s == "%_" then return ""
  let rec go : List Char → List UInt8 → Except String (List UInt8)
    | [], acc => pure acc.reverse
    | '%' :: a :: b :: rest, acc => match hexDigit a, hexDigit b with
      | some x, some y => go rest ((16 * x + y).toUInt8 :: acc)
      | _, _ => throw s!"bad escape in '{s}'"
    | '%' :: _, _ => throw s!"short escape in '{s}'"
    | c :: rest, acc => go rest ((String.singleton c).toUTF8.toList.reverse ++ acc)
  let bytes ← go s.toList []
  match String.fromUTF8? (ByteArray.mk bytes.toArray) with
  | some t => pure t
  | none => throw s!"bad UTF-8 in '{s}'"

/-- Python's `rulecheck_fields.token`: never a separator, empty field or sentinel. -/
def pctEncode (s : String) : String :=
  if s.isEmpty then "%_" else
  let hex := "0123456789ABCDEF".toList
  s.toUTF8.foldl (fun out b =>
    let c := Char.ofNat b.toNat
    if b < 128 && (c.isAlphanum || c == '.' || (s != "-" && s != "_" && "_-".contains c)) then out.push c
    else out ++ "%" ++ String.ofList [hex.getD (b.toNat / 16) '0', hex.getD (b.toNat % 16) '0']) ""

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

/-- Present roles must biject onto the actual input positions. -/
def parsePorts (s : String) (arity : Nat) : Except String (Array (Option Nat)) := do
  if s == "-" then return #[]
  let mut seen := Array.replicate arity false
  let mut ports := #[]
  for entry in s.splitOn ";" do
    if entry == "_" then
      ports := ports.push none
    else
      let some i := entry.toNat? | throw "bad port index"
      if seen.getD i true then throw "invalid or repeated port index"
      seen := seen.setIfInBounds i true
      ports := ports.push (some i)
  unless seen.all id do throw "unbound rule input"
  return ports

def opInfo (f : Fields) : Except String OpInfo := do
  let inputSizes ← list f "insizes"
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
           coherentMembers := bool f "coherent_members",
           selectsAll := bool f "selects_all",
           subgaussianInput := bool f "subgaussian_input", nonpositiveInput := bool f "nonpositive_input",
           floorBound := bool f "floor_bound", selectsEntries := bool f "selects_entries",
           insertsConstant := bool f "inserts_constant", sameInputs := bool f "same",
           inputSizes, inFeatures := ← optList f "infeat",
           properties := (← boolList f "properties").toArray,
           ports := ← parsePorts (str f "ports" "-") inputSizes.length,
           outputSize := ← mono f "outsize", outputName := str f "oname", per := str f "per" "coordinate",
           selects := bool f "selects", readShare := ← opt f "read_share", meanCollision := ← opt f "mean_collision",
           chartMode := str f "chart_mode", chartValue := str f "chart_value", chartSlope := str f "chart_slope",
           chartValueOuter := str f "chart_value_outer", chartSlopeOuter := str f "chart_slope_outer",
           hiddenDiagonal := ← opt f "hidden_diagonal",
           slots := ← (if str f "slots" "-" == "-" then pure [] else
             ((str f "slots").splitOn "|").mapM pctDecode),
           memory := ← opt f "memory", erase := bool f "erase",
           copyAxis := (let axis := str f "copy_axis" "-"; if axis == "-" then "" else axis),
           copyAxisSize := ← opt f "copy_axis_size", fixedSums := ← boolList f "fixed_sums",
           defect := ← opt f "defect" }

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

def parseFields (toks : List String) : Fields :=
  toks.map fun t => match t.splitOn "=" with
    | k :: rest => (k, "=".intercalate rest)
    | [] => ("", "")

end TensorEngine.Rules.Protocol
