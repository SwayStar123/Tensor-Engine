/- What the certificate checker may read from Python (`tensor_engine/certificate.py`): every `op` key, every `assume`
   key and every line kind, with its source. The single source: `CertData.gop` and the `assume` parser refuse any other
   key (and an op key of `assume`'s), so a field Python adds is refused until it is classified here.
   - `derived`: the core decides it (the decider is named); a wire value is refused.
   - `checked`: read only through a core check of it (equality with the core's own value, or a decided read the strict
     check refuses).
   - `graph`: traced graph data (op kind, wiring, attributes, sizes, literals, parameters, the frontend's init law),
     resting on the trace being the module's (the frontend's graph-equals-model check).
   - `declared`: the user's declaration, which the module does not contain; the report states each value off its quiet
     spelling as a premise, `declared <key>=<value> at <output>` (`declared <key>=<value>` for the solve's).
   - `bound how safe`: a fact a check on witness data binds (`how`); until a solve binds it (`Reading.bound`), it reads
     as `trusted safe`.
   - `trusted safe`: a Python analysis. The strict check reads `safe`, the value under which the checker asserts less,
     in place of the wire's (`Reading.safe`); without one, a solve carrying a value off the key's absent spelling is
     uncertified (`Cert.trust`). A what-if accepting `trusted <key>` (or `trusted`: every key) reads the wire's. For
     a line, safe `-` leaves the line out. Lean core only. -/
import TensorEngine.Rules.Fields

namespace TensorEngine.Core.Trust

open TensorEngine.Rules

inductive Source
  | derived
  | checked
  | graph
  | declared
  | bound (how : String) (safe : Option String)
  | trusted (safe : Option String)

structure Entry where
  key : String
  source : Source
  absent : String := "-"                       -- the core's reading of an absent key
  quiet : String → Bool := fun _ => true       -- a declared value the report need not state

private def derived (key : String) : Entry := { key, source := .derived }
private def checked (key : String) : Entry := { key, source := .checked }
private def graph (key : String) : Entry := { key, source := .graph }
private def declared (key absent : String) : Entry :=
  { key, source := .declared, absent, quiet := fun v => v == absent || v == "-" || v == "_" }  -- or nothing listed
private def bound (key how : String) (safe : Option String) : Entry := { key, source := .bound how safe }
private def trusted (key : String) (safe : Option String) (absent : String) : Entry :=
  { key, source := .trusted safe, absent }

/-- Every `op` key, in the order a blocker names the first (`firstOf`). -/
def opKeys : List Entry :=
  -- the op's term (W3 binds it to the op's function): without it the core decides nothing from it, and a dropped term
  -- leaves the op's gradient flow unknown (`unterm`)
  [bound "prog" "term witness" (some "-"),
   bound "vt" "term witness" (some "-"),          -- no carries, no compiled program, no token suffix
   -- Divisor.forwardTerms and refusedOp refuse split reads, Cert.exactOf and averageScale read none
   trusted "split" (some "1") "0",
   -- a term-less op's output zero: no input fresh or grown-free (Dependence.zeros), no exact scale (Cert.exactOf)
   trusted "zero" (some "1") "1",
   -- a bounded copy sum: StepCoef.backRow / useRow refuse the edge, Attained.gradNode attains none
   trusted "csum" (some "1") "0", trusted "osum" (some "1") "0",
   trusted "psum" (some "0") "0",                 -- Coherence.cltAt reads no CLT
   trusted "mv" (some "?") "?",                   -- Selection.once: the injective selection premise stays stated
   trusted "ov" (some "-") "-",                   -- no declared carry: Overlap and ValueRows decide nothing
   trusted "ovf" (some "-") "-",                  -- Overlap.fixedInput: no dense input of fixed size
   trusted "grpn" (some "_") "_",                 -- NormGroup.room: no fixed entries
   trusted "grpu" (some "0") "0",                 -- NormGroup.room: nothing assumed
   trusted "weightRead" (some "_") "",            -- Spectral.eligible and tokenEligible need `0`
   -- its parameter read through a value-changing map (`Graph.fixed_inits`): GOp.paramZero, rawTable, Spectral and the
   -- column carry need `0`, Cert.required adds its step bound, the compilers refuse
   trusted "mapped" (some "1") "0",
   trusted "ovs" (some "-") "-",                  -- the carries' sizes: no fixed average, pair volume or norm sizes
   trusted "familyAxes" (some "-") "",            -- Spectral.Tokens.accept: axis `-` is no fan's, so `covers` fails
   -- what the loss zeroes beyond the term, read only where a gradient must be attained (GOp.attSends / attLive,
   -- AdamCompile's refusal): every gradient through the op zero, so nothing is attained through it
   trusted "ign" (some "1") "0", trusted "cut" (some "*") "-",
   -- structural or two-sided (attainment and the gradient's maximum want opposite values): no safe value
   -- (`sends`, `live` also where read at their absent spelling: `ops`)
   trusted "budget" none "1", trusted "sends" none "-", trusted "live" none "0", trusted "member_values" none "0",
   trusted "coherent_members" none "0",
   -- a route's support (`refresh_routed_support`'s analysis of the selections a member carries)
   trusted "support" none "_",
   trusted "joint_law" none "0", trusted "chart_mode" none "", trusted "chart_value" none "",
   trusted "chart_slope" none "", trusted "chart_value_outer" none "", trusted "chart_slope_outer" none "",
   -- the user's declarations
   { declared "enc" "_" with quiet := fun v => v == "-" || (v.splitOn ";").all (· == "_") },
   { declared "factor" "_" with quiet := (· != "free") },  -- a free multiplier; a fixed one is the module's literal
   declared "unit" "0", declared "loss" "0", declared "lossLaw" "-", declared "seed" "_",
   declared "ovc" "_",                            -- the ids' collision law of their declared encoding
   declared "adReduction" "-", declared "adBetas" "-", declared "adStep" "-", declared "adBase" "-",
   declared "adGauge" "-", declared "adGroup" "-", declared "adDecay" "-",
   -- a use's P_eff as its builder declares it, and of its action and transposed action (set by no builder: a user's
   -- graph attribute)
   declared "peff" "_", declared "action_positions" "_", declared "backward_action_positions" "_",
   -- the graph's P_eff (`Graph.positions`): ONE unless the graph sets it, a modelling default, so always stated
   { declared "pgraph" "_" with quiet := fun _ => false },
   -- decided by the core: GOp.decideSums / decideOdd / termCarries, Lookup.selects, the output, the stored law, the
   -- reads past the inputs (CertData.withReads)
   derived "reads", derived "sums", derived "odd", derived "carry", derived "blocks", derived "regroup",
   derived "joint", derived "addends", derived "selects", derived "oname", derived "draw", derived "unk",
   derived "vd",                                  -- its term labels' sizes, each its dim's (CertData.withSizes)
   -- read only as a decided read the strict check refuses (Linear.lean), or where the core decides it (Cert.readShare,
   -- Cert.coreOverlap's collision, floorPremised); `adPowers` only where AdamCompile.checkGroup derives the same
   checked "read_share", checked "mean_collision", checked "stack_depth", checked "hidden_diagonal",
   checked "private_input", checked "subgaussian_input", checked "nonpositive_input", checked "fixed_sums",
   checked "floor_bound", checked "adPowers",
   -- a use's P_eff: read only where it agrees with the core's (`fixedPositions`), held otherwise (`ops`)
   checked "positions",
   -- `certificate._law`: the stored law's (`store`, checked by `ops`), but `zero` off a zero store is the engine's
   -- (`onset.zero_init_params`), read in the strict check at the stored law's
   checked "law"] ++
  -- the op and its wiring, as traced (the frontend's FX sequence and argument check)
  (["in", "out", "kind", "fn", "pname", "same", "slots", "ord",
    -- its stream (`stream_of`) where its kind has a stream role (`Primitive.stream_role`)
    "stream",
    -- attributes the builder records, read off the module and held to the probe builds' power laws (`_Builder.compare`)
    "transpose", "norm_kind", "selects_entries", "normalized", "inserts_constant", "normalize", "selects_all",
    "zero_gain", "per", "keys", "queries", "depth", "size", "top", "rows", "block", "targets", "kernel", "batched",
    "memory", "erase", "defect", "copy_axis", "copy_axis_size", "support_over", "noise", "adFloor", "adLookup",
    -- a parameter use's or a fixed factor's fused literal (`base_factor`: GraphModel.factor at the trace base), read off
    -- the module (an SDPA scale, a scale op's constant); TermBind.factorFault ties the term's factor leaf to it
    "adUse", "adFactor",
    -- traced sizes and counts (dims at the probe builds; `base_uses`; a lookup's ids, `lookup_ids`)
    "pin", "pout", "over", "grp", "insizes", "infeat", "outsize", "lossDim", "lookup_ids", "lookup_uses", "pprefix",
    "tokenCount",
    "tokenPowers", "fanRows", "fanCols", "routed_group", "routed_output",
    -- the parameter as traced: its sharing, grouping, ball, storage view, trainability, init class, executed transpose,
    -- detached use, probe floors
    "group", "reused", "depthTied", "groups", "ball", "pview", "rawOrder", "tr", "store", "adInit", "execTranspose",
    "detached", "adFloorPolicy"].map graph)

/-- Every `assume` key: the derivation's stated assumptions and the trainer's declared run. -/
def assumeKeys : List Entry :=
  [declared "ua" "aligned", declared "st" "-", declared "pr" "-", declared "prd" "1", declared "aa" "aligned",
   declared "gs" "training", declared "vi" "1", declared "dc" "aligned", declared "ur" "-", declared "ic" "_",
   declared "ao" "-", declared "dt" "-", declared "cc" "_", declared "bm" "-", declared "hs" "0", declared "rme" "1",
   declared "aas" "-", declared "ds" "-", declared "el" "-", declared "adRun" "-", declared "adBatch" "-",
   declared "adSchedule" "-", declared "adClip" "-", declared "adSetup" "-",
   graph "adUnscaled"]                            -- the frontend's record of forward scalars the graph holds fixed

/-- Every line kind. -/
def lineKinds : List Entry :=
  -- the optimizer identity (W2 binds it to the executed step): without either line no step coefficient is rebuilt
  -- (StepCoef.readingOf) and a structure or rank read is a decided read (Linear.lean)
  [bound "xf" "optimizer identity" (some "-"), bound "sx" "optimizer identity" (some "-"),
   checked "xw",                                  -- witness data, read only by its binder (Optim.bindingOf)
   checked "wit",                                 -- witness data, read only by its binder (TermBind.witnesses)
   graph "op",
   graph "stream",                                -- the traced blocks (`roles.blocks`); Dependence.wellFormed
   graph "dim",                                   -- each dim's traced size, one per dim (CertData.withSizes)
   checked "var",                                 -- Cert.varFault, unnumbered
   declared "axis" "-",                           -- the ray the request names
   declared "assume" "-", declared "sstated" "-", declared "given" "-", declared "stated" "-",
   -- the engine's decisions: read only to refuse a premise (Cert.premised), so no verdict rests on one
   declared "decided" "-",
   -- re-justified by the core: rows by their replayed calls, the point and duals by the LP check, pins by `justify`
   checked "pin", checked "point", checked "row", checked "call", checked "why", checked "coef", checked "step",
   checked "disj", checked "proof", checked "ub"]

def family (key : String) : String := s!"trusted {key}"

/-- The what-if family accepting every trusted key's (as `decided` every decision of the engine's Python). -/
def everyKey : String := "trusted"

def find (entries : List Entry) (key : String) : Option Entry := entries.find? (·.key == key)

/-- The first of `keys` in `entries`' order. -/
def firstOf (entries : List Entry) (keys : List String) : Option String :=
  (entries.find? (keys.contains ·.key)).map (·.key)

/-- How a check reads the wire: the strict check's safe values (`substitute`), the families a what-if accepts, and the
    keys the solve binds by a check on witness data, by op output or parameter (`Chain.witnessBound`). -/
structure Reading where
  substitute : Bool := false
  accepts : List String := []
  bound : List (String × String) := []

/-- The wire's value of `e` at `scope` stands: accepted by a what-if or bound there. -/
def Reading.takes (r : Reading) (scope : String) (e : Entry) : Bool :=
  r.accepts.contains (family e.key) || r.accepts.contains everyKey || r.bound.contains (scope, e.key)

/-- The value the reading puts in place of the wire's, if any. -/
def Reading.safe (r : Reading) (scope : String) (e : Entry) : Option String :=
  if !r.substitute || r.takes scope e then none else match e.source with
    | .bound _ s | .trusted s => s
    | _ => none

/-- What reading one line's fields found: the keys it changed, the no-safe trusted values it carries (key and value)
    and the declared values off their quiet spelling (`key=value`). -/
structure Notes where
  changed : List String := []
  held : List (String × String) := []
  declared : List String := []

private def set (f : Protocol.Fields) (k v : String) : Protocol.Fields :=
  if f.any (·.1 == k) then f.map fun (k', w) => (k', if k' == k then v else w) else f ++ [(k, v)]

/-- A dropped term leaves the op's gradient flow unknown: it sends to every input and its parameter, through a bounded
    copy sum, which every gradient and attainment through it refuses (`csum`, `osum`). -/
def unterm (f : Protocol.Fields) : Protocol.Fields :=
  let ins := (Protocol.str f "in" "-").splitOn ";"
  let sends := if Protocol.str f "in" "-" == "-" then "-" else ";".intercalate (ins.map fun _ => "1")
  let live := if Protocol.str f "pname" "_" == "_" then "0" else "1"
  [("sends", sends), ("live", live), ("csum", "1"), ("osum", "1")].foldl (fun f (k, v) => set f k v) f

/-- Fields `f` of a line at `scope` as `r` reads them, over `entries`: a key not listed or derived is refused, each
    substituted value put in place (a dropped term with `unterm`). -/
def read (entries : List Entry) (r : Reading) (scope : String) (f : Protocol.Fields) :
    Except String (Protocol.Fields × Notes) := do
  let mut out := f
  let mut notes : Notes := {}
  for (k, v) in f do
    let some e := find entries k | throw s!"{k}: a field the core does not read (Core/Trust.lean)"
    match e.source with
    | .derived => throw s!"a sent {k} field (the core decides it)"
    | .declared => if !e.quiet v then notes := { notes with declared := notes.declared ++ [s!"{k}={v}"] }
    | .trusted none | .bound _ none =>
      if v != e.absent && !r.takes scope e then notes := { notes with held := notes.held ++ [(k, v)] }
    | _ => pure ()
  for e in entries do
    if let some safe := r.safe scope e then
      if Protocol.str f e.key e.absent != safe then
        out := set out e.key safe
        if e.key == "prog" then out := unterm out
        notes := { notes with changed := notes.changed ++ [e.key] }
  return (out, notes)

/-- `certificate._law` of a stored law (`parameter_law`): `-` without a parameter. -/
def storedLaw : String → String
  | "-" => "-"
  | "normal" => "gaussian"
  | "zero" | "const" => "const"
  | _ => "undrawn"

/-- A use's P_eff bound as declared: its builder's (`peff`), else the graph's (`pgraph`). -/
def peffOf (f : Protocol.Fields) : String :=
  match Protocol.str f "peff" "_" with
  | "_" => Protocol.str f "pgraph" "_"
  | s => s

/-- Whether the core reads a parameter use's P_eff as fixed (`1`): its declared P_eff bound (`peffOf`) and the traced
    count of the dims it is applied along (`pprefix`) are both fixed. P_eff counts the positions its weight gradient
    sums, at least one; that it is at most their product rests on the declaration and the trace, and a common part or
    rank cap only lowers it (`Proofs/Core/Positions.lean`). -/
def fixedPositions (f : Protocol.Fields) : Bool :=
  [peffOf f, Protocol.str f "pprefix" "_"].all fun m => (Protocol.parseMono m).toOption == some []

/-- What `read` leaves to an op line at `scope` (`wire` its fields as sent, `f` as read): its `law` the stored law's or
    `zero` (refused otherwise), a `zero` off a zero store the engine's, read at the stored law's where substituted; its
    `sends` one per input; a parameter use's `positions` the core's (`fixedPositions`) where the wire's is absent or
    agrees, held otherwise (and on an op without a parameter that sends one); and a two-sided key held where read at
    its absent spelling (`sends`, `live` of a term-less op with inputs or a parameter; a routed use's support, whose
    absence picks the unrouted rule). -/
def ops (r : Reading) (scope : String) (wire f : Protocol.Fields) : Except String (Protocol.Fields × Notes) := do
  let entry := fun k => (find opKeys k).getD (graph k)
  let law := Protocol.str f "law" "-"
  let store := Protocol.str f "store" "-"
  if law != storedLaw store && law != "zero" then throw s!"law {law}: not its stored law's ({storedLaw store})"
  let substituted := law == "zero" && store != "zero" && r.substitute && !r.takes scope (entry "law")
  let f := if substituted then set f "law" (storedLaw store) else f
  let ins := Protocol.str wire "in" "-"
  let arity := if ins == "-" then 0 else (ins.splitOn ";").length
  let sends := Protocol.str wire "sends" "-"
  if sends != "-" && (sends.splitOn ";").length != arity then throw s!"sends of {arity} inputs: {sends}"
  let termless := Protocol.str wire "prog" "-" == "-"
  let param := Protocol.str wire "pname" "_" != "_"
  let read := [("sends", termless && arity > 0), ("live", termless && param),
    ("support", Protocol.str wire "support_over" "_" != "_")]
  let sent := Protocol.str wire "positions" "_"
  let derived := param && fixedPositions f && (sent == "_" || (Protocol.parseMono sent).toOption == some [])
  let positions := if !derived && (param || sent != "_") && !r.takes scope (entry "positions") then
    [("positions", sent)] else []
  let held := positions ++ read.filterMap fun (k, applies) =>
    let e := entry k
    if applies && Protocol.str wire k e.absent == e.absent && !r.takes scope e then some (k, e.absent) else none
  return (if derived then set f "positions" "1" else f, { changed := if substituted then ["law"] else [], held })

-- no op key is an `assume` key: an op line cannot shadow an assumption its replay reads (`callFields`)
#guard opKeys.all fun e => (find assumeKeys e.key).isNone

end TensorEngine.Core.Trust
