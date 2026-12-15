/- The read ops' protocol (`Core/Api.lean` dispatches `reads.*` here; `tensor_engine/index_maps.py` writes them).

   Tokens: an int is decimal; a rational `<num> <den>`; an optional int `_` or an int; ids (leaves, dims) are tokens
   without whitespace. A count expression is `c <n>`, `d <id> <extent>`, `l <id>`, `+ <k> e…`, `* <k> e…`, `/ e e`,
   `s e <start> <stop> <step>`, `M <k> e…` (max), `m <k> e…` (min), `o <kind> <exact> <k> e…`, and in a floor
   `B e` for `bound e`. A span is `F` (free), `N` (not derived) or `E e`. A floor is `_` or a count expression.
   A flat read is `<must> <may> <anyRead 0|1> <every 0|1> <k>
   (<dim> <j> (<lo> <hi>)…)… <missing>`, a position set `_` (every one) or `<k> <int>…`; a read is a flat read then
   `<k>` blocks. A map is its relation (`identity`, `pfx`, `across`, `all`, `permute`, `gather`, `regroup`, `top`,
   `reduce`, `block`, `pick <k>`, `slice <b> <b> <b>` with a bound `_`, `i <n>` or `?`, `part <i>`, `table <k>
   (<j> <int>…)…`, `window 0|1`), `<k>` features `<kind> <out> <in> <lo> <hi>`, `<k>` whole dims, then `<passes>
   <detached> <lag> <unsure> <moves> <covers 0|1>`, then `<k>` regroups `<joint> <major> <minor> <cells> <split 0|1> <scaled
   0|1>`. An input is `<map> <span> <floor> <k> <dim>…`.

   Ops: `reads.pull <ev> <F> <k> <input>… <span> <k> <dim>… <read>` answers `<k> <read>…` (`pullAt`);
   `reads.pullev <k> <input>… <span> <k> <dim>… <read>` answers the reads and the thresholds `<k> (<k> <id>… <F>)…`
   (`pullEventually`); `reads.join <read> <read>`; `reads.seed <F> <floor>` (`seedAt`); `reads.seedev <floor>`;
   `reads.mask <queries> <keys> <count> <width> <ratio> <b> <c>` answers lag or `_`, then short 0|1;
   `reads.flow <form> <k> <rows>… <j> <life>… <caps>` returns rows (zone, life, thresholds one/two, short);
   `reads.demand <use> <x> <y> <k> <needs>… <j> <siblings>… <key> <inherited> <full> <uniform>`
   `whole` gives value classes, siblings give lag and separation. Returns need, unlocated flag, lag (`_` if unsure).
   `reads.atleast <F> <e> <c>` answers `true` / `false`; `reads.combine <read> <read>` (`combine`).

   `reads.term <k> <label>… <k> <node>… <root> <k> <dims>… <dims>` (`Term.readings`): a label is its sort (`b`, `p`,
   `k`, `f`) and what it shows (`-`, `all`, `w0`, `w1`: a window, unsure); a node `in <i> <ls>`, `leaf <ls>`,
   `slot <ls>`, `ein <ls> <ns>`, `co <ls> <mul> <ns>`, `red <ls> <ls> <n>`, `sel <ls> <l> <n>`, `win <ls> <covers> <n>`
   or `rec <ls> <ns> <n> <ns> <n> <n>`, lists `<k> <nat>…`; dims `<k> (<dim> <label>)…`, the inputs'
   then the output's. It answers `<k>` readings `<map> <keys> <consumed> <absent> <k> <local>…` (a verdict `0`, `1`
   or `_`) and the rows (`_` or an int), a map as above through `<covers>` (no regroup list). -/
import TensorEngine.Core.ReadsDemand
import TensorEngine.Core.Protocol
import TensorEngine.Core.Term

namespace TensorEngine.Core.ReadsApi

open TensorEngine.Core.Protocol TensorEngine.Core.Reads TensorEngine.Core.Term

def bit : Parser Bool := do
  match ← token with
  | "0" => pure false
  | "1" => pure true
  | t => throw s!"expected 0 or 1, got '{t}'"

def optInt : Parser (Option Int) := do
  match ← get with
  | "_" :: ts => set ts; pure none
  | _ => some <$> int

partial def cexpr : Parser CExpr := do
  match ← token with
  | "c" => .const <$> int
  | "d" => do let i ← token; .dim i <$> int
  | "l" => .leaf <$> token
  | "+" => .add <$> (repeatP cexpr (← nat))
  | "*" => .mul <$> (repeatP cexpr (← nat))
  | "/" => do let a ← cexpr; .floordiv a <$> cexpr
  | "s" => do let e ← cexpr; let a ← optInt; let b ← optInt; .slice e a b <$> optInt
  | "M" => .max <$> (repeatP cexpr (← nat))
  | "m" => .min <$> (repeatP cexpr (← nat))
  | "o" => do let k ← token; let v ← optInt; .other k v <$> (repeatP cexpr (← nat))
  | "B" => bound <$> cexpr
  | t => throw s!"expected a count expression, got '{t}'"

def span : Parser Span := do
  match ← token with
  | "F" => pure .free
  | "N" => pure .none
  | "E" => .expr <$> cexpr
  | t => throw s!"expected a span, got '{t}'"

def floor : Parser (Option CExpr) := do
  match ← get with
  | "_" :: ts => set ts; pure none
  | _ => some <$> cexpr

def positions : Parser (Option (List Int)) := do
  match ← get with
  | "_" :: ts => set ts; pure none
  | _ => some <$> (norm <$> repeatP int (← nat))

def flat : Parser Flat := do
  let must ← positions
  let may ← positions
  let anyRead ← bit
  let every ← bit
  let features ← repeatP (do let d ← token; pure (d, ← repeatP (do let lo ← rat; pure (lo, ← rat)) (← nat))) (← nat)
  let missing ← repeatP nat (← nat)
  pure ⟨must, may, anyRead, features, normNat missing, every⟩

def reads : Parser Reads := do
  let f ← flat
  pure { f with blocks := ← repeatP flat (← nat) }

def bound_ : Parser Bound := do
  match ← token with
  | "_" => pure .none
  | "i" => .lit <$> int
  | "?" => pure .other
  | t => throw s!"expected a slice bound, got '{t}'"

def rel : Parser Rel := do
  match ← token with
  | "identity" => pure .identity
  | "pfx" => pure .pfx
  | "across" => pure .across
  | "all" => pure .all
  | "permute" => pure .permute
  | "gather" => pure .gather
  | "regroup" => pure .regroup
  | "top" => pure .top
  | "reduce" => pure .reduce
  | "block" => pure .block
  | "pick" => .pick <$> int
  | "slice" => do let a ← bound_; let b ← bound_; .slice a b <$> bound_
  | "part" => .part <$> nat
  | "table" => .table <$> repeatP (do repeatP int (← nat)) (← nat)
  | "window" => .window <$> bit
  | t => throw s!"expected a relation, got '{t}'"

def map : Parser Map := do
  let r ← rel
  let features ← repeatP (do
    let kind ← token
    let out ← token
    let inn ← token
    let lo ← rat
    pure (⟨kind, out, inn, lo, ← rat⟩ : Feature)) (← nat)
  let whole ← repeatP token (← nat)
  let passes ← bit
  let detached ← bit
  let lag ← nat
  let unsure ← bit
  let moves ← bit
  let covers ← bit
  let regroups ← repeatP (do
    let joint ← token
    let major ← token
    let minor ← token
    let cells ← nat
    let split ← bit
    pure (⟨joint, major, minor, cells, split, ← bit⟩ : Regroup)) (← nat)
  pure ⟨r, features, passes, detached, lag, unsure, whole, moves, covers, regroups⟩

def input : Parser Input := do
  let m ← map
  let s ← span
  let f ← floor
  pure ⟨m, s, f, ← repeatP token (← nat)⟩

def showInt (n : Int) : String := toString n

def showPositions : Option (List Int) → String
  | none => "_"
  | some ks => " ".intercalate (toString ks.length :: ks.map showInt)

def showRat (q : Rat) : String := s!"{q.num} {q.den}"

def showBit (b : Bool) : String := if b then "1" else "0"

def showFlat (f : Flat) : String :=
  " ".intercalate [showPositions f.must, showPositions f.may, showBit f.anyRead, showBit f.every,
    " ".intercalate (toString f.features.length :: f.features.map fun (d, ps) =>
      " ".intercalate (d :: toString ps.length :: ps.map fun (lo, hi) => showRat lo ++ " " ++ showRat hi)),
    " ".intercalate (toString f.missing.length :: f.missing.map toString)]

def showReads (r : Reads) : String :=
  " ".intercalate (showFlat r.toFlat :: toString r.blocks.length :: r.blocks.map showFlat)

def showThresholds (ts : List Threshold) : String :=
  " ".intercalate (toString ts.length :: ts.map fun (ls, F) =>
    " ".intercalate (toString ls.length :: ls ++ [toString F]))

def showList {α : Type} (show_ : α → String) (xs : List α) : String :=
  " ".intercalate (toString xs.length :: xs.map show_)

def life : Parser Life := do
  match ← token with
  | "live" => pure .live
  | "distinct" => pure .distinct
  | _ => pure .unknown

def optNat : Parser (Option Nat) := do
  let t ← token
  if t == "_" then return none
  match t.toNat? with
  | some n => return some n
  | none => throw "bad row threshold"

def rows : Parser Rows := do
  let z ← token
  let zone := match z with
    | "clear" => Zone.clear
    | "raw" => .raw
    | "masked" => .masked
    | "joint" => .joint
    | "weights" => .weights
    | _ => .lost
  pure ⟨zone, ← life, ← optNat, ← optNat, ← bit⟩

def showRows (r : Rows) : String :=
  let z := match r.zone with
    | .clear => "clear"
    | .raw => "raw"
    | .masked => "masked"
    | .joint => "joint"
    | .weights => "weights"
    | .lost => "lost"
  let l := match r.life with
    | .unknown => "unknown"
    | .live => "live"
    | .distinct => "distinct"
  " ".intercalate [z, l, (r.one.map toString).getD "_", (r.two.map toString).getD "_", if r.short then "1" else "0"]

def rowForm : Parser Form := do
  match ← token with
  | "sum" => pure .sum
  | "scores" => pure .scores
  | "mask" => pure .mask
  | "join" => pure .join
  | "normalize" => pure .normalize
  | "consume" => pure .consume
  | "entry" => return .entry (← bit) (← bit)
  | _ => pure .other

def rowUse : Parser Use := do
  match ← token with
  | "whole" => return .whole (← repeatP life (← nat))
  | "sink" => pure .sink
  | "normalize" => pure .normalize
  | "partition" => pure .part
  | "pass" => pure .pass
  | "mask" => pure .mask
  | "seed" => pure .seed
  | _ => pure .stop

def needs := [Need.unknown, .whole, .single, .compete, .partOne, .partTwo]

def rowDemand : Parser String := do
  let use ← rowUse
  let x ← rows
  let y ← rows
  let ds ← repeatP (do pure (needs.getD (← nat) .unknown)) (← nat)
  let others ← repeatP (do return (← optNat, ← bit)) (← nat)
  let (d, u, lag) := demand use x y ds others (← bit) (← bit) (← bit) (← bit)
  pure s!"{needs.idxOf d} {if u then 1 else 0} {(lag.map toString).getD "_"}"

def nats : Parser (List Nat) := do repeatP nat (← nat)

def label : Parser Label := do
  let sort ← match ← token with
    | "b" => pure Kind.batch | "p" => pure .position | "k" => pure .key | "f" => pure .feature
    | t => throw s!"expected a label sort, got '{t}'"
  match ← token with
  | "-" => pure {sort}
  | "all" => pure {sort, shows := .all}
  | "w0" => pure {sort, shows := .window false}
  | "w1" => pure {sort, shows := .window true}
  | t => throw s!"expected what a label shows, got '{t}'"

def node : Parser Node := do
  match ← token with
  | "in" => do let i ← nat; .input i <$> nats
  | "leaf" => .leaf <$> nats
  | "slot" => .slot <$> nats
  | "ein" => do let ls ← nats; .ein ls <$> nats
  | "co" => do let ls ← nats; let m ← bit; .co ls m <$> nats
  | "red" => do let ls ← nats; let o ← nats; .red ls o <$> nat
  | "sel" => do let ls ← nats; let l ← nat; .sel ls l <$> nat
  | "win" => do let ls ← nats; let c ← bit; .window ls c <$> nat
  | "rec" => do
      let ls ← nats
      let args ← nats
      let s ← nat
      let at_ ← nats
      let nx ← nat
      .recur ls args s at_ nx <$> nat
  | t => throw s!"expected a term node, got '{t}'"

def dims : Parser Dims := do repeatP (do let d ← token; pure (d, ← nat)) (← nat)

def showBound : Bound → String | .none => "_" | .lit n => s!"i {n}" | .other => "?"

/-- A relation as `rel` parses it. -/
def showRel : Rel → String
  | .identity => "identity" | .pfx => "pfx" | .across => "across" | .all => "all" | .permute => "permute"
  | .gather => "gather" | .regroup => "regroup" | .top => "top" | .reduce => "reduce" | .block => "block"
  | .pick k => s!"pick {k}"
  | .slice a b c => s!"slice {showBound a} {showBound b} {showBound c}"
  | .part i => s!"part {i}"
  | .table ss => showList (showList showInt) ss |> ("table " ++ ·)
  | .window c => s!"window {showBit c}"

def showVerdict : Option Bool → String | none => "_" | some b => showBit b

def showReading (r : Reading) : String :=
  " ".intercalate [showRel r.map.rel, "0", showList id r.map.whole, showBit r.map.passes, showBit r.map.detached,
    toString r.map.lag, showBit r.map.unsure, showBit r.map.moves, showBit r.map.covers, r.keys, showBit r.keyConsumed,
    showVerdict r.absent, showList showVerdict r.local_]

def op : Parser String := do
  match ← token with
  | "reads.flow" =>
      let form ← rowForm
      let xs ← repeatP rows (← nat)
      let values ← repeatP life (← nat)
      pure (showRows (flow form xs values (← rows)))
  | "reads.demand" => rowDemand
  | "reads.pull" =>
      let ev ← bit
      let F ← nat
      let ins ← repeatP input (← nat)
      let s ← span
      let ys ← repeatP token (← nat)
      pure (showList showReads (pullAt ev (fun _ => F) ins s ys (← reads)))
  | "reads.pullev" =>
      let ins ← repeatP input (← nat)
      let s ← span
      let ys ← repeatP token (← nat)
      let (rs, ts) := pullEventually ins s ys (← reads)
      pure (showList showReads rs ++ " " ++ showThresholds ts)
  | "reads.join" => do let a ← reads; pure (showReads (join a (← reads)))
  | "reads.seed" => do let F ← nat; pure (showFlat (seedAt (fun _ => F) (← floor)))
  | "reads.combine" => do let p ← reads; pure (showReads (combine p (← reads)))
  | "reads.seedev" =>
      let (f, ts) := seedEventually (← floor)
      pure (showFlat f ++ " " ++ showThresholds ts)
  | "reads.mask" =>
      let q ← span
      let keys ← cexpr
      let count ← cexpr
      let width ← cexpr
      let ratio ← optInt
      let b ← nat
      let (lag, impossible) := maskLag q keys count width ratio b (← nat)
      pure (((lag.map toString).getD "_") ++ if impossible then " 1" else " 0")
  | "reads.atleast" => do
      let F ← nat
      let e ← cexpr
      pure (toString (atLeastAt F e (← int)))
  | "reads.term" => do
      let labels ← repeatP label (← nat)
      let nodes ← repeatP node (← nat)
      let root ← nat
      let xs ← repeatP dims (← nat)
      let (rs, rows) := readings ⟨labels.toArray, nodes.toArray, root⟩ xs (← dims)
      pure (showList showReading rs ++ " " ++ (rows.map toString).getD "_")
  | t => throw s!"unknown op '{t}'"

def run : Parser String := do
  let answer ← op
  if !(← get).isEmpty then throw "trailing input"
  pure answer

end TensorEngine.Core.ReadsApi
