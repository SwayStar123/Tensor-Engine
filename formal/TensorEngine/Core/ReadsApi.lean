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

   `reads.grid` adds a bit per node (a checked Drop), returning the mask of live single-position inputs.
   `reads.regroup` takes the same term, slot, physical seed bit and cut bit, returning the pulled seed bit.
   `reads.private` takes the feed DAG (use count, parent list) and returns one exclusivity bit per vertex.
   `reads.frame` joins all direct readers: vertex, count, then (target, frame, copy, axis, lo, hi).
   `reads.coordinates` takes the term and one built gcd per label; returns row, feature and partition facts.
   `reads.rows` checks that positions cannot be packed into the features of a row.
   `reads.term`, `reads.norms`, `reads.member`: label dictionary, upstream pair masks, topological nodes, root, input and
   output dim lists (`defn/reads.py`). The first returns per-input readings (a map as above, in `showReading`'s order:
   relation, block, kept, features, whole dims, passes, detached, lag, unsure, moves, covers; then keys, consumed,
   through, absent, locals), then the row count. The second returns normalization sum nodes with their direct feature
   inputs, if any. The last takes an input and a feature slot and returns its structural coverage bit. -/
import TensorEngine.Core.ReadsDemand
import TensorEngine.Core.Protocol
import TensorEngine.Core.Member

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

/-- A count expression nested at most `fuel` deep; each level takes a token, so the token count is enough. -/
def cexprF : Nat → Parser CExpr
  | 0 => throw "unexpected end of input"
  | fuel + 1 => do
    match ← token with
    | "c" => .const <$> int
    | "d" => do let i ← token; .dim i <$> int
    | "l" => .leaf <$> token
    | "+" => .add <$> (repeatP (cexprF fuel) (← nat))
    | "*" => .mul <$> (repeatP (cexprF fuel) (← nat))
    | "/" => do let a ← cexprF fuel; .floordiv a <$> cexprF fuel
    | "s" => do let e ← cexprF fuel; let a ← optInt; let b ← optInt; .slice e a b <$> optInt
    | "M" => .max <$> (repeatP (cexprF fuel) (← nat))
    | "m" => .min <$> (repeatP (cexprF fuel) (← nat))
    | "o" => do let k ← token; let v ← optInt; .other k v <$> (repeatP (cexprF fuel) (← nat))
    | "B" => bound <$> cexprF fuel
    | t => throw s!"expected a count expression, got '{t}'"

def cexpr : Parser CExpr := do cexprF (← get).length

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

/-- An index size nested at most `fuel` deep (as `cexprF`). -/
def sizeF : Nat → Parser Size
  | 0 => throw "unexpected end of input"
  | fuel + 1 => do
    match ← token with
    | "i" => .lit <$> int
    | "d" => .dim <$> token
    | "a" => .axis <$> nat
    | "r" => do let l ← nat; .round l <$> rat
    | "+" => do let a ← sizeF fuel; .add a <$> sizeF fuel
    | "*" => do let a ← sizeF fuel; .mul a <$> sizeF fuel
    | "/" => do let a ← sizeF fuel; .div a <$> sizeF fuel
    | "_" => pure .unknown
    | t => throw s!"expected an index size, got '{t}'"

def size : Parser Size := do sizeF (← get).length

def label : Parser Label := do
  let tag ← token
  let sort ← match tag with
    | "b" => pure Kind.batch | "p" => pure .position | "k" | "pair" => pure .key | "f" | "tiles" => pure .feature | "e" => pure .entries
    | t => throw s!"expected a label sort, got '{t}'"
  let base ← nat
  let scale ← nat
  let extent ← size
  if tag == "tiles" then
    let tiles ← repeatP (do pure (← rat, ← rat)) (← nat)
    return {sort, base, scale, extent, tiles}
  if tag == "pair" then
    let plain ← bit
    let nonempty ← bit
    let many ← bit
    let cap ← optInt
    return {sort, base, scale, extent, plain, nonempty, many, cap := cap.map Int.toNat}
  pure {sort, base, scale, extent}

def movement : Parser Movement := do
  let a ← nat
  let axes ← nats
  let ix ← match ← token with
    | "aff" => do
      let w ← nat
      let tap ← optInt
      let frames ← repeatP (do pure (⟨← size, ← size, ← size, ← size, ← size⟩ : Frame)) (← nat)
      pure (Action.affine w (tap.map Int.toNat) frames)
    | "roll" => do pure (.roll (← nat) (← size) (← bit))
    | "radix" => do pure (.radix axes (← nats))
    | "pick" => do pure (.pick (← int))
    | "slice" => do pure (.slice (← nat) (← optInt) (← optInt) (← optInt))
    | "gather" => do pure (.gather (← nat) (← repeatP int (← nat)))
    | "part" => do pure (.part (← nat) (← nat) (← nats))
    | "bc" => pure .copy
    | t => throw s!"expected an index instruction, got '{t}'"
  pure (a, axes, ix)

/-- Structural support is an upper bound. Only use normal half-range literals as lower witnesses. -/
def cellSupport (q : Rat) : Int :=
  if q == 0 then 0 else if q > -1/16384 && q < 1/16384 then -1 else 1

def node : Parser Node := do
  match ← token with
  | "in" => do let i ← nat; .input i <$> nats
  | "leaf" => .leaf <$> nats
  | "masked" => pure .masked
  | "slot" => .slot <$> nats
  | "ein" => do let ls ← nats; .ein ls <$> nats
  | "co" => do let ls ← nats; let m ← token; .co ls m <$> nats
  | "red" => do let ls ← nats; let o ← nats; pure (.red ls o (← nat) false)
  | "sum" => do let ls ← nats; let o ← nats; pure (.red ls o (← nat) true)
  | "sel" => do let ls ← nats; let l ← nat; .sel ls l <$> nat
  | "move" => do let ls ← nats; .move ls <$> repeatP movement (← nat)
  | "fold" => do let ls ← nats; let a ← nat; .fold ls a <$> nat
  | "shape" => do let ls ← nats; .shape ls <$> nat
  | "pred" => do
      let ls ← nats
      let op ← token
      if op == "1" then return .pred ls (.le (← nat) (← nat))
      if op == "band" then return .pred ls (.band (← nat) (← nat) (← nat) (← nat) (← size))
      if op == "coord" then return .pred ls (.coord (← nat))
      if op == "0" then return .pred ls .other
      throw "unknown predicate"
  | "buffer" => do
      let ls ← nats
      let rows ← optInt
      if rows.any (· ≤ 0) then throw "invalid buffer row count"
      return .table ls (rows.map Int.toNat) []
  | tag@"matrix" | tag@"fixed" => do
      let ls ← nats
      let rows ← repeatP (do repeatP rat (← nat)) (← nat)
      let width := (rows.head?.getD []).length
      unless width > 0 && rows.all (fun r => r.length == width) do throw "invalid table"
      if tag == "fixed" then return .table ls (some rows.eraseDups.length) []
      unless ls.length == 2 do throw "invalid matrix rank"
      return .table ls (some rows.length) (rows.map fun row => row.map cellSupport)
  | "stop" => do let ls ← nats; .stop ls <$> nat
  | "draw" => .draw <$> nats
  | "opaque" => do let ls ← nats; .opaque ls <$> nats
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
  let features := showList (fun f => " ".intercalate [f.kind, f.outDim, f.inDim, showRat f.lo, showRat f.hi])
    r.map.features
  let rel := if r.same then "window 2" else showRel r.map.rel
  " ".intercalate [rel, (r.block.getD "_"), showBit r.kept, features, showList id r.map.whole, showBit r.map.passes,
    showBit r.map.detached, toString r.map.lag, showBit r.map.unsure, showBit r.map.moves, showBit r.map.covers,
    (if r.needsTwo then r.keys ++ "2" else r.keys), showBit r.keyConsumed,
    showBit r.through, showVerdict r.absent, showList showVerdict r.local_]

def origin : Parser Origin := do
  match ← token with
  | "pair" => pure .pair
  | "unknown" | "separate" => pure .unknown
  | "via" => .via <$> repeatP (do pure (← nat, ← token, ← token)) (← nat)
  | t => throw s!"expected a pair origin, got '{t}'"

/-- A term (label dictionary, upstream pair masks, topological nodes, root) with its input and output dims, checked
    well formed. -/
def termDims : Parser (Term × List Dims × Dims) := do
  let labels ← repeatP label (← nat)
  let masks ← repeatP (do let k ← nat; pure (k, Shows.window (← bit))) (← nat)
  let nodes ← repeatP node (← nat)
  let root ← nat
  let xs ← repeatP dims (← nat)
  let t := (⟨labels.toArray, nodes.toArray, root, masks⟩ : Term)
  let y ← dims
  unless wellFormed t xs y do throw "malformed term DAG"
  pure (t, xs, y)

def showCoordinates (t : Term) (x y : Dims) (built : Array Nat) : String :=
  let shared := sharedAxes x y
  let localAxes := shared.filter (keptAxis t y)
  let same := rowView t true
  let view := rowView t false
  let stable := rowIndependent t
  let allEntries := regroups t 0 t.nodes.size t.root
  let single := singleGrid t (Term.node t t.root).labels
  let part := match partitionOf t x y with
    | some p =>
      let (cells, scaled) := partitionCells t built p
      if cells == 0 then "_" else " ".intercalate
        [toString p.joint, toString p.major, toString p.minor, toString cells, showBit p.split, showBit scaled]
    | none => "_"
  " ".intercalate [showBit same, showBit view, showBit stable, showBit allEntries, showBit single,
    showBit (shared.all (keptAxis t y)), showList Prod.fst localAxes, part]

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
  | "reads.coordinates" =>
      let (t, xs, y) ← termDims
      let [x] := xs | throw "expected one source"
      return showCoordinates t x y (← repeatP nat t.labels.size).toArray
  | "reads.private" =>
      let g ← repeatP (do
        let uses ← nat
        pure (⟨uses, ← repeatP nat (← nat)⟩ : Feed)) (← nat)
      return " ".intercalate ((privateFeeds g.toArray g.length).toList.map showBit)
  | "reads.frame" =>
      let n ← nat
      let es ← repeatP (do
        let target ← nat
        let frame ← nat
        let copy ← bit
        let axis ← nat
        let lo ← rat
        pure (⟨target, frame, copy, axis, lo, ← rat⟩ : RowReader)) (← nat)
      return toString (rowFrame n es)
  | "reads.pairs" => return showBit (aligned (← repeatP origin (← nat)))
  | tag@"reads.term" | tag@"reads.norms" | tag@"reads.member" | tag@"reads.regroup" | tag@"reads.rows" | tag@"reads.grid" => do
      let (t, xs, y) ← termDims
      if tag == "reads.grid" then return toString (gridMask t (← repeatP bit t.nodes.size).toArray)
      if tag == "reads.rows" then return showBit (separatesRows t)
      if tag == "reads.regroup" then return showBit (coversRegroup t (← nat) (← bit) (← bit))
      if tag == "reads.member" then
        let i ← nat
        let k ← nat
        let some (_, l) := xs[i]?.bind (·[k]?) | return "0"
        return showBit (Member.covers t i l)
      if tag == "reads.norms" then
        return showList (fun (n, i) => toString n ++ " " ++ (i.map toString).getD "_") (normalizers t)
      let (rs, rows) := readings t xs y
      pure (showList showReading rs ++ " " ++ (rows.map toString).getD "_")
  | t => throw s!"unknown op '{t}'"

def run : Parser String := do
  let answer ← op
  if !(← get).isEmpty then throw "trailing input"
  pure answer

end TensorEngine.Core.ReadsApi
