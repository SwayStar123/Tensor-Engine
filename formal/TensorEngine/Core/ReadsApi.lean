/- The read ops' protocol (`Core/Api.lean` dispatches `reads.*` here; `tensor_engine/index_maps.py` writes them).

   Tokens: an int is decimal; a rational `<num> <den>`; an optional int `_` or an int; ids (leaves, dims) are tokens
   without whitespace. A count expression is `c <n>`, `d <id> <extent>`, `l <id>`, `+ <k> e…`, `* <k> e…`, `/ e e`,
   `s e <start> <stop> <step>`, `M <k> e…` (max), `m <k> e…` (min), `o <kind> <exact> <k> e…`, and in a floor
   `B e` for `bound e`. A span is `F` (free), `N` (not derived) or `E e`; a floor `_` or a count expression. A flat
   read is `<must> <may> <anyRead 0|1> <k> (<dim> <j> (<lo> <hi>)…)… <missing>`, a position set `_` (every one) or
   `<k> <int>…`; a read is a flat read then `<k>` blocks. A map is its relation (`identity`, `pfx`, `across`, `all`,
   `permute`, `gather`, `regroup`, `top`, `reduce`, `block`, `pick <k>`, `slice <b> <b> <b>` with a bound `_`, `i <n>`
   or `?`, `part <i>`, `table <k> (<j> <int>…)…`, `window 0|1`), `<k>` features `<kind> <out> <in> <lo> <hi>`, then
   `<passes> <detached> <lag> <unsure>`. An input is `<map> <span> <floor> <k> <dim>…`.

   Ops: `reads.pull <ev> <F> <k> <input>… <span> <k> <dim>… <read>` answers `<k> <read>…` (`pullAt`);
   `reads.pullev <k> <input>… <span> <k> <dim>… <read>` answers the reads and the thresholds `<k> (<k> <id>… <F>)…`
   (`pullEventually`); `reads.join <read> <read>`; `reads.seed <F> <floor>` (`seedAt`); `reads.seedev <floor>`;
   `reads.atleast <F> <e> <c>` answers `true` / `false`; `reads.combine <read> <read>` (`combine`).

   `reads.term`, `reads.norms`, `reads.member`: label dictionary, upstream pair masks, topological nodes, root, input and
   output dim lists (`defn/reads.py`). The first returns per-input maps, key and locality readings, then the
   row count. The second returns normalization sum nodes with their direct feature inputs, if any.
   The last takes an input and a feature slot and returns its structural coverage bit. -/
import TensorEngine.Core.Protocol
import TensorEngine.Core.Member

import TensorEngine.Core.Homogeneous
import TensorEngine.Core.EquivShape
import TensorEngine.Core.CopyAction
import TensorEngine.Core.ActionPull
import TensorEngine.Core.Initial
import TensorEngine.Core.Translation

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
  let features ← repeatP (do let d ← token; pure (d, ← repeatP (do let lo ← rat; pure (lo, ← rat)) (← nat))) (← nat)
  let missing ← repeatP nat (← nat)
  pure ⟨must, may, anyRead, features, normNat missing⟩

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
  let passes ← bit
  let detached ← bit
  let lag ← nat
  pure ⟨r, features, passes, detached, lag, ← bit⟩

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

def showFlat (f : Flat) : String :=
  " ".intercalate [showPositions f.must, showPositions f.may, if f.anyRead then "1" else "0",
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

def nats : Parser (List Nat) := do repeatP nat (← nat)

partial def size : Parser Size := do
  match ← token with
  | "i" => .lit <$> int
  | "d" => .dim <$> token
  | "a" => .axis <$> nat
  | "r" => do let l ← nat; .round l <$> rat
  | "+" => do let a ← size; .add a <$> size
  | "*" => do let a ← size; .mul a <$> size
  | "/" => do let a ← size; .div a <$> size
  | "_" => pure .unknown
  | t => throw s!"expected an index size, got '{t}'"

def label : Parser Label := do
  let tag ← token
  let sort ← match tag with
    | "s" => pure Kind.storage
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

def showBit (b : Bool) : String := if b then "1" else "0"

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
  " ".intercalate [rel, (r.block.getD "_"), showBit r.kept, features, showBit r.map.passes,
    showBit r.map.detached, toString r.map.lag, showBit r.map.unsure, (if r.needsTwo then r.keys ++ "2" else r.keys), showBit r.keyConsumed,
    showBit r.through, showVerdict r.absent, showList showVerdict r.local_]

def origin : Parser Origin := do
  match ← token with
  | "pair" => pure .pair
  | "unknown" | "separate" => pure .unknown
  | "via" => .via <$> repeatP (do pure (← nat, ← token, ← token)) (← nat)
  | t => throw s!"expected a pair origin, got '{t}'"

def detail : Parser Equiv.Detail := do
  match ← token with
  | "in" => pure {tag := "in", rank := ← nat}
  | "red" => pure {tag := ← token, groups := ← nat, axes := ← bit}
  | "param" => pure {tag := "param", sides := ← repeatP token (← nat)}
  | "factor" =>
    let fixedPower ← bit
    let coefficient ← if ← bit then some <$> rat else pure none
    pure {tag := "factor", fixedPower, coefficient}
  | "select" =>
    let fixed ← bit
    let k ← nat
    let finite ← bit
    pure {tag := "select", groups := if fixed && !finite then k else 0}
  | tag@"literal" | tag@"lookup" =>
    let extents ← nats
    let widths ← nats
    let values ← repeatP rat (← nat)
    pure {tag, extents, widths, values := values.toArray}
  | t => pure { tag := t }

def sign : Parser Equiv.Sign := do
  match ← token with
  | "z" => pure .zero
  | "1" => pure .even
  | "-1" => pure .odd
  | "0" => pure .unknown
  | s => throw s!"invalid sign {s}"

def given (p : Equiv.Program) : Parser Equiv.Given := do
  let shared ← bit
  let axes ← repeatP nats p.xs.length
  let sums ← repeatP nats p.xs.length
  return ⟨axes.toArray, sums.toArray, shared⟩

def showSign : Equiv.Sign → String
  | .zero | .even => "1"
  | .odd => "-1"
  | .unknown => "0"

def showProjection (r : Equiv.Projection) : String :=
  let source := match r.source with
    | .constant => "constant"
    | .addition _ => "addition"
    | .factor => "factor"
    | .matrix tr growing => s!"matrix {showBit tr} {showBit growing}"
    | .projection => "projection"
  let reduction := match r.reduction with
    | .none => "none"
    | .positions => "positions"
    | .sum ls => "sum " ++ showList toString ls
    | .state q k j => s!"state {q} {k} {j}"
    | .product paired n ls rs =>
      " ".intercalate [if paired then "paired" else "product", toString n, showList toString ls, showList toString rs]
  source ++ " " ++ reduction

def actions (p : Equiv.Program) : Parser String := do
  match ← token with
  | "observe" => return showProjection (Equiv.projection p)
  | "init" =>
    let law : Equiv.Sign.Law := ⟨← bit, ← bit, ← bit, ← bit, ← bit, ← bit⟩
    let own ← bit
    let inputs ← repeatP sign p.xs.length
    return showSign (Equiv.Sign.initial p law own inputs.toArray (← sign) (← sign))
  | "pull" =>
    let g ← given p
    let out ← repeatP token (← nat)
    return showList (showList id) (Equiv.invariances p g out (← bit) (← bit))
  | "identical" =>
    return showList toString (Equiv.identical p (← given p))
  | "copies" =>
    return showList (fun (j,k) => toString j ++ " " ++ (k.map toString).getD "_") (Equiv.copies p)
  | "shape" =>
    let z := Equiv.shape p
    let x := p.t.nodes[p.t.root]!
    let ordered := (Term.normalizer p.t x).filter fun r =>
      !r.extra && Equiv.direct p.t r.logits == some 0 && Equiv.commonShift p r.axis
    let axes := p.y.filter fun (_,l) => z.order || ordered.any (·.axis == l)
    let coordinates := match Equiv.view p z with
      | .unknown => "_"
      | .order ks => "order " ++ showList toString ks
      | .regroup a b => s!"regroup {a} {b}"
    let factor := match Equiv.multiplier p with
      | none => "_"
      | some (q,powered) => (if powered then "powered " else "unit ") ++ showRat q
    let sum := z.gather && (z.value.isNone || p.t.nodes.any fun n => n matches .move ..)
    return " ".intercalate [showBit (z.degree ≤ 1), showBit sum, showBit (Equiv.history p),
      showBit (Equiv.diagonal p), factor, (z.value.map toString).getD "_",
      showList toString (Equiv.exchange p), showList Prod.fst axes,
      showList Prod.fst (p.y.filter fun (_,l) => Equiv.signAxis p l), showList id (Equiv.blocked p),
      showList toString (Equiv.carriers p), showList toString (Equiv.fixedSums p), showBit p.storage, coordinates]
  | "coordinate" =>
    let dims ← repeatP token (← nat)
    let w := Equiv.Weight.infer p true
    let free := Equiv.coeff w.degree 0 == 1 && w.ties.all (fun t => Equiv.coeff t 0 == 0)
    return if free && Equiv.rowMap p dims then "0" else "_"
  | "scale" =>
    let w := Equiv.Weight.infer p (← bit)
    let ties := Equiv.Weight.equations p.count w
    let pinned := ties.filterMap fun f => match f with
      | [(i,_)] => some i
      | _ => none
    let degrees := (List.range p.count).filterMap fun j =>
      if pinned.contains j then none else some (j, Equiv.coeff w.degree j)
    let form := showList fun (i,q) => toString i ++ " " ++ showRat q
    return " ".intercalate [form degrees, showList form (ties.filter fun f => f.length > 1),
      showList toString w.stated.eraseDups]
  | "odd" => return " ".intercalate ((Equiv.Sign.oddSlots p).map toString)
  | "flip" =>
    let inputs ← repeatP sign p.count
    return showSign (Equiv.Sign.result p inputs.toArray)
  | s => throw s!"invalid action {s}"

def op : Parser String := do
  match ← token with
  | "reads.inherit" =>
    let out ← repeatP token (← nat)
    let rows ← repeatP (do
      let own ← repeatP token (← nat)
      let direct ← repeatP token (← nat)
      let wise ← bit
      let scalar ← bit
      let degree ← rat
      let constraints ← repeatP rat (← nat)
      pure (Equiv.inheritAction out own direct wise scalar degree constraints (← bit))) (← nat)
    return showList (showList id) rows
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
  | "reads.atleast" => do
      let F ← nat
      let e ← cexpr
      pure (toString (atLeastAt F e (← int)))
  | "reads.pairs" => return showBit (aligned (← repeatP origin (← nat)))
  | tag@"reads.term" | tag@"reads.norms" | tag@"reads.member" | tag@"reads.action" => do
      let labels ← repeatP label (← nat)
      let masks ← repeatP (do let k ← nat; pure (k, Shows.window (← bit))) (← nat)
      let nodes ← repeatP node (← nat)
      let root ← nat
      let xs ← repeatP dims (← nat)
      let t := (⟨labels.toArray, nodes.toArray, root, masks⟩ : Term)
      let y ← dims
      if tag != "reads.action" && t.labels.any (·.sort == .storage) then throw "unplaced axis"
      unless wellFormed t xs y do throw "malformed term DAG"
      if tag == "reads.action" then
        let param ← bit
        let extra ← repeatP detail nodes.length
        let counts ← repeatP (do
          let id ← nat
          let powers ← repeatP rat (← nat)
          pure (id, powers.any (· > 0))) labels.length
        let laws : Equiv.Counts := ⟨(counts.map Prod.fst).toArray, (counts.map Prod.snd).toArray,
          ← nat, ← nat, ← bit⟩
        let facts ← repeatP token (← nat)
        return ← actions ⟨t, xs, y, param, extra.toArray, laws, facts⟩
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
