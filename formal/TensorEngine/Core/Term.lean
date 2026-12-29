/- A primitive's term (`tensor_engine/defn/term.py`) as the read analysis sees it, and the read map composed from it
   (`tensor_engine/defn/reads.py`): per op input its `Reads.Map`, its key reading, which of its dims it stays local
   along, and whether it sums its key axis away.

   The term is a DAG of nodes, each over labels (one coordinate space each), operands before their users. Each
   instruction relates a coordinate of an operand's label to its own: the same coordinate (`point`), every one
   (`whole`: a contraction, a reduction, a top-k along it), those up to it (`pfx`: a recurrence's state carries earlier
   positions), a window of them (`window`: a convolution's patches), or not known (`top`). A path composes them
   (`Mode.then`), paths join (`Mode.join`); an input dim whose label is read `whole` is one of its map's `whole` dims,
   unless a `sel` in an operand of an instruction on its path selects along it (route's values beside its top-k
   weights: the other experts are read by none). Inside a recurrence the state's reading is the least fixpoint of its
   reading by the output and by the next state; an operand reaching the next state only as a factor of the state
   (a decay) is never read at the first position (the state is zero there). Soundness:
   `Proofs/Core/Term.lean`. -/
import TensorEngine.Core.Reads
import TensorEngine.Core.Step
import TensorEngine.Core.TermIndex

namespace TensorEngine.Core.Term

open TensorEngine.Core.Reads

/-- The subgraph carrying a pair of axes, from contractions to a mask's input. -/
inductive Origin where
  | pair
  | unknown
  | via (links : List (Nat × String × String))

def Origin.keeps (i : Nat) : Origin → Bool
  | .pair => true
  | .unknown => false
  | .via links => !links.isEmpty && links.all fun (j, p, k) => j < i && p == "identity" && k == "identity"

def aligned (nodes : List Origin) : Bool :=
  !nodes.isEmpty && nodes.zipIdx.all fun (n,i) => n.keeps i

inductive Kind where
  | batch | position | key | feature | entries
  deriving Repr, Inhabited, BEq

/-- What a key label shows: every key, or a window of them (`unsure`: a row may show none). -/
inductive Shows where
  | none | all
  | window (unsure : Bool)
  deriving Repr, Inhabited, BEq

structure Label where
  sort : Kind
  base : Nat
  scale : Nat
  extent : Size
  plain : Bool := false
  nonempty : Bool := false
  many : Bool := false
  cap : Option Nat := none
  tiles : List (Rat × Rat) := []
  deriving Repr, Inhabited, BEq

inductive Test where
  | coord (l : Nat)
  | le (a b : Nat)
  | band (i j m n : Nat) (width : Size)
  | other
  deriving Repr, Inhabited

abbrev Movement := Nat × List Nat × Action

/-- A node; labels and operands by index (`ls`: its own labels). -/
inductive Node where
  | input (i : Nat) (ls : List Nat)
  | leaf (ls : List Nat)
  | masked
  | slot (ls : List Nat)
  | ein (ls : List Nat) (args : List Nat)
  | co (ls : List Nat) (fn : String) (args : List Nat)
  | red (ls : List Nat) (over : List Nat) (arg : Nat) (sum : Bool)
  | sel (ls : List Nat) (along : Nat) (arg : Nat)
  | move (ls : List Nat) (edges : List Movement)
  | fold (ls : List Nat) (step stream : Nat)
  | shape (ls : List Nat) (like : Nat)
  | pred (ls : List Nat) (test : Test)
  | table (ls : List Nat) (rows : Option Nat) (data : List (List Int))
  | stop (ls : List Nat) (arg : Nat)
  | draw (ls : List Nat)
  | recur (ls : List Nat) (args : List Nat) (state : Nat) (at_ : List Nat) (next out : Nat)
  | opaque (ls : List Nat) (args : List Nat)
  deriving Repr, Inhabited

def Node.labels : Node → List Nat
  | .masked => []
  | .input _ ls | .leaf ls | .slot ls | .ein ls _ | .co ls _ _ | .red ls _ _ _ | .sel ls _ _
  | .move ls _ | .fold ls _ _ | .shape ls _ | .pred ls _ | .table ls _ _ | .stop ls _ | .draw ls
  | .recur ls _ _ _ _ _ | .opaque ls _ => ls

structure Term where
  labels : Array Label
  nodes : Array Node
  root : Nat
  masks : List (Nat × Shows)
  deriving Repr, Inhabited

/-- How an output coordinate reads an operand's coordinates of one label. -/
inductive Mode where
  | point | pfx | window | whole | top
  deriving Repr, Inhabited, BEq, DecidableEq

def Mode.join : Mode → Mode → Mode
  | .point, m | m, .point => m
  | .top, _ | _, .top => .top
  | .pfx, .pfx => .pfx
  | .window, .window => .window
  | _, _ => .whole

/-- `inner`'s reading seen through `outer`'s (a window composes with a point only). -/
def Mode.then : Mode → Mode → Mode
  | m, .point | .point, m => m
  | .pfx, .pfx => .pfx
  | .whole, .whole | .whole, .pfx | .pfx, .whole => .whole
  | _, _ => .top

abbrev Ctx := List (Nat × Mode)

/-- A label's reading in `ctx` (`top` where it does not say). -/
def Ctx.get (ctx : Ctx) (l : Nat) : Mode := ((ctx.find? (·.1 == l)).map (·.2)).getD .top

/-- An operand reached: its node, its labels' readings, whether only through a `sel`, its lag. -/
structure Hit where
  node : Nat
  ctx : Ctx
  sel : Bool
  lag : Nat
  realized : Bool := true
  indices : Indices := []
  zero : Bool := false
  partner : Bool := true
  cut : List Nat := []
  deriving Repr, Inhabited

def node (t : Term) (n : Nat) : Node := t.nodes.getD n (.opaque [] [])

abbrev Coord := Nat → Nat

def labelOf (t : Term) (l : Nat) : Label := t.labels.getD l {sort := .feature, base := 0, scale := 0, extent := .unknown}

def onLabels (ls : List Nat) (f : Nat → Mode) : Ctx := ls.map fun l => (l, f l)

def joinCtx (a b : Ctx) : Ctx := a.map fun (l, m) => (l, m.join (b.get l))

def sameCtx (a b : Ctx) : Bool := a.all fun (l, m) => b.get l == m

/-- A recurrence state's reading: `grow` iterated from `seed` (each step raises some label's reading or none, at most
    3 times a label: point < pfx < whole < top), checked to be a fixpoint, else every label of `ls` read top. -/
def settle (grow : Ctx → Ctx) (seed : Ctx) (ls : List Nat) : Ctx :=
  let s := (List.range (3 * ls.length + 1)).foldl (fun s _ => grow s) seed
  if grow s = s then s else onLabels ls fun _ => .top

/-- A lag survives a step that reads each position label at its own reading (else every position may be read). -/
def keepLag (t : Term) (ctx child : Ctx) (lag : Nat) : Nat :=
  if child.all fun (l, m) => (labelOf t l).sort != .position || m == ctx.get l then lag else 0

def Node.operands : Node → List Nat
  | .ein _ args | .co _ _ args | .opaque _ args | .recur _ args .. => args
  | .red _ _ a _ | .sel _ _ a | .fold _ a _ | .stop _ a => [a]
  | .move _ es => es.map (·.1)
  | _ => []

/-- The labels a `sel` at or below the roots selects along, a recurrence's body included: one descending sweep over a
    visited mask, sound because operands precede their users (`Node.valid`: refs < i). -/
def selsBelow (t : Term) (roots : List Nat) : List Nat :=
  let mark := fun (seen : Array Bool) (ns : List Nat) => ns.foldl (fun s m => s.setIfInBounds m true) seen
  let reached := (List.range t.nodes.size).foldr (fun n seen =>
    if !seen.getD n false then seen else match node t n with
      | .recur _ args _ _ next out => mark seen (args ++ [next, out])
      | nd => mark seen nd.operands) (mark (Array.replicate t.nodes.size false) roots)
  (List.range t.nodes.size).filterMap fun n =>
    if reached.getD n false then match node t n with | .sel _ along _ => some along | _ => none else none

/-- Nodes reachable from the roots, ignoring any edge blocked by a zero state. -/
def below (t : Term) (roots : List Nat) (zero : Option Nat := none) : List Nat :=
  (List.range t.nodes.size).foldr (fun n seen =>
    if !seen.contains n then seen else
    let args := match node t n, zero with
      | .co _ "mul" args, some z => if args.contains z then [z] else args
      | nd, _ => nd.operands
    args ++ seen) roots

/-- A lower witness must be live, cover the whole join and begin at its first claimed position. -/
def Hit.witness (x : Hit) (ctx : Ctx) (lag : Nat) : Bool :=
  (x.realized && sameCtx ctx x.ctx) && (!x.sel && x.lag == lag)

/-- All users' contributions to a node. A lower witness survives only if one contributor attained the join. -/
def merge (h : Hit) (hs : List Hit) : Hit :=
  let ctx := hs.foldl (fun c h => joinCtx c h.ctx) h.ctx
  let lag := hs.foldl (fun n h => min n h.lag) h.lag
  {node := h.node, ctx, sel := (h :: hs).all (·.sel), lag,
   zero := (h :: hs).all (·.zero), partner := (h :: hs).all (·.partner),
   cut := ((h :: hs).flatMap (·.cut)).eraseDups,
   indices := hs.foldl (fun xs a => joinIndices xs a.indices) h.indices,
   realized := (h :: hs).any fun x => x.witness ctx lag}

/-- Process a node once, after all its users. Keep the incoming edges for the final leaf queries. -/
def distribute (send : Hit → List Hit) (n : Nat) (hits : List Hit) : List Hit :=
  match hits.filter (·.node == n) with
  | [] => hits
  | h :: hs => send (merge h hs) ++ hits

def sweep (send : Hit → List Hit) (n : Nat) (seed : Hit) : List Hit :=
  (List.range n).foldr (distribute send) [seed]

abbrev Body := Nat → Ctx → List Hit

/-- A table operand of a contraction, projected onto the contracted axis. -/
def tableAction (t : Term) (ls args : List Nat) (l : Nat) : Action :=
  let axis := args.findSome? fun a => match node t a with
    | .table [r, c] _ data =>
      if c == l && ls.contains r && !data.isEmpty then some (Action.table r data) else none
    | _ => none
  axis.getD .bind

/-- Vanishes at position zero, on finite operands. -/
def firstZeros (t : Term) : Array Bool :=
  let p := (node t t.root).labels.find? fun l => (labelOf t l).sort == .position
  t.nodes.foldl (fun (zs : Array Bool) n => zs.push (match n with
    | .pred _ (.coord l) => some l == p
    | .co _ "mul" args => args.any fun a => zs.getD a false
    | .co _ "sin" [a] | .co _ "neg" [a] => zs.getD a false
    | .co _ "where" [_,a,b] => zs.getD a false && zs.getD b false
    | _ => false)) #[]

/-- A quotient of an exponential by the sum of those same exponentials, possibly with an extra exponential. -/
structure Normalizer where
  total : Nat
  axis : Nat
  logits : Nat
  extra : Bool
  deriving Repr, Inhabited

def normalizer (t : Term) (n : Node) : Option Normalizer := do
  let .co _ "div" [e, d] := n | none
  let .co _ "exp" [a] := node t e | none
  let (total, extra) ← match node t d with
    | .co _ "add" [s, b] => match node t b with
      | .co _ "exp" [_] => some (s, true)
      | _ => none
    | _ => some (d, false)
  let .red _ [k] x true := node t total | none
  guard (x == e && (node t x).labels.contains k)
  let logits := match node t a with | .co _ "sub" [z,_] => z | _ => a
  return ⟨total, k, logits, extra⟩

def normalizers (t : Term) : List (Nat × Option Nat) :=
  t.nodes.toList.filterMap fun n => do
    let r ← normalizer t n
    let direct := match node t r.logits with
      | .input i _ => if (labelOf t r.axis).sort == .feature then some i else none
      | _ => none
    return (r.total, direct)

/-- A single exponential divided by itself has zero derivative on its domain. -/
def singleton (t : Term) (n : Node) : Bool :=
  (normalizer t n).any fun r => !r.extra && (labelOf t r.axis).extent == .lit 1

/-- The diagonal satisfies i ≤ j ∧ m < n + width for aligned axes and a positive width. -/
def Test.coversPair (key query : Nat) : Test → Bool
  | .band i j m n width =>
    i == key && j == query && m == query && n == key && match width with
      | .lit w => 0 < w
      | .dim _ => true
      | _ => false
  | _ => false

/-- A mask may supply a lower witness only through a constant complement.
    For a diagonal band the axes must be aligned; for a prefix the row anchors its bound. -/
def Test.exposes (test : Test) (t : Term) (source other : Nat) : Bool :=
  let ls := (node t source).labels
  match test, node t other with
  | .le i j, .leaf [] => ls.contains i && !ls.contains j && (labelOf t j).extent == .axis i
  | .le i j, .masked => ls.contains i && ls.contains j &&
      (labelOf t i).sort == .key && (labelOf t j).sort == .position
  | .band i j .., .masked =>
    let k := labelOf t i
    ls.contains i && ls.contains j && (labelOf t j).sort == .position && k.sort == .key &&
      k.plain && k.extent == .axis j && test.coversPair i j
  | _, _ => false

/-- Each operand sees a substitution for its coordinates. -/
structure Arc where
  arg : Nat
  action : Nat → Action := fun _ => .copy
  detached : Bool := false
  guarded : Bool := false
  zero : Bool := false
  cut : List Nat := []

/-- The labels a `sel` below any operand of an instruction selects along, cut for each (entries off the selection may
    be annihilated, read by none; over-approximated, so a cut label is never read whole). -/
def besides (t : Term) (args : List Nat) : List Nat := selsBelow t args

def arcs (t : Term) : Node → List Arc
  | .input .. | .slot _ | .leaf _ | .masked | .draw _ | .pred .. | .table .. | .recur .. => []
  | .ein ls args =>
    let weak := args.any fun a => match node t a with
      | .table _ _ data => data.any (fun row => row.any (· < 0))
      | _ => false
    let cut := besides t args
    let action := fun l => if ls.contains l then .copy else tableAction t ls args l
    args.map fun a => {arg := a, guarded := weak, cut := cut, action := action}
  | .co _ "where" [p, a, b] =>
    let test := match node t p with | .pred _ test => test | _ => Test.other
    let whenTrue := fun l => match test with
      | .le i j => if l == i then Action.earlier j else .copy
      | _ => .copy
    let cut := besides t [p, a, b]
    [{arg := p, cut := cut}, {arg := a, action := whenTrue, guarded := !test.exposes t a b, cut := cut},
     {arg := b, guarded := true, cut := cut}]
  | .co _ "mul" args =>
    let zs := firstZeros t
    args.map fun a => {arg := a, zero := args.any fun b => a != b && zs.getD b false, cut := besides t args}
  | n@(.co _ fn args) =>
    -- a step leaf's value flows, its gradient is zero (torch's: piecewise constant), as `Scalar.detached` reads it
    let detached := singleton t n || (Step.leaf fn).isSome
    args.map fun a => {arg := a, detached := detached, cut := besides t args}
  | .red ls over a _ =>
    -- A retained reduction axis ranges over the current group, not certainly the full axis.
    [{arg := a, action := fun l => if over.contains l then .bind else .copy, guarded := over.any ls.contains}]
  | .sel _ along a => [{arg := a, detached := true, action := fun l => if l == along then .bind else .copy}]
  | .stop _ a | .shape _ a => [{arg := a, detached := true}]
  | n@(.fold _ a _) => [{arg := a, cut := besides t n.operands}]
  | .move _ edges =>
    let cut := besides t (edges.map (·.1))
    edges.map fun (a, axes, ix) =>
      let action := match ix with
        | .radix ins outs => if ins == outs then Action.copy else ix
        | _ => ix
      {arg := a, action := fun l => if axes.contains l then action else .copy, cut := cut}
  | .opaque _ args => args.map fun a => {arg := a, action := fun _ => .unknown, cut := besides t args}

def causalFrame (f : Frame) : Bool :=
  match f.lo, f.hi, f.stride, f.dilation, f.kernel with
  | .add (.dim k) (.lit (-1)), .lit 0, .lit 1, .lit 1, .dim j => k == j
  | _, _, _, _, _ => false

def covered (frame : List Frame) : Bool :=
  !frame.isEmpty && frame.all fun f => causalFrame f || match f.lo, f.hi, f.kernel with
    | .lit lo, .lit hi, .lit k => 0 ≤ lo && 0 ≤ hi && lo < k && hi < k &&
        f.stride == .lit 1 && f.dilation == .lit 1
    | _, _, _ => false

def transfer (ctx : Ctx) (l : Nat) : Action → Mode
  | .copy => ctx.get l
  | .bind | .table .. => .whole
  | .earlier _ => ctx.get l
  | .affine w tap frame =>
    if covered frame && tap.all (fun k => ctx.get k == .whole) then (ctx.get w).then .window else .top
  | _ => .top

def Arc.emit (e : Arc) (t : Term) (h : Hit) : Hit :=
  let ls := (node t e.arg).labels
  let c := onLabels ls fun l => transfer h.ctx l (e.action l)
  {node := e.arg, ctx := c, sel := h.sel || e.detached, lag := keepLag t h.ctx c h.lag,
   indices := ls.map fun l => (l, substitute h.indices l (e.action l)),
   zero := e.zero, partner := h.partner &&
     (h.zero || !ls.any fun l => match e.action l with | .roll .. => true | _ => false),
   realized := h.realized && !e.guarded, cut := h.cut ++ e.cut}

/-- A slot's incoming edges at one recurrence step, before unfolding the loop. -/
structure TimeEdges where
  current : Bool
  writes : Bool
  carries : Bool
  readsNext : Bool
  free : Bool
  deriving Repr, Inhabited

def TimeEdges.mode (e : TimeEdges) : Mode :=
  if !e.writes then (if e.current then .point else .top)
  else if e.carries && e.readsNext then .pfx else .top

def TimeEdges.lag (e : TimeEdges) (outer : Nat) : Nat :=
  let first := if e.free then 0 else 1
  if e.writes then first else max outer first

def send (t : Term) (body : Body) (h : Hit) : List Hit :=
  let ctx := h.ctx
  let sel := h.sel
  let lag := h.lag
  match node t h.node with
  | .recur ls args state at_ next out =>
      let p := ls.find? fun l => (labelOf t l).sort == .position
      let inner : Ctx := ctx.filter fun (l, _) => some l != p
      let fromOut := body out inner
      let stateLs := (node t state).labels
      let seed := (fromOut.filter (·.node == state)).foldl (fun c h => joinCtx c h.ctx)
        (onLabels stateLs fun _ => .point)
      let grow := fun (s : Ctx) => (body next s).filter (·.node == state) |>.foldl
        (fun c h => joinCtx c h.ctx) s
      let fix := settle grow seed stateLs
      let later := body next fix
      let free := below t [next, out] (some state)
      let reaches := (below t [out]).contains next
      let seeds := below t [next] (some state)
      let seeded := at_.any seeds.contains
      let live := fun (n : Nat) (h : Hit) => h.node == n && h.realized && !h.sel
      (args.zip at_).map fun (a, sl) =>
        let hits := (fromOut ++ later).filter (·.node == sl)
        let own := hits.foldl (fun c h => joinCtx c h.ctx) (onLabels (node t sl).labels fun _ => .point)
        let time : TimeEdges := ⟨fromOut.any (·.node == sl), later.any (·.node == sl),
          later.any (·.node == state), reaches, free.contains sl⟩
        let pm := (p.map ctx.get).getD .top
        let c := onLabels (node t a).labels fun l =>
            if some l == p then pm.then time.mode
            else own.get l
        let carried := seeded && later.any (live state) && fromOut.any (live next)
        let witness := (if time.writes then later else fromOut).any fun b =>
          live sl b && sameCtx own b.ctx
        {node := a, ctx := c, sel := sel || (!hits.isEmpty && hits.all (·.sel)),
         realized := h.realized && witness && (!time.writes || carried),
         lag := time.lag lag, cut := h.cut ++ selsBelow t [h.node]}
  | nd => (arcs t nd).map fun e => e.emit t h

/-- One reverse sweep per body. Only crossing into a nested recurrence spends fuel. -/
def analyseFrom (t : Term) : Nat → Body
  | 0 => fun n ctx => [{node := n, ctx, sel := false, lag := 0}]
  | fuel + 1 => fun n ctx =>
      sweep (send t (analyseFrom t fuel)) (n + 1)
        {node := n, ctx, sel := false, lag := 0, indices := ctx.map fun (l, _) => (l, [.output l])}

/-- What the paths from the root read of op input `i`: their joined readings, whether one path reads that join
    itself (else no read through it is certain), whether one is outside a `sel` (a gradient reads it), and their least
    lag. None where no path reaches it. -/
structure Reach where
  ctx : Ctx
  live : Bool
  realized : Bool
  indices : Indices
  partner : Bool
  lag : Nat
  cut : List Nat
  deriving Repr, Inhabited

def reach (t : Term) (hits : List Hit) (i : Nat) : Option Reach :=
  let mine := hits.filter fun h => match node t h.node with | .input j _ => j == i | _ => false
  match mine with
  | [] => none
  | h :: hs =>
    let m := merge h hs
    some {ctx := m.ctx, indices := m.indices, partner := m.partner, live := mine.any (!·.sel),
          lag := m.lag, realized := m.realized, cut := m.cut}

def analyse (t : Term) : List Hit :=
  analyseFrom t (t.nodes.size + 1) t.root (onLabels (node t t.root).labels fun _ => .point)

/-- An input's own position label: its first position label, else its first key label. -/
def lead (t : Term) (ls : List Nat) : Option Nat :=
  (ls.find? fun l => (labelOf t l).sort == .position) <|> ls.find? fun l => (labelOf t l).sort == .key

/-- Its position labels other than the lead read at their own coordinate (a map relates one position). -/
def others (t : Term) (ls : List Nat) (ctx : Ctx) : Bool :=
  ls.all fun l => (labelOf t l).sort != .position || some l == lead t ls || ctx.get l == .point

/-- The input's position relation and whether its reads are unsure. -/
def relation (t : Term) (ls : List Nat) (ctx : Ctx) : Rel × Bool :=
  if !others t ls ctx then (.top, false) else
  match lead t ls with
  | none => (.identity, false)
  | some p => match ctx.get p, (labelOf t p).sort, (t.masks.lookup p).getD .all with
    | .point, _, _ => (.identity, false)
    | .pfx, _, _ => (.pfx, false)
    | .window, _, _ => (.window true, false)
    | .whole, .key, .all => (.all, false)
    | .whole, .key, .window unsure => (.window false, unsure)
    | .whole, .position, _ => (.across, false)
    | _, _, _ => (.top, false)

/-- The other lead axes (`Map.keys`): a pairwise input's key beside its position, else the position label's own
    further axes (a position label may span several executed axes, an image's; a recurrence's prefix runs along one):
    read at the query's own, every one, or not known. -/
def key (t : Term) (ls : List Nat) : Option Nat :=
  ls.find? fun l => (labelOf t l).sort == .key && some l != lead t ls

def keys (t : Term) (ls : List Nat) (ctx : Ctx) : String :=
  match key t ls, (lead t ls).filter fun l => (labelOf t l).sort == .position with
  | some k, _ => match ctx.get k with | .point => "identity" | .whole => "all" | _ => "top"
  | none, some p => match ctx.get p with | .point | .pfx => "identity" | .whole => "all" | _ => "top"
  | none, none => "identity"

/-- An input's feature dims and the output's, each a dim name and its label. -/
abbrev Dims := List (String × Nat)

/-- Every node reference in an ordinary instruction or a loop header. -/
def Node.refs (n : Node) : List Nat :=
  match n with
  | .recur _ args s slots nx out => args ++ s :: nx :: out :: slots
  | .fold _ a stream => [a, stream]
  | .shape _ a => [a]
  | _ => n.operands

def Size.valid (count : Nat) : Size → Bool
  | .axis l | .round l _ => l < count
  | .add a b | .mul a b | .div a b => a.valid count && b.valid count
  | _ => true

def Action.valid (ls axes : List Nat) (count : Nat) : Action → Bool
  | .affine w tap fs =>
    ls.contains w && tap.all ls.contains && !fs.isEmpty && fs.all fun f =>
      [f.lo, f.hi, f.stride, f.dilation, f.kernel].all (·.valid count)
  | .roll out s _ => ls.contains out && s.valid count
  | .slice out .. | .gather out .. => ls.contains out
  | .part out i parts => ls.contains out && i < parts.length && parts.all (· < count)
  | .radix ins outs => ins == axes && outs.all ls.contains
  | .copy => axes.isEmpty
  | .pick .. => axes.length == 1
  | _ => false

def Test.valid (ls : List Nat) (count : Nat) : Test → Bool
  | .le a b => ls.contains a && ls.contains b
  | .coord l => ls.contains l
  | .band i j k l w => [i,j,k,l].all ls.contains && w.valid count
  | .other => true

def Node.valid (t : Term) (xs : List Dims) (i : Nat) (n : Node) : Bool :=
  let has := fun a => (node t a).labels.contains
  let slot := fun a => match node t a with | .slot _ => true | _ => false
  n.labels.all (· < t.labels.size) && n.labels.eraseDups.length == n.labels.length &&
  n.refs.all (· < i) && match n with
  | .input j ls => j < xs.length && (xs.getD j []).all (fun d => ls.contains d.2)
  | .co _ fn args =>
      args.length == (if fn == "where" then 3 else
        if ["mul","pow","add","sub","div","max","min"].contains fn then 2 else 1)
  | .sel ls l a => ls.contains l && has a l
  | .red ls over a _ => over.all (has a) && ls.all (has a)
  | .move ls es => !es.isEmpty && es.all fun (a,axes,ix) =>
      axes.all (has a) && ix.valid ls axes t.labels.size
  | .pred ls test => test.valid ls t.labels.size
  | .recur _ args s slots _ _ => slot s && slots.all slot && args.length == slots.length &&
      !args.isEmpty && !slots.contains s && slots.eraseDups.length == slots.length
  | .stop ls a | .shape ls a | .fold ls a _ => ls == (node t a).labels
  | .ein _ args => !args.isEmpty
  | .opaque .. => false
  | _ => true

def wellFormed (t : Term) (xs : List Dims) (y : Dims) : Bool :=
  let inputs := t.nodes.toList.filterMap fun n => match n with | .input i _ => some i | _ => none
  let dim := fun d : String × Nat => d.2 < t.labels.size && (labelOf t d.2).sort == .feature
  t.root + 1 == t.nodes.size && t.labels.all (fun l => l.extent.valid t.labels.size) &&
    t.masks.all (fun m => m.1 < t.labels.size && (labelOf t m.1).sort == .key) &&
    (xs ++ [y]).all (fun ds => ds.all dim) && y.all (fun d => (node t t.root).labels.contains d.2) &&
    inputs.eraseDups.length == inputs.length &&
    t.nodes.toList.zipIdx.all fun (n,i) => n.valid t xs i


def names (ds : Dims) : List String := ds.map (·.1)

/-- Each dim named once on both sides is one label, read at its own coordinate. -/
def passes (ctx : Ctx) (x y : Dims) : Bool :=
  let shared := x.filter fun (d, _) => (names x).count d == 1 && (names y).count d == 1
  !shared.isEmpty && shared.all fun (d, l) => (y.find? (·.1 == d)).map (·.2) == some l && ctx.get l == .point

/-- The dims named once on the input whose label every output entry reads whole (a contraction over it), on no path
    a selection cuts along it. -/
def wholeDims (ctx : Ctx) (cut : List Nat) (x : Dims) : List String :=
  x.filterMap fun (d, l) => if (names x).count d == 1 && ctx.get l == .whole && !cut.contains l then some d else none

/-- `local_along` (`Primitive.local_along`): an entry reaches one example and one position (or a window), and, on a
    dim of the input, only its own coordinate (on each of the dim's axes); none where a reading is not known. -/
def localAlong (t : Term) (ls : List Nat) (ctx : Ctx) (x : Dims) (d : Option String) : Option Bool :=
  if ctx.any (·.2 == .top) then none else
  let leadLocal := (ls.all fun l => (labelOf t l).sort != .batch || ctx.get l == .point) && others t ls ctx &&
    (lead t ls).all fun p => ctx.get p == .point || ctx.get p == .window
  match d with
  | none => some leadLocal
  | some d =>
    let axes := x.filter (·.1 == d)
    if axes.isEmpty then none else some (leadLocal && axes.all fun (_, l) => ctx.get l == .point)

/-- Only binary cuts of the form -round(lo*n), round(hi*n)-n name a fixed fraction. -/
def cut (l : Nat) (f : Frame) : Option (Rat × Rat) :=
  match f.lo, f.hi, f.kernel, f.stride with
  | .mul (.lit (-1)) (.round i a), .add (.round j b) (.mul (.lit (-1)) (.axis k)), .lit 1, .lit 1 =>
      if i == l && j == l && k == l && 0 ≤ a && a < b && b ≤ 1 then some (a,b) else none
  | _, _, _, _ => none

def place (t : Term) (out i : Nat) (axes : List Nat) : Option (Rat × Rat) := do
  let d := labelOf t out
  let parts := axes.map (labelOf t)
  let own ← parts[i]?
  guard (parts.all fun p => p.scale == d.scale && p.base > 0)
  guard ((parts.map (·.base)).sum == d.base)
  let offset : Nat := ((parts.take i).map (·.base)).sum
  return ((offset : Rat) / d.base, ((offset + own.base : Nat) : Rat) / d.base)

/-- A size recorded as an integer number of groups with the same divisor in both endpoints. -/
def wholeCut (s : Size) (lo hi : Rat) : Bool :=
  match s with
  | .mul (.lit k) _ => 0 < k && (lo * k).den == 1 && (hi * k).den == 1
  | _ => false

/-- Equal-width sibling crops tile the whole source. At any shape where all those crops
    execute, their rounded boundaries telescope to the input length. -/
def tiled (parts : List (Rat × Rat)) (lo hi : Rat) : Bool :=
  let n := parts.length
  parts.contains (lo, hi) && (List.range n).all fun i =>
    parts[i]? == some ((i : Rat) / n, ((i : Rat) + 1) / n)

def feature (t : Term) (r : Reach) (y : Dims) (d : String) (l : Nat) : Option Feature := do
  let (kind, out, a, b) ← match lookup r.indices l with
    | [.apply _ (.earlier w) (.output v)] =>
      if w == v && (labelOf t w).extent == .axis l then some ("prefix", w, (0 : Rat), (1 : Rat)) else none
    | [.apply _ (.affine w _ [f]) (.output v)] => do
      guard (w == v)
      let (a,b) ← cut l f
      let axis := labelOf t l
      guard ((axis.scale == 1 && axis.base > 0 &&
              (a * axis.base).den == 1 && (b * axis.base).den == 1) || wholeCut axis.extent a b || tiled axis.tiles a b)
      pure ("take", w, a, b)
    | [.apply _ (.part w i axes) (.output v)] => do
      guard (w == v)
      let (a,b) ← place t w i axes
      pure ("place", w, a, b)
    | [.output j, .apply _ (.roll w (.div (.axis a) (.lit 2)) false) (.output v)]
    | [.apply _ (.roll w (.div (.axis a) (.lit 2)) false) (.output v), .output j] =>
      if l == j && w == j && a == j && v == j && r.partner then some ("rotate", w, 0, 1) else none
    | _ => none
  let (e, _) ← y.find? (·.2 == out)
  return ⟨kind, e, d, a, b⟩

def samePosition (t : Term) (w : Nat) : Bool := lead t (node t t.root).labels == some w

def support (data : List (List Int)) : List (List Int) :=
  data.map fun row => (List.range row.length).filterMap fun (j : Nat) =>
    if row.getD j 0 == 0 then none else some (j : Int)

/-- Recognise a direct index expression only at the output's own position. -/
def positionExpr (t : Term) (p : Nat) (es : List Expr) : Option Rel :=
  match es with
  | [.apply j (.pick i) _] =>
    if j == p && (lead t (node t t.root).labels).isNone then some (.pick i) else none
  | [.apply _ (.radix ins outs) _] =>
    if (ins ++ outs).all (fun l => (labelOf t l).sort == .position) then some .regroup else none
  | [.apply j ix (.output w)] =>
    if j != p || !samePosition t w then none else
    match ix with
    | .earlier _ => if (labelOf t w).extent == .axis p then some .pfx else none
    | .gather .. => some .gather
    | .roll _ _ tile => some (if tile then .gather else .permute)
    | .slice _ a b c => some (.slice (boundOf a) (boundOf b) (boundOf c))
    | .part _ i _ => some (.part i)
    | .table _ data => some (.table (support data))
    | _ => none
  | _ => none
where boundOf (n : Option Int) := (n.map Bound.lit).getD .none

def blockName (es : List Expr) : Option String := do
  let direct := es.filter fun e => match e with | .apply _ (.affine ..) (.output _) => true | _ => false
  guard (direct.length == 1)
  let ix ← direct.head?
  match ix with
  | .apply l (.affine w k [⟨.lit 0, .lit 0, .dim s, .lit 1, .dim n⟩]) (.output v) =>
    guard (s == n && w == v)
    let prev := Expr.apply w (.affine w none [⟨.lit 1, .lit (-1), .lit 1, .lit 1, .lit 1⟩]) (.output v)
    guard (es.all fun e => e == ix || e == .apply l (.affine w k [⟨.lit 0, .lit 0, .dim s, .lit 1, .dim n⟩]) prev)
    return s
  | _ => none

def overKeys (es : List Expr) : Option String :=
  match es with
  | [.apply _ (.part ..) _] => some "part"
  | [.apply _ (.roll _ _ false) _] => some "permute"
  | [.apply _ (.pick ..) _] | [.apply _ (.gather ..) _] | [.apply _ (.slice ..) _] => some "gather"
  | [.apply _ (.earlier _) _] => some "all"
  | _ => none

/-- Op input `i`'s reading: its map, key reading, whether its key axis is summed away, and per dim (then on a dim it
    lacks) whether it stays local. -/
structure Reading where
  map : Map
  keys : String
  keyConsumed : Bool
  local_ : List (Option Bool)
  absent : Option Bool
  through : Bool := false
  block : Option String := none
  kept : Bool := false
  same : Bool := false
  needsTwo : Bool := false
  deriving Repr, Inhabited

/-- A position singleton inserted or removed by a pure regroup has no effect on a row-major index. -/
def unitPosition (t : Term) (l : Nat) : Bool :=
  (labelOf t l).sort == .position && (labelOf t l).extent == .lit 1

def squeezed (t : Term) (xs : Indices) (l : Nat) : Bool :=
  unitPosition t l && match lookup xs l with
    | [.apply _ (.radix ins outs) _] => (ins ++ outs).all (unitPosition t)
    | _ => false

def rowLabels (t : Term) (ls : List Nat) : List Nat :=
  let axes := ls.filter (!unitPosition t ·)
  if axes.any (fun l => (labelOf t l).sort == .position) then axes else ls

/-- Moving a non-feature axis in a physical permutation changes the table of rows. -/
def movedRows (t : Term) : Bool :=
  let slots := fun (ls : List Nat) (group : List Nat) =>
    let labels := rowLabels t ls
    let folded := labels.filter fun l => !group.contains l || some l == group.head?
    folded.zipIdx.filter fun (l, _) => (labelOf t l).sort != .feature
  t.nodes.any fun nd => match nd with
    | .move ls [(a, _, .radix ins outs)] =>
      if (ins ++ outs).all (fun l => (labelOf t l).sort == .feature) then
        slots ls outs != slots (node t a).labels ins
      else slots ls [] != slots (node t a).labels []
    | _ => false

/-- A key normalizer sees the same logits at every column of its denominator. -/
structure KeyRow where
  causal : Bool
  extra : Bool
  axis : Nat
  deriving Inhabited

def keyRow (t : Term) (i : Nat) : Option KeyRow := do
  let r ← normalizer t (node t t.root)
  guard ((labelOf t r.axis).sort == .key)
  let (scores, causal) ← match node t r.logits with
    | .co _ "where" [p, a, b] => do
      let .pred _ (.le k q) := node t p | none
      let .masked := node t b | none
      guard (k == r.axis && some q == lead t (node t a).labels)
      some (a, true)
    | .input .. => some (r.logits, false)
    | _ => none
  let .input j _ := node t scores | none
  guard (j == i)
  return ⟨causal, r.extra, r.axis⟩

/-- A normalizer with no extra logit is constant with a lone visible key. A causal row at zero has just that key. -/
def keyReading (t : Term) (i : Nat) (r : Reading) : Reading :=
  match keyRow t i with
  | none => r
  | some row =>
    let k := labelOf t row.axis
    let empty := k.extent == .lit 0 || k.cap == some 0
    let atMostOne := k.extent == .lit 1 || k.cap == some 1
    let one := !row.extra && k.nonempty && atMostOne
    let needsTwo := !empty && !atMostOne && !row.extra && !(k.plain && k.many)
    let lag := if row.causal && !row.extra && !one then 1 else 0
    let ks := if one then "identity" else if row.causal then "prefix" else "all"
    let unsure := r.map.unsure || empty || (!row.extra && atMostOne && !k.nonempty)
    {r with keys := ks, needsTwo, map := {r.map with lag, detached := one || empty, unsure}}

def through (t : Term) (i : Nat) : Bool :=
  match node t t.root with
  | .fold _ step stream => match node t stream with
    | .input j _ => i == j && !(below t [step]).contains stream
    | _ => false
  | _ => false

def consumed (t : Term) (ls : List Nat) (ks : String) (xs : Indices) : Bool :=
  (key t ls).any fun l => !(node t t.root).labels.contains l && (ks == "all" ||
    match lookup xs l with | [.apply _ (.pick _) _] => true | _ => false)

/-- A nonlocal batch statistic or a selection of a retained axis is not evidence that
    every member on that axis participates. -/
def locality (t : Term) (ls : List Nat) (r : Reach) (ctx : Ctx) (x y : Dims) (d : String) : Option Bool :=
  if ls.any (fun l => (labelOf t l).sort == .batch && r.ctx.get l != .point) then none else
  let partialAxis := fun l => (lookup r.indices l).any fun e => match e with
    | .apply _ (.affine ..) _ | .apply _ (.slice ..) _ | .apply _ (.pick ..) _
    | .apply _ (.gather ..) _ | .unknown => true
    | _ => false
  if (names y).contains d && x.any (fun (name,l) => name == d && r.ctx.get l == .top && partialAxis l)
  then none else localAlong t ls ctx x (some d)

/-- Only report a restrictive relation when the substitution justifies it. -/
def positionAt (t : Term) (r : Reach) (p : Nat) : Rel → Rel
  | .identity => if r.ctx.get p == .point then .identity else .top
  | .pfx => if r.ctx.get p == .pfx && samePosition t p then .pfx
            else (positionExpr t p (lookup r.indices p)).getD .top
  | .pick .. | .slice .. | .part .. | .table .. => (positionExpr t p (lookup r.indices p)).getD .top
  | rel => rel

def keysAt (t : Term) (r : Reach) (k : Nat) : String → String
  | "identity" => if r.ctx.get k == .point then "identity" else "top"
  | "prefix" => match lookup r.indices k with
    | [.apply j (.earlier _) (.output q)] => if j == k && samePosition t q then "prefix" else "top"
    | _ => "top"
  | s => s

def sourceLabels (t : Term) (i : Nat) (r : Reach) : List Nat :=
  match t.nodes.toList.find? (fun n => match n with | .input j _ => j == i | _ => false) with
  | some n => n.labels.filter fun l => !squeezed t r.indices l
  | none => []

/-- A position grid containing just the zero tuple, with no hidden key. -/
def unitGrid (t : Term) (ls : List Nat) : Bool :=
  let ps := ls.filter fun l => (labelOf t l).sort == .position
  !ps.isEmpty && !(ls.any fun l => (labelOf t l).sort == .key) &&
    ps.all fun l => unitPosition t l && !(node t t.root).labels.contains l

/-- A copy, possibly broadcasting a new axis, or a selection of the sole entry of a position axis. -/
def gridMove (t : Term) (src dst axes : List Nat) (ix : Action) : Bool :=
  (ix == .copy && axes.isEmpty || ix == .pick 0) &&
    src.all fun l => if axes.contains l then unitPosition t l else dst.contains l

/-- At all-one inputs, a positive polynomial and the input slots with a positive tangent.
    One word of witnesses; beyond its capacity the entire expression is unknown. No leaf of unknown
    value, signed operation, predicate, partition or masked path gets a positive certificate. -/
def gridStep (t : Term) (seen : Array (Option Nat)) : Option Nat :=
  match node t seen.size with
  | .input i ls => if i < 64 then some (if unitGrid t ls then 2^i else 0) else none
  | .move dst [(a, axes, ix)] =>
    if gridMove t (node t a).labels dst axes ix then seen[a]?.join else none
  | .co dst fn [a,b] =>
    if (fn == "add" || fn == "mul") && (node t a).labels.all dst.contains &&
        (node t b).labels.all dst.contains then do
      return (← seen[a]?.join) ||| (← seen[b]?.join)
    else none
  | _ => none

def gridJets (t : Term) : Nat → Array (Option Nat)
  | 0 => #[]
  | n+1 =>
    let seen := gridJets t n
    seen.push (gridStep t seen)

/-- The term wire uses pick 0 for both a checked singleton Drop and an integer selection.
    Only the former verifies that the selected axis is a singleton at execution. -/
def checkedPicks (t : Term) (drops : Array Bool) : Bool :=
  (List.range t.nodes.size).all fun n => match node t n with
    | .move _ [(_, _, .pick 0)] => drops[n]? == some true
    | _ => true

def gridMask (t : Term) (drops : Array Bool) : Nat :=
  if checkedPicks t drops then ((gridJets t t.nodes.size)[t.root]?.join).getD 0 else 0

/-- For an output position to determine an operand position, each digit of the
    latter must be copied or decoded using only digits of the output position. -/
def rowDigit (t : Term) (src dst : List Nat) (l : Nat) : Action → Bool
  | .copy => dst.contains l
  | .radix ins outs =>
      ins.contains l && decide ins.Nodup && ins.all src.contains &&
      outs.all fun d => dst.contains d && (labelOf t d).sort == .position
  | _ => false

def separatesRows (t : Term) : Bool :=
  (List.range t.nodes.size).all fun n =>
    (arcs t (node t n)).all fun e =>
      let src := (node t e.arg).labels
      src.all fun l => if (labelOf t l).sort == .position then
        rowDigit t src (node t n).labels l (e.action l) else true

/-- Feed-side guard. A private port is a parameter site or source; the
    graph contains a vertex for the parameter too, shared across uses. -/
structure Feed where
  uses : Nat
  parents : List Nat
  deriving Inhabited

def privateFeeds (g : Array Feed) : Nat → Array Bool
  | 0 => #[]
  | k+1 =>
    let seen := privateFeeds g k
    let x := g.getD k default
    seen.push (x.uses == 1 && x.parents.all fun i => seen.getD i false)

/-- A direct reader, in reverse topological order. Its frame is the result
    at the target. A change of row must be functional (separatesRows);
    a copy must preserve the whole position tuple. Axis zero means no cut. -/
structure RowReader where
  target : Nat
  frame : Nat
  copy : Bool
  axis : Nat
  lo : Rat
  hi : Rat

/-- A linear scan over adjacent cuts, not an all-pairs check. -/
def apartCuts (axis : Nat) (prev : Rat) : List RowReader → Bool
  | [] => true
  | e :: es => e.axis == axis && decide (prev ≤ e.lo ∧ e.lo < e.hi) && apartCuts axis e.hi es

/-- 0: unsupported, 1: competing paths, n+2: the common frame starts at n.
    A non-copy starts a fresh frame, so two routes agree only if they
    join before either changes rows. The synthetic root (node 0) supplies
    each unspecified objective with a separate frame via a non-copy. -/
def rowFrame (n : Nat) (es : List RowReader) : Nat :=
  if es.any fun e => e.frame == 0 then 0
  else if es.any fun e => e.frame == 1 then 1
  else match es with
    | [] => if n == 0 then 2 else 0
    | [e] => if e.copy then e.frame else n + 2
    | e :: _ :: _ =>
      if e.axis != 0 && es.all (fun r => r.copy && r.frame == e.frame) && apartCuts e.axis 0 es
      then e.frame else 1

/-- A radix change of coordinates inside an example. The other coordinates are copied.
    A successful reshape supplies equal products of the two radix blocks. -/
def regroupFrame (t : Term) (src dst ins outs : List Nat) : Bool :=
  let keep := fun (ls axes : List Nat) => ls.filter fun l => !axes.contains l
  let data := fun l => (labelOf t l).sort == .position || (labelOf t l).sort == .feature
  match src, dst with
  | b :: xs, c :: ys =>
    (labelOf t b).sort == .batch && b == c && xs.all data && ys.all data &&
    decide (ins.Nodup ∧ outs.Nodup) && ins.all xs.contains && outs.all ys.contains &&
    decide ((keep xs ins).Perm (keep ys outs))
  | _, _ => false

/-- An equal list on both sides is the identity on those digits (as in arcs). -/
def radixStep (t : Term) (src dst ins outs : List Nat) : Bool :=
  if ins == outs then regroupFrame t src dst [] [] else regroupFrame t src dst ins outs

/-- A physical full read passes only through a chain of bijective edges. Each has
    just one operand: the traversal never duplicates a shared subterm. -/
def regroups (t : Term) (i : Nat) : Nat → Nat → Bool
  | 0, _ => false
  | fuel+1, n => match node t n with
    | .input j _ => j == i
    | .move dst [(a, axes, .radix ins outs)] =>
      a < n && axes == ins && radixStep t (node t a).labels dst ins outs && regroups t i fuel a
    | _ => false

def coversRegroup (t : Term) (i : Nat) (dense cut : Bool) : Bool :=
  dense && !cut && regroups t i t.nodes.size t.root

def project (t : Term) (i : Nat) (x y : Dims) (r : Reach) : Reading :=
    let ls := sourceLabels t i r
    let (base, unsure) := relation t ls r.ctx
    let out := (node t t.root).labels
    let p := lead t ls
    let ks := keys t ls r.ctx
    let es := (p.map (lookup r.indices)).getD []
    let single := others t ls r.ctx
    let secondary := ls.filter fun l =>
      (labelOf t l).sort == .position && (some l != p || ls[1]? != p) && !out.contains l
    let second := secondary.find? fun l => r.ctx.get l == .whole
    let own := p.all fun l => r.ctx.get l == .point || second == some l
    let keyOnly := p.any fun l => (labelOf t l).sort == .key && out.contains l && !samePosition t l
    let base := if keyOnly && base == .identity then Rel.all else base
    let direct := if single then p.bind (positionExpr t · es) else none
    let block := if single then blockName es else none
    let removed := p.any fun l => (labelOf t l).sort == .position && r.ctx.get l == .whole && !out.contains l
    let kept := (lead t out).any fun l => (labelOf t l).extent == .lit 1
    let regroup := match es with
      | [.apply _ (.radix ..) _] => true
      | _ => false
    let order := fun (ls : List Nat) => ls.filter fun l =>
      (labelOf t l).sort == .batch || (labelOf t l).sort == .position
    let reordered := order ls != order out && (order ls).all out.contains && (order out).all ls.contains
    let spatial := es.any fun e => match e with
      | .apply _ (.radix ins outs) _ => (ins ++ outs).all fun l => (labelOf t l).sort == .position
      | _ => false
    let batchMove := ls.any fun l => (labelOf t l).sort == .batch && r.ctx.get l == .top &&
      match lookup r.indices l with
      | [.apply _ (.roll w (.lit 0) true) (.output j)] => w != j || (labelOf t w).sort != .batch
      | _ => true
    let rel := if batchMove then Rel.top else if spatial || (reordered && base == .identity) then Rel.regroup else
      if block.isSome then Rel.block else if second.isSome && own then .identity else
      if regroup && direct.isNone then .window true else direct.getD
      (if removed && ((lead t out).isNone || kept || (lead t out).any ls.contains) then .reduce else base)
    let k := key t ls
    let keyMap := k.bind fun l => overKeys (lookup r.indices l)
    let consumed := consumed t ls ks r.indices
    let ks := if block.isSome then "all" else if second.isSome && own then
        if second.any fun l => overKeys (lookup r.indices l) == some "all" then "all" else "reduce"
      else if keyOnly then "identity" else if rel == .reduce || (match rel with | .table _ => true | _ => false) then "reduce"
      else if direct.isSome then (keyMap.getD "identity") else keyMap.getD ks
    let fs := x.filterMap fun (d,l) => feature t r y d l
    let fs := fs.filter fun f => (names x).count f.inDim == 1 && (names y).count f.outDim == 1 &&
      (fs.map (·.outDim)).count f.outDim == 1 && (f.kind != "rotate" || rel == .identity)
    let skip := fs.map (·.inDim)
    let shape := match node t t.root with | .shape .. => true | _ => false
    let pass := !shape && (passes r.ctx x y || (!fs.isEmpty &&
      (x.filter fun (d,_) => !skip.contains d && (names x).count d == 1 && (names y).count d == 1).all fun (d,l) =>
        (y.find? (·.1 == d)).map (·.2) == some l && r.ctx.get l == .point))
    let missing := x.filter fun (d,l) => !skip.contains d && r.ctx.get l == .point &&
        (names x).count d == 1 && (names y).count d == 1 && y.contains (d,l)
    let fs := if pass || shape then fs else fs ++ missing.map fun (d,_) => ⟨"take",d,d,0,1⟩
    let widened := x.any fun (d,l) => r.ctx.get l == .top && !skip.contains d &&
      (lookup r.indices l).any fun e => match e with
        | .apply _ (.affine ..) _ | .apply _ (.slice ..) _ | .apply _ (.gather ..) _ => true
        | _ => false
    let fixed := es.all fun e => match e with
      | .apply _ (.affine _ (some tap) [f]) _ => !causalFrame f || (labelOf t tap).scale == 1
      | _ => true
    let localCtx := r.ctx.map fun (l, m) => (l,
      if squeezed t r.indices l || (spatial && (labelOf t l).sort == .position) ||
        ((labelOf t l).sort != .feature && match lookup r.indices l with
          | [.apply _ (.part ..) (.output _)] => true
          | _ => false) then .point else
      if m == .window && !fixed then .top else
      if keyOnly && p == some l || (labelOf t l).sort == .entries ||
      (m == .top && (labelOf t l).sort == .feature) then Mode.whole else m)
    -- a selection cutting along a label the output keeps leaves some output entries reading nothing
    let cutKept := ls.any fun l => r.cut.contains l && r.ctx.get l == .point
    {map := {rel, features := fs, passes := pass, detached := !r.live, lag := r.lag,
             unsure := unsure || widened || cutKept, whole := wholeDims r.ctx r.cut x,
             moves := rel == .regroup || spatial},
     keys := ks, keyConsumed := consumed, block, kept,
     local_ := x.map fun (d, _) => locality t ls r localCtx x y d,
     absent := localAlong t ls localCtx x none}

def sameWindow (r : Reach) (p : Nat) (rel : Rel) : Bool :=
  match lookup r.indices p, rel with
  | [.apply a (.affine w _ [f]) (.output j)], .window true => a == p && w == j && causalFrame f
  | _, _ => false

def finish (t : Term) (i : Nat) (r : Reach) (ans : Reading) : Reading :=
  let ls := sourceLabels t i r
  let rel := ((lead t ls).map fun p => positionAt t r p ans.map.rel).getD ans.map.rel
  let same := (lead t ls).any fun p => sameWindow r p rel
  let ks := ((key t ls).map fun k => keysAt t r k ans.keys).getD (if same then "identity" else ans.keys)
  let m := {ans.map with rel, unsure := ans.map.unsure || (!ans.map.detached && !r.realized)}
  {ans with map := m, keys := if m.detached then ans.keys else ks, same}

def reading (t : Term) (hits : List Hit) (i : Nat) (x y : Dims) : Reading :=
  match reach t hits i with
  | none =>
    if through t i then
      let ls := (node t t.root).labels
      {map := {rel := .identity, passes := passes (onLabels ls fun _ => .point) x y}, keys := "identity",
       keyConsumed := false, through := true, local_ := x.map fun _ => some true, absent := some true}
    else
      {map := {rel := .top, unsure := true}, keys := "top", keyConsumed := false,
       local_ := x.map fun _ => none, absent := none}
  | some r => finish t i r (keyReading t i (project t i x y r))

def rowFactor (t : Term) : Node → Option Nat
  | .draw _ => none
  | .leaf ls | .pred ls _ =>
    if ls.any fun l => (labelOf t l).sort == .position || (labelOf t l).sort == .key then none else some 1
  | .table _ k _ => k
  | _ => some 1

def tableRows (t : Term) : Option Nat :=
  t.nodes.toList.foldl (fun rows n => do return (← rows) * (← rowFactor t n)) (some 1)

/-- Count fixed table rows only for reads at the same example, position and key. -/
def readings (t : Term) (xs : List Dims) (y : Dims) : List Reading × Option Nat :=
  let hits := analyse t
  let rs := (List.range xs.length).zip xs |>.map fun (i, x) => reading t hits i x y
  let required := (node t t.root).labels.filter fun l => (labelOf t l).sort == .key
  let pointwise := (List.range xs.length).all fun i => match reach t hits i with
    | none => false
    | some r => required.all (sourceLabels t i r).contains && r.ctx.all fun (l, m) =>
      let sort := (labelOf t l).sort
      sort == .feature || sort == .entries || m == .point || squeezed t r.indices l
  let constant := (keyRow t 0).isSome && rs.all (·.map.detached)
  let rows := if constant then some 1 else
    if pointwise && !movedRows t && rs.all (fun r => r.map.rel == .identity && r.keys == "identity")
    then tableRows t else none
  (rs, rows)

/-- Coordinate evidence for a movement program. An unchanged digit is either
    copied, or the common most significant digit of two equal-volume blocks. -/
def sameDigit (src dst : List Nat) (l : Nat) : Action → Bool
  | .copy => true
  | .radix (i :: is) (j :: js) =>
    i == l && j == l && decide (is.Nodup ∧ js.Nodup) && is.all src.contains && js.all dst.contains
  | _ => false

def fixedDigit (t : Term) (l : Nat) : Bool :=
  (List.range t.nodes.size).all fun n =>
    let nd := node t n
    nd.labels.contains l && (arcs t nd).all fun e =>
      sameDigit (node t e.arg).labels nd.labels l (e.action l)

def sharedAxes (x y : Dims) : Dims :=
  x.filter fun (d, _) => (names x).count d == 1 && (names y).count d == 1

def keptAxis (t : Term) (y : Dims) (d : String × Nat) : Bool :=
  y.contains d && fixedDigit t d.2

/-- Order matters for an identity, but not for a bijection of intact rows.
    Inserted or dropped singleton coordinates carry no information. -/
def rowAxes (t : Term) (ls : List Nat) : List Nat :=
  ls.filter fun l => (labelOf t l).sort != .feature && !unitPosition t l

/-- A position radix with only one non-unit digit on each side
    transports that digit, even when the labels are different. -/
def rowImage (t : Term) (src dst : List Nat) (l : Nat) : Action → Option Nat
  | .copy => some l
  | .radix ins outs =>
    match ins.filter (!unitPosition t ·), outs.filter (!unitPosition t ·) with
    | [i], [j] =>
      if i == l && (labelOf t i).sort == .position && (labelOf t j).sort == .position &&
          ins.all src.contains && outs.all dst.contains then some j else none
    | _, _ => none
  | _ => none

def rowView (t : Term) (ordered : Bool) : Bool :=
  (List.range t.nodes.size).all fun n =>
    (arcs t (node t n)).all fun e =>
      let src := (node t e.arg).labels
      let dst := (node t n).labels
      let left := (rowAxes t src).map fun l => rowImage t src dst l (e.action l)
      let right := (rowAxes t dst).map some
      if ordered then left == right else decide (left.Perm right)

/-- The input feature subscript may depend on the output features, never
    on a row. A crop has one in-range tap in the executed kernel. -/
def featureOnly (t : Term) (src dst : List Nat) (l : Nat) : Action → Bool
  | .copy => dst.contains l
  | .pick _ => true
  | .affine w none [f] =>
    dst.contains w && (labelOf t w).sort == .feature && (cut l f).isSome
  | .radix ins outs => ins.contains l && decide ins.Nodup && ins.all src.contains &&
      outs.all fun d => dst.contains d && ((labelOf t d).sort == .feature || unitPosition t d)
  | _ => false

def rowIndependent (t : Term) : Bool :=
  (List.range t.nodes.size).all fun n =>
    (arcs t (node t n)).all fun e =>
      let src := (node t e.arg).labels
      src.all fun l => if (labelOf t l).sort == .feature then
        featureOnly t src (node t n).labels l (e.action l) else true

/-- A partition is the actual radix instruction, not a coincidence of
    feature counts. The cell count for a growing major is conditional. -/
structure Partition where
  joint : Nat
  major : Nat
  minor : Nat
  split : Bool

def partitionFrame (t : Term) (p : Partition) : Bool :=
  let one := [p.joint]
  let two := [p.major, p.minor]
  let ins := if p.split then one else two
  let outs := if p.split then two else one
  match node t 0, node t t.root with
  | .input 0 src, .move dst [(0, axes, .radix left right)] =>
    axes == ins && left == ins && right == outs && decide (ins ≠ outs) &&
    ins.all src.contains && outs.all dst.contains && (one ++ two).all (fun l => (labelOf t l).sort == .feature)
  | _, _ => false

def partitionOf (t : Term) (x y : Dims) : Option Partition := do
  let .move _ [(_, _, .radix ins outs)] := node t t.root | none
  let p ← match ins, outs with
    | [a], [b,c] => some (Partition.mk a b c true)
    | [b,c], [a] => some (Partition.mk a b c false)
    | _, _ => none
  let ds := x ++ y
  guard (partitionFrame t p && rowView t true)
  guard ([p.joint, p.major, p.minor].all fun l =>
    ds.any fun (d, k) => k == l && (names ds).count d == 1)
  let a := (labelOf t p.joint).base
  guard (a > 0 && a == (labelOf t p.major).base * (labelOf t p.minor).base)
  return p

def partitionCells (t : Term) (built : Array Nat) (p : Partition) : Nat × Bool :=
  let major := labelOf t p.major
  if major.scale == 1 then (major.base, false) else (built.getD p.major 0, true)

/-- The projected position map cannot express hidden key digits. -/
def singleGrid (t : Term) (ls : List Nat) : Bool :=
  ((rowAxes t ls).filter fun l => (labelOf t l).sort != .batch).length ≤ 1

end TensorEngine.Core.Term
