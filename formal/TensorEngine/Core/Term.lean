/- A primitive's term (`tensor_engine/defn/term.py`) as the read analysis sees it, and the read map composed from it
   (`tensor_engine/defn/reads.py`): per op input its `Reads.Map`, its key reading, which of its dims it stays local
   along, and whether it sums its key axis away.

   The term is a DAG of nodes, each over labels (one coordinate space each), operands before their users. Each
   instruction relates a coordinate of an operand's label to its own: the same coordinate (`point`), every one
   (`whole`: a contraction, a reduction, a top-k along it), those up to it (`pfx`: a recurrence's state carries earlier
   positions), a window of them (`window`: a convolution's patches), or not known (`top`). A path composes them
   (`Mode.then`), paths join (`Mode.join`). Inside a recurrence the state's reading is the least fixpoint of its
   reading by the output and by the next state; an operand reaching the next state only as a factor of the state
   (a decay) is never read at the first position (the state is zero there). Soundness:
   `Proofs/Core/Term.lean`. -/
import TensorEngine.Core.Reads

namespace TensorEngine.Core.Term

open TensorEngine.Core.Reads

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
  shows : Shows := .none
  deriving Repr, Inhabited, BEq

/-- A node; labels and operands by index (`ls`: its own labels). -/
inductive Node where
  | input (i : Nat) (ls : List Nat)
  | leaf (ls : List Nat)
  | slot (ls : List Nat)
  | ein (ls : List Nat) (args : List Nat)
  | co (ls : List Nat) (mul : Bool) (args : List Nat)
  | red (ls : List Nat) (over : List Nat) (arg : Nat)
  | sel (ls : List Nat) (along : Nat) (arg : Nat)
  | aff (ls : List Nat) (axis window : Nat) (frame : List (Int × Int × Nat × Nat × Nat)) (arg : Nat)
  | stop (ls : List Nat) (arg : Nat)
  | draw (ls : List Nat)
  | recur (ls : List Nat) (args : List Nat) (state : Nat) (at_ : List Nat) (next out : Nat)
  | opaque (ls : List Nat) (args : List Nat)
  deriving Repr, Inhabited

def Node.labels : Node → List Nat
  | .input _ ls | .leaf ls | .slot ls | .ein ls _ | .co ls _ _ | .red ls _ _ | .sel ls _ _ | .aff ls _ _ _ _ | .stop ls _ | .draw ls
  | .recur ls _ _ _ _ _ | .opaque ls _ => ls

structure Term where
  labels : Array Label
  nodes : Array Node
  root : Nat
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
  deriving Repr, Inhabited

def node (t : Term) (n : Nat) : Node := t.nodes.getD n (.opaque [] [])

def labelOf (t : Term) (l : Nat) : Label := t.labels.getD l {sort := .feature}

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
  | .red _ _ a | .sel _ _ a | .aff _ _ _ _ a | .stop _ a => [a]
  | _ => []

/-- Nodes reachable from the roots, ignoring any edge blocked by a zero state. -/
def below (t : Term) (roots : List Nat) (zero : Option Nat := none) : List Nat :=
  (List.range t.nodes.size).foldr (fun n seen =>
    if !seen.contains n then seen else
    let args := match node t n, zero with
      | .co _ true args, some z => if args.contains z then [z] else args
      | nd, _ => nd.operands
    args ++ seen) roots

/-- All users' contributions to a node. A lower witness survives only if one contributor attained the join. -/
def merge (h : Hit) (hs : List Hit) : Hit :=
  let ctx := hs.foldl (fun c h => joinCtx c h.ctx) h.ctx
  {node := h.node, ctx, sel := (h :: hs).all (·.sel), lag := hs.foldl (fun n h => min n h.lag) h.lag,
   realized := (h :: hs).any fun x => x.realized && sameCtx ctx x.ctx}

/-- Process a node once, after all its users. Keep the incoming edges for the final leaf queries. -/
def distribute (send : Hit → List Hit) (n : Nat) (hits : List Hit) : List Hit :=
  match hits.filter (·.node == n) with
  | [] => hits
  | h :: hs => send (merge h hs) ++ hits

def sweep (send : Hit → List Hit) (n : Nat) (seed : Hit) : List Hit :=
  (List.range n).foldr (distribute send) [seed]

abbrev Body := Nat → Ctx → List Hit

def send (t : Term) (body : Body) (h : Hit) : List Hit :=
  let ctx := h.ctx
  let sel := h.sel
  let lag := h.lag
  let emit := fun a c s d => {h with node := a, ctx := c, sel := s, lag := d}
  match node t h.node with
  | .input .. | .slot _ | .leaf _ | .draw _ => []
  | .ein ls args => args.map fun a =>
      let c := onLabels (node t a).labels fun l => if ls.contains l then ctx.get l else .whole
      emit a c sel (keepLag t ctx c lag)
  | .co _ _ args => args.map fun a => emit a (onLabels (node t a).labels ctx.get) sel lag
  | .red _ over a =>
      let c := onLabels (node t a).labels fun l => if over.contains l then .whole else ctx.get l
      [emit a c sel (keepLag t ctx c lag)]
  | .sel _ along a =>
      let c := onLabels (node t a).labels fun l => if l == along then .whole else ctx.get l
      [emit a c true (keepLag t ctx c lag)]
  | .stop _ a => [emit a ctx true lag]
  | .aff _ axis w frame a =>
      let covers := !frame.isEmpty && frame.all fun (lo, hi, s, d, k) =>
        0 ≤ lo && 0 ≤ hi && s == 1 && d == 1 && 0 < k
      [emit a (onLabels (node t a).labels fun l =>
        if l == axis then (ctx.get w).then (if covers then .window else .top) else ctx.get l)
        sel 0]
  | .opaque _ args => args.map fun a => emit a (onLabels (node t a).labels fun _ => .top) sel 0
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
      let accumulates := later.any (·.node == state) && (below t [out]).contains next
      (args.zip at_).map fun (a, sl) =>
        let hits := (fromOut ++ later).filter (·.node == sl)
        let own := hits.foldl (fun c h => joinCtx c h.ctx) (onLabels (node t sl).labels fun _ => .point)
        let carried := later.any (·.node == sl)
        let first := if free.contains sl then 0 else 1
        let pm := (p.map ctx.get).getD .top
        emit a (onLabels (node t a).labels fun l =>
            if some l == p then pm.then (if !carried then .point else if accumulates then .pfx else .top)
            else own.get l)
          (sel || (!hits.isEmpty && hits.all (·.sel))) (if carried then first else max lag first)

/-- One reverse sweep per body. Only crossing into a nested recurrence spends fuel. -/
def analyseFrom (t : Term) : Nat → Body
  | 0 => fun n ctx => [{node := n, ctx, sel := false, lag := 0}]
  | fuel + 1 => fun n ctx =>
      sweep (send t (analyseFrom t fuel)) (n + 1) {node := n, ctx, sel := false, lag := 0}

/-- What the paths from the root read of op input `i`: their joined readings, whether one path reads that join
    itself (else no read through it is certain), whether one is outside a `sel` (a gradient reads it), and their least
    lag. None where no path reaches it. -/
structure Reach where
  ctx : Ctx
  live : Bool
  realized : Bool
  lag : Nat
  deriving Repr, Inhabited

def reach (t : Term) (hits : List Hit) (i : Nat) : Option Reach :=
  let mine := hits.filter fun h => match node t h.node with | .input j _ => j == i | _ => false
  match mine with
  | [] => none
  | h :: hs =>
    let ctx := hs.foldl (fun c h => joinCtx c h.ctx) h.ctx
    some {ctx, live := mine.any (!·.sel), lag := hs.foldl (fun n h => min n h.lag) h.lag,
          realized := (h :: hs).any fun h => h.realized && sameCtx ctx h.ctx}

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
  | some p => match ctx.get p, (labelOf t p).sort, (labelOf t p).shows with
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

def names (ds : Dims) : List String := ds.map (·.1)

/-- Each dim named once on both sides is one label, read at its own coordinate. -/
def passes (ctx : Ctx) (x y : Dims) : Bool :=
  let shared := x.filter fun (d, _) => (names x).count d == 1 && (names y).count d == 1
  !shared.isEmpty && shared.all fun (d, l) => (y.find? (·.1 == d)).map (·.2) == some l && ctx.get l == .point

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

/-- Op input `i`'s reading: its map, key reading, whether its key axis is summed away, and per dim (then on a dim it
    lacks) whether it stays local. -/
structure Reading where
  map : Map
  keys : String
  keyConsumed : Bool
  local_ : List (Option Bool)
  absent : Option Bool
  deriving Repr, Inhabited

def reading (t : Term) (hits : List Hit) (i : Nat) (x y : Dims) : Reading :=
  let ls := match t.nodes.toList.find? (fun n => match n with | .input j _ => j == i | _ => false) with
    | some n => n.labels | none => []
  match reach t hits i with
  | none => {map := {rel := .top, unsure := true}, keys := "top", keyConsumed := false,
             local_ := x.map fun _ => none, absent := none}
  | some r =>
    let (rel, unsure) := relation t ls r.ctx
    let ks := keys t ls r.ctx
    {map := {rel, passes := passes r.ctx x y, detached := !r.live, lag := r.lag, unsure := unsure || !r.realized},
     keys := ks, keyConsumed := ks == "all" && (key t ls).any fun k => !(node t t.root).labels.contains k,
     local_ := x.map fun (d, _) => localAlong t ls r.ctx x (some d), absent := localAlong t ls r.ctx x none}

/-- Every input's reading, and the rows `IndexMap.rows` counts: 1 where each input is reached and read at its own
    example, position and key and no constant spans a position or key (a fixed table), else not counted. -/
def readings (t : Term) (xs : List Dims) (y : Dims) : List Reading × Option Nat :=
  let hits := analyse t
  let rs := (List.range xs.length).zip xs |>.map fun (i, x) => reading t hits i x y
  let pointwise := (List.range xs.length).all fun i => match reach t hits i with
    | none => false
    | some r => r.ctx.all fun (l, m) => (labelOf t l).sort == .feature || m == .point
  let tables := t.nodes.toList.any fun n => match n with
    | .draw _ => true
    | .leaf ls => ls.any fun l => (labelOf t l).sort == .position || (labelOf t l).sort == .key
    | _ => false
  (rs, if pointwise && !tables then some 1 else none)

end TensorEngine.Core.Term
