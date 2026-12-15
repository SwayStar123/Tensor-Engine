/- A primitive's term (`tensor_engine/defn/term.py`) as the read analysis sees it, and the read map composed from it
   (`tensor_engine/defn/reads.py`): per op input its `Reads.Map`, its key reading, which of its dims it stays local
   along, and whether it sums its key axis away.

   The term is a DAG of nodes, each over labels (one coordinate space each), operands before their users. Each
   instruction relates a coordinate of an operand's label to its own: the same coordinate (`point`), every one
   (`whole`: a contraction, a reduction, a top-k along it), those up to it (`pfx`: a recurrence's state carries earlier
   positions), a window of them (`window`: a convolution's patches), or not known (`top`). A path composes them
   (`Mode.then`), paths join (`Mode.join`); an input dim whose label is read `whole` is one of its map's `whole` dims,
   unless a `sel` in an operand of an instruction on its path selects along it (route's values beside its top-k
   weights: the other experts are read by none).
   Inside a recurrence the state's reading is the least fixpoint of its reading by the output and by the next state;
   an operand reaching the next state only as a factor of the state (a decay) is never read at the first position (the
   state is zero there). Soundness: `Proofs/Core/Term.lean`. -/
import TensorEngine.Core.Reads

namespace TensorEngine.Core.Term

open TensorEngine.Core.Reads

inductive Kind where
  | batch | position | key | feature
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
  | window (ls : List Nat) (covers : Bool) (arg : Nat)
  | recur (ls : List Nat) (args : List Nat) (state : Nat) (at_ : List Nat) (next out : Nat)
  | opaque (ls : List Nat) (args : List Nat)
  deriving Repr, Inhabited

def Node.labels : Node → List Nat
  | .input _ ls | .leaf ls | .slot ls | .ein ls _ | .co ls _ _ | .red ls _ _ | .sel ls _ _ | .window ls _ _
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

/-- An operand reached: its node, its labels' readings, whether only through a `sel`, its lag, and the labels a `sel`
    in an operand of any instruction on its path selects along (`cut`: entries off the selection may be annihilated,
    read by none; over-approximated, so a cut label is never read whole). -/
structure Hit where
  node : Nat
  ctx : Ctx
  sel : Bool
  lag : Nat
  cut : List Nat := []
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

/-- The slots a body reaches other than as a factor of the state in a product with it (`fuel` bounds the depth:
    past it a slot counts as reached). -/
def unannihilated (t : Term) (state : Nat) : Nat → Nat → Bool → List Nat
  | 0, n, _ => [n]
  | fuel + 1, n, factor =>
    match node t n with
    | .slot _ => if factor then [] else [n]
    | .co _ true args =>
        args.flatMap fun a => unannihilated t state fuel a (args.contains state && a != state)
    | .input .. | .leaf _ => []
    | .ein _ args | .co _ _ args | .opaque _ args | .recur _ args .. =>
        args.flatMap fun a => unannihilated t state fuel a false
    | .red _ _ a | .sel _ _ a | .window _ _ a => unannihilated t state fuel a false

/-- A lag survives a step that reads each position label at its own reading (else every position may be read). -/
def keepLag (t : Term) (ctx child : Ctx) (lag : Nat) : Nat :=
  if child.all fun (l, m) => (labelOf t l).sort != .position || m == ctx.get l then lag else 0

def Node.operands : Node → List Nat
  | .ein _ args | .co _ _ args | .opaque _ args | .recur _ args .. => args
  | .red _ _ a | .sel _ _ a | .window _ _ a => [a]
  | _ => []

/-- The labels a `sel` at or below `n` selects along, a recurrence's body included (`fuel` bounds the depth: past
    it, none; a deeper `sel` is out of reach, which `visit`'s fuel matches). -/
def selsBelow (t : Term) : Nat → Nat → List Nat
  | 0, _ => []
  | fuel + 1, n => match node t n with
    | .sel _ along a => along :: selsBelow t fuel a
    | .recur _ args _ _ next out => (args ++ [next, out]).flatMap (selsBelow t fuel)
    | nd => nd.operands.flatMap (selsBelow t fuel)

/-- Whether node `target` is below `n` (`fuel` bounds the depth: past it, not). -/
def below (t : Term) : Nat → Nat → Nat → Bool
  | 0, _, _ => false
  | fuel + 1, n, target => n == target || (node t n).operands.any fun a => below t fuel a target

/-- The readings of the nodes below `n` read by `ctx` (`fuel` bounds the depth: past it every leaf reads top). -/
def visit (t : Term) : Nat → Nat → Ctx → Bool → Nat → List Nat → List Hit
  | 0, n, _, sel, lag, cut => [{node := n, ctx := onLabels (node t n).labels (fun _ => .top), sel, lag, cut}]
  | fuel + 1, n, ctx, sel, lag, cut =>
    match node t n with
    | .input .. | .slot _ => [{node := n, ctx := onLabels (node t n).labels ctx.get, sel, lag, cut}]
    | .leaf _ => []
    | .ein ls args =>
        let cut := cut ++ args.flatMap (selsBelow t t.nodes.size)
        args.flatMap fun a =>
          let c := onLabels (node t a).labels fun l => if ls.contains l then ctx.get l else .whole
          visit t fuel a c sel (keepLag t ctx c lag) cut
    | .co _ _ args =>
        let cut := cut ++ args.flatMap (selsBelow t t.nodes.size)
        args.flatMap fun a => visit t fuel a (onLabels (node t a).labels ctx.get) sel lag cut
    | .red _ over a =>
        let c := onLabels (node t a).labels fun l => if over.contains l then .whole else ctx.get l
        visit t fuel a c sel (keepLag t ctx c lag) cut
    | .sel _ along a =>
        let c := onLabels (node t a).labels fun l => if l == along then .whole else ctx.get l
        visit t fuel a c true (keepLag t ctx c lag) cut
    | .window _ covers a =>
        visit t fuel a (onLabels (node t a).labels fun l =>
          if (labelOf t l).sort == .position then (ctx.get l).then (if covers then .window else .top) else ctx.get l)
          sel 0 cut
    | .opaque _ args =>
        let cut := cut ++ args.flatMap (selsBelow t t.nodes.size)
        args.flatMap fun a => visit t fuel a (onLabels (node t a).labels fun _ => .top) sel 0 cut
    | .recur ls args state at_ next out =>
        let p := ls.find? fun l => (labelOf t l).sort == .position
        let inner : Ctx := ctx.filter fun (l, _) => some l != p
        let fromOut := visit t fuel out inner false 0 []
        let stateLs := (node t state).labels
        let seed := (fromOut.filter (·.node == state)).foldl (fun c h => joinCtx c h.ctx)
          (onLabels stateLs fun _ => .point)
        let grow := fun (s : Ctx) => (visit t fuel next s false 0 []).filter (·.node == state) |>.foldl
          (fun c h => joinCtx c h.ctx) s
        let fix := settle grow seed stateLs
        let later := visit t fuel next fix false 0 []
        let free := unannihilated t state t.nodes.size next false ++ unannihilated t state t.nodes.size out false
        -- every earlier position is certainly read only where the next state reads the state and the output it
        let accumulates := later.any (·.node == state) && below t t.nodes.size out next
        (args.zip at_).flatMap fun (a, sl) =>
          let hits := (fromOut ++ later).filter (·.node == sl)
          let own := hits.foldl (fun c h => joinCtx c h.ctx) (onLabels (node t sl).labels fun _ => .point)
          let carried := later.any (·.node == sl)
          let first := if free.contains sl then 0 else 1
          let pm := (p.map ctx.get).getD .top
          visit t fuel a (onLabels (node t a).labels fun l =>
              if some l == p then pm.then (if !carried then .point else if accumulates then .pfx else .top)
              else own.get l)
            (sel || (!hits.isEmpty && hits.all (·.sel))) (if carried then first else max lag first)
            (cut ++ selsBelow t t.nodes.size n)

/-- What the paths from the root read of op input `i`: their joined readings, whether one path reads that join
    itself (else no read through it is certain), whether one is outside a `sel` (a gradient reads it), and their least
    lag. None where no path reaches it. -/
structure Reach where
  ctx : Ctx
  live : Bool
  realized : Bool
  lag : Nat
  cut : List Nat := []
  deriving Repr, Inhabited

def reach (t : Term) (hits : List Hit) (i : Nat) : Option Reach :=
  let mine := hits.filter fun h => match node t h.node with | .input j _ => j == i | _ => false
  match mine with
  | [] => none
  | h :: hs =>
    let ctx := hs.foldl (fun c h => joinCtx c h.ctx) h.ctx
    some {ctx, live := mine.any (!·.sel), lag := hs.foldl (fun n h => min n h.lag) h.lag,
          realized := (h :: hs).any fun h => sameCtx ctx h.ctx, cut := (mine.flatMap (·.cut)).eraseDups}

def analyse (t : Term) : List Hit :=
  visit t t.nodes.size t.root (onLabels (node t t.root).labels fun _ => .point) false 0 []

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
    -- a selection cutting along a label the output keeps leaves some output entries reading nothing
    let cutKept := ls.any fun l => r.cut.contains l && r.ctx.get l == .point
    {map := {rel, passes := passes r.ctx x y, detached := !r.live, lag := r.lag,
             unsure := unsure || !r.realized || cutKept, whole := wholeDims r.ctx r.cut x},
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
    | .leaf ls => ls.any fun l => (labelOf t l).sort == .position || (labelOf t l).sort == .key
    | _ => false
  (rs, if pointwise && !tables then some 1 else none)

end TensorEngine.Core.Term
