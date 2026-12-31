/- The score-value overlap of an attention average at init (P36, `claims.attention_score_scale_moment`) and the Gram
   behind a self-contraction's off-diagonal scores (`claims.keymask_hidden_diagonal`), decided from the bound graph,
   never read from the engine. An average whose weights are a row-normalised pairwise contraction of two maps of one
   normed shared input H, its values a third map, reads P^1/2 of H's Gram across positions where the three maps are
   distinct draws that cannot affect H (`Dependence.Analysis.fresh`, across layers too), H is normed exactly over the
   contracted coordinates, and every op between is declared to carry its input's values and positions exactly (or equals its input at init,
   `GOp.passes`). A
   stream's start describes its first layer only, so nothing is read past it. H's Gram: a lookup's rows (P ~ max(pi,
   1 / |contracted|), pi the ids' collision chance), or a dense input of fixed size through maps (Theta(1)); a lookup
   or map that is zero at init decides nothing. A sum of fresh lookups of distinct tables has normalized leading Gram sum_k s_k 1[id_k
   equal] with s_k the tables' shares of the init variance, so P ~ max(max_k s_k^2 pi_k, 1 / |contracted|): the
   largest collision where every s_k is Theta(1), which holds where the tables' init scales tie. The core decides the
   value and names the tied tables (`Decision.tied`); the certificate checker verifies the tie at x* (`Cert.untied`). A pairwise contraction's Gram is that of its first operand over the
   coordinates it contracts, the same read.
   What the decision's soundness is: structural. The shape it decided is present in the bound graph
   (`Proofs/Core/Overlap.lean`). That P^1/2 is the exponent read at that shape is the claims' law (P36 for the average,
   `keymask_hidden_diagonal` for the contraction), not proved here. The carries are derived from each op's bound term
   (`OverlapCarry.lean`). Trusted: the zero init law and emitted `kind` (the link from `add_forward`'s shape to
   `x + b`, `GOp.passes`), the ids' collision exponent (a fixed law of the ids' declared encoding) and the traced
   encodings and sizes.

   For softmax over m = Theta(1) keys per query (first count of three), convexity gives the upper
   bound whatever the values (`Orthogonal.convex_upper`). `bothSides` checks the shape for a lower read:
   a fresh Gaussian value map, with input and weights fixed under the draw. For pure lookups the normalized
   leading Gram is a convex combination of id-equality indicators, so its quadratic form is at least 1/m.
   Absorb an unnormalized lookup input's RMS into the value scale. For a norm over lookups and fresh maps,
   `Cert.ledTied` only selects a candidate. The replay gate plus row and power laws give a uniform lookup
   share floor s. With entrywise Gram error ε the quadratic form is at least s/m − ε (`led_gram_scale`),
   not s/m. The empirical Gram approximation, including the O(n^-1/2) error, is trusted.
   For an additive stream check the entire feedback
   path and bound each depth-summed write independently (`depthBounds`); under orthogonality the
   full second moment bounds each prefix. With growing keys group p by id only on a checked
   position axis through a single lookup of fixed input size (trusted `insizes=1`).
   This does not settle the coherence flag. The position premise still needs all three counts
   width-free (`freeCounts`). -/
import TensorEngine.Core.Dependence
import TensorEngine.Core.Fold
import TensorEngine.Rules.Exp

namespace TensorEngine.Core.Overlap

open Dependence TensorEngine.Rules

/-- How an op's output carries one input exactly (`overlap.Role`); `kept` per output axis: the input axis it keeps. -/
inductive Role
  | same | lookup | rows | weights | values | sum
  | norm (axes : List Nat)
  | map (axes : List Nat) (kept : List (Option Nat))
  | queries (axes : List Nat)
  | keys (axes : List Nat)
deriving DecidableEq

/-- A fold with identity state transport, giving the state slot and (for an update) the scaled write slot.
    Reuse Fold's state + write * factor split, without port views (broadcasts can lose freshness). -/
def additive (t : Term.Valued) : Option (Nat × Option Nat) := do
  let .fold ls step state := t.nd t.term.root | none
  let .input i xs := t.nd state | none
  guard (ls == xs)
  if step == state then return (i, none)
  guard (!t.term.nodes.any fun node => node matches .move ..)
  let .sum j ← Fold.read ⟨t, #[]⟩ [] state step | none
  guard (i != j)
  return (i, some j)

/-- Physical slot of the only position (or key) in an operand. The map role's `kept`
    tracks feature axes, not this implicit position axis. -/
def position (t : Term.Term) (ls : List Nat) (kind : Term.Kind) : Option (Nat × Nat) := do
  let [p] := ls.filter (fun l => (Term.labelOf t l).sort matches .position | .key) | none
  guard ((Term.labelOf t p).sort == kind)
  return (p, ls.idxOf p)

/-- A unary op preserves the position label at the same slot along every path,
    without a position-dependent leaf. -/
def keepsPosition (t : Term.Term) : Option Nat := do
  let [xs] := t.nodes.toList.filterMap (fun n => match n with | .input 0 ls => some ls | _ => none) | none
  let (p, i) ← position t xs .position
  guard (position t (Term.node t t.root).labels .position == some (p, i) && Term.tableRows t == some 1)
  let r ← Term.reach t (Term.analyse t) 0
  guard (r.ctx.get p = .point)
  return i

def port (t : Term.Valued) (roles : List (Option Role)) (args : List Nat) (role : Role) :
    Option (List Nat) :=
  args.findSome? fun a => match t.nd a with
    | .input i ls => if roles[i]? == some (some role) then some ls else none
    | _ => none

/-- The sole label summed out is the key, shared by weights and values. Return its
    slot in the value tensor, not its extent or the term-local label number. -/
def keySlot (t : Term.Valued) (roles : List (Option Role)) : Option Nat := do
  let .ein out args := t.nd t.term.root | none
  let [k] := t.summed out args | none
  let ws ← port t roles args Role.weights
  let vs ← port t roles args Role.values
  let (p, i) ← position t.term vs .key
  guard (p == k && ws.contains k)
  return i

/-- Per op: each input's carry (none: none derived, `OverlapCarry.lean`), a lookup's collision exponent (none: never),
    per input whether it is a dense graph input of fixed size, the sizes of the dims its carry's axes index (a norm's
    output dims, a pairwise contraction's first operand's, an average's counts: keys per query, queries per key, value
    coordinates; `sized` names the dims) and the input it equals at init (`GOp.passes`). -/
structure Data where
  roles : List (Option Role) := []
  collision : Option Exp := none
  fixed : List Bool := []
  sizes : List Exp := []
  sized : List String := []
  passes : Option Nat := none
  fold : Option (Nat × Option Nat) := none  -- Fold slots from the valued term (additive)
  view : Bool := false                    -- feature-only coordinate pullback, not Role.same
  column : Bool := false                  -- column action, not P36 evidence
  tableRank : Nat := 0                    -- number of indices of the table leaf
  fixedIds : Bool := false                 -- trusted input size (`insizes=1`) on this solve
  rowAxis : Option Nat := none             -- position kept, or key slot summed from values
deriving BEq

structure Op where
  node : Node
  data : Data

/-- The value the core reads: P^1/2's exponent (none: not derived), the shared lookup's collision floor and, for a sum
    of lookups, the tables whose init scales the certificate must find equal at x*. -/
structure Decision where
  overlap : Option Exp
  collision : Option Exp
  tied : List String := []
deriving BEq

/-- The op producing `t`; none for a graph input and for a stream's start. -/
def producerOf (ops : List Op) (cs : List Carry) (t : String) : Option Op :=
  if cs.any (·.start == t) then none else ops.find? (·.node.out == t)

def Op.declared (o : Op) : Option (List Role) :=
  if o.data.roles.isEmpty then none else o.data.roles.mapM id

/-- `t` followed back through ops returning their one input unchanged, or an input they equal at init. -/
def through (ops : List Op) (cs : List Carry) : Nat → String → String
  | 0, t => t
  | n + 1, t => match producerOf ops cs t with
    | some o => match o.data.passes with
      | some i => (o.node.ins[i]?).elim t (through ops cs n)
      | none => match o.declared, o.node.ins with
        | some [Role.same], x :: _ => through ops cs n x
        | _, _ => t
    | none => t

/-- The op behind `t` (past `through`) with its roles, none unless every input is declared. -/
def behind (ops : List Op) (cs : List Carry) (t : String) : Option (Op × List Role) :=
  match producerOf ops cs (through ops cs ops.length t) with
  | some o => (o.declared).map (o, ·)
  | none => none

/-- A map behind a tensor: its axes (the input axes it contracts) and which input axis each output axis keeps. -/
structure MapAt where
  op : Op
  axes : List Nat
  kept : List (Option Nat)

structure NormAt where
  op : Op
  axes : List Nat

structure ScoresAt where
  op : Op
  queries : List Nat
  keys : List Nat

def mapBehind (ops : List Op) (cs : List Carry) (t : String) : Option MapAt :=
  match behind ops cs t with
  | some (o, [Role.map axes kept]) => some ⟨o, axes, kept⟩
  | _ => none

def normBehind (ops : List Op) (cs : List Carry) (t : String) : Option NormAt :=
  match behind ops cs t with
  | some (o, [Role.norm axes]) => some ⟨o, axes⟩
  | _ => none

def scoresBehind (ops : List Op) (cs : List Carry) (t : String) : Option ScoresAt :=
  match behind ops cs t with
  | some (o, [Role.queries qa, Role.keys ka]) => some ⟨o, qa, ka⟩
  | _ => none

/-- The input a row normalisation (a softmax's rows) reads. -/
def rowsBehind (ops : List Op) (cs : List Carry) (t : String) : Option String :=
  match behind ops cs t with
  | some (o, [Role.rows]) => o.node.ins[0]?
  | _ => none

/-- The shared input H and the total size of the contracted dims. -/
structure Shared where
  input : String
  over : Exp

def sameAxes (xs ys : List Nat) : Bool := xs.all ys.contains && ys.all xs.contains

/-- P36's shape at average `o`: weights rows of `queries . keys` of maps of one norm's output, values a third map,
    the maps distinct draws that cannot affect it, its norm over the contracted coordinates. -/
def shared (a : Analysis) (ops : List Op) (cs : List Carry) (o : Op) : Option Shared := do
  let w ← o.node.ins[0]?
  let v ← o.node.ins[1]?
  let sc ← scoresBehind ops cs (← rowsBehind ops cs w)
  let m0 ← mapBehind ops cs (← sc.op.node.ins[0]?)
  let m1 ← mapBehind ops cs (← sc.op.node.ins[1]?)
  let m2 ← mapBehind ops cs v
  let p0 ← m0.op.node.param
  let p1 ← m1.op.node.param
  let p2 ← m2.op.node.param
  let n0 ← normBehind ops cs (← m0.op.node.ins[0]?)
  let n1 ← normBehind ops cs (← m1.op.node.ins[0]?)
  let n2 ← normBehind ops cs (← m2.op.node.ins[0]?)
  let sizes ← m0.axes.mapM (n0.op.data.sizes[·]?)
  let h ← n0.op.node.ins[0]?
  if o.data.roles == [some Role.weights, some Role.values] &&
      m0.axes == m1.axes && m0.axes == m2.axes && m0.kept == m1.kept && m0.kept == m2.kept &&
      sc.queries == sc.keys && sc.queries.all (fun i => m0.kept[i]? == some none) &&
      p0 != p1 && p0 != p2 && p1 != p2 &&
      a.fresh m0.op.node p0 && a.fresh m1.op.node p1 && a.fresh m2.op.node p2 &&
      n0.op.node.out == n1.op.node.out && n0.op.node.out == n2.op.node.out && sameAxes n0.axes m0.axes then
    some ⟨h, sizes.foldl (· + ·) Exp.one⟩
  else none

/-- A dense graph input of fixed size: no op produces it and some op reads it as one. -/
def fixedInput (ops : List Op) (t : String) : Bool :=
  !ops.any (·.node.out == t) && ops.any fun o => (o.node.ins.zip o.data.fixed).any fun (x, f) => x == t && f

/-- Maps followed back to the input they apply, none through a map that is zero at init. -/
def source (ops : List Op) (cs : List Carry) : Nat → String → Option String
  | 0, t => some t
  | n + 1, t => match mapBehind ops cs t with
    | some m => if m.op.node.zero then none else m.op.node.ins[0]?.bind (source ops cs n)
    | none => some (through ops cs ops.length t)

/-- A lookup's rows: P ~ max(pi, 1 / |over|) where the two are ordered, the exponent of P^1/2. -/
def lookupGram (collision : Option Exp) (over : Exp) : Option Exp :=
  let rows := over.neg
  let p := collision.getD rows
  if rows.le p then some (p.smul (1 / 2)) else if p.le rows then some (rows.smul (1 / 2)) else none

/-- A lookup at init: its collision exponent and table, where it is nonzero, its ids are no op's output and its table
    is a fresh draw. -/
def lookupAt (a : Analysis) (ops : List Op) (cs : List Carry) (t : String) : Option (Option Exp × String) :=
  match behind ops cs t with
  | some (lk, [Role.lookup]) => do
    let ids ← lk.node.ins[0]?
    let p ← lk.node.param
    if lk.node.zero || ops.any (·.node.out == ids) || !a.fresh lk.node p then none else some (lk.data.collision, p)
  | _ => none

/-- The lookups `t` is: one, or the sum of distinct-table lookups (`Role.sum` on every input). -/
def lookupsAt (a : Analysis) (ops : List Op) (cs : List Carry) (t : String) : Option (List (Option Exp × String)) :=
  match lookupAt a ops cs t with
  | some l => some [l]
  | none => match behind ops cs t with
    | some (o, rs) =>
      if rs.isEmpty || !rs.all (· == Role.sum) then none else
        (o.node.ins.mapM (lookupAt a ops cs)).bind fun ls =>
          if (ls.map (·.2)).Nodup then some ls else none
    | none => none

/-- The largest collision among `cs` (none inside: no addend collides), where they are ordered. -/
def maxCollision : List Exp → Option (Option Exp)
  | [] => some none
  | c :: cs => (maxCollision cs).bind fun
    | none => some (some c)
    | some m => if m.le c then some (some c) else if c.le m then some (some m) else none

/-- The exponent of P^1/2 of H's Gram across positions. -/
def gram (a : Analysis) (ops : List Op) (cs : List Carry) (s : Shared) : Option Exp :=
  match lookupsAt a ops cs s.input with
  | some ls => (maxCollision (ls.filterMap (·.1))).bind (lookupGram · s.over)
  | none => match source ops cs ops.length s.input with
    | some x => if fixedInput ops x then some Exp.one else none
    | none => none

/-- The shared lookups' largest collision chance (none: not lookups, or never). -/
def collision (a : Analysis) (ops : List Op) (cs : List Carry) (s : Shared) : Option Exp :=
  (lookupsAt a ops cs s.input).bind fun ls => (maxCollision (ls.filterMap (·.1))).bind id

/-- The tables of a sum whose init scales must tie (none for one lookup: its share is all of H). -/
def tied (a : Analysis) (ops : List Op) (cs : List Carry) (s : Shared) : List String :=
  match lookupsAt a ops cs s.input with
  | some ls => if ls.length < 2 then [] else ls.map (·.2)
  | none => []

/-- Per op: the value read where P36's shape holds (none: undecided). -/
def decide (ops : List Op) (cs : List Carry) : List (Option Decision) :=
  let a := analyse (ops.map (·.node)) cs
  ops.map fun o => (shared a ops cs o).map fun s => ⟨gram a ops cs s, collision a ops cs s, tied a ops cs s⟩

/-- `h` is a lookup or a sum of them, or such a sum normed over the coordinates `m` contracts: its normalized
    leading Gram is a convex combination of the ids' equality indicators under the Gram law. -/
def lookupBuilt (a : Analysis) (ops : List Op) (cs : List Carry) (m : MapAt) (h : String) : Bool :=
  match normBehind ops cs h with
  | some n => sameAxes n.axes m.axes && ((n.op.node.ins[0]?).bind (lookupsAt a ops cs)).isSome
  | none => (lookupsAt a ops cs h).isSome

/-- The addends of `t` through nested sums (`Role.sum` on every input); `t` itself where it is no sum. -/
def summands (ops : List Op) (cs : List Carry) : Nat → String → List String
  | 0, t => [t]
  | n + 1, t => match behind ops cs t with
    | some (o, rs) => if !rs.isEmpty && rs.all (· == Role.sum) then o.node.ins.flatMap (summands ops cs n) else [t]
    | none => [t]

/-- The accepted lookups among `leaves`: each one's table and the lookup op's output. -/
def lookupsOf (a : Analysis) (ops : List Op) (cs : List Carry) (leaves : List String) : List (String × String) :=
  leaves.filterMap fun t => (lookupAt a ops cs t).bind fun (_, p) => (behind ops cs t).map fun (o, _) => (p, o.node.out)

/-- The input under a norm over the map's coordinates is a sum of distinct-table lookups
    and maps of fresh draws (no table or norm gain). Return the sum and lookup outputs for
    the candidate test and replay gate; the shape alone gives no lower bound on their share. -/
def ledBy (a : Analysis) (ops : List Op) (cs : List Carry) (m : MapAt) (h : String) :
    Option (String × List String) := do
  let n ← normBehind ops cs h
  let x ← n.op.node.ins[0]?
  let leaves := summands ops cs ops.length x
  let tables : List String := (lookupsOf a ops cs leaves).map (·.1)
  let mapped := fun t => (mapBehind ops cs t).any fun mt => mt.op.node.param.any fun q =>
    !tables.contains q && n.op.node.param != some q && a.fresh mt.op.node q
  if sameAxes n.axes m.axes && !tables.isEmpty && Decidable.decide tables.Nodup &&
      leaves.all (fun t => (lookupAt a ops cs t).isSome || mapped t) then
    some (x, (lookupsOf a ops cs leaves).map (·.2))
  else none

/-- Return a built index as data. A curried lookup alone lets native eta expansion move
    the build inside each query. -/
structure ByName (α : Type) where
  query : String → α

instance {α : Type} : CoeFun (ByName α) (fun _ => String → α) := ⟨ByName.query⟩

/-- Index the carry walk's producers and states once. Collisions still compare full names. -/
def index {α : Type} (pairs : List (String × α)) : ByName (Option α) :=
  let size := pairs.length + 1
  let bucket := fun s : String => (hash s).toNat % size
  let table := pairs.foldl (fun bs p => bs.modify (bucket p.1) (p :: ·)) (Array.replicate size [])
  ⟨fun s => (table.getD (bucket s) []).lookup s⟩

/-- Membership and freshness queries on the block and the precomputed draw closures.
    Build indices outside the walk; each write queries only its own inputs and predecessor. -/
def members (names : List String) : ByName Bool :=
  let get := index (names.map (·, ()))
  ⟨fun t => (get t).isSome⟩

def draws (a : Analysis) : ByName (List String → Bool) :=
  let get := index (a.draws.map fun (q, ts) => (q, members ts))
  ⟨fun q ins => a.valid && (get q).any fun dep => ins.all (!dep ·)⟩

abbrev Lead := String × List String

/-- An additive step on the way back from the carry. Require all output coordinates fresh,
    so the evidence serves every norm without another walk. Take the write directly at
    the map output: no unverified view or broadcast. -/
def previous (fetch : String → Option Op) (fresh : String → List String → Bool)
    (inside owns : String → Bool) (start seed t : String) : Option String := do
  let o ← fetch t
  guard (o.node.stream == some start && inside t)
  let (i, some j) ← o.data.fold | none
  let prev ← o.node.ins[i]?
  let w ← fetch (← o.node.ins[j]?)
  let some [Role.map _ kept] := w.declared | none
  let q ← w.node.param
  guard (w.node.stream.isNone && owns q && kept.all Option.isNone &&
    fresh q w.node.ins && fresh q [seed, prev])
  return prev

/-- All states on the feedback path, only if every step preserves the seed. -/
def states (back : String → Option String) (start : String) : Nat → String → Option (List String)
  | 0, _ => none
  | fuel + 1, t => if t == start then some [t] else do
    let prev ← back t
    return t :: (← states back start fuel prev)

/-- A direct table with graph-input ids. A fixed input size also bounds the number of distinct rows. -/
def tables (ops : List Op) (fresh : String → List String → Bool) : ByName (Option (Option Nat)) :=
  let produced := members (ops.map (·.node.out))
  index (ops.filterMap fun o => do
    guard (o.declared == some [Role.lookup] && o.node.stream.isNone && !o.node.zero)
    let p ← o.node.param
    let ids ← o.node.ins[0]?
    guard (!produced ids && fresh p o.node.ins)
    return (o.node.out, if o.data.fixedIds then o.data.rowAxis else none))

/-- Direct norm reads for the new paths: require an undrawn gain, so not a write's draw. -/
def norms (ops : List Op) : ByName (Option NormAt) :=
  index (ops.filterMap fun o => do
    let some [Role.norm axes] := o.declared | none
    guard (o.node.stream.isNone && !o.node.draw)
    return (o.node.out, ⟨o, axes⟩))

/-- Use the completed carry as the root of the independent depth check, including
    writes after this read in the representative block. -/
def carryLead (size : Nat) (fetch : String → Option Op) (fresh : String → List String → Bool)
    (table : String → Option (Option Nat)) (c : Carry) : Option (List String × String) := do
  let start ← fetch c.start
  let (i, none) ← start.data.fold | none
  let seed ← start.node.ins[i]?
  let _ ← table seed
  let back := previous fetch fresh (members c.block) (members c.own) c.start seed
  let path ← states back c.start size c.output
  return (path, seed)

structure Cache where
  fetch : ByName (Option Op)
  fresh : ByName (List String → Bool)
  norm : ByName (Option NormAt)
  table : ByName (Option (Option Nat))
  stream : ByName (Option Lead)

def carried (a : Analysis) (ops : List Op) (cs : List Carry) : Cache :=
  let fetch := index (ops.map fun o => (o.node.out, o))
  let fresh := draws a
  let table := tables ops fresh
  let size := ops.length
  let stream := index (cs.flatMap fun c => match carryLead size fetch fresh table c with
    | none => []
    | some (path, seed) => path.map fun t => (t, c.output, [seed]))
  ⟨fetch, fresh, norms ops, table, stream⟩

def normSource (cache : Cache) (m : MapAt) (h : String) (axis : Option Nat := none) : Option String := do
  let n ← cache.norm h
  guard (!n.axes.isEmpty && sameAxes n.axes m.axes && axis.all (fun i => n.op.data.rowAxis == some i))
  n.op.node.ins[0]?

def streamLead (cache : Cache) (m : MapAt) (h : String) : Option Lead :=
  (normSource cache m h).bind cache.stream.query

/-- A single lookup whose id space is fixed (not merely a large collision chance).
    The declared norm and map act alike at equal ids. -/
def fixedSupport (cache : Cache) (o : Op) (m : MapAt) (h : String) : Bool :=
  o.data.rowAxis.any fun i => m.op.data.rowAxis == some i &&
    (cache.table h == some (some i) ||
      (normSource cache m h (some i)).any fun x => cache.table x == some (some i))

/-- The extra growing-count case uses direct map outputs only. Fixed counts retain
    their existing exact-carry walk. -/
def valueMap (ops : List Op) (cs : List Carry) (cache : Cache) (o : Op) (v : String) : Option MapAt := do
  if o.data.sizes[0]? == some Exp.one then mapBehind ops cs v else
    let w ← cache.fetch v
    let some [Role.map axes kept] := w.declared | none
    guard w.node.stream.isNone
    return ⟨w, axes, kept⟩

/-- An operand selected by its declared carry, ignoring extra reads. -/
def Data.inputOf (d : Data) (ins : List String) (role : Role) : Option String :=
  ((d.roles.zip ins).find? fun (r, _) => r == some role).map (·.2)

def Data.valueInput (d : Data) (ins : List String) : Option String :=
  d.inputOf ins Role.values

/-- Evidence for the lower side. An empty inner option needs no scale test. -/
def bothSides (a : Analysis) (ops : List Op) (cs : List Carry) (cache : Cache)
    (o : Op) (w : String) : Option (Option Lead) := do
  let m ← valueMap ops cs cache o (← o.data.valueInput o.node.ins)
  let p ← m.op.node.param
  let h ← m.op.node.ins[0]?
  guard (cache.fresh p m.op.node.ins && cache.fresh p [w])
  if o.data.sizes[0]? != some Exp.one then
    guard (fixedSupport cache o m h)
    return none
  if lookupBuilt a ops cs m h then return none
  return some (← ledBy a ops cs m h <|> streamLead cache m h)

/-- A softmax average with fixed key count (upper bound always; lower candidate if `bothSides`),
    or growing count with a fixed-support witness. -/
def averageAt (a : Analysis) (ops : List Op) (cs : List Carry) (cache : Cache)
    (o : Op) : Option (Bool × Option Lead) := do
  guard (o.data.roles == [some Role.weights, some Role.values] && o.data.sizes.length == 3)
  let w ← o.node.ins[0]?
  let _ ← o.node.ins[1]?
  let _ ← rowsBehind ops cs w
  let lower := bothSides a ops cs cache o w
  if o.data.sizes[0]? == some Exp.one || lower.isSome then some (lower.isSome, lower.join) else none

/-- One pass shares both the feedback evidence and each lower-side decision with its lead. -/
def assessed (ops : List Op) (cs : List Carry) : Cache × List (Option Bool) × List (Option Lead) :=
  let a := analyse (ops.map (·.node)) cs
  let cache := carried a ops cs
  let ds := ops.map (averageAt a ops cs cache)
  (cache, ds.map fun d => d.map (·.1), ds.map fun d => d.bind (·.2))

def averages (ops : List Op) (cs : List Carry) : List (Option Bool) × List (Option Lead) :=
  (assessed ops cs).2

/-- Per op: whether all three of an average's counts are width-free (its reductions over positions are then vacuous). -/
def freeCounts (ops : List Op) : List Bool :=
  ops.map fun o => o.data.sizes.length == 3 && o.data.sizes.all (· == Exp.one)

/-- No map behind `h` keeps one of the coordinates `qa` (they are fresh coordinates, not ones of the map's input). -/
def freshCoords (ops : List Op) (cs : List Carry) (qa : List Nat) (h : String) : Bool :=
  match mapBehind ops cs h with
  | some m => qa.all fun i => m.kept[i]? == some none
  | none => true

/-- A pairwise contraction's first operand and the total size of the coordinates it contracts, where they are fresh. -/
def pairShared (ops : List Op) (cs : List Carry) (o : Op) : Option Shared :=
  match o.declared, o.node.ins[0]? with
  | some [Role.queries qa, Role.keys _], some h =>
    (qa.mapM (o.data.sizes[·]?)).bind fun sizes =>
      if freshCoords ops cs qa h then some ⟨h, sizes.foldl (· + ·) Exp.one⟩ else none
  | _, _ => none

/-- Per op: the exponent of P^1/2 of a pairwise contraction's first operand's Gram (none: not one, or undecided). -/
def grams (ops : List Op) (cs : List Carry) : List (Option Exp) :=
  let a := analyse (ops.map (·.node)) cs
  ops.map fun o => (pairShared ops cs o).bind (gram a ops cs)

end TensorEngine.Core.Overlap
