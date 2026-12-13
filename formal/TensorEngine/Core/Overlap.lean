/- The score-value overlap of an attention average at init (P36, `claims.attention_score_scale_moment`) and the Gram
   behind a self-contraction's off-diagonal scores (`claims.keymask_hidden_diagonal`), decided from the bound graph,
   never read from the engine. An average whose weights are a row-normalised pairwise contraction of two maps of one
   normed shared input H, its values a third map, reads P^1/2 of H's Gram across positions where the three maps are
   distinct draws that cannot affect H (`Dependence.Analysis.fresh`, across layers too), H is normed exactly over the
   contracted coordinates, and every op between is declared to carry its input's values and positions exactly. A
   stream's start describes its first layer only, so nothing is read past it. H's Gram: a lookup's rows (P ~ max(pi,
   1 / |contracted|), pi the ids' collision chance), or a dense input of fixed size through maps (Theta(1)); a lookup
   or map that is zero at init decides nothing. A pairwise contraction's Gram is that of its first operand over the
   coordinates it contracts, the same read.
   What the decision's soundness is: structural. The shape it decided is present in the bound graph
   (`Proofs/Core/Overlap.lean`). That P^1/2 is the exponent read at that shape is the claims' law (P36 for the average,
   `keymask_hidden_diagonal` for the contraction), not proved here. Trusted: the per-op declared carries, the ids'
   collision exponent (a fixed law of the ids' encoding), the dense inputs of fixed size and the dims' sizes. -/
import TensorEngine.Core.Dependence
import TensorEngine.Rules.Exp

namespace TensorEngine.Core.Overlap

open Dependence TensorEngine.Rules

/-- How an op's output carries one input exactly (`overlap.Role`); `kept` per output axis: the input axis it keeps. -/
inductive Role
  | same | lookup | rows | weights | values
  | norm (axes : List Nat)
  | map (axes : List Nat) (kept : List (Option Nat))
  | queries (axes : List Nat)
  | keys (axes : List Nat)
deriving DecidableEq

/-- Per op: each input's carry (none: undeclared), a lookup's collision exponent (none: never), per input whether it is
    a dense graph input of fixed size, and the sizes of the dims its carry's axes index (a norm's output dims, a
    pairwise contraction's first operand's). -/
structure Data where
  roles : List (Option Role) := []
  collision : Option Exp := none
  fixed : List Bool := []
  sizes : List Exp := []
deriving BEq

structure Op where
  node : Node
  data : Data

/-- The value the core reads: P^1/2's exponent (none: not derived) and the shared lookup's collision floor. -/
structure Decision where
  overlap : Option Exp
  collision : Option Exp
deriving BEq

/-- The op producing `t`; none for a graph input and for a stream's start. -/
def producerOf (ops : List Op) (cs : List Carry) (t : String) : Option Op :=
  if cs.any (·.start == t) then none else ops.find? (·.node.out == t)

def Op.declared (o : Op) : Option (List Role) :=
  if o.data.roles.isEmpty then none else o.data.roles.mapM id

/-- `t` followed back through ops returning their one input unchanged. -/
def through (ops : List Op) (cs : List Carry) : Nat → String → String
  | 0, t => t
  | n + 1, t => match producerOf ops cs t with
    | some o => match o.declared, o.node.ins with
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

/-- The exponent of P^1/2 of H's Gram across positions. -/
def gram (ops : List Op) (cs : List Carry) (s : Shared) : Option Exp :=
  match behind ops cs s.input with
  | some (lk, [Role.lookup]) => match lk.node.ins[0]? with
    | some ids => if lk.node.zero || ops.any (·.node.out == ids) then none else lookupGram lk.data.collision s.over
    | none => none
  | _ => match source ops cs ops.length s.input with
    | some x => if fixedInput ops x then some Exp.one else none
    | none => none

/-- The shared lookup's collision chance (none: not a lookup, or never). -/
def collision (ops : List Op) (cs : List Carry) (s : Shared) : Option Exp :=
  match behind ops cs s.input with
  | some (lk, [Role.lookup]) => lk.data.collision
  | _ => none

/-- Per op: the value read where P36's shape holds (none: undecided). -/
def decide (ops : List Op) (cs : List Carry) : List (Option Decision) :=
  let a := analyse (ops.map (·.node)) cs
  ops.map fun o => (shared a ops cs o).map fun s => ⟨gram ops cs s, collision ops cs s⟩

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
  ops.map fun o => (pairShared ops cs o).bind (gram ops cs)

end TensorEngine.Core.Overlap
