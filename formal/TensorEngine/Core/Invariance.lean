/- Operand invariances (`Primitive.invariance`): which changes of an operand change a primitive's output only by one of
   the output's invariance kinds, decided from its term (`defn.term`, sent by `defn.invariance`). A change of one
   operand is pushed through the term's nodes in order as an abstract `Change`: none, an additive change varying only
   along some labels (a known multiple of the operand's own where the coordinates are its), a positive factor varying
   only along some labels raised to a known power, or unknown; each may hold of small changes only (a top-k is locally
   constant) or under a premise (a fixed floor or eps below a rescaled moment). The output's change is then read as
   the kinds it is: a shift the same at every position (`P`: varying along features only), one value per position
   (`F`: along no feature), constant along the keys (`K`), a per-position factor (`S`), or none at all (`e`).
   Trusted: each instruction's transfer (`step`; e.g. a mean over labels a change does not vary along keeps it, a
   square root halves a factor's power, a top-k is unchanged by a shift or a positive factor constant along its axis,
   normalising over a one-member selection gives its indicator), and the labels' sorts and one-entry extents as the
   term's. Soundness: `Proofs/Core/Invariance.lean`. Lean core only. -/

namespace TensorEngine.Core.Invariance

/-- A label's sort as the kinds read it, and whether it has one entry at every size (no change varies along it). -/
structure Label where
  feature : Bool
  key : Bool
  unit : Bool
  deriving Repr, Inhabited

/-- An index map's kind: a broadcast or singleton drop (`keep`), a join of its operands along `acts` (`cat`), or another
    map acting on its operand's labels `acts` (`map`; `fill`: some output entries read a fill, `zeroFill` of 0). -/
inductive Ix where
  | keep
  | cat
  | map (fill zeroFill : Bool)
  deriving Repr, Inhabited

/-- A term node: its labels, operands by node index. -/
inductive Node where
  | input (i : Nat) (ls : List Nat)
  | param (ls : List Nat)
  /-- A fixed leaf: a constant (`zero`: identically 0; `const`: a recorded value), or a buffer, multiplier, predicate,
      draw or recurrence slot. -/
  | zero (ls : List Nat)
  | const (ls : List Nat)
  | leaf (ls : List Nat)
  | co (fn : String) (ls : List Nat) (args : List Nat)
  | ein (ls : List Nat) (args : List Nat)
  /-- Its operand's value (a stop-gradient, a fold's step). -/
  | pass (ls : List Nat) (arg : Nat)
  | red (how : String) (ls over : List Nat) (arg : Nat)
  /-- A top-k indicator along `along`, of one member at every size (`one`). -/
  | sel (ls : List Nat) (along : Nat) (one : Bool) (arg : Nat)
  | move (ls : List Nat) (ix : Ix) (args : List Nat) (acts : List Nat)
  | recur (ls : List Nat) (args : List Nat)
  deriving Repr, Inhabited

def Node.labels : Node → List Nat
  | .input _ ls | .param ls | .zero ls | .const ls | .leaf ls | .co _ ls _ | .ein ls _ | .pass ls _ | .red _ ls _ _
  | .sel ls .. | .move ls .. | .recur ls _ => ls

def Node.args : Node → List Nat
  | .co _ _ a | .ein _ a | .move _ _ a _ | .recur _ a => a
  | .pass _ a | .red _ _ _ a | .sel _ _ _ a => [a]
  | _ => []

/-- A change's shape. -/
inductive Shape where
  | zero
  /-- An additive change varying only along `vary`; `coef`: it is `coef` times the operand's own change, read at the
      same coordinates. -/
  | add (vary : List Nat) (coef : Option Rat)
  /-- The value times a positive factor varying only along `vary`, to the power `deg`. -/
  | mul (vary : List Nat) (deg : Rat)
  | top
  deriving Repr, Inhabited, BEq

/-- A change, `local_`: for small changes only; `premised`: under a fixed floor below the rescaled moment. -/
structure Change where
  shape : Shape
  local_ : Bool := false
  premised : Bool := false
  deriving Repr, Inhabited, BEq

def Change.none : Change := {shape := .zero}
def Change.top : Change := {shape := .top}

def union (a b : List Nat) : List Nat := a ++ b.filter (!a.contains ·)
def minus (a b : List Nat) : List Nat := a.filter (!b.contains ·)
def meets (a b : List Nat) : Bool := a.any b.contains

structure Term where
  labels : Array Label
  nodes : Array Node

def Term.label (t : Term) (l : Nat) : Label := t.labels.getD l default
def Term.node (t : Term) (n : Nat) : Node := t.nodes.getD n (.leaf [])
/-- The labels a change may vary along: those of more than one entry. -/
def Term.live (t : Term) (vs : List Nat) : List Nat := vs.filter (!(t.label ·).unit)

/-- `c` with the flags of `a` and `b` added. -/
def Change.join (c a b : Change) : Change :=
  {c with local_ := c.local_ || a.local_ || b.local_, premised := c.premised || a.premised || b.premised}

/-- The flags of every change in `cs`, on `s`. -/
def flagged (cs : List Change) (s : Shape) : Change :=
  cs.foldl (fun acc c => acc.join c Change.none) {shape := s}

def neg : Shape → Shape
  | .add v c => .add v (c.map (- ·))
  | s => s

/-- A factor shape: the labels a positive factor varies along and its power (none: power 0); `none` otherwise. -/
def power : Shape → Option (List Nat × Rat)
  | .zero => some ([], 0)
  | .mul v d => some (v, d)
  | _ => none

def mulShape (v : List Nat) (d : Rat) : Shape := if d == 0 then .zero else .mul v d

/-- The product of factor shapes. -/
def product (ps : List (List Nat × Rat)) : List Nat × Rat :=
  ps.foldl (fun (v, d) (w, e) => (union v w, d + e)) ([], 0)

/-- A rescaled value plus an unchanged one: exact where that is identically zero (`some true`), premised where it is
    a recorded constant (`some false`, a floor the rescaled moment dominates under its premise), else unknown. -/
def offset (c : Change) (v : List Nat) (d : Rat) (fixed : Option Bool) : Change :=
  match fixed with
  | some true => {c with shape := .mul v d}
  | some false => {c with shape := .mul v d, premised := true}
  | none => Change.top

/-- `a + sign * b`; `fixed`: what the unchanged operand is (`offset`). -/
def sum (a b : Change) (sign : Rat) (fixed : Option Bool) : Change :=
  let pick (s : Shape) : Change := Change.join {shape := s} a b
  match a.shape, b.shape with
  | .zero, .zero => pick .zero
  | .add v c, .zero => pick (.add v c)
  | .zero, .add v c => pick (if sign < 0 then neg (.add v c) else .add v c)
  | .add v (some c), .add w (some d) =>
    pick (if c + sign * d == 0 then .zero else .add (union v w) (some (c + sign * d)))
  | .add v _, .add w _ => pick (.add (union v w) none)
  | .mul v d, .mul w e => pick (if d == e then .mul (union v w) d else .top)
  | .mul v d, .zero => offset (pick .zero) v d fixed
  | .zero, .mul v d => if sign > 0 then offset (pick .zero) v d fixed else Change.top
  | _, _ => Change.top

/-- What a fixed node is to `offset`: identically zero, a recorded constant, or neither. -/
def fixedValue (t : Term) (n : Nat) : Option Bool :=
  match t.node n with
  | .zero _ => some true
  | .const _ => some false
  | _ => none

/-- The power a function raises a positive factor to (`abs` keeps it, `clamp` under its floor's premise). -/
def exponent : String → Option Rat
  | "sq" => some 2
  | "sqrt" | "sqrt0" => some (1 / 2)
  | "rsqrt" => some (-1 / 2)
  | "abs" | "clamp" => some 1
  | _ => none

/-- A change through a coordinatewise function `fn` (`args`: the operand nodes, `cs` their changes). -/
def co (t : Term) (fn : String) (args : List Nat) (cs : List Change) : Change :=
  let keep := flagged cs
  if cs.all (·.shape == .zero) then keep .zero else
  match fn, cs, args with
  | "add", [a, b], [x, y] =>
    sum a b 1 (if a.shape == .zero then fixedValue t x else fixedValue t y)
  | "sub", [a, b], [x, y] =>
    sum a b (-1) (if a.shape == .zero then fixedValue t x else fixedValue t y)
  | "neg", [a], _ => keep (neg a.shape)
  | "identity", [a], _ => a
  | "mul", _, _ =>
    (match cs.mapM (power ·.shape) with
     | some ps => keep (mulShape (product ps).1 (product ps).2)
     | none =>
       (match (cs.zip args).filter (·.1.shape != .zero) with
        | [({shape := .add v _, ..}, x)] =>
          keep (.add (union v ((args.filter (· != x)).flatMap fun y => (t.node y).labels)) none)
        | _ => Change.top))
  | "div", [a, b], [_, y] =>
    (match power a.shape, power b.shape, a.shape, b.shape with
     | some (v, d), some (w, e), _, _ => keep (mulShape (union v w) (d - e))
     | _, _, .add v _, .zero => keep (.add (union v (t.node y).labels) none)
     | _, _, _, _ => Change.top)
  | f, [a], _ =>
    (match exponent f, a.shape with
     | some p, .mul v d => {keep (mulShape v (d * p)) with premised := a.premised || f == "clamp"}
     | _, _ => Change.top)
  | "where", [c, a, b], _ => if c.shape == .zero && a.shape == b.shape then keep a.shape else Change.top
  | _, _, _ => Change.top

/-- The one-member top-k whose indicator a value normalised over that selection is: `x * s / sum_R (x * s)` (the sum
    possibly plus an identical zero), `s` a one-member top-k along `R`. -/
def selected (t : Term) (num den : Nat) : Option Nat := do
  let .co "mul" _ factors := t.node num | none
  let s ← factors.find? fun f => match t.node f with
    | .sel _ _ true _ => true
    | _ => false
  let .sel _ along _ _ := t.node s | none
  let total := match t.node den with
    | .co "add" _ [r, z] => if fixedValue t z == some true then r else den
    | _ => den
  let .red "sum" _ [r] x := t.node total | none
  if r == along && x == num then some s else none

/-- A product summed over labels (`ein`) with operand changes `ops`. -/
def ein (t : Term) (ls args : List Nat) (ops : List Change) : Change :=
  let keep := flagged ops
  let summed := minus (args.flatMap fun a => (t.node a).labels) ls
  match (args.zip ops).filter (·.2.shape != .zero) with
  | [(a, {shape := .add v coef, ..})] =>
    let others := (args.filter (· != a)).flatMap fun b => (t.node b).labels
    let same := args.length == 1 && (t.node a).labels.all ls.contains && ls.all (t.node a).labels.contains
    keep (.add ((union v others).filter ls.contains) (if same then coef else none))
  | changed =>
    (match changed.mapM (power ·.2.shape) with
     | some ps =>
       let (v, d) := product ps
       if meets (t.live v) summed then Change.top else keep (mulShape v d)
     | none => Change.top)

/-- A reduction `how` over `over` keeping `ls`, of an operand changed by `c`. -/
def red (t : Term) (how : String) (ls over : List Nat) (c : Change) : Change :=
  let keep := flagged [c]
  let hit := match c.shape with
    | .add v _ | .mul v _ => meets (t.live v) over
    | _ => true
  let order := how == "max" || how == "min"
  match c.shape with
  | .add v coef =>
    if !hit && (how == "mean" || order) then keep (.add (minus v over) coef)
    else if how == "sum" || how == "mean" then
      keep (.add (union (minus v over) (if hit then ls.filter over.contains else [])) none)
    else Change.top
  | .mul v d => if !hit && (how == "sum" || how == "mean" || order) then keep (.mul v d) else Change.top
  | _ => Change.top

/-- An index map of kind `ix` acting on `acts`, writing `ls`, of operands changed by `ops`. -/
def move (t : Term) (ls : List Nat) (ix : Ix) (args acts : List Nat) (ops : List Change) : Change :=
  let keep := flagged ops
  let moved := union (minus ls (args.flatMap fun a => (t.node a).labels)) (ls.filter acts.contains)
  match ix, ops with
  | .keep, [c] => c
  | .cat, _ =>
    (match ops.eraseDups with
     | [{shape := .add v coef, ..}] =>
       if meets (t.live v) acts then keep (.add (union v ls) none) else keep (.add v coef)
     | _ =>
       (match ops.mapM (fun c => match c.shape with
           | .add v _ => some v
           | .zero => some []
           | _ => none) with
        | some vs => keep (.add (union vs.flatten acts) none)
        | none => Change.top))
  | .map fill zeroFill, [c] =>
    (match c.shape with
     | .add v coef =>
       if !meets (t.live v) acts && !fill then keep (.add (minus v acts) coef)
       else keep (.add (union (minus v acts) moved) none)
     | .mul v d =>
       if fill && !zeroFill then Change.top
       else keep (.mul (if meets (t.live v) acts then union (minus v acts) moved else minus v acts) d)
     | _ => Change.top)
  | _, _ => Change.top

/-- One node's change from the earlier nodes' (`cs`, by node index); `source`: the changed operand's nodes'. -/
def step (t : Term) (cs : Array Change) (k : Nat) (n : Node) (source : Nat → Option Change) : Change :=
  let get := fun (m : Nat) => cs.getD m Change.top
  let ops := n.args.map get
  match source k, n with
  | some c, _ => c
  | none, .input .. | none, .param _ | none, .zero _ | none, .const _ | none, .leaf _ => Change.none
  | none, .pass _ a => get a
  | none, .co "div" _ [x, y] =>
    (match selected t x y with
     | some s => get s
     | none => co t "div" [x, y] ops)
  | none, .co fn _ args => co t fn args ops
  | none, n =>
    if ops.all (·.shape == .zero) then flagged ops .zero else
    match n, ops with
    | .ein ls args, _ => ein t ls args ops
    | .red how ls over _, [c] => red t how ls over c
    | .sel _ along _ _, [c] =>
      (match c.shape with
       | .add v _ | .mul v _ =>
         if (t.live v).contains along then {flagged ops .zero with local_ := true} else flagged ops .zero
       | _ => {flagged ops .zero with local_ := true})
    | .move ls ix args acts, _ => move t ls ix args acts ops
    | _, _ => Change.top

/-- Every node's change, in order. -/
def propagate (t : Term) (source : Nat → Option Change) : Array Change :=
  (t.nodes.toList.zipIdx).foldl (fun cs (n, k) => cs.push (step t cs k n source)) #[]

/-- The kinds the output's change is (`e`: none at all; `P`, `F`, `K`, `S`), then `~` if premised and `l` if local;
    `-` for none. -/
def read (t : Term) (root : List Nat) (c : Change) : String :=
  let feats := root.filter (t.label ·).feature
  let keys := root.filter (t.label ·).key
  let kinds := match c.shape with
    | .zero => "e"
    | .add v _ =>
      let v := t.live v
      (if v.all feats.contains then "P" else "") ++ (if meets v feats then "" else "F") ++
        (if !keys.isEmpty && !meets v keys then "K" else "")
    | .mul v d => if d == 0 || meets (t.live v) feats then "" else "S"
    | .top => ""
  if kinds.isEmpty then "-" else kinds ++ (if c.premised then "~" else "") ++ (if c.local_ then "l" else "")

/-- The operand changes of one slot (`some i`: input `i`; `none`: the parameter) for one kind: any change, a shift the
    same at every position, one value per position, a shift constant along the keys, a per-position factor. The
    operand's own change is a known multiple only where one node reads it. `none` where an operand node has no key
    label to hold a shift along the keys. -/
def sources (t : Term) (slot : Option Nat) (kind : Nat) : Option (Nat → Option Change) := do
  let leaves := (t.nodes.toList.zipIdx).filter fun (n, _) => match n, slot with
    | .input i _, some j => i == j
    | .param _, none => true
    | _, _ => false
  let coef : Option Rat := if leaves.length == 1 then some 1 else none
  let changes ← leaves.mapM fun (n, k) => do
    let ls := n.labels
    let shape ← match kind with
      | 0 => some (Shape.add ls coef)
      | 1 => some (.add (ls.filter (t.label ·).feature) coef)
      | 2 => some (.add (ls.filter (!(t.label ·).feature)) coef)
      | 3 => if ls.any (t.label ·).key then some (.add (ls.filter (!(t.label ·).key)) coef) else none
      | _ => some (.mul (ls.filter (!(t.label ·).feature)) 1)
    pure (k, ({shape} : Change))
  pure fun k => (changes.find? (·.1 == k)).map (·.2)

/-- The output change's reading for one slot and kind (`sources`). -/
def entry (t : Term) (root : Nat) (slot : Option Nat) (kind : Nat) : String :=
  match sources t slot kind with
  | none => "-"
  | some source => read t (t.node root).labels ((propagate t source).getD root Change.top)

/-- Per slot (the inputs, then the parameter if any), per kind, its `entry`. -/
def decide (t : Term) (root inputs : Nat) (param : Bool) : List (List String) :=
  ((List.range inputs).map some ++ (if param then [none] else [])).map fun slot =>
    (List.range 5).map (entry t root slot)

end TensorEngine.Core.Invariance
