/- A local backward-rule invariant: coefficients of the output gradient, the
   parameter's init scale and the multiplier. Sizes along the axis contribute
   no unknowns. Read only the active branches of the generated rules. -/
import TensorEngine.Core.NetsorTermCompile

namespace TensorEngine.Core.Netsor

open TensorEngine.Rules Cert

namespace Transfer

structure Move where
  grad : Rat := 0
  sigma : Rat := 0
  factor : Rat := 0
deriving DecidableEq

def pass : Move := {grad := 1}
def layer : Move := ⟨1,1,1⟩

def Move.add (a : Move) (k : Rat) (b : Move) : Move :=
  ⟨a.grad + k*b.grad, a.sigma + k*b.sigma, a.factor + k*b.factor⟩

/-- Only fields required for choosing branches. A present scale means a
    parameter with a sigma variable, never a grown part at init. -/
structure Info where
  fn : String
  tr : Bool
  sigma : Bool
  factor : Bool

def condition (i : Info) : Cond → Option Bool
  | .flag .transpose => some i.tr
  | .absent (.var .sigma) => if i.sigma then some false else none
  | .absent (.var .grown) => if i.sigma then some true else none
  | .not c => (!·) <$> condition i c
  | .and c d => (condition i c).bind fun b => if b then condition i d else some false
  | _ => none

def atom (i : Info) : Rules.Expr → Option Move
  | .var .grad => some pass
  | .var .sigma => if i.sigma then some {sigma := 1} else none
  | .var .factor => if i.factor then some {factor := 1} else none
  | .var .paramFanIn | .var .paramFanOut => some {}
  | .ite c a b => (condition i c).bind fun h => if h then atom i a else atom i b
  | _ => none

def arguments (i : Info) : Args → Option (List (String × Move))
  | .nil => some []
  | .cons n e rest => do return (n, ← atom i e) :: (← arguments i rest)

def term (args : List (String × Move)) : Move → List (String × Rat) → Option Move
  | m, [] => some m
  | m, (n,k) :: l => do
    let a ← args.lookup n
    term args (m.add k a) l

mutual
def action (i : Info) : Rules.Expr → Option (List Move)
  | .none => some []
  | .var .grad => some [pass]
  | .claim c args false => do
    let [ts] := c.terms | none
    return [← term (← arguments i args) {} ts]
  | .cat a b => do return (← action i a) ++ (← action i b)
  | .ite c a b => (condition i c).bind fun h => if h then action i a else action i b
  | .case (.var .fn) cs => branch i cs
  | _ => none

def branch (i : Info) : Cases → Option (List Move)
  | .nil => none
  | .cons values e rest => if values.contains i.fn then action i e else branch i rest
end

/-- Resolve all ports together. Two live slots, even for one tensor, are
    two contributions and cannot pass this check. -/
def ports (i : Info) : List String → List Rules.Expr → Option (List (String × Move))
  | [], [] => some []
  | x :: xs, e :: es => do
    let ms ← action i e
    return (ms.map (x, ·)) ++ (← ports i xs es)
  | _, _ => none

end Transfer
open Transfer

/-- Only the field projection of the backward call is needed, not its attainment metadata. -/
def tieFields (c : Cert) (varAt : String → String → Option Nat) (makes : String → Bool)
    (g : GOp) : Option Protocol.Fields := do
  let factor ← match g.factor with
    | none => some "_"
    | some (some e) => some e.toStr
    | some none => (varAt "alpha" g.out).map fun i => s!"${i}:1"
  let entries := (Protocol.str c.assume "aas" "-").splitOn "|"
  let own := entries.findSome? fun e => match e.splitOn ">" with
    | [n, v] => if n == Protocol.str g.fields "oname" then some v else none
    | _ => none
  let aa ← c.assume.lookup "aa"
  return ("selects", if Lookup.selects makes g.ins g.encs then "1" else "0") ::
    g.fields ++ c.assume.filter (·.1 != "aa") ++ [("channel","shared"), ("factor",factor), ("aa",own.getD aa)]

def opInfoAt (c : Cert) (varAt : String → String → Option Nat) (makes : String → Bool)
    (g : GOp) : Option OpInfo := do
  let f ← tieFields c varAt makes g
  let op ← (Protocol.opInfo f).toOption
  let _ ← (Protocol.context f).toOption
  guard (op.paramFanIn.all (·.1 == c.axis) && op.paramFanOut.all (·.1 == c.axis))
  guard (g.factor.join.all fun e => e.all (·.1 == c.axis))
  return op

def transfer (c : Cert) (varAt : String → String → Option Nat) (makes : String → Bool)
    (g : GOp) : Option (String × Move) := do
  let op ← opInfoAt c varAt makes g
  let rs ← Gen.backwardRules op.kind
  let .inputs es := rs.backward | none
  let i := Info.mk op.fn op.transpose (g.param.bind (varAt "sigma")).isSome g.factor.isSome
  let [edge] ← ports i g.ins es | none
  guard (decide (edge.2 ≠ layer) || i.sigma && i.factor)
  return edge

/-- Passes preserve the row or apply a VJP; a gauge increment must identify
    the scaled seed or a transposed instruction on the same base constant. -/
def matchesMove (sc : Nat) (owns : String → Nat → Bool) (mat : Nat → Option String)
    (ins : Nat → Option Instr) (g : GOp) (m : Move) (d dx : Option Expr) : Bool :=
  if m = pass then
    decide (d = dx) || match d with
      | some (.vjp _ dy _) => decide (some dy = dx)
      | _ => false
  else decide (m = layer) && g.param.any fun q =>
    match d, dx with
    | some d, none => owns q sc && decide (d = .mul (.c sc) .seed)
    | some (.g j), some e => (ins j).any fun i =>
      i.tr && !i.mom && owns q i.scale && mat i.mat == some q && decide (i.input = e)
    | _, _ => false

def Row.matches (name : String) (bw : Bool) (r : Row) : Bool := r.tensor == name && r.backward == bw

@[macro_inline] def Prog.findRow (p : Prog) : String → Bool → Option Row :=
  let n := p.rows.length
  let a := buckets Row.tensor n p.rows
  fun name bw => (a[bucket n name]?.getD []).find? (fun r => Row.matches name bw r)

def varIndex (c : Cert) : Prepared (String → String → Option Nat) :=
  let m := c.vars.size
  let vars := buckets (fun v : (String × String) × Nat => v.1.2) m c.vars.toList.zipIdx
  ⟨fun k t => ((vars[bucket m t]?.getD []).find? fun v => v.1.1 == k && v.1.2 == t).map Prod.snd⟩

/-- Extend only at the frontier. A failed edge leaves the checked suffix intact. -/
def tieStep (edge : GOp → Option (String × Move)) (check : GOp → Move → Option Expr → Option Expr → Bool)
    (row : String → Option Expr) (g : GOp) (ts : List String) : List String :=
  if ts.head? == some g.out then
    match edge g with
    | some (t,m) => if check g m (row t) (row g.out) then t :: ts else ts
    | none => ts
  else ts

/-- All tensors reached by matched rules from the unique loss, in one reverse pass. -/
def Prog.tie (p : Prog) (c : Cert) : List String :=
  let rows := p.findRow
  let vars := varIndex c
  let makes := members (c.ops.map (·.out))
  let owns := paramIndex p.params
  let mats := p.mats.toArray
  let ins := p.instrs.toArray
  let check := matchesMove p.scale owns (mats[·]?) (ins[·]?)
  if c.axis.toList.head? == some '$' then [] else
    match c.ops.find? (·.loss) with
    | none => []
    | some loss => if (rows loss.out true).isSome then [] else
      c.ops.foldr (tieStep (transfer c vars.read makes) check (fun t => (rows t true).map Row.expr)) [loss.out]

end TensorEngine.Core.Netsor
