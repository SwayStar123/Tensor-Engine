/- A local backward-rule invariant: coefficients of the output gradient, the
   parameter's init scale and the multiplier. Sizes along the axis contribute
   no unknowns. Read only the active branches of the generated rules. -/
import TensorEngine.Core.NetsorTermCompile
import TensorEngine.Core.NetsorTieContext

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

/-- For the fixed shared backward call we need only the fields of `fieldsOf`,
    not the `Own` attainment metadata (rank, overlap, coherence etc.). Keep
    the portions before and after the shared assumptions separate for lookup. -/
def tieParts (c : Cert) (varAt : String → String → Option Nat) (makes : String → Bool)
    (global : Option String) (own : String → Option String) (g : GOp) :
    Option (Protocol.Fields × Protocol.Fields) := do
  let factor ← match g.factor with
    | none => some "_"
    | some (some e) => some e.toStr
    | some none => (varAt "alpha" g.out).map fun i => s!"${i}:1"
  let aa ← global
  let alignment := (own (Protocol.str g.fields "oname")).getD aa
  return (("selects", if Lookup.selects makes g.ins g.encs then "1" else "0") ::
    ((c.readShare g).map fun e => ("read_share", e.toStr)).toList ++ g.fields,
    [("channel","shared"), ("factor",factor), ("aa",alignment)])

/-- Field projection of the fixed call; the omitted `Own` record is not a rule input. -/
def tieFields (c : Cert) (varAt : String → String → Option Nat) (makes : String → Bool)
    (g : GOp) : Option Protocol.Fields := do
  let own := TieContext.first ((Protocol.str c.assume "aas" "-").splitOn "|")
  let (early, late) ← tieParts c varAt makes (c.assume.lookup "aa") own g
  return early ++ c.assume.filter (·.1 != "aa") ++ late

def opInfoAt (c : Cert) (varAt : String → String → Option Nat) (makes : String → Bool)
    (g : GOp) : Option OpInfo := do
  let f ← tieFields c varAt makes g
  let op ← (Protocol.opInfo f).toOption
  let _ ← (Protocol.context f).toOption
  guard (op.paramFanIn.all (·.1 == c.axis) && op.paramFanOut.all (·.1 == c.axis))
  guard (g.factor.join.all fun e => e.all (·.1 == c.axis))
  return op

/-- Prepare one first-match alignment index and one column of context
    verdicts. The op's own fields still take precedence over the column. -/
def preparedInfo (c : Cert) (varAt : String → String → Option Nat) (makes : String → Bool) :
    Prepared (GOp → Option OpInfo) :=
  let global := c.assume.lookup "aa"
  let own := TieContext.alignments ((Protocol.str c.assume "aas" "-").splitOn "|")
  let base := c.assume.filter (·.1 != "aa")
  let defaults := TieContext.prepare base
  ⟨fun g => do
    let (early, late) ← tieParts c varAt makes global own.read g
    let op ← (Protocol.opInfo (early ++ base ++ late)).toOption
    guard (TieContext.valid defaults early late)
    guard (op.paramFanIn.all (·.1 == c.axis) && op.paramFanOut.all (·.1 == c.axis))
    guard (g.factor.join.all fun e => e.all (·.1 == c.axis))
    return op⟩

theorem preparedInfo_eq (c : Cert) (varAt : String → String → Option Nat) (makes : String → Bool) :
    (preparedInfo c varAt makes).read = opInfoAt c varAt makes := by
  funext g
  simp only [preparedInfo, opInfoAt, tieFields, TieContext.alignments_eq, TieContext.valid_eq]
  cases tieParts c _ _ _ _ g with
  | none => rfl
  | some parts =>
    obtain ⟨early,late⟩ := parts
    simp only [bind, Option.bind, pure]
    cases (Protocol.opInfo _).toOption with
    | none => rfl
    | some op =>
      dsimp only
      cases Protocol.context _ <;> rfl

def transferFrom (varAt : String → String → Option Nat) (g : GOp) (input : Option OpInfo) :
    Option (String × Move) := do
  let op ← input
  -- a broadcast input's gradient is summed over its copies after the rule set (`Rules.pullback`)
  guard (op.broadcastCopies.isEmpty && !op.broadcastUnbound)
  let rs ← Gen.backwardRules op.kind
  let .inputs es := rs.backward | none
  let i := Info.mk op.fn op.transpose (g.param.bind (varAt "sigma")).isSome g.factor.isSome
  let [edge] ← ports i g.ins es | none
  guard (decide (edge.2 ≠ layer) || i.sigma && i.factor)
  return edge

def transfer (c : Cert) (varAt : String → String → Option Nat) (makes : String → Bool)
    (g : GOp) : Option (String × Move) :=
  transferFrom varAt g (opInfoAt c varAt makes g)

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

namespace MoveScan

/-- Only equality results escape the sweep, never a choice of codes. -/
abbrev Table := Quot (fun _ _ : Dag.Names => True)

instance : Subsingleton Table where
  allEq a b := Quot.inductionOn a fun _ => Quot.inductionOn b fun _ => Quot.sound (show True from trivial)

def empty : Table := Quot.mk _ Dag.Names.empty

def compare (s : Table) (x y : Expr) : Decidable (x = y) × Table :=
  Quot.liftOn s (fun names =>
    Dag.compareNodes x y names fun d t => (d, Quot.mk _ t)) (fun _ _ _ => Subsingleton.elim _ _)

def equal (s : Table) : Option Expr → Option Expr → Bool × Table
  | none, none => (true, s)
  | some x, some y =>
    let r := compare s x y
    (@decide (x = y) r.1, r.2)
  | _, _ => (false, s)

theorem equal_eq (s : Table) (x y : Option Expr) :
    (equal s x y).1 = decide (x = y) := by
  cases x <;> cases y <;> simp [equal]

/-- The direct comparison and the VJP comparison share codes, as do
    subsequent comparisons with the inputs of transpose instructions. -/
def check (sc : Nat) (owns : String → Nat → Bool) (mat : Nat → Option String)
    (ins : Nat → Option Instr) (g : GOp) (m : Move) (d dx : Option Expr) (s : Table) : Bool × Table :=
  if m = pass then
    let r := equal s d dx
    if r.1 then r else match d with
      | some (.vjp _ dy _) => equal r.2 (some dy) dx
      | _ => r
  else if m = layer then
    match g.param, d, dx with
    | some q, some d, none =>
      if owns q sc then equal s (some d) (some (.mul (.c sc) .seed)) else (false, s)
    | some q, some (.g j), some e =>
      match ins j with
      | some i => if i.tr && !i.mom && owns q i.scale && mat i.mat == some q then
                    equal s (some i.input) (some e)
                  else (false, s)
      | none => (false, s)
    | _, _, _ => (false, s)
  else (false, s)

theorem check_eq (sc : Nat) (owns : String → Nat → Bool) (mat : Nat → Option String)
    (ins : Nat → Option Instr) (g : GOp) (m : Move) (d dx : Option Expr) (s : Table) :
    (check sc owns mat ins g m d dx s).1 = matchesMove sc owns mat ins g m d dx := by
  simp only [check, matchesMove, equal_eq]
  split
  · split
    · simp [*, equal_eq]
    · split <;> simp [*, equal_eq]
  · split
    · rename_i hl
      rw [decide_eq_true hl, Bool.true_and]
      cases g.param with
      | none => rfl
      | some q =>
        rcases d with _ | d
        · rfl
        cases dx with
        | none =>
          simp only [Option.any_some]
          split <;> simp [*, equal_eq]
        | some x =>
          cases d <;> try rfl
          rename_i j
          simp only [Option.any_some]
          cases ins j with
          | none => rfl
          | some i =>
            simp only [Option.any_some]
            split <;> simp [*, equal_eq]
    · simp [*]

end MoveScan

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

namespace MoveScan

def step (edge : GOp → Option (String × Move))
    (test : GOp → Move → Option Expr → Option Expr → Table → Bool × Table)
    (row : String → Option Expr) (g : GOp) (a : List String × Table) : List String × Table :=
  if a.1.head? == some g.out then
    match edge g with
    | some (t,m) =>
      let (ok,s) := test g m (row t) (row g.out) a.2
      (if ok then t :: a.1 else a.1, s)
    | none => a
  else a

theorem sweep_eq (sc : Nat) (owns : String → Nat → Bool) (mat : Nat → Option String)
    (ins : Nat → Option Instr) (edge : GOp → Option (String × Move)) (row : String → Option Expr)
    (ts : List String) (ops : List GOp) :
    (ops.foldr (step edge (check sc owns mat ins) row) (ts, empty)).1 =
      ops.foldr (tieStep edge (matchesMove sc owns mat ins) row) ts := by
  induction ops with
  | nil => rfl
  | cons g ops ih =>
    simp only [List.foldr_cons, step, tieStep, ih]
    split
    · split
      · simp only [check_eq]
      · exact ih
    · exact ih

end MoveScan

def Prog.tieIndexed (p : Prog) (c : Cert) : List String :=
  let rows := p.findRow
  let vars := varIndex c
  let makes := members (c.ops.map (·.out))
  let owns := paramIndex p.params
  let mats := p.mats.toArray
  let ins := p.instrs.toArray
  let test := MoveScan.check p.scale owns (mats[·]?) (ins[·]?)
  if c.axis.toList.head? == some '$' then [] else
    match c.ops.find? (·.loss) with
    | none => []
    | some loss => if (rows loss.out true).isSome then [] else
      let info := preparedInfo c vars.read makes
      let edge := fun g => transferFrom vars.read g (info.read g)
      (c.ops.foldr (MoveScan.step edge test (fun t => (rows t true).map Row.expr)) ([loss.out], MoveScan.empty)).1

@[csimp] theorem Prog.tie_eq_indexed : Prog.tie = Prog.tieIndexed := by
  funext p c
  simp only [tie, tieIndexed, MoveScan.sweep_eq, preparedInfo_eq]
  rfl

end TensorEngine.Core.Netsor
