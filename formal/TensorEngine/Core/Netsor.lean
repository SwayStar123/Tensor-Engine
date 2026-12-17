/- A certificate's init forward and backward passes compiled at x* to a NETSOR⊤+ program (O34): square Gaussian
   matrices, Gaussian initial vectors, entrywise `Ops` maps, the μP readout as moments seeding the backward pass.
   Refuses the rest. Trusted op fields (the engine's translation of the graph, not proved): `law`, `square`, and, on the
   loss input, `lossLaw` (the objective's law name: `cross_entropy`, `value`, else `-`) and `lossDim` (its output
   width, 2 where undeclared: the engine reads an undeclared class count as more than one class). Only one loss input,
   with a law of proved continuity and a nonzero gradient at every readout (`provedLoss`), compiles.
   Proofs: `Proofs/Core/Netsor{Sound,Pivots}.lean`. -/
import TensorEngine.Core.CertData

namespace TensorEngine.Core.Netsor

open TensorEngine.Rules Cert

/-- The entrywise maps with a limit rule: each is `Ops`' forward map and VJP. -/
inductive Kernel
  | relu | tanh | silu
deriving BEq, DecidableEq, Repr

def Kernel.ofName : String → Option Kernel
  | "relu" => some .relu
  | "tanh" => some .tanh
  | "silu" => some .silu
  | _ => none

/-- A row's coordinate map over G-vars, initial vectors and base constants, through the catalogue's maps and VJPs;
    `seed` is the readout's backward Σ_r ℓ'_r(κy) u_r. -/
inductive Expr
  | g (j : Nat)
  | v (i : Nat)
  | c (p : Nat)
  | act (k : Kernel) (e : Expr)
  | vjp (k : Kernel) (dy x : Expr)
  | add (a b : Expr)
  | mul (a b : Expr)
  | seed
deriving BEq, DecidableEq, Repr

/-- g^k = (1/√n) W_mat x̃ (Wᵀ when `tr`), x̃ = κ_scale · input. -/
structure Instr where
  mat : Nat
  tr : Bool
  scale : Nat
  input : Expr
deriving BEq, Repr

/-- A width tensor's row: its name, whether it is a gradient, and its coordinate map. -/
structure Row where
  tensor : String
  backward : Bool
  expr : Expr
deriving BEq, Repr

structure Prog where
  mats : List String := []         -- each square matrix's parameter
  vecs : List String := []         -- each initial vector's parameter (the readout's rows follow them)
  vecOut : List (String × String) := []   -- each initial vector's parameter and the tensor its op writes
  params : List String := []       -- the base constants' parameters, by index
  instrs : List Instr := []
  forward : Nat := 0               -- the forward pass's instructions, ahead of the backward pass's
  readout : Expr := .seed          -- x̃ the readout reads
  scale : Nat := 0                 -- the readout's base constant
  rows : List Row := []
deriving BEq, Repr

abbrev Refusal := String

/-- A monomial's exponent along the certificate's axis; none if it grows along another key. -/
def along (c : Cert) (e : Exp) : Option Rat :=
  if e.all fun (k, _) => k == c.axis then some ((e.filter (·.1 == c.axis)).foldl (· + ·.2) 0) else none

/-- A size field's exponent along the axis. -/
def size (c : Cert) (g : GOp) (key : String) : Except Refusal Rat := do
  let e ← (Protocol.parseMono (Protocol.str g.fields key "_")).mapError fun _ => s!"{g.out}: no {key}"
  (along c e).elim (throw s!"{g.out}: {key} grows along another axis") pure

/-- The exponent at x* of op `g`'s factor (its multiplier). -/
def factor (c : Cert) (g : GOp) : Except Refusal Rat := match g.factor with
  | Option.none => pure 0
  | some (some e) => (along c e).elim (throw s!"{g.out}: its factor grows along another axis") pure
  | some Option.none => match varOf c "alpha" g.out with
    | some a => pure (c.lp.at a)
    | Option.none => throw s!"{g.out}: no multiplier variable"

/-- The exponent at x* of a parameter's init scale times its op's factor. -/
def gauge (c : Cert) (g : GOp) (p : String) : Except Refusal Rat := do
  let some s := varOf c "sigma" p | throw s!"{g.out}: {p} has no init scale (an undrawn init)"
  pure (c.lp.at s + (← factor c g))

/-- The compiler's state: the program so far and each width tensor's forward (and gradient) coordinate map. -/
structure State where
  prog : Prog := {}
  fw : List (String × Expr) := []
  bw : List (String × Expr) := []
  readout : Option (Nat × String) := none    -- the readout op and its input

abbrev M := StateT State (Except Refusal)

def const (p : String) : M Nat := do
  let s ← get
  match s.prog.params.idxOf? p with
  | some i => pure i
  | Option.none =>
    set { s with prog.params := s.prog.params ++ [p] }
    pure s.prog.params.length

def vec (p out : String) : M Nat := do
  let s ← get
  set { s with prog.vecs := s.prog.vecs ++ [p], prog.vecOut := s.prog.vecOut ++ [(p, out)] }
  pure s.prog.vecs.length

def mat (p : String) : M Nat := do
  let s ← get
  match s.prog.mats.idxOf? p with
  | some i => pure i
  | Option.none =>
    set { s with prog.mats := s.prog.mats ++ [p] }
    pure s.prog.mats.length

def instr (m : Nat) (tr : Bool) (scale : Nat) (input : Expr) : M Expr := do
  let s ← get
  set { s with prog.instrs := s.prog.instrs ++ [Instr.mk m tr scale input] }
  pure (.g s.prog.instrs.length)

def fwOf (t : String) : M Expr := do
  match (← get).fw.lookup t with
  | some e => pure e
  | Option.none => throw s!"{t} is not a compiled width tensor"

def setFw (t : String) (e : Expr) : M Unit := modify fun s => { s with fw := s.fw ++ [(t, e)] }

/-- Add `e` to `t`'s gradient (a tensor read by several ops sums their VJPs). -/
def addBw (t : String) (e : Expr) : M Unit := modify fun s =>
  match s.bw.lookup t with
  | some d => { s with bw := s.bw.map fun (u, x) => (u, if u == t then .add d e else x) }
  | Option.none => { s with bw := s.bw ++ [(t, e)] }

def single (g : GOp) : M String := match g.ins with
  | [t] => pure t
  | _ => throw s!"{g.out}: not one input"

def param (g : GOp) : M String := g.param.elim (throw s!"{g.out}: no parameter") pure

/-- An activation op: its row is the catalogue map of its input's. -/
def forwardAct (g : GOp) : M Unit := do
  let some k := Kernel.ofName (Protocol.str g.fields "fn" "") |
    throw s!"{g.out}: activation {Protocol.str g.fields "fn" ""} outside the catalogue"
  setFw g.out (.act k (← fwOf (← single g)))

/-- A bias op (parameter `p`, input `t`, fan-out exponent `fout`): identity if its law is zero, drawn if Gaussian. -/
def forwardBias (c : Cert) (g : GOp) (p t : String) (fout : Rat) : M Unit := do
  let law := Protocol.str g.fields "law" "-"
  if (← get).readout.any fun (r, _) => (c.ops[r]?).any (·.out == t) then
    -- the readout's bias: ℓ' is any continuous function of the shifted readout, none of a random shift
    if law != "zero" then throw s!"{g.out}: a drawn readout bias"
    return
  if law == "zero" then return ← setFw g.out (← fwOf t)
  if law != "gaussian" then throw s!"{g.out}: {p}'s init law {law} is outside the program"
  if fout != 1 || (← gauge c g p) != 0 then throw s!"{g.out}: a bias off the O(1) gauge"
  setFw g.out (.add (← fwOf t) (.mul (.c (← const p)) (.v (← vec p g.out))))

/-- An input layer: a selected column of the parameter. -/
def forwardInput (c : Cert) (g : GOp) (p : String) : M Unit := do
  if !Lookup.selects (produced c) g.ins g.encs then throw s!"{g.out}: a dense fixed fan-in input"
  if (← gauge c g p) != 0 then throw s!"{g.out}: an input layer off the O(1) gauge"
  setFw g.out (.mul (.c (← const p)) (.v (← vec p g.out)))

/-- A square matrix (`square` = 1: its fan-in and fan-out are one width): a G-var of the program. -/
def forwardSquare (c : Cert) (g : GOp) (p t : String) : M Unit := do
  if Protocol.str g.fields "square" "0" != "1" then throw s!"{g.out}: {p} is not square"
  if (← gauge c g p) != -1/2 then throw s!"{g.out}: a square matrix off the 1/√n gauge"
  setFw g.out (← instr (← mat p) false (← const p) (← fwOf t))

/-- The readout (op `j`): the program's readout moments. -/
def forwardReadout (c : Cert) (j : Nat) (g : GOp) (p t : String) : M Unit := do
  if (← gauge c g p) != -1 then throw s!"{g.out}: a readout off the μP gauge (its value is not a moment)"
  if (← get).readout.isSome then throw s!"{g.out}: a second readout"
  let x ← fwOf t
  let k ← const p
  modify fun s => { s with readout := some (j, t), prog.readout := x, prog.scale := k }

/-- A selected kind's op whose program is not that kind's summary is outside the catalogue: the catalogue reads the
    kind name, the checker's rules read the program (`GOp.rules`). -/
def agrees (g : GOp) (kind : String) : M Unit :=
  unless (g.program.bind fun (p, _, _) => (Select.select p).toOption.map (·.key)) == some kind do
    throw s!"{g.out}: its program is not {kind}'s summary"

/-- One op of the forward pass. -/
def forward (c : Cert) (j : Nat) (g : GOp) : M Unit := do
  let kind := Protocol.str g.fields "kind" ""
  if kind == "act" || kind == "bias" then agrees g kind
  if g.stream.isSome || g.mapped || g.split || g.unit then throw s!"{g.out}: a stream, mapped, split or unit op"
  if g.sends.any (!·) then throw s!"{g.out}: a stopped gradient"
  if kind == "act" then forwardAct g
  else if kind == "linear" || kind == "bias" then
    let p ← param g
    if Protocol.str g.fields "transpose" "0" != "0" then throw s!"{g.out}: a transposed (tied) use"
    let fin ← size c g "pin"
    let fout ← size c g "pout"
    if kind == "linear" && Protocol.str g.fields "law" "-" != "gaussian" then
      throw s!"{g.out}: {p}'s init law {Protocol.str g.fields "law" "-"} is outside the program"
    let t ← single g
    if kind == "bias" then return ← forwardBias c g p t fout
    if fin == 0 && fout == 1 then forwardInput c g p
    else if fin == 1 && fout == 1 then forwardSquare c g p t
    else if fin == 1 && fout == 0 then forwardReadout c j g p t
    else throw s!"{g.out}: fan-in n^{fin}, fan-out n^{fout}: not square, an input layer or a readout"
  else throw s!"{g.out}: kind {kind} outside the program catalogue"

/-- An activation's backward: its gradient `d` through the input's row. -/
def backwardAct (g : GOp) (d : Expr) : M Unit := do
  let t ← single g
  let some k := Kernel.ofName (Protocol.str g.fields "fn" "") | throw s!"{g.out}: not in the catalogue"
  addBw t (.vjp k d (← fwOf t))

/-- A matrix op's backward: the transposed instruction, if its input is a width tensor. -/
def backwardLinear (c : Cert) (g : GOp) (d : Expr) : M Unit := do
  let p ← param g
  if (← size c g "pin") == 1 then
    addBw (← single g) (← instr (← mat p) true (← const p) d)

/-- One op of the backward pass, its output's gradient complete (the ops in reverse). -/
def backward (c : Cert) (g : GOp) : M Unit := do
  let some d := (← get).bw.lookup g.out | return
  let kind := Protocol.str g.fields "kind" ""
  if kind == "act" || kind == "bias" then agrees g kind
  if kind == "act" then backwardAct g d
  else if kind == "bias" then addBw (← single g) d
  else backwardLinear c g d

/-- The forward pass over the ops. -/
def forwardPass (c : Cert) : M Unit := do
  for (g, j) in c.ops.zipIdx do forward c j g

/-- The backward pass: the readout's seed into `input`, the ops before the readout `r` in reverse, the rows. -/
def backwardPass (c : Cert) (r : Nat) (input : String) : M Unit := do
  modify fun s => { s with prog.forward := s.prog.instrs.length }
  let k := (← get).prog.scale
  addBw input (.mul (.c k) .seed)
  for g in (c.ops.take r).reverse do backward c g
  let s ← get
  let rows := s.fw.map (fun (t, e) => Row.mk t false e) ++ s.bw.map fun (t, e) => Row.mk t true e
  set { s with prog.rows := rows }

/-- The loss laws with proved continuity and a nonzero gradient at every readout: cross-entropy over at least two
    outputs (the gradient `softmax - e_y`), a traced value (one). -/
def provedLoss : String → Nat → Bool
  | "cross_entropy", d => decide (2 ≤ d)
  | "value", d => decide (0 < d)
  | _, _ => false

/-- The law and width of `c`'s one loss input, when it is a proved law. -/
def lossLaw (c : Cert) : Except Refusal (String × Nat) :=
  match c.ops.filter (·.loss) with
  | [g] =>
    let law := Protocol.str g.fields "lossLaw" "-"
    let d := (Protocol.str g.fields "lossDim" "0").toNat?.getD 0
    if provedLoss law d then .ok (law, d)
    else .error s!"{g.out}: loss law {law} over {d} outputs has no proved continuity and nonzero gradient at zero"
  | [] => .error "no loss"
  | _ => .error "several loss inputs"

/-- An activation op carries a factor (`forwardAct` reads none). -/
def scaledAct (c : Cert) : Bool := c.ops.any fun g => Protocol.str g.fields "kind" "" == "act" && g.factor.isSome

/-- A parameter is read by two ops (`gaugeForm` reads only its first op's gauge; refused, an initial vector is fresh:
    `InvF.fresh`). -/
def sharedParam (c : Cert) : Bool := !decide (c.ops.filterMap (·.param)).Nodup

/-- The program of `c`'s init forward and backward passes at its point, or why it is outside the class. -/
def compile (c : Cert) : Except Refusal Prog := do
  if !c.streams.isEmpty then throw "a repeated block (stream)"
  if !decide (c.ops.map (·.out)).Nodup then throw "two ops with one output"
  if scaledAct c then throw "an activation with a factor"
  if sharedParam c then throw "a parameter read by two ops"
  let _ ← lossLaw c
  let ((), s) ← (go c).run {}
  pure s.prog
where
  go (c : Cert) : M Unit := do
    forwardPass c
    let some (r, input) := (← get).readout | throw "no readout"
    let losses := (c.ops.zipIdx.filter (·.1.loss)).map (·.2)
    if !losses.all fun l => l == r || (c.ops[l]?).any (·.ins == [((c.ops[r]?).map (·.out)).getD ""]) then
      throw "a loss input other than the readout or its bias"
    backwardPass c r input

/-- `e` reads no VJP. -/
def Expr.vjpFree : Expr → Bool
  | .vjp .. => false
  | .act _ e => e.vjpFree
  | .add a b | .mul a b => a.vjpFree && b.vjpFree
  | _ => true

/-- The leaf terms of a sum of G-vars below `b` and columns `c q * v i` (`q < np`, `i < nv`); none for anything else. -/
def Expr.leaves (np nv b : Nat) : Expr → Option (List Expr)
  | .g j => if j < b then some [.g j] else none
  | .mul (.c q) (.v i) => if q < np && i < nv then some [.mul (.c q) (.v i)] else none
  | .add x y => match x.leaves np nv b, y.leaves np nv b with
    | some l, some m => some (l ++ m)
    | _, _ => none
  | _ => none

/-- A leaf's identity: which G-var or which column. -/
def Expr.key : Expr → Bool × Nat
  | .g j => (false, j)
  | .mul _ (.v i) => (true, i)
  | _ => (false, 0)

/-- `e` is a sum of pairwise distinct leaves (`Expr.leaves`): nondegenerate Gaussian for nonzero base constants. -/
def Expr.gauss (np nv b : Nat) (e : Expr) : Bool :=
  match e.leaves np nv b with
  | some l => decide (l.map Expr.key).Nodup
  | none => false

/-- A Gaussian pre-activation, through at most one map. -/
def Expr.pre (np nv b : Nat) : Expr → Bool
  | .act _ e => e.gauss np nv b
  | e => e.gauss np nv b

/-- Every relu VJP in `e` reads a Gaussian pre-activation (`Expr.gauss`). -/
def Expr.kinkFree (np nv b : Nat) : Expr → Bool
  | .act _ e => e.kinkFree np nv b
  | .vjp k dy x =>
    dy.kinkFree np nv b && x.kinkFree np nv b && (match k with | .relu => x.gauss np nv b | _ => true)
  | .add x y | .mul x y => x.kinkFree np nv b && y.kinkFree np nv b
  | _ => true

/-- Every matrix is used at most once forward and at most once backward, the forward use first; its index is one of
`mats`, and `forward ≤ instrs.length`. -/
def Prog.unshared (p : Prog) : Bool :=
  decide (p.forward ≤ p.instrs.length) && p.instrs.all (fun i => decide (i.mat < p.mats.length)) &&
  (List.finRange p.instrs.length).all fun i => (List.finRange p.instrs.length).all fun j =>
    decide (i.val < j.val → p.instrs[i].mat = p.instrs[j].mat → i.val < p.forward ∧ p.forward ≤ j.val)

/-- Every forward instruction has a `scale` below `params.length` and reads a Gaussian pre-activation, through at most
one map. -/
def Prog.gaussFwd (p : Prog) : Bool :=
  (List.finRange p.instrs.length).all fun i =>
    decide (p.forward ≤ i.val) ||
      (decide (p.instrs[i].scale < p.params.length) && p.instrs[i].input.pre p.params.length p.vecs.length i)

/-- Includes `gaussFwd`; the readout reads no VJP, and every relu VJP reads a Gaussian pre-activation (a forward
    G-var or an initial-vector column, or a distinct-leaf sum of them). -/
def Prog.kinkFree (p : Prog) : Bool :=
  p.gaussFwd && p.readout.vjpFree &&
  (List.finRange p.instrs.length).all
    (fun i => p.instrs[i].input.kinkFree p.params.length p.vecs.length (min i p.forward)) &&
  p.rows.all fun r => r.expr.kinkFree p.params.length p.vecs.length p.forward

end TensorEngine.Core.Netsor
