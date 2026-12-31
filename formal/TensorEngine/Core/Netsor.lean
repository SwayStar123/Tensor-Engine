/- The NETSOR⊤+ program a certificate's init forward and backward passes compile to at x* (O34): square Gaussian
   matrices, Gaussian initial vectors, entrywise `Ops` maps, moments, the μP readout as moments seeding the backward
   pass. The compiler is `Core/NetsorTermCompile.lean`'s `compile`; here the program, the size and gauge reads, the
   loss law and the class checks the master theorem reads. Only one loss input, with a law of proved continuity and a
   nonzero gradient at every readout (`provedLoss`), compiles. -/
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

/-- A coordinatewise map of a non-negative row or moment: `rsqrt ε` is `x ↦ 1 / √(max x 0 + ε)`, for `ε > 0` (bounded and continuous). -/
inductive ScalarMap
  | rsqrt (ε : Rat) (pos : 0 < ε)
deriving BEq, DecidableEq, Repr

/-- A row's coordinate map over G-vars, initial vectors and base constants, through the catalogue's maps and VJPs;
    `seed` is the readout's backward Σ_r ℓ'_r(κy) u_r. `mom b` is moment instruction `b`'s value, `lit` a fixed constant. -/
inductive Expr
  | g (j : Nat)
  | v (i : Nat)
  | c (p : Nat)
  | act (k : Kernel) (e : Expr)
  | vjp (k : Kernel) (dy x : Expr)
  | add (a b : Expr)
  | mul (a b : Expr)
  | seed
  | lit (q : Rat)
  | mom (b : Nat)
  | map (f : ScalarMap) (e : Expr)
deriving BEq, DecidableEq, Repr

/-- g^k = (1/√n) W_mat x̃ (Wᵀ when `tr`), x̃ = κ_scale · input; a moment instruction (`mom`) is (1/n) Σ_i input_i. -/
structure Instr where
  mat : Nat
  tr : Bool
  scale : Nat
  input : Expr
  mom : Bool := false
deriving BEq, DecidableEq, Repr

/-- The moment instruction of `e`. -/
def Instr.moment (e : Expr) : Instr := { mat := 0, tr := false, scale := 0, input := e, mom := true }

/-- A width tensor's row: its name, whether it is a gradient, and its coordinate map. -/
structure Row where
  tensor : String
  backward : Bool
  expr : Expr
deriving BEq, DecidableEq, Repr

structure Prog where
  mats : List String := []         -- each square matrix's parameter
  vecs : List String := []         -- each initial vector's parameter (the readout's rows follow them)
  zvecs : List String := []        -- the initial vectors that start at zero (a zero-law parameter), by parameter
  rbias : Option String := none    -- the zero-start bias the loss adds to the readout, by parameter
  vecOut : List (String × String) := []   -- each initial vector's parameter and the tensor its op writes
  params : List String := []       -- the base constants' parameters, by index
  instrs : List Instr := []
  forward : Nat := 0               -- the forward pass's instructions, ahead of the backward pass's
  readout : Expr := .seed          -- x̃ the readout reads
  scale : Nat := 0                 -- the readout's base constant
  rows : List Row := []
deriving BEq, Repr

abbrev Refusal := String

/-- Initial vector `i` starts at zero: its init row is the constant 0, not a draw. -/
def Prog.zeroVec (p : Prog) (i : Nat) : Bool := (p.vecs[i]?).any p.zvecs.contains

/-- `e` is a column of an initial vector `z` marks. -/
def Expr.zcol (z : Nat → Bool) : Expr → Bool
  | .mul (.c _) (.v i) => z i
  | _ => false

/-- `e` at init, where the initial vectors `z` marks are zero. A zero column is dropped from a sum (a sum of leaves
    stays one) and read as `.lit 0` elsewhere. -/
def Expr.init (z : Nat → Bool) : Expr → Expr
  | .add a b => if b.zcol z then a.init z else if a.zcol z then b.init z else .add (a.init z) (b.init z)
  | .act k e => .act k (e.init z)
  | .vjp k dy x => .vjp k (dy.init z) (x.init z)
  | .mul a b => let m := Expr.mul (a.init z) (b.init z)
    if m.zcol z then .lit 0 else m
  | .map f e => .map f (e.init z)
  | e => e

/-- The program at init: every instruction input, row and the readout read through `Expr.init`, so no vector starts
    at zero. The init deciders (`gaussFwd`, `kinkFree`, `bwdOk`, `Prog.marked`, `Prog.logitAtoms`) read this view. -/
def Prog.atInit (p : Prog) : Prog :=
  { p with zvecs := [], instrs := p.instrs.map fun i => { i with input := i.input.init p.zeroVec },
           rows := p.rows.map fun r => { r with expr := r.expr.init p.zeroVec }, readout := p.readout.init p.zeroVec }

/-- A monomial's exponent along the certificate's axis; none if it grows along another key. -/
def along (c : Cert) (e : Exp) : Option Rat :=
  if e.all fun (k, _) => k == c.axis then some ((e.filter (·.1 == c.axis)).foldl (· + ·.2) 0) else none

/-- A size is constant along the axis. -/
def still (c : Cert) (e : Exp) : Bool := along c e == some 0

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

/-- The loss laws with proved continuity and a nonzero gradient at every readout: cross-entropy over at least two
    outputs (the gradient `softmax - e_y`), a traced value (one). -/
def provedLoss : String → Nat → Bool
  | "cross_entropy", d => decide (2 ≤ d)
  | "value", d => decide (0 < d)
  | _, _ => false

/-- The law and width of `c`'s one loss input, when it is a proved law: its trusted fields `lossLaw` (the objective's
    law name: `cross_entropy`, `value`, else `-`) and `lossDim` (its classes per row, the visible keys of a key-reading
    cross-entropy; 2 where undeclared: the engine reads an undeclared class count as more than one class). -/
def lossLaw (c : Cert) : Except Refusal (String × Nat) :=
  match c.ops.filter (·.loss) with
  | [g] =>
    let law := Protocol.str g.fields "lossLaw" "-"
    let d := (Protocol.str g.fields "lossDim" "0").toNat?.getD 0
    if provedLoss law d then .ok (law, d)
    else .error s!"{g.out}: loss law {law} over {d} outputs has no proved continuity and nonzero gradient at zero"
  | [] => .error "no loss"
  | _ => .error "several loss inputs"

/-- A parameter is read by two ops (refused: `gaugeForm` reads only its first op's gauge). -/
def sharedParam (c : Cert) : Bool := !decide (c.ops.filterMap (·.param)).Nodup

/-- `e` reads no VJP. -/
def Expr.vjpFree : Expr → Bool
  | .vjp .. => false
  | .act _ e | .map _ e => e.vjpFree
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

/-- Every relu VJP in `e` passes `ok` at its pre-activation. -/
def Expr.reluAll (ok : Expr → Bool) : Expr → Bool
  | .act _ e | .map _ e => e.reluAll ok
  | .vjp k dy x => dy.reluAll ok && x.reluAll ok && (match k with | .relu => ok x | _ => true)
  | .add x y | .mul x y => x.reluAll ok && y.reluAll ok
  | _ => true

/-- Every relu VJP in `e` reads a Gaussian pre-activation (`Expr.gauss`). -/
def Expr.kinkFree (np nv b : Nat) : Expr → Bool := Expr.reluAll (Expr.gauss np nv b)

/-- `e` uses none of the norm-only forms (`lit`, `mom`, `map`). -/
def Expr.plain : Expr → Bool
  | .act _ e => e.plain
  | .vjp _ d x | .add d x | .mul d x => d.plain && x.plain
  | .lit _ | .mom _ | .map .. => false
  | _ => true

/-- The program has no moment instruction and no norm-only form in any instruction, row or the readout. -/
def Prog.plain (p : Prog) : Bool :=
  p.readout.plain && p.instrs.all (fun i => !i.mom && i.input.plain) && p.rows.all fun r => r.expr.plain

/-- Every matrix is used at most once forward and at most once backward, the forward use first; its index is one of
`mats`, `forward ≤ instrs.length`, and the program is `plain`. -/
def Prog.unshared (p : Prog) : Bool :=
  decide (p.forward ≤ p.instrs.length) && p.instrs.all (fun i => decide (i.mat < p.mats.length)) &&
  p.plain &&
  (List.finRange p.instrs.length).all fun i => (List.finRange p.instrs.length).all fun j =>
    decide (i.val < j.val → p.instrs[i].mat = p.instrs[j].mat → i.val < p.forward ∧ p.forward ≤ j.val)

/-- Every forward instruction has a `scale` below `params.length` and reads a Gaussian pre-activation, through at most
one map. -/
def Prog.gaussFwd (p : Prog) : Bool :=
  (List.finRange p.instrs.length).all fun i =>
    decide (p.forward ≤ i.val) ||
      (decide (p.instrs[i].scale < p.params.length) && p.instrs[i].input.pre p.params.length p.vecs.length i)

/-- Every instruction's (at bound `min i forward`) and row's (at `forward`) relu VJPs pass `ok` at that bound. -/
def Prog.reluAll (p : Prog) (ok : Nat → Expr → Bool) : Bool :=
  (List.finRange p.instrs.length).all (fun i => p.instrs[i].input.reluAll (ok (min i p.forward))) &&
  p.rows.all fun r => r.expr.reluAll (ok p.forward)

/-- Includes `gaussFwd`; the readout reads no VJP, and every relu VJP reads a Gaussian pre-activation (a forward
    G-var or an initial-vector column, or a distinct-leaf sum of them). -/
def Prog.kinkFree (p : Prog) : Bool :=
  p.gaussFwd && p.readout.vjpFree && p.reluAll (Expr.gauss p.params.length p.vecs.length)

end TensorEngine.Core.Netsor
