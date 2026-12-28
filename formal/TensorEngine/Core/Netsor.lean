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

/-- The order inside a bucket is the original order; lookup compares full keys. -/
def bucket (n : Nat) (name : String) : Nat := (hash name).toNat % (n + 1)

def buckets {α : Type} (key : α → String) (n : Nat) (xs : List α) : Array (List α) :=
  xs.foldr (fun x a => a.modify (bucket n (key x)) (x :: ·)) (Array.replicate (n + 1) [])

def members (xs : List String) : String → Bool :=
  let n := xs.length
  let a := buckets id n xs
  fun name => (a[bucket n name]?.getD []).contains name

/-- Initial vector `i` starts at zero: its init row is the constant 0, not a draw. -/
def Prog.zeroVec (p : Prog) : Nat → Bool :=
  let zero := members p.zvecs
  let vecs := p.vecs.toArray
  fun i => vecs[i]?.any zero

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

/-- The program at init: every instruction input, row and the readout read through `Expr.init`, retaining the zero mask
    for bare vector reads. The init deciders (`gaussFwd`, `kinkFree`, `bwdOk`, `Prog.marked`, `Prog.logitAtoms`) read this view. -/
def Prog.atInit (p : Prog) : Prog :=
  { p with instrs := p.instrs.map fun i => { i with input := i.input.init p.zeroVec },
           rows := p.rows.map fun r => { r with expr := r.expr.init p.zeroVec }, readout := p.readout.init p.zeroVec }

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

/-- The loss laws with proved continuity and a nonzero gradient at every readout: cross-entropy over at least two
    outputs (the gradient `softmax - e_y`), a traced value (one). -/
def provedLoss : String → Nat → Bool
  | "cross_entropy", d => decide (2 ≤ d)
  | "value", d => decide (0 < d)
  | _, _ => false

/-- The law and width of `c`'s one loss input, when it is a proved law: its trusted fields `lossLaw` (the objective's
    law name: `cross_entropy`, `value`, else `-`) and `lossDim` (its output width, 2 where undeclared: the engine reads
    an undeclared class count as more than one class). -/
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

/-- Every relu VJP in `e` passes `ok` at its pre-activation. -/
def Expr.reluAll (ok : Expr → Bool) : Expr → Bool
  | .act _ e | .map _ e => e.reluAll ok
  | .vjp k dy x => dy.reluAll ok && x.reluAll ok && (match k with | .relu => ok x | _ => true)
  | .add x y | .mul x y => x.reluAll ok && y.reluAll ok
  | _ => true

/-- `e` uses none of the norm-only forms (`lit`, `mom`, `map`). -/
def Expr.plain : Expr → Bool
  | .act _ e => e.plain
  | .vjp _ d x | .add d x | .mul d x => d.plain && x.plain
  | .lit _ | .mom _ | .map .. => false
  | _ => true

/-- The program has no moment instruction and no norm-only form in any instruction, row or the readout. -/
def Prog.plain (p : Prog) : Bool :=
  p.readout.plain && p.instrs.all (fun i => !i.mom && i.input.plain) && p.rows.all fun r => r.expr.plain

/-- `e` reads only G-vars and moments below `gb`, initial vectors below `vb`, and the seed if `sd`. -/
def Expr.within (gb vb : Nat) (sd : Bool) : Expr → Bool
  | .g j | .mom j => decide (j < gb)
  | .v i => decide (i < vb)
  | .act _ e | .map _ e => e.within gb vb sd
  | .vjp _ a b | .add a b | .mul a b => a.within gb vb sd && b.within gb vb sd
  | .seed => sd
  | _ => true

/-- Each instruction reads earlier stages and is a moment or a matrix instruction (forward below `forward`, its
    transpose after), the readout reads the forward pass, every row the program. -/
def Prog.wf (p : Prog) : Bool :=
  decide (p.forward ≤ p.instrs.length) &&
    p.instrs.zipIdx.all (fun (i, k) => i.input.within k p.vecs.length (decide (p.forward ≤ k)) &&
      (i.mom || (i.tr == decide (p.forward ≤ k) && decide (i.mat < p.mats.length)))) &&
    p.readout.within p.forward p.vecs.length false && p.rows.all fun r => r.expr.within p.instrs.length p.vecs.length true

/-- Index the real matrix uses by pass. A second use cannot agree with the table
    at both indices. No entry is made for a moment. -/
def Prog.uses (p : Prog) : Array Nat :=
  p.instrs.zipIdx.foldl (fun a (i, k) =>
    if i.mom then a else a.setIfInBounds (if k < p.forward then i.mat else p.mats.length + i.mat) k)
    (Array.replicate (2 * p.mats.length) 0)

def Prog.unshared (p : Prog) : Bool :=
  let slots := p.uses
  p.wf && p.instrs.zipIdx.all fun (i, k) =>
    i.mom || slots[if k < p.forward then i.mat else p.mats.length + i.mat]? == some k

/-- A matrix instruction, not a scalar register. -/
def Prog.gSlot (p : Prog) : Nat → Bool :=
  let slots := p.instrs.toArray
  fun j => slots[j]?.any (!·.mom)

/-- Fixed moments: constants, nonzero constants, rows with a leading coordinate,
    almost surely nonzero rows and rows nonzero on positive measure. A leading row
    has nonzero slope in its last coordinate and ignores all later coordinates. -/
inductive Support
  | unknown | fixed | unit | affine (last : Nat) | diffuse | live
deriving DecidableEq

def Support.scalar : Support → Bool
  | .fixed | .unit => true
  | _ => false

def Support.ae : Support → Bool
  | .unit | .affine _ | .diffuse => true
  | _ => false

def Support.positive (x : Support) : Bool := x.ae || x == .live

/-- At unequal leading coordinates the higher slope survives the sum. -/
def Support.add (x y : Support) : Support :=
  if x.scalar && y.scalar then .fixed else
  match x, y with
  | .affine i, .affine j => if i < j then .affine j else if j < i then .affine i else .unknown
  | .affine i, s | s, .affine i => if s.scalar then .affine i else .unknown
  | _, _ => .unknown

def Support.mul (x y : Support) : Support :=
  if x == .unit then y
  else if y == .unit then x
  else if x.scalar && y.scalar then .fixed
  else if x.ae && y.ae then .diffuse
  else if x.ae && y.positive || y.ae && x.positive then .live
  else .unknown

def Support.act : Support → Support
  | .affine _ => .live
  | .unit | .fixed => .fixed
  | _ => .unknown

/-- A binary node can reuse its first operand's answer when its two arguments
    coincide. Pointer equality can witness equality; it never witnesses inequality. -/
def Expr.both (op : Support → Support → Support) (x y : Expr) (a : Support) (b : Unit → Support) : Support :=
  @ite _ (x = y) (withPtrEqDecEq x y (fun _ => inferInstance)) (op a a) (op a (b ()))

/-- Support at arbitrary deterministic moments, with the law of each input coordinate. -/
def Expr.support (g v : Nat → Support) (np : Nat) (seedLaw : Support) : Expr → Support
  | .lit q => if q = 0 then .fixed else .unit
  | .c q => if q < np then .unit else .fixed
  | .mom _ => .fixed
  | .seed => seedLaw
  | .g j => g j
  | .v i => v i
  | .map _ e => if (e.support g v np seedLaw).scalar then .unit else .unknown
  | .act _ e => (e.support g v np seedLaw).act
  | .add x y => both Support.add x y (x.support g v np seedLaw) fun _ => y.support g v np seedLaw
  | .mul x y => both Support.mul x y (x.support g v np seedLaw) fun _ => y.support g v np seedLaw
  | .vjp .. => .unknown

/-- The order on hidden coordinates omits the readout rows, so it is independent of loss width. -/
def Prog.support (p : Prog) : Nat → Expr → Support :=
  let slots := p.gSlot
  let nv := p.vecs.length
  let np := p.params.length
  let zero := p.zeroVec
  fun b => Expr.support (fun j => if j < b && slots j then .affine (nv + j) else .unknown)
    (fun i => if i < nv && !zero i then .affine i else .unknown) np .unknown

/-- Every forward matrix multiplies a row of positive support through a parameter's scale.
    A moment has no scale and no pivot to certify. -/
def Prog.forwardOk (p : Prog) : Fin p.instrs.length → Bool :=
  let ins := p.instrs.toArray
  let classify := p.support
  let np := p.params.length
  fun k =>
    let i := ins[k.val]'(by simpa [ins] using k.isLt)
    decide (p.forward ≤ k.val) || i.mom || (decide (i.scale < np) && (classify k i.input).positive)

def Prog.gaussFwd (p : Prog) : Bool := (List.finRange p.instrs.length).all p.forwardOk

/-- Every instruction's (at bound `min i forward`) and row's (at `forward`) relu VJPs pass `ok` at that bound. -/
def Prog.reluAll (p : Prog) (ok : Nat → Expr → Bool) : Bool :=
  let ins := p.instrs.toArray
  (List.finRange p.instrs.length).all (fun i =>
    (ins[i.val]'(by simpa [ins] using i.isLt)).input.reluAll (ok (min i p.forward))) &&
  p.rows.all fun r => r.expr.reluAll (ok p.forward)

/-- No relu VJP sees a pre-activation with an unexcluded atom at zero. -/
def Prog.kinkFree (p : Prog) : Bool :=
  let classify := p.support
  p.gaussFwd && p.readout.vjpFree && p.reluAll fun b x => (classify b x).ae

end TensorEngine.Core.Netsor
