/- Which ops' init rows the master theorem reads at a compiled program (`Core/Netsor.lean`), per pass, in the program's
   unshared, kink-free Gaussian class. Forward: a square layer's pre-activation, a G-var that is a homogeneous composition
   of columns, products and relus. Backward: the transposed G-var of a matrix whose backward instruction reads the
   readout's seed, an earlier such G-var, or the VJP of either at a Gaussian pre-activation (the op's backward call's
   result), on a positively homogeneous chain (`Prog.bwdHom`), and the readout's own row `κ · seed`. Forward, the
   checker replaces the forward independence premises there (`restsOn`) by the stated Gaussian init draws; backward, a
   report relabels a marked edge's random backward independence after the solve (`bwdLift`, `relabel`); gradient, the
   update-attainment decision reads a marked op's output gradient as attained under them (`gradNode`) where its row is
   tied to its rules' form (`Prog.gradTie`). Soundness and the gauge lift: `Proofs/Core/Netsor{Limit,Backward,Grad}`. -/
import TensorEngine.Core.NetsorRowTie

namespace TensorEngine.Core.Netsor

open TensorEngine.Rules Cert

/-- Unchanged under rescaling: built from literals and already invariant moments. -/
def Expr.fixed (x : Expr) (steady : Nat → Bool := fun _ => false) : Bool := match x with
  | .lit _ => true
  | .mom j => steady j
  | .map _ e | .act _ e => e.fixed steady
  | .mul l r | .add l r => l.fixed steady && r.fixed steady
  | _ => false

/-- Exact multiplicative scaling, including products and maps of fixed arguments. -/
def Expr.homog (b : Nat) (x : Expr) (steady : Nat → Bool := fun _ => false) : Bool := match x with
  | .g j => decide (j < b)
  | .c _ | .v _ | .lit _ => true
  | .mul l r => l.homog b steady && r.homog b steady
  | .act .relu e => e.homog b steady
  | .mom _ | .map .. | .add .. => x.fixed steady
  | _ => false

/-- Every variable factor on a homogeneous path passes `ok`. -/
def Expr.path (ok : Nat → Bool) : Expr → Bool
  | .g j => ok j
  | .act _ e => e.path ok
  | .mul x y => x.path ok && y.path ok
  | _ => true

/-- Each stage is checked once, with random access to the preceding results. -/
abbrev StageTest := Nat → (Nat → Bool) → Instr → Bool

def scanStep (test : StageTest) (a : Array Bool) (i : Instr) : Array Bool :=
  a.push (test a.size (a[·]?.getD false) i)

def Prog.scan (p : Prog) (test : StageTest) : Array Bool := p.instrs.foldl (scanStep test) #[]

def fixedTest : StageTest := fun _ prior i => i.mom && i.input.fixed prior

def Prog.steady (p : Prog) : Nat → Bool :=
  let fixed := p.scan fixedTest
  fun k => fixed[k]?.getD false

def scaleTest (steady : Nat → Bool) : StageTest :=
  fun j prior i => !i.mom && i.input.homog j steady && i.input.path prior

def Prog.scaleTable (p : Prog) : Array Bool := p.scan (scaleTest p.steady)

def Prog.scales (p : Prog) (j : Nat) : Bool := p.scaleTable[j]?.getD false

/-- Every forward matrix up to `j` reads a homogeneous map of the G-vars before it. -/
def Prog.homog (p : Prog) (j : Nat) : Bool :=
  let stages := p.instrs.toArray
  (List.range (j + 1)).all fun i => !decide (i < p.forward) || (stages[i]?).all fun ins => ins.mom || ins.input.homog i

/-- The gradient a backward instruction starts from: the seed or an earlier marked backward G-var. -/
def Expr.cotBase (np : Nat) (ok : Nat → Bool) : Expr → Bool
  | .mul (.c q) .seed => decide (q < np)
  | .g j => ok j
  | _ => false

/-- A backward instruction's input: its base, or the VJP of its base at a Gaussian pre-activation. -/
def Expr.cot (np nv fw : Nat) (ok : Nat → Bool) : Expr → Bool
  | .vjp _ dy x => dy.cotBase np ok && x.gauss np nv fw
  | e => e.cotBase np ok

/-- Instruction `j` is a backward one whose input's first use of its matrix has a positive pivot. -/
def Prog.bwdOk (p : Prog) (j : Nat) : Bool :=
  match p.instrs[j]? with
  | some i =>
    decide (p.forward ≤ j ∧ i.scale < p.params.length ∧ i.mom = false) &&
      i.input.cot p.params.length p.vecs.length p.forward fun j' => if j' < j then p.bwdOk j' else false
  | none => false
termination_by j
decreasing_by omega

/-- A backward input's VJPs are relus at one forward atom (`Expr.homog`): each derivative is 0-homogeneous. -/
def Expr.cotHom (fw : Nat) : Expr → Bool
  | .vjp .relu _ x => x.homog fw
  | .vjp .. => false
  | _ => true

/-- The backward G-vars a backward input reads (through a VJP's gradient) satisfy `ok`. -/
def Expr.cotDeps (ok : Nat → Bool) : Expr → Bool
  | .g j => ok j
  | .vjp _ dy _ => dy.cotDeps ok
  | _ => true

/-- Instruction `j` is a `bwdOk` one on a positively homogeneous chain: the forward pass is homogeneous (`Prog.homog`)
    and each VJP on the chain reads one relu atom, so the chain scales exactly with its base constants' factors. -/
def Prog.bwdHom (p : Prog) (j : Nat) : Bool :=
  match p.instrs[j]? with
  | some i =>
    p.bwdOk j && p.homog p.forward && i.input.cotHom p.forward &&
      i.input.cotDeps fun j' => if j' < j then p.bwdHom j' else false
  | none => false
termination_by j
decreasing_by omega

/-- Rows sharing a hash bucket keep their original order. Lookup still compares full keys. -/
def rowBucket (n : Nat) (name : String) : Nat := (hash name).toNat % (n + 1)

def rowBuckets (n : Nat) (rows : List Row) : Array (List Row) :=
  rows.foldr (fun r a => a.modify (rowBucket n r.tensor) (r :: ·)) (Array.replicate (n + 1) [])

def Prog.findRow (p : Prog) : String → Bool → Option Row :=
  let n := p.rows.length
  let a := rowBuckets n p.rows
  fun name bw => (a[rowBucket n name]?.getD []).find? fun r => r.tensor == name && r.backward == bw

/-- The row an op returns to its input in a backward call, when it is the op's own matrix's transposed G-var or the
    readout's `κ · seed`, on a program whose forward pass and readout are positively homogeneous (its logits scale
    with the constants). -/
def Prog.bwdMarked (p : Prog) : GOp → Bool :=
  let rows := p.findRow
  let exactGauge := p.homog p.forward && p.readout.homog p.forward
  fun g => exactGauge &&
  match g.ins, g.param with
  | [t], some q =>
    match rows t true with
    | some ⟨_, _, .g j⟩ => p.bwdHom j && (p.instrs[j]?.map fun i => p.mats[i.mat]? == some q).getD false
    | some ⟨_, _, .mul (.c k) .seed⟩ => decide (k < p.params.length) && p.params[k]? == some q
    | _ => false
  | _, _ => false

/-- `e` is a backward input of a positively homogeneous chain (`Prog.bwdHom`'s instruction test) read as a row: the
    seed or a `bwdHom` G-var, through at most one relu VJP at a homogeneous Gaussian pre-activation. -/
def Prog.homRow (p : Prog) (e : Expr) : Bool :=
  e.cot p.params.length p.vecs.length p.forward p.bwdHom && e.cotHom p.forward && e.cotDeps p.bwdHom

/-- At fixed moments the seed is almost surely nonzero. Its products with nonzero
    deterministic scalars inherit this property, independently of order and bracketing.
    The separate rule-form tie checks that the chain has the compiled readout's scale. -/
def Prog.seedMarked (p : Prog) : GOp → Bool :=
  let rows := p.findRow
  fun g => g.param.any (fun q => p.mats.contains q || p.vecs.contains q) &&
    ((rows g.out true).map Row.expr).any fun e =>
      (e.init p.zeroVec).support (fun _ => false) p.params.length .diffuse == .diffuse

/-- The extra premise for the bounded-logits lift: exact scaling of a moment-free
    chain, including its readout. The direct seed at init does not need this premise. -/
def Prog.chainGauge (p : Prog) : Bool :=
  p.plain && p.atInit.homog p.forward && p.atInit.readout.homog p.forward

/-- A drawn parameter's output gradient on a homogeneous chain. -/
def Prog.gradMarked (p : Prog) : GOp → Bool :=
  let rows := p.findRow
  fun g => match g.param with
  | some q => (p.mats.contains q || p.vecs.contains q) &&
    (rows g.out true).any (p.homRow ·.expr)
  | none => false

/-- Whether pass `pass`'s init row of op `g` is read through the master theorem: forward, a homogeneous G-var below the
    forward pass's end; backward, `bwdMarked`; gradient, a homogeneous chain or direct seed. -/
def Prog.marked (p : Prog) : Pass → GOp → Bool
  | .forward =>
    let rows := p.atInit.findRow
    let table := p.atInit.scaleTable
    fun g => match rows g.out false with
      | some ⟨_, _, .g j⟩ => decide (j < p.forward) && table[j]?.getD false
      | _ => false
  | .backward =>
    let mark := p.atInit.bwdMarked
    let plain := p.plain
    fun g => plain && mark g
  | .gradient => if p.chainGauge then p.atInit.gradMarked else p.seedMarked
  | .change => fun _ => false

/-- Per op, whether pass `pass` reads it through the master theorem; none outside the unshared, kink-free class. -/
def Prog.limitOps (p : Prog) (c : Cert) (pass : Pass) : List Bool :=
  if p.unshared && p.atInit.kinkFree then c.ops.map (p.marked pass)
  else List.replicate c.ops.length false

/-- The marks of `Prog.limitOps`; none where `c` does not compile. -/
def limitOps (c : Cert) (pass : Pass) : List Bool :=
  match compile c with
  | .ok p => p.limitOps c pass
  | .error _ => List.replicate c.ops.length false

/-- The first failed layout, pivot or continuity obligation. -/
def outsideClass (p : Prog) : String :=
  if !p.unshared then "an ill-formed program or a matrix used twice in one pass"
  else match (List.finRange p.atInit.instrs.length).find? (!p.atInit.forwardOk ·) with
    | some i => s!"instruction {i.val}: no positive forward pivot certificate"
    | none => if !p.atInit.readout.vjpFree then "the readout reads a VJP"
      else "a relu VJP's argument may have an atom at zero"

/-- Whether rescaling the row would require a law for a fixed-floor map. -/
def Expr.hasFloor (steady : Nat → Bool) : Expr → Bool
  | .map _ x => !x.fixed steady
  | .act _ x => x.hasFloor steady
  | .vjp _ x y | .add x y | .mul x y => x.hasFloor steady || y.hasFloor steady
  | _ => false

def gaugeRefusal (floor : Bool) : String :=
  if floor then
    "no input-gauge invariance certificate for a map with a fixed positive floor"
  else "no homogeneous chain for the row's exact gauge"

def Prog.blocked (p : Prog) : Option (Instr × Nat) :=
  let fixed := p.steady
  (p.instrs.take p.forward).zipIdx.find? fun (i, j) => !i.mom && !i.input.homog j fixed

def Prog.liftRefusal (p : Prog) : String :=
  if !p.readout.homog p.forward p.steady then gaugeRefusal (p.readout.hasFloor p.steady)
  else match p.blocked with
    | some (i, _) => gaugeRefusal (i.input.hasFloor p.steady)
    | none => "the backward gauge lift requires a moment-free tape"

/-- A skipped forward matrix is reported even when earlier rows are marked. -/
def Prog.forwardWhy (p : Prog) (mask : List Bool) : String :=
  match p.blocked with
  | some (i, j) => s!"instruction {j}: {gaugeRefusal (i.input.hasFloor p.steady)}"
  | none => if mask.any id then "" else "no op's init forward row is read through the master theorem"

/-- Why the compiled `r` reads no op through the master theorem (`none`: it is in the unshared, kink-free class). -/
def outside : Except Refusal Prog → Option String
  | .error e => some e
  | .ok p => if p.unshared && p.atInit.kinkFree then none else some (outsideClass p)

/-- Why no backward edge is relabelled: `ub_lift` lifts the compiled program rescaled by `gaugeGain` at each feasible
    point, `compile_sound` (at `y`) ties that program to the engine's network and `row_tie_marked` each marked row's
    rule form to its gain, but the gain bound allows order-one logits, whose seed ℓ'(f) is correlated with the readout
    weights: that lift is unproved. -/
def bwdRefusal : String :=
  "the backward row's lift across the LP's feasible set is unproved (its gain bound allows order-one logits, whose " ++
    "seed is correlated with the readout)"

/-- `e` is a chain gradient row: the seed, a `bwdOk` G-var (`ok`) or a VJP of one, with no sum. -/
def Expr.chainRow (ok : Nat → Bool) : Expr → Bool
  | .mul (.c _) .seed => true
  | .g j => ok j
  | .vjp _ dy _ => dy.chainRow ok
  | _ => false

/-- The row tie at op `g`'s output gradient: `Prog.tie` holds, every backward call downstream of `g.out` reads
    (`readsFrom`) and its gradient row is a chain, so its rules' form is its base constants' gauges (`bwdForm_eval`). -/
def Prog.gradTie (p : Prog) (c : Cert) (g : GOp) : Bool :=
  p.tie c && readsFrom c g.out && (p.rowOf g.out true).any (·.chainRow p.bwdOk)

/-- The forward mask over the compiled `r` (a row at an op shown independent is not read through the master theorem: the
    core shows its premises) and the gradient mask (a homogeneous chain or direct seed, with `Prog.gradTie`), each with why it
    is empty. -/
def limitOf (c : Cert) (r : Except Refusal Prog) : Limit :=
  match r with
  | .error e => { why := e, gradWhy := e }
  | .ok p =>
    if p.unshared && p.atInit.kinkFree then
      let marks := (p.limitOps c .forward).toArray
      let independent := c.indep.toArray
      let mask := (List.range c.ops.length).map fun i =>
        marks[i]?.getD false && !(independent[i]?.getD false)
      let grads := p.limitOps c .gradient
      let grad := grads.zipWith (· && p.gradTie c ·) c.ops
      { mask, why := p.atInit.forwardWhy mask,
        grad, gradWhy := if grad.any id then ""
          else if grads.any id then "no init gradient the master theorem reads is tied to its rules' form"
          else if !p.plain then "no direct seed; " ++ p.atInit.liftRefusal
          else "no parameter's init gradient is read through the master theorem" }
    else { why := outsideClass p, gradWhy := outsideClass p }

/-- The base constants (by index) whose factors `Expr.facK` multiplies, with multiplicity, `tg` a G-var's. -/
def Expr.atoms (tg : Nat → List Nat) : Expr → List Nat
  | .g j => tg j
  | .c q => [q]
  | .mul x y => x.atoms tg ++ y.atoms tg
  | .act _ x => x.atoms tg
  | .vjp _ dy _ => dy.atoms tg
  | _ => []

/-- G-var `j`'s base constants (`Prog.gainK`'s): its matrix's and its input's. -/
def Prog.gainAtoms (p : Prog) (j : Nat) : List Nat :=
  match p.instrs[j]? with
  | none => []
  | some ins => ins.scale :: ins.input.atoms fun i => if _ : i < j then p.gainAtoms i else []
termination_by j
decreasing_by assumption

/-- The logits' base constants: the readout's and its input's. -/
def Prog.logitAtoms (p : Prog) : List Nat := p.scale :: p.readout.atoms p.gainAtoms

/-- The constant a fixed factor adds to a gauge (`factor`'s fixed case); 0 for a multiplier variable or none. -/
def fixedFactor (c : Cert) (g : GOp) : Rat :=
  match g.factor with
  | some (some e) => (along c e).getD 0
  | _ => 0

/-- Parameter `q`'s gauge (`gauge`: its init scale times its op's factor) as a linear form of the LP's variables, less
    `fixedFactor`; none where it has no `sigma` variable or its factor's `alpha`. -/
def gaugeForm (c : Cert) (q : String) : Option Solver.Form := do
  let g ← c.ops.find? (·.param == some q)
  let s ← varOf c "sigma" q
  match g.factor with
  | some Option.none => (varOf c "alpha" g.out).map fun a => [(s, 1), (a, 1)]
  | _ => pure [(s, 1)]

/-- The exponent of the logits' gain as a linear form: the sum of its base constants' gauges (`Prog.logitAtoms`). -/
def gainForm (c : Cert) (p : Prog) : Option Solver.Form :=
  let forms := p.atInit.logitAtoms.map fun q => (p.params[q]?).bind (gaugeForm c)
  if forms.all Option.isSome then some (forms.flatMap (·.getD [])) else none

/-- `f` and `g` are the same linear form. -/
def sameForm (f g : Solver.Form) : Bool := (Solver.clean (f ++ g.map fun e => (e.1, -e.2))).isEmpty

/-- The backward route: the first `ub` line on the logits' gain form (`gainForm`), and the ops `limitOps` marks
    backward; none outside the unshared, kink-free class or without such a bound. -/
def bwdRoute (c : Cert) (p : Prog) : Option (Nat × List Bool) :=
  if p.unshared && p.atInit.kinkFree && p.plain then
    (gainForm c p).bind fun f => (c.ubs.findIdx? (sameForm ·.1 f)).map (·, p.limitOps c .backward)
  else none

/-- The backward route, decided after the solve (`Solved.lift`); no row's check reads it, so it never changes which rows
    hold. `bwdRoute`'s bound, with no op marked until that link is proved (`bwdRefusal`). -/
def bwdLift (c : Cert) (r : Except Refusal Prog) : Lift :=
  { route := (r.toOption.bind (bwdRoute c)).map fun (j, _) => (j, []), why := (outside r).getD
      (match r with | .ok p => if p.plain then bwdRefusal else p.atInit.liftRefusal | _ => bwdRefusal) }

/-- `c` with its forward limit mask, and beside it (never inside it, so no check reads it) its backward lift: one
    compile. -/
def withLimit (c : Cert) : Cert × Lift :=
  let r := compile c
  ({ c with limit := limitOf c r }, bwdLift c r)

end TensorEngine.Core.Netsor
