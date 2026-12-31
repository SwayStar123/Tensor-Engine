/- A compiled program's SGD run (O34 stage 2): the certificate check for its optimizer and the run's T steps as one
   tape, single-example full-batch gradient descent with output cotangent ℓ′ at the loss's input κy + b (b the readout
   bias's value, `Prog.logit`) and draw-unit learning rates η·n (μP; η for the width-free readout bias).
   Proofs: `Proofs/Core/NetsorTrain.lean`. -/
import TensorEngine.Core.NetsorLimit
import TensorEngine.Core.Tape

namespace TensorEngine.Core.Netsor

open TensorEngine.Rules Cert

/-- Parameter `q` of op `g` takes plain steps of the maximal update: μ + factor = -pin. -/
def sgdOp (c : Cert) (g : GOp) (q : String) : Except Refusal Unit := do
  if c.xfOf q != some .plain then throw s!"{q}: not a plain step"
  let some mu := varOf c "mu" q | throw s!"{q}: no update size"
  let fin ← size c g "pin"
  let e := c.lp.at mu + (← factor c g)
  if e != -fin then throw s!"{q}: its step's entries are n^{e}, not the maximal update's n^{-fin}"

/-- The first instruction applying matrix `m` (its transpose if `tr`). -/
def Prog.useOf (p : Prog) (m : Nat) (tr : Bool) : Option Instr :=
  p.instrs.find? fun i => !i.mom && i.mat == m && i.tr == tr

/-- Initial vector `i`'s base constant and gradient: the backward row of the tensor its op writes. -/
def Prog.vecGrad (p : Prog) (i : Nat) : Option (Nat × Expr) := do
  let q ← p.vecs[i]?
  let t ← p.vecOut.lookup q
  let g ← p.rows.find? fun r => r.backward && r.tensor == t
  pure (p.params.idxOf q, g.expr)

/-- Instruction `k` is the first to apply its matrix in its orientation. -/
def Prog.firstUse (p : Prog) (k : Nat) : Bool := match p.instrs[k]? with
  | some i => p.instrs.findIdx (fun j => !j.mom && j.mat == i.mat && j.tr == i.tr) == k
  | none => false

/-- The program trains every parameter of the certificate by the maximal-update plain step, and each instruction is its
    matrix's only use in its orientation; a band's block of matrices (no per-block step law) is refused. The certificate's `plain` transform is momentum- and decay-free SGD (a trusted
    premise: the certificate carries no optimizer identity). -/
def trainCheck (c : Cert) (p : Prog) : Except Refusal Unit := do
  if !p.plain then throw "the trained tape excludes moment instructions and literal, moment or scalar-map reads"
  if let some k := (List.range p.instrs.length).find? (!p.firstUse ·) then throw s!"instruction {k}: shares its matrix"
  if p.mats.any (1 < p.mats.count ·) then throw "a band's block of matrices has no stated step law"
  if !c.streams.isEmpty then throw "the trained tape excludes repeated blocks"
  let internal := members (c.ops.map (·.out))
  if !(inputCut c).fixed.isEmpty || c.ops.any (fun g =>
      g.ins.any (!internal ·) && !Lookup.selects internal g.ins g.encs) then
    throw "the trained tape needs a selected input column, not a conditioned feature"
  let some ro := p.params[p.scale]? | throw "no readout parameter"
  let own := fun q => p.mats.contains q || p.vecs.contains q || q == ro || p.rbias == some q
  if let some q := (c.ops.filterMap (·.param)).find? (!own ·) then throw s!"{q}: trained, not a program parameter"
  for g in c.ops do
    if let some q := g.param then sgdOp c g q

/-! ### T steps of SGD as one tape -/

/-- `b` plus each of `l`. -/
def addAll (b : Term) (l : List Term) : Term := l.foldl .add b

/-- -η_q κ_q, a vector's or the readout's step coefficient. -/
def rate2 (q : Nat) : Term := .neg (.mul (.lr q) (.c q))

/-- -η_q κ_q κ_a, a square matrix's step coefficient read through an instruction of base constant `a`. -/
def rate3 (q a : Nat) : Term := .mul (rate2 q) (.c a)

variable (p : Prog) (d T : Nat)

/-- A step's stages: per instruction T slots (T - 1 moments, then its G-var), d readout moments, T readout moments. -/
def Prog.block : Nat := p.instrs.length * T + d + T

/-- The first stage of step `t ≥ 1`. -/
def Prog.off (t : Nat) : Nat := p.vecs.length + d + p.instrs.length + d + (t - 1) * p.block d T

/-- Instruction `k`'s slot `s` within a block. -/
def Prog.islot (k s : Nat) : Nat :=
  (if k < p.forward then k * T else p.forward * T + d + T + (k - p.forward) * T) + s

/-- The stage of G-var `k` at step `t`. -/
def Prog.gS (t k : Nat) : Nat :=
  if t = 0 then p.gStage d k else p.off d T t + p.islot d T k (T - 1)

/-- The stage of the moment of G-var `k`'s input at step `t` with its matrix's use's at step `s`. -/
def Prog.mS (t k s : Nat) : Nat := p.off d T t + p.islot d T k s

/-- The first readout moment (1/n) Σ u₀ x̃ₜ of step `t`. -/
def Prog.yS (t : Nat) : Nat := if t = 0 then p.yStage d 0 else p.off d T t + p.forward * T

/-- The stage of the readout input's moment ⟨x̃_s, x̃_t⟩/n. -/
def Prog.xS (t s : Nat) : Nat := p.off d T t + p.forward * T + d + s

/-- The readout bias's steps so far, -η_b κ_b² ℓ'_s for each earlier step `s` (`ls s` its loss gradient), none
    without a bias. -/
def Prog.biasSteps {t : Nat} (ls : Fin t → Term) : List Term := match p.rbias with
  | some q => List.ofFn fun s => .mul (.c (p.params.idxOf q)) (.mul (rate2 (p.params.idxOf q)) (ls s))
  | none => []

/-- The readout's moments y_r at step `t`, `ls s` the loss's input at each earlier step `s`: (1/n) Σ u_{t,r} x̃_t, u_t
    the rows after `t` steps. -/
def Prog.yAt (t : Nat) (ls : Fin t → Term) : Term :=
  addAll (.momR (p.yS d T t)) (List.ofFn fun s : Fin t =>
    .mul (rate2 p.scale) (.mul (.loss (ls s)) (.mom (p.xS d T t s))))

/-- The loss's input at step `t`: κ y_t (`Prog.yAt`) plus the readout bias's steps so far. -/
def Prog.logit (t : Nat) : Term :=
  addAll (.mul (.c p.scale) (p.yAt d T t fun s => Prog.logit s)) (p.biasSteps fun s : Fin t => .loss (Prog.logit s))
termination_by t
decreasing_by all_goals exact s.2

/-- The readout's moments at step `t`. -/
def Prog.yv (t : Nat) : Term := p.yAt d T t fun s => p.logit d T s

/-- A compiled row at step `t`: the init tape's at `t = 0`, then each G-var, initial vector and seed plus the earlier
    steps' changes. -/
def Prog.exprAt (t : Nat) (e : Expr) : Term :=
  if t = 0 then p.lower d e else match e with
  | .g k => match p.instrs[k]? with
    | none => .row (p.gS d T t k)
    | some i => match p.useOf i.mat false, p.useOf i.mat true with
      | some f, some b => addAll (.row (p.gS d T t k)) (List.ofFn fun s : Fin t =>
          .mul (rate3 f.scale i.scale) (.mul (.mom (p.mS d T t k s))
            (Prog.exprAt s (if i.tr then f.input else b.input))))
      | _, _ => .row (p.gS d T t k)
  | .v j => match p.vecGrad j with
    | none => .row j
    | some (k, g) => addAll (.row j) (List.ofFn fun s : Fin t => .mul (rate2 k) (Prog.exprAt s g))
  | .c q => .c q
  | .act f x => .act f (Prog.exprAt t x)
  | .vjp f dy x => .vjp f (Prog.exprAt t dy) (Prog.exprAt t x)
  | .add a b => .add (Prog.exprAt t a) (Prog.exprAt t b)
  | .mul a b => .mul (Prog.exprAt t a) (Prog.exprAt t b)
  | .lit q => .lit q
  | .mom _ => .lit 0   -- outside the training class (`Prog.plain`)
  | .map f x => .smap f (Prog.exprAt t x)
  | .seed => .sum (.mul (.loss (p.logit d T t))
      (addAll (.rowR p.vecs.length) (List.ofFn fun s : Fin t =>
        .mul (rate2 p.scale) (.mul (.loss (p.logit d T s)) (Prog.exprAt s p.readout)))))
termination_by (t, e)
decreasing_by all_goals first | exact Prod.Lex.left _ _ s.2 | (apply Prod.Lex.right <;> simp_wf <;> omega)

/-- The moment stages' matrix (the init tape's). -/
def Prog.momMat : Nat := p.mats.length + p.vecs.length + d

/-- A slot no step reads. -/
def Prog.pad : Stage := .mom (p.momMat d) (.c 0)

/-- Instruction `k`'s slot `s` at step `t`: its G-var (`s = T - 1`), or for `s < t` the moment of its input at step `s`
    with its input at step `t`. -/
def Prog.instrStage (t k s : Nat) : Stage := match p.instrs[k]? with
  | none => p.pad d
  | some i =>
    if s = T - 1 then .gvar i.mat i.tr i.scale (p.exprAt d T t i.input)
    else if s < t then .mom (p.momMat d) (.mul (p.exprAt d T s i.input) (p.exprAt d T t i.input))
    else p.pad d

/-- Slot `j` of step `t`'s block. -/
def Prog.slot (t j : Nat) : Stage :=
  let FT := p.forward * T
  if j < FT then p.instrStage d T t (j / T) (j % T)
  else if j < FT + d then .mom (p.momMat d) (.mul (.row (p.vecs.length + (j - FT))) (p.exprAt d T t p.readout))
  else if j < FT + d + T then
    if j - FT - d < t then .mom (p.momMat d) (.mul (p.exprAt d T (j - FT - d) p.readout) (p.exprAt d T t p.readout))
    else p.pad d
  else p.instrStage d T t (p.forward + (j - FT - d - T) / T) ((j - FT - d - T) % T)

/-- T SGD steps of the program with zero mask `z` and `d` readout coordinates: the tape, then one block per later step. -/
def Prog.train (p : Prog) (z : Nat → Bool) (d T : Nat) : Tape where
  mats := (p.tape z d).mats
  stages := (p.tape z d).stages ++
    (List.range ((T - 1) * p.block d T)).map fun a => p.slot d T (a / p.block d T + 1) (a % p.block d T)

/-! ### Fresh step-1 inputs -/

/-- A forward input's pre-activation: under its map, if it has one. -/
def Expr.preArg : Expr → Expr
  | .act _ e => e
  | e => e

/-- `g` is the gradient step 1 adds to the columns of input `x`'s pre-activation: the VJP of `x`'s map at it of an
    earlier marked backward G-var, or that G-var when `x` has no map. -/
def Expr.colGrad (ok : Nat → Bool) : Expr → Expr → Bool
  | .act k e, .vjp k' (.g j) e' => decide (k = k' ∧ e = e') && ok j
  | .act .., _ => false
  | _, .g j => ok j
  | _, _ => false

/-- Step 1 moves input `x`'s pre-activation (distinct leaves below `b`, `Expr.gauss`) along a fresh direction: each
    G-var it reads has a trained matrix, or it reads only columns, one not zero at init (`Prog.zeroVec`), whose common
    gradient is `colGrad` of a G-var marked at init. -/
def Prog.inFresh (x : Expr) (b : Nat) : Bool :=
  x.preArg.gauss p.params.length p.vecs.length b &&
  match x.preArg.leaves p.params.length p.vecs.length b with
  | none => false
  | some l =>
    if l.all (·.key.1) then
      match l with
      | .mul _ (.v v) :: _ => match p.vecGrad v with
        | some (_, g) => x.colGrad p.atInit.bwdOk g && l.any (fun y => !y.zcol p.zeroVec) && l.all fun y => match y with
          | .mul (.c q) (.v w) => decide (p.vecGrad w = some (q, g))
          | _ => false
        | none => false
      | _ => false
    else l.all fun y => match y with
      | .g j => (p.instrs[j]?).any fun ij => (p.useOf ij.mat true).isSome
      | _ => true

/-- Step 1 moves forward instruction `k`'s input along a fresh direction when its matrix is trained (`inFresh`). -/
def Prog.fwdFresh (k : Nat) : Bool :=
  match p.instrs[k]? with
  | none => true
  | some i => i.mom || !(p.useOf i.mat true).isSome || p.inFresh i.input k

/-- Every backward VJP's gate reads a Gaussian, fresh pre-activation (`inFresh` of its map at it). -/
def Prog.gateFresh : Bool :=
  (List.range p.instrs.length).all fun j => match (p.instrs[j]?).map Instr.input with
    -- `.act f x`: `inFresh` reads the pre-activation through `preArg` and the map through `colGrad`
    | some (.vjp f _ x) => !decide (p.forward ≤ j) || p.inFresh (.act f x) p.forward
    | _ => true

/-- Every relu VJP's pre-activation is Gaussian at init (`Expr.init`) and moved freshly by step 1 (`inFresh` at
    `Prog.kinkFree`'s bounds). -/
def Prog.trainKinkFresh : Bool :=
  p.reluAll fun b x => (x.init p.zeroVec).gauss p.params.length p.vecs.length b && p.inFresh (.act .relu x) b

/-- Every forward instruction passes `fwdFresh`. -/
def Prog.fwdAll : Bool := (List.range p.forward).all p.fwdFresh

/-- Every backward instruction passes `bwdOk`. -/
def Prog.bwdAll : Bool := (List.range' p.forward (p.instrs.length - p.forward)).all p.bwdOk

end TensorEngine.Core.Netsor
