/- A compiled program's SGD run (O34 stage 2): the check that a certificate's optimizer is the SGD the program trains
   with at O(1) learning-rate constants, and the run's T steps as one tape. Proofs: `Proofs/Core/NetsorTrain.lean`. -/
import TensorEngine.Core.Tape

namespace TensorEngine.Core.Netsor

open TensorEngine.Rules Cert

/-- Op `g`'s parameter takes plain (linear, gradient-proportional) steps whose size at x* is an O(1) learning-rate
    constant's in the program's units: the step's entries are n^(μ + factor), its gradient (1/n) d·xᵀ is summed over
    a fan-in n^pin, so the step moves the op's output by Θ(1) times its learning-rate constant iff μ + factor = -pin. -/
def sgdOp (c : Cert) (g : GOp) (p : String) : Except Refusal Unit := do
  if c.xfOf p != some .plain then throw s!"{p}: not a plain (SGD) step"
  let some mu := varOf c "mu" p | throw s!"{p}: no update size"
  let fin ← size c g "pin"
  let e := c.lp.at mu + (← factor c g)
  if e != -fin then throw s!"{p}: its step's entries are n^{e}, not SGD's n^{-fin} at an O(1) learning rate"

/-- Every parameter of the certificate takes SGD steps at O(1) learning-rate constants at x*, or why not. -/
def sgdCheck (c : Cert) : Except Refusal Unit := do
  for g in c.ops do
    if let some p := g.param then sgdOp c g p

/-- Parameter `q`'s SGD learning-rate exponent at x* in the program's units (the draw's, read at κ n^gauge): its step's
    entries n^(μ + factor) over its gradient's n^(factor - pout) (a width output's gradient row is n times the
    derivative), less twice its gauge. -/
def sgdRate (c : Cert) (q : String) : Except Refusal Rat := do
  let some g := c.ops.find? (·.param == some q) | throw s!"{q}: no op"
  let some mu := varOf c "mu" q | throw s!"{q}: no update size"
  pure (c.lp.at mu + (← factor c g) + (← size c g "pout") - 2 * (← gauge c g q))

/-- The first instruction applying matrix `m` (its transpose if `tr`). -/
def Prog.useOf (p : Prog) (m : Nat) (tr : Bool) : Option Instr := p.instrs.find? fun i => i.mat == m && i.tr == tr

/-- Initial vector `i`'s base constant and gradient: the backward row of the tensor κ_k v_i writes. -/
def Prog.vecGrad (p : Prog) (i : Nat) : Option (Nat × Expr) := do
  let r ← p.rows.find? fun r => !r.backward && match r.expr with
    | .mul (.c _) (.v j) => j == i
    | _ => false
  let .mul (.c k) _ := r.expr | none
  let g ← p.rows.find? fun r' => r'.backward && r'.tensor == r.tensor
  pure (k, g.expr)

/-- Instruction `k` is the first to apply its matrix in its orientation. -/
def Prog.firstUse (p : Prog) (k : Nat) : Bool := match p.instrs[k]? with
  | some i => p.instrs.findIdx (fun j => j.mat == i.mat && j.tr == i.tr) == k
  | none => true

/-- The base constants whose learning rates the run reads: the readout's, each instruction's and each trained
    vector's. -/
def Prog.lrScales (p : Prog) : List Nat :=
  p.scale :: p.instrs.map (·.scale) ++ (List.range p.vecs.length).filterMap fun j => (p.vecGrad j).map (·.1)

/-- Every base constant the run reads (by index) names a parameter taking SGD steps at learning-rate exponent 1 in its
    units, or why not. -/
def lrCheck (c : Cert) (p : Prog) : Except Refusal Unit := do
  sgdCheck c
  if let some q := p.lrScales.find? fun q => (sgdRate c (p.params[q]?.getD "")).toOption != some 1 then
    let e ← sgdRate c (p.params[q]?.getD "")
    throw s!"{p.params[q]?.getD ""}: SGD learning-rate exponent {e}, not 1"

/-- The program trains every parameter of the certificate at SGD learning-rate exponent 1, and each instruction is its
    matrix's only use in its orientation: its SGD run is the engine's. -/
def trainCheck (c : Cert) (p : Prog) : Except Refusal Unit := do
  lrCheck c p
  let ro := p.params[p.scale]?.getD ""
  if let some q := (c.ops.filterMap (·.param)).find? fun q => !(p.mats.contains q || p.vecs.contains q || q == ro) then
    throw s!"{q}: trained, not a program parameter"
  if let some k := (List.range p.instrs.length).find? (!p.firstUse ·) then throw s!"instruction {k}: shares its matrix"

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
def Prog.off (t : Nat) : Nat := (p.tape d).stages.length + (t - 1) * p.block d T

/-- Instruction `k`'s slot `s` within a block. -/
def Prog.islot (k s : Nat) : Nat :=
  (if k < p.forward then k * T else p.forward * T + d + T + (k - p.forward) * T) + s

/-- The stage of G-var `k` at step `t`. -/
def Prog.gS (t k : Nat) : Nat :=
  if t = 0 then (if k < p.forward then p.vecs.length + d + k else p.vecs.length + d + d + k)
  else p.off d T t + p.islot d T k (T - 1)

/-- The stage of the moment of G-var `k`'s input at step `t` with its matrix's use's at step `s`. -/
def Prog.mS (t k s : Nat) : Nat := p.off d T t + p.islot d T k s

/-- The first readout moment (1/n) Σ u₀ x̃ₜ of step `t`. -/
def Prog.yS (t : Nat) : Nat := if t = 0 then p.vecs.length + d + p.forward else p.off d T t + p.forward * T

/-- The stage of the readout input's moment ⟨x̃_s, x̃_t⟩/n. -/
def Prog.xS (t s : Nat) : Nat := p.off d T t + p.forward * T + d + s

/-- The readout's moments y_r at step `t`: (1/n) Σ u_{t,r} x̃_t, u_t the rows after `t` steps. -/
def Prog.yv (t : Nat) : Term :=
  addAll (.momR (p.yS d T t)) (List.ofFn fun s : Fin t =>
    .mul (rate2 p.scale) (.mul (.loss (.mul (.c p.scale) (Prog.yv s))) (.mom (p.xS d T t s))))
termination_by t
decreasing_by exact s.2

/-- A compiled row at step `t`: the init tape's at `t = 0`; after it each G-var is its G-var of the init matrix plus
    the earlier steps' rank-one changes (-η κ κ' times the matrix's other-orientation input at step `s` times the
    moment of this orientation's inputs), each initial vector its init plus -η κ times its gradients, the seed
    Σ_r ℓ'_r(κ y_t) u_{t,r}. -/
def Prog.exprAt (t : Nat) (e : Expr) : Term :=
  if t = 0 then p.lower d e else match e with
  | .g k => match p.instrs[k]? with
    | none => .row 0
    | some i => match p.useOf i.mat (!i.tr) with
      | none => .row (p.gS d T t k)
      | some o => addAll (.row (p.gS d T t k)) (List.ofFn fun s : Fin t =>
          .mul (rate3 (if i.tr then o.scale else i.scale) i.scale)
            (.mul (.mom (p.mS d T t k s)) (Prog.exprAt s o.input)))
  | .v j => match p.vecGrad j with
    | none => .row j
    | some (k, g) => addAll (.row j) (List.ofFn fun s : Fin t => .mul (rate2 k) (Prog.exprAt s g))
  | .c q => .c q
  | .act f x => .act f (Prog.exprAt t x)
  | .vjp f dy x => .vjp f (Prog.exprAt t dy) (Prog.exprAt t x)
  | .add a b => .add (Prog.exprAt t a) (Prog.exprAt t b)
  | .mul a b => .mul (Prog.exprAt t a) (Prog.exprAt t b)
  | .seed => .sum (.mul (.loss (.mul (.c p.scale) (p.yv d T t))) (addAll (.rowR p.vecs.length) (List.ofFn fun s : Fin t =>
      .mul (rate2 p.scale) (.mul (.loss (.mul (.c p.scale) (p.yv d T s))) (Prog.exprAt s p.readout)))))
termination_by (t, e)
decreasing_by all_goals first | exact Prod.Lex.left _ _ s.2 | (apply Prod.Lex.right; simp_wf; omega)

/-- The moment stages' matrix (the init tape's). -/
def Prog.momMat : Nat := p.mats.length + p.vecs.length + d

/-- A slot no step reads. -/
def Prog.pad : Stage := .mom (p.momMat d) (.c 0)

/-- Instruction `k`'s slot `s` at step `t`: its G-var (`s = T - 1`), or for `s < t` the moment of its input with its
    orientation's use's at step `s`. -/
def Prog.instrStage (t k s : Nat) : Stage := match p.instrs[k]? with
  | none => p.pad d
  | some i =>
    if s = T - 1 then .gvar i.mat i.tr i.scale (p.exprAt d T t i.input)
    else if s < t then match p.useOf i.mat i.tr with
      | some u => .mom (p.momMat d) (.mul (p.exprAt d T s u.input) (p.exprAt d T t i.input))
      | none => p.pad d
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

/-- T SGD steps of the program with `d` readout coordinates: the init tape, then one block per later step. -/
def Prog.train : Tape where
  mats := (p.tape d).mats
  stages := (p.tape d).stages ++
    (List.range ((T - 1) * p.block d T)).map fun a => p.slot d T (a / p.block d T + 1) (a % p.block d T)

end TensorEngine.Core.Netsor
