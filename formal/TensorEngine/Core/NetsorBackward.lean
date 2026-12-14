/- Which ops' init backward rows the master theorem reads at a compiled program (`Core/Netsor.lean`): the transposed
   G-var of a matrix whose backward instruction reads the readout's seed, an earlier such G-var, or the VJP of either at
   a Gaussian pre-activation, in the program's unshared, kink-free class; and the readout's own row `κ · seed`. The
   checker replaces "random backward independence" there (`restsOn`, backward calls only) by the stated Gaussian init
   draws and loss gradient. Soundness and the gauge lift: `Proofs/Core/NetsorBackward.lean`. -/
import TensorEngine.Core.Netsor

namespace TensorEngine.Core.Netsor

open TensorEngine.Rules Cert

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
    decide (p.forward ≤ j ∧ i.scale < p.params.length) &&
      i.input.cot p.params.length p.vecs.length p.forward fun j' => if j' < j then p.bwdOk j' else false
  | none => false
termination_by j
decreasing_by omega

/-- Op `g`'s backward-call result row: the transposed G-var of its own matrix, or (the readout) `κ · seed`. -/
def Prog.bwdMarked (p : Prog) (g : GOp) : Bool :=
  match g.ins, g.param with
  | [t], some q =>
    match p.rows.find? fun r => r.tensor == t && r.backward with
    | some ⟨_, _, .g j⟩ =>
      p.bwdOk j && (p.instrs[j]?.map fun i => p.mats[i.mat]? == some q).getD false
    | some ⟨_, _, .mul (.c k) .seed⟩ => decide (k < p.params.length) && p.params[k]? == some q
    | _ => false
  | _, _ => false

/-- Per op, whether its init backward-call result is read through the master theorem, or why not. -/
def bwdLimitStatus (c : Cert) : Except Refusal (List Bool) :=
  match compile c with
  | .ok p =>
    if p.unshared && p.kinkFree then .ok (c.ops.map p.bwdMarked) else .error "outside the unshared kink-free class"
  | .error e => .error e

/-- The marks of `bwdLimitStatus`; none where the program is outside the class. -/
def bwdLimitOps (c : Cert) : List Bool := (bwdLimitStatus c).toOption.getD (List.replicate c.ops.length false)

/-- `c` with its backward limit mask (`bwdLimitOps`) and, when empty, its reason. -/
def withBwdLimit (c : Cert) : Cert :=
  { c with bwdLimit := bwdLimitOps c, bwdLimitWhy := match bwdLimitStatus c with
    | .error e => e
    | .ok _ => if (bwdLimitOps c).any id then "" else "no op's init backward call is read through the master theorem" }

end TensorEngine.Core.Netsor
