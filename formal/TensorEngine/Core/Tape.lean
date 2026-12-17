/- A NETSOR⊤+ program as a list of stages (O34): G-vars of square Gaussian matrices, Gaussian initial vectors and
   moments, each reading earlier stages through a `Term`. One shape for the init pass (`Prog.tape`) and for a training
   run. Denotation and master theorem: `Proofs/Core/NetsorDenote.lean`. -/
import TensorEngine.Core.Netsor

namespace TensorEngine.Core.Netsor

/-- A coordinate map of earlier stages' rows and moments. `r` is the readout coordinate bound by the nearest `sum` or
    `loss` (`rowR a`, `momR b`: stage `a + r`'s row, `b + r`'s moment); `c` a base constant, `lr` a learning-rate
    constant, `lit` a fixed one; `loss y` is ℓ'_r at the readout vector y_r' (read from moments only). -/
inductive Term
  | row (a : Nat)
  | rowR (a : Nat)
  | mom (b : Nat)
  | momR (b : Nat)
  | c (p : Nat)
  | lr (p : Nat)
  | act (k : Kernel) (e : Term)
  | vjp (k : Kernel) (dy x : Term)
  | add (a b : Term)
  | mul (a b : Term)
  | neg (a : Term)
  | lit (q : Rat)
  | smap (f : ScalarMap) (e : Term)
  | sum (e : Term)
  | loss (y : Term)
deriving BEq, Repr

/-- A stage: a G-var (1/√n) W_mat (κ_scale · input) (Wᵀ when `tr`), an initial vector (W_mat applied to 1), or a moment
    (1/n) Σ_i e_i (its row W_mat applied to 0). -/
inductive Stage
  | gvar (mat : Nat) (tr : Bool) (scale : Nat) (input : Term)
  | vec (mat : Nat)
  | mom (mat : Nat) (e : Term)
deriving BEq, Repr

/-- Stages over `mats + 1` square matrices. -/
structure Tape where
  mats : Nat
  stages : List Stage
deriving BEq, Repr

/-- The init tape's stage of G-var `j` (`d` readout coordinates). -/
def Prog.gStage (p : Prog) (d j : Nat) : Nat :=
  if j < p.forward then p.vecs.length + d + j else p.vecs.length + d + d + j

/-- The init tape's stage whose moment is readout coordinate `r`. -/
def Prog.yStage (p : Prog) (d r : Nat) : Nat := p.vecs.length + d + p.forward + r

/-- A compiled row as a term of the init tape with `d` readout coordinates. -/
def Prog.lower (p : Prog) (d : Nat) : Expr → Term
  | .g j => .row (p.gStage d j)
  | .v i => .row i
  | .c q => .c q
  | .act k e => .act k (p.lower d e)
  | .vjp k dy x => .vjp k (p.lower d dy) (p.lower d x)
  | .add a b => .add (p.lower d a) (p.lower d b)
  | .mul a b => .mul (p.lower d a) (p.lower d b)
  | .lit q => .lit q
  | .mom b => .mom (p.gStage d b)
  | .map f e => .smap f (p.lower d e)
  | .seed => .sum (.mul (.loss (.mul (.c p.scale) (.momR (p.yStage d 0)))) (.rowR p.vecs.length))

/-- Initial vector `a`'s stage: its matrix applied to 1, or to 0 where mask `z` starts it at zero (the init tape's mask
    is `Prog.zeroVec`; the network SGD trains starts none, `noZero`). -/
def Prog.vecStage (p : Prog) (z : Nat → Bool) (a : Nat) : Stage :=
  if z a then .gvar (p.mats.length + a) false 0 (.lit 0) else .vec (p.mats.length + a)

/-- The mask that starts no initial vector at zero. -/
def noZero : Nat → Bool := fun _ => false

/-- The readout bias's draw blocks (`Prog.rbias`): one per readout coordinate, none without a bias. -/
def Prog.biasRows (p : Prog) (d : Nat) : Nat := if p.rbias.isSome then d else 0

/-- The tape with zero mask `z` and `d` readout coordinates: initial vectors (the program's, then the readout's rows), the
    forward instructions, one moment per readout coordinate, the backward instructions. Its matrices: the square ones, one
    per initial vector, the moments' one, then the readout bias's blocks, which no stage reads (the network reads them,
    `Prog.biasAt`). -/
def Prog.tape (p : Prog) (z : Nat → Bool) (d : Nat) : Tape :=
  let V := p.vecs.length + d
  let gvar := fun (i : Instr) =>
    if i.mom then Stage.mom (p.mats.length + V) (p.lower d i.input) else Stage.gvar i.mat i.tr i.scale (p.lower d i.input)
  { mats := p.mats.length + V + p.biasRows d
    stages := (List.range V).map (p.vecStage z) ++ (p.instrs.take p.forward).map gvar ++
      (List.range d).map (fun r => .mom (p.mats.length + V) (.mul (.row (p.vecs.length + r)) (p.lower d p.readout))) ++
      (p.instrs.drop p.forward).map gvar }

end TensorEngine.Core.Netsor
