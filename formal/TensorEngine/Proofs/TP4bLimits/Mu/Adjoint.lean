import TensorEngine.Proofs.TP4bLimits.Mu.Expression

noncomputable section

namespace TensorEngine.Programs.Mu

variable {M V S : ℕ}

local notation "E" => Row M V S

/-- A matrix correction has one free row and one free column [eqn:muP_op_update_general]. -/
structure PairKernel (α : Type) where
  arity : ℕ
  rows : Fin arity → α
  value : (Fin arity → ℝ) → (Fin arity → ℝ) → ℝ

namespace PairKernel

def tensor (a b : E) : PairKernel E := ⟨2, ![a,b], fun x y => x 0 * y 1⟩

def point {k : ℕ} (f : (Fin k → ℝ) → ℝ) (es : Fin k → PairKernel E) : PairKernel E :=
  let I := (j : Fin k) × Fin (es j).arity
  let ix := Fintype.equivFin I
  { arity := Fintype.card I
    rows := fun i => (es (ix.symm i).1).rows (ix.symm i).2
    value := fun x y => f fun j => (es j).value (fun l => x (ix ⟨j,l⟩)) (fun l => y (ix ⟨j,l⟩)) }

def zero : PairKernel E := ⟨0, Fin.elim0, fun _ _ => 0⟩

/-- Apply the correction or its transpose to a vector by a single order-two OuterNonlin. -/
def applyTo (p : PairKernel E) (tr : Bool) (e : E) : E :=
  .outer (r := 1) (k := p.arity + 1) (fun z =>
    let x := fun i : Fin p.arity => z 0 i.castSucc
    let y := fun i : Fin p.arity => z 1 i.castSucc
    (if tr then p.value y x else p.value x y) * z 1 (Fin.last p.arity))
    (Fin.snoc (α := fun _ => E) p.rows e)

end PairKernel

/-- In a weight assignment the matrix field denotes n(W_t − W₀); in an adjoint it denotes n∇_W. -/
structure Fields (M V S : ℕ) where
  matrix : Fin M → PairKernel (Row M V S)
  vector : Fin V → Row M V S
  scalar : Fin S → Row M V S

namespace Fields

def init : Fields M V S := ⟨fun _ => .zero, Row.vector, Row.scalar⟩

def zero : Fields M V S := ⟨fun _ => .zero, fun _ => .const 0, fun _ => .const 0⟩

def combine {k : ℕ} (f : (Fin k → ℝ) → ℝ) (xs : Fin k → Fields M V S) : Fields M V S :=
  ⟨fun m => PairKernel.point f (fun j => (xs j).matrix m),
   fun v => Row.point f (fun j => (xs j).vector v),
   fun s => Row.point f (fun j => (xs j).scalar s)⟩

def matVec (A : Fields M V S) (m : Fin M) (tr : Bool) (e : E) : E :=
  (.mul m tr e : E).plusScaled 1 ((A.matrix m).applyTo tr e)

def subst (A : Fields M V S) : E → E
  | .vector v => A.vector v
  | .scalar s => A.scalar s
  | .mul m tr e => A.matVec m tr (A.subst e)
  | .outer f es => .outer f (fun j => A.subst (es j))

end Fields

/-- The adjoint of one slot fixes that slot at the anchor and averages all other slots [TP4b:1908-1955]. -/
def outerAdjoint {r k : ℕ} (f : (Fin (r+1) → Fin k → ℝ) → ℝ)
    (es : Fin k → E) (bar : E) (j : Fin k) : E :=
  .outer (r := r) (k := k+1) (fun z => ∑ a : Fin (r+1),
    let perm := Equiv.swap (0 : Fin (r+1)) a
    z (perm 0) (Fin.last k) * slotPartial f a j (fun b l => z (perm b) l.castSucc))
    (Fin.snoc (α := fun _ => E) es bar)

/-- Reverse a row expression, adding all uses of each shared trainable before Q [defn:backpropagation]. -/
def pull (A : Fields M V S) : E → E → Fields M V S
  | .vector v, bar => { Fields.zero with vector := fun j => if j = v then bar else .const 0 }
  | .scalar s, bar => { Fields.zero with scalar := fun j => if j = s then bar.avg else .const 0 }
  | .mul m tr e, bar =>
    let x := A.subst e
    let localTerm : Fields M V S := { Fields.zero with matrix := fun j =>
      if j = m then (if tr then .tensor x bar else .tensor bar x) else .zero }
    Fields.combine (fun u => u 0 + u 1) ![localTerm, pull A e (A.matVec m (!tr) bar)]
  | .outer f es, bar =>
    Fields.combine (fun u => ∑ j, u j) (fun j =>
      pull A (es j) (outerAdjoint f (fun l => A.subst (es l)) bar j))

end TensorEngine.Programs.Mu
