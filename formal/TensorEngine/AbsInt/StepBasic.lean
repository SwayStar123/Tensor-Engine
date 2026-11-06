/- The rule-free data of the step-t composition (`AbsInt/Step.lean`): the declared update, tensors at init and at
   step t, change certificates, the step node and its precondition. -/
import TensorEngine.AbsInt.Node
import TensorEngine.Rules.Values

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory

/-- The declared cumulative update: each parameter's k-th moment (exponent and constant), and the cross term of the
    changes of two tensors, by tensor index (p14 §6.1: mean and covariance bound neither a product of updated
    tensors, which needs order 4, nor the energy of a sum of two changes, which needs their cross term). -/
structure UpdateDecl where
  moment : String → ℕ → Option (Exp × ℝ)
  cross : ℕ → ℕ → Option (Exp × ℝ)

/-- The update's entries: parameter `p` at `N` has `size p N` entries, entry `j` of the draw `ω` being `val p N ω j`. -/
structure Update (Ω : Type*) where
  size : String → ℝ → ℕ
  val : String → ℝ → Ω → ℕ → ℝ

/-- A tensor at init (`v0`) and at step t (`vt`), of size `dim`. -/
structure Tensor (Ω : Type*) where
  dim : ℝ → ℕ
  v0 : ℝ → Ω → ℕ → ℝ
  vt : ℝ → Ω → ℕ → ℝ

/-- Tensor `i` of the init network `X0` and the step-t network `X`. -/
def Tensor.of {Ω : Type*} (X0 X : Net Ω) (i : ℕ) : Tensor Ω := ⟨X0.dim i, X0.val i, X.val i⟩

/-- A change certificate: the change's exponent per engine channel (shared, local, prop, prop_grown; `none`: none),
    the moment order `k` it bounds, explicit constants and threshold, and stated assumptions. -/
structure DCert where
  chans : Option Exp × Option Exp × Option Exp × Option Exp
  order : ℕ
  hi : ℝ
  lo : Option ℝ
  N0 : ℝ
  stated : List String

/-- A tensor's step-t certificate: init and change. -/
abbrev StepCert := Cert × DCert

/-- Its exponents as the engine's `ChangeVal`. -/
def StepCert.val (c : StepCert) : ChangeVal := (c.1.exp, c.2.chans)

/-- Whether the change is nonzero in some channel. -/
def DCert.changed (c : DCert) : Bool :=
  c.chans.1.isSome || c.chans.2.1.isSome || c.chans.2.2.1.isSome || c.chans.2.2.2.isSome

variable {Ω : Type*}

/-- An op at step t: its init node, the op executed with the weights `W0 + U` (`execT U`), the moment order its
    change certificate bounds, the order `needs` each changed input's certificate and its live parameter's declared
    update must have (pinned by its kind's precondition), its change's constant map (`none`: no constants for
    these inputs), and the condition its change rule lacks at a moment order (`orderGap`; `none`: the rule holds
    there), which makes the transfer UNKNOWN at the node's order. -/
structure StepNode (Ω : Type*) extends Node Ω where
  execT : Update Ω → ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ
  order : ℕ
  needs : ℕ
  κΔ : UpdateDecl → List StepCert → Option (ℝ × Option ℝ × ℝ)
  orderGap : ℕ → Option String := fun _ => none

variable [MeasurableSpace Ω]

/-- A precondition at step t, on the ray, the interpretation of the stated assumptions, the sources' σ-algebras, the
    declaration, the node, the law, the update, its inputs (with their tensor indices) and its output's size. -/
abbrev StepPrecond (Ω : Type*) [MeasurableSpace Ω] :=
  Finset String → (String → ℝ) → (String → Prop) → (String → ℝ → MeasurableSpace Ω) → UpdateDecl → StepNode Ω →
    Measure Ω → Update Ω → List (ℕ × Tensor Ω) → (ℝ → ℕ) → Prop

end TensorEngine.AbsInt
