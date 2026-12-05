import TensorEngine.Generated.TopKLimit
import TensorEngine.Proofs.Programs.Degenerate.Frozen
import TensorEngine.Proofs.CLT.IidVector
import TensorEngine.Proofs.CLT.VectorDelta

/-!
## Proof route (P420 Astra §2, P422 §2, P423 §1)

* Encode: the invariant is the MoE counterpart of BatchLimit.Cfg.tState_out. The
  netsor_relu_mlp_t_steps and adam_mlp_t_steps_executed bridges are templates, not
  theorems about this architecture or its fine scale.
* Frozen: work directly in the GenX coordinates behind Generated/Programs, not a second
  population recursion with unidentified pivots. A finite list of empirical parameter
  slots replaces a pinned-row V-statistic expansion. This simplification is for SGD.
* Restore: the moment-free master theorem supplies all polynomial test LLNs for the base
  and tangent columns. Generated/Limits (ordinary forward LLNs) and Generated/NonSmooth
  (piecewise/frozen LLNs under additional conditions) do not supply a reused-weight CLT.
* Early: fresh Gaussian readouts apply before training or after explicitly removing Q.
  gaussian_contrast_null_identity_holds can be used *after* proving variance positive;
  it does not prove positivity and strictness is not a conclusion of B6.
-/

open MeasureTheory Filter Topology
noncomputable section

namespace TensorEngine.TopKLimit.B6
open Programs

abbrev Vec (k : ℕ) := Fin k → ℝ
abbrev Slot := (k : ℕ) → Vec k → Vec k → ℝ

/-- Scalar arguments need only local bounds; row arguments need global polynomial bounds.
The derivative here acts on BOTH arguments (the product has the max norm). -/
def Regular (f : Slot) : Prop :=
  ∀ k (s : Vec k), ∃ δ > 0, ∃ C : ℝ, ∃ p : ℕ,
    ∀ x y : Vec k × Vec k, ‖x.1 - s‖ < δ → ‖y.1 - s‖ < δ →
    DifferentiableAt ℝ (Function.uncurry (f k)) x ∧
    ‖fderiv ℝ (Function.uncurry (f k)) x - fderiv ℝ (Function.uncurry (f k)) y‖ ≤
      C * (1 + ‖x.2‖ + ‖y.2‖)^p * ‖x-y‖

/-- One moment and one matrix instruction per slot (dummy instructions allow interleaving).
All labels name the ORIGINAL normalized Gaussian matrices, not copies per branch or per use. -/
structure Tape where
  M : ℕ
  K : ℕ
  mat : ℕ → Fin M
  tr : ℕ → Bool
  φ : Slot
  ψ : Slot
  regφ : Regular φ
  regψ : Regular ψ

namespace Tape
variable (p : Tape)
abbrev Draw (n : ℕ) := Idx p.M n → ℝ
def law (n : ℕ) := matsLaw p.M n
def star : Vec p.K := fun j => GenX.momStar p.mat p.tr (fun _ => 1) p.φ p.ψ p.K j
def clamp (f : Slot) (s : Vec p.K) : Slot := fun k _ z =>
  f k (fun i => if h : i.val < p.K then s ⟨i.val,h⟩ else 0) z
def atParam (n : ℕ) (W : p.Draw n) (s : Vec p.K) : Vec p.K := fun j =>
  GenX.momF (p.clamp p.ψ s)
    (GenX.gvarsT p.mat p.tr (GenX.xM (fun _ => 1) (p.clamp p.φ s) (p.clamp p.ψ s)) n p.K W) j
def live (n : ℕ) (W : p.Draw n) : Vec p.K := fun j =>
  GenX.momF p.ψ (GenX.gvarsT p.mat p.tr (GenX.xM (fun _ => 1) p.φ p.ψ) n p.K W) j
def fine (v : ∀ n, p.Draw n → Vec p.K) (n : ℕ) (W : p.Draw n) : Vec p.K :=
  fun j => Real.sqrt n * (v n W j - p.star j)
def fixed (n : ℕ) (W : p.Draw n) := p.atParam n W p.star
end Tape
end TensorEngine.TopKLimit.B6
