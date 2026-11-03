import TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep.Check.Quad4
import TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep.Quadrature

/-! Soundness of the two-step certificate's checker: a channel whose Bool checks pass encloses the Gaussian
expectations of the integrands its program computes, for every parameter vector in the box. -/

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance.TwoStep.Check

open TensorEngine.LearningRateTransfer.Instance.Window.Check

/-- The main part's real parameters at original parameters ρ: the prelude's outputs (its input x read as 0), then
`ys`. -/
def Split.args (sp : Split) (ρ : ℕ → ℝ) (ys : List ℝ) : ℕ → ℝ :=
  params (sp.preOuts.map (fun k => denote sp.pre k ρ 0) ++ ys)

/-- Slots ks of p compute the integrands gs times φ(x)φ(y), with x the input and y the parameter vector `ρ y`. -/
def Computes2 (p : List Instr) (ks : List ℕ) (ρ : ℝ → ℕ → ℝ) (gs : List (ℝ × ℝ → ℝ)) : Prop :=
  List.Forall₂ (fun k (g : ℝ × ℝ → ℝ) => ∀ x y, denote p k (ρ y) x =
    g (x, y) * (gaussianPDFReal 0 1 x * gaussianPDFReal 0 1 y)) ks gs

/-- A channel over [0, 8] certified by `chunkOk1` encloses ∫ g dγ for every parameter vector ρ in the box and all
even continuous g with |g x| ≤ 32 (1 + x²) whose products with φ the main part's output slots compute at the
prelude's outputs (the tail 2^−32 of `gauss2`). -/
def ChannelSound : Prop :=
  ∀ (sp : Split) (box : List Ival) (ch : Channel), Channel.Ok4 sp box ch → ∀ ρ : ℕ → ℝ, InBox box ρ →
    ∀ gs : List (ℝ → ℝ), (∀ g ∈ gs, Continuous g ∧ (∀ x, g (-x) = g x) ∧ ∀ x, |g x| ≤ 32 * (1 + x ^ 2)) →
      Computes sp.main sp.outs (sp.args ρ []) gs →
      List.Forall₂ (fun g (I : Ival) => I.Mem (∫ x, g x ∂γ)) gs ch.total

/-- A channel of the plane certified by `chunkOk2` encloses ∫ g d(γ ⊗ γ) for every parameter vector ρ in the box
and all continuous g with g(−w) = g(w) and |g(x, y)| ≤ 32 (1 + x² + y²) whose products with φ(x)φ(y) the main
part's output slots compute, x its input and y its parameter after the prelude's outputs. -/
def Channel2Sound : Prop :=
  ∀ (sp : Split) (box : List Ival) (ch : Channel2), ch.Ok sp box → ∀ ρ : ℕ → ℝ, InBox box ρ →
    ∀ gs : List (ℝ × ℝ → ℝ),
      (∀ g ∈ gs, Continuous g ∧ (∀ w, g (-w) = g w) ∧ ∀ w, |g w| ≤ 32 * (1 + w.1 ^ 2 + w.2 ^ 2)) →
      Computes2 sp.main sp.outs (fun y => sp.args ρ [y]) gs →
      List.Forall₂ (fun g (I : Ival) => I.Mem (∫ w, g w ∂(γ.prod γ))) gs ch.total

end TensorEngine.LearningRateTransfer.Instance.TwoStep.Check
