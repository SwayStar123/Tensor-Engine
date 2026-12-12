import TensorEngine.Proofs.RankFree.Program

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.RankFree

/-- Locally uniform polynomial growth in the row, with the scalars in a closed cube. -/
def Growth {k l : ℕ} (p : ℕ) (f : Kernel k l) (θ : Row l) : Prop :=
  ∃ ρ > 0, ∃ A ≥ 0, ∀ u a, ‖a - θ‖ ≤ ρ → |f (u, a)| ≤ A * (1 + ‖u‖) ^ p

/-- Joint oscillation dominated by Borel polynomial envelopes vanishing in L¹. -/
def Oscillation {k l : ℕ} (p : ℕ) (f : Kernel k l) (μ : Measure (Row k)) (θ : Row l) : Prop :=
  ∃ ρ > 0, ∃ A ≥ 0, ∃ D : ℝ → Row k → ℝ,
    (∀ r ∈ Set.Ioc 0 ρ, Measurable (D r) ∧ ∀ u, 0 ≤ D r u ∧ D r u ≤ A * (1 + ‖u‖) ^ p) ∧
    Tendsto (fun r => ∫ u, D r u ∂μ) (𝓝[>] 0) (𝓝 0) ∧
    ∀ᵐ u ∂μ, ∀ r ∈ Set.Ioc 0 ρ, ∀ v a, ‖v - u‖ ≤ r → ‖a - θ‖ ≤ r →
      |f (v, a) - f (u, θ)| ≤ D r u

/-- Local continuity in integrated oscillation, with a specified growth degree. -/
def HCont {k l : ℕ} (p : ℕ) (f : Kernel k l) (μ : Measure (Row k)) (θ : Row l) : Prop :=
  Measurable f ∧ Growth p f θ ∧ Oscillation p f μ θ

variable {M K L : ℕ} (P : Program M K L)

/-- Joint regularity at each gate's regression-law limit. -/
def Program.gateCont (p : ℕ → ℕ) : Prop :=
  ∀ k < K, HCont (p k) (P.φ k) (P.law k) (fun l => P.star k l)

/-- Moment kernels use (H-cont); scalar maps need only be Borel and continuous at the limit. -/
def Program.scalarCont (p : ℕ → ℕ) : Prop :=
  ∀ l < L, match P.scalar l with
  | .inl f => HCont (p l) f (P.law (P.stage l)) (fun a => P.star (P.stage l) a)
  | .inr f => Measurable f ∧ ContinuousAt f (fun a => P.star (P.stage l) a)

/-- All three conclusions of the frozen transfer, for the given terminal test. -/
def Program.transfer (I : RatePred) (f : Kernel K (count L P.stage K)) : Prop :=
  P.frozenCv I K ∧ P.scalarCv I K ∧ P.testCv I K f

/-- All-degree (H-cont) conclusion, including the same-matrix frozen coupling. -/
def Program.allDegree (I : RatePred) : Prop :=
  P.frozenCv I K ∧ P.scalarCv I K ∧
    ∀ p f, HCont p f (P.law K) (fun l => P.star K l) → P.testCv I K f

end TensorEngine.Programs.RankFree
