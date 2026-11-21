import TensorEngine.Proofs.VardimReal.Coupled

noncomputable section

namespace TensorEngine.VardimRate

open VardimReal

variable {C : Type}

/-- The class test applied to the shipped rectangular evaluator. -/
abbrev executedAverage [DecidableEq C] (S : Spec C) (n : C → ℕ) {T : ℕ} (c : C)
    (ψ : (Fin T → ℝ) → ℝ) (W : WIdx S n → ℝ) : ℝ :=
  empiricalAverage S n (execute S n W T) c ψ

variable [Fintype C] [Nonempty C]

/-- The common scale in P72 Definition 1. -/
def profileMinimum (n : C → ℕ) : ℕ := Finset.univ.inf' Finset.univ_nonempty n

/-- Aspect coordinates in the normalization with smallest class of size one. -/
def minimumRatios (n : C → ℕ) (c : C) : ℝ := (n c : ℝ) / profileMinimum n

end TensorEngine.VardimRate
