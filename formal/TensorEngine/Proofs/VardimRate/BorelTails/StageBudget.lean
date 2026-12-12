import TensorEngine.Proofs.VardimRate.BorelTails.Prefix

open Filter MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ} (A : Design mat tr σ φ θ)
    (H : TailScale) (G : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop) (R X : ℕ → ℝ → ℝ)

/-- At zero stages use exact relations and at positive stages use test-specific, past-measurable good events. -/
structure StageBudget (k : ℕ) : Prop where
  monotoneRow : ∀ j, Monotone (R j)
  monotoneInput : ∀ j, Monotone (X j)
  step : ∃ L > (0 : ℝ), ∀ r ≥ 1, r ≤ L * R k r ∧
    (∀ j < k, mat j = mat k → tr j = tr k → R j r ≤ L * R k r) ∧
    (∀ j < k, mat j = mat k → tr j ≠ tr k → X j r ≤ L * R k r)
  gate : ∀ K > (0 : ℝ), ∃ L > (0 : ℝ), ∀ r ≥ 1, ∀ u : Fin (k+1) → ℝ,
    (∀ j, |u j| ≤ K * R j r) → |inp σ φ (k+1) (k+1) u| ≤ L * X (k+1) r
  gramTests : ∀ j ≤ k, ∀ l ≤ k, cls mat tr j = cls mat tr l →
    G k (fun u => inp σ φ k j u * inp σ φ k l u)
  cross : ∀ t < k, cls mat tr t = oppClass mat tr k → ∀ j ≤ k, cls mat tr j = cls mat tr k →
    G k (fun u => eg u t * inp σ φ k j u)
  max_leverage : ∀ c > (0 : ℝ), Cheap A H fun z => Limits.weightLaw (A.N z) k
    {E | ∃ j < k, cls mat tr j = oppClass mat tr k ∧
      ∃ i : Fin (A.N z), c * A.r z (A.oOut k) ≤ (X j (1 + ‖E i‖)) ^ 2}

/-- At prefix zero the first gate is a deterministic constant with its declared input envelope. -/
def SeedEnvelope (σ : ℕ → ℝ) (φ : (j : ℕ) → (Fin j → ℝ) → ℝ) (X : ℕ → ℝ → ℝ) : Prop :=
  ∃ K > (0 : ℝ), |inp σ φ 0 0 Fin.elim0| ≤ K * X 0 1

end TensorEngine.Programs.Measurable
