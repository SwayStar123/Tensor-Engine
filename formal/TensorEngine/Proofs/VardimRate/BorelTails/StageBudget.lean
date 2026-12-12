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
  integrable : ∀ f, Measurable f → G (k+1) f → Integrable f (limLaw mat tr σ φ θ (k+1))
  residual : Integrable (fun u => resStar mat tr σ φ (limLaw mat tr σ φ θ k) u ^ 2)
    (limLaw mat tr σ φ θ k)
  step : ∃ L > (0 : ℝ), ∀ r ≥ 1, r ≤ L * R k r ∧
    (∀ j < k, mat j = mat k → tr j = tr k → R j r ≤ L * R k r) ∧
    (∀ j < k, mat j = mat k → tr j ≠ tr k → X j r ≤ L * R k r)
  gate : ∀ K > (0 : ℝ), ∃ L > (0 : ℝ), ∀ r ≥ 1, ∀ u : Fin (k+1) → ℝ,
    (∀ j, |u j| ≤ K * R j r) → |inp σ φ (k+1) (k+1) u| ≤ L * X (k+1) r
  grammar : ∀ j ≤ k, ∀ l ≤ k, cls mat tr j = cls mat tr l →
    G k (fun u => inp σ φ k j u * inp σ φ k l u)
  cross : ∀ t < k, cls mat tr t = oppClass mat tr k → ∀ j ≤ k, cls mat tr j = cls mat tr k →
    G k (fun u => eg u t * inp σ φ k j u)
  clip : ∀ f, G (k+1) f → ∀ K > (0 : ℝ), ∃ Y : (Fin (k+1) → ℝ) → ℝ, Measurable Y ∧
    (∀ z, 0 ≤ Y z) ∧ Integrable Y (Programs.stdPi (k+1)) ∧
    (∃ C > (0 : ℝ), ∃ c > (0 : ℝ), ∀ t ≥ 0,
      Programs.stdPi (k+1) {z | t < Y z} ≤ ENNReal.ofReal (C * Real.exp (-(c * H.eval t)))) ∧
    ∀ (e u : Fin (k+1) → ℝ),
      (∀ j, |u j| ≤ K * R j (1 + ‖e‖)) → |f u| ≤ Y e
  zero : ∀ f, G (k+1) f →
    G k (fun u => f (zeroRow (mat := mat) (tr := tr) (σ := σ) (φ := φ) (limLaw mat tr σ φ θ k) u))
  max_leverage : ∀ c > (0 : ℝ), Cheap A H fun z => Limits.weightLaw (A.N z) k
    {E | ∃ j < k, cls mat tr j = oppClass mat tr k ∧
      ∃ i : Fin (A.N z), c * A.r z (A.oOut k) ≤ (X j (1 + ‖E i‖)) ^ 2}

/-- At prefix zero the first gate is a deterministic constant with its declared input envelope. -/
def SeedEnvelope (_ : Design mat tr σ φ θ) (X : ℕ → ℝ → ℝ) : Prop :=
  ∃ K > (0 : ℝ), |inp σ φ 0 0 Fin.elim0| ≤ K * X 0 1

end TensorEngine.Programs.Measurable
