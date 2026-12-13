import TensorEngine.Proofs.BorelFeedback.Master

open Filter MeasureTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

variable {M L K : ℕ} {P : Program M L}

/-- The same program with other G-instruction inputs. -/
def Program.withInput (P : Program M L)
    (φ' : (k : ℕ) → Row k × ({j : Fin L // P.time j ≤ k} → ℝ) → ℝ) : Program M L :=
  { P with φ := φ' }

variable {φ' : (k : ℕ) → Row k × ({j : Fin L // P.time j ≤ k} → ℝ) → ℝ}

example {k : ℕ} (μ : Measure (Row k)) (t : Row L) : (P.withInput φ').popScalars μ t = P.popScalars μ t := by
  unfold Program.popScalars Program.lawFold
  rfl
example {k : ℕ} (μ : Measure (Row k)) (t : Row L) : (P.withInput φ').popScalars μ t = P.popScalars μ t := by
  simp only [Program.popScalars, Program.lawFold, Program.withInput]
example {k : ℕ} (μ : Measure (Row k)) (t : Row L) : (P.withInput φ').popScalars μ t = P.popScalars μ t := by
  cases P
  rfl

/-- Inputs agreeing on the frozen population scalars give the same population. -/
lemma pop_withInput (h : ∀ k < K, ∀ u, (P.withInput φ').input k u (P.pop k).θ = P.input k u (P.pop k).θ) :
    ∀ k ≤ K, (P.withInput φ').pop k = P.pop k := by
  intro k
  induction k with
  | zero =>
    intro _
    simp only [Program.pop, Program.evolve]
    rfl
  | succ k ih =>
    intro hk
    have hold := ih (by omega)
    have hg := h k (by omega)
    simp only [Program.pop, Program.evolve] at hold ⊢
    rw [hold]
    have hg' : ∀ u, (P.withInput φ').input k u (P.evolve 1 1 P.input (fun {k} μ t => P.popScalars μ t) k).θ =
        P.input k u (P.evolve 1 1 P.input (fun {k} μ t => P.popScalars μ t) k).θ := hg
    simp only [hg']
    rfl

end TensorEngine.BorelFeedback
