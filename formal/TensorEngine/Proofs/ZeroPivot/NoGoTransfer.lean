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

lemma popScalars_congr {P P' : Program M L} (ht : P'.time = P.time) (hs : HEq P'.scalar P.scalar)
    {k : ℕ} (μ : Measure (Row k)) (t : Row L) : P'.popScalars μ t = P.popScalars μ t := by
  obtain ⟨m, r, T, o, s, f⟩ := P
  obtain ⟨m', r', T', o', s', f'⟩ := P'
  dsimp only at ht hs
  subst ht
  cases hs
  rfl

lemma popScalars_withInput {k : ℕ} (μ : Measure (Row k)) (t : Row L) :
    (P.withInput φ').popScalars μ t = P.popScalars μ t :=
  popScalars_congr rfl HEq.rfl μ t

/-- Inputs agreeing on the frozen population scalars give the same population. -/
lemma pop_withInput (h : ∀ k < K, ∀ u, (P.withInput φ').input k u (P.pop k).θ = P.input k u (P.pop k).θ) :
    ∀ k ≤ K, (P.withInput φ').pop k = P.pop k := by
  intro k
  induction k with
  | zero =>
    intro _
    simp only [Program.pop, Program.evolve, popScalars_withInput]
  | succ k ih =>
    intro hk
    have hold := ih (by omega)
    have hg := h k (by omega)
    simp only [Program.pop, Program.evolve] at hold ⊢
    rw [hold]
    have hg' : ∀ u, (P.withInput φ').input k u (P.evolve 1 1 P.input (fun {k} μ t => P.popScalars μ t) k).θ =
        P.input k u (P.evolve 1 1 P.input (fun {k} μ t => P.popScalars μ t) k).θ := hg
    simp only [hg', popScalars_withInput]
    rfl

end TensorEngine.BorelFeedback
