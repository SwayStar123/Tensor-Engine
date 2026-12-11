-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.Empirical

open MeasureTheory Finset
open scoped InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

/-- Equations (2.18)–(2.19), including the full Gram blocks and all live terminal moments. -/
def ApproxEquations (ρ : C → ℝ) (θ : P.Params) (δ : ℝ) : Prop :=
  (∀ t, ∀ r ∈ insert t (P.same t), ∀ s ∈ insert t (P.same t),
    |(∑ i ∈ insert t (P.same t), (if i ≤ r then θ.a r i else 0) *
        (if i ≤ s then θ.a s i else 0)) -
      P.spec.hatScale ρ t * P.rowMean (P.spec.inputClass t)
        (fun z => P.rowH θ z r * P.rowH θ z s)| ≤ δ) ∧
  (∀ j : Fin P.T, P.keptMoment j →
    |θ.mu j - P.rowMean (P.spec.momentClass j) (fun z => P.rowMoment θ z j)| ≤ δ)

theorem hatMatrix_mem (r s : Fin P.T) :
    s ∈ insert r (P.same r) ↔ s ≤ r ∧ P.spec.sameClass r s := by
  simp only [same,mem_insert,mem_filter,mem_univ,true_and]
  constructor
  · rintro (rfl | ⟨hlt,hc⟩)
    · exact ⟨le_rfl,rfl,rfl⟩
    · exact ⟨hlt.le,hc⟩
  · rintro ⟨hle,hc⟩
    rcases lt_or_eq_of_le hle with h|rfl
    · exact Or.inr ⟨h,hc⟩
    · exact Or.inl rfl

end TensorEngine.VardimReal.BetaStar.Program
