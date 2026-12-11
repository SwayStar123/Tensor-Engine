-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.TransferDefs
import TensorEngine.Proofs.Programs.Measurable.RankStability

open MeasureTheory Finset
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M K L : ℕ} (P : Program M K L)

lemma frozen_poly (S : Set ℕ) (h : P.Mixed S) (k : ℕ) :
    Measurable (P.frozen K k) ∧ Measurable.PolyBounded (P.frozen K k) := by
  sorry

/-- The frozen master and zero-stability estimates needed by the good/bad row split. -/
structure Program.FrozenStats (k : ℕ) : Prop where
  moments : Measurable.PolyMoments (P.law k)
  average : ∀ f : Row k → ℝ, Measurable f → Measurable.PolyBounded f →
    Conv Rate.FastRate (fun n W => avg fun i => f (P.frozenRows k n W i)) (∫ u, f u ∂P.law k)
  nullRows : ∀ B : Set (Row k), MeasurableSet B → P.law k B = 0 →
    Rate.FastRate fun n => matsLaw M n {W | ∃ i, P.frozenRows k n W i ∈ B}

lemma frozen_stats {k : ℕ} (hk : k ≤ K)
    (hpoly : ∀ a, Measurable (P.frozen K a) ∧ Measurable.PolyBounded (P.frozen K a)) :
    P.FrozenStats k := by
  sorry

end TensorEngine.Programs.RankFree
