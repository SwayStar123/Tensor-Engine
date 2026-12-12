import TensorEngine.Proofs.BorelFeedback.Population
import TensorEngine.Proofs.BorelFeedback.ScalarInstructions
import TensorEngine.Proofs.Programs.Measurable.IdentifyRow

open Finset Filter MeasureTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (limLaw zRow)

variable {M L K : ℕ} {P : Program M L}

/-- The two kinds of scalar instruction in the frozen law's recursion. -/
def FrozenScalarRecursion (P : Program M L) (K : ℕ) : Prop :=
  ∀ j, let t := (P.pop K).θ
    t j = match P.scalar j with
      | .map Φ => Φ (prior j t)
      | .moment ψ => ∫ u, ψ (u, prior j t) ∂(limLaw P.mat P.tr 1 P.freeze 1 (P.time j))

lemma scalar_recursion_frozen (htime : ∀ j, P.time j ≤ K) : FrozenScalarRecursion P K := by
  intro j
  have ht := htime j
  have hj (i : Fin j.val) : P.time (Fin.castLT i (i.isLt.trans j.isLt)) ≤ P.time j :=
    P.ordered (by exact i.isLt.le)
  have hprior : prior j (P.pop K).θ = prior j (P.pop (P.time j)).θ := by
    funext i
    exact population_scalar_preserved P _ (hj i) ht
  simp only [population_scalar_preserved P j le_rfl ht, hprior, ← pop_eq_frozen P]
  exact population_instruction (P := P) j rfl

lemma frozen_tp3_law (hm : ∀ k < K, Measurable (P.freeze k)) :
    limLaw P.mat P.tr 1 P.freeze 1 K =
      (stdPi K).map (zRow P.mat P.tr 1 P.freeze 1 K) := by
  have hz : ∀ k ≤ K, zRow P.mat P.tr 1 (clipFrozen P K) 1 k = zRow P.mat P.tr 1 P.freeze 1 k := by
    intro k hk
    induction k with
    | zero => rfl
    | succ k ih =>
      simp only [zRow, ih (Nat.le_of_succ_le hk), limLaw_clipFrozen P K k (Nat.le_of_succ_le hk)]
      rw [stepRow_congr_prefix _ P.mat P.tr (f := clipFrozen P K) (g := P.freeze)
        (fun a ha => if_pos (ha.trans_lt hk))]
  rw [← limLaw_clipFrozen P K K le_rfl, Programs.Measurable.limLaw_eq_map_zRow (measurable_clipFrozen hm), hz K le_rfl]

/-- The frozen law equals the `zRow` pushforward; it and the scalar recursion use Lean’s total integrals.
Borel, polynomially bounded frozen inputs and moment slices (in particular under `Standing`)
give the TP3 Z and ordinary moment interpretation. -/
theorem borel_feedback_identification (htime : ∀ j, P.time j ≤ K)
    (hm : ∀ k < K, Measurable (P.freeze k)) :
    (∀ k ≤ K, (P.pop k).law = limLaw P.mat P.tr 1 P.freeze 1 k) ∧
    (P.pop K).law = (stdPi K).map (zRow P.mat P.tr 1 P.freeze 1 K) ∧
    FrozenScalarRecursion P K :=
  ⟨fun k _ => pop_eq_frozen P k, (pop_eq_frozen P K).trans (frozen_tp3_law hm),
    scalar_recursion_frozen htime⟩

end TensorEngine.BorelFeedback
