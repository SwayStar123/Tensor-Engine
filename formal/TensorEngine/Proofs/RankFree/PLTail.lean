-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.PLIdentification

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M K L : ℕ} (P : Program M K L)

lemma clamped_exec_agrees {ρ : ℝ} (hρ : 0 < ρ) {n : ℕ} (hn : 0 < n) (W : Draw M n)
    (hs : ∀ l < L, |(P.clamped ρ).emp ((P.clamped ρ).rows K n W) l - P.star K l| ≤ ρ) :
    (P.clamped ρ).rows K n W = P.rows K n W := by
  sorry

lemma unclamp_tails (p : ℕ) {ρ : ℝ} (hρ : 0 < ρ) (Q : Program M K L) (hQ : Q = P.clamped ρ)
    (hagree : ∀ n > 0, ∀ W : Draw M n,
      (∀ l < L, |Q.emp (Q.rows K n W) l - P.star K l| ≤ ρ) → Q.rows K n W = P.rows K n W)
    (hscalar : ∀ l : Fin L, Stretched (beta K p p) fun n =>
      matsLaw M n {W | ρ ≤ |Q.emp (Q.rows K n W) l - P.star K l|})
    (hmom : ∀ k < K, ∀ r > 0, Stretched (beta K p (2 * r - 1)) fun n =>
      matsLaw M n {W | (∫ u, |eg u k| ^ (2 * r) ∂P.law K) + 1 < mom (2 * r) (GenX.colOf (Q.rows K n W) k)}) :
    ∀ k < K, ∀ r > 0, Stretched (min (beta K p p) (beta K p (2 * r - 1))) fun n =>
      matsLaw M n {W | (∫ u, |eg u k| ^ (2 * r) ∂P.law K) + 1 < mom (2 * r) (GenX.colOf (P.rows K n W) k)} := by
  sorry

lemma stretched_moments_fast (p : ℕ)
    (h : ∀ k < K, ∀ r > 0, Stretched (min (beta K p p) (beta K p (2 * r - 1))) fun n =>
       matsLaw M n {W | (∫ u, |eg u k| ^ (2 * r) ∂P.law K) + 1 < mom (2 * r) (GenX.colOf (P.rows K n W) k)}) :
    P.momBdd .fast Set.univ K := by
  sorry

end TensorEngine.Programs.RankFree
