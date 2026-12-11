-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.LipDeterministic

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M K L : ℕ} (P : Program M K L)

lemma fixed_concentration {ρ B : ℝ} (hρ : 0 < ρ) (hB : 0 < B)
    (h : ∀ n > 0, ∀ k < K, ∀ a : Row L, ‖a - (fun l : Fin L => P.star K l)‖ ≤ ρ →
      ∀ W ∈ opEvent M n, ∀ V ∈ opEvent M n,
        euclid (GenX.colOf (P.fixedRows a (k + 1) n W) k) ≤ B * √(n : ℝ) ∧
        euclid (GenX.colOf (P.fixedRows a (k + 1) n W) k -
          GenX.colOf (P.fixedRows a (k + 1) n V) k) ≤ B * euclid (W - V)) :
    ∀ k < K, ∀ r > 0, ∃ T > 0, ∃ D > 0, ∃ c > 0, ∀ n ≥ 1, ∀ a : Row L,
      ‖a - (fun l : Fin L => P.star K l)‖ ≤ ρ →
      matsLaw M n {W | W ∈ opEvent M n ∧ T < mom (2 * r) (GenX.colOf (P.fixedRows a (k + 1) n W) k)} ≤
        ENNReal.ofReal (D * Real.exp (-c * (n : ℝ) ^ (1 / (r : ℝ)))) := by
  sorry

end TensorEngine.Programs.RankFree
