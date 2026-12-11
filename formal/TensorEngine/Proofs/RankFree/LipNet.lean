-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.LipConcentration

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M K L : ℕ} (P : Program M K L)

lemma uniform_cube_moments {ρ B : ℝ} (hρ : 0 < ρ) (hB : 0 < B)
    (hsingle : ∀ k < K, ∀ r > 0, ∃ T > 0, ∃ D > 0, ∃ c > 0, ∀ n ≥ 1, ∀ a : Row L,
      ‖a - (fun l : Fin L => P.star K l)‖ ≤ ρ →
      matsLaw M n {W | W ∈ opEvent M n ∧ T < mom (2 * r) (GenX.colOf (P.fixedRows a (k + 1) n W) k)} ≤
        ENNReal.ofReal (D * Real.exp (-c * (n : ℝ) ^ (1 / (r : ℝ)))))
    (hδ : ∀ n > 0, ∀ k < K, ∀ a b : Row L, ‖a - (fun l : Fin L => P.star K l)‖ ≤ ρ →
      ‖b - (fun l : Fin L => P.star K l)‖ ≤ ρ → ∀ W ∈ opEvent M n,
      euclid (GenX.colOf (P.fixedRows a (k + 1) n W) k -
        GenX.colOf (P.fixedRows b (k + 1) n W) k) ≤ B * √(n : ℝ) * ‖a - b‖) :
    ∀ k < K, ∀ r > 0, ∃ T : ℝ, Rate.FastRate fun n =>
      matsLaw M n {W | ∃ a : Row L, ‖a - (fun l : Fin L => P.star K l)‖ ≤ ρ ∧
        T < mom (2 * r) (GenX.colOf (P.fixedRows a (k + 1) n W) k)} := by
  sorry

lemma substitute_empirical_scalars {ρ : ℝ} (hρ : 0 < ρ) {k : ℕ} (hk : k < K)
    (hs : P.scalarCv Rate.FastRate k)
    (huni : ∀ r > 0, ∃ T : ℝ, Rate.FastRate fun n =>
      matsLaw M n {W | ∃ a : Row L, ‖a - (fun l : Fin L => P.star K l)‖ ≤ ρ ∧
        T < mom (2 * r) (GenX.colOf (P.fixedRows a (k + 1) n W) k)}) :
    ∀ r > 0, Mode.fast.bdd fun n W => mom (2 * r) (GenX.colOf (P.rows (k + 1) n W) k) := by
  sorry

end TensorEngine.Programs.RankFree
