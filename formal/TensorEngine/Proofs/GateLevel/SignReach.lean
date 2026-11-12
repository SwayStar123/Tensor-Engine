/- A sign reach cuts a null point with probability at most the sum of its tests' levels. -/
import TensorEngine.Proofs.GateLevel.SignTail
open MeasureTheory ProbabilityTheory Matrix
namespace TensorEngine.GateLevel

theorem sign_reach_level : TensorEngine.sign_reach_level_identity := by
  intro Ω _ _ n g A count kk ℓ hA hind hhalf hcount hℓ
  have hnn : ∀ j, 0 ≤ ℓ j := fun j =>
    le_trans (div_nonneg (Finset.sum_nonneg fun r _ => Nat.cast_nonneg _) (by positivity)) (hℓ j)
  have hset : {ω | ∃ j, kk j ≤ count j ω} = ⋃ j, {ω | kk j ≤ count j ω} := by
    ext ω
    simp
  rw [hset, ENNReal.ofReal_sum_of_nonneg fun j _ => hnn j]
  refine (measure_iUnion_fintype_le _ _).trans (Finset.sum_le_sum fun j _ => ?_)
  exact (sign_tail_domination n (kk j) (A j) (count j) (hA j) (hind j) (hhalf j) (hcount j)).trans
    (ENNReal.ofReal_le_ofReal (hℓ j))

end TensorEngine.GateLevel
