/- The operator-norm event of the one-step bound: all L hidden blocks of the network (the program's matrices
   0, ..., L - 1) have ‖W_l/√n‖ ≤ 8 except with probability ≤ L (81 e^(-8))^n → 0 (union bound over the blocks). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Stability.OpNorm
import TensorEngine.Proofs.ResidualLimit.ExecProg

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.ResNet

open TensorEngine.Programs

theorem blocks_opNorm_bad_le (L n : ℕ) :
    matsLaw (L + 3) n {Ws | ¬ ∀ l, l < L → Stab.OpNormLe (fun i j => rW0 L Ws l i j / Real.sqrt n) 8}
      ≤ ENNReal.ofReal (L * (81 * Real.exp (-8)) ^ n) := by
  have hsub : {Ws : Idx (L + 3) n → ℝ | ¬ ∀ l, l < L → Stab.OpNormLe (fun i j => rW0 L Ws l i j / Real.sqrt n) 8}
      ⊆ ⋃ l : Fin L, {Ws | ¬ Stab.OpNormLe (fun i j => blk Ws ⟨l, by omega⟩ i j / Real.sqrt n) 8} := by
    intro Ws hWs
    simp only [Set.mem_setOf_eq, not_forall] at hWs
    obtain ⟨l, hl, hbad⟩ := hWs
    simp only [Set.mem_iUnion, Set.mem_setOf_eq]
    refine ⟨⟨l, hl⟩, ?_⟩
    rwa [rW0_eq L Ws hl] at hbad
  calc matsLaw (L + 3) n _ ≤ matsLaw (L + 3) n (⋃ l : Fin L, {Ws | ¬ Stab.OpNormLe
          (fun i j => blk Ws ⟨l, by omega⟩ i j / Real.sqrt n) 8}) := measure_mono hsub
    _ ≤ ∑ l : Fin L, matsLaw (L + 3) n {Ws | ¬ Stab.OpNormLe (fun i j => blk Ws ⟨l, by omega⟩ i j / Real.sqrt n) 8} :=
        measure_iUnion_fintype_le _ _
    _ ≤ ∑ _l : Fin L, ENNReal.ofReal ((81 * Real.exp (-8)) ^ n) :=
        Finset.sum_le_sum fun l _ => Stab.opNorm_bad_le (L + 3) ⟨l, by omega⟩ n
    _ = ENNReal.ofReal (L * (81 * Real.exp (-8)) ^ n) := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
          ENNReal.ofReal_mul (Nat.cast_nonneg L), ENNReal.ofReal_natCast]

theorem blocks_opNorm_tendsto (L : ℕ) :
    Tendsto (fun n => matsLaw (L + 3) n
      {Ws | ¬ ∀ l, l < L → Stab.OpNormLe (fun i j => rW0 L Ws l i j / Real.sqrt n) 8}) atTop (𝓝 0) := by
  have hr0 : 0 ≤ 81 * Real.exp (-8) := by positivity
  have hpow : Tendsto (fun n : ℕ => ENNReal.ofReal (L * (81 * Real.exp (-8)) ^ n)) atTop (𝓝 0) := by
    have h := ENNReal.tendsto_ofReal ((tendsto_pow_atTop_nhds_zero_of_lt_one hr0 Stab.eighty_one_exp_lt_one).const_mul (L : ℝ))
    simpa using h
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hpow (fun _ => zero_le)
    fun n => blocks_opNorm_bad_le L n

end TensorEngine.Programs.ResNet
