import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import TensorEngine.Proofs.Programs.Rate.Fast
import TensorEngine.Proofs.Programs.Stability.OpNorm
import TensorEngine.Proofs.RankFree.Program

open MeasureTheory Finset Filter Topology
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

variable {M K L : ℕ} (P : Program M K L)

lemma geometric_fast {q : ℝ} (hq : 0 < q) (hq' : q < 1) :
    Rate.FastRate fun n => ENNReal.ofReal (q ^ n) := by
  intro s
  have hb : 0 < -Real.log q := neg_pos.mpr (Real.log_neg hq hq')
  have ht := (tendsto_rpow_mul_exp_neg_mul_atTop_nhds_zero (s : ℝ) (-Real.log q) hb).comp
    (tendsto_natCast_atTop_atTop (R := ℝ))
  have heq (n : ℕ) : Real.exp (-(-Real.log q) * (n : ℝ)) = q ^ n := by
    rw [neg_neg, mul_comm, Real.exp_nat_mul, Real.exp_log hq]
  have hev : ∀ᶠ n : ℕ in atTop, (n : ℝ) ^ s * q ^ n < 1 := by
    simpa only [Function.comp_apply, Real.rpow_natCast, heq] using
      ht.eventually (Iio_mem_nhds (by norm_num : (0 : ℝ) < 1))
  obtain ⟨N, hN⟩ := eventually_atTop.1 hev
  obtain ⟨C, hC, hbelow⟩ := Rate.FastRate.below N s
  refine ⟨C + 1, ENNReal.add_ne_top.2 ⟨hC, ENNReal.one_ne_top⟩, fun n hn => ?_⟩
  by_cases hh : n < N
  · have h₁ : (1 : ℝ≥0∞) ≤ C / (n : ℝ≥0∞) ^ s := by simpa only [if_pos hh] using hbelow n hn
    calc
      ENNReal.ofReal (q ^ n) ≤ 1 := by
        rw [← ENNReal.ofReal_one]
        exact ENNReal.ofReal_le_ofReal (pow_le_one₀ hq.le hq'.le)
      _ ≤ C / (n : ℝ≥0∞) ^ s := h₁
      _ ≤ (C + 1) / (n : ℝ≥0∞) ^ s := ENNReal.div_le_div_right le_self_add _
  · have hp : 0 < (n : ℝ) ^ s := by positivity
    have hv : q ^ n ≤ 1 / (n : ℝ) ^ s :=
      (le_div_iff₀ hp).2 (by simpa only [mul_comm] using (hN n (le_of_not_gt hh)).le)
    calc
      ENNReal.ofReal (q ^ n) ≤ ENNReal.ofReal (1 / (n : ℝ) ^ s) := ENNReal.ofReal_le_ofReal hv
      _ = 1 / (n : ℝ≥0∞) ^ s := by rw [Rate.ofReal_div_pow _ (by omega), ENNReal.ofReal_one]
      _ ≤ (C + 1) / (n : ℝ≥0∞) ^ s := ENNReal.div_le_div_right le_add_self _

lemma fast_op_norm_eight :
    Rate.FastRate fun n => matsLaw M n {W | ∃ m : Fin M,
      ¬ Stab.OpNormLe (fun i j => W (m, i, j) / √(n : ℝ)) 8} := by
  let A (n : ℕ) (m : Fin M) : Set (Draw M n) :=
    {W | ¬ Stab.OpNormLe (fun i j => W (m, i, j) / √(n : ℝ)) 8}
  have hA (m : Fin M) : Rate.FastRate fun n => matsLaw M n (A n m) :=
    Rate.FastRate.mono (fun n _ => Stab.opNorm_bad_le M m n)
      (geometric_fast (by positivity) Stab.eighty_one_exp_lt_one)
  refine Rate.FastRate.mono ?_
    (Rate.FastRate.finset_sum (a := fun m n => matsLaw M n (A n m)) Finset.univ (fun m _ => hA m))
  intro n _
  refine (measure_mono (t := ⋃ m ∈ (Finset.univ : Finset (Fin M)), A n m) ?_).trans
    (measure_biUnion_finset_le _ _)
  rintro W ⟨m, hm⟩
  exact Set.mem_iUnion.2 ⟨m, Set.mem_iUnion.2 ⟨Finset.mem_univ m, hm⟩⟩

end TensorEngine.Programs.RankFree
