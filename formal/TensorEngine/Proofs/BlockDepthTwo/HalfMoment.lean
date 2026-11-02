/- The exact Gaussian local moments control the sum of finite-step product errors. -/
import TensorEngine.Proofs.BlockDepthTwo.Init

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Programs
open Programs.Stab (ms)

variable {n L : ℕ}

def rawCorrSum (c : ℝ) (u v : Vec n) (W : Idx (2 * L) n → ℝ) : ℝ :=
  ∑ l ∈ range L, |corr (gaussA W l) (gaussB W l)
    (netX c (gaussA W) (gaussB W) u l) (downstream c L (gaussA W) (gaussB W) v l)|

lemma rawCorrSum_nonneg (c : ℝ) (u v : Vec n) (W : Idx (2 * L) n → ℝ) :
    0 ≤ rawCorrSum c u v W := sum_nonneg fun _l _ => abs_nonneg _

lemma rawCorrSum_integrable (c : ℝ) (u v : Vec n) :
    Integrable (rawCorrSum (L := L) c u v) (matsLaw (2 * L) n) :=
  integrable_finsetSum _ fun l _ => ((gauss_corr_memLp c u v l).integrable (by norm_num)).abs

lemma rawCorrSum_integral_le (hn : 0 < n) {c c0 : ℝ} (hc : c ^ 2 * L ≤ c0 ^ 2) (u v : Vec n) :
    (∫ W, rawCorrSum c u v W ∂matsLaw (2 * L) n)
      ≤ L * Real.sqrt (ms u * ms v * Real.exp (c0 ^ 2) / n) := by
  unfold rawCorrSum
  rw [integral_finsetSum _ fun l _ => ((gauss_corr_memLp c u v l).integrable (by norm_num)).abs]
  calc (∑ l ∈ range L, ∫ W, |corr (gaussA W l) (gaussB W l)
      (netX c (gaussA W) (gaussB W) u l) (downstream c L (gaussA W) (gaussB W) v l)| ∂matsLaw (2 * L) n)
      ≤ ∑ _l ∈ range L, Real.sqrt (ms u * ms v * Real.exp (c0 ^ 2) / n) :=
        sum_le_sum fun l hl => gauss_corr_abs_le hn hc u v (mem_range.mp hl)
    _ = _ := by simp

/-- Markov's inequality gives the explicit joint-width/depth rate for the raw Gaussian contractions. -/
theorem rawCorrSum_markov (hn : 0 < n) (hL : 0 < L) {C ε c c0 : ℝ}
    (hC : 0 ≤ C) (hε : 0 < ε) (hc : c ^ 2 * L ≤ c0 ^ 2) (u v : Vec n) :
    matsLaw (2 * L) n {W | ε ≤ C / ((L : ℝ) * Real.sqrt L) * rawCorrSum c u v W}
      ≤ ENNReal.ofReal ((C * Real.sqrt (ms u * ms v * Real.exp (c0 ^ 2)) / ε) /
          Real.sqrt ((n : ℝ) * L)) := by
  let F : (Idx (2 * L) n → ℝ) → ℝ := fun W => C / ((L : ℝ) * Real.sqrt L) * rawCorrSum c u v W
  let Q := ms u * ms v * Real.exp (c0 ^ 2)
  have hLr : (0 : ℝ) < L := Nat.cast_pos.mpr hL
  have hnr : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have hsl : 0 < Real.sqrt L := Real.sqrt_pos.mpr hLr
  have hsn : 0 < Real.sqrt n := Real.sqrt_pos.mpr hnr
  have hcoef : 0 ≤ C / ((L : ℝ) * Real.sqrt L) := by positivity
  have hFI : Integrable F (matsLaw (2 * L) n) := (rawCorrSum_integrable c u v).const_mul _
  have hF0 : ∀ W, 0 ≤ F W := fun W => mul_nonneg hcoef (rawCorrSum_nonneg c u v W)
  have hFint : (∫ W, F W ∂matsLaw (2 * L) n) ≤ C * Real.sqrt Q / Real.sqrt ((n : ℝ) * L) := by
    rw [show F = fun W => C / ((L : ℝ) * Real.sqrt L) * rawCorrSum c u v W from rfl, integral_const_mul]
    refine (mul_le_mul_of_nonneg_left (rawCorrSum_integral_le hn hc u v) hcoef).trans_eq ?_
    change C / ((L : ℝ) * Real.sqrt L) * (L * Real.sqrt (Q / n)) = _
    rw [Real.sqrt_div' _ hnr.le, Real.sqrt_mul hnr.le]
    field_simp
  have hmk := mul_meas_ge_le_integral_of_nonneg (μ := matsLaw (2 * L) n) (f := F)
    (Filter.Eventually.of_forall hF0) hFI ε
  have hreal : (matsLaw (2 * L) n).real {W | ε ≤ F W} ≤
      (C * Real.sqrt Q / ε) / Real.sqrt ((n : ℝ) * L) := by
    apply (mul_le_mul_iff_right₀ hε).mp
    calc ε * (matsLaw (2 * L) n).real {W | ε ≤ F W}
        ≤ C * Real.sqrt Q / Real.sqrt ((n : ℝ) * L) := hmk.trans hFint
      _ = ε * ((C * Real.sqrt Q / ε) / Real.sqrt ((n : ℝ) * L)) := by field_simp
  rw [← ofReal_measureReal]
  exact ENNReal.ofReal_le_ofReal hreal

#print axioms rawCorrSum_integral_le
#print axioms rawCorrSum_markov

end TensorEngine.BlockDepthTwo
