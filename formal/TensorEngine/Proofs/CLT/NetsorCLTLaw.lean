/- Given the past, the new G-var of a used-once program is √v̂ times fresh iid standard noise, so a statistic of
   the program has the law of the same statistic on the history times the noise. -/
import TensorEngine.Proofs.Limits.Netsor
import TensorEngine.Proofs.Rates.UsedOnceRepr
import TensorEngine.Proofs.Programs.Plumbing

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.CLT

open Limits

local notation "sn" => Fin.snoc (α := fun _ => ℝ)

/-- The statistic of the first k + 1 instructions has the law of the statistic of the history and iid noise
    scaled by √(σ_k² · mean square of the new input). -/
theorem gvars_step_law (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (hφ : ∀ k, Continuous (φ k))
    {k : ℕ} {ψ : (Fin (k + 1) → ℝ) → ℝ} (hψ : Continuous ψ) (n : ℕ) (c : ℝ) :
    (progLaw n (k + 1)).map (fun ω => Real.sqrt n * ((∑ i, ψ (gvars σ φ n (k + 1) ω i)) / n - c)) =
      ((progLaw n k).prod (Measure.pi fun _ : Fin n => gaussianReal 0 1)).map (fun p =>
        Real.sqrt n * ((∑ i, ψ (sn (gvars σ φ n k p.1 i)
          (Real.sqrt (σ k ^ 2 * ((∑ j, φ k (gvars σ φ n k p.1 j) ^ 2) / n)) * p.2 i))) / n - c)) := by
  have hstat : Continuous fun rows : Fin n → Fin (k + 1) → ℝ =>
      Real.sqrt n * ((∑ i, ψ (rows i)) / n - c) := by fun_prop
  refine Programs.map_prod_congr _ _ _ ?_ ?_ ?_
  · exact hstat.measurable.comp (measurable_gvars σ hφ n (k + 1))
  · refine hstat.measurable.comp (measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => ?_)
    induction j using Fin.lastCases with
    | last =>
      simp only [Fin.snoc_last]
      refine Measurable.mul (Measurable.sqrt ?_) ((measurable_pi_apply i).comp measurable_snd)
      exact (((Finset.measurable_sum _ fun j _ => ((hφ k).measurable.comp ((measurable_pi_apply j).comp
        ((measurable_gvars σ hφ n k).comp measurable_fst))).pow_const 2).div_const _).const_mul _)
    | cast j =>
      simp only [Fin.snoc_castSucc]
      exact (measurable_pi_apply j).comp ((measurable_pi_apply i).comp
        ((measurable_gvars σ hφ n k).comp measurable_fst))
  · intro ω
    ext S hS
    have hf : Measurable fun W : Fin n → Fin n → ℝ =>
        Real.sqrt n * ((∑ i, ψ (gvars σ φ n (k + 1) (ω, W) i)) / n - c) :=
      hstat.measurable.comp ((measurable_gvars σ hφ n (k + 1)).comp measurable_prodMk_left)
    have hf' : Measurable fun z : Fin n → ℝ => Real.sqrt n * ((∑ i, ψ (sn (gvars σ φ n k ω i)
        (Real.sqrt (σ k ^ 2 * ((∑ j, φ k (gvars σ φ n k ω j) ^ 2) / n)) * z i))) / n - c) := by
      refine hstat.measurable.comp (measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => ?_)
      induction j using Fin.lastCases with
      | last =>
        simp only [Fin.snoc_last]
        exact measurable_const.mul (measurable_pi_apply i)
      | cast j =>
        simp only [Fin.snoc_castSucc]
        exact measurable_const
    rw [Measure.map_apply hf hS, Measure.map_apply hf' hS]
    have hF : Measurable fun rows : Fin n → Fin (k + 1) → ℝ =>
        S.indicator (1 : ℝ → ENNReal) (Real.sqrt n * ((∑ i, ψ (rows i)) / n - c)) :=
      (measurable_one.indicator hS).comp hstat.measurable
    have key := Rates.lintegral_step n (σ k) (gvars σ φ n k ω) (fun j => φ k (gvars σ φ n k ω j)) hF
    have hms : (|σ k| * Real.sqrt (Ops.meanSquare n (fun j => φ k (gvars σ φ n k ω j)))) =
        Real.sqrt (σ k ^ 2 * ((∑ j, φ k (gvars σ φ n k ω j) ^ 2) / n)) := by
      rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq_eq_abs, Ops.meanSquare_eq]
    simp only [hms] at key
    have e1 : ∫⁻ W, S.indicator (1 : ℝ → ENNReal) (Real.sqrt n * ((∑ i, ψ (sn (gvars σ φ n k ω i)
        (Ops.linear (σ k / Real.sqrt n) W (fun j => φ k (gvars σ φ n k ω j)) i))) / n - c)) ∂weightLaw n n =
        weightLaw n n ((fun W : Fin n → Fin n → ℝ =>
          Real.sqrt n * ((∑ i, ψ (gvars σ φ n (k + 1) (ω, W) i)) / n - c)) ⁻¹' S) := by
      rw [← lintegral_indicator_one (hf hS)]
      rfl
    have e2 : ∫⁻ z, S.indicator (1 : ℝ → ENNReal) (Real.sqrt n * ((∑ i, ψ (sn (gvars σ φ n k ω i)
        (Real.sqrt (σ k ^ 2 * ((∑ j, φ k (gvars σ φ n k ω j) ^ 2) / n)) * z i))) / n - c))
          ∂Programs.stdPi n =
        (Measure.pi fun _ : Fin n => gaussianReal 0 1) ((fun z : Fin n → ℝ => Real.sqrt n *
          ((∑ i, ψ (sn (gvars σ φ n k ω i)
            (Real.sqrt (σ k ^ 2 * ((∑ j, φ k (gvars σ φ n k ω j) ^ 2) / n)) * z i))) / n - c)) ⁻¹' S) := by
      rw [← lintegral_indicator_one (hf' hS)]
      rfl
    rw [← e1, ← e2]
    exact key

end TensorEngine.CLT
