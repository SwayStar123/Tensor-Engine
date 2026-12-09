/- Stretched-exponential tails of i.i.d. averages (P444 B Lemma T1.2 at a fixed threshold, the case the referee
   keeps): truncation at the sample size and a Chernoff bound at λ = b n^(α-1); the Gaussian moment it needs. -/
import TensorEngine.Proofs.VardimRate.Witnesses

open MeasureTheory ProbabilityTheory Finset
open scoped NNReal ENNReal

noncomputable section

namespace TensorEngine.VardimReal.Forward

open Programs

/-- i.i.d. averages of a variable with a finite `exp (a |f|^α)` moment, `0 < α ≤ 1`, deviate from the mean by `t`
    with probability at most `K exp (-c n^α)`, `c` depending on `t`. -/
theorem iid_average_stretched_tail {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (f : Ω → ℝ) (hf : Measurable f) {a α : ℝ} (ha : 0 < a) (hα0 : 0 < α) (hα1 : α ≤ 1)
    (hexp : Integrable (fun x => Real.exp (a * |f x| ^ α)) μ) {t : ℝ} (ht : 0 < t) :
    ∃ c > (0 : ℝ), ∃ K : ℝ, 0 ≤ K ∧ ∀ n : ℕ, 0 < n →
      (Measure.pi fun _ : Fin n => μ) {x | t ≤ |(∑ i, f (x i)) / n - ∫ y, f y ∂μ|} ≤
        ENNReal.ofReal (K * Real.exp (-(c * (n : ℝ) ^ α))) := by
  sorry

/-- A function of growth degree `q + 1` of a standard Gaussian vector has a finite `exp (a |f|^α)` moment at
    `α = min 1 (2 / (q + 1))`. -/
theorem integrable_exp_rpow_of_growth {k : ℕ} {f : (Fin k → ℝ) → ℝ} (hf : Measurable f) {A : ℝ} {q : ℕ}
    (hg : ∀ u, |f u| ≤ A * (1 + ‖u‖) ^ (q + 1)) :
    ∃ a > (0 : ℝ), Integrable (fun u => Real.exp (a * |f u| ^ min 1 (2 / ((q : ℝ) + 1)))) (stdPi k) := by
  sorry

end TensorEngine.VardimReal.Forward
