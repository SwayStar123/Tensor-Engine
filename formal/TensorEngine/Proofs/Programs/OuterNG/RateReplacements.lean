import TensorEngine.Proofs.Programs.OuterAS.Counterexample
import TensorEngine.Proofs.Programs.OuterNG.Transport

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterNG

open Rate OuterAS OuterRate

/-- P74 §8, [TP4b:433]: outside summable exceptions the exact allowance is a deterministic subpower factor. -/
theorem completeOrder_iff_subpower_envelope {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {μ : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (μ n)] (a : ℝ) (X : ∀ n, Ω n → ℝ)
    (hm : ∀ n, Measurable (X n)) :
    CompleteOrder μ a X ↔ ∃ (u : ℕ → ℝ) (B : ∀ n, Set (Ω n)),
      (∀ n, 0 < u n) ∧ (∀ ε : ℝ, 0 < ε →
        Tendsto (fun n : ℕ => (n : ℝ) ^ (-ε) * u n) atTop (𝓝 0)) ∧
      (∀ n, MeasurableSet (B n)) ∧ SummableRate (fun n => μ n (B n)) ∧
      ∀ n, 0 < n → ∀ ω ∉ B n, |X n ω| ≤ (n : ℝ) ^ a * u n := by
  sorry

def logCopy (n : ℕ) (ω : CopySpace) : ℝ :=
  (copyProgram 1 0 (0 : Fin 1)).avg (K := 1) copyTest
    (fun _ => Real.log ((n : ℝ) + 1) / Real.sqrt n) (ω.2 n)

/-- P74 §8: scaled moments of this executed Avg diverge after every summable deletion [TP4b:433]. -/
theorem logCopy_scaled_moments :
    RootRate (fun _ => copyLaw) logCopy ∧
      ∀ (k : ℕ), 0 < k → ∀ B : ℕ → Set CopySpace, (∀ n, MeasurableSet (B n)) →
        SummableRate (fun n => copyLaw (B n)) →
        Tendsto (fun n : ℕ => ∫ ω in (B n)ᶜ, |Real.sqrt n * logCopy n ω| ^ k ∂copyLaw)
          atTop atTop := by
  sorry

/-- The two empirical errors differ by at most the paired row error, P74 (V), [TP4b:lem:otimes_tp_comparison]. -/
theorem wasserstein_sampling_comparison {j n : ℕ} (A B : Fin n → Fin j → ℝ)
    (ν : Measure (Fin j → ℝ)) [IsProbabilityMeasure ν] :
    wasserstein 2 (empiricalLaw A) ν ≤ ENNReal.ofReal (traceDistance A B) +
      wasserstein 2 (empiricalLaw B) ν := by
  sorry

/-- The iid Gaussian ket has an n⁻¹ᐟᵈ sampling floor for all q ≥ 1, P74 (V), [TP4b:1241-1246]. -/
theorem gaussian_quantization_floor (d : ℕ) (hd : 0 < d) :
    ∃ c : ℝ, 0 < c ∧ ∀ (n : ℕ), 0 < n → ∀ (A : Fin n → Fin d → ℝ) (q : ℝ), 1 ≤ q →
      ENNReal.ofReal (c * (n : ℝ) ^ (-(1 / (d : ℝ)))) ≤ wasserstein q (empiricalLaw A) (stdPi d) := by
  sorry

end TensorEngine.Programs.OuterNG
