import TensorEngine.Proofs.Programs.OuterAS.Counterexample
import TensorEngine.Proofs.Programs.OuterNG.Transport

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterNG

open Rate OuterAS OuterRate

/-- P74 §8, [TP4b:433]: outside summable exceptions the exact allowance is a deterministic subpower factor. -/
theorem completeOrder_iff_subpower_envelope {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {μ : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (μ n)] (a : ℝ) (X : ∀ n, Ω n → ℝ) :
    CompleteOrder μ a X ↔ ∃ (u : ℕ → ℝ) (B : ∀ n, Set (Ω n)),
      (∀ n, 0 < u n) ∧ (∀ ε : ℝ, 0 < ε →
        Tendsto (fun n : ℕ => (n : ℝ) ^ (-ε) * u n) atTop (𝓝 0)) ∧
      (∀ n, MeasurableSet (B n)) ∧ SummableRate (fun n => μ n (B n)) ∧
      ∀ n, 0 < n → ∀ ω ∉ B n, |X n ω| ≤ (n : ℝ) ^ a * u n := by
  sorry

def logCopy (amplitude : CopySpace → ℝ) (n : ℕ) (ω : CopySpace) : ℝ :=
  (copyProgram 1 0 (0 : Fin 1)).avg (K := 1) copyTest
    (fun _ => amplitude ω * (Real.log ((n : ℝ) + 1) / Real.sqrt n)) (ω.2 n)

/-- P74 §8: scaled moments of this executed Avg diverge after every summable deletion [TP4b:433]. -/
theorem logCopy_scaled_moments (amplitude : CopySpace → ℝ) (hm : Measurable amplitude)
    (ha : ∀ᵐ ω ∂copyLaw, amplitude ω ∈ Set.Icc (1 : ℝ) 2) :
    RootRate (fun _ => copyLaw) (logCopy amplitude) ∧
      ∀ (k : ℕ), 0 < k → ∀ B : ℕ → Set CopySpace, (∀ n, MeasurableSet (B n)) →
        SummableRate (fun n => copyLaw (B n)) →
        Tendsto (fun n : ℕ => ∫ ω in (B n)ᶜ, |Real.sqrt n * logCopy amplitude n ω| ^ k ∂copyLaw)
          atTop atTop := by
  sorry

/-- The two empirical errors differ by at most the paired row error, P74 (V), [TP4b:lem:otimes_tp_comparison]. -/
theorem wasserstein_sampling_comparison {j n : ℕ} (A B : Fin n → Fin j → ℝ)
    (ν : Measure (Fin j → ℝ)) [IsProbabilityMeasure ν] :
    wasserstein 2 (empiricalLaw A) ν ≤ ENNReal.ofReal (traceDistance A B) +
      wasserstein 2 (empiricalLaw B) ν := by
  sorry

/-- The iid Gaussian ket has an n⁻¹ᐟᵈ sampling floor for all q ≥ 1, P74 (V), [TP4b:1241-1246]. -/
theorem gaussian_quantization_floor {d n : ℕ} (hd : 0 < d) (hn : 0 < n)
    (A : Fin n → Fin d → ℝ) {q : ℝ} (hq : 1 ≤ q) :
    ENNReal.ofReal ((1 / 4 : ℝ) * (n : ℝ) ^ (-(1 / (d : ℝ)))) ≤
      wasserstein q (empiricalLaw A) (stdPi d) := by
  sorry

-- P74 (V) couples to iid ket rows. Three initial vectors already have the joint input ket N(0,I₃) [TP4b:1101-1105].
/-- Pair the three actual Gaussian inputs with themselves at the same row index. -/
theorem gaussian_input_sampling_floor (M : ℕ) {n : ℕ} (hn : 0 < n) :
    MeasurePreserving (Prod.fst : PrimitiveDraw M 3 n → _) (primitiveLaw M 3 n)
      (Measure.pi fun _ : Fin n => stdPi 3) ∧
    ∀ x : PrimitiveDraw M 3 n, traceDistance x.1 x.1 = 0 ∧
      ENNReal.ofReal ((1 / 4 : ℝ) * (n : ℝ) ^ (-(1 / 3 : ℝ))) ≤ wasserstein 2 (empiricalLaw x.1) (stdPi 3) := by
  refine ⟨measurePreserving_fst, fun x => ?_⟩
  constructor
  · simp [traceDistance, Stab.ms]
  · exact gaussian_quantization_floor (by decide : 0 < 3) hn x.1 (by norm_num)

end TensorEngine.Programs.OuterNG
