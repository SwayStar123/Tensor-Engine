import Mathlib.Probability.Independence.InfinitePi
import Mathlib.Probability.StrongLaw
import TensorEngine.Proofs.VardimRate.Witnesses

open MeasureTheory Filter Finset ProbabilityTheory
open scoped Topology

noncomputable section

namespace TensorEngine.VardimReal.Forward

open Programs

variable {T : ℕ}

/-- One infinite iid N(0, I_T) innovation sequence, with row α at index α. -/
abbrev sharedLaw (T : ℕ) : Measure (ℕ → Fin T → ℝ) := Measure.infinitePi fun _ => stdPi T

/-- The average of a test of the first k innovation columns over the first N rows. -/
def prefixAverage (k : ℕ) (g : (Fin k → ℝ) → ℝ) (E : ℕ → Fin T → ℝ) (N : ℕ) : ℝ :=
  (∑ i : Fin N, g (fun t => eg (E i) t)) / N

/-- Etemadi's strong law for one integrable test of the first k innovation columns. -/
theorem ae_prefixAverage_tendsto {k : ℕ} (hk : k ≤ T) {g : (Fin k → ℝ) → ℝ} (hm : Measurable g)
    (hi : Integrable g (stdPi k)) :
    ∀ᵐ E ∂sharedLaw T, Tendsto (prefixAverage k g E) atTop (𝓝 (∫ ξ, g ξ ∂stdPi k)) := by
  have hp := prefix_measurePreserving (T := T) hk
  let X (i : ℕ) (E : ℕ → Fin T → ℝ) := g (fun t => eg (E i) t)
  have law (i : ℕ) : IdentDistrib (X i) g (sharedLaw T) (stdPi k) := by
    have hrow := hp.comp (measurePreserving_eval_infinitePi (fun _ : ℕ => stdPi T) i)
    exact (IdentDistrib.mk hrow.measurable.aemeasurable aemeasurable_id
      (by rw [Measure.map_id, hrow.map_eq])).comp hm
  have h := strong_law_ae_real X ((law 0).integrable_iff.2 hi)
    (fun i j hij => (iIndepFun_infinitePi (P := fun _ : ℕ => stdPi T) (fun _ => hm.comp hp.measurable)).indepFun hij)
    (fun j => (law j).trans (law 0).symm)
  filter_upwards [h] with E hE
  rw [(law 0).integral_eq] at hE
  refine hE.congr fun N => ?_
  simp only [prefixAverage, X]
  rw [Fin.sum_univ_eq_sum_range (fun j => g (fun t => eg (E j) t)) N]

end TensorEngine.VardimReal.Forward
