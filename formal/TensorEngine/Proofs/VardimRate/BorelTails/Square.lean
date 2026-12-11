import TensorEngine.Proofs.VardimRate.BorelTails.Rate
import TensorEngine.Proofs.VardimRate.BorelTails.ControlledTranspose

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open VardimRate

/-- Each positive one-class profile belongs to the unit box and has unit ratio. -/
lemma square_profile (m : ℕ) (hm : 0 < m) :
    (fun _ : Unit => m) ∈ box 1 ∧
      minDim (fun _ : Unit => m) = m ∧ minimumRatios (fun _ : Unit => m) = (fun _ => 1) := by
  sorry

/-- P453 square case, encoded as the one-class Spec with the same Gaussian and window normalization as NETSOR⊤. -/
theorem netsor_borel_stretched_rate (P : Observable Unit) (q b : ℝ) (hq : 1 ≤ q) (hb : 0 ≤ b)
    (hP : Polynomial P q b) (hD : 1 ≤ P.D) (ε : ℝ) (hε : 0 < ε) :
    ∃ K > (0 : ℝ), ∃ a > (0 : ℝ), ∀ m : ℕ, 0 < m →
      tail P (fun _ => m) (center P (fun _ => 1)) ε ≤
        ENNReal.ofReal (K * Real.exp (-(a * (m : ℝ) ^ exponent P.D q b))) := by
  obtain ⟨K, hK, a, ha, h⟩ := vardim_borel_stretched_balanced P q b hq hb hP hD 1 ε le_rfl hε
  refine ⟨K, hK, a, ha, fun m hm => ?_⟩
  obtain ⟨hbox, hmin, hr⟩ := square_profile m hm
  simpa only [hmin, hr] using h _ hbox

/-- Square instance with reverse reuse, not just a fresh Gaussian column. -/
lemma square_transpose_instance : Polynomial (refocus 2 id) 2 1 := by
  sorry

#print axioms netsor_borel_stretched_rate

end TensorEngine.VardimReal.BorelTails
