/- Algebra behind the depth-tied capture certificate.  Graph structure supplies one
   shared update; the common-cone inequalities remain explicit premises. -/
import TensorEngine.Generated.Capture

open Finset

namespace TensorEngine

theorem tied_coherence_identity_holds : tied_coherence_identity := by
  constructor
  · intro L m n g u size rho updateNorm hr hu hcone
    calc
      rho * updateNorm * (∑ l, size l) = ∑ l, rho * size l * updateNorm := by
        rw [Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro l _
        ring
      _ ≤ ∑ l, ∑ i, ∑ j, g l i j * u i j := Finset.sum_le_sum fun l _ => (hcone l).2
  · refine ⟨-1, 1, 1, ?_⟩
    norm_num

end TensorEngine
