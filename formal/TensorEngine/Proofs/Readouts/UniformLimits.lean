import Mathlib.Topology.MetricSpace.Basic

/-!
# Finite-net reduction for uniform convergence

A Lipschitz field and its Lipschitz limit can only have a large uniform error if the error is already
large at a point of a sufficiently fine finite net.
-/

namespace TensorEngine.Readouts

open Filter Set Topology

/-- A finite net and a Lipschitz envelope reduce every bad uniform error to a net error. -/
theorem finiteNet_bad_event {Ω X ι : Type*} [PseudoMetricSpace X]
    (grid : Finset ι) (point : ι → X) (near : X → ι)
    (F : Ω → X → ℝ) (b : X → ℝ) (K : Ω → ℝ) (B L η δ : ℝ)
    (hnear : ∀ x, near x ∈ grid ∧ dist x (point (near x)) ≤ δ)
    (hF : ∀ ω x y, dist (F ω x) (F ω y) ≤ K ω * dist x y)
    (hb : ∀ x y, dist (b x) (b y) ≤ L * dist x y)
    (hK : ∀ ω, K ω ≤ B) (hB : 0 ≤ B) (hL : 0 ≤ L)
    (hmesh : δ * (B + L) ≤ η / 2)
    {ω : Ω} (hbad : ∃ x, η < dist (F ω x) (b x)) :
    ∃ i ∈ grid, η / 2 < dist (F ω (point i)) (b (point i)) := by
  obtain ⟨x, hx⟩ := hbad
  refine ⟨near x, (hnear x).1, ?_⟩
  by_contra h
  have hgrid : dist (F ω (point (near x))) (b (point (near x))) ≤ η / 2 := le_of_not_gt h
  have hKdist : K ω * dist x (point (near x)) ≤ B * δ := by
    calc
      K ω * dist x (point (near x)) ≤ B * dist x (point (near x)) :=
        mul_le_mul_of_nonneg_right (hK ω) dist_nonneg
      _ ≤ B * δ := by
        exact mul_le_mul_of_nonneg_left (hnear x).2 hB
  have hLdist : L * dist x (point (near x)) ≤ L * δ := by
    exact mul_le_mul_of_nonneg_left (hnear x).2 hL
  have htri := dist_triangle4 (F ω x) (F ω (point (near x)))
    (b (point (near x))) (b x)
  have : dist (F ω x) (b x) ≤ η := by
    calc
      dist (F ω x) (b x) ≤ dist (F ω x) (F ω (point (near x))) +
          dist (F ω (point (near x))) (b (point (near x))) +
          dist (b (point (near x))) (b x) := htri
      _ ≤ B * δ + η / 2 + L * δ := by
        apply add_le_add
        · exact add_le_add (hF ω x (point (near x)) |>.trans hKdist) hgrid
        · rw [dist_comm]
          exact (hb x (point (near x))).trans hLdist
      _ = δ * (B + L) + η / 2 := by ring
      _ ≤ η := by linarith
  linarith

end TensorEngine.Readouts
