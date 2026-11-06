import Mathlib.Topology.MetricSpace.Basic

/-!
This file proves the deterministic finite-net core of Lemma 4.1.  The requested
probabilistic theorem needs a formal theory of convergence in probability and
measurability of uncountable suprema that this development does not yet have.
Accordingly, `finiteNet_bad_event` is the exact pathwise implication behind
(4.6), while `lipschitz_of_pointwise_limit` proves the limit regularity under
the stronger deterministic envelope `K_d ≤ L` (rather than only a moment
bound).  No claim of the omitted Fatou/subsequence upgrade is made.
-/

namespace TensorEngine.Readouts

open Filter Set Topology

/-- A pointwise limit of functions with a common Lipschitz envelope has the same envelope. -/
theorem lipschitz_of_pointwise_limit {X : Type*} [PseudoMetricSpace X]
    (f : ℕ → X → ℝ) (b : X → ℝ) (L : ℝ)
    (hf : ∀ n x y, dist (f n x) (f n y) ≤ L * dist x y)
    (hlim : ∀ x, Tendsto (fun n ↦ f n x) atTop (𝓝 (b x))) :
    ∀ x y, dist (b x) (b y) ≤ L * dist x y := by
  intro x y
  apply le_of_tendsto ((hlim x).dist (hlim y))
  exact Filter.Eventually.of_forall fun n ↦ hf n x y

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
