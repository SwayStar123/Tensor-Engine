/- The used-once NETSOR theorem follows from the master theorem with matrix reuse. -/
import TensorEngine.Proofs.Programs.Degenerate.Special
import TensorEngine.Proofs.Programs.UsedOnce

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs

open Limits (PseudoLipschitz)

variable (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)

/-- The matrix assignment used to embed a used-once program of length k: instruction t < k uses matrix t. -/
def usedOnceMat (k : ℕ) (t : ℕ) : Fin (k + 1) := ⟨min t k, by omega⟩

lemma usedOnceMat_inj (k : ℕ) : ∀ s j, s < j → j < k → usedOnceMat k s ≠ usedOnceMat k j := by
  intro s j hs hj h
  have := congrArg Fin.val h
  simp only [usedOnceMat] at this
  omega

/-- The used-once theorem with nested weights and the diagonal Gaussian limit. -/
theorem netsor_master_of_reuse (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ k) L p) :
    ∀ k (ψ : (Fin k → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz ψ L p → ∀ ε > 0,
      Tendsto (fun n => Limits.progLaw n k {ω | ε ≤ |(∑ i, ψ (Limits.gvars σ φ n k ω i)) / n
        - Limits.gaussIter k (Limits.progVar σ φ k) ψ|}) atTop (𝓝 0) := by
  intro k ψ L p hψ ε hε
  have hφc : ∀ m, Continuous (φ m) := fun m => by
    obtain ⟨L', p', h'⟩ := hφ m
    exact h'.continuous
  have hinj := usedOnceMat_inj k
  have h := netsor_master_reuse_free (usedOnceMat k) σ φ hφ k ψ L p hψ ε hε
  rw [integral_limStage_used_once (usedOnceMat k) σ φ hφ k hinj hψ] at h
  refine h.congr' (Eventually.of_forall fun n => ?_)
  set c := Limits.gaussIter k (Limits.progVar σ φ k) ψ
  have hS : MeasurableSet {G : Fin n → Fin k → ℝ | ε ≤ |(∑ i, ψ (G i)) / n - c|} :=
    measurableSet_le measurable_const ((((Finset.measurable_sum (f := fun i (G : Fin n → Fin k → ℝ) => ψ (G i))
      _ fun i _ => hψ.continuous.measurable.comp (measurable_pi_apply i))).div_const _).sub_const _).abs
  have h1 : matsLaw (k + 1) n {Ws | ε ≤ |(∑ i, ψ (gvarsR (usedOnceMat k) σ φ n k Ws i)) / n - c|}
      = (matsLaw (k + 1) n).map (gvarsR (usedOnceMat k) σ φ n k) {G | ε ≤ |(∑ i, ψ (G i)) / n - c|} :=
    (Measure.map_apply (measurable_gvarsR (usedOnceMat k) σ (fun m => (hφc m).measurable) k) hS).symm
  have h2 : Limits.progLaw n k {ω | ε ≤ |(∑ i, ψ (Limits.gvars σ φ n k ω i)) / n - c|}
      = (Limits.progLaw n k).map (Limits.gvars σ φ n k) {G | ε ≤ |(∑ i, ψ (G i)) / n - c|} :=
    (Measure.map_apply (Limits.measurable_gvars σ hφc n k) hS).symm
  beta_reduce
  rw [h1, h2, progLaw_map_gvars (usedOnceMat k) σ hφc n k hinj]

end TensorEngine.Programs
