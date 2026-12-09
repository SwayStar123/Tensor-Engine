import TensorEngine.Proofs.VardimRate.Shared
import TensorEngine.Proofs.VardimRate.SlowMinTwoLayer

open Filter MeasureTheory
open scoped Topology

noncomputable section

namespace TensorEngine.VardimRate

open VardimReal

/-- The squared-output average of the two-layer witness on the shared-innovation coupling at profile n. -/
def slowMinShared (n : Bool → ℕ) (E : ℕ → Fin (slowMinInputs.d + 2) → ℝ) : ℝ :=
  empiricalAverage (slowMinInputs.encoded slowMinTwoSpec slowMinTwoGate) n
    (Forward.sharedHistory (slowMinInputs.encoded slowMinTwoSpec slowMinTwoGate) n E) false
    (slowMinInputs.encodedTest (T := 2) false (fun u => u 2 ^ 2))

/-- Same marginals at every profile: TP1's product coupling fails a.s. where shared innovations converge. -/
theorem vardim_shared_vs_product :
    (∀ᵐ ω ∂slowMinProduct slowMinTwoSpec, ¬ Tendsto (fun k => slowMinInputs.inputAverage slowMinTwoSpec
      slowMinTwoGate (slowMinProfile k) (T := 2) false (fun u => u 2 ^ 2) (ω k)) atTop (𝓝 (1 / 2))) ∧
    (∀ n : Bool → ℕ, (∀ b, 0 < n b) → (Forward.sharedLaw (slowMinInputs.d + 2)).map (slowMinShared n) =
      (slowMinInputs.inputLaw slowMinTwoSpec n).map
        (slowMinInputs.inputAverage slowMinTwoSpec slowMinTwoGate n (T := 2) false (fun u => u 2 ^ 2))) ∧
    ∀ᵐ E ∂Forward.sharedLaw (slowMinInputs.d + 2),
      (∀ ε > 0, ∃ N : ℕ, ∀ n : Bool → ℕ, N ≤ minDim n → |slowMinShared n E - 1 / 2| < ε) ∧
      Tendsto (fun k => slowMinShared (slowMinProfile k) E) atTop (𝓝 (1 / 2)) := by
  have hsq : ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (fun u : Fin (slowMinInputs.d + 2) → ℝ => u 2 ^ 2) L p :=
    ⟨1, 1, by simpa only [pow_two] using pseudoLipschitz_mul_coord (2 : Fin (slowMinInputs.d + 2)) 2⟩
  have hshared := slowMinInputs.shared_innovations_as slowMinTwoSpec slowMinTwoGate slowMin_two_controlled.1
    slowMinTwo_gate_pl
  -- The minimum width of the slow schedule diverges.
  have hprof : Tendsto slowMinProfile atTop (profileAtTop Bool) := by
    refine tendsto_comap_iff.2 (tendsto_atTop_mono (fun k => ?_) slowMin_min_tendsto)
    show min (slowMinProfile k false) (slowMinProfile k true) ≤ minDim (slowMinProfile k)
    exact Finset.le_inf' Finset.univ_nonempty _ fun c _ => by
      cases c
      exacts [min_le_left _ _, min_le_right _ _]
  refine ⟨slowMin_two_not_as, fun n hn => hshared.1 false _ hsq n hn, ?_⟩
  filter_upwards [hshared.2] with E hE
  have hlim := hE false _ hsq
  rw [slowMin_two_realLimit (fun _ => 1) (fun _ => one_pos)] at hlim
  exact ⟨hlim, (tendsto_profileAtTop_iff.2 hlim).comp hprof⟩

end TensorEngine.VardimRate
