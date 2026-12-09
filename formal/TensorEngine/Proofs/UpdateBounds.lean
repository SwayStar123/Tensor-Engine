/- Proofs of area UpdateBounds (`Generated/UpdateBounds.lean`): the core lemmas are in `UpdateBounds/`. -/
import TensorEngine.Generated.UpdateBounds
import TensorEngine.Proofs.UpdateBounds.AdamDamped
import TensorEngine.Proofs.UpdateBounds.NewtonSchulz

namespace TensorEngine

theorem newton_schulz_peak_identity_holds : newton_schulz_peak_identity := by
  unfold newton_schulz_peak_identity
  have hP : (fun t : ℝ => 3.4445 * t + -4.7750 * t ^ 3 + 2.0315 * t ^ 5) = Updates.nsPoly := rfl
  rw [hP]
  exact ⟨fun k t hk h0 h1 => UpdateBounds.nsPoly_iterate_peak h0 (by linarith) hk, UpdateBounds.nsFactor_pos⟩

theorem adam_damped_history_identity_holds : adam_damped_history_identity := by
  unfold adam_damped_history_identity
  exact ⟨fun _ b2 _ g t hb1 heps => UpdateBounds.abs_adamUpdate_le_damped b2 hb1 heps g t,
    fun _ b2 _ _ g _ hb0 hb1 heps ht hM => UpdateBounds.abs_adamUpdate_le_history b2 hb0 hb1 heps g ht hM⟩

end TensorEngine
