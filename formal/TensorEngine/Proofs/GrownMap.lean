/- Proofs of the generated claim statements of area GrownMap (`TensorEngine/Generated/GrownMap.lean`, generated from
   `tensor_engine/claims/grown_map.py`). Lemmas in `Proofs/GrownMap/Core.lean`. -/
import TensorEngine.Generated.GrownMap
import TensorEngine.Proofs.GrownMap.Core

open Finset

namespace TensorEngine

theorem normalized_update_operator_identity_holds : normalized_update_operator_identity := by
  refine ⟨fun m n U hm hn hF => ?_, fun m n hm hn => ?_⟩
  · have hF0 : 0 < ∑ i, ∑ j, U i j ^ 2 := by rw [hF]; positivity
    have hcol : ∃ u : Fin n → ℝ, ∑ j, u j ^ 2 = 1 ∧ (m : ℝ) ≤ ∑ i, (∑ j, U i j * u j) ^ 2 := by
      obtain ⟨u, hu, h⟩ := GrownMap.exists_column U hn
      refine ⟨u, hu, le_of_eq_of_le ?_ h⟩
      rw [hF]; field_simp
    have hrow : ∃ u : Fin n → ℝ, ∑ j, u j ^ 2 = 1 ∧ (n : ℝ) ≤ ∑ i, (∑ j, U i j * u j) ^ 2 := by
      obtain ⟨u, hu, h⟩ := GrownMap.exists_row U hm hF0
      refine ⟨u, hu, le_of_eq_of_le ?_ h⟩
      rw [hF]; field_simp
    refine ⟨fun u => hF ▸ GrownMap.action_le U u, hcol, hrow, fun B hB => ⟨?_, ?_⟩, ?_⟩
    · obtain ⟨u, hu, h⟩ := hcol
      exact h.trans (hB u hu)
    · obtain ⟨u, hu, h⟩ := hrow
      exact h.trans (hB u hu)
    · rw [← hF]; exact GrownMap.attains_iff_outer U hn
  · refine ⟨fun _ _ => 1, by simp, ?_⟩
    have := (GrownMap.attains_iff_outer (fun (_ : Fin m) (_ : Fin n) => (1 : ℝ)) hn).2 ⟨fun _ => 1, fun _ => 1,
      fun _ _ => by ring⟩
    simpa using this

theorem normalized_update_operator_scaling_holds : normalized_update_operator_scaling := by
  intro N f o hN
  have sq : ∀ a : ℝ, (N ^ a) ^ 2 = N ^ (2 * a) := fun a => by
    rw [← Real.rpow_natCast, ← Real.rpow_mul hN.le]; norm_num [mul_comm]
  refine ⟨by rw [sq]; congr 1; ring, ?_⟩
  rw [sq, sq, ← Real.rpow_sub hN]
  congr 1; ring

theorem grown_block_jacobian_identity_holds : grown_block_jacobian_identity := by
  refine ⟨fun W1 U1 W2 U2 D D0 η1 η2 β hD => ⟨GrownMap.jacChange_le W1 U1 W2 U2 D D0 η1 η2 β hD, fun hD0 => ?_⟩,
    fun h d d0 z z0 M s hM hd hz v => GrownMap.gate_change_le d d0 z z0 hM hd hz v,
    GrownMap.gate_change_first_order, ⟨1, 1, by simpa using (Real.sin_pos_of_pos_of_lt_pi one_pos
      (by linarith [Real.two_le_pi])).ne'⟩⟩
  calc ‖D - D0‖ ≤ ‖D‖ + ‖D0‖ := norm_sub_le _ _
    _ ≤ 2 * β := by linarith

theorem grown_step_certificate_identity_holds : grown_step_certificate_identity :=
  ⟨fun W1 U1 W2 U2 D D0 _ _ _ _ _ _ _ _ _ _ hL hs hβ hM hR hD hG1 hG2 hκ h1 h2 hρ =>
    GrownMap.step_certificate W1 U1 W2 U2 D D0 hL hs hβ hM hR hD hG1 hG2 hκ h1 h2 hρ,
   fun W1 U1 W2 U2 D D0 _ _ _ _ _ _ hfull hJ => GrownMap.gate_budget_necessary W1 U1 W2 U2 D D0 hfull hJ⟩

theorem grown_depth_certificate_identity_holds : grown_depth_certificate_identity := by
  intro E F _ _ _ _ W1 U1 W2 U2 D D0 κ η1 η2 β K hK hD hB A hA L hL d u hu m hm
  exact GrownMap.depth_certificate W1 U1 W2 U2 D D0 κ η1 η2 β hK hD hB A hA hL d u hu hm

end TensorEngine
