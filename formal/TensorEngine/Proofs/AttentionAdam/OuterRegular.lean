/- Regularity of the rank-S Adam map used by an attention matrix update. -/
import TensorEngine.Proofs.AttentionAdam.OuterExec
import TensorEngine.Proofs.Programs.Adam.AdamMap

open Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam

/-- Adam applied to a history whose scalar gradient is the sum of `S` position contributions. -/
def rankSMap (c : AdamMlp.Cfg) {S t : ℕ} (z : Fin t → Fin S → ℝ) : ℝ :=
  AdamMlp.adS c fun r => ∑ p, z r p

lemma sum_history_norm_le {S t : ℕ} (z z' : Fin t → Fin S → ℝ) :
    ‖(fun r => ∑ p, z r p) - (fun r => ∑ p, z' r p)‖ ≤ S * ‖z - z'‖ := by
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun r => ?_
  rw [Pi.sub_apply, ← Finset.sum_sub_distrib, Real.norm_eq_abs]
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  calc
    ∑ p, |z r p - z' r p| ≤ ∑ _p : Fin S, ‖z - z'‖ := by
      refine Finset.sum_le_sum fun p _ => ?_
      rw [← Real.norm_eq_abs, ← Pi.sub_apply, ← Pi.sub_apply]
      calc
        ‖z r p - z' r p‖ ≤ ‖z r - z' r‖ := by
          rw [← Pi.sub_apply]
          exact norm_le_pi_norm (z r - z' r) p
        _ = ‖(z - z') r‖ := rfl
        _ ≤ ‖z - z'‖ := norm_le_pi_norm (z - z') r
    _ = S * ‖z - z'‖ := by simp

/-- The rank-`S` attention outer map is bounded and globally Lipschitz.  Its Lipschitz
constant grows by at most `S` compared with the scalar-history Adam map. -/
theorem rankSMap_bounded_lipschitz (c : AdamMlp.Cfg) (hb2 : 0 < c.β₂) (hb2' : c.β₂ < 1)
    (hε : 0 < c.ε) (S t : ℕ) :
    (∃ B, 0 ≤ B ∧ ∀ z : Fin t → Fin S → ℝ, |rankSMap c z| ≤ B) ∧
      (∃ L, 0 ≤ L ∧ ∀ z z' : Fin t → Fin S → ℝ,
        |rankSMap c z - rankSMap c z'| ≤ L * ‖z - z'‖) := by
  obtain ⟨B, hB0, hB⟩ := AdamMlp.adS_bound hb2 hb2' hε t
  obtain ⟨L, hL0, hL⟩ := AdamMlp.adS_lip hb2 hb2' hε t
  refine ⟨⟨B, hB0, fun z => hB _⟩, ⟨L * S, mul_nonneg hL0 (Nat.cast_nonneg S), fun z z' => ?_⟩⟩
  unfold rankSMap
  calc
    |AdamMlp.adS c (fun r => ∑ p, z r p) - AdamMlp.adS c (fun r => ∑ p, z' r p)|
        ≤ L * ‖(fun r => ∑ p, z r p) - (fun r => ∑ p, z' r p)‖ := hL _ _
    _ ≤ L * (S * ‖z - z'‖) := mul_le_mul_of_nonneg_left (sum_history_norm_le z z') hL0
    _ = (L * S) * ‖z - z'‖ := by ring

end TensorEngine.Programs.AttentionAdam
