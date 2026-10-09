/- A loss-coupled gradient history can be perfectly coherent across depth. -/
import TensorEngine.Proofs.TrainedDeep.Basic

open Finset

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules

theorem coupled_loss_increment {L : ℕ} (w : Fin L → ℝ) (l : Fin L) (t : ℝ) :
    ((∑ j, (Function.update w l (w l + t)) j) ^ 2) / 2 - ((∑ j, w j) ^ 2) / 2 =
      t * (∑ j, w j) + t ^ 2 / 2 := by
  rw [Finset.sum_update]
  ring

theorem repeated_ms {L n : ℕ} (g : Fin n → ℝ) :
    ms n (fun i ⇒ ∑ _l : Fin L, g i) = (L : ℝ) ^ 2 * ms n g := by
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  rw [ms_smul]

theorem gradient_hdepth_counterexample_core (L n : ℕ) (hL : 0 < L) (hn : 0 < n) :
    (∀ (w : Fin L → ℝ) (l : Fin L) (t : ℝ),
      ((∑ j, (Function.update w l (w l + t)) j) ^ 2) / 2 - ((∑ j, w j) ^ 2) / 2 =
        t * (∑ j, w j) + t ^ 2 / 2) ∧
    ∀ (g : Fin n → ℝ), ms n g ≠ 0 →
      ms n (fun i ⇒ ∑ _l : Fin L, g i) = (L : ℝ) ^ 2 * ms n g ∧
      (∑ _l : Fin L, ms n g) = (L : ℝ) * ms n g ∧
      ∀ κ : ℝ, ms n (fun i ⇒ ∑ _l : Fin L, g i) ≤ κ * (∑ _l : Fin L, ms n g) →
        (L : ℝ) ≤ κ := by
  constructor
  · exact fun w l t ⇒ coupled_loss_increment w l t
  intro g hg
  have hms : 0 < ms n g := lt_of_le_of_ne (ms_nonneg n g) (Ne.symm hg)
  have hsum : (∑ _l : Fin L, ms n g) = (L : ℝ) * ms n g := by simp
  refine ⟨repeated_ms g, hsum, ?_⟩
  intro κ hκ
  rw [repeated_ms, hsum] at hκ
  have hLr : 0 < (L : ℝ) := by exact_mod_cast hL
  nlinarith

end TensorEngine.Rules.TrainedDeep
