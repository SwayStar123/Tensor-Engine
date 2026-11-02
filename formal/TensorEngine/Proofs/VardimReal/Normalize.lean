/- The normalised program of a Lipschitz moment-free spec is a joint pseudo-Lipschitz moment-free block program, and
   an ℓ¹-Lipschitz test is pseudo-Lipschitz of degree 0. -/
import TensorEngine.Proofs.VardimReal.Bridge
import TensorEngine.Proofs.VardimReal.Coupled
import TensorEngine.Proofs.Blocks.CDCMaster

open Finset

noncomputable section

namespace TensorEngine.VardimReal

open Blocks Programs

variable {C : Type} (S : Spec C)

private theorem sum_abs_le {ι : Type*} [Fintype ι] {k : ℕ} (e : Fin k → ι) (u v : ι → ℝ) :
    ∑ j, |u (e j) - v (e j)| ≤ k * ‖u - v‖ := by
  calc ∑ j, |u (e j) - v (e j)| ≤ ∑ _j : Fin k, ‖u - v‖ :=
        sum_le_sum fun j _ => by simpa [Real.norm_eq_abs] using norm_le_pi_norm (u - v) (e j)
    _ = k * ‖u - v‖ := by simp

/-- An ℓ¹-Lipschitz test is pseudo-Lipschitz of degree 0. -/
theorem plx_of_lipschitz {k : ℕ} {Lψ : ℝ} {ψ : (Fin k → ℝ) → ℝ} (hLψ : 0 ≤ Lψ)
    (hψ : ∀ u v, |ψ u - ψ v| ≤ Lψ * ∑ j, |u j - v j|) : PLx ψ :=
  ⟨Lψ * k, 0, fun u u' => by
    rw [pow_zero, mul_one, mul_assoc]
    exact (hψ u u').trans (mul_le_mul_of_nonneg_left (sum_abs_le id u u') hLψ)⟩

theorem Spec.normalize_jointPL_φ {T : ℕ} {L : ℝ} (P : LipschitzProgram S T L) :
    GenX.JointPL (S.normalize T).φ := by
  intro a
  by_cases ha : a < T
  · refine ⟨L * a, 0, fun v v' => ?_⟩
    simp only [Spec.normalize, ite_eq_left ha, pow_zero, mul_one, mul_assoc]
    exact (P.lipschitz a ha _ _).trans
      (mul_le_mul_of_nonneg_left (sum_abs_le (Fin.natAdd a) v v') P.L_nonneg)
  · exact ⟨0, 0, fun v v' => by simp [Spec.normalize, ite_eq_right ha]⟩

theorem Spec.normalize_jointPL_ψ (T : ℕ) : GenX.JointPL (S.normalize T).ψ :=
  fun _ => ⟨0, 0, fun _ _ => by simp [Spec.normalize]⟩

theorem Spec.normalize_momentFree (T : ℕ) : GenX.MomentFree (S.normalize T).φ :=
  fun _ _ _ _ => rfl

end TensorEngine.VardimReal
