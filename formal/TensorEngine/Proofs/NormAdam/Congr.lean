/- Causality of the NormAdam row functions (`Construction.lean`): every row function at step t reads only earlier
   G-vars and events. The events read what the net's do (`NetBridge.lean`: `idealZ_congr`).

   Reading bounds: h1_t, the gain g_t, act(h1_t), v_t read u below `muI t` and z below 5t; h2_t reads u below `oI t`
   and z below 5t + 2; δx1_t, dA_t read u below `tauI t` and z below 5t + 4, 5t + 5. -/
import TensorEngine.Proofs.NormAdam.Construction

open Finset

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open GenX

variable (c : Cfg)

/-! ### Unfolding equations -/

lemma hg_succ (u z : ℕ → ℝ) (t : ℕ) :
    hg c u z (t + 1) = (h1 c u z t - c.η * adS c (fun r : Fin (t + 1) => c.dact (h1 c u z r) * dA c u z r),
      gm c u z t - c.ηG * adS c (fun r : Fin (t + 1) => gG c u z r)) := by
  rw [hg]
  rfl

lemma h1_zero (u z : ℕ → ℝ) : h1 c u z 0 = u 0 := by unfold h1; rw [hg]
lemma gm_zero (u z : ℕ → ℝ) : gm c u z 0 = c.γ := by unfold gm; rw [hg]

lemma h1_succ (u z : ℕ → ℝ) (t : ℕ) :
    h1 c u z (t + 1) = h1 c u z t - c.η * adS c (fun r : Fin (t + 1) => c.dact (h1 c u z r) * dA c u z r) := by
  rw [h1, hg_succ]

lemma gm_succ (u z : ℕ → ℝ) (t : ℕ) :
    gm c u z (t + 1) = gm c u z t - c.ηG * adS c (fun r : Fin (t + 1) => gG c u z r) := by
  rw [gm, hg_succ]

lemma idealZ_unfold (Fs Gs : OuterFns) (u m : ℕ → ℝ) (e : ℕ) :
    idealZ c Fs Gs u m e = evIdeal c Fs Gs u m (fun e' => if e' < e then idealZ c Fs Gs u m e' else 0) e := by
  rw [idealZ]
  simp only [dite_eq_ite]

/-! ### Row functions -/

section Row

variable {c}

lemma sc_congr (z z' : ℕ → ℝ) (t : ℕ) (hz : ∀ e < 5 * t + 1, z e = z' e) : sc c z t = sc c z' t := by
  unfold sc
  rw [hz _ (by omega)]

lemma dx_congr (u u' z z' : ℕ → ℝ) (t : ℕ) (hu : ∀ i < tauI t, u i = u' i) (hz : ∀ e < 5 * t + 4, z e = z' e) :
    dx c u z t = dx c u' z' t := by
  unfold dx
  rw [hu _ (by unfold bI tauI; omega), hz _ (by omega)]

end Row

end TensorEngine.Programs.NormAdamExec
