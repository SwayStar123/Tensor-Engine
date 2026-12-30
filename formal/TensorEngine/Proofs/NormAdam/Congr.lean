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

lemma hg_congr (u u' z z' : ℕ → ℝ) :
    ∀ t, (∀ i < muI t, u i = u' i) → (∀ e < 5 * t, z e = z' e) → hg c u z t = hg c u' z' t := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro hu hz
  cases t with
  | zero => rw [hg, hg, hu 0 (by unfold muI; omega)]
  | succ t =>
      have hr : ∀ r : Fin (t + 1), hg c u z r = hg c u' z' r := fun r =>
        ih r (by omega) (fun i hi => hu i (by unfold muI at hi ⊢; omega))
          (fun e he => hz e (by have := r.isLt; omega))
      have hdx : ∀ r : Fin (t + 1), dx c u z r = dx c u' z' r := fun r => by
        have := r.isLt
        unfold dx
        rw [hu _ (by unfold bI muI; omega), hz _ (by omega)]
      have hsc : ∀ r : Fin (t + 1), sc c z r = sc c z' r := fun r => by
        have := r.isLt
        exact sc_congr z z' r fun e he => hz e (by omega)
      have hτ : ∀ r : Fin (t + 1), z (5 * r + 4) = z' (5 * r + 4) := fun r => by
        have := r.isLt
        exact hz _ (by omega)
      rw [hg_succ, hg_succ]
      simp only [h1, gm, dA, gG, aa, hr, hdx, hsc, hτ, ih t (by omega) (fun i hi => hu i (by unfold muI at hi ⊢; omega))
        (fun e he => hz e (by omega))]

lemma h1_congr (u u' z z' : ℕ → ℝ) (t : ℕ) (hu : ∀ i < muI t, u i = u' i) (hz : ∀ e < 5 * t, z e = z' e) :
    h1 c u z t = h1 c u' z' t := by
  unfold h1
  rw [hg_congr u u' z z' t hu hz]

lemma gm_congr (u u' z z' : ℕ → ℝ) (t : ℕ) (hu : ∀ i < muI t, u i = u' i) (hz : ∀ e < 5 * t, z e = z' e) :
    gm c u z t = gm c u' z' t := by
  unfold gm
  rw [hg_congr u u' z z' t hu hz]

lemma aa_congr (u u' z z' : ℕ → ℝ) (t : ℕ) (hu : ∀ i < muI t, u i = u' i) (hz : ∀ e < 5 * t, z e = z' e) :
    aa c u z t = aa c u' z' t := by
  unfold aa
  rw [h1_congr u u' z z' t hu hz]

lemma dA_congr (u u' z z' : ℕ → ℝ) (t : ℕ) (hu : ∀ i < tauI t, u i = u' i) (hz : ∀ e < 5 * t + 5, z e = z' e) :
    dA c u z t = dA c u' z' t := by
  unfold dA
  rw [dx_congr u u' z z' t hu (fun e he => hz e (by omega)), sc_congr z z' t (fun e he => hz e (by omega)),
    aa_congr u u' z z' t (fun i hi => hu i (by unfold muI tauI at *; omega)) (fun e he => hz e (by omega)),
    gm_congr u u' z z' t (fun i hi => hu i (by unfold muI tauI at *; omega)) (fun e he => hz e (by omega)),
    hz _ (by omega)]

lemma gG_congr (u u' z z' : ℕ → ℝ) (t : ℕ) (hu : ∀ i < tauI t, u i = u' i) (hz : ∀ e < 5 * t + 4, z e = z' e) :
    gG c u z t = gG c u' z' t := by
  unfold gG
  rw [dx_congr u u' z z' t hu hz, sc_congr z z' t (fun e he => hz e (by omega)),
    aa_congr u u' z z' t (fun i hi => hu i (by unfold muI tauI at *; omega)) (fun e he => hz e (by omega))]

lemma h2_congr (u u' z z' : ℕ → ℝ) (t : ℕ) (hu : ∀ i < oI t, u i = u' i) (hz : ∀ e < 5 * t + 2, z e = z' e) :
    h2 c u z t = h2 c u' z' t := by
  unfold h2
  rw [hu _ (by unfold fI oI; omega), hz _ (by omega)]

lemma gV_congr (u u' z z' : ℕ → ℝ) (t : ℕ) (hu : ∀ i < oI t, u i = u' i) (hz : ∀ e < 5 * t + 3, z e = z' e) :
    gV c u z t = gV c u' z' t := by
  unfold gV
  rw [hz _ (by omega), h2_congr u u' z z' t hu (fun e he => hz e (by omega))]

lemma vv_congr (u u' z z' : ℕ → ℝ) (t : ℕ) (hu : ∀ i < muI t, u i = u' i) (hz : ∀ e < 5 * t, z e = z' e) :
    vv c u z t = vv c u' z' t := by
  unfold vv
  rw [hu 1 (by unfold muI; omega)]
  congr 2
  refine Finset.sum_congr rfl fun s _ => ?_
  congr 1
  funext r
  have h1 := s.isLt
  have h2 := r.isLt
  exact gV_congr u u' z z' r (fun i hi => hu i (by unfold oI muI at *; omega)) (fun e he => hz e (by omega))

end Row

end TensorEngine.Programs.NormAdamExec
