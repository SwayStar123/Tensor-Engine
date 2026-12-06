import TensorEngine.Proofs.Programs.UpdateMap.Instances
import TensorEngine.Proofs.Programs.UpdateMap.History

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamMlp

lemma adamUpd_scale' (β₁ β₂ ε : ℝ) (t : ℕ) {C : ℝ} (hC : 0 < C) (m w : ℝ) :
    Training.adamUpd β₁ β₂ (ε / C) t (m / C) (w / C ^ 2) = Training.adamUpd β₁ β₂ ε t m w := by
  unfold Training.adamUpd
  have h1 : w / C ^ 2 / (1 - β₂ ^ t) = (w / (1 - β₂ ^ t)) / C ^ 2 := by ring
  rw [h1, Real.sqrt_div' _ (sq_nonneg C), Real.sqrt_sq hC.le, ← add_div,
    show m / C / (1 - β₁ ^ t) = (m / (1 - β₁ ^ t)) / C by ring, div_div_div_cancel_right₀ hC.ne']

lemma ema_succ (β : ℝ) {t : ℕ} (g : Fin (t + 1) → ℝ) :
    ema β g = β * ema β (fun r : Fin t => g (Fin.castSucc r)) + (1 - β) * g (Fin.last t) := by
  unfold ema
  rw [Fin.sum_univ_castSucc, Finset.mul_sum]
  simp only [Fin.val_castSucc, Fin.val_last, Nat.add_sub_cancel, Nat.sub_self, pow_zero, mul_one]
  congr 1
  refine Finset.sum_congr rfl fun r _ => ?_
  have hr := r.isLt
  rw [show t - (r : ℕ) = (t - 1 - (r : ℕ)) + 1 by omega, pow_succ]
  ring

/-- The coherent Adam direction has a bounded Lipschitz history. -/
theorem adS_bddLip {c : Cfg} (hβ₂ : 0 < c.β₂) (hβ₂' : c.β₂ < 1) (hε : 0 < c.ε) :
    BddLip (fun _ g => adS c g) := by
  simpa only [adamMat_entryForm, neg_neg, one_mul, adamHist_eq_adS c] using
    adamMat_entryForm_bddLip (-1) c.β₁ hε hβ₂ hβ₂'

theorem adamDirection_accum (c : Cfg) (t : ℕ) (g : Fin t → ℝ) :
    historyAccum (adamMat_entryForm (-1) c.β₁ c.β₂ c.ε).c (adamMat_entryForm (-1) c.β₁ c.β₂ c.ε).U t g =
      ∑ s : Fin t, adS c (fun r : Fin (s + 1) => g ⟨r, by omega⟩) := by
  simp only [adamMat_entryForm, historyAccum_one, neg_neg, one_mul, adamHist_eq_adS c]

/-- Eliminate Adam's two EMA states on any prefix of a coherent gradient stream. -/
theorem entryTrace (c : Cfg) (lr : ℝ) {C : ℝ} (hC : 0 < C) (w m v G : ℕ → ℝ)
    (hm : m 0 = 0) (hv : v 0 = 0) {t : ℕ}
    (mstep : ∀ s < t, m (s + 1) = c.β₁ * m s + (1 - c.β₁) * (G s / C))
    (vstep : ∀ s < t, v (s + 1) = c.β₂ * v s + (1 - c.β₂) * (G s / C * (G s / C)))
    (wstep : ∀ s < t, w (s + 1) =
      w s - lr * Training.adamUpd c.β₁ c.β₂ (c.ε / C) (s + 1) (m (s + 1)) (v (s + 1))) :
    m t = ema c.β₁ (fun r : Fin t => G r) / C ∧
    v t = ema c.β₂ (fun r : Fin t => G r * G r) / C ^ 2 ∧
    w t = w 0 - lr * ∑ s : Fin t, adS c (fun r : Fin (s + 1) => G r) := by
  induction t with
  | zero => simp [hm, hv, ema]
  | succ t ih =>
    obtain ⟨hm', hv', hw'⟩ := ih (fun s hs => mstep s (by omega)) (fun s hs => vstep s (by omega))
      (fun s hs => wstep s (by omega))
    have hm'' : m (t + 1) = ema c.β₁ (fun r : Fin (t + 1) => G r) / C := by
      rw [mstep t (by omega), hm', ema_succ]
      simp only [Fin.val_castSucc, Fin.val_last]
      ring
    have hv'' : v (t + 1) = ema c.β₂ (fun r : Fin (t + 1) => G r * G r) / C ^ 2 := by
      rw [vstep t (by omega), hv', ema_succ]
      simp only [Fin.val_castSucc, Fin.val_last]
      ring
    refine ⟨hm'', hv'', ?_⟩
    rw [wstep t (by omega), hm'', hv'', adamUpd_scale' _ _ _ _ hC, hw', Fin.sum_univ_castSucc]
    simp only [Fin.val_castSucc, Fin.val_last, adS]
    ring

/-- Recover a parameter directly from any gradient prefix identified by the execution proof. -/
theorem entryWeight (c : Cfg) (lr : ℝ) {C : ℝ} (hC : 0 < C) (w m v g G : ℕ → ℝ)
    (hm : m 0 = 0) (hv : v 0 = 0)
    (mstep : ∀ s, m (s + 1) = c.β₁ * m s + (1 - c.β₁) * g s)
    (vstep : ∀ s, v (s + 1) = c.β₂ * v s + (1 - c.β₂) * (g s * g s))
    (wstep : ∀ s, w (s + 1) =
      w s - lr * Training.adamUpd c.β₁ c.β₂ (c.ε / C) (s + 1) (m (s + 1)) (v (s + 1)))
    {t : ℕ} (hg : ∀ s < t, g s = G s / C) :
    w t = w 0 - lr * ∑ s : Fin t, adS c (fun r : Fin (s + 1) => G r) :=
  (entryTrace c lr hC w m v G hm hv (fun s hs => by rw [mstep, hg s hs])
    (fun s hs => by rw [vstep, hg s hs]) (fun s _ => wstep s)).2.2

/-- The stateful Adam step is its entry update on the coherent prefix. -/
theorem entryStep (c : Cfg) (lr : ℝ) {C : ℝ} (hC : 0 < C) (w m v G : ℕ → ℝ)
    (hm : m 0 = 0) (hv : v 0 = 0)
    (hstep : ∀ s,
      m (s + 1) = c.β₁ * m s + (1 - c.β₁) * (G s / C) ∧
      v (s + 1) = c.β₂ * v s + (1 - c.β₂) * (G s / C * (G s / C)) ∧
      w (s + 1) = w s - lr * Training.adamUpd c.β₁ c.β₂ (c.ε / C) (s + 1) (m (s + 1)) (v (s + 1)))
    (t : ℕ) :
    w (t + 1) = adamEnt lr c.β₁ c.β₂ c.ε t (w t) (fun r => G r) := by
  have hw (s : ℕ) := (entryTrace c lr hC w m v G hm hv (t := s) (fun r _ => (hstep r).1)
    (fun r _ => (hstep r).2.1) (fun r _ => (hstep r).2.2)).2.2
  rw [hw (t + 1), hw t, adamEnt, adamHist_eq_adS c, Fin.sum_univ_castSucc]
  simp only [Fin.val_castSucc, Fin.val_last]
  ring

end TensorEngine.Programs.AdamMlp
