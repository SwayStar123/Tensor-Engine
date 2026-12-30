/- The pivots of all uses of W for a batch whose inputs act' separates (`RidgeSep`), with no rank condition on the
   inputs; for tanh with the logistic loss every batch of nonzero inputs with x_a ≠ ±x_b (a ≠ b) qualifies, including
   B > d (`sep_pivots_tanhCfg`). -/
import TensorEngine.Proofs.AdamBatch.NetLimit
import TensorEngine.Proofs.AdamBatch.FwdRel
import TensorEngine.Proofs.AdamBatch.Ridge
import TensorEngine.Proofs.AdamBatch.TanhBatch

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open GenX

variable {d : ℕ} {c : Cfg d} {T : ℕ} {Fs Gs : OuterFns c.B}

section Thm

variable (hc : Reg c) (hF : OuterPL Fs) (hG : OuterPL Gs) (hsep : RidgeSep c.dact c.xs c.B)
  (hact : ∀ x, HasDerivAt c.act (c.dact x) x) (hη : c.η ≠ 0) (hdact : ∀ x, c.dact x ≠ 0)
  (hdact2 : ∃ y1 y2, c.dact y1 ≠ c.dact y2) (hdl : ∀ t ≤ T, ∀ b < c.B, c.dl b (fLim c T Fs Gs t b) ≠ 0)
  (hβ0 : 0 ≤ c.β₁) (hβ1 : c.β₁ < 1)
include hc hF hG hsep hact hη hdact hβ0 hβ1

/-- **One slot of the forward pivots**: if the pivots of the transposed uses of the previous step are nonzero, so is
    that of the forward use. -/
theorem pivot_fI_step_sep {t b : ℕ} (htT : t ≤ T) (hbB : b < c.B)
    (hslope : ∀ t0, t = t0 + 1 → ∀ a < c.B, (limP c T Fs Gs).piv (bI c.B d t0 a)) :
    (limP c T Fs Gs).piv (fI c.B d t b) := by
  intro h0
  obtain ⟨β, R, hrel⟩ := fwd_rel hc hF hG hact hη hdact hβ0 hβ1 htT hbB hslope fun h => h h0
  exact hsep b hbB β R hrel

include hdact2 hdl

/-- **The pivots of all uses of W are nonzero when act' separates the inputs**: the forward and the transposed use of
    every slot (t ≤ T, b < B). Hypotheses: Reg c; `RidgeSep act' xs B`; act differentiable with derivative act' never 0
    and not constant; η ≠ 0; ℓ_b' nonzero at the limit outputs f*_(t,b); 0 ≤ β₁ < 1. -/
theorem sep_pivots : ∀ t ≤ T, ∀ b < c.B, (limP c T Fs Gs).piv (fI c.B d t b) ∧ (limP c T Fs Gs).piv (bI c.B d t b) := by
  have key : ∀ p t b, t * c.B + b = p → t ≤ T → b < c.B →
      (limP c T Fs Gs).piv (fI c.B d t b) ∧ (limP c T Fs Gs).piv (bI c.B d t b) := by
    intro p
    induction p using Nat.strong_induction_on with
    | _ p ih =>
    intro t b hp htT hbB
    have hf : (limP c T Fs Gs).piv (fI c.B d t b) :=
      pivot_fI_step_sep hc hF hG hsep hact hη hdact hβ0 hβ1 htT hbB (fun t0 ht0 a ha => by
        subst ht0
        have hmul : (t0 + 1) * c.B = t0 * c.B + c.B := by ring
        exact (ih (t0 * c.B + a) (by omega) t0 a rfl (by omega) ha).2)
    exact ⟨hf, pivot_bI_step hc hF hG hdact2 hdl htT hbB hf
      (fun t' ht' b' hb' hlt => (ih _ (hp ▸ hlt) t' b' rfl ht' hb').2)⟩
  exact fun t htT b hbB => key _ t b rfl htT hbB

end Thm

/-! ### tanh with the logistic loss on a batch of nonzero inputs, pairwise distinct up to sign -/

section Tanh

variable {B : ℕ} {hB : 0 < B} {ys : ℕ → ℝ} {xs : ℕ → Fin d → ℝ} {η β₁ β₂ ε : ℝ}
  (T : ℕ) (hys : ∀ b < B, ys b ≠ 0) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε) (hη : η ≠ 0)
  (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hx : SignDistinct B xs)
include hys hβ₂ hβ₂' hε hη hβ₁ hβ₁' hx

/-- **tanh, logistic loss, nonzero inputs pairwise distinct up to sign: all pivots are nonzero** (any rank). -/
lemma sep_pivots_tanhCfg : ∀ t ≤ T, ∀ b < B,
    (limP (tanhCfg B hB ys xs η β₁ β₂ ε) T (Fstar (tanhCfg B hB ys xs η β₁ β₂ ε) T)
      (Gstar (tanhCfg B hB ys xs η β₁ β₂ ε) T)).piv (fI B d t b) ∧
    (limP (tanhCfg B hB ys xs η β₁ β₂ ε) T (Fstar (tanhCfg B hB ys xs η β₁ β₂ ε) T)
      (Gstar (tanhCfg B hB ys xs η β₁ β₂ ε) T)).piv (bI B d t b) := by
  obtain ⟨-, hd, -, -, -⟩ := tanh_logistic_T_hyps
  exact sep_pivots (reg_tanhCfg hβ₂ hβ₂' hε) ((reg_tanhCfg hβ₂ hβ₂' hε).outerPL_star T).1
    ((reg_tanhCfg hβ₂ hβ₂' hε).outerPL_star T).2 (ridgeSep_tanh xs hx) hasDerivAt_tanh hη hd dact_tanhCfg
    (fun _ _ b hb => dl_tanhCfg hys b hb _) hβ₁ hβ₁'

end Tanh

end TensorEngine.Programs.AdamBatch
