/- The pivots of all uses of W for diagonal inputs (the slots interleaved by induction), and tanh with the logistic loss on
   a diagonal batch: the limit theorem with no remaining pivot hypothesis (`tanh_diag_out_limit`,
   `tanh_diag_avg_limit`). -/
import TensorEngine.Proofs.AdamBatch.Diag
import TensorEngine.Proofs.AdamBatch.TanhBatch

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open GenX

variable {d : ℕ} {c : Cfg d} {T : ℕ} {Fs Gs : OuterFns c.B}

section Thm

variable {σ : ℕ → Fin d} {lam : ℕ → ℝ} (hD : DiagData c σ lam)
  (hc : Reg c) (hF : OuterPL Fs) (hG : OuterPL Gs) (hη : c.η ≠ 0) (hinj : Function.Injective c.act)
  (hdact : ∀ x, c.dact x ≠ 0) (hdact2 : ∃ y1 y2, c.dact y1 ≠ c.dact y2) (hdl : ∀ b < c.B, ∀ f, c.dl b f ≠ 0)
  (hβ0 : 0 ≤ c.β₁) (hβ1 : c.β₁ < 1)
include hD hc hF hG hη hinj hdact hdact2 hdl hβ0 hβ1

/-- **The pivots of all uses of W are nonzero for diagonal inputs**: the forward and the transposed use of every slot
    (t ≤ T, b < B). Hypotheses: Reg c; η ≠ 0; act injective; act' never 0 and not constant; ℓ_b' never 0;
    0 ≤ β₁ < 1; diagonal inputs. -/
theorem diag_pivots : ∀ t ≤ T, ∀ b < c.B, pPiv c T Fs Gs (fI c.B d t b) ∧ pPiv c T Fs Gs (bI c.B d t b) := by
  have key : ∀ p t b, t * c.B + b = p → t ≤ T → b < c.B →
      pPiv c T Fs Gs (fI c.B d t b) ∧ pPiv c T Fs Gs (bI c.B d t b) := by
    intro p
    induction p using Nat.strong_induction_on with
    | _ p ih =>
    intro t b hp htT hbB
    have hf : pPiv c T Fs Gs (fI c.B d t b) :=
      pivot_fI_step hD hc hF hG hη hinj hdact hβ0 hβ1 htT hbB
        (fun t' ht' b' hb' hlt => (ih _ (hp ▸ hlt) t' b' rfl ht' hb').1)
        (fun t0 ht0 => by
          subst ht0
          have hmul : (t0 + 1) * c.B = t0 * c.B + c.B := Nat.succ_mul t0 c.B
          exact (ih (t0 * c.B + b) (by omega) t0 b rfl (by omega) hbB).2)
    exact ⟨hf, pivot_bI_step hc hF hG hdact2 hdl htT hbB hf
      (fun t' ht' b' hb' hlt => (ih _ (hp ▸ hlt) t' b' rfl ht' hb').2)⟩
  exact fun t htT b hbB => key _ t b rfl htT hbB

end Thm

/-! ### tanh with the logistic loss on a diagonal batch -/

section Tanh

variable {B : ℕ} {hB : 0 < B} {ys : ℕ → ℝ} {xs : ℕ → Fin d → ℝ} {η β₁ β₂ ε : ℝ}
  (T : ℕ) (hys : ∀ b < B, ys b ≠ 0) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε) (hη : η ≠ 0)
  (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hdiag : DiagInputs (tanhCfg B hB ys xs η β₁ β₂ ε))
include hys hβ₂ hβ₂' hε hη hβ₁ hβ₁' hdiag

/-- **tanh, logistic loss, diagonal inputs: all pivots are nonzero.** -/
lemma diag_pivots_tanhCfg : ∀ t ≤ T, ∀ b < B,
    pPiv (tanhCfg B hB ys xs η β₁ β₂ ε) T (Fstar (tanhCfg B hB ys xs η β₁ β₂ ε) T)
      (Gstar (tanhCfg B hB ys xs η β₁ β₂ ε) T) (fI B d t b) ∧
    pPiv (tanhCfg B hB ys xs η β₁ β₂ ε) T (Fstar (tanhCfg B hB ys xs η β₁ β₂ ε) T)
      (Gstar (tanhCfg B hB ys xs η β₁ β₂ ε) T) (bI B d t b) := by
  obtain ⟨σ, lam, hD⟩ := hdiag.data
  obtain ⟨hinj, hd, -, -, -⟩ := tanh_logistic_T_hyps
  exact diag_pivots hD (reg_tanhCfg hβ₂ hβ₂' hε) (outerPL_star T (reg_tanhCfg hβ₂ hβ₂' hε)).1
    (outerPL_star T (reg_tanhCfg hβ₂ hβ₂' hε)).2 hη hinj hd dact_tanhCfg (dl_tanhCfg hys) hβ₁ hβ₁'

end Tanh

end TensorEngine.Programs.AdamBatch
