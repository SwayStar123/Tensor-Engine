/- The pivots of all uses of W for diagonal inputs (the slots interleaved by induction); diagonal inputs are
   sign-distinct (`DiagInputs.signDistinct`), so for tanh with the logistic loss `sep_pivots_tanhCfg` covers them. -/
import TensorEngine.Proofs.AdamBatch.Diag
import TensorEngine.Proofs.AdamBatch.Ridge

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open GenX

variable {d : ℕ} {c : Cfg d} {T : ℕ} {Fs Gs : OuterFns c.B}

section Thm

variable {σ : ℕ → Fin d} {lam : ℕ → ℝ} (hD : DiagData c σ lam)
  (hc : Reg c) (hF : OuterPL Fs) (hG : OuterPL Gs) (hη : c.η ≠ 0) (hinj : Function.Injective c.act)
  (hdact : ∀ x, c.dact x ≠ 0) (hdact2 : ∃ y1 y2, c.dact y1 ≠ c.dact y2)
  (hdl : ∀ t ≤ T, ∀ b < c.B, c.dl b (fLim c T Fs Gs t b) ≠ 0)
  (hβ0 : 0 ≤ c.β₁) (hβ1 : c.β₁ < 1)
include hD hc hF hG hη hinj hdact hdact2 hdl hβ0 hβ1

/-- **The pivots of all uses of W are nonzero for diagonal inputs**: the forward and the transposed use of every slot
    (t ≤ T, b < B). Hypotheses: Reg c; η ≠ 0; act injective; act' never 0 and not constant; ℓ_b' nonzero at the
    limit outputs;
    0 ≤ β₁ < 1; diagonal inputs. -/
theorem diag_pivots : ∀ t ≤ T, ∀ b < c.B, (limP c T Fs Gs).piv (fI c.B d t b) ∧ (limP c T Fs Gs).piv (bI c.B d t b) := by
  have key : ∀ p t b, t * c.B + b = p → t ≤ T → b < c.B →
      (limP c T Fs Gs).piv (fI c.B d t b) ∧ (limP c T Fs Gs).piv (bI c.B d t b) := by
    intro p
    induction p using Nat.strong_induction_on with
    | _ p ih =>
    intro t b hp htT hbB
    have hf : (limP c T Fs Gs).piv (fI c.B d t b) :=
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

/-! ### Diagonal inputs are sign-distinct -/

/-- Diagonal inputs are nonzero and pairwise distinct up to sign, so `sep_pivots_tanhCfg` covers them. -/
lemma DiagInputs.signDistinct (h : DiagInputs c) : SignDistinct c.B c.xs := by
  refine ⟨fun b hb h0 => ?_, fun a ha b hb hab => ?_⟩
  · obtain ⟨j, x, hx, hxs⟩ := h.1 b hb
    have := congrFun h0 j
    rw [hxs j, if_pos rfl] at this
    exact hx this
  · obtain ⟨j, x, hx, hxs⟩ := h.1 a ha
    have haj : c.xs a j ≠ 0 := by rw [hxs j, if_pos rfl]; exact hx
    have hbj : c.xs b j = 0 := h.2 a ha b hb hab j haj
    exact ⟨fun he => haj (by rw [he]; exact hbj), fun he => haj (by rw [he, Pi.neg_apply, hbj, neg_zero])⟩

end TensorEngine.Programs.AdamBatch
