/- The pivots of all uses of W for a batch with a nonsingular input Gram matrix (the slots interleaved by induction), tanh
   with the logistic loss on such a batch (no remaining pivot hypothesis), and a non-vacuity witness: for every batch size
   B ≥ 1 the standard basis vectors of ℝ^B have Gram matrix the identity. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AdamBatch.GramPiv
import TensorEngine.Proofs.AdamBatch.TanhBatch

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open GenX

variable {d : ℕ} {c : Cfg d} {T : ℕ} {Fs Gs : OuterFns c.B}

section Thm

variable (hc : Reg c) (hF : OuterPL Fs) (hG : OuterPL Gs)
  (hK : (Matrix.of fun a b : Fin c.B => ∑ j, c.xs a j * c.xs b j).det ≠ 0)
  (hact : ∀ x, HasDerivAt c.act (c.dact x) x) (hη : c.η ≠ 0) (hdact : ∀ x, c.dact x ≠ 0)
  (hdact2 : ∃ y1 y2, c.dact y1 ≠ c.dact y2) (hdl : ∀ b < c.B, ∀ f, c.dl b f ≠ 0)
  (hβ0 : 0 ≤ c.β₁) (hβ1 : c.β₁ < 1)
include hc hF hG hK hact hη hdact hdact2 hdl hβ0 hβ1

/-- **The pivots of all uses of W are nonzero for a batch with a nonsingular Gram matrix**: the forward and the
    transposed use of every slot (t ≤ T, b < B). Hypotheses: Reg c; K nonsingular (so d ≥ B); act differentiable with
    derivative act' never 0 and not constant; η ≠ 0; ℓ_b' never 0; 0 ≤ β₁ < 1. -/
theorem gram_pivots : ∀ t ≤ T, ∀ b < c.B, pPiv c T Fs Gs (fI c.B d t b) ∧ pPiv c T Fs Gs (bI c.B d t b) := by
  have key : ∀ p t b, t * c.B + b = p → t ≤ T → b < c.B →
      pPiv c T Fs Gs (fI c.B d t b) ∧ pPiv c T Fs Gs (bI c.B d t b) := by
    intro p
    induction p using Nat.strong_induction_on with
    | _ p ih =>
    intro t b hp htT hbB
    have hf : pPiv c T Fs Gs (fI c.B d t b) :=
      pivot_fI_step_gram hc hF hG hK hact hη hdact hβ0 hβ1 htT hbB (fun t0 ht0 a ha => by
        subst ht0
        have hmul : (t0 + 1) * c.B = t0 * c.B + c.B := by ring
        exact (ih (t0 * c.B + a) (by omega) t0 a rfl (by omega) ha).2)
    exact ⟨hf, pivot_bI_step hc hF hG hdact2 hdl htT hbB hf
      (fun t' ht' b' hb' hlt => (ih _ (hp ▸ hlt) t' b' rfl ht' hb').2)⟩
  exact fun t htT b hbB => key _ t b rfl htT hbB

end Thm

/-! ### tanh with the logistic loss on a batch with a nonsingular Gram matrix -/

section Tanh

variable {B : ℕ} {hB : 0 < B} {ys : ℕ → ℝ} {xs : ℕ → Fin d → ℝ} {η β₁ β₂ ε : ℝ}
  (T : ℕ) (hys : ∀ b < B, ys b ≠ 0) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε) (hη : η ≠ 0)
  (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1)
  (hK : (Matrix.of fun a b : Fin B => ∑ j, xs a j * xs b j).det ≠ 0)
include hys hβ₂ hβ₂' hε hη hβ₁ hβ₁' hK

/-- **tanh, logistic loss, nonsingular Gram matrix: all pivots are nonzero.** -/
lemma gram_pivots_tanhCfg : ∀ t ≤ T, ∀ b < B,
    pPiv (tanhCfg B hB ys xs η β₁ β₂ ε) T (Fstar (tanhCfg B hB ys xs η β₁ β₂ ε) T)
      (Gstar (tanhCfg B hB ys xs η β₁ β₂ ε) T) (fI B d t b) ∧
    pPiv (tanhCfg B hB ys xs η β₁ β₂ ε) T (Fstar (tanhCfg B hB ys xs η β₁ β₂ ε) T)
      (Gstar (tanhCfg B hB ys xs η β₁ β₂ ε) T) (bI B d t b) := by
  obtain ⟨-, hd, -, -, -⟩ := tanh_logistic_T_hyps
  exact gram_pivots (reg_tanhCfg hβ₂ hβ₂' hε) (outerPL_star T (reg_tanhCfg hβ₂ hβ₂' hε)).1
    (outerPL_star T (reg_tanhCfg hβ₂ hβ₂' hε)).2 hK hasDerivAt_tanh hη hd dact_tanhCfg (dl_tanhCfg hys) hβ₁ hβ₁'

end Tanh

/-! ### Non-vacuity witness -/

/-- The inputs e_0, .., e_(B−1) of ℝ^B. -/
def basisXs (B : ℕ) : ℕ → Fin B → ℝ := fun b k => if (k : ℕ) = b then 1 else 0

/-- For every batch size B ≥ 1 the Gram matrix of the standard basis is the identity, so nonsingular: the Gram hypothesis
    is met on the whole ray B → ∞ (with d = B). -/
theorem gram_witness_det {B : ℕ} (hB : 0 < B) :
    (Matrix.of fun a b : Fin B => ∑ j, basisXs B a j * basisXs B b j).det ≠ 0 := by
  have hK : (Matrix.of fun a b : Fin B => ∑ j, basisXs B a j * basisXs B b j) = 1 := by
    ext a b
    simp only [basisXs, Matrix.of_apply, Matrix.one_apply]
    rw [Finset.sum_eq_single a]
    · by_cases h : a = b
      · subst h; simp
      · have : (a : ℕ) ≠ b := fun h' => h (Fin.ext h')
        simp [h, this]
    · intro k _ hk
      have : (k : ℕ) ≠ a := fun h => hk (Fin.ext h)
      simp [this]
    · intro h
      exact absurd (Finset.mem_univ a) h
  rw [hK, Matrix.det_one]
  exact one_ne_zero

end TensorEngine.Programs.AdamBatch
