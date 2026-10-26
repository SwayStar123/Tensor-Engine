/- The pivots of all uses of W for a batch whose inputs act' separates (`RidgeSep`), with no rank condition on the
   inputs; for tanh with the logistic loss every batch of nonzero inputs with x_a ≠ ±x_b (a ≠ b) qualifies, including
   B > d (`sep_pivots_tanhCfg`; witness `dep_witness`: x_b = (b + 1) ∈ ℝ¹ for every B, Gram matrix singular). -/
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
  (hdact2 : ∃ y1 y2, c.dact y1 ≠ c.dact y2) (hdl : ∀ b < c.B, ∀ f, c.dl b f ≠ 0)
  (hβ0 : 0 ≤ c.β₁) (hβ1 : c.β₁ < 1)
include hc hF hG hsep hact hη hdact hβ0 hβ1

/-- **One slot of the forward pivots**: if the pivots of the transposed uses of the previous step are nonzero, so is
    that of the forward use. -/
theorem pivot_fI_step_sep {t b : ℕ} (htT : t ≤ T) (hbB : b < c.B)
    (hslope : ∀ t0, t = t0 + 1 → ∀ a < c.B, pPiv c T Fs Gs (bI c.B d t0 a)) :
    pPiv c T Fs Gs (fI c.B d t b) := by
  intro h0
  obtain ⟨β, R, hrel⟩ := fwd_rel hc hF hG hact hη hdact hβ0 hβ1 htT hbB hslope fun h => h h0
  exact hsep b hbB β R hrel

include hdact2 hdl

/-- **The pivots of all uses of W are nonzero when act' separates the inputs**: the forward and the transposed use of
    every slot (t ≤ T, b < B). Hypotheses: Reg c; `RidgeSep act' xs B`; act differentiable with derivative act' never 0
    and not constant; η ≠ 0; ℓ_b' never 0; 0 ≤ β₁ < 1. -/
theorem sep_pivots : ∀ t ≤ T, ∀ b < c.B, pPiv c T Fs Gs (fI c.B d t b) ∧ pPiv c T Fs Gs (bI c.B d t b) := by
  have key : ∀ p t b, t * c.B + b = p → t ≤ T → b < c.B →
      pPiv c T Fs Gs (fI c.B d t b) ∧ pPiv c T Fs Gs (bI c.B d t b) := by
    intro p
    induction p using Nat.strong_induction_on with
    | _ p ih =>
    intro t b hp htT hbB
    have hf : pPiv c T Fs Gs (fI c.B d t b) :=
      pivot_fI_step_sep hc hF hG hsep hact hη hdact hβ0 hβ1 htT hbB (fun t0 ht0 a ha => by
        subst ht0
        have hmul : (t0 + 1) * c.B = t0 * c.B + c.B := by ring
        exact (ih (t0 * c.B + a) (by omega) t0 a rfl (by omega) ha).2)
    exact ⟨hf, pivot_bI_step hc hF hG hdact2 hdl htT hbB hf
      (fun t' ht' b' hb' hlt => (ih _ (hp ▸ hlt) t' b' rfl ht' hb').2)⟩
  exact fun t htT b hbB => key _ t b rfl htT hbB

end Thm

/-! ### tanh with the logistic loss on a batch of nonzero inputs, pairwise distinct up to sign -/

/-- The inputs are nonzero and x_a ≠ ±x_b for a ≠ b (a, b < B). -/
def SignDistinct (B : ℕ) (xs : ℕ → Fin d → ℝ) : Prop :=
  (∀ b < B, xs b ≠ 0) ∧ ∀ a < B, ∀ b < B, a ≠ b → xs a ≠ xs b ∧ xs a ≠ -xs b

section Tanh

variable {B : ℕ} {hB : 0 < B} {ys : ℕ → ℝ} {xs : ℕ → Fin d → ℝ} {η β₁ β₂ ε : ℝ}
  (T : ℕ) (hys : ∀ b < B, ys b ≠ 0) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε) (hη : η ≠ 0)
  (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hx : SignDistinct B xs)
include hys hβ₂ hβ₂' hε hη hβ₁ hβ₁' hx

/-- **tanh, logistic loss, nonzero inputs pairwise distinct up to sign: all pivots are nonzero** (any rank). -/
lemma sep_pivots_tanhCfg : ∀ t ≤ T, ∀ b < B,
    pPiv (tanhCfg B hB ys xs η β₁ β₂ ε) T (Fstar (tanhCfg B hB ys xs η β₁ β₂ ε) T)
      (Gstar (tanhCfg B hB ys xs η β₁ β₂ ε) T) (fI B d t b) ∧
    pPiv (tanhCfg B hB ys xs η β₁ β₂ ε) T (Fstar (tanhCfg B hB ys xs η β₁ β₂ ε) T)
      (Gstar (tanhCfg B hB ys xs η β₁ β₂ ε) T) (bI B d t b) := by
  obtain ⟨-, hd, -, -, -⟩ := tanh_logistic_T_hyps
  exact sep_pivots (reg_tanhCfg hβ₂ hβ₂' hε) (outerPL_star T (reg_tanhCfg hβ₂ hβ₂' hε)).1
    (outerPL_star T (reg_tanhCfg hβ₂ hβ₂' hε)).2 (ridgeSep_tanh xs hx.1 hx.2) hasDerivAt_tanh hη hd dact_tanhCfg
    (dl_tanhCfg hys) hβ₁ hβ₁'

end Tanh

/-! ### Witness: B > d = 1 -/

/-- The inputs x_b = (b + 1) of ℝ¹. -/
def depXs : ℕ → Fin 1 → ℝ := fun b _ => b + 1

/-- The inputs x_b = (b + 1) ∈ ℝ¹ are nonzero and distinct up to sign for every B (so B > d = 1 on the whole ray), and
    their Gram matrix is singular already at B = 2. -/
theorem dep_witness :
    (∀ B, SignDistinct B depXs) ∧ (Matrix.of fun a b : Fin 2 => ∑ j, depXs a j * depXs b j).det = 0 := by
  refine ⟨fun B => ⟨fun b _ h => ?_, fun a ha b hb hab => ⟨fun h => ?_, fun h => ?_⟩⟩, ?_⟩
  · have := congrFun h 0
    simp only [depXs, Pi.zero_apply] at this
    linarith [(Nat.cast_nonneg b : (0 : ℝ) ≤ b)]
  · have := congrFun h 0
    simp only [depXs, add_left_inj, Nat.cast_inj] at this
    exact hab this
  · have := congrFun h 0
    simp only [depXs, Pi.neg_apply] at this
    linarith [(Nat.cast_nonneg a : (0 : ℝ) ≤ a), (Nat.cast_nonneg b : (0 : ℝ) ≤ b)]
  · simp [Matrix.det_fin_two, depXs]

end TensorEngine.Programs.AdamBatch
