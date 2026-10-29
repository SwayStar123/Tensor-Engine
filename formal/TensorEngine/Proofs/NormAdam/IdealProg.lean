/- The ideal NormAdam program of a pair (Fs, Gs) at width n, frozen (as `AdamMlp.IdealProg`): its inputs read the
   limit moments m* in place of its own (`GenX.phiFrozen`), so it is moment-free and obeys the master theorem with
   no rank hypothesis, with the limit rows of the moment program (`uStar`, `zStar`). Its rows and events (`idA`,
   `idZ`), its inputs in terms of the row functions (`xin_ideal`), the stored limit moments μ*_t, f*_t, τ*_t as
   expectations over the limit rows (`mStar_psi`), and the law of large numbers for vectors of ideal row quantities
   (`ideal_rows_lln`). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import TensorEngine.Proofs.NormAdam.Consistent
import TensorEngine.Proofs.Programs.Adam.IdealProg

open MeasureTheory Finset

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open GenX Limits Stab InProb AdamMlp

section Prog

variable (c : Cfg) (T : ℕ) (Fs Gs : OuterFns) {n : ℕ} (Ws : Idx (K T + 1) n → ℝ)

/-- The frozen inputs: the moments replaced by their limits m*. -/
abbrev idPhi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ :=
  GenX.phiFrozen (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T)

abbrev idX : InMap := xM (fun _ => 1) (idPhi c T Fs Gs) (idealPsi c Fs Gs)

/-- Its G-vars, rows and events (the events read m*). -/
abbrev idG : Fin n → Fin (K T) → ℝ := GenX.gvarsT (aMat T) aTr (idX c T Fs Gs) n (K T) Ws
abbrev idA (i : Fin n) : ℕ → ℝ := eg (idG c T Fs Gs Ws i)
abbrev idZ (i : Fin n) : ℕ → ℝ := idealZ c Fs Gs (idA c T Fs Gs Ws i) (mStar c T Fs Gs)

/-- The frozen moments are the stored limit moments. -/
lemma eg_momStar {k b : ℕ} (hk : k ≤ K T) (hb : b < k) :
    eg (fun b' : Fin k => GenX.momStar (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T) b') b
      = mStar c T Fs Gs b := by
  rw [AdamMlp.eg_fin _ hb]
  exact (GenX.pg_star4_eq _ _ _ _ _ (lt_of_lt_of_le hb hk)).symm

lemma xin_ideal {k : ℕ} (hk : k < K T) (j : Fin n) :
    GenX.xin (idX c T Fs Gs) (GenX.gvarsT (aMat T) aTr (idX c T Fs Gs) n k Ws) k j
      = phiRow c k (idA c T Fs Gs Ws j) (idZ c T Fs Gs Ws j) := by
  rw [xin_xM_gvarsT (aMat T) aTr Ws _ _ _ hk.le j, one_mul]
  unfold idPhi GenX.phiFrozen
  rw [if_pos hk]
  unfold idealPhi
  have hu : ∀ b < k, eg (fun c' => idG c T Fs Gs Ws j (Fin.castLE hk.le c')) b = idA c T Fs Gs Ws j b :=
    fun b hb => eg_castLE' hk.le _ hb
  have hm := fun b (hb : b < k) => eg_momStar c T Fs Gs hk.le hb
  refine phiRow_congr k _ _ _ _ hu fun e he => ?_
  exact idealZ_congr Fs Gs _ _ _ _ e (fun b hb => hu b (by omega)) (fun b hb => hm b (by omega))

lemma idA_col {k : ℕ} (hk : k < K T) (i : Fin n) :
    idA c T Fs Gs Ws i k = (if aTr k then Ops.linearT (1 / Real.sqrt n) (blk Ws (aMat T k))
        (fun j => phiRow c k (idA c T Fs Gs Ws j) (idZ c T Fs Gs Ws j))
      else Ops.linear (1 / Real.sqrt n) (blk Ws (aMat T k))
        (fun j => phiRow c k (idA c T Fs Gs Ws j) (idZ c T Fs Gs Ws j))) i := by
  show eg (idG c T Fs Gs Ws i) k = _
  simp only [eg, dif_pos hk]
  show GenX.gvarsT (aMat T) aTr (idX c T Fs Gs) n (K T) Ws i ⟨k, hk⟩ = _
  rw [gvarsT_col (aMat T) aTr (idX c T Fs Gs) Ws hk i]
  have hx : GenX.xin (idX c T Fs Gs) (GenX.gvarsT (aMat T) aTr (idX c T Fs Gs) n k Ws) k
      = fun j => phiRow c k (idA c T Fs Gs Ws j) (idZ c T Fs Gs Ws j) := funext (xin_ideal c T Fs Gs Ws hk)
  rw [hx]

end Prog

/-! ### The limit moments and the LLN for ideal rows -/

section LLN

variable {c : Cfg} (hc : Reg c) (T : ℕ) {Fs Gs : OuterFns} (hF : AdamMlp.OuterPL Fs) (hG : AdamMlp.OuterPL Gs)
include hc hF hG

/-- The stored limit moment of instruction k is the expectation of its moment summand over the limit rows. -/
lemma mStar_psi {k : ℕ} (hk : k < K T) :
    mStar c T Fs Gs k = ∫ ξ, psiRow c k (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) ∂(stdPi (K T)) := by
  have h := GenX.momStar_full (aMat T) aTr (fun _ => 1) hk
    (GenX.measurable_psi_zG _ _ _ (jointPL_idealPhi hc hF hG) (jointPL_idealPsi hc hF hG) _ _)
  rw [← GenX.pg_star4_eq _ _ _ _ _ hk] at h
  refine h.trans (integral_congr_ae (Filter.Eventually.of_forall fun ξ => ?_))
  have hu : ∀ b < k, eg (fun c' : Fin k => GenX.zG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (K T)
      (thStar c T Fs Gs) ξ (Fin.castLE hk.le c')) b = uStar c T Fs Gs ξ b := fun b hb => eg_castLE' hk.le _ hb
  have hm := fun b (hb : b < k) => eg_momStar c T Fs Gs hk.le hb
  exact psiRow_congr k _ _ _ _ hu fun e he =>
    idealZ_congr Fs Gs _ _ _ _ e (fun b hb => hu b (by omega)) (fun b hb => hm b (by omega))

/-- **LLN for vectors of ideal row quantities**: for row functionals q_d that are pseudo-Lipschitz through the
    events and pseudo-Lipschitz f, (1/n) Σ_i f(q(row i)) → E f(q(limit row)). No rank hypothesis: the frozen
    program is moment-free. -/
theorem ideal_rows_lln {D : ℕ} (q : Fin D → (ℕ → ℝ) → (ℕ → ℝ) → ℝ) (hq : ∀ d, GenPL (q d))
    (f : (Fin D → ℝ) → ℝ) {Lf : ℝ} {pf : ℕ} (hf : PseudoLipschitz f Lf pf) :
    ToConst (M := K T + 1) (fun n Ws => (∑ i, f (fun d => q d (idA c T Fs Gs Ws i) (idZ c T Fs Gs Ws i))) / n)
      (∫ ξ, f (fun d => q d (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ)) ∂(stdPi (K T))) := by
  have hU : ∀ b, Plx fun v : Fin (K T) → ℝ => eg v b := fun b => by
    by_cases hb : b < K T
    · simp only [eg, dif_pos hb]
      exact plx_coord _
    · simp only [eg, dif_neg hb]
      exact plx_const 0
  have hH : Plx fun v : Fin (K T) → ℝ => f fun d => q d (eg v) (idealZ c Fs Gs (eg v) (mStar c T Fs Gs)) :=
    AdamMlp.Plx.comp_vec hf fun d => hq d _ _ _ hU (plx_idealZ hc hF hG hU fun _ => plx_const _)
  obtain ⟨L, p, hpl⟩ := hH.pl
  have h := (GenX.good_frozen_of_jointPL (aMat T) aTr (fun _ => 1) (jointPL_idealPsi hc hF hG)
    (GenX.jointPL_phiFrozen_of _ _ _ (jointPL_idealPhi hc hF hG)) le_rfl).2 _ L p hpl
  unfold zStar uStar
  exact h

end LLN

end TensorEngine.Programs.NormAdamExec
