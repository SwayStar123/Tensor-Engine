/- The ideal program of a pair (Fs, Gs) at width n, frozen: its inputs read the limit moments m* (`mStar`) in place of
   its own (`GenX.phiFrozen`), so it is moment-free and has the limit rows of the moment program (`uStar`, `zStar`;
   its LLN: `IdealPW.lean`). Its rows and events (`idA`, `idZ`), its inputs in terms of the row functions
   (`xin_ideal`), and the stored limit moments as expectations over the limit rows (`mStar_psi_of`). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import TensorEngine.Proofs.Programs.Adam.Consistent

open MeasureTheory Finset

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamMlp

open GenX Limits Stab InProb

lemma eg_castLE' {k K : ℕ} (h : k ≤ K) (w : Fin K → ℝ) {i : ℕ} (hi : i < k) :
    eg (fun c : Fin k => w (Fin.castLE h c)) i = eg w i := by
  simp only [eg, dif_pos hi, dif_pos (lt_of_lt_of_le hi h)]
  rfl

lemma eg_fin {k : ℕ} (f : ℕ → ℝ) {b : ℕ} (hb : b < k) : eg (fun c : Fin k => f c) b = f b := by
  simp only [eg, dif_pos hb]

section Prog

variable (c : Cfg) (T : ℕ) (Fs Gs : OuterFns) {n : ℕ} (Ws : Idx (K T + 1) n → ℝ)

/-- The frozen inputs: the moments replaced by their limits m*. -/
abbrev idPhi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ :=
  GenX.phiFrozen (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T)

/-- The ideal program's input map. -/
abbrev idX : InMap := xM (fun _ => 1) (idPhi c T Fs Gs) (idealPsi c Fs Gs)

/-- Its G-vars, rows and events (the events read m*). -/
abbrev idG : Fin n → Fin (K T) → ℝ := GenX.gvarsT (aMat T) aTr (idX c T Fs Gs) n (K T) Ws
abbrev idA (i : Fin n) : ℕ → ℝ := eg (idG c T Fs Gs Ws i)
abbrev idZ (i : Fin n) : ℕ → ℝ := idealZ c Fs Gs (idA c T Fs Gs Ws i) (mStar c T Fs Gs)

lemma xin_ideal {k : ℕ} (hk : k < K T) (j : Fin n) :
    GenX.xin (idX c T Fs Gs) (GenX.gvarsT (aMat T) aTr (idX c T Fs Gs) n k Ws) k j
      = phiRow c k (idA c T Fs Gs Ws j) (idZ c T Fs Gs Ws j) :=
  (xin_frozen_rowPhi (aMat T) aTr (fun _ => 1) (idealPsi c Fs Gs) (phiRow c) (idealZ c Fs Gs) hk (fun _ _ => rfl)
    (fun _ _ _ _ hu hm => phiRow_congr k _ _ _ _ hu fun e _ => idealZ_congr Fs Gs _ _ _ _ e
      (fun b _ => hu b (by omega)) fun b _ => hm b (by omega)) Ws j).trans (one_mul _)

end Prog

/-! ### The limit moments -/

section Out

variable {c : Cfg} {T : ℕ} {Fs Gs : OuterFns}

/-- The stored limit moment of instruction k is the expectation of its moment summand over the limit rows, when
    that summand is measurable along the stage-k limit row map. -/
lemma mStar_psi_of {k : ℕ} (hk : k < K T)
    (hg : Measurable fun u : Fin k → ℝ => idealPsi c Fs Gs k
      (fun b : Fin k => GenX.momStar (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T) b)
      (GenX.zG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) k
        (GenX.thetaStarG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T) k) u)) :
    mStar c T Fs Gs k = ∫ ξ, psiRow c k (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) ∂(stdPi (K T)) := by
  have h := GenX.momStar_full (aMat T) aTr (fun _ => 1) hk hg
  rw [← GenX.pg_star4_eq _ _ _ _ _ hk] at h
  refine h.trans (integral_congr_ae (Filter.Eventually.of_forall fun ξ => ?_))
  have hu : ∀ b < k, eg (fun c' : Fin k => GenX.zG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (K T)
      (thStar c T Fs Gs) ξ (Fin.castLE hk.le c')) b = uStar c T Fs Gs ξ b := fun b hb => eg_castLE' hk.le _ hb
  have hm := fun b (hb : b < k) => GenX.eg_momStar (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) hk.le hb
  exact psiRow_congr k _ _ _ _ hu fun e he =>
    idealZ_congr Fs Gs _ _ _ _ e (fun b hb => hu b (by omega)) (fun b hb => hm b (by omega))

end Out

end TensorEngine.Programs.AdamMlp
