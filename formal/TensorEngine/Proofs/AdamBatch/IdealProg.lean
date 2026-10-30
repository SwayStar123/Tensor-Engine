/- The ideal program of a pair (Fs, Gs) at width n, frozen: its inputs read the limit moments m* (`mStar`) in place of
   its own (`GenX.phiFrozen`), so it is moment-free, with the limit rows of the moment program (`uStar`, `zStar`; its
   LLN: `IdealPW.lean`). Its rows and events (`idA`, `idZ`) and its inputs in terms of the row functions
   (`xin_ideal`). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import TensorEngine.Proofs.AdamBatch.Consistent
import TensorEngine.Proofs.Programs.Degenerate.FrozenRows

open MeasureTheory Finset

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open GenX Limits Stab InProb

variable {d : ℕ}

section Prog

variable (c : Cfg d) (T : ℕ) (Fs Gs : OuterFns c.B) {n : ℕ} (Ws : Idx (K c.B d T + 1) n → ℝ)

/-- The frozen inputs: the moments replaced by their limits m*. -/
abbrev idPhi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ :=
  GenX.phiFrozen (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K c.B d T)

/-- The ideal program's input map. -/
abbrev idX : InMap := xM (fun _ => 1) (idPhi c T Fs Gs) (idealPsi c Fs Gs)

/-- Its G-vars, rows and events (the events read m*). -/
abbrev idG : Fin n → Fin (K c.B d T) → ℝ := GenX.gvarsT (aMat c.B d T) (aTr d) (idX c T Fs Gs) n (K c.B d T) Ws
abbrev idA (i : Fin n) : ℕ → ℝ := eg (idG c T Fs Gs Ws i)
abbrev idZ (i : Fin n) : ℕ → ℝ := idealZ c Fs Gs (idA c T Fs Gs Ws i) (mStar c T Fs Gs)

lemma xin_ideal {k : ℕ} (hk : k < K c.B d T) (j : Fin n) :
    GenX.xin (idX c T Fs Gs) (GenX.gvarsT (aMat c.B d T) (aTr d) (idX c T Fs Gs) n k Ws) k j
      = phiRow c k (idA c T Fs Gs Ws j) (idZ c T Fs Gs Ws j) :=
  (xin_frozen_rowPhi (aMat c.B d T) (aTr d) (fun _ => 1) (idealPsi c Fs Gs) (phiRow c) (idealZ c Fs Gs) hk
    (fun _ _ => rfl) (fun _ _ _ _ hu hm => phiRow_congr k _ _ _ _ hu fun e _ => idealZ_congr Fs Gs _ _ _ _ e
      (fun b _ => hu b (by omega)) fun b _ => hm b (by omega)) Ws j).trans (one_mul _)

end Prog

end TensorEngine.Programs.AdamBatch
