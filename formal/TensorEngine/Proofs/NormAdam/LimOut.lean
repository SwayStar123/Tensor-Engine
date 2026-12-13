/- The limit output f*_t that the transposed pivots read (`fLim`, a stored moment of the ideal program) is the stated
   limit E[v*_t act(h2*_t)] of the executed output (`fLim_eq`: stage invariance of the limit parameters), so the
   condition ℓ'(f*_t) ≠ 0 of the relu pivot theorems can be stated on the executed output's limit (`dl_fLim`). -/
import TensorEngine.Proofs.NormAdam.NetLimit
import TensorEngine.Proofs.Programs.Adam.IdealProg
import TensorEngine.Proofs.NormAdam.Pivots

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open GenX.NonSmooth

variable {c : Cfg} {T : ℕ} {e : PExpr 1} {Fs Gs : OuterFns}
  (hc : RegA c) (hdb : ∃ B, ∀ x, |c.dact x| ≤ B) (hl : e.LipWF) (hde : ∀ x, e.eval ![x] = c.dact x)

/-- The stated limit output E[v*_t act(h2*_t)] over the limit rows of the pair (Fs, Gs). -/
abbrev outStar (c : Cfg) (T : ℕ) (Fs Gs : OuterFns) (t : ℕ) : ℝ :=
  ∫ ξ, vv c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t * c.act (h2 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t)
    ∂(stdPi (K T))

include hc hdb hl hde in
/-- **The limit output read by the transposed pivots is the stated limit of the executed output.** -/
lemma fLim_eq {t : ℕ} (ht : t ≤ T) : fLim c T (Fstar c T) (Gstar c T) t = outStar c T (Fstar c T) (Gstar c T) t := by
  have hkb : oI t < bI t := by
    unfold oI bI
    omega
  have h : mStar c T (Fstar c T) (Gstar c T) (oI t) = outStar c T (Fstar c T) (Gstar c T) t :=
    AsNet.mStar_out hc hdb hl hde ht
  rw [← h]
  show eg (fun i : Fin (bI t) => GenX.pg (pTh c T (Fstar c T) (Gstar c T) (bI t)) 4 i i) _ =
    GenX.pg (thStar c T (Fstar c T) (Gstar c T)) 4 _ _
  rw [AdamMlp.eg_fin (fun j => GenX.pg (pTh c T (Fstar c T) (Gstar c T) (bI t)) 4 j j) hkb, thStar,
    GenX.momStar_eq _ _ _ _ _ (oI_lt_K ht), GenX.momStar_eq _ _ _ _ _ hkb]

include hc hdb hl hde in
/-- ℓ' nonzero at the stated limit outputs is ℓ' nonzero at the outputs the pivot theorems read. -/
lemma dl_fLim (hdl : ∀ t < T, c.dl (outStar c T (Fstar c T) (Gstar c T) t) ≠ 0) :
    ∀ t < T, c.dl (fLim c T (Fstar c T) (Gstar c T) t) ≠ 0 := fun t ht => by
  rw [fLim_eq hc hdb hl hde ht.le]
  exact hdl t ht

end TensorEngine.Programs.NormAdamExec
