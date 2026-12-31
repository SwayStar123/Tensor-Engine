/- The Adam MLP with act' a Lipschitz piecewise expression e: the no-atom hypothesis (`KinkFree`: e
   has no atom along the limit pre-activations h1*_r, r < T, and h2*_t, t ≤ T), and the stored limit output as the
   expectation over the limit rows (`mStar_oI`). -/
import TensorEngine.Proofs.Programs.Adam.Exec
import TensorEngine.Proofs.Programs.Adam.IdealProg
import TensorEngine.Proofs.Programs.Adam.RowPW

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.AdamMlp

open GenX GenX.NonSmooth

/-- **The no-atom hypothesis**: e has no atom along the limit pre-activations h1*_r (r < T, read by h1_(r+1)) and
    h2*_t (t ≤ T, read by δh2_t) of the ideal program of (Fs, Gs). -/
def KinkFree (c : Cfg) (T : ℕ) (e : PExpr 1) (Fs Gs : OuterFns) : Prop :=
  (∀ r < T, e.NoKinkAtom (stdPi (K T)) fun ξ => ![h1 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) r]) ∧
    ∀ t ≤ T, e.NoKinkAtom (stdPi (K T)) fun ξ => ![h2 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t]

variable {c : Cfg} {T : ℕ} {e : PExpr 1} {Fs Gs : OuterFns}

/-- The stored limit output is the stated limit output E[v*_t act(h2*_t)]. -/
lemma mStar_oI (H : PairHyp c e Fs Gs) {t : ℕ} (ht : t ≤ T) :
    mStar c T Fs Gs (oI t) = ∫ ξ, vv c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t
      * c.act (h2 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t) ∂(stdPi (K T)) := by
  rw [mStar_psi_of (by unfold oI K; omega) (H.prog.measurable_psi _ _ _)]
  simp only [psiRow_oI]

end TensorEngine.Programs.AdamMlp
