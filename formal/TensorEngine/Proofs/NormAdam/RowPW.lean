/- The ideal program of the NormAdam net at stage a, variables v = (moments, row): every Lipschitz pair has
   well-formed piecewise nonlinearities (`PairHyp.prog`, the net's `AdamNet.pw0_prog` through `idealPhi_ab`), and its
   first-layer and gain rows (`h1`, `gm`, `dA`, `dx`, `sc`, `h2` of `Construction.lean`) are piecewise, instances of
   the net's regular row expressions (`AdamNet.pw0_reR`). -/
import TensorEngine.Proofs.NormAdam.NetLimit

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open GenX GenX.NonSmooth

/-! ### The ideal program at stage a: variables v = (moments, row) -/

section Ideal

variable {a : ℕ}

/-- The ideal events of the variables, read at their moments. -/
abbrev zV (c : Cfg) (Fs Gs : OuterFns) (v : Fin (a + a) → ℝ) : ℕ → ℝ := idealZ c Fs Gs (rowV v) (momV v)

variable {c : Cfg} {Fs Gs : OuterFns} {e : PExpr 1}

/-- A Lipschitz pair (Fs, Gs) for a configuration with act' the bounded, Lipschitz-well-formed piecewise expression
    e. -/
structure PairHyp (c : Cfg) (e : PExpr 1) (Fs Gs : OuterFns) : Prop where
  hc : RegA c
  hdb : ∃ B, ∀ x, |c.dact x| ≤ B
  hl : e.LipWF
  hde : ∀ x, e.eval ![x] = c.dact x
  hF : AdamMlp.OuterPL Fs
  hG : AdamMlp.OuterPL Gs

lemma PairHyp.reg (H : PairHyp c e Fs Gs) : (AsNet.net c e).RegPW :=
  AsNet.net_reg H.hc H.hl.wf (AdamNet.kerPW_of H.hdb H.hl H.hde)

/-- A regular row expression of the net, read at the ideal events, is piecewise in the variables. -/
lemma PairHyp.pw0_reR (H : PairHyp c e Fs Gs) (t : ℕ) {E : AdamNet.RE AsNet.Tg AsNet.Vc}
    (hE : E.RegPW (AsNet.net c e).Bdd) {q : RowFn} (hq : ∀ u z, (AsNet.net c e).reR u z t E = q u (AsNet.zs z)) :
    PW (0 : Measure Unit) (fun _ => (0 : Fin (a + a) → ℝ)) fun v => q (rowV v) (zV c Fs Gs v) :=
  (AdamNet.pw0_reR ((AsNet.net c e).idealZ (AsNet.ofPair Fs Gs))
    (AdamNet.pw0_idealZ H.reg (AsNet.outerPL_ofPair H.hF H.hG)) H.reg t hE).congr fun v => by
    simp only [hq]
    congr 1
    exact funext (AsNet.idealZ_ab H.hde _ _ _ _)

/-- **The ideal program of a Lipschitz pair has well-formed piecewise nonlinearities** (no atom condition). -/
theorem PairHyp.prog (H : PairHyp c e Fs Gs) : ProgWF (idealPhi c Fs Gs) (idealPsi c Fs Gs) := by
  have hφ : (AsNet.net c e).idealPhi (AsNet.ofPair Fs Gs) = idealPhi c Fs Gs :=
    funext (AsNet.idealPhi_ab H.hde Fs Gs)
  have hψ : (AsNet.net c e).idealPsi (AsNet.ofPair Fs Gs) = idealPsi c Fs Gs :=
    funext (AsNet.idealPsi_ab H.hde Fs Gs)
  exact hφ ▸ hψ ▸ AdamNet.pw0_prog H.reg (AsNet.outerPL_ofPair H.hF H.hG)

end Ideal

end TensorEngine.Programs.NormAdamExec
