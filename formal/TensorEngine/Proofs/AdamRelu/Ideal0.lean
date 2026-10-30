/- The ideal relu Adam program without the no-atom hypothesis: well-formed piecewise expressions only.

   For any Lipschitz pair (Fs, Gs) the ideal program of the relu configuration has well-formed piecewise
   nonlinearities (`Hyp0.prog`: `AdamMlp.progWF` with act' = step(var 0); every unit step is allowed with the zero
   measure). Consequences used later: the limit row map is measurable with polynomial growth and the pivot machinery
   of the piecewise master theorem (`NonSmooth.pivot_ne_pw`) applies (`PivPos.lean`). -/
import TensorEngine.Proofs.AdamRelu.Cfg
import TensorEngine.Proofs.Programs.Adam.RowPW

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.AdamRelu

open AdamMlp GenX GenX.NonSmooth

/-- The hypotheses of the kink-free ideal program: relu configuration, Lipschitz limit outer functions. -/
structure Hyp0 (c : Cfg) (Fs Gs : OuterFns) : Prop where
  hc : RegR c
  hF : OuterPL Fs
  hG : OuterPL Gs

variable {c : Cfg} {Fs Gs : OuterFns} (H0 : Hyp0 c Fs Gs)
include H0

/-- The ideal program has well-formed piecewise nonlinearities. -/
lemma Hyp0.prog : ProgWF (idealPhi c Fs Gs) (idealPsi c Fs Gs) :=
  progWF (e := .step (.var 0)) H0.hc.regA trivial H0.hc.hde H0.hF H0.hG

/-- Every ideal event is a well-formed piecewise expression of the variables. -/
lemma Hyp0.pw0Z {a : ℕ} (e' : ℕ) :
    PW (0 : Measure Unit) (fun _ => (0 : Fin (a + a) → ℝ)) fun v => zV c Fs Gs v e' :=
  pw0_idealZ (e := .step (.var 0)) H0.hc.regA trivial H0.hc.hde H0.hF H0.hG e'

end TensorEngine.Programs.AdamRelu
