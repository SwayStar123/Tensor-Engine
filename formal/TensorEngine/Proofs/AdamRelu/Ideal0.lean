/- The ideal relu Adam program without the no-atom hypothesis: well-formed piecewise expressions only.

   For any Lipschitz pair (Fs, Gs) the ideal program of the relu configuration has well-formed piecewise
   nonlinearities (`AdamMlp.PairHyp.prog` of `Hyp0.pair`, act' = step(var 0); every unit step is allowed with the
   zero measure). Consequences used later: the limit row map is measurable with polynomial growth and the pivot machinery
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

/-- The Lipschitz pair with act' = step(var 0). -/
lemma Hyp0.pair : PairHyp c (.step (.var 0)) Fs Gs := ⟨H0.hc.regA, trivial, eval_step_var H0.hc.dact, H0.hF, H0.hG⟩

end TensorEngine.Programs.AdamRelu
