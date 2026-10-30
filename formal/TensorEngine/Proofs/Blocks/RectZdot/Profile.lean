import TensorEngine.Proofs.Blocks.RectZdot.Coef
import TensorEngine.Proofs.Blocks.RectZdot.Factor
import TensorEngine.Proofs.Blocks.Heads

set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX
open Limits (PseudoLipschitz)

#check @cholRec_diag
#check @sum_fin_pad
#check @cxU_eq
#check @integrable_stdPi_of_growth
#check @norm_rd_sub_le
#check @plx_rdc
end TensorEngine.Blocks
