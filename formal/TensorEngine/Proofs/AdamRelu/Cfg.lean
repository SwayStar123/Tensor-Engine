/- The relu MLP configuration of the Adam limit claims (`Generated/AdamRelu.lean`). -/
import TensorEngine.Proofs.Programs.Adam.Defs
import TensorEngine.Proofs.Programs.NonSmooth.Defs

noncomputable section

namespace TensorEngine.Programs.AdamRelu

open AdamMlp GenX GenX.NonSmooth

/-- The relu network: act = relu (`Ops.relu`), act' = 1[· > 0], loss derivative ℓ', learning rate η, Adam β₁, β₂, ε. -/
def rcfg (dl : ℝ → ℝ) (η β₁ β₂ ε : ℝ) : Cfg := ⟨Ops.relu, heav, dl, η, β₁, β₂, ε⟩

end TensorEngine.Programs.AdamRelu
