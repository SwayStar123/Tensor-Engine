/- `InProb.ToZero` (two-sided: P(ε ≤ |Y|) → 0) is `GenX.ToZeroAbove` (one-sided, `Degenerate/FrozenStab.lean`) of |Y|;
   the two coincide on nonnegative quantities (mean squares, norms). -/
import TensorEngine.Proofs.Programs.Degenerate.FrozenStab
import TensorEngine.Proofs.Programs.InProb.Prob

namespace TensorEngine.Programs.InProb

variable {M : ℕ}

lemma toZero_iff_genX (Y : RV M) : ToZero Y ↔ GenX.ToZeroAbove fun n Ws => |Y n Ws| := Iff.rfl

end TensorEngine.Programs.InProb
