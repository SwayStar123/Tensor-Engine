/- `InProb.ToZero` (two-sided: P(ε ≤ |Y|) → 0) is `GenX.ToZero` (one-sided, `Degenerate/FrozenStab.lean`) of |Y|;
   the two coincide on nonnegative quantities (mean squares, norms). -/
import TensorEngine.Proofs.Programs.InProb.Prob
import TensorEngine.Proofs.Programs.Degenerate.FrozenStab

namespace TensorEngine.Programs.InProb

variable {M : ℕ}

lemma toZero_iff_genX (Y : RV M) : ToZero Y ↔ GenX.ToZero fun n Ws => |Y n Ws| := Iff.rfl

lemma toZero_iff_genX_of_nonneg {Y : RV M} (h : ∀ n Ws, 0 ≤ Y n Ws) : ToZero Y ↔ GenX.ToZero Y := by
  rw [toZero_iff_genX]
  have : (fun n Ws => |Y n Ws|) = Y := funext fun n => funext fun Ws => abs_of_nonneg (h n Ws)
  rw [this]

end TensorEngine.Programs.InProb
