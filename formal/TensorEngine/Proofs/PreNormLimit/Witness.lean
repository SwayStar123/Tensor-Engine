/- Non-vacuity witnesses and the probability of the operator-norm event for the pre-norm network: tanh with the logistic loss
   meets the regularity hypotheses of the program limit (and the norm's scale sN ε is Lipschitz for ε > 0); relu with the
   logistic loss meets the pointwise bounds of the one-step theorem; the engine's depth ray satisfies the hypotheses of the
   one-step theorem for every depth (reused from the no-norm network, whose statements do not involve the norm); the
   operator-norm event fails with probability ≤ L (81 e^(-8))^n → 0 (the matrices are the program's, as in `ResNet.rW0`). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.PreNormLimit.ExecProg
import TensorEngine.Proofs.ResidualLimit.Witness
import TensorEngine.Proofs.ResidualLimit.Prob
import TensorEngine.Proofs.NormLimit.Scale

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.PreNorm

/-- tanh and the logistic loss meet the regularity hypotheses of the program limit, and the norm's scale is Lipschitz for
    ε > 0. -/
lemma tanh_logistic_prenorm_regular :
    GenX.Lip Real.tanh ∧ GenX.Lip (fun y => 1 - Real.tanh y ^ 2) ∧ (∃ B : ℝ, ∀ x, |1 - Real.tanh x ^ 2| ≤ B) ∧
      GenX.Lip GenX.dlogistic ∧ ∀ ε : ℝ, 0 < ε → GenX.Lip (NormNet.sN ε) :=
  ⟨ResNet.tanh_logistic_regular.1, ResNet.tanh_logistic_regular.2.1, ResNet.tanh_logistic_regular.2.2.1,
    ResNet.tanh_logistic_regular.2.2.2, fun _ hε => NormNet.sN_lip hε⟩

/-- The program's block matrices are the same as the no-norm network's (`ResNet.rW0` and `PreNorm.rW0` are the same
    definition), so the operator-norm event has the same probability bound. -/
theorem blocks_opNorm_bad_le (L n : ℕ) :
    matsLaw (L + 3) n {Ws | ¬ ∀ l, l < L → Stab.OpNormLe (fun i j => rW0 L Ws l i j / Real.sqrt n) 8}
      ≤ ENNReal.ofReal (L * (81 * Real.exp (-8)) ^ n) :=
  ResNet.blocks_opNorm_bad_le L n

theorem blocks_opNorm_tendsto (L : ℕ) :
    Tendsto (fun n => matsLaw (L + 3) n
      {Ws | ¬ ∀ l, l < L → Stab.OpNormLe (fun i j => rW0 L Ws l i j / Real.sqrt n) 8}) atTop (𝓝 0) :=
  ResNet.blocks_opNorm_tendsto L

end TensorEngine.Programs.PreNorm
