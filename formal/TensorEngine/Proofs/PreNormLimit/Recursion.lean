/- The limit recursion of the pre-norm residual stream's mean square (definitions only; the depth bounds are in `Depth.lean`,
   the identification with the executed network in `Init.lean`).

   Pre-norm stream x_(l+1) = x_l + c W_l act(γ x_l / sqrt(ms(x_l) + ε))/√n with W_l iid N(0,1) (a block std σw is absorbed
   in c). If ms(x_l) → q_l then the branch input γ x_l/sqrt(ms(x_l) + ε) has mean square γ² q_l/(q_l + ε), so
   q_(l+1) = q_l + c² E act(γ sqrt(q_l/(q_l + ε)) Z)² = q_l + c² Fsq act (γ² q_l/(q_l + ε)). -/
import TensorEngine.Proofs.ResidualLimit.Stage1

noncomputable section

namespace TensorEngine.Programs.PreNorm

open TensorEngine.Programs.ResNet (qrec)

/-- F_ε(q) = E act(γ sqrt(q/(q + ε)) Z)² = `ResNet.Fsq act (γ² q/(q + ε))` (Lean's 0/0 = 0). -/
def preFsq (act : ℝ → ℝ) (ε γ : ℝ) (q : ℝ) : ℝ := Programs.ResNet.Fsq act (γ ^ 2 * (q / (q + ε)))

/-- The limit recursion q_0 = s0², q_(l+1) = q_l + c² F_ε(q_l). -/
def preQ (act : ℝ → ℝ) (ε γ s0 c : ℝ) : ℕ → ℝ := qrec (s0 ^ 2) (c ^ 2) (preFsq act ε γ)

lemma preQ_zero (act : ℝ → ℝ) (ε γ s0 c : ℝ) : preQ act ε γ s0 c 0 = s0 ^ 2 := rfl

lemma preQ_succ (act : ℝ → ℝ) (ε γ s0 c : ℝ) (l : ℕ) :
    preQ act ε γ s0 c (l + 1) = preQ act ε γ s0 c l + c ^ 2 * preFsq act ε γ (preQ act ε γ s0 c l) := rfl

end TensorEngine.Programs.PreNorm
