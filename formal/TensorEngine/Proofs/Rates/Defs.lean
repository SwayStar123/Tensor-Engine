/- Definitions the Rates claims are stated about (imported by `Generated/Rates.lean`): the explicit constants of
   the O(1/n) mean-square rates of the MLP at init (`Limits.pre`, `Limits.law`, `Limits.kernel` of
   `Limits/Defs.lean`). No proofs here; they are in `Proofs/Rates/*.lean`.

   Notation: q_l = `Limits.kernel σ φ q0 l` (the limit variance of layer l + 1's pre-activations), L the
   Lipschitz constant of φ, a = |φ 0|, n the width. The constants depend on n only through terms of relative
   size 1/n (they decrease in n; their n = 1 values bound them for every n ≥ 1, `Rates.postConst_le_one`). -/
import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.Limits.Defs

noncomputable section

namespace TensorEngine.Rates

/-- The squared Lipschitz gain of v ↦ E φ(√v Z)² at q (`Rates.gauss_sq_lip`):
    (L² + 2 a L / √q)². When a = |φ 0| = 0 it is L⁴ whatever q is. -/
def gainSq (L a q : ℝ) : ℝ := (L ^ 2 + 2 * a * L / Real.sqrt q) ^ 2

/-- C_l(n): E (ms(a^l) − P_l)² ≤ C_l(n) / n for the input a^l of layer l + 1 (a^0 = x, a^l = φ(h^l)) and its
    limit P_l (q_l = σ² P_l). C_0 = 0 (the input is fixed);
    C_(l+1) = 8 a⁴ + 48 L⁴ q_l² + (48 L⁴ / n + gainSq L a q_l) σ⁴ C_l. -/
def postConst (σ : ℝ) (φ : ℝ → ℝ) (L q0 : ℝ) (n : ℕ) : ℕ → ℝ
  | 0 => 0
  | l + 1 => 8 * |φ 0| ^ 4 + 48 * L ^ 4 * Limits.kernel σ φ q0 l ^ 2
      + (48 * L ^ 4 / n + gainSq L |φ 0| (Limits.kernel σ φ q0 l)) * σ ^ 4 * postConst σ φ L q0 n l

/-- The constant of the pre-activations' mean square: E (ms(h^(l+1)) − q_l)² ≤ (4 q_l² + (4/n + 1) σ⁴ C_l) / n. -/
def msConst (σ : ℝ) (φ : ℝ → ℝ) (L q0 : ℝ) (n l : ℕ) : ℝ :=
  4 * Limits.kernel σ φ q0 l ^ 2 + (4 / n + 1) * σ ^ 4 * postConst σ φ L q0 n l

/-- The constant of a Lψ-Lipschitz test function's average:
    E ((1/n) Σ ψ(h_i) − E ψ(√q_l Z))² ≤ Lψ² (3 q_l / 2 + (1/(2n) + 1) σ⁴ C_l / q_l) / n. -/
def testConst (σ : ℝ) (φ : ℝ → ℝ) (L Lψ q0 : ℝ) (n l : ℕ) : ℝ :=
  Lψ ^ 2 * (3 * Limits.kernel σ φ q0 l / 2
    + (1 / (2 * n) + 1) * σ ^ 4 * postConst σ φ L q0 n l / Limits.kernel σ φ q0 l)

end TensorEngine.Rates
