import TensorEngine.Proofs.Limits.Defs

/-! Definitions of the homogeneous MLP rate (`hom*`): the plain MLP of `mlp_init_rate` with φ positively homogeneous,
whose exact gain is σ² G(1). -/

open MeasureTheory

noncomputable section

namespace TensorEngine.Rates

open Limits

section Hom

variable (σ : ℝ) (φ : ℝ → ℝ) (q0 : ℝ) (n : ℕ)

/-- G(1) = E φ(Z)² and κ = Var φ(Z)², Z ~ N(0, 1). -/
def homG : ℝ := gaussAvg (fun z => φ z ^ 2) 1

def homKappa : ℝ := gaussAvg (fun z => φ z ^ 4) 1 - homG φ ^ 2

/-- S_l bounds E ms(a^l)² (a^l the l-th layer input): E ms(a^l)² ≤ S_l with S_0 = q0², S_(l+1) = σ⁴ (G(1)² + κ/n) S_l,
    from E (ms(a^(l+1))² | past) = V² (G(1)² + κ/n), V = σ² ms(a^l). -/
def homSq : ℕ → ℝ
  | 0 => q0 ^ 2
  | l + 1 => σ ^ 4 * (homG φ ^ 2 + homKappa φ / n) * homSq l

/-- C_l(n): E (ms(a^l) − P_l)² ≤ C_l(n)/n (P_l = `postKernel`); C_0 = 0, C_(l+1) = σ⁴ (κ S_l + G(1)² C_l)
    (exact conditional variance κ V² and gain G(1) V). -/
def homConst : ℕ → ℝ
  | 0 => 0
  | l + 1 => σ ^ 4 * (homKappa φ * homSq σ φ q0 n l + homG φ ^ 2 * homConst l)

/-- E (ms(h^(l+1)) − q_l)² ≤ homMs/n: σ⁴ (2 S_l + C_l). -/
def homMs (l : ℕ) : ℝ := σ ^ 4 * (2 * homSq σ φ q0 n l + homConst σ φ q0 n l)

/-- κ ≥ 0 (a variance) is a hypothesis: without integrability the Bochner integrals default to 0. -/
theorem homSq_nonneg (hκ : 0 ≤ homKappa φ) (l : ℕ) : 0 ≤ homSq σ φ q0 n l := by
  induction l with
  | zero => exact sq_nonneg _
  | succ l ih => exact mul_nonneg (mul_nonneg (by positivity) (by positivity)) ih

theorem homConst_nonneg (hκ : 0 ≤ homKappa φ) (l : ℕ) : 0 ≤ homConst σ φ q0 n l := by
  induction l with
  | zero => exact le_rfl
  | succ l ih =>
    exact mul_nonneg (by positivity)
      (add_nonneg (mul_nonneg hκ (homSq_nonneg σ φ q0 n hκ l)) (mul_nonneg (sq_nonneg _) ih))

end Hom

end TensorEngine.Rates
