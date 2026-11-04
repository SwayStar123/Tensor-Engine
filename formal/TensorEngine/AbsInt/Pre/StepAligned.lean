/- Step precondition of a linear op whose update is aligned with the unchanged input it acts on: at init
   `Pre.freshGaussianLinear`; at step t the executed `Ops.linear` with weights `W0 + U`, any update `U` (its second
   moment from the declaration), an input of bounded mean-square spread, and the engine's update gain at least the
   fan-in. Two-sided: `U` the outer product `δ x0ᵀ` (SGD's first step), the gain exactly the fan-in ("aligned"). -/
import TensorEngine.AbsInt.Pre.StepLinear

namespace TensorEngine.AbsInt.Pre

open Rules MeasureTheory

variable {Ω : Type*} [MeasurableSpace Ω]

/-- The update's entry mean square `Σ_j |U_j|² / size` for parameter `p` at `N`. -/
noncomputable def updateMs (U : Update Ω) (p : String) (N : ℝ) (ω : Ω) : ℝ :=
  (∑ j ∈ Finset.range (U.size p N), |U.val p N ω j| ^ 2) / U.size p N

/-- The change constants of a linear op acting by an aligned update on its unchanged input: upper
    `kHi b² Bx hi_x C_U` (`C_U` the declared second-moment constant of `p`'s update), lower `kLo a² bx sLo lo_x`
    when `two`, threshold `max N0_x CΔ.N0`. -/
noncomputable def linearOuterκΔ (CΔ : LinearConsts) (bx Bx : ℝ) (p : String) (two : Bool) :
    UpdateDecl → List StepCert → ℝ × Option ℝ × ℝ
  | d, [c] => (CΔ.kHi * CΔ.b ^ 2 * Bx * c.1.hi * ((d.moment p 2).map (·.2)).getD 0,
      if two then c.1.lo.map (CΔ.kLo * CΔ.a ^ 2 * bx * CΔ.sLo * ·) else none, max c.1.N0 CΔ.N0)
  | _, _ => (0, none, 0)

/-- Linear at step t with an aligned update, on the ray `(A, r)`: one input `t`, unchanged (`vt = v0`), within
    `freshGaussianLinear C` on its init values; a live parameter `p` of update exponent `m`; change order and need 2.
    It runs `linearExec od t.dim kf` with weights `W` at init and `W + U` (`updateRows U p`) at step t; the engine's
    update gain `gu` (`updateGains` for the declared structure and rank) is one term with `val fan_in ≤ val gu`;
    constants `linearOuterκΔ CΔ bx Bx p two`. Beyond `CΔ.N0`: the output is nonempty, `U` has `od · n_in` entries,
    each a.e.-strongly measurable (any law, any dependence on `x0` and `W`), the fan-in at most `b N^(val fan_in)`,
    `kf² ≤ kHi N^(2 val k)`, and a.s. `ms(x0) ≤ Bx E ms(x0)`. The update's size comes from the declaration
    (`UpdateDecl.MomentSat` at order 2, exponent `m`). When `two`: the gain is exactly the fan-in, the fan-in at
    least `a N^(val fan_in)`, `kf² ≥ kLo N^(2 val k)`, a.s. `ms(x0) ≥ bx E ms(x0)`, `U` is the outer product
    `U_il = δ_i x0_l` for some random `δ` (SGD's first step: `δ` the learning rate times the output gradient), and
    `E ms(U) ≥ sLo N^(2 val m)` (the declaration bounds it only above); lower constants positive. `CΔ.sHi` is unused.
    Two-sided covers t steps on the same input (`Σ_s δ_s x0ᵀ = (Σ_s δ_s) x0ᵀ`), not `U = Σ_s δ_s x_sᵀ` with inputs
    `x_s ≠ x0` (non-cancellation is not derived); the upper bound covers any `U`. -/
def linearStepOuter (C CΔ : LinearConsts) (bx Bx : ℝ) (two : Bool) : StepPrecond Ω := fun A r asm _ n μ U ins od =>
  ∃ j t σ m g p k st rk gu pg kf W, ins = [(j, t)] ∧
    freshGaussianLinear C A r asm n.toNode μ ⟨[t.dim], [t.v0]⟩ od ∧ t.vt = t.v0 ∧
    n.op.p = some ⟨some σ, some m, g⟩ ∧ n.op.op.paramName = some p ∧ n.op.ctx.factor = some k ∧
    n.order = 2 ∧ n.needs = 2 ∧ structureOf n.op.op n.op.ctx.assumptions = pure st ∧
    rankOf n.op.op n.op.ctx.assumptions = pure rk ∧
    updateGains (fans n.op.op).1 (fans n.op.op).2 st (positionsOf n.op.op) rk = pure [gu] ∧
    propagationGain (fans n.op.op).1 (fans n.op.op).2 (shareOf n.op.op n.op.ctx.assumptions) = pure pg ∧
    n.exec = linearExec od t.dim kf W ∧
    n.execT U = linearExec od t.dim kf (fun N ω i l => W N ω i l + updateRows U p t.dim N ω i l) ∧
    n.κΔ = linearOuterκΔ CΔ bx Bx p two ∧ 0 ≤ Bx ∧ Exp.val A r (fans n.op.op).1 ≤ Exp.val A r gu ∧
    (two → Exp.val A r gu = Exp.val A r (fans n.op.op).1 ∧ 0 < CΔ.a ∧ 0 < CΔ.kLo ∧ 0 < bx ∧ 0 < CΔ.sLo) ∧
    ∀ N : ℝ, 1 ≤ N → CΔ.N0 ≤ N → 0 < od N ∧ U.size p N = od N * t.dim N ∧
      (∀ j, AEStronglyMeasurable (fun ω => U.val p N ω j) μ) ∧
      (t.dim N : ℝ) ≤ CΔ.b * N ^ Exp.val A r (fans n.op.op).1 ∧ kf N ^ 2 ≤ CΔ.kHi * N ^ (2 * Exp.val A r k) ∧
      (∀ᵐ ω ∂μ, ms (t.dim N) (t.v0 N ω) ≤ Bx * ems μ t.dim t.v0 N) ∧
      (two → CΔ.a * N ^ Exp.val A r (fans n.op.op).1 ≤ t.dim N ∧ CΔ.kLo * N ^ (2 * Exp.val A r k) ≤ kf N ^ 2 ∧
        (∀ᵐ ω ∂μ, bx * ems μ t.dim t.v0 N ≤ ms (t.dim N) (t.v0 N ω)) ∧
        (∃ δ : Ω → ℕ → ℝ, ∀ ω i l, i < od N → l < t.dim N →
          updateRows U p t.dim N ω i l = δ ω i * t.v0 N ω l) ∧
        CΔ.sLo * N ^ (2 * Exp.val A r m) ≤ ∫ ω, updateMs U p N ω ∂μ)

end TensorEngine.AbsInt.Pre
