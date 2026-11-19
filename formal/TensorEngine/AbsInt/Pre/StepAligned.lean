/- Step precondition of a linear op whose update is aligned with the unchanged input it acts on, a use not under a
   route (`supportOver = none`): at init `Pre.freshGaussianLinear`; at step t the executed `Ops.linear` with weights
   `W0 + U`, any update `U` (its fourth moment from the declaration), the input's fourth moment from its init
   certificate, and the engine's update gain at least the fan-in.
   Two-sided: `U` the outer product `δ x0ᵀ` (SGD's update shape) with a declared upper bound on `δ`, on any input
   law, the gain exactly the fan-in ("aligned"). -/
import TensorEngine.AbsInt.Pre.StepLinear

namespace TensorEngine.AbsInt.Pre

open Rules MeasureTheory

variable {Ω : Type*} [MeasurableSpace Ω]

/-- The update's entry mean square `Σ_j |U_j|² / size` for parameter `p` at `N`. -/
noncomputable def updateMs (U : Update Ω) (p : String) (N : ℝ) (ω : Ω) : ℝ :=
  (∑ j ∈ Finset.range (U.size p N), |U.val p N ω j| ^ 2) / U.size p N

/-- An aligned linear op's constants beyond `N0`: fan-in in `[a, b] N^f`, `kf²` in `[kLo, kHi] N^(2κ)`, the update's
    lower mean square `sLo` and the outer factor's upper bound `D` (`E ms(δ) E ms(x0) ≤ D N^(2 mu)`). -/
structure OuterConsts where
  a : ℝ
  b : ℝ
  kLo : ℝ
  kHi : ℝ
  sLo : ℝ
  D : ℝ
  N0 : ℝ

/-- The change constants of a linear op acting by an aligned update on its unchanged input, `C4` the update's
    declared fourth-moment constant, `M` the input's effective init entry fourth moment (`Cert.m4e`; it bounds
    `E ms(x0)²`): upper `kHi b² √(M C4)`, lower `kLo a² (sLo² / D) lo_x` when `two`; none without `M`. -/
noncomputable def linearOuterκΔ (CΔ : OuterConsts) (C4 : ℝ) (two : Bool) :
    UpdateDecl → List StepCert → Option (ℝ × Option ℝ × ℝ)
  | _, [c] => c.1.m4e.map fun Q => (CΔ.kHi * CΔ.b ^ 2 * √(Q * C4),
    if two then c.1.lo.map (CΔ.kLo * CΔ.a ^ 2 * (CΔ.sLo ^ 2 / CΔ.D) * ·) else none, max c.1.N0 CΔ.N0)
  | _, _ => none

/-- Linear at step t with an aligned update on an unchanged input: any `U` (any law, any dependence on `x0` and `W`)
    whose fourth moment is declared (`(m, C4)`, needed at order 4; the input's from its certificate). Two-sided only
    for the aligned gain and `U = δ x0ᵀ` (SGD's update shape, or t steps on one input; not `Σ_s δ_s x_sᵀ` with
    `x_s ≠ x0`), `δ` of any law and dependence on `x0` with `E ms(δ) E ms(x0) ≤ D N^(2 mu)`. Only a use not under a
    route (a routed use's shared / local split is open). -/
def linearStepOuter (C : LinearConsts) (CΔ : OuterConsts) (two : Bool) : StepPrecond Ω :=
  fun A r asm S d n μ U ins od =>
  ∃ j t σ m g p k st rk gu pg kf W C4 gauss, ins = [(j, t)] ∧
    freshGaussianLinear C gauss A r asm S n.toNode μ ⟨[t.dim], [t.v0]⟩ od ∧ t.vt = t.v0 ∧
    n.op.p = some ⟨some σ, some m, g⟩ ∧ n.op.op.paramName = some p ∧ n.op.ctx.factor = some k ∧
    n.order = 2 ∧ n.needs = 4 ∧ d.moment p 4 = some (m, C4) ∧ structureOf n.op.op n.op.ctx.assumptions = pure st ∧
    rankOf n.op.op n.op.ctx.assumptions = pure rk ∧
    updateGains (fans n.op.op).1 (fans n.op.op).2 st (positionsOf n.op.op) rk = pure [gu] ∧
    (∀ d, propagationGain (fans n.op.op).1 (fans n.op.op).2 (shareOf n.op.op n.op.ctx.assumptions d) = pure pg) ∧
    n.op.op.supportOver = none ∧ n.exec = linearExec od t.dim kf W ∧
    n.execT U = linearExec od t.dim kf (fun N ω i l => W N ω i l + updateRows U p t.dim N ω i l) ∧
    n.κΔ = linearOuterκΔ CΔ C4 two ∧ Exp.val A r (fans n.op.op).1 ≤ Exp.val A r gu ∧
    (two → Exp.val A r gu = Exp.val A r (fans n.op.op).1 ∧ 0 < CΔ.a ∧ 0 < CΔ.kLo ∧ 0 < CΔ.sLo ∧ 0 < CΔ.D) ∧
    ∀ N : ℝ, 1 ≤ N → CΔ.N0 ≤ N → 0 < od N ∧ U.size p N = od N * t.dim N ∧
      (∀ j, AEStronglyMeasurable (fun ω => U.val p N ω j) μ) ∧
      (t.dim N : ℝ) ≤ CΔ.b * N ^ Exp.val A r (fans n.op.op).1 ∧ kf N ^ 2 ≤ CΔ.kHi * N ^ (2 * Exp.val A r k) ∧
      (two → CΔ.a * N ^ Exp.val A r (fans n.op.op).1 ≤ t.dim N ∧ CΔ.kLo * N ^ (2 * Exp.val A r k) ≤ kf N ^ 2 ∧
        (∃ δ : Ω → ℕ → ℝ, (∀ ω i l, i < od N → l < t.dim N →
          updateRows U p t.dim N ω i l = δ ω i * t.v0 N ω l) ∧ Integrable (fun ω => ms (od N) (δ ω)) μ ∧
          (∫ ω, ms (od N) (δ ω) ∂μ) * ems μ t.dim t.v0 N ≤ CΔ.D * N ^ (2 * Exp.val A r m)) ∧
        CΔ.sLo * N ^ (2 * Exp.val A r m) ≤ ∫ ω, updateMs U p N ω ∂μ)

end TensorEngine.AbsInt.Pre
