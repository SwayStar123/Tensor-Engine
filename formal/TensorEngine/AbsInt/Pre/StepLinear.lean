/- Step precondition of a linear op with a live parameter on an unchanged input: at init `Pre.freshGaussianLinear`;
   at step t the executed `Ops.linear` with weights `W0 + U`, U's rows L²-orthogonal of second moment u² and
   independent of the input (an independence model of the update, not a gradient update), the fan-in, u² and the
   multiplier's square within explicit bounds, and the engine's update gain (`updateGains` for the declared
   structure) at least half the fan-in, exactly half when two-sided. -/
import TensorEngine.AbsInt.Pre.Linear
import TensorEngine.AbsInt.Step

namespace TensorEngine.AbsInt.Pre

open Rules MeasureTheory

variable {Ω : Type*} [MeasurableSpace Ω]

/-- The change constants of a linear op acting by its update on an unchanged input: `linearκ CΔ` of the input's init
    certificate, the lower constant only when `two`. -/
def linearStepκΔ (CΔ : LinearConsts) (two : Bool) : UpdateDecl → List StepCert → ℝ × Option ℝ × ℝ := fun _ cs =>
  let k := linearκ CΔ (cs.map (·.1))
  (k.1, if two then k.2.1 else none, k.2.2)

/-- Parameter `p`'s update entries as row-major weights with `n N` columns. -/
def updateRows (U : Update Ω) (p : String) (n : ℝ → ℕ) : ℝ → Ω → ℕ → ℕ → ℝ := fun N ω i l =>
  U.val p N ω (i * n N + l)

/-- Linear at step t on the ray `(A, r)`: one input `t`, unchanged (`vt = v0`), within `freshGaussianLinear C` on its
    init values; a live parameter `p` of update exponent `m`; change order and need 2. It runs `linearExec od t.dim kf`
    with weights `W` at init and `W + U` (`updateRows U p`) at step t, U's rows fresh against the input (`FreshRows`,
    second moment `u²`, at every `N ≥ 1`); beyond `CΔ.N0` the output is nonempty and the fan-in, `u²` and `kf²` are
    within `CΔ`'s bounds of `N^(val fan_in)`, `N^(2 val m)`, `N^(2 val k)` (lower constants positive). The engine's
    update gain `gu` (`updateGains` for the declared structure and rank) is one term with `val fan_in ≤ 2 val gu`,
    equal when `two` (the "independent" structure); constants `linearStepκΔ CΔ two`.
    Rows independent of `x0` with exact second moment `u²` are an independence model: a gradient update `g x0ᵀ`
    (SGD's, Adam's) is correlated with `x0`, so this does not cover those updates (`Pre.linearStepOuter` does, for
    SGD's outer product). The `u²` bounds are assumed here,
    not derived from the declaration (`UpdateDecl.MomentSat` / `CrossSat` are not used). -/
def linearStepUpdate (C CΔ : LinearConsts) (two : Bool) : StepPrecond Ω := fun A r asm _ n μ U ins od =>
  ∃ j t σ m g p k st rk gu pg kf u W, ins = [(j, t)] ∧
    freshGaussianLinear C A r asm n.toNode μ ⟨[t.dim], [t.v0]⟩ od ∧ t.vt = t.v0 ∧
    n.op.p = some ⟨some σ, some m, g⟩ ∧ n.op.op.paramName = some p ∧ n.op.ctx.factor = some k ∧
    n.order = 2 ∧ n.needs = 2 ∧ structureOf n.op.op n.op.ctx.assumptions = pure st ∧
    rankOf n.op.op n.op.ctx.assumptions = pure rk ∧
    updateGains (fans n.op.op).1 (fans n.op.op).2 st (positionsOf n.op.op) rk = pure [gu] ∧
    propagationGain (fans n.op.op).1 (fans n.op.op).2 (shareOf n.op.op n.op.ctx.assumptions) = pure pg ∧
    n.exec = linearExec od t.dim kf W ∧
    n.execT U = linearExec od t.dim kf (fun N ω i l => W N ω i l + updateRows U p t.dim N ω i l) ∧
    n.κΔ = linearStepκΔ CΔ two ∧ 0 < CΔ.a ∧ 0 < CΔ.sLo ∧ 0 < CΔ.kLo ∧
    (∀ N : ℝ, 1 ≤ N → FreshRows μ t.dim od t.v0 (updateRows U p t.dim) u N) ∧
    Exp.val A r (fans n.op.op).1 ≤ 2 * Exp.val A r gu ∧ (two → 2 * Exp.val A r gu = Exp.val A r (fans n.op.op).1) ∧
    ∀ N : ℝ, 1 ≤ N → CΔ.N0 ≤ N → 0 < od N ∧
      CΔ.a * N ^ Exp.val A r (fans n.op.op).1 ≤ t.dim N ∧ (t.dim N : ℝ) ≤ CΔ.b * N ^ Exp.val A r (fans n.op.op).1 ∧
      CΔ.sLo * N ^ (2 * Exp.val A r m) ≤ u N ^ 2 ∧ u N ^ 2 ≤ CΔ.sHi * N ^ (2 * Exp.val A r m) ∧
      CΔ.kLo * N ^ (2 * Exp.val A r k) ≤ kf N ^ 2 ∧ kf N ^ 2 ≤ CΔ.kHi * N ^ (2 * Exp.val A r k)

end TensorEngine.AbsInt.Pre
