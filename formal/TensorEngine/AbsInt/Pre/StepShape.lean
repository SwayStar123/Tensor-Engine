/- Step preconditions of the shape-preserving kinds: the init precondition of `Pre/Shape.lean` on the input's init
   values, the op executed at step t as at init (no parameter enters it), and the change constants. -/
import TensorEngine.AbsInt.Pre.Shape
import TensorEngine.AbsInt.Step

namespace TensorEngine.AbsInt.Pre

variable {Ω : Type*} [MeasurableSpace Ω]

/-- The kinds whose generated forward and change rules are their input (`depth_stack`'s change rule weights the
    input's change by `1/sources`, so it is not one). -/
def identityStepKinds : List String := ["stream", "stop_gradient", "spatial_pool"]

/-- The change constants of a transfer that keeps the input's change certificate. -/
def passκΔ : UpdateDecl → List StepCert → ℝ × Option ℝ × ℝ
  | _, [c] => (c.2.hi, c.2.lo, c.2.N0)
  | _, _ => (0, none, 0)

/-- The change constants of `scale` at the input's moment order `k`: the input's times `cHi^(k/2)` (upper) and
    `cLo^(k/2)` (lower), beyond the larger of the input's threshold and `N0`. -/
noncomputable def scaleκΔ (cHi cLo N0 : ℝ) : UpdateDecl → List StepCert → ℝ × Option ℝ × ℝ
  | _, [c] => (cHi ^ ((c.2.order : ℝ) / 2) * c.2.hi, c.2.lo.map (cLo ^ ((c.2.order : ℝ) / 2) * ·), max c.2.N0 N0)
  | _, _ => (0, none, 0)

/-- One input `t`, the init precondition `pre` on its init values, the op executed at step t as at init, change
    constants `κΔ`. -/
def stepOf (pre : Precond Ω) (κΔ : UpdateDecl → List StepCert → ℝ × Option ℝ × ℝ) : StepPrecond Ω :=
  fun A r _ n μ U ins od =>
    ∃ j t, ins = [(j, t)] ∧ pre A r n.toNode μ ⟨[t.dim], [t.v0]⟩ od ∧ n.execT U = n.exec ∧ n.κΔ = κΔ

/-- Identity kinds: `identityExec`, constants `passκΔ`. -/
def identityStep : StepPrecond Ω := stepOf identityExec passκΔ

/-- Reshape: `reshapeExec` (a bijective `Ops.reindex`), constants `passκΔ`. -/
def reshapeStep : StepPrecond Ω := stepOf reshapeExec passκΔ

/-- Scale: `Pre.scale kf cHi cLo N0` (a deterministic multiplier), constants `scaleκΔ cHi cLo N0`. -/
def scaleStep (kf : ℝ → ℝ) (cHi cLo N0 : ℝ) : StepPrecond Ω := stepOf (scale kf cHi cLo N0) (scaleκΔ cHi cLo N0)

end TensorEngine.AbsInt.Pre
