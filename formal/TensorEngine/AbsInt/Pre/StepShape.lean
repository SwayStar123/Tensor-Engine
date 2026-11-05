/- Step preconditions of the shape-preserving kinds: the init precondition of `Pre/Shape.lean` on the input's init
   values, the op executed at step t as at init (no parameter enters it), and the change constants. -/
import TensorEngine.AbsInt.Pre.Shape
import TensorEngine.AbsInt.StepBasic

namespace TensorEngine.AbsInt.Pre

variable {Ω : Type*} [MeasurableSpace Ω]

/-- The change constants of a transfer that keeps the input's change certificate. -/
def passκΔ : UpdateDecl → List StepCert → Option (ℝ × Option ℝ × ℝ)
  | _, [c] => some (c.2.hi, c.2.lo, c.2.N0)
  | _, _ => some (0, none, 0)

/-- The change constants of `scale` at the input's moment order `k`: the input's times `cHi^(k/2)` (upper) and
    `cLo^(k/2)` (lower), beyond the larger of the input's threshold and `N0`. -/
noncomputable def scaleκΔ (cHi cLo N0 : ℝ) : UpdateDecl → List StepCert → Option (ℝ × Option ℝ × ℝ)
  | _, [c] => some (cHi ^ ((c.2.order : ℝ) / 2) * c.2.hi, c.2.lo.map (cLo ^ ((c.2.order : ℝ) / 2) * ·),
    max c.2.N0 N0)
  | _, _ => some (0, none, 0)

/-- One input `t`, the init precondition `pre` on its init values, the op executed at step t as at init, change
    constants `κΔ`, a positive order that a changed input's certificate must have. -/
def stepOf (pre : Precond Ω) (κΔ : UpdateDecl → List StepCert → Option (ℝ × Option ℝ × ℝ)) : StepPrecond Ω :=
  fun A r asm S _ n μ U ins od =>
    ∃ j t, ins = [(j, t)] ∧ pre A r asm S n.toNode μ ⟨[t.dim], [t.v0]⟩ od ∧ n.execT U = n.exec ∧ n.κΔ = κΔ ∧
      n.needs = n.order ∧ 0 < n.order

/-- A kind whose forward rule is `input 0` and change rule `change 0`: `identityExec`, constants `passκΔ`. -/
def identityStep : StepPrecond Ω := stepOf identityExec passκΔ

/-- Reshape: `reshapeExec` (a bijective `Ops.reindex`), constants `passκΔ`. -/
def reshapeStep : StepPrecond Ω := stepOf reshapeExec passκΔ

/-- Scale: `Pre.scale kf cHi cLo N0` (a deterministic multiplier), constants `scaleκΔ cHi cLo N0`. -/
def scaleStep (kf : ℝ → ℝ) (cHi cLo N0 : ℝ) : StepPrecond Ω := stepOf (scale kf cHi cLo N0) (scaleκΔ cHi cLo N0)

end TensorEngine.AbsInt.Pre
