/- Step preconditions of expand, keymask, rope, spatial_transform, zero and two-part concat: the kind's init
   precondition (`Pre/ShapeInit.lean`, `Pre/Concat.lean`) on the init values, the same op at step t, and the change
   constants. -/
import TensorEngine.AbsInt.Pre.ShapeInit
import TensorEngine.AbsInt.Pre.StepShape
import TensorEngine.AbsInt.Pre.Concat

namespace TensorEngine.AbsInt.Pre

open Rules

variable {Ω : Type*} [MeasurableSpace Ω]

/-- The inputs' changes have measurable entries. -/
def ChangeMeas (ins : List (ℕ × Tensor Ω)) : Prop :=
  ∀ x ∈ ins, ∀ N, Measurable fun ω (j : Fin (x.2.dim N)) => x.2.vt N ω j - x.2.v0 N ω j

/-- Expand at step t: `expandRepeat`, constants `passκΔ`. -/
def expandStep : StepPrecond Ω := stepOf expandRepeat passκΔ

/-- The change constants of `keymask`: upper only, `a` times the input's. -/
def keymaskκΔ (a : ℝ) : UpdateDecl → List StepCert → Option (ℝ × Option ℝ × ℝ)
  | _, [c] => some (a * c.2.hi, none, c.2.N0)
  | _, _ => none

/-- Keymask at step t: `keymaskVisible a` (the same visible set at step t), constants `keymaskκΔ a`, the change's
    entries measurable. -/
def keymaskStep (a : ℝ) : StepPrecond Ω := fun A r asm S d n μ U ins od =>
  stepOf (keymaskVisible a) (keymaskκΔ a) A r asm S d n μ U ins od ∧ ChangeMeas ins

/-- The change constants of `rope` at the input's order `k`: `2^(k/2 − 1)` (upper) and `2^(1 − k/2)` (lower) times
    the input's. -/
noncomputable def ropeκΔ : UpdateDecl → List StepCert → Option (ℝ × Option ℝ × ℝ)
  | _, [c] => some ((2 : ℝ) ^ ((c.2.order : ℝ) / 2 - 1) * c.2.hi,
    c.2.lo.map ((2 : ℝ) ^ (1 - (c.2.order : ℝ) / 2) * ·), c.2.N0)
  | _, _ => none

/-- Rope at step t: `ropeRows` (the same positions at step t), constants `ropeκΔ`, order at least 2, the change's
    entries measurable. -/
def ropeStep : StepPrecond Ω := fun A r asm S d n μ U ins od =>
  stepOf ropeRows ropeκΔ A r asm S d n μ U ins od ∧ 2 ≤ n.order ∧ ChangeMeas ins

/-- The change constants of `spatial_transform`: the input's upper, `1 − πhi` times its lower. -/
def spatialκΔ (πhi : ℝ) : UpdateDecl → List StepCert → Option (ℝ × Option ℝ × ℝ)
  | _, [c] => some (c.2.hi, c.2.lo.map ((1 - πhi) * ·), c.2.N0)
  | _, _ => none

/-- Spatial transform at step t: `spatialPad πlo πhi c` (the same pad constant at step t), constants
    `spatialκΔ πhi`. -/
def spatialStep (πlo πhi c : ℝ) : StepPrecond Ω := stepOf (spatialPad πlo πhi c) (spatialκΔ πhi)

/-- The change constants of `zero`: none needed (no channel), upper `0`. -/
def zeroκΔ : UpdateDecl → List StepCert → Option (ℝ × Option ℝ × ℝ) := fun _ _ => some (0, none, 0)

/-- Zero at step t: `zeroTensor`, constants `zeroκΔ`. -/
def zeroStep : StepPrecond Ω := stepOf zeroTensor zeroκΔ

/-- The change constants of two-part concat (parts `pa`, `pb`, the output within `[ct, Ct] N^tot`): upper
    `(C_a hi_a⁺ + C_b hi_b⁺) / ct`; lower `c_a lo_a / Ct` when only part `a` changes (`c_b lo_b / Ct` when only `b`),
    none when both do; beyond the inputs' thresholds and `N0`. -/
noncomputable def concatκΔ (pa pb : CatPart) (ct Ct N0 : ℝ) : UpdateDecl → List StepCert → Option (ℝ × Option ℝ × ℝ)
  | _, [a, b] => some ((pa.C * max a.2.hi 0 + pb.C * max b.2.hi 0) / ct,
    if !b.2.changed then a.2.lo.map (pa.c / Ct * ·) else if !a.2.changed then b.2.lo.map (pb.c / Ct * ·)
    else none, max (max a.2.N0 b.2.N0) N0)
  | _, _ => none

/-- Two-part concat at step t: inputs `a`, `b`, `concatParts [pa, pb] tot ct Ct N0` on their init values (the same
    concatenation at step t), for each part order 2 or its size `tot` along the ray, constants
    `concatκΔ pa pb ct Ct N0`. -/
def concatStep (pa pb : CatPart) (tot : Exp) (ct Ct N0 : ℝ) : StepPrecond Ω := fun A r asm S _ n μ U ins od =>
  ∃ ja ta jb tb, ins = [(ja, ta), (jb, tb)] ∧
    concatParts [pa, pb] tot ct Ct N0 A r asm S n.toNode μ ⟨[ta.dim, tb.dim], [ta.v0, tb.v0]⟩ od ∧
    (n.order = 2 ∨ Exp.val A r pa.s = Exp.val A r tot) ∧ (n.order = 2 ∨ Exp.val A r pb.s = Exp.val A r tot) ∧
    n.execT U = n.exec ∧ n.κΔ = concatκΔ pa pb ct Ct N0 ∧ n.needs = n.order ∧ 0 < n.order

end TensorEngine.AbsInt.Pre
