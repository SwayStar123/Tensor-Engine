/- Step preconditions of expand, keymask, rope, spatial_transform, zero and concat: the kind's init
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

/-- The change constants of `concat` (parts `ps`, the output within `[ct, Ct] N^tot`): upper `Σ_i C_i hi_i⁺ / ct`;
    lower `c_i lo_i / Ct` when part `i` is the only changed one, else none; beyond the inputs' thresholds and `N0`. -/
noncomputable def concatκΔ (ps : List CatPart) (ct Ct N0 : ℝ) : UpdateDecl → List StepCert →
    Option (ℝ × Option ℝ × ℝ) :=
  fun _ cs => some (((ps.zip cs).map fun q => q.1.C * max q.2.2.hi 0).sum / ct,
    match (ps.zip cs).filter (·.2.2.changed) with
    | [q] => q.2.2.lo.map (q.1.c / Ct * ·)
    | _ => none,
    cs.foldr (fun c m => max c.2.N0 m) N0)

/-- Where `concat`'s change rule fails at moment order `k`: CONCAT_FORWARD scales part `i`'s change by its share's
    root `N^((s_i − tot)/2)`, the exact `k`-th moment by the share `N^(s_i − tot)`; they agree at `k = 2` or
    when every input size is the dominant one (`dominantInputSize`). -/
def concatGap (op : OpInfo) (k : ℕ) : Option String :=
  match (dominantInputSize op).run {} with
  | .ok (tot, _) => if k = 2 ∨ op.inputSizes.all (· = tot) then none
    else some s!"concat {op.outputName}: moment {k} with a part below the dominant size"
  | .error m => some m

/-- Concat at step t: `concatParts ps tot ct Ct N0` on the inputs' init values (the same concatenation at step t),
    the order gap `concatGap`, constants `concatκΔ ps ct Ct N0`. -/
def concatStep (ps : List CatPart) (tot : Exp) (ct Ct N0 : ℝ) : StepPrecond Ω := fun A r asm S _ n μ U ins od =>
  concatParts ps tot ct Ct N0 A r asm S n.toNode μ ⟨ins.map (·.2.dim), ins.map (·.2.v0)⟩ od ∧
    n.orderGap = concatGap n.op.op ∧ n.execT U = n.exec ∧ n.κΔ = concatκΔ ps ct Ct N0 ∧ n.needs = n.order ∧
    0 < n.order

end TensorEngine.AbsInt.Pre
