/- Order automation for the project's norms and moments: `gcongr` monotonicity of `Stab.ms`, `nrm`, `AbsInt.ms`,
   `Ops.meanSquare` and `gaussAvg`, `positivity` extensions for their nonnegativity and for
   positive count casts, and `bound` tags on the
   root-mean-square envelope lemmas. Tactic support only: no claim is stated here. `opNorm` and `Fsq` are left out
   (their modules would enter every user's import closure). -/
import Mathlib.Tactic.Bound
import TensorEngine.AbsInt.Net
import TensorEngine.OpsReal
import TensorEngine.Proofs.Limits.Defs
import TensorEngine.Proofs.ResidualLimit.OneStep

open Finset MeasureTheory ProbabilityTheory

namespace TensorEngine.Order

open TensorEngine.Programs TensorEngine.Programs.ResNet

@[gcongr only]
theorem stab_ms_le {n : ℕ} {v w : Fin n → ℝ} (h : ∀ i, |v i| ≤ |w i|) : Stab.ms v ≤ Stab.ms w :=
  div_le_div_of_nonneg_right (sum_le_sum fun i _ => sq_le_sq.2 (h i)) (Nat.cast_nonneg n)

@[gcongr only]
theorem nrm_le {n : ℕ} {v w : Fin n → ℝ} (h : ∀ i, |v i| ≤ |w i|) : nrm v ≤ nrm w :=
  Real.sqrt_le_sqrt (stab_ms_le h)

@[gcongr only]
theorem absInt_ms_le {d : ℕ} {v w : ℕ → ℝ} (h : ∀ j < d, |v j| ≤ |w j|) : AbsInt.ms d v ≤ AbsInt.ms d w :=
  div_le_div_of_nonneg_right (sum_le_sum fun j hj => sq_le_sq.2 (h j (mem_range.1 hj))) (Nat.cast_nonneg d)

@[gcongr only]
theorem meanSquare_le {n : ℕ} {v w : Fin n → ℝ} (h : ∀ i, |v i| ≤ |w i|) :
    Ops.meanSquare n v ≤ Ops.meanSquare n w := by
  rw [Ops.meanSquare_eq, Ops.meanSquare_eq]
  exact div_le_div_of_nonneg_right (sum_le_sum fun i _ => sq_le_sq.2 (h i)) (Nat.cast_nonneg n)

@[gcongr]
theorem gaussAvg_le {φ ψ : ℝ → ℝ} {v : NNReal} (hφ : Integrable φ (gaussianReal 0 v))
    (hψ : Integrable ψ (gaussianReal 0 v)) (h : ∀ z, φ z ≤ ψ z) : Limits.gaussAvg φ v ≤ Limits.gaussAvg ψ v :=
  integral_mono hφ hψ h

attribute [bound] nrm_nonneg ms_nonneg' AbsInt.ms_nonneg Ops.meanSquare_nonneg nrm_add_le nrm_sub_le nrm_le_add_sub
  abs_avg_le

end TensorEngine.Order

namespace Mathlib.Meta.Positivity

open Lean Meta Qq TensorEngine TensorEngine.Programs

/-- `positivity`: a count cast to the reals is positive when `NeZero n` holds or an index `i : Fin n` is in scope. -/
@[positivity Nat.cast _]
def evalCountCast : PositivityExt where eval {u α} _zα pα? e :=
  match pα? with | none => pure .none | some _ => do
  match u, α, e with
  | 0, ~q(ℝ), ~q(@Nat.cast ℝ _ $n) =>
    assertInstancesCommute
    if let .some _ ← trySynthInstanceQ q(NeZero $n) then
      return .positive q(Nat.cast_pos.2 (NeZero.pos $n))
    for d in ← getLCtx do
      if !d.isImplementationDetail && (← isDefEq d.type q(Fin $n)) then
        let i : Q(Fin $n) := d.toExpr
        return .positive q(Nat.cast_pos.2 (Fin.pos $i))
    failure
  | _, _, _ => throwError "not a cast of a natural number"

/-- `positivity`: a root mean square is nonnegative. -/
@[positivity ResNet.nrm _]
def evalNrm : PositivityExt where eval {u α} _zα pα? e :=
  match pα? with | none => pure .none | some _ => do
  match u, α, e with
  | 0, ~q(ℝ), ~q(@ResNet.nrm $n $v) =>
    assertInstancesCommute
    pure (.nonnegative q(ResNet.nrm_nonneg $v))
  | _, _, _ => throwError "not nrm"

/-- `positivity`: a mean square is nonnegative. -/
@[positivity Stab.ms _]
def evalStabMs : PositivityExt where eval {u α} _zα pα? e :=
  match pα? with | none => pure .none | some _ => do
  match u, α, e with
  | 0, ~q(ℝ), ~q(@Stab.ms $n $v) =>
    assertInstancesCommute
    pure (.nonnegative q(ResNet.ms_nonneg' $v))
  | _, _, _ => throwError "not Stab.ms"

/-- `positivity`: the mean square of the first `d` entries is nonnegative. -/
@[positivity AbsInt.ms _ _]
def evalAbsIntMs : PositivityExt where eval {u α} _zα pα? e :=
  match pα? with | none => pure .none | some _ => do
  match u, α, e with
  | 0, ~q(ℝ), ~q(AbsInt.ms $d $v) =>
    assertInstancesCommute
    pure (.nonnegative q(AbsInt.ms_nonneg $d $v))
  | _, _, _ => throwError "not AbsInt.ms"

/-- `positivity`: the executed mean square over the reals is nonnegative. -/
@[positivity Ops.meanSquare _ _]
def evalMeanSquare : PositivityExt where eval {u α} _zα pα? e :=
  match pα? with | none => pure .none | some _ => do
  match u, α, e with
  | 0, ~q(ℝ), ~q(Ops.meanSquare $n $v) =>
    assertInstancesCommute
    pure (.nonnegative q(Ops.meanSquare_nonneg $n $v))
  | _, _, _ => throwError "not Ops.meanSquare"

end Mathlib.Meta.Positivity

namespace TensorEngine.Order

open TensorEngine.Programs TensorEngine.Programs.ResNet

example {n : ℕ} (v w : Fin n → ℝ) (a : ℝ) : 0 ≤ |a| * nrm v + Stab.ms w / (1 + nrm w) := by positivity

example (d : ℕ) (v : ℕ → ℝ) (x : Fin d → ℝ) : 0 ≤ AbsInt.ms d v * Ops.meanSquare d x := by positivity

example {n : ℕ} (hn : n ≠ 0) : 0 < 1 / Real.sqrt n := by positivity

example {n : ℕ} [NeZero n] : 0 < Real.sqrt n := by positivity

example {n : ℕ} (i : Fin n) : 0 < Real.sqrt n := by positivity

example {n : ℕ} (v w : Fin n → ℝ) (a b : ℝ) (hb : 0 ≤ b) (h : a ≤ b) (hvw : ∀ i, |v i| ≤ |w i|) :
    a * nrm v ≤ b * nrm w := by
  gcongr
  exact hvw

example {n : ℕ} (u v w : Fin n → ℝ) : nrm (fun i => u i + v i) * nrm w ≤ (nrm u + nrm v) * nrm w := by bound

end TensorEngine.Order
