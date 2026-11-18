/- Non-vacuity of the forward split's signs theorems (`SplitClaims.lean`) on a growing ray: a concrete linear use of
   fan-in width^1 read init-coherent (own scales `[1]`), and a concrete residual update of depth width^1 (identical-part
   scale `1`), with the multipliers, σ, own and mean scales all nonzero (`sd = c = kf = mean = 1`). Rademacher entries:
   the row's fourth moment is its square (M = 1) and the linear use has one output row. -/
import TensorEngine.Proofs.RuleCheck.PerOp4
import TensorEngine.Proofs.RuleCheck.SplitClaims

namespace TensorEngine.Rules

open MeasureTheory ProbabilityTheory Exp Claims

namespace SplitWitness

attribute [local instance] splitSigns

local instance (n : ℕ) : IsProbabilityMeasure (volume : Measure (Fin n → Bool)) := by
  change IsProbabilityMeasure (Measure.pi fun _ : Fin n => (PMF.uniformOfFintype Bool).toMeasure)
  infer_instance

def wd (q : Rat) : Exp := [("width", q)]
def A : Finset String := {"width"}
def r : String → ℝ := fun _ => 1

theorem val_wd (q : ℚ) : val A r (wd q) = q := by simp [val, A, r, wd, Exp.get]

def linOp : OpInfo :=
  { kind := "linear", fn := "-", paramName := some "W", paramFanIn := wd 1, paramFanOut := Exp.one,
    positions := some Exp.one, normKind := "-", inputSizes := [wd 1], outputSize := Exp.one, outputName := "W" }

def linCtx : Ctx :=
  { assumptions := { initCoherent := some [("W", wd 1)] }, factor := some Exp.one, exact := some Exp.one }

/-- The linear own split on a width^1 fan-in: the instance has `val = 1 > 0`, so n = ⌈N⌉ grows. -/
theorem linear_own_instance :
    SplitHyp A r ⟨some [Exp.one], none⟩ linOp (some ⟨some Exp.one, none, none⟩) linCtx
      ((fun N => (∑ j : Fin ⌈N ^ val A r (fans linOp).1⌉₊, ∫ ω : (Fin ⌈N ^ val A r (fans linOp).1⌉₊ → Bool) ×
          (Fin ⌈N ^ val A r (fans linOp).1⌉₊ → Bool),
        (1 * (1 * splitSign (ω.1 j)) + splitSign (ω.2 j)) ^ 2) / ⌈N ^ val A r (fans linOp).1⌉₊) :: [])
      (fun N => ∫ ω : (Fin ⌈N ^ val A r (fans linOp).1⌉₊ → Bool) × (Fin ⌈N ^ val A r (fans linOp).1⌉₊ → Bool),
        (Ops.linear 1 (fun (_ : Fin 1) j => 1 * splitSign (ω.1 j))
          (fun j => 1 * (1 * splitSign (ω.1 j)) + splitSign (ω.2 j)) 0) ^ 2) :=
  splitHyp_linear_own_signs (A := A) (r := r) linOp rfl [Exp.one] Exp.one Exp.one Exp.one (by simp) none linCtx rfl
    (by decide +kernel) [] (fun _ => 1) (fun _ => 1) (fun _ => 1)
    (by simp [fans, linOp, val_wd]) (upper_one ((1 : ℝ) ^ 2)) (upper_one ((1 : ℝ) ^ 2)) (upper_one ((1 : ℝ) ^ 2 * (1 : ℝ) ^ 2))

theorem linear_own_grows : val A r (fans linOp).1 = 1 := by simp [fans, linOp, val_wd]

def resOp : OpInfo :=
  { kind := "residual", fn := "-", normKind := "-", outputName := "r", depth := some (wd 1) }

def resCtx : Ctx := { factor := some Exp.one }

/-- The residual write split over ⌈N⌉ blocks (`val depth = 1 > 0`), the identical part nonzero. -/
theorem residual_means_instance :
    SplitHyp A r ⟨none, some [(1, [Exp.one])]⟩ resOp none resCtx
      ((fun _ => 1) :: (fun N => (1 : ℝ) ^ 2 + 1) :: [])
      (fun N => ∫ ω : Fin ⌈N ^ val A r (wd 1)⌉₊ → Bool,
        (Ops.residualStack 1 1 (fun l => 1 + splitSign (ω l))) ^ 2) :=
  splitHyp_residual_means_signs (A := A) (r := r) resOp rfl rfl [Exp.one] Exp.one Exp.one (wd 1) (by simp) none rfl
    resCtx (by simp [resCtx]) rfl rfl [] (fun _ => 1) (fun _ => 1) (by simp [val_wd])
    (upper_one ((1 : ℝ) ^ 2)) (upper_one ((1 : ℝ) ^ 2))

theorem residual_means_grows : val A r (wd 1) = 1 := by simp [val_wd]

end SplitWitness

end TensorEngine.Rules
