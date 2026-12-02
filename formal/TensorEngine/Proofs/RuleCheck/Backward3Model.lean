/- Dispatch for generated backward rules. -/
import TensorEngine.Rules.Backward

namespace TensorEngine.Rules

/-- A kind with a generated backward rule runs it. -/
theorem backward_of_gen {op : OpInfo} {rs : RuleSet} (h : Gen.backwardRules op.kind = some rs) (xs : List Exp)
    (g : Exp) (p : Option ParamScales) (f : Option Exp) (a : Assumptions) :
    backward op xs g p f a = rs.runBackward op xs g p f a := by
  simp only [backward, h, bind_pure]

theorem backward_concat {op : OpInfo} (hk : op.kind = "concat") (xs : List Exp) (g : Exp) (p : Option ParamScales)
    (f : Option Exp) (a : Assumptions) : backward op xs g p f a = Gen.concat.runBackward op xs g p f a :=
  backward_of_gen (by rw [hk]; rfl) xs g p f a

end TensorEngine.Rules
