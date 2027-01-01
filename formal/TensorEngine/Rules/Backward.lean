/- The backward rule `rules.backward`: each input's gradient scale. Lean core only. -/
import TensorEngine.Rules.Gen

namespace TensorEngine.Rules

/-- `semantics.pullback`: each input's gradient (`none`: none) summed over the copies its input is broadcast along
    (`Gen.pullback`, read at that input with `grad` its gradient); an op of one input (`vocabulary.broadcast_copies`:
    none) or none of whose inputs is broadcast passes them. -/
def pullback (op : OpInfo) (a : Assumptions) (gs : List (Option Exp)) : RuleM (List (Option Exp)) :=
  if op.inputSizes.length ≤ 1 || op.broadcastCopies.isEmpty && !op.broadcastUnbound then pure gs else
  gs.zipIdx.mapM fun
    | (none, _) => pure none
    | (some g, i) => do
      return Exp.maxList (← eval { op, xs := [], g := some g, p := none, ctx := { assumptions := a }, item := some i }
        Gen.pullback)

/-- `pullback` passes gradient `i` unchanged (`Proofs/Core/Pullback.lean`): an op of one input, or an input broadcast
    along no copies of an op whose extents are all bound. -/
def passes (op : OpInfo) (i : Nat) : Bool :=
  op.inputSizes.length ≤ 1 || !op.broadcastUnbound && (op.broadcastCopies.getD i none).isNone

/-- The op's backward rule set: the gradient's scale w.r.t. each input before the broadcast pullback (`none`: Python's
    `mono_max([])`), given the output's gradient scale `g`; `factor` is the op's resolved multiplier (`none` if it has
    no `factor` attr). -/
def ruleBackward (op : OpInfo) (xs : List Exp) (g : Exp) (p : Option ParamScales) (factor : Option Exp)
    (a : Assumptions) : RuleM (List (Option Exp)) := do
  if let some rs := Gen.backwardRules op.kind then return ← rs.runBackward op xs g p factor a
  throw s!"NotImplementedError {op.kind}"

/-- `rules.backward`: `ruleBackward` pulled back over each input's broadcast copies. -/
def backward (op : OpInfo) (xs : List Exp) (g : Exp) (p : Option ParamScales) (factor : Option Exp)
    (a : Assumptions) : RuleM (List (Option Exp)) := do
  pullback op a (← ruleBackward op xs g p factor a)

/-- An op none of whose inputs is broadcast: `backward` is its rule set's. -/
theorem backward_of_unbroadcast {op : OpInfo} (hb : op.broadcastCopies = []) (hu : op.broadcastUnbound = false)
    (xs : List Exp) (g : Exp) (p : Option ParamScales) (factor : Option Exp) (a : Assumptions) :
    backward op xs g p factor a = ruleBackward op xs g p factor a := by
  simp [backward, pullback, hb, hu]

end TensorEngine.Rules
