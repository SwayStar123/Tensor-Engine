/- The MLP+SGD certificate run through the rule model: the corpus backward and parameter rules at the LP point
   (`certificateGradients`) agree with the decoder's gradients (`GradientAgreement`), at the optimum and at a
   point with submaximal initial readout. -/
import TensorEngine.Proofs.TP4Class.MlpSgd
import TensorEngine.Rules.Backward
import TensorEngine.Rules.Examples
import TensorEngine.Rules.ParamActivation

namespace TensorEngine.TP4Class.MlpSgd

open AbcParam TensorEngine.Solver
open TensorEngine.Solver.MlpSgd (lp0 u0)

noncomputable section

/-- Absent change channels and zero-initialized biases have no LP column. -/
private def pointEntry (point : ℕ → ℚ) (field name : String) : Option ℚ :=
  let k := column (field ++ "[" ++ name ++ "]")
  if k < lp0.names.length then some (point k) else none

private def trainedInputScale (point : ℕ → ℚ) (i : ℕ) : Rules.RuleM Rules.Exp := do
  if i = 0 then return Rules.Exp.one
  let producer ← Rules.need (Rules.Mlp2.ops[i - 1]?) "missing MLP input"
  let name := producer.op.outputName
  let f ← Rules.need (pointEntry point "F" name) name
  let ds := (["Dshared", "Dlocal"] : List String).filterMap fun field => pointEntry point field name
  return Rules.Mlp2.width (ds.foldl max f)

/-- Run the corpus backward and parameter rules at the supplied rational width coordinates. -/
def certificateGradients (point : ℕ → ℚ) : Rules.RuleM (List (String × ℚ)) := do
  -- derive_for sets SGD structures; resolve_assumptions supplies coherent reads, copy sums and use means.
  let assumptions : Rules.Assumptions :=
    { structures := [("W_in", "aligned"), ("b_in", "aligned"), ("W_h1", "aligned"),
                     ("b_h1", "aligned"), ("W_out", "aligned"), ("b_out", "aligned")]
      initCoherent := some []
      copyCommon := some []
      broadcastMeans := [("W_h1", some Rules.Exp.one, true), ("W_in", some Rules.Exp.one, true),
                         ("W_out", some Rules.Exp.one, true), ("b_h1", some Rules.Exp.one, true),
                         ("b_in", some Rules.Exp.one, true), ("b_out", some Rules.Exp.one, true)] }
  let mut g := Rules.Exp.one
  let mut gradients : List (String × ℚ) := []
  for node in Rules.Mlp2.ops.reverse do
    let xs ← node.inputs.mapM (trainedInputScale point)
    let mut scales : Option Rules.ParamScales := none
    if let some name := node.op.paramName then
      let μ ← Rules.need (pointEntry point "mu" name) name
      let σ := (pointEntry point "sigma" name).map Rules.Mlp2.width
      scales := some ⟨σ, some (Rules.Mlp2.width μ), some (Rules.Mlp2.width μ)⟩
      let act ← Rules.paramActivation node.op xs assumptions (node.ctx.factor.getD Rules.Exp.one)
      gradients := (name, Rules.Exp.get (g + act) "width") :: gradients
    let [some prev] ← Rules.backward node.op xs g scales node.ctx.factor assumptions
      | throw "expected one input gradient in the corpus MLP"
    g := prev
  return gradients

/-- Successful rule execution returns the matrix gradients used by the real exponent decoder. -/
def GradientAgreement (x : ℕ → ℝ) : Prop :=
  ∃ point : ℕ → ℚ, (fun k => (point k : ℝ)) = x ∧
    ∃ gs effects, (certificateGradients point).run {} = .ok (gs, effects) ∧
      ∀ j : Fin 3, ∃ z : ℚ, gs.lookup (matrixName j) = some z ∧ grad x j = (z : ℝ)

private def matrixGradientEntriesOk (point : ℕ → ℚ) : Bool :=
  match (certificateGradients point).run {} with
  | .error _ => false
  | .ok (gs, _) => decide (gs.lookup "W_in" = some (-1) ∧ gs.lookup "W_h1" = some (-1) ∧
      gs.lookup "W_out" = some 0)

private theorem gradientAgreement_of_entries {point : ℕ → ℚ} {x : ℕ → ℝ}
    (hx : (fun k => (point k : ℝ)) = x) (hok : matrixGradientEntriesOk point = true)
    (hg : grad x 0 = -1 ∧ grad x 1 = -1 ∧ grad x 2 = 0) : GradientAgreement x := by
  refine ⟨point, hx, ?_⟩
  unfold matrixGradientEntriesOk at hok
  generalize (certificateGradients point).run {} = result at hok ⊢
  cases result with
  | error _ => cases hok
  | ok result =>
    obtain ⟨gs, effects⟩ := result
    obtain ⟨hin, hhidden, hout⟩ := of_decide_eq_true hok
    refine ⟨gs, effects, rfl, ?_⟩
    intro j
    fin_cases j
    · exact ⟨-1, hin, by norm_num [hg.1]⟩
    · exact ⟨-1, hhidden, by norm_num [hg.2.1]⟩
    · exact ⟨0, hout, by norm_num [hg.2.2]⟩

set_option maxRecDepth 4096 in
theorem certified_weight_costs :
    GradientAgreement solution ∧
    (readAbc solution 0).initCost = (muP 2).initCost ∧
    (readAbc solution 0).stepCost = (muP 2).stepCost := by
  exact ⟨gradientAgreement_of_entries (point := lp0.at) rfl (by decide +kernel) certified_costs.1,
    certified_costs.2⟩

/-- The union-optimal certified point passes all TP4 matrix maximality exponent tests [thm:MUPvertex, TP4:1010–1013]. -/
theorem certified_optimum :
    LexMaxS u0 u0.lp.pins u0.lp.order solution ∧ GradientAgreement solution ∧
    (readAbc solution 0).FullyMaximal ∧
    ∀ p : AbcParam 2, p.FullyMaximal ↔ ∃ c : ℝ, p = readAbc solution c := by
  refine ⟨(uniqueOk_sound u0 TensorEngine.Solver.MlpSgd.unique0_check).1,
    certified_weight_costs.1, certified_fullyMaximal 0, ?_⟩
  intro p
  constructor
  · intro hp
    obtain ⟨θ, he⟩ := (muP_characterization p).mp hp
    refine ⟨0 - 2 * θ, ?_⟩
    rw [readAbc_shift, certified_muP]
    exact he
  · rintro ⟨c, rfl⟩
    exact certified_fullyMaximal c

set_option maxRecDepth 4096 in
theorem smallerReadout_one_gradientAgreement : GradientAgreement (smallerReadout 1) := by
  refine gradientAgreement_of_entries (point := lowerReadout lp0.at 1) ?_ (by decide +kernel)
    (smallerReadout_gradients zero_le_one)
  funext k
  by_cases h : k = matrixColumn "sigma" 2 ∨ k = column "F[W_out]" <;>
    simp only [smallerReadout, lowerReadout, solution, h, if_true, if_false, Rat.cast_sub, Rat.cast_one]

/-- Feasible rows and own-change desiderata permit strictly submaximal initial readout [prop:lastlayermaximal]. -/
theorem feasible_without_max_init :
    ∃ x, Feasible lp0.rows x ∧ FeasibleS u0 x ∧ GradientAgreement x ∧
      (readAbc x 0).Pseudostable ∧ (∀ j, (readAbc x 0).MaxUpdated j) ∧ ¬ (readAbc x 0).ReadoutMaxInit := by
  obtain ⟨hf, hu⟩ := smallerReadout_feasible (δ := 1) zero_le_one
  obtain ⟨hp, hm, _, hi⟩ := smallerReadout_costs (δ := 1) zero_le_one
  exact ⟨smallerReadout 1, hf, hu, smallerReadout_one_gradientAgreement, hp, hm, fun h => one_ne_zero (hi.mp h)⟩

end
end TensorEngine.TP4Class.MlpSgd
