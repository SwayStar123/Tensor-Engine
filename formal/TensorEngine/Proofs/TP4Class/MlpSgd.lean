import TensorEngine.Proofs.TP4Class.Classification
import TensorEngine.Proofs.Solver
import TensorEngine.Rules.Examples
import TensorEngine.Rules.Backward
import TensorEngine.Rules.Model
import Mathlib.Tactic.FinCases

namespace TensorEngine.TP4Class.MlpSgd

open AbcParam TensorEngine.Solver
open TensorEngine.Solver.MlpSgd (lp0 u0)

noncomputable section

def solution (k : ℕ) : ℝ := (lp0.at k : ℚ)

def column (name : String) : ℕ := lp0.names.idxOf name

def matrixName (j : Fin 3) : String :=
  if j.val = 0 then "W_in" else if j.val = 1 then "W_h1" else "W_out"

def matrixColumn (field : String) (j : Fin 3) : ℕ :=
  column (field ++ "[" ++ matrixName j ++ "]")

def sigma (x : ℕ → ℝ) (j : Fin 3) : ℝ := x (matrixColumn "sigma" j)

def mu (x : ℕ → ℝ) (j : Fin 3) : ℝ := x (matrixColumn "mu" j)

/-- The matrix decoder's required labels are unique and align with the generated point. -/
theorem columns_present :
    lp0.names.Nodup ∧ lp0.names.length = lp0.point.length ∧
    (∀ j : Fin 3, ∀ f ∈ ["sigma", "mu"],
      lp0.names[matrixColumn f j]? = some (f ++ "[" ++ matrixName j ++ "]")) ∧
    (∀ s ∈ ["F[h0]", "Dshared[h0]", "F[h1]", "Dshared[h1]", "Dlocal[h1]", "F[W_out]"],
      lp0.names[column s]? = some s) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · decide +kernel
  · decide +kernel
  · intro j f hf
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hf
    rcases hf with rfl | rfl <;> fin_cases j <;> decide +kernel
  · intro s hs
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hs
    rcases hs with rfl | rfl | rfl | rfl | rfl | rfl <;> decide +kernel

/-- The random and aligned branches of Gen.linearBackward at unit multiplier on the width axis. -/
def transposeGrad (x : ℕ → ℝ) (j : Fin 3) (fan g : ℝ) : ℝ :=
  let random := Rules.Claims.LINEAR_BACKWARD_RANDOM.coef 0
  let aligned := Rules.Claims.LINEAR_BACKWARD_ALIGNED.coef 0
  max ((random "sigma" : ℝ) * sigma x j + (random "fan_out" : ℝ) * fan + (random "g" : ℝ) * g)
      ((aligned "grown" : ℝ) * mu x j + (aligned "fan_out" : ℝ) * fan + (aligned "g" : ℝ) * g)

/-- Compose the transpose reads and PARAM_ACTIVATION on the one-position ReLU corpus MLP. -/
def grad (x : ℕ → ℝ) (j : Fin 3) : ℝ :=
  let h₀ := max (x (column "F[h0]")) (x (column "Dshared[h0]"))
  let h₁ := max (x (column "F[h1]")) (max (x (column "Dshared[h1]")) (x (column "Dlocal[h1]")))
  let readout := transposeGrad x 2 0 0
  if j.val = 0 then transposeGrad x 1 1 readout else if j.val = 1 then readout + h₀ else h₁

/-- Absent change channels and zero-initialized biases have no LP column. -/
private def pointEntry (field name : String) : Option ℚ :=
  (lp0.names.zip lp0.point).lookup (field ++ "[" ++ name ++ "]")

private def trainedInputScale (i : ℕ) : Rules.RuleM Rules.Exp := do
  if i = 0 then return Rules.Exp.one
  let producer ← Rules.need (Rules.Mlp2.ops[i - 1]?) "missing MLP input"
  let name := producer.op.outputName
  let f ← Rules.need (pointEntry "F" name) name
  let ds := (["Dshared", "Dlocal"] : List String).filterMap fun field => pointEntry field name
  return Rules.Mlp2.width (ds.foldl max f)

/-- Run the corpus graph's backward and parameter rules at the SGD certificate's width coordinates. -/
def certificateGradients : Rules.RuleM (List (String × ℚ)) := do
  -- solve.resolve_assumptions takes these from provenance.broadcast_parameter_means:
  -- the three bias uses in model_zoo.models.mlp have no copies, so each gets BroadcastMean(Mono(), training_only=True).
  let assumptions : Rules.Assumptions :=
    { broadcastMeans := [("b_h1", some Rules.Exp.one, true), ("b_in", some Rules.Exp.one, true),
                         ("b_out", some Rules.Exp.one, true)] }
  let mut g := Rules.Exp.one
  let mut gradients : List (String × ℚ) := []
  for node in Rules.Mlp2.ops.reverse do
    let xs ← node.inputs.mapM trainedInputScale
    let mut scales : Option Rules.ParamScales := none
    if let some name := node.op.paramName then
      let μ ← Rules.need (pointEntry "mu" name) name
      let σ := (pointEntry "sigma" name).map Rules.Mlp2.width
      scales := some ⟨σ, some (Rules.Mlp2.width μ), some (Rules.Mlp2.width μ)⟩
      let act ← Rules.paramActivation node.op xs assumptions (node.ctx.factor.getD Rules.Exp.one)
      gradients := (name, Rules.Exp.get (g + act) "width") :: gradients
    let [some prev] ← Rules.backward node.op xs g scales node.ctx.factor assumptions
      | throw "expected one input gradient in the corpus MLP"
    g := prev
  return gradients

/-- Successful rule execution returns the matrix gradients used by the real exponent decoder. -/
def GradientAgreement : Prop :=
  ∃ gs effects, certificateGradients.run {} = .ok (gs, effects) ∧
    ∀ j : Fin 3, ∃ z : ℚ, gs.lookup (matrixName j) = some z ∧ grad solution j = (z : ℝ)

/-- Recover a shared learning rate by placing the remaining effective SGD coefficient in the multiplier. -/
def readAbc (x : ℕ → ℝ) (c : ℝ) : AbcParam 2 :=
  let a := fun j => (grad x j - mu x j - c) / 2
  ⟨a, fun j => -sigma x j - a j, c⟩

/-- Positive-power width exponents in the plain-SGD rendering formula at the decoded gradient. -/
def storedRule (x : ℕ → ℝ) (j : Fin 3) (α : ℝ) : ℝ × ℝ × ℝ :=
  (α, sigma x j - α, mu x j - grad x j - 2 * α)

/-- Common-LR presentations are precisely a TP4 SGD fiber [MP:25–27, TP4:658–666]. -/
theorem common_lr_iff (x : ℕ → ℝ) (p : AbcParam 2) :
    (∀ j, storedRule x j (-p.a j) = (-p.a j, -p.b j, -p.c)) ↔
      p = readAbc x p.c := by
  constructor
  · intro h
    have ha (j : Fin 3) : p.a j = (readAbc x p.c).a j := by
      have hc := congrArg (fun rule : ℝ × ℝ × ℝ => rule.2.2) (h j)
      change mu x j - grad x j - 2 * (-p.a j) = -p.c at hc
      change p.a j = (grad x j - mu x j - p.c) / 2
      linarith only [hc]
    refine AbcParam.ext (funext ha) ?_ rfl
    funext j
    have hs := congrArg (fun rule : ℝ × ℝ × ℝ => rule.2.1) (h j)
    change sigma x j - (-p.a j) = -p.b j at hs
    change p.b j = -sigma x j - (readAbc x p.c).a j
    rw [← ha j]
    linarith only [hs]
  · intro hp j
    have ha := congrArg (fun q : AbcParam 2 => q.a j) hp
    have hb := congrArg (fun q : AbcParam 2 => q.b j) hp
    change p.a j = (grad x j - mu x j - p.c) / 2 at ha
    change p.b j = -sigma x j - (grad x j - mu x j - p.c) / 2 at hb
    have hs : sigma x j - (-p.a j) = -p.b j := by linarith only [ha, hb]
    have hc : mu x j - grad x j - 2 * (-p.a j) = -p.c := by linarith only [ha]
    change (-p.a j, sigma x j - (-p.a j), mu x j - grad x j - 2 * (-p.a j)) =
      (-p.a j, -p.b j, -p.c)
    rw [hs, hc]

theorem readAbc_shift (x : ℕ → ℝ) (c θ : ℝ) :
    readAbc x (c - 2 * θ) = (readAbc x c).shift θ := by
  apply AbcParam.ext
  · funext j
    simp only [readAbc, shift]
    ring
  · funext j
    simp only [readAbc, shift]
    ring
  · rfl

set_option maxRecDepth 4096 in
/-- Check the executed backward pass at its three named matrix outputs. -/
private theorem certificate_gradient_entries :
    ∃ gs effects, certificateGradients.run {} = .ok (gs, effects) ∧
      gs.lookup "W_in" = some (-1) ∧ gs.lookup "W_h1" = some (-1) ∧
      gs.lookup "W_out" = some 0 := by
  have h : (match certificateGradients.run {} with
    | .error _ => false
    | .ok (gs, _) => decide (gs.lookup "W_in" = some (-1) ∧ gs.lookup "W_h1" = some (-1) ∧
        gs.lookup "W_out" = some 0)) = true := by decide +kernel
  generalize certificateGradients.run {} = result at h ⊢
  cases result with
  | error _ => cases h
  | ok result =>
    obtain ⟨gs, effects⟩ := result
    exact ⟨gs, effects, rfl, of_decide_eq_true h⟩

/-- The decoded gradients at the certificate point, and the matching μP costs. -/
private theorem certified_costs :
    (grad solution 0 = -1 ∧ grad solution 1 = -1 ∧ grad solution 2 = 0) ∧
    (readAbc solution 0).initCost = (muP 2).initCost ∧
    (readAbc solution 0).stepCost = (muP 2).stepCost := by
  have hpoint :
      lp0.at (matrixColumn "sigma" 0) = 0 ∧ lp0.at (matrixColumn "sigma" 1) = -1 / 2 ∧
      lp0.at (matrixColumn "sigma" 2) = -1 ∧ lp0.at (matrixColumn "mu" 0) = 0 ∧
      lp0.at (matrixColumn "mu" 1) = -1 ∧ lp0.at (matrixColumn "mu" 2) = -1 ∧
      lp0.at (column "F[h0]") = 0 ∧ lp0.at (column "Dshared[h0]") = 0 ∧
      lp0.at (column "F[h1]") = 0 ∧ lp0.at (column "Dshared[h1]") = 0 ∧
      lp0.at (column "Dlocal[h1]") = 0 := by decide +kernel
  obtain ⟨hs₀, hs₁, hs₂, hm₀, hm₁, hm₂, hf₀, hd₀, hf₁, hd₁, hl₁⟩ := hpoint
  have hcoef :
      Rules.Claims.LINEAR_BACKWARD_RANDOM.coef 0 "sigma" = 1 ∧
      Rules.Claims.LINEAR_BACKWARD_RANDOM.coef 0 "fan_out" = 1 / 2 ∧
      Rules.Claims.LINEAR_BACKWARD_RANDOM.coef 0 "g" = 1 ∧
      Rules.Claims.LINEAR_BACKWARD_ALIGNED.coef 0 "grown" = 1 ∧
      Rules.Claims.LINEAR_BACKWARD_ALIGNED.coef 0 "fan_out" = 1 ∧
      Rules.Claims.LINEAR_BACKWARD_ALIGNED.coef 0 "g" = 1 := by decide +kernel
  obtain ⟨hrs, hrf, hrg, has, haf, hag⟩ := hcoef
  have hzero : (0 : Fin 3).val = 0 := rfl
  have hone : (1 : Fin 3).val = 1 := rfl
  have htwo : (2 : Fin 3).val = 2 := rfl
  have hgrad : grad solution 0 = -1 ∧ grad solution 1 = -1 ∧ grad solution 2 = 0 := by
    norm_num [grad, transposeGrad, sigma, mu, solution, max_def, hzero, hone, htwo,
      hs₁, hs₂, hm₁, hm₂, hf₀, hd₀, hf₁, hd₁, hl₁, hrs, hrf, hrg, has, haf, hag]
  obtain ⟨hg₀, hg₁, hg₂⟩ := hgrad
  have hindex (j : Fin 3) : j = 0 ∨ j = 1 ∨ j = 2 := by
    fin_cases j <;> decide +kernel
  have ha : (muP 2).a 0 = -1 / 2 ∧ (muP 2).a 1 = 0 ∧ (muP 2).a 2 = 1 / 2 := by
    have hi₀ : firstIndicator (0 : Fin 2) = 1 := rfl
    have hi₁ : firstIndicator (1 : Fin 2) = 0 := rfl
    have e0 (x : ℝ) (g : Fin 2 → ℝ) : Fin.lastCases (motive := fun _ : Fin 3 => ℝ) x g 0 = g 0 :=
      Fin.lastCases_castSucc (motive := fun _ : Fin 3 => ℝ) (last := x) (cast := g) (i := (0 : Fin 2))
    have e1 (x : ℝ) (g : Fin 2 → ℝ) : Fin.lastCases (motive := fun _ : Fin 3 => ℝ) x g 1 = g 1 :=
      Fin.lastCases_castSucc (motive := fun _ : Fin 3 => ℝ) (last := x) (cast := g) (i := (1 : Fin 2))
    have e2 (x : ℝ) (g : Fin 2 → ℝ) : Fin.lastCases (motive := fun _ : Fin 3 => ℝ) x g 2 = x :=
      Fin.lastCases_last (motive := fun _ : Fin 3 => ℝ) (last := x) (cast := g)
    norm_num [muP, uniform, e0, e1, e2, hi₀, hi₁]
  obtain ⟨ha₀, ha₁, ha₂⟩ := ha
  have hcost (j : Fin 3) :
      (readAbc solution 0).initCost j = (muP 2).initCost j ∧
      (readAbc solution 0).stepCost j = (muP 2).stepCost j := by
    change (readAbc solution 0).initCost j = (muP 2).a j + (1 / 2 - 0) ∧
      (readAbc solution 0).stepCost j = 2 * (muP 2).a j + 0
    rcases hindex j with rfl | rfl | rfl <;>
      norm_num [initCost, stepCost, readAbc, sigma, mu, solution, hs₀, hs₁, hs₂,
        hm₀, hm₁, hm₂, hg₀, hg₁, hg₂, ha₀, ha₁, ha₂]
  exact ⟨⟨hg₀, hg₁, hg₂⟩, funext fun j => (hcost j).1, funext fun j => (hcost j).2⟩

theorem certified_weight_costs :
    GradientAgreement ∧
    (readAbc solution 0).initCost = (muP 2).initCost ∧
    (readAbc solution 0).stepCost = (muP 2).stepCost := by
  obtain ⟨⟨hg₀, hg₁, hg₂⟩, hcosts⟩ := certified_costs
  refine ⟨?_, hcosts⟩
  obtain ⟨gs, effects, hrun, hin, hhidden, hout⟩ := certificate_gradient_entries
  refine ⟨gs, effects, hrun, ?_⟩
  intro j
  fin_cases j
  · exact ⟨-1, hin, by norm_num [hg₀]⟩
  · exact ⟨-1, hhidden, by norm_num [hg₁]⟩
  · exact ⟨0, hout, by norm_num [hg₂]⟩

/-- The three certified matrix rules give the μP representative of defn:MUP in the c = 0 gauge [TP4:956–965]. -/
theorem certified_muP : readAbc solution 0 = muP 2 := by
  obtain ⟨θ, he⟩ := (sameOrbit_iff_costs _ _).2 certified_costs.2
  have hc := congrArg AbcParam.c he
  change (0 : ℝ) = 0 - 2 * θ at hc
  have hz : θ = 0 := by linarith
  simpa only [hz, shift_zero] using he.symm

/-- Every common-LR rendering of the certificate satisfies thm:MUPvertex [TP4:1010–1013]. -/
theorem certified_fullyMaximal (c : ℝ) : (readAbc solution c).FullyMaximal := by
  apply (muP_characterization _).2
  have h := readAbc_shift solution 0 (-c / 2)
  have hc : 0 - 2 * (-c / 2) = c := by linarith
  rw [hc, certified_muP] at h
  exact ⟨-c / 2, h⟩

/-- The union-optimal certified point realizes all TP4 matrix maximalities [thm:MUPvertex, TP4:1010–1013]. -/
theorem certified_optimum :
    LexMaxS u0 u0.lp.pins u0.lp.order solution ∧ GradientAgreement ∧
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

/-- TP4's symmetry has only the identity image in the LP's effective coordinates [stmt:SGDsymmetry]. -/
theorem tp4_shift_effective (x : ℕ → ℝ) (c θ : ℝ) (j : Fin 3) :
    -((readAbc x c).shift θ).initCost j = sigma x j ∧
    grad x j - ((readAbc x c).shift θ).stepCost j = mu x j := by
  constructor
  · simp only [initCost, shift, readAbc]
    ring1
  · simp only [stepCost, shift, readAbc]
    ring1

/-- The uniqueness certificate shares the base point of the width LP. -/
private theorem orbit_apply (s t : ℝ) (k : ℕ) :
    u0.orbit [s, t] k =
      solution k + t * dirR TensorEngine.Solver.MlpSgd.u0_g1 k +
        s * dirR TensorEngine.Solver.MlpSgd.u0_g0 k := rfl

/-- The two actual LP directions move effective matrix scales [Solver.MlpSgd.u0, TP4:658–666]. -/
theorem orbit_sigma (s t : ℝ) :
    sigma (u0.orbit [s, t]) 0 = sigma solution 0 - s ∧
    sigma (u0.orbit [s, t]) 1 = sigma solution 1 - t ∧
    sigma (u0.orbit [s, t]) 2 = sigma solution 2 + s + t := by
  have hin : matrixColumn "sigma" 0 = 28 := by decide
  have hhidden : matrixColumn "sigma" 1 = 27 := by decide
  have hout : matrixColumn "sigma" 2 = 29 := by decide
  simp only [sigma, orbit_apply, hin, hhidden, hout]
  change
    (solution 28 + t * ((0 : ℚ) : ℝ) + s * ((-1 : ℚ) : ℝ) = solution 28 - s) ∧
    (solution 27 + t * ((-1 : ℚ) : ℝ) + s * ((0 : ℚ) : ℝ) = solution 27 - t) ∧
    (solution 29 + t * ((1 : ℚ) : ℝ) + s * ((1 : ℚ) : ℝ) = solution 29 + s + t)
  refine ⟨?_, ?_, ?_⟩ <;>
    simp only [Rat.cast_neg, Rat.cast_zero, Rat.cast_one, mul_zero, mul_one, add_zero] <;> ring1

/-- Only zero coefficients of the certified directions preserve the TP4 initialization invariants. -/
theorem orbit_preserves_sigma_iff (s t : ℝ) :
    sigma (u0.orbit [s, t]) = sigma solution ↔ s = 0 ∧ t = 0 := by
  constructor
  · intro h
    obtain ⟨hin, hhidden, _⟩ := orbit_sigma s t
    have e₀ := congrFun h (0 : Fin 3)
    have e₁ := congrFun h (1 : Fin 3)
    exact ⟨by linarith only [hin, e₀], by linarith only [hhidden, e₁]⟩
  · rintro ⟨rfl, rfl⟩
    funext j
    simp only [sigma, orbit_apply, zero_mul, add_zero]

/-- Comparing the certified feasible rays with the shared SGD shift on matrix scales [TP4:664, stmt:SGDsymmetry]. -/
theorem certified_gauges_vs_tp4 (c θ s t : ℝ) (hs : 0 ≤ s) (ht : 0 ≤ t) :
    FeasibleS u0 (u0.orbit [s, t]) ∧
    ((fun j => -(((readAbc solution c).shift θ).initCost j)) = sigma (u0.orbit [s, t]) ↔
      s = 0 ∧ t = 0) := by
  obtain ⟨_, _, _, _, _, _, _, _, _, _, ho, _⟩ :=
    uniqueOk_sound u0 TensorEngine.Solver.MlpSgd.unique0_check
  have hcoeff : ∀ z ∈ [s, t], 0 ≤ z := by
    intro z hz
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hz
    rcases hz with rfl | rfl <;> assumption
  refine ⟨(ho [s, t] hcoeff).1, ?_⟩
  have hi : (fun j => -(((readAbc solution c).shift θ).initCost j)) = sigma solution :=
    funext fun j => (tp4_shift_effective solution c θ j).1
  rw [hi]
  exact eq_comm.trans (orbit_preserves_sigma_iff s t)

/-- Lower the readout initialization and its forward scale by the same width exponent. -/
def smallerReadout (δ : ℝ) (k : ℕ) : ℝ :=
  if k = matrixColumn "sigma" 2 ∨ k = column "F[W_out]" then solution k - δ else solution k

/-- The two shifted coordinates contribute their combined coefficient to each row. -/
private theorem evalR_smallerReadout (f : Form) (δ : ℝ) :
    evalR f (smallerReadout δ) =
      evalR f solution - δ * ((coeffOn f 29 + coeffOn f 15 : ℚ) : ℝ) := by
  have hs : matrixColumn "sigma" 2 = 29 := by decide +kernel
  have hf : column "F[W_out]" = 15 := by decide +kernel
  let y : ℕ → ℝ := fun k => if k = 29 then solution k - δ else solution k
  have hfirst := evalR_shift f solution y 29 (by
    intro e _
    by_cases he : e.1 = 29
    · exact Or.inl he
    · exact Or.inr (by simp [y, he]))
  have hsecond := evalR_shift f y (smallerReadout δ) 15 (by
    intro e _
    by_cases he : e.1 = 15
    · exact Or.inl he
    · exact Or.inr (by simp [smallerReadout, hs, hf, y, he]))
  rw [hsecond, hfirst]
  simp [smallerReadout, hs, hf, y, Rat.cast_add] <;> ring

/-- Check that a row holds at the certificate point and can only decrease along the ray. -/
private def smallerReadoutRowOk (r : Row) : Bool :=
  searchHoldsAt r lp0.at && decide (0 ≤ coeffOn r.form 29 + coeffOn r.form 15)

set_option maxRecDepth 4096 in
theorem smallerReadout_feasible {δ : ℝ} (hδ : 0 ≤ δ) :
    Feasible lp0.rows (smallerReadout δ) ∧ FeasibleS u0 (smallerReadout δ) := by
  have hfixed : (lp0.rows ++ u0.lp.rows).all smallerReadoutRowOk = true := by decide +kernel
  have hdisj : u0.disjunctions.all (fun d => d.any smallerReadoutRowOk) = true := by decide +kernel
  have hrow (r : Row) (hr : smallerReadoutRowOk r = true) :
      evalR r.form (smallerReadout δ) ≤ (r.bound : ℝ) := by
    simp only [smallerReadoutRowOk, searchHoldsAt, Bool.and_eq_true, decide_eq_true_eq] at hr
    have hbase : evalR r.form solution ≤ (r.bound : ℝ) := by
      change evalR r.form (fun k => (lp0.at k : ℝ)) ≤ (r.bound : ℝ)
      rw [evalR_cast]
      exact Rat.cast_le.mpr hr.1
    have hslope : 0 ≤ ((coeffOn r.form 29 + coeffOn r.form 15 : ℚ) : ℝ) :=
      Rat.cast_nonneg.mpr hr.2
    rw [evalR_smallerReadout]
    exact (sub_le_self _ (mul_nonneg hδ hslope)).trans hbase
  refine ⟨?_, ⟨?_, ?_⟩⟩
  · intro r hr
    exact hrow r (List.all_eq_true.mp hfixed r (List.mem_append.mpr (Or.inl hr)))
  · intro r hr
    exact hrow r (List.all_eq_true.mp hfixed r (List.mem_append.mpr (Or.inr hr)))
  · intro d hd
    obtain ⟨r, hr, hok⟩ := List.any_eq_true.mp (List.all_eq_true.mp hdisj d hd)
    exact ⟨r, hr, hrow r hok⟩

theorem smallerReadout_costs {δ : ℝ} (hδ : 0 ≤ δ) :
    let p := readAbc (smallerReadout δ) 0
    p.Pseudostable ∧ (∀ j, p.MaxUpdated j) ∧
      p.initCost (Fin.last 2) + p.r = 1 + δ ∧ (p.ReadoutMaxInit ↔ δ = 0) := by
  let x := smallerReadout δ
  let p := readAbc x 0
  change p.Pseudostable ∧ (∀ j, p.MaxUpdated j) ∧
    p.initCost (Fin.last 2) + p.r = 1 + δ ∧ (p.ReadoutMaxInit ↔ δ = 0)
  have hmatrix : sigma x 0 = 0 ∧ sigma x 1 = -1 / 2 ∧ sigma x 2 = -1 - δ ∧
      mu x 0 = 0 ∧ mu x 1 = -1 ∧ mu x 2 = -1 := by
    change ((0 : ℚ) : ℝ) = 0 ∧ ((-1 / 2 : ℚ) : ℝ) = -1 / 2 ∧
      ((-1 : ℚ) : ℝ) - δ = -1 - δ ∧ ((0 : ℚ) : ℝ) = 0 ∧
      ((-1 : ℚ) : ℝ) = -1 ∧ ((-1 : ℚ) : ℝ) = -1
    norm_num
  obtain ⟨hs₀, hs₁, hs₂, hm₀, hm₁, hm₂⟩ := hmatrix
  have htranspose (j : Fin 3) (fan g : ℝ) :
      transposeGrad x j fan g =
        max (sigma x j + (1 / 2) * fan + g) (mu x j + fan + g) := by
    change max (((1 : ℚ) : ℝ) * sigma x j + ((1 / 2 : ℚ) : ℝ) * fan + ((1 : ℚ) : ℝ) * g)
      (((1 : ℚ) : ℝ) * mu x j + ((1 : ℚ) : ℝ) * fan + ((1 : ℚ) : ℝ) * g) = _
    norm_num
  have hreadout : transposeGrad x 2 0 0 = -1 := by
    rw [htranspose, hs₂, hm₂]
    simpa only [mul_zero, add_zero] using max_eq_right (sub_le_self (-1 : ℝ) hδ)
  have hg₀ : grad x 0 = -1 := by
    change transposeGrad x 1 1 (transposeGrad x 2 0 0) = -1
    rw [hreadout, htranspose, hs₁, hm₁]
    norm_num [max_def]
  have hg₁ : grad x 1 = -1 := by
    change transposeGrad x 2 0 0 + max ((0 : ℚ) : ℝ) ((0 : ℚ) : ℝ) = -1
    rw [hreadout]
    norm_num [max_self]
  have hg₂ : grad x 2 = 0 := by
    change max ((0 : ℚ) : ℝ) (max ((0 : ℚ) : ℝ) ((0 : ℚ) : ℝ)) = 0
    norm_num [max_self]
  have hinit (j : Fin 3) : p.initCost j = -sigma x j := by
    change (grad x j - mu x j - 0) / 2 +
      (-sigma x j - (grad x j - mu x j - 0) / 2) = _
    ring
  have hstep (j : Fin 3) : p.stepCost j = grad x j - mu x j := by
    change 2 * ((grad x j - mu x j - 0) / 2) + 0 = _
    ring
  have hs : p.initCost (Fin.last 2) = 1 + δ := by
    rw [hinit]
    change -sigma x 2 = _
    rw [hs₂]
    ring
  have hy : p.stepCost (Fin.last 2) = 1 := by
    rw [hstep]
    change grad x 2 - mu x 2 = 1
    norm_num [hg₂, hm₂]
  have hmin : min (p.initCost (Fin.last 2)) (p.stepCost (Fin.last 2)) = 1 := by
    rw [hs, hy, min_eq_right (by linarith only [hδ] : (1 : ℝ) ≤ 1 + δ)]
  have hindex (i : Fin 2) : i = 0 ∨ i = 1 := by
    rcases Nat.le_one_iff_eq_zero_or_eq_one.mp (Nat.le_of_lt_succ i.isLt) with hi | hi
    · exact Or.inl (Fin.ext hi)
    · exact Or.inr (Fin.ext hi)
  have hhidden (i : Fin 2) : p.initCost i.castSucc = (1 - firstIndicator i) / 2 := by
    rw [hinit]
    rcases hindex i with rfl | rfl
    · change -sigma x 0 = (1 - (1 : ℝ)) / 2
      norm_num [hs₀]
    · change -sigma x 1 = (1 - (0 : ℝ)) / 2
      norm_num [hs₁]
  have hrate (i : Fin 2) : p.layerR i = 0 := by
    rw [layerR, hmin, bodyCost, hstep]
    rcases hindex i with rfl | rfl
    · change 1 + (grad x 0 - mu x 0 - 1 + 1) = 0
      norm_num [hg₀, hm₀]
    · change 1 + (grad x 1 - mu x 1 - 1 + 0) = 0
      norm_num [hg₁, hm₁]
  have hr : p.r = 0 :=
    Finset.inf'_eq_of_forall Finset.univ_nonempty p.layerR (fun i _ => hrate i)
  have hsum : p.initCost (Fin.last 2) + p.r = 1 + δ := by rw [hs, hr, add_zero]
  have hstable : p.Pseudostable := by
    refine ⟨⟨hhidden, ?_⟩, hr.ge, ⟨hy.ge, ?_⟩⟩
    · rw [hs]
      linarith only [hδ]
    · rw [hsum]
      linarith only [hδ]
  refine ⟨hstable, ?_, hsum, ?_⟩
  · intro j
    refine Fin.lastCases (motive := fun j => p.MaxUpdated j) ?_ (fun i => ?_) j
    · simpa only [MaxUpdated, Fin.lastCases_last, ReadoutMaxUpdate] using hy
    · simpa only [MaxUpdated, Fin.lastCases_castSucc] using hrate i
  · change p.initCost (Fin.last 2) + p.r = 1 ↔ δ = 0
    rw [hsum]
    constructor <;> intro h <;> linarith only [h]

/-- Feasible rows and own-change desiderata permit strictly submaximal initial readout [prop:lastlayermaximal]. -/
theorem feasible_without_max_init :
    ∃ x, Feasible lp0.rows x ∧ FeasibleS u0 x ∧
      (readAbc x 0).Pseudostable ∧ (∀ j, (readAbc x 0).MaxUpdated j) ∧ ¬ (readAbc x 0).ReadoutMaxInit := by
  obtain ⟨hf, hu⟩ := smallerReadout_feasible (δ := 1) zero_le_one
  obtain ⟨hp, hm, _, hi⟩ := smallerReadout_costs (δ := 1) zero_le_one
  exact ⟨smallerReadout 1, hf, hu, hp, hm, fun h => one_ne_zero (hi.mp h)⟩

end
end TensorEngine.TP4Class.MlpSgd
