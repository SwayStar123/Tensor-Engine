import TensorEngine.Proofs.TP4Class.Classification
import TensorEngine.Proofs.Solver
import TensorEngine.Rules.Examples
import TensorEngine.Rules.Backward
import TensorEngine.Rules.Model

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
  sorry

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
  let mut g := Rules.Exp.one
  let mut gradients : List (String × ℚ) := []
  for node in Rules.Mlp2.ops.reverse do
    let xs ← node.inputs.mapM trainedInputScale
    let mut scales : Option Rules.ParamScales := none
    if let some name := node.op.paramName then
      let μ ← Rules.need (pointEntry "mu" name) name
      let σ := (pointEntry "sigma" name).map Rules.Mlp2.width
      scales := some ⟨σ, some (Rules.Mlp2.width μ), some (Rules.Mlp2.width μ)⟩
      let act ← Rules.paramActivation node.op xs {} (node.ctx.factor.getD Rules.Exp.one)
      gradients := (name, Rules.Exp.get (g + act) "width") :: gradients
    let [some prev] ← Rules.backward node.op xs g scales node.ctx.factor {}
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
  sorry

theorem readAbc_shift (x : ℕ → ℝ) (c θ : ℝ) :
    readAbc x (c - 2 * θ) = (readAbc x c).shift θ := by
  sorry

theorem certified_weight_costs :
    GradientAgreement ∧
    (readAbc solution 0).initCost = (muP 2).initCost ∧
    (readAbc solution 0).stepCost = (muP 2).stepCost := by
  sorry

/-- The three certified matrix rules give the μP representative of defn:MUP in the c = 0 gauge [TP4:956–965]. -/
theorem certified_muP : readAbc solution 0 = muP 2 := by
  obtain ⟨θ, he⟩ := (sameOrbit_iff_costs _ _).2 certified_weight_costs.2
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

theorem smallerReadout_feasible {δ : ℝ} (hδ : 0 ≤ δ) :
    Feasible lp0.rows (smallerReadout δ) ∧ FeasibleS u0 (smallerReadout δ) := by
  sorry

theorem smallerReadout_costs {δ : ℝ} (hδ : 0 ≤ δ) :
    let p := readAbc (smallerReadout δ) 0
    p.Pseudostable ∧ (∀ j, p.MaxUpdated j) ∧
      p.initCost (Fin.last 2) + p.r = 1 + δ ∧ (p.ReadoutMaxInit ↔ δ = 0) := by
  sorry

/-- Feasible rows and own-change desiderata permit strictly submaximal initial readout [prop:lastlayermaximal]. -/
theorem feasible_without_max_init :
    ∃ x, Feasible lp0.rows x ∧ FeasibleS u0 x ∧
      (readAbc x 0).Pseudostable ∧ (∀ j, (readAbc x 0).MaxUpdated j) ∧ ¬ (readAbc x 0).ReadoutMaxInit := by
  obtain ⟨hf, hu⟩ := smallerReadout_feasible (δ := 1) zero_le_one
  obtain ⟨hp, hm, _, hi⟩ := smallerReadout_costs (δ := 1) zero_le_one
  exact ⟨smallerReadout 1, hf, hu, hp, hm, fun h => one_ne_zero (hi.mp h)⟩

end
end TensorEngine.TP4Class.MlpSgd
