import TensorEngine.Proofs.Programs.General.X.MlpDefs

namespace TensorEngine.Programs.GenX

noncomputable section

def replaceSecond {n : ℕ} (U : Fin n → Fin 2 → ℝ) (z : Fin n → ℝ) : Fin n → Fin 2 → ℝ :=
  fun i j => if j = 1 then z i else U i j

def sgdRun (act dact dl : ℝ → ℝ) (η : ℝ) {n : ℕ} :
    ((Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) → ℕ →
      (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)
  | θ, 0 => θ
  | θ, t + 1 =>
      let θ' := sgdRun act dact dl η θ t
      (netStepU act dact dl η θ'.2.1 θ'.1 θ'.2.2 ![1, 0],
       netStepW act dact dl η θ'.2.1 θ'.1 θ'.2.2 ![1, 0],
       netStepV act dl η θ'.2.1 θ'.1 θ'.2.2 ![1, 0])

/-- A fresh iid matrix applied to the constant unit-norm input. -/
def gaussianColumn {M n : ℕ} (Ws : Idx M n → ℝ) (w : Fin M) : Fin n → ℝ :=
  Ops.linear (1 / Real.sqrt n) (blk Ws w) (fun _ => 1)

def networkWeights {n : ℕ} :
    (((Fin n → ℝ) × (Fin n → ℝ)) × (Fin n → Fin n → ℝ)) × (Fin n → ℝ) →
      (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) :=
  fun p => ((fun i j => if j = 0 then p.1.1.1 i else p.2 i), p.1.2, p.1.1.2)

def netLaw (n : ℕ) : MeasureTheory.Measure
    ((Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) :=
  ((((Programs.stdPi n).prod (Programs.stdPi n)).prod (Limits.weightLaw n n)).prod
    (Programs.stdPi n)).map networkWeights

def programNetworkWeights {M n : ℕ} (Ws : Idx M n → ℝ)
    (w₀ w₁ w₂ w₃ : Fin M) :=
  networkWeights (((gaussianColumn Ws w₁, gaussianColumn Ws w₂), blk Ws w₀),
    gaussianColumn Ws w₃)

end

end TensorEngine.Programs.GenX
