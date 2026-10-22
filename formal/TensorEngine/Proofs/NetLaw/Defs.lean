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

end

end TensorEngine.Programs.GenX
