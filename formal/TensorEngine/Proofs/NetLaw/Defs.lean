import TensorEngine.Proofs.Programs.Adam.Defs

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

end

end TensorEngine.Programs.GenX

namespace TensorEngine.Programs.AdamMlp

/-- Embed network weights into Adam's executed state with zero moments. -/
def networkState {n : ℕ}
    (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) : Net n where
  U := θ.1
  W := θ.2.1
  v := θ.2.2
  mU := 0
  wU := 0
  mW := 0
  wW := 0
  mv := 0
  wv := 0

end TensorEngine.Programs.AdamMlp
