/- A deep relu MLP at initialisation, forward and backward of the readout, as a NETSOR⊤ program with piecewise
   nonlinearities (definitions; statements in `MlpInit.lean`).

   D hidden n × n layers W_1, ..., W_D (multiplier σw: the G-var is σw W x/√n), first layer h^0 = s0 · A 1 (a
   fixed-fan-in input of norm-scale s0, encoded as a fresh matrix on the constant input 1), readout
   f = ⟨v, relu(h^D)⟩_n with v = B 1. Instructions (K = 2D + 2):
     0: v;   1: h^0;   k = 2, ..., D + 1: h^(k-1) = σw W_(k-1) relu(h^(k-2)) / √n (forward use of matrix k);
     k = D + 2 + j (j < D): σw W_(D-j)ᵀ δ^(D-j) / √n (transposed use of matrix D + 1 - j),
   with δ^D = v ⊙ relu'(h^D) and δ^(l-1) = (σw W_lᵀ δ^l / √n) ⊙ relu'(h^(l-1)): backpropagation of n·f through the
   network (relu = `Ops.relu`, relu' = 1[· > 0] = `Ops.reluVjp 1`). -/
import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.Programs.NonSmooth.Defs
import TensorEngine.OpsReal.Elementwise

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

/-- The constant expression c. -/
def cstE {d : ℕ} (c : ℝ) : PExpr d := .comp (r := 0) (fun _ => c) Fin.elim0

/-- The G-var g^c read by the nonlinearity of instruction a (0 if c ≥ a). -/
def rowE (a c : ℕ) : PExpr (a + a) := if h : c < a then .var (Fin.natAdd a ⟨c, h⟩) else cstE 0

/-- relu(e), with the engine's `Ops.relu`. -/
def reluE {d : ℕ} (e : PExpr d) : PExpr d := .comp (fun v : Fin 1 → ℝ => Ops.relu (v 0)) ![e]

/-- x · relu'(y). -/
def mulStepE {d : ℕ} (x y : PExpr d) : PExpr d := .comp (fun v : Fin 2 → ℝ => v 0 * v 1) ![x, .step y]

/-- The number of instructions. -/
def mlpK (D : ℕ) : ℕ := 2 * D + 2

/-- Matrices: instruction k ≤ D + 1 uses matrix k; the transposed use k ≥ D + 2 uses matrix 2D + 3 − k. -/
def mlpMat (D : ℕ) (k : ℕ) : Fin (D + 2) :=
  if h : k ≤ D + 1 then ⟨k, by omega⟩ else ⟨2 * D + 3 - k, by omega⟩

/-- The transposed uses: k ≥ D + 2. -/
def mlpTr (D : ℕ) (k : ℕ) : Bool := decide (D + 2 ≤ k)

/-- Multipliers: 1 for v, s0 for h^0, σw for every use of a hidden matrix. -/
def mlpSig (s0 σw : ℝ) (k : ℕ) : ℝ := if k = 0 then 1 else if k = 1 then s0 else σw

/-- The nonlinearities. -/
def mlpPhiE (D : ℕ) (a : ℕ) : PExpr (a + a) :=
  if a ≤ 1 then cstE 1
  else if a ≤ D + 1 then reluE (rowE a (a - 1))
  else if a = D + 2 then mulStepE (rowE a 0) (rowE a (D + 1))
  else mulStepE (rowE a (a - 1)) (rowE a (2 * D + 3 - a))

/-- No moments. -/
def mlpPsiE (a : ℕ) : PExpr (a + a) := cstE 0

/-- The limit standard deviations: ℓ_0 = 1 (v), ℓ_1 = |s0| (h^0), ℓ_k = (|σw|/√2) ℓ_(k-1) for the hidden layers
    and the backward pass, except ℓ_(D+2) = (|σw|/√2) ℓ_0 (the backward pass starts from v). -/
def mlpEll (D : ℕ) (s0 σw : ℝ) : ℕ → ℝ
  | 0 => 1
  | 1 => |s0|
  | k + 2 => |σw| / Real.sqrt 2 * (if k + 2 = D + 2 then 1 else mlpEll D s0 σw (k + 1))

end TensorEngine.Programs.GenX.NonSmooth
