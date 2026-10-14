/- T μP SGD steps of a relu MLP with an n × n hidden matrix (round 2's T-step program, `General/X/MlpTDefs.lean`,
   with act = relu, act' = relu' = 1[· > 0]) written as piecewise expressions (definitions; statements in
   `TrainThm.lean`). The expressions mirror `h1F`, `h2F`, `vF`, `d2F`, `tPhi`, `tPsi` term by term:
     h1_(t+1) = h1_t − η (δx1_t) relu'(h1_t)        (a step of an expression that itself contains steps),
     h2_t = W_0 x1_t/√n − η Σ_(r<t) ⟨x1_r, x1_t⟩ δh2_r,   δh2_t = ℓ'(f_t) v_t relu'(h2_t). -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.General.X.MlpTDefs
import TensorEngine.Proofs.Programs.NonSmooth.MlpDefs

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

/-- The stored moment m_b read by the nonlinearity of instruction a (0 if b ≥ a). -/
def momE (a b : ℕ) : PExpr (a + a) := if h : b < a then .var (Fin.castAdd a ⟨b, h⟩) else cstE 0

/-- x − y. -/
def sub2E {d : ℕ} (x y : PExpr d) : PExpr d := .comp (fun v : Fin 2 → ℝ => v 0 - v 1) ![x, y]

/-- x · y. -/
def mul2E {d : ℕ} (x y : PExpr d) : PExpr d := .comp (fun v : Fin 2 → ℝ => v 0 * v 1) ![x, y]

/-- c · x. -/
def smulE {d : ℕ} (c : ℝ) (x : PExpr d) : PExpr d := .comp (fun v : Fin 1 → ℝ => c * v 0) ![x]

/-- Σ_i f_i. -/
def sumE {d n : ℕ} (f : Fin n → PExpr d) : PExpr d := .comp (fun v : Fin n → ℝ => ∑ i, v i) f

/-- g(x) for a scalar function g (pseudo-Lipschitz when g is Lipschitz). -/
def fnE {d : ℕ} (g : ℝ → ℝ) (x : PExpr d) : PExpr d := .comp (fun v : Fin 1 → ℝ => g (v 0)) ![x]

section T

variable (dl : ℝ → ℝ) (η : ℝ) (T a : ℕ)

/-- h1_t (`h1F` with act = relu, act' = relu'). -/
def h1E : ℕ → PExpr (a + a)
  | 0 => rowE a 0
  | t + 1 => sub2E (h1E t) (mul2E (smulE η (sub2E (rowE a (bIdx T t))
      (smulE η (sumE fun r : Fin t => mul2E (momE a (qIdx T r t)) (reluE (h1E r)))))) (.step (h1E t)))
termination_by t => t
decreasing_by all_goals first | exact Nat.lt_succ_self _ | exact Nat.lt_succ_of_lt (Fin.isLt _)

/-- h2_t (`h2F`). -/
def h2E (t : ℕ) : PExpr (a + a) :=
  sub2E (rowE a (fIdx T t)) (smulE η (sumE fun r : Fin t => mul2E (momE a (pIdx T r t))
    (mul2E (mul2E (fnE dl (momE a (outIdx T r)))
      (sub2E (rowE a 1) (smulE η (sumE fun s : Fin r => mul2E (fnE dl (momE a (outIdx T s))) (reluE (h2E s))))))
      (.step (h2E r)))))
termination_by t
decreasing_by all_goals first | exact r.isLt | exact (Fin.isLt _).trans r.isLt

/-- v_t (`vF`). -/
def vE (t : ℕ) : PExpr (a + a) :=
  sub2E (rowE a 1) (smulE η (sumE fun s : Fin t => mul2E (fnE dl (momE a (outIdx T s))) (reluE (h2E dl η T a s))))

/-- δh2_t = ℓ'(f_t) v_t relu'(h2_t) (`d2F`). -/
def d2E (t : ℕ) : PExpr (a + a) :=
  mul2E (mul2E (fnE dl (momE a (outIdx T t))) (vE dl η T a t)) (.step (h2E dl η T a t))

end T

/-- The nonlinearities of the relu T-step program (`tPhi Ops.relu heav dl η T`). -/
def tPhiE (dl : ℝ → ℝ) (η : ℝ) (T : ℕ) (a : ℕ) : PExpr (a + a) :=
  if 2 ≤ a ∧ posOf T a = T then reluE (h1E η T a (stepOf T a))
  else if 2 ≤ a ∧ posOf T a = 2 * T + 2 ∧ stepOf T a < T then d2E dl η T a (stepOf T a)
  else cstE 1

/-- The moments of the relu T-step program (`tPsi Ops.relu heav dl η T`). -/
def tPsiE (dl : ℝ → ℝ) (η : ℝ) (T : ℕ) (a : ℕ) : PExpr (a + a) :=
  if 2 ≤ a ∧ posOf T a < T ∧ posOf T a < stepOf T a then
    mul2E (reluE (h1E η T a (posOf T a))) (reluE (h1E η T a (stepOf T a)))
  else if 2 ≤ a ∧ posOf T a = T + 1 then
    mul2E (vE dl η T a (stepOf T a)) (reluE (h2E dl η T a (stepOf T a)))
  else if 2 ≤ a ∧ T + 2 ≤ posOf T a ∧ posOf T a < 2 * T + 2 ∧ posOf T a - (T + 2) < stepOf T a then
    mul2E (d2E dl η T a (posOf T a - (T + 2))) (d2E dl η T a (stepOf T a))
  else cstE 0

end TensorEngine.Programs.GenX.NonSmooth
