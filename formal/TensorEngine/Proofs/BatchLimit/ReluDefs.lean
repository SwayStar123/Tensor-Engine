/- The batch program (`Defs.lean`) with act = relu, act' = relu' = 1[· > 0] written as piecewise pseudo-Lipschitz
   expressions (`Programs.GenX.NonSmooth.PExpr`): the expressions mirror `h1F`, `h2F`, `vF`, `d2F`, `tPhi`, `tPsi` term by
   term (`NonSmooth/TrainDefs.lean` for the one-input program), so that `eval` of them IS the program's nonlinearities
   (`Eval.lean`: `pwFun c.tPhiE = c.tPhi` when act = relu, act' = heav). The kinks are the steps relu'(h1_s), relu'(h2_r). -/
import TensorEngine.Proofs.BatchLimit.Defs
import TensorEngine.Proofs.Programs.NonSmooth.TrainDefs

noncomputable section

namespace TensorEngine.BatchLimit

open TensorEngine.Programs
open TensorEngine.Programs.GenX.NonSmooth (PExpr heav cstE rowE momE reluE sub2E mul2E smulE sumE fnE)

namespace Cfg

variable (c : Cfg) (a : ℕ)

/-- h1_s as an expression (`h1F` with act = relu, act' = relu'). -/
def h1E (s : ℕ) : PExpr (a + a) :=
  sub2E (sumE fun j : Fin c.d => smulE (c.X (c.ex s) j) (rowE a j))
    (smulE c.η (sumE fun r : Fin (c.cut s) => smulE (c.wt (c.ex r)) (smulE (c.gram (c.ex r) (c.ex s))
      (mul2E (sub2E (rowE a (c.bIdx r)) (smulE c.η (sumE fun q : Fin (c.cut r) => smulE (c.wt (c.ex q))
        (mul2E (momE a (c.qIdx q r)) (reluE (h1E q)))))) (.step (h1E r))))))
termination_by s
decreasing_by
  all_goals
    have h1 := c.cut_le s
    have h2 := Fin.isLt r
    first
      | omega
      | (have h3 := c.cut_le r
         have h4 := Fin.isLt q
         omega)

/-- h2_s (`h2F`). -/
def h2E (s : ℕ) : PExpr (a + a) :=
  sub2E (rowE a (c.fIdx s)) (smulE c.η (sumE fun r : Fin (c.cut s) => smulE (c.wt (c.ex r))
    (mul2E (momE a (c.pIdx r s)) (mul2E (mul2E (fnE (c.dl (c.ex r)) (momE a (c.outIdx r)))
      (sub2E (rowE a c.d) (smulE c.η (sumE fun q : Fin (c.cut r) => smulE (c.wt (c.ex q))
        (mul2E (fnE (c.dl (c.ex q)) (momE a (c.outIdx q))) (reluE (h2E q)))))))
      (.step (h2E r))))))
termination_by s
decreasing_by
  all_goals
    have h1 := c.cut_le s
    have h2 := Fin.isLt r
    first
      | omega
      | (have h3 := c.cut_le r
         have h4 := Fin.isLt q
         omega)

/-- v (`vF`). -/
def vE (s : ℕ) : PExpr (a + a) :=
  sub2E (rowE a c.d) (smulE c.η (sumE fun q : Fin (c.cut s) => smulE (c.wt (c.ex q))
    (mul2E (fnE (c.dl (c.ex q)) (momE a (c.outIdx q))) (reluE (c.h2E a q)))))

/-- δh2_s = ℓ'_s(f_s) v relu'(h2_s) (`d2F`). -/
def d2E (s : ℕ) : PExpr (a + a) :=
  mul2E (mul2E (fnE (c.dl (c.ex s)) (momE a (c.outIdx s))) (c.vE a s)) (.step (c.h2E a s))

/-- The nonlinearities of the relu batch program (`c.tPhi` with act = relu, act' = relu'). -/
def tPhiE (a : ℕ) : PExpr (a + a) :=
  if c.o ≤ a ∧ c.posOf a = c.N then reluE (c.h1E a (c.stepOf a))
  else if c.o ≤ a ∧ c.posOf a = 2 * c.N + 2 ∧ c.stepOf a < c.N ∧ c.ex (c.stepOf a) < c.B then c.d2E a (c.stepOf a)
  else cstE 1

/-- The moments of the relu batch program (`c.tPsi`). -/
def tPsiE (a : ℕ) : PExpr (a + a) :=
  if c.o ≤ a ∧ c.posOf a < c.N ∧ c.posOf a < c.cut (c.stepOf a) then
    mul2E (reluE (c.h1E a (c.posOf a))) (reluE (c.h1E a (c.stepOf a)))
  else if c.o ≤ a ∧ c.posOf a = c.N + 1 then
    mul2E (c.vE a (c.stepOf a)) (reluE (c.h2E a (c.stepOf a)))
  else if c.o ≤ a ∧ c.N + 2 ≤ c.posOf a ∧ c.posOf a < 2 * c.N + 2 ∧ c.posOf a - (c.N + 2) < c.cut (c.stepOf a) then
    mul2E (c.d2E a (c.posOf a - (c.N + 2))) (c.d2E a (c.stepOf a))
  else cstE 0

end Cfg

end TensorEngine.BatchLimit
