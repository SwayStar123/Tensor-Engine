import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Check.Program
import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Spec

/-! The integrand programs of the window certificate: every Spec integrand times the standard Gaussian density
φ = `gaussianPDFReal 0 1`, and the two node differences, with their bridges `denote_*` to the Spec definitions. The
literals are printed by `tools/order_one_cert/program.py` (`lean_def`), which mirrors them. -/

open ProbabilityTheory

namespace TensorEngine.LearningRateTransfer.Instance.Window.Check

/-- tanh(x)² φ(x), the integrand of q. -/
def qProg : List Instr := [.var, .tanh 0, .sq 1, .rat 2, .pi, .mul 3 4, .sqrt 5, .inv 6, .sq 0, .rat (1 / 2), .mul 8 9,
  .neg 10, .exp 11, .mul 7 12, .mul 2 13]

/-- d(√p x)² φ(x) (param p), the integrand of β at p = q. -/
def betaProg : List Instr := [.var, .param 0, .sqrt 1, .mul 2 0, .rat 1, .tanh 3, .sq 5, .sub 4 6, .sq 7, .rat 2, .pi,
  .mul 9 10, .sqrt 11, .inv 12, .sq 0, .rat (1 / 2), .mul 14 15, .neg 16, .exp 17, .mul 13 18, .mul 8 19]

/-- `cInt` β s x · φ(x) (params β, s). -/
def cIntProg : List Instr := [.var, .param 0, .param 1, .tanh 0, .rat 1, .sq 3, .sub 4 5, .sq 2, .mul 1 7, .sq 6,
  .mul 8 9, .rat (720842865099289 / 1250000000000000), .mul 11 10, .add 4 12, .rat (20753047 / 100000000),
  .rat (26848517 / 50000000), .mul 15 0, .sqrt 13, .inv 17, .mul 16 18, .erf 19, .mul 14 20,
  .rat (1825754878695609 / 1250000000000000), .mul 22 10, .add 4 23, .rat (58672273 / 100000000),
  .rat (42728853 / 50000000), .mul 26 0, .sqrt 24, .inv 28, .mul 27 29, .erf 30, .mul 25 31,
  .rat (281949318121 / 80000000000), .mul 33 10, .add 4 34, .rat (514367 / 2500000), .rat (530989 / 400000), .mul 37 0,
  .sqrt 35, .inv 39, .mul 38 40, .erf 41, .mul 36 42, .add 21 32, .add 44 43, .mul 3 45, .rat 2, .pi, .mul 47 48,
  .sqrt 49, .inv 50, .sq 0, .rat (1 / 2), .mul 52 53, .neg 54, .exp 55, .mul 51 56, .mul 46 57]

/-- `qInt` β s x · φ(x) (params β, s). -/
def qIntProg : List Instr := [.var, .param 0, .param 1, .tanh 0, .rat 1, .sq 3, .sub 4 5, .sq 2, .mul 1 7, .sq 6,
  .mul 8 9, .rat (720842865099289 / 1250000000000000), .mul 11 10, .add 4 12, .rat (557188535181299 / 2500000000000000),
  .pi, .sqrt 15, .inv 16, .mul 14 17, .sqrt 13, .inv 19, .mul 18 20, .rat (720842865099289 / 2500000000000000), .sq 0,
  .mul 22 23, .inv 13, .mul 24 25, .neg 26, .exp 27, .mul 21 28, .rat (1825754878695609 / 1250000000000000), .mul 30 10,
  .add 4 31, .rat (2506998928192869 / 2500000000000000), .mul 33 17, .sqrt 32, .inv 35, .mul 34 36,
  .rat (1825754878695609 / 2500000000000000), .mul 38 23, .inv 32, .mul 39 40, .neg 41, .exp 42, .mul 37 43,
  .rat (281949318121 / 80000000000), .mul 45 10, .add 4 46, .rat (273123218963 / 500000000000), .mul 48 17, .sqrt 47,
  .inv 50, .mul 49 51, .rat (281949318121 / 160000000000), .mul 53 23, .inv 47, .mul 54 55, .neg 56, .exp 57,
  .mul 52 58, .add 29 44, .add 60 59, .rat 2, .mul 62 15, .sqrt 63, .inv 64, .rat (1 / 2), .mul 23 66, .neg 67, .exp 68,
  .mul 65 69, .mul 61 70]

/-- `dInt` β s x · φ(x) (params β, s). -/
def dIntProg : List Instr := [.var, .param 0, .param 1, .tanh 0, .rat 1, .sq 3, .sub 4 5, .sq 2, .mul 1 7, .sq 6,
  .mul 8 9, .rat (720842865099289 / 1250000000000000), .mul 11 10, .add 4 12, .rat (557188535181299 / 2500000000000000),
  .pi, .sqrt 15, .inv 16, .mul 14 17, .sqrt 13, .inv 19, .mul 18 20, .rat (720842865099289 / 2500000000000000), .sq 0,
  .mul 22 23, .inv 13, .mul 24 25, .neg 26, .exp 27, .mul 21 28, .rat (1825754878695609 / 1250000000000000), .mul 30 10,
  .add 4 31, .rat (2506998928192869 / 2500000000000000), .mul 33 17, .sqrt 32, .inv 35, .mul 34 36,
  .rat (1825754878695609 / 2500000000000000), .mul 38 23, .inv 32, .mul 39 40, .neg 41, .exp 42, .mul 37 43,
  .rat (281949318121 / 80000000000), .mul 45 10, .add 4 46, .rat (273123218963 / 500000000000), .mul 48 17, .sqrt 47,
  .inv 50, .mul 49 51, .rat (281949318121 / 160000000000), .mul 53 23, .inv 47, .mul 54 55, .neg 56, .exp 57,
  .mul 52 58, .add 29 44, .add 60 59, .mul 6 61, .rat 2, .mul 63 15, .sqrt 64, .inv 65, .rat (1 / 2), .mul 23 67,
  .neg 68, .exp 69, .mul 66 70, .mul 62 71]

/-- `cInt'` β s x · φ(x) (params β, s). -/
def cInt'Prog : List Instr := [.var, .param 0, .param 1, .tanh 0, .rat 1, .sq 3, .sub 4 5, .sq 2, .mul 1 7, .sq 6,
  .mul 8 9, .rat (720842865099289 / 1250000000000000), .mul 11 10, .add 4 12, .rat (557188535181299 / 2500000000000000),
  .pi, .sqrt 15, .inv 16, .mul 14 17, .sqrt 13, .inv 19, .mul 18 20, .rat (720842865099289 / 2500000000000000), .sq 0,
  .mul 22 23, .inv 13, .mul 24 25, .neg 26, .exp 27, .mul 21 28, .mul 22 0, .mul 30 25, .mul 29 31,
  .rat (1825754878695609 / 1250000000000000), .mul 33 10, .add 4 34, .rat (2506998928192869 / 2500000000000000),
  .mul 36 17, .sqrt 35, .inv 38, .mul 37 39, .rat (1825754878695609 / 2500000000000000), .mul 41 23, .inv 35,
  .mul 42 43, .neg 44, .exp 45, .mul 40 46, .mul 41 0, .mul 48 43, .mul 47 49, .rat (281949318121 / 80000000000),
  .mul 51 10, .add 4 52, .rat (273123218963 / 500000000000), .mul 54 17, .sqrt 53, .inv 56, .mul 55 57,
  .rat (281949318121 / 160000000000), .mul 59 23, .inv 53, .mul 60 61, .neg 62, .exp 63, .mul 58 64, .mul 59 0,
  .mul 66 61, .mul 65 67, .add 32 50, .add 69 68, .neg 70, .mul 3 71, .rat 2, .mul 73 1, .mul 74 2, .mul 75 9,
  .mul 72 76, .mul 73 15, .sqrt 78, .inv 79, .rat (1 / 2), .mul 23 81, .neg 82, .exp 83, .mul 80 84, .mul 77 85]

/-- `qInt'` β s x · φ(x) (params β, s). -/
def qInt'Prog : List Instr := [.var, .param 0, .param 1, .tanh 0, .rat 1, .sq 3, .sub 4 5, .sq 2, .mul 1 7, .sq 6,
  .mul 8 9, .rat (720842865099289 / 1250000000000000), .mul 11 10, .add 4 12,
  .rat (519614436164551759455828305521 / 3125000000000000000000000000000), .sq 0, .mul 14 15, .inv 13, .sq 17,
  .mul 16 18, .rat (720842865099289 / 2500000000000000), .mul 20 17, .sub 19 21,
  .rat (557188535181299 / 2500000000000000), .pi, .sqrt 24, .inv 25, .mul 23 26, .sqrt 13, .inv 28, .mul 27 29,
  .mul 20 15, .mul 31 17, .neg 32, .exp 33, .mul 30 34, .mul 35 22, .rat (1825754878695609 / 1250000000000000),
  .mul 37 10, .add 4 38, .rat (3333380877080817934345275880881 / 3125000000000000000000000000000), .mul 40 15, .inv 39,
  .sq 42, .mul 41 43, .rat (1825754878695609 / 2500000000000000), .mul 45 42, .sub 44 46,
  .rat (2506998928192869 / 2500000000000000), .mul 48 26, .sqrt 39, .inv 50, .mul 49 51, .mul 45 15, .mul 53 42,
  .neg 54, .exp 55, .mul 52 56, .mul 57 47, .rat (281949318121 / 80000000000), .mul 59 10, .add 4 60,
  .rat (79495417988896858970641 / 12800000000000000000000), .mul 62 15, .inv 61, .sq 64, .mul 63 65,
  .rat (281949318121 / 160000000000), .mul 67 64, .sub 66 68, .rat (273123218963 / 500000000000), .mul 70 26, .sqrt 61,
  .inv 72, .mul 71 73, .mul 67 15, .mul 75 64, .neg 76, .exp 77, .mul 74 78, .mul 79 69, .add 36 58, .add 81 80, .rat 2,
  .mul 83 1, .mul 84 2, .mul 85 9, .mul 82 86, .neg 87, .mul 83 24, .sqrt 89, .inv 90, .rat (1 / 2), .mul 15 92,
  .neg 93, .exp 94, .mul 91 95, .mul 88 96]

/-- `dInt'` β s x · φ(x) (params β, s). -/
def dInt'Prog : List Instr := [.var, .param 0, .param 1, .tanh 0, .rat 1, .sq 3, .sub 4 5, .sq 2, .mul 1 7, .sq 6,
  .mul 8 9, .rat (720842865099289 / 1250000000000000), .mul 11 10, .add 4 12,
  .rat (519614436164551759455828305521 / 3125000000000000000000000000000), .sq 0, .mul 14 15, .inv 13, .sq 17,
  .mul 16 18, .rat (720842865099289 / 2500000000000000), .mul 20 17, .sub 19 21,
  .rat (557188535181299 / 2500000000000000), .pi, .sqrt 24, .inv 25, .mul 23 26, .sqrt 13, .inv 28, .mul 27 29,
  .mul 20 15, .mul 31 17, .neg 32, .exp 33, .mul 30 34, .mul 35 22, .rat (1825754878695609 / 1250000000000000),
  .mul 37 10, .add 4 38, .rat (3333380877080817934345275880881 / 3125000000000000000000000000000), .mul 40 15, .inv 39,
  .sq 42, .mul 41 43, .rat (1825754878695609 / 2500000000000000), .mul 45 42, .sub 44 46,
  .rat (2506998928192869 / 2500000000000000), .mul 48 26, .sqrt 39, .inv 50, .mul 49 51, .mul 45 15, .mul 53 42,
  .neg 54, .exp 55, .mul 52 56, .mul 57 47, .rat (281949318121 / 80000000000), .mul 59 10, .add 4 60,
  .rat (79495417988896858970641 / 12800000000000000000000), .mul 62 15, .inv 61, .sq 64, .mul 63 65,
  .rat (281949318121 / 160000000000), .mul 67 64, .sub 66 68, .rat (273123218963 / 500000000000), .mul 70 26, .sqrt 61,
  .inv 72, .mul 71 73, .mul 67 15, .mul 75 64, .neg 76, .exp 77, .mul 74 78, .mul 79 69, .add 36 58, .add 81 80,
  .mul 6 82, .rat 2, .mul 84 1, .mul 85 2, .mul 86 9, .mul 83 87, .mul 84 24, .sqrt 89, .inv 90, .rat (1 / 2),
  .mul 15 92, .neg 93, .exp 94, .mul 91 95, .mul 88 96]

/-- `outerInt` s p c dd e x · φ(x) (params s, p, c, dd, e). -/
def outerProg : List Instr := [.var, .param 0, .param 1, .param 2, .param 3, .param 4, .sqrt 2, .mul 6 0, .rat 1,
  .tanh 7, .sq 9, .sub 8 10, .add 3 4, .mul 1 12, .inv 2, .mul 3 14, .mul 15 7, .sq 13, .sq 11, .mul 17 18, .add 5 19,
  .mul 13 11, .rat (720842865099289 / 1250000000000000), .mul 22 20, .add 8 23,
  .rat (557188535181299 / 2500000000000000), .pi, .sqrt 26, .inv 27, .mul 25 28, .sqrt 24, .inv 30, .mul 29 31,
  .rat (720842865099289 / 2500000000000000), .sq 16, .mul 33 34, .inv 24, .mul 35 36, .neg 37, .exp 38, .mul 32 39,
  .rat (1825754878695609 / 1250000000000000), .mul 41 20, .add 8 42, .rat (2506998928192869 / 2500000000000000),
  .mul 44 28, .sqrt 43, .inv 46, .mul 45 47, .rat (1825754878695609 / 2500000000000000), .mul 49 34, .inv 43,
  .mul 50 51, .neg 52, .exp 53, .mul 48 54, .rat (281949318121 / 80000000000), .mul 56 20, .add 8 57,
  .rat (273123218963 / 500000000000), .mul 59 28, .sqrt 58, .inv 61, .mul 60 62, .rat (281949318121 / 160000000000),
  .mul 64 34, .inv 58, .mul 65 66, .neg 67, .exp 68, .mul 63 69, .add 40 55, .add 71 70, .mul 21 72, .mul 1 9,
  .rat (20753047 / 100000000), .rat (26848517 / 50000000), .mul 76 16, .mul 77 31, .erf 78, .mul 75 79,
  .rat (58672273 / 100000000), .rat (42728853 / 50000000), .mul 82 16, .mul 83 47, .erf 84, .mul 81 85,
  .rat (514367 / 2500000), .rat (530989 / 400000), .mul 88 16, .mul 89 62, .erf 90, .mul 87 91, .add 80 86, .add 93 92,
  .mul 74 94, .add 73 95, .rat 2, .mul 97 26, .sqrt 98, .inv 99, .sq 0, .rat (1 / 2), .mul 101 102, .neg 103, .exp 104,
  .mul 100 105, .mul 96 106]

/-- tanh x − φ̃ x. -/
def nodeTanhProg : List Instr := [.var, .rat (20753047 / 100000000), .rat (26848517 / 50000000), .mul 2 0, .erf 3,
  .mul 1 4, .rat (58672273 / 100000000), .rat (42728853 / 50000000), .mul 7 0, .erf 8, .mul 6 9,
  .rat (514367 / 2500000), .rat (530989 / 400000), .mul 12 0, .erf 13, .mul 11 14, .add 5 10, .add 16 15, .tanh 0,
  .sub 18 17]

/-- d x − d̃ x. -/
def nodeDProg : List Instr := [.var, .rat (557188535181299 / 2500000000000000), .pi, .sqrt 2, .inv 3, .mul 1 4,
  .rat (720842865099289 / 2500000000000000), .sq 0, .mul 6 7, .neg 8, .exp 9, .mul 5 10,
  .rat (2506998928192869 / 2500000000000000), .mul 12 4, .rat (1825754878695609 / 2500000000000000), .mul 14 7, .neg 15,
  .exp 16, .mul 13 17, .rat (273123218963 / 500000000000), .mul 19 4, .rat (281949318121 / 160000000000), .mul 21 7,
  .neg 22, .exp 23, .mul 20 24, .rat 1, .tanh 0, .sq 27, .sub 26 28, .add 11 18, .add 30 25, .sub 29 31]

/-- Unfolds a program's real semantics and the Spec integrands, then normalises both sides. -/
macro "bridge" prog:ident : tactic => `(tactic| (
  simp only [denote, Ops.eval, Ops.run, Ops.step, Ops.slot, nth_cons_zero, nth_cons_of_ne, valOps, Nat.reduceAdd,
    Nat.reduceSub, Nat.reduceEqDiff, ne_eq, not_false_eq_true, Option.bind_some, List.head?, Option.getD_some,
    $prog:ident]
  simp only [cInt, qInt, dInt, cInt', qInt', dInt', outerInt, innerV, innerV', mixG, mixM, mixMv, mixGv, mixGj, mixR,
    phiT, dT, Fin.sum_univ_three, mixK, mixW, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
    Matrix.head_cons, Matrix.tail_cons, d, gaussianPDFReal, NNReal.coe_one, sub_zero, mul_one, div_eq_mul_inv,
    ← inv_pow]
  push_cast
  ring_nf))

-- Unfolding a program of ~100 slots nests ~100 `Option.bind`s.
set_option maxRecDepth 10000

theorem denote_qProg (ρ : ℕ → ℝ) (x : ℝ) :
    denote qProg ρ x = Real.tanh x ^ 2 * gaussianPDFReal 0 1 x := by
  bridge qProg

theorem denote_betaProg (ρ : ℕ → ℝ) (x : ℝ) :
    denote betaProg ρ x = d (Real.sqrt (ρ 0) * x) ^ 2 * gaussianPDFReal 0 1 x := by
  bridge betaProg

theorem denote_cIntProg (ρ : ℕ → ℝ) (x : ℝ) :
    denote cIntProg ρ x = cInt (ρ 0) (ρ 1) x * gaussianPDFReal 0 1 x := by
  bridge cIntProg

theorem denote_qIntProg (ρ : ℕ → ℝ) (x : ℝ) :
    denote qIntProg ρ x = qInt (ρ 0) (ρ 1) x * gaussianPDFReal 0 1 x := by
  bridge qIntProg

theorem denote_dIntProg (ρ : ℕ → ℝ) (x : ℝ) :
    denote dIntProg ρ x = dInt (ρ 0) (ρ 1) x * gaussianPDFReal 0 1 x := by
  bridge dIntProg

theorem denote_cInt'Prog (ρ : ℕ → ℝ) (x : ℝ) :
    denote cInt'Prog ρ x = cInt' (ρ 0) (ρ 1) x * gaussianPDFReal 0 1 x := by
  bridge cInt'Prog

theorem denote_qInt'Prog (ρ : ℕ → ℝ) (x : ℝ) :
    denote qInt'Prog ρ x = qInt' (ρ 0) (ρ 1) x * gaussianPDFReal 0 1 x := by
  bridge qInt'Prog

theorem denote_dInt'Prog (ρ : ℕ → ℝ) (x : ℝ) :
    denote dInt'Prog ρ x = dInt' (ρ 0) (ρ 1) x * gaussianPDFReal 0 1 x := by
  bridge dInt'Prog

theorem denote_outerProg (ρ : ℕ → ℝ) (x : ℝ) :
    denote outerProg ρ x = outerInt (ρ 0) (ρ 1) (ρ 2) (ρ 3) (ρ 4) x * gaussianPDFReal 0 1 x := by
  bridge outerProg

theorem denote_nodeTanhProg (ρ : ℕ → ℝ) (x : ℝ) :
    denote nodeTanhProg ρ x = Real.tanh x - phiT x := by
  bridge nodeTanhProg

theorem denote_nodeDProg (ρ : ℕ → ℝ) (x : ℝ) :
    denote nodeDProg ρ x = d x - dT x := by
  bridge nodeDProg

end TensorEngine.LearningRateTransfer.Instance.Window.Check
