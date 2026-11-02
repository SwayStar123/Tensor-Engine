import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Check.Program
import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Spec

/-! The integrand programs of the window certificate: every Spec integrand times the standard Gaussian density
φ = `gaussianPDFReal 0 1` (the inner integrands at one (β, s) share one program with three output slots), and the two
node differences, with their bridges to the Spec definitions. The literals are printed by
`tools/order_one_cert/program.py` (`lean_def`), which mirrors them. -/

open ProbabilityTheory

namespace TensorEngine.LearningRateTransfer.Instance.Window.Check

/-- tanh(x)² φ(x), the integrand of q. -/
def qProg : List Instr := [.var, .tanh 0, .sq 1, .rat 2, .pi, .mul 3 4, .sqrt 5, .inv 6, .sq 0, .rat (1 / 2), .mul 8 9,
  .neg 10, .exp 11, .mul 7 12, .mul 2 13]

/-- The output slots of `qProg`. -/
def qOuts : List ℕ := [14]

/-- d(√p x)² φ(x) (param p), the integrand of β at p = q. -/
def betaProg : List Instr := [.var, .param 0, .sqrt 1, .mul 2 0, .rat 1, .tanh 3, .sq 5, .sub 4 6, .sq 7, .rat 2, .pi,
  .mul 9 10, .sqrt 11, .inv 12, .sq 0, .rat (1 / 2), .mul 14 15, .neg 16, .exp 17, .mul 13 18, .mul 8 19]

/-- The output slots of `betaProg`. -/
def betaOuts : List ℕ := [20]

/-- `cInt`, `qInt`, `dInt` β s x · φ(x) (params β, s). -/
def innerProg : List Instr := [.var, .param 0, .param 1, .tanh 0, .rat 1, .sq 3, .sub 4 5, .sq 2, .mul 1 7, .sq 6,
  .mul 8 9, .rat 2, .pi, .mul 11 12, .sqrt 13, .inv 14, .sq 0, .rat (1 / 2), .mul 16 17, .neg 18, .exp 19, .mul 15 20,
  .rat (720842865099289 / 1250000000000000), .mul 22 10, .add 4 23, .rat (557188535181299 / 2500000000000000), .sqrt 12,
  .inv 26, .mul 25 27, .sqrt 24, .inv 29, .mul 28 30, .rat (720842865099289 / 2500000000000000), .mul 32 16, .inv 24,
  .mul 33 34, .neg 35, .exp 36, .mul 31 37, .rat (1825754878695609 / 1250000000000000), .mul 39 10, .add 4 40,
  .rat (2506998928192869 / 2500000000000000), .mul 42 27, .sqrt 41, .inv 44, .mul 43 45,
  .rat (1825754878695609 / 2500000000000000), .mul 47 16, .inv 41, .mul 48 49, .neg 50, .exp 51, .mul 46 52,
  .rat (281949318121 / 80000000000), .mul 54 10, .add 4 55, .rat (273123218963 / 500000000000), .mul 57 27, .sqrt 56,
  .inv 59, .mul 58 60, .rat (281949318121 / 160000000000), .mul 62 16, .inv 56, .mul 63 64, .neg 65, .exp 66,
  .mul 61 67, .add 38 53, .add 69 68, .rat (20753047 / 100000000), .rat (26848517 / 50000000), .mul 72 0, .mul 73 30,
  .erf 74, .mul 71 75, .rat (58672273 / 100000000), .rat (42728853 / 50000000), .mul 78 0, .mul 79 45, .erf 80,
  .mul 77 81, .rat (514367 / 2500000), .rat (530989 / 400000), .mul 84 0, .mul 85 60, .erf 86, .mul 83 87, .add 76 82,
  .add 89 88, .mul 3 90, .mul 6 70, .mul 91 21, .mul 70 21, .mul 92 21]

/-- The output slots of `innerProg`. -/
def innerOuts : List ℕ := [93, 94, 95]

/-- `cInt'`, `qInt'`, `dInt'` β s x · φ(x) (params β, s). -/
def inner'Prog : List Instr := [.var, .param 0, .param 1, .tanh 0, .rat 1, .sq 3, .sub 4 5, .sq 2, .mul 1 7, .sq 6,
  .mul 8 9, .rat 2, .pi, .mul 11 12, .sqrt 13, .inv 14, .sq 0, .rat (1 / 2), .mul 16 17, .neg 18, .exp 19, .mul 15 20,
  .mul 11 1, .mul 22 2, .mul 23 9, .rat (720842865099289 / 1250000000000000), .mul 25 10, .add 4 26,
  .rat (519614436164551759455828305521 / 3125000000000000000000000000000), .mul 28 16, .inv 27, .sq 30, .mul 29 31,
  .rat (720842865099289 / 2500000000000000), .mul 33 30, .sub 32 34, .rat (557188535181299 / 2500000000000000),
  .sqrt 12, .inv 37, .mul 36 38, .sqrt 27, .inv 40, .mul 39 41, .mul 33 16, .mul 43 30, .neg 44, .exp 45, .mul 42 46,
  .mul 47 35, .rat (1825754878695609 / 1250000000000000), .mul 49 10, .add 4 50,
  .rat (3333380877080817934345275880881 / 3125000000000000000000000000000), .mul 52 16, .inv 51, .sq 54, .mul 53 55,
  .rat (1825754878695609 / 2500000000000000), .mul 57 54, .sub 56 58, .rat (2506998928192869 / 2500000000000000),
  .mul 60 38, .sqrt 51, .inv 62, .mul 61 63, .mul 57 16, .mul 65 54, .neg 66, .exp 67, .mul 64 68, .mul 69 59,
  .rat (281949318121 / 80000000000), .mul 71 10, .add 4 72, .rat (79495417988896858970641 / 12800000000000000000000),
  .mul 74 16, .inv 73, .sq 76, .mul 75 77, .rat (281949318121 / 160000000000), .mul 79 76, .sub 78 80,
  .rat (273123218963 / 500000000000), .mul 82 38, .sqrt 73, .inv 84, .mul 83 85, .mul 79 16, .mul 87 76, .neg 88,
  .exp 89, .mul 86 90, .mul 91 81, .add 48 70, .add 93 92, .mul 33 0, .mul 95 30, .mul 47 96, .mul 57 0, .mul 98 54,
  .mul 69 99, .mul 79 0, .mul 101 76, .mul 91 102, .add 97 100, .add 104 103, .neg 105, .mul 3 106, .mul 107 24,
  .mul 94 24, .neg 109, .mul 6 94, .mul 111 24, .mul 108 21, .mul 110 21, .mul 112 21]

/-- The output slots of `inner'Prog`. -/
def inner'Outs : List ℕ := [113, 114, 115]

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

/-- The output slots of `outerProg`. -/
def outerOuts : List ℕ := [107]

/-- tanh x − φ̃ x and d x − d̃ x. -/
def nodeProg : List Instr := [.var, .rat (20753047 / 100000000), .rat (26848517 / 50000000), .mul 2 0, .erf 3, .mul 1 4,
  .rat (58672273 / 100000000), .rat (42728853 / 50000000), .mul 7 0, .erf 8, .mul 6 9, .rat (514367 / 2500000),
  .rat (530989 / 400000), .mul 12 0, .erf 13, .mul 11 14, .add 5 10, .add 16 15,
  .rat (557188535181299 / 2500000000000000), .pi, .sqrt 19, .inv 20, .mul 18 21,
  .rat (720842865099289 / 2500000000000000), .sq 0, .mul 23 24, .neg 25, .exp 26, .mul 22 27,
  .rat (2506998928192869 / 2500000000000000), .mul 29 21, .rat (1825754878695609 / 2500000000000000), .mul 31 24,
  .neg 32, .exp 33, .mul 30 34, .rat (273123218963 / 500000000000), .mul 36 21, .rat (281949318121 / 160000000000),
  .mul 38 24, .neg 39, .exp 40, .mul 37 41, .tanh 0, .sub 43 17, .rat 1, .sq 43, .sub 45 46, .add 28 35, .add 48 42,
  .sub 47 49]

/-- The output slots of `nodeProg`. -/
def nodeOuts : List ℕ := [44, 50]

/-- Unfolds a program's real semantics at its output slots and the Spec integrands, then normalises both sides of each
output's equation. -/
macro "bridge" prog:ident outs:ident : tactic => `(tactic| (
  simp only [denote, Ops.run, Ops.step, Ops.slot, nth_cons_zero, nth_cons_of_ne, valOps, Nat.reduceAdd,
    Nat.reduceSub, Nat.reduceEqDiff, ne_eq, not_false_eq_true, Option.bind_some, Option.elim_some, List.length_cons,
    List.length_nil, List.forall₂_cons, List.forall₂_nil_left_iff, and_true, $prog:ident, $outs:ident]
  simp only [cInt, qInt, dInt, cInt', qInt', dInt', outerInt, innerV, innerV', mixG, mixM, mixMv, mixGv, mixGj, mixR,
    phiT, dT, Fin.sum_univ_three, mixK, mixW, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
    Matrix.head_cons, Matrix.tail_cons, d, gaussianPDFReal, NNReal.coe_one, sub_zero, mul_one, div_eq_mul_inv,
    ← inv_pow]
  push_cast
  and_intros
  all_goals ring_nf))

-- Unfolding a program of ~100 slots nests ~100 `Option.bind`s.
set_option maxRecDepth 10000

/-- A relation between output slots and functions holds at every x once it holds at each x: the bridges prove all
outputs at one x, so the program's run unfolds once for all of them. -/
lemma forall₂_of_forall {α β : Type} {R : α → β → ℝ → Prop} :
    ∀ {ks : List α} {gs : List β}, (∀ x, List.Forall₂ (fun k g => R k g x) ks gs) →
      List.Forall₂ (fun k g => ∀ x, R k g x) ks gs
  | [], _, h => by
    obtain rfl := List.forall₂_nil_left_iff.mp (h 0)
    exact .nil
  | _ :: _, _, h => by
    obtain ⟨_, _, -, -, rfl⟩ := List.forall₂_cons_left_iff.mp (h 0)
    exact .cons (fun x => (List.forall₂_cons.mp (h x)).1) (forall₂_of_forall fun x => (List.forall₂_cons.mp (h x)).2)

/-- Slots ks of p compute the integrands gs times the Gaussian density. -/
def Computes (p : List Instr) (ks : List ℕ) (ρ : ℕ → ℝ) (gs : List (ℝ → ℝ)) : Prop :=
  List.Forall₂ (fun k (g : ℝ → ℝ) => ∀ x, denote p k ρ x = g x * gaussianPDFReal 0 1 x) ks gs

theorem computes_qProg (ρ : ℕ → ℝ) : Computes qProg qOuts ρ [fun x => Real.tanh x ^ 2] :=
  forall₂_of_forall fun x => by bridge qProg qOuts

theorem computes_betaProg (ρ : ℕ → ℝ) : Computes betaProg betaOuts ρ [fun x => d (Real.sqrt (ρ 0) * x) ^ 2] :=
  forall₂_of_forall fun x => by bridge betaProg betaOuts

theorem computes_innerProg (ρ : ℕ → ℝ) :
    Computes innerProg innerOuts ρ [cInt (ρ 0) (ρ 1), qInt (ρ 0) (ρ 1), dInt (ρ 0) (ρ 1)] :=
  forall₂_of_forall fun x => by bridge innerProg innerOuts

theorem computes_inner'Prog (ρ : ℕ → ℝ) :
    Computes inner'Prog inner'Outs ρ [cInt' (ρ 0) (ρ 1), qInt' (ρ 0) (ρ 1), dInt' (ρ 0) (ρ 1)] :=
  forall₂_of_forall fun x => by bridge inner'Prog inner'Outs

theorem computes_outerProg (ρ : ℕ → ℝ) :
    Computes outerProg outerOuts ρ [outerInt (ρ 0) (ρ 1) (ρ 2) (ρ 3) (ρ 4)] :=
  forall₂_of_forall fun x => by bridge outerProg outerOuts

/-- The node differences tanh − φ̃ and d − d̃. -/
theorem denote_nodeProg (ρ : ℕ → ℝ) :
    List.Forall₂ (fun k (g : ℝ → ℝ) => ∀ x, denote nodeProg k ρ x = g x) nodeOuts
      [fun x => Real.tanh x - phiT x, fun x => d x - dT x] :=
  forall₂_of_forall fun x => by bridge nodeProg nodeOuts

end TensorEngine.LearningRateTransfer.Instance.Window.Check
