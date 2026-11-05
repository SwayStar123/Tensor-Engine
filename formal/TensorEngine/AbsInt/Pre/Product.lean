/- Preconditions of the products of two inputs at init: the entrywise product (`mul`, `Ops.mulElem`) and the score
   contraction on the rule's coherent branch (`contract`, `Ops.contract`, the self-diagonal claim). Both bound the
   output's mean square from above by the inputs' entry fourth moments (`Cert.m4e`), so a node lacking one is UNKNOWN
   (`needsM4e`); no law fact. -/
import TensorEngine.AbsInt.Node
import TensorEngine.Ops.Elementwise

namespace TensorEngine.AbsInt.Pre

open Rules MeasureTheory

variable {Ω : Type*} [MeasurableSpace Ω]

/-- The node needs every input's effective entry fourth moment (`Cert.m4e`). -/
def needsM4e (kind : String) (cs : List Cert) : Option String :=
  if cs.all (·.m4e.isSome) then none else some s!"{kind}: an input's entry fourth moment (m4 or gmix)"

/-- `√(M_a M_b)` of two inputs' effective entry fourth moments. -/
noncomputable def m4Prod : List Cert → ℝ
  | [ca, cb] => √(ca.m4e.getD 0 * cb.m4e.getD 0)
  | _ => 0

/-- The larger of two inputs' thresholds. -/
def maxN0 : List Cert → ℝ
  | [ca, cb] => max ca.N0 cb.N0
  | _ => 0

/-- The executed `mul` op: entrywise `Ops.mulElem` of its first two inputs (`torch_ops`' `a * b`). -/
def mulExec : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ := fun _ _ xs j => Ops.mulElem (xs.getD 0 0 j) (xs.getD 1 0 j)

/-- The product of two inputs of the output's size, any joint law: no pretrained part, executed as `mulExec`,
    constants upper `√(M_a M_b)` beyond the inputs' thresholds, no law fact, missing without both inputs' `m4e`; the
    inputs' entry fourth moments integrable at every `N ≥ 1` (below the thresholds too). -/
def mulFourth : Precond Ω := fun _ _ _ _ n μ ins od => ∃ va vb, ins.dims = [od, od] ∧ ins.vals = [va, vb] ∧
  pretrainedShape n.op.p = false ∧ n.exec = mulExec ∧ n.κ = (fun cs => (m4Prod cs, none, maxN0 cs)) ∧
  n.law = (fun _ => {}) ∧ n.missingFact = needsM4e "mul" ∧
  ∀ N : ℝ, 1 ≤ N → Integrable (fun ω => ms4 (od N) (va N ω)) μ ∧ Integrable (fun ω => ms4 (od N) (vb N ω)) μ

/-- A contraction's declared constants: the contracted size `d ≤ Cd N^(val over)`, the factor's square
    `kf² ≤ kHi N^(2 val factor)`, beyond `N0`. -/
structure ContractConsts where
  Cd : ℝ
  kHi : ℝ
  N0 : ℝ

/-- `torch_ops.contract` per block: score `ixO (g, q, k)` is `Ops.contract kf` of `a`'s rows `ixA (g, q, ·)` and
    `b`'s rows `ixB (g, k, ·)` (zero past the `od` scores). -/
def contractScores {G Tq Tk d dA dB od : ℕ} (ixA : Fin G × Fin Tq × Fin d ≃ Fin dA)
    (ixB : Fin G × Fin Tk × Fin d ≃ Fin dB) (ixO : Fin G × Fin Tq × Fin Tk ≃ Fin od) (kf : ℝ) (a b : ℕ → ℝ) :
    ℕ → ℝ := fun i =>
  if h : i < od then
    Ops.contract kf (fun q c => a (ixA ((ixO.symm ⟨i, h⟩).1, q, c))) (fun k c => b (ixB ((ixO.symm ⟨i, h⟩).1, k, c)))
      (ixO.symm ⟨i, h⟩).2.1 (ixO.symm ⟨i, h⟩).2.2
  else 0

/-- The executed `contract` op: `contractScores` of its first two inputs over the layouts at `N`. -/
def contractExec (G Tq Tk d dA dB od : ℝ → ℕ) (ixA : ∀ N, Fin (G N) × Fin (Tq N) × Fin (d N) ≃ Fin (dA N))
    (ixB : ∀ N, Fin (G N) × Fin (Tk N) × Fin (d N) ≃ Fin (dB N))
    (ixO : ∀ N, Fin (G N) × Fin (Tq N) × Fin (Tk N) ≃ Fin (od N)) (kf : ℝ → ℝ) :
    ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ := fun N _ xs =>
  contractScores (ixA N) (ixB N) (ixO N) (kf N) (xs.getD 0 0) (xs.getD 1 0)

/-- The contraction of two inputs (any joint law, e.g. both the same tensor) on the rule's coherent branch (same
    inputs or init-coherent: claims.CONTRACT_SELF_DIAGONAL), with the rule's contracted size `over` and factor:
    no pretrained part, executed as `contractExec` over block layouts, `d ≤ Cd N^(val over)` and
    `kf² ≤ kHi N^(2 val factor)` beyond `C.N0`, constants upper `kHi Cd² √(M_a M_b)` beyond the inputs' thresholds
    and `C.N0`, no law fact, missing without both inputs' `m4e`; the inputs' entry fourth moments integrable at every
    `N ≥ 1`. -/
def contractCoherent (C : ContractConsts) : Precond Ω := fun A r _ _ n μ ins od =>
  ∃ G Tq Tk d dA dB ixA ixB ixO kf va vb o k, ins.dims = [dA, dB] ∧ ins.vals = [va, vb] ∧
    pretrainedShape n.op.p = false ∧ (n.op.op.sameInputs = true ∨ initCoherent n.op.op n.op.ctx.assumptions = true) ∧
    n.op.op.over = some o ∧ n.op.ctx.factor = some k ∧ n.exec = contractExec G Tq Tk d dA dB od ixA ixB ixO kf ∧
    n.κ = (fun cs => (C.kHi * C.Cd ^ 2 * m4Prod cs, none, max (maxN0 cs) C.N0)) ∧ n.law = (fun _ => {}) ∧
    n.missingFact = needsM4e "contract" ∧
    (∀ N : ℝ, 1 ≤ N → Integrable (fun ω => ms4 (dA N) (va N ω)) μ ∧ Integrable (fun ω => ms4 (dB N) (vb N ω)) μ) ∧
    ∀ N : ℝ, 1 ≤ N → C.N0 ≤ N → (d N : ℝ) ≤ C.Cd * N ^ Exp.val A r o ∧ kf N ^ 2 ≤ C.kHi * N ^ (2 * Exp.val A r k)

end TensorEngine.AbsInt.Pre
