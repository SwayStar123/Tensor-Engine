/- Precondition of a linear op at init: the executed `Ops.linear` with fresh random weights (each row's entries
   orthogonal in L², of second moment s², independent of the input, e.g. iid Gaussian), the fan-in, s² and the
   multiplier's square within explicit bounds of the rule's exponents along the ray. -/
import TensorEngine.AbsInt.Obligation
import TensorEngine.OpsReal

namespace TensorEngine.AbsInt.Pre

open Rules MeasureTheory ProbabilityTheory

variable {Ω : Type*} [MeasurableSpace Ω]

/-- A linear op's declared constants: `a N^f ≤ n_in ≤ b N^f`, `sLo N^(2σ) ≤ s² ≤ sHi N^(2σ)`,
    `kLo N^(2k) ≤ k² ≤ kHi N^(2k)`, beyond `N0`. -/
structure LinearConsts where
  a : ℝ
  b : ℝ
  sLo : ℝ
  sHi : ℝ
  kLo : ℝ
  kHi : ℝ
  N0 : ℝ

/-- The constants of a linear op: the input's times the products of the upper (lower) constants, beyond the larger
    threshold. -/
def linearκ (C : LinearConsts) : List Cert → ℝ × Option ℝ × ℝ
  | [c] => (C.b * C.sHi * C.kHi * c.hi, c.lo.map (C.a * C.sLo * C.kLo * ·), max c.N0 C.N0)
  | _ => (0, none, 0)

/-- `Ops.linear` by `k N` with the `m N × n N` weights `W N ω` on input 0 (zero past the output). -/
noncomputable def linearExec (m n : ℝ → ℕ) (k : ℝ → ℝ) (W : ℝ → Ω → ℕ → ℕ → ℝ) :
    ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ := fun N ω xs i =>
  if h : i < m N then
    Ops.linear (k N) (fun (i' : Fin (m N)) (j : Fin (n N)) => W N ω i' j) (fun j => (xs.headD fun _ => 0) j) ⟨i, h⟩
  else 0

/-- The weights' law at `N` against an input of size `d` and entries `v`: every entry of the input and of each of
    the `m N` rows is in L², a row's entries are pairwise orthogonal of second moment `s²`, and each row is
    independent of the input. -/
def FreshRows (μ : Measure Ω) (d m : ℝ → ℕ) (v : ℝ → Ω → ℕ → ℝ) (W : ℝ → Ω → ℕ → ℕ → ℝ) (s : ℝ → ℝ) (N : ℝ) :
    Prop :=
  (∀ l : Fin (d N), MemLp (fun ω => v N ω l) 2 μ) ∧ ∀ i : Fin (m N),
    (∀ l : Fin (d N), MemLp (fun ω => W N ω i l) 2 μ) ∧
    (∀ l l' : Fin (d N), l ≠ l' → ∫ ω, W N ω i l * W N ω i l' ∂μ = 0) ∧
    (∀ l : Fin (d N), ∫ ω, W N ω i l ^ 2 ∂μ = s N ^ 2) ∧
    IndepFun (fun ω (l : Fin (d N)) => W N ω i l) (fun ω (l : Fin (d N)) => v N ω l) μ

/-- Linear at init on the ray `(A, r)`: the node reads one tensor (size `d`, entries `v`), has a random init part of
    exponent `σ` and no pretrained grown part, reuses no weight (`initCoherent` false), has multiplier exponent `k`;
    it runs `Ops.linear` by `kf N` with weights `W` fresh against its input (`FreshRows`, at every `N ≥ 1`), and
    beyond `C.N0` its output (size `od`) is nonempty, its input size (the fan-in) is within `[a, b] N^(val fan_in)`,
    `s²` within `[sLo, sHi] N^(2 val σ)` and `kf²` within `[kLo, kHi] N^(2 val k)` (lower constants positive). Its
    constants are `linearκ C`. -/
def freshGaussianLinear (C : LinearConsts) : Precond Ω := fun A r n μ ins od =>
  ∃ d v σ k mu g kf s W, ins.dims = [d] ∧ ins.vals = [v] ∧ n.op.p = some ⟨some σ, mu, g⟩ ∧
    pretrainedShape n.op.p = false ∧ n.op.ctx.factor = some k ∧ initCoherent n.op.op n.op.ctx.assumptions = false ∧
    n.exec = linearExec od d kf W ∧ n.κ = linearκ C ∧ IsProbabilityMeasure μ ∧
    0 < C.a ∧ 0 < C.sLo ∧ 0 < C.kLo ∧ (∀ N : ℝ, 1 ≤ N → FreshRows μ d od v W s N) ∧
    ∀ N : ℝ, 1 ≤ N → C.N0 ≤ N → 0 < od N ∧
      C.a * N ^ Exp.val A r (fans n.op.op).1 ≤ d N ∧ (d N : ℝ) ≤ C.b * N ^ Exp.val A r (fans n.op.op).1 ∧
      C.sLo * N ^ (2 * Exp.val A r σ) ≤ s N ^ 2 ∧ s N ^ 2 ≤ C.sHi * N ^ (2 * Exp.val A r σ) ∧
      C.kLo * N ^ (2 * Exp.val A r k) ≤ kf N ^ 2 ∧ kf N ^ 2 ≤ C.kHi * N ^ (2 * Exp.val A r k)

end TensorEngine.AbsInt.Pre
