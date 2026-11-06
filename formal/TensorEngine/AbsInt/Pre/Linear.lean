/- Precondition of a linear op at init: the executed `Ops.linear` with fresh weights drawn from the node's own source
   (rows L²-orthogonal of second moment s², or `s G` with `G`'s rows standard Gaussian, which adds the law facts), the
   fan-in, s² and the multiplier's square within explicit bounds of the rule's exponents along the ray. -/
import TensorEngine.AbsInt.Node
import TensorEngine.Ops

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

/-- The law facts of a linear op's output from its input's, for Gaussian rows (`gauss`; else none): its entry fourth
    moment from the input's effective one `M` (`Cert.m4e`), `3 (b sHi kHi)² M` (`E y_i⁴ = 3 kf⁴ s⁴ E‖x‖⁴`);
    Gaussian-mixture entries when the input also has a lower constant `l`, of moment ratio `b sHi kHi M / l`
    (`linearForward_init_kindSound`). -/
noncomputable def linearLaw (C : LinearConsts) (gauss : Bool) : List Cert → Law
  | [c] => if gauss then
      { m4 := c.m4e.map (3 * (C.b * C.sHi * C.kHi) ^ 2 * ·)
        gmix := c.m4e.bind fun Q => c.lo.map fun l => C.b * C.sHi * C.kHi * Q / l }
    else {}
  | _ => {}

/-- `Ops.linear` by `k N` with the `m N × n N` weights `W N ω` on input 0 (zero past the output). -/
noncomputable def linearExec (m n : ℝ → ℕ) (k : ℝ → ℝ) (W : ℝ → Ω → ℕ → ℕ → ℝ) :
    ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ := fun N ω xs i =>
  if h : i < m N then
    Ops.linear (k N) (fun (i' : Fin (m N)) (j : Fin (n N)) => W N ω i' j) (fun j => (xs.headD fun _ => 0) j) ⟨i, h⟩
  else 0

/-- Rows of second moment `s²` independent of an input of size `d` and entries `v` at `N`: every entry of each of
    the `m N` rows is in L², a row's entries are pairwise orthogonal of second moment `s²`, and each row is
    independent of the input. -/
def IndepRows (μ : Measure Ω) (d m : ℝ → ℕ) (v : ℝ → Ω → ℕ → ℝ)
    (W : ℝ → Ω → ℕ → ℕ → ℝ) (s : ℝ → ℝ) (N : ℝ) :
    Prop :=
  ∀ i : Fin (m N), (∀ l : Fin (d N), MemLp (fun ω => W N ω i l) 2 μ) ∧
    (∀ l l' : Fin (d N), l ≠ l' → ∫ ω, W N ω i l * W N ω i l' ∂μ = 0) ∧
    (∀ l : Fin (d N), ∫ ω, W N ω i l ^ 2 ∂μ = s N ^ 2) ∧
    IndepFun (fun ω (l : Fin (d N)) => W N ω i l) (fun ω (l : Fin (d N)) => v N ω l) μ

/-- Rows fresh against an input whose entries are in L² (`IndepRows`). -/
def FreshRows (μ : Measure Ω) (d m : ℝ → ℕ) (v : ℝ → Ω → ℕ → ℝ)
    (W : ℝ → Ω → ℕ → ℕ → ℝ) (s : ℝ → ℝ) (N : ℝ) :
    Prop :=
  (∀ l : Fin (d N), MemLp (fun ω => v N ω l) 2 μ) ∧ IndepRows μ d m v W s N

/-- Rows of second moment `s²` from source `p` at `N`: each of the first `m N` rows (its first `d N` entries) is a
    function of `p`'s draw, its entries in L², pairwise orthogonal, of second moment `s²`. -/
def SrcRows (S : String → ℝ → MeasurableSpace Ω) (μ : Measure Ω) (p : String) (d m : ℝ → ℕ)
    (W : ℝ → Ω → ℕ → ℕ → ℝ) (s : ℝ → ℝ) (N : ℝ) : Prop :=
  ∀ i < m N, Measurable[S p N] (fun ω (l : Fin (d N)) => W N ω i l) ∧
    (∀ l : Fin (d N), MemLp (fun ω => W N ω i l) 2 μ) ∧
    (∀ l l' : Fin (d N), l ≠ l' → ∫ ω, W N ω i l * W N ω i l' ∂μ = 0) ∧
    ∀ l : Fin (d N), ∫ ω, W N ω i l ^ 2 ∂μ = s N ^ 2

/-- Gaussian rows from source `p` at `N`: each of the first `m N` rows of `G` (its first `d N` entries) is standard
    Gaussian and a function of `p`'s draw. -/
def GaussRows (S : String → ℝ → MeasurableSpace Ω) (μ : Measure Ω) (p : String) (d m : ℝ → ℕ)
    (G : ℝ → Ω → ℕ → ℕ → ℝ) (N : ℝ) : Prop :=
  ∀ i < m N, HasLaw (fun ω (l : Fin (d N)) => G N ω i l) (Measure.pi fun _ => gaussianReal 0 1) μ ∧
    Measurable[S p N] fun ω (l : Fin (d N)) => G N ω i l

/-- A linear op's weights from source `p`: rows of second moment `s²` (`SrcRows`), or, with `gauss`, `s G` with
    `G`'s rows standard Gaussian (`GaussRows`). -/
def LinearRows (S : String → ℝ → MeasurableSpace Ω) (μ : Measure Ω) (p : String) (d m : ℝ → ℕ)
    (W : ℝ → Ω → ℕ → ℕ → ℝ) (s : ℝ → ℝ) : Bool → Prop
  | false => ∀ N : ℝ, 1 ≤ N → SrcRows S μ p d m W s N
  | true => ∃ G, W = (fun N ω i l => s N * G N ω i l) ∧ ∀ N : ℝ, 1 ≤ N → GaussRows S μ p d m G N

/-- Linear at init: one input, a random init part of exponent `σ` of the parameter `p`, no pretrained grown part or
    reused weight, the weights drawn from the node's own source `p` (`LinearRows`, Gaussian when `gauss`) in a model
    of independent sources, sizes, `s²` and `kf²` within `C`'s bounds beyond `C.N0`; the law map `linearLaw C gauss`. -/
def freshGaussianLinear (C : LinearConsts) (gauss : Bool) : Precond Ω := fun A r _ S n μ ins od =>
  ∃ d v σ k mu g kf, ∃ s : ℝ → ℝ, ∃ W p, ins.dims = [d] ∧ ins.vals = [v] ∧ n.op.p = some ⟨some σ, mu, g⟩ ∧
    n.op.op.paramName = some p ∧ pretrainedShape n.op.p = false ∧ n.op.ctx.factor = some k ∧
    initCoherent n.op.op n.op.ctx.assumptions = false ∧ n.exec = linearExec od d kf W ∧ n.κ = linearκ C ∧
    n.law = linearLaw C gauss ∧ Sources S μ ∧ IsProbabilityMeasure μ ∧ 0 < C.a ∧ 0 < C.sLo ∧ 0 < C.kLo ∧
    LinearRows S μ p d od W s gauss ∧
    ∀ N : ℝ, 1 ≤ N → C.N0 ≤ N → 0 < od N ∧
      C.a * N ^ Exp.val A r (fans n.op.op).1 ≤ d N ∧ (d N : ℝ) ≤ C.b * N ^ Exp.val A r (fans n.op.op).1 ∧
      C.sLo * N ^ (2 * Exp.val A r σ) ≤ s N ^ 2 ∧ s N ^ 2 ≤ C.sHi * N ^ (2 * Exp.val A r σ) ∧
      C.kLo * N ^ (2 * Exp.val A r k) ≤ kf N ^ 2 ∧ kf N ^ 2 ≤ C.kHi * N ^ (2 * Exp.val A r k)

end TensorEngine.AbsInt.Pre
