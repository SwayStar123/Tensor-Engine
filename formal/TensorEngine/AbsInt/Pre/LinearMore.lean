/- Preconditions at init of two linear-family ops beyond a dense linear map: a batched grouped op (block-diagonal:
   member g's rows read only its own slice of the input) and the short causal convolution (per channel, its K random
   taps over the zero-padded window of past positions). A lookup (a linear map of a one-hot input) is
   `freshGaussianLinear` at the fan-in the rule reads. -/
import TensorEngine.AbsInt.Pre.Linear
import TensorEngine.OpsReal.ShortConv

namespace TensorEngine.AbsInt.Pre

open Rules MeasureTheory

variable {Ω : Type*} [MeasurableSpace Ω]

/-- The batched grouped op (`torch_ops.grouped`, `batched`): output entry `i` is row `i` of the `od N × fi N` stacked
    member weights `W N ω` (`Ops.linear` by `k N`) applied to the slice of input 0 of `i`'s member `g` (`oix`: output
    entry of member `g`, row `o`), the slice's entry `l` at `ix N (g, l)`; zero past the output. -/
noncomputable def groupedExec {G O d : ℝ → ℕ} (od fi : ℝ → ℕ)
    (oix : ∀ N, Fin (G N) × Fin (O N) ≃ Fin (od N))
    (ix : ∀ N, Fin (G N) × Fin (fi N) ≃ Fin (d N)) (k : ℝ → ℝ) (W : ℝ → Ω → ℕ → ℕ → ℝ) :
    ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ := fun N ω xs i =>
  if h : i < od N then
    Ops.linear (k N) (fun (i' : Fin (od N)) (l : Fin (fi N)) => W N ω i' l)
      (fun l => (xs.headD fun _ => 0) (ix N (((oix N).symm ⟨i, h⟩).1, l))) ⟨i, h⟩
  else 0

/-- Batched grouped at init: as `freshGaussianLinear` without the law (rows of second moment `s²` from the node's
    own source `p`, `SrcRows`, `C`'s bounds with the per-member fan-in `fi`), the stacked `G·O` rows of member `g`
    reading its own slice `x[g]` of `fi` entries (`groupedExec`); constants `linearκ C`, no law fact. -/
def groupedBatched (C : LinearConsts) : Precond Ω := fun A r _ S n μ ins od =>
  ∃ (d : ℝ → ℕ) (v : ℝ → Ω → ℕ → ℝ) (σ k : Exp) (mu g : Option Exp) (kf s : ℝ → ℝ)
      (W : ℝ → Ω → ℕ → ℕ → ℝ)
    (p : String), ∃ G O fi : ℝ → ℕ, ∃ oix : ∀ N, Fin (G N) × Fin (O N) ≃ Fin (od N),
    ∃ ix : ∀ N, Fin (G N) × Fin (fi N) ≃ Fin (d N), ins.dims = [d] ∧ ins.vals = [v] ∧
    n.op.p = some ⟨some σ, mu, g⟩ ∧ n.op.op.paramName = some p ∧ n.op.op.batched = true ∧
    pretrainedShape n.op.p = false ∧ n.op.ctx.factor = some k ∧
        initCoherent n.op.op n.op.ctx.assumptions = false ∧
    n.exec = groupedExec od fi oix ix kf W ∧ n.κ = linearκ C ∧ n.law = (fun _ => {}) ∧ Sources S μ ∧
    IsProbabilityMeasure μ ∧ 0 < C.a ∧ 0 < C.sLo ∧ 0 < C.kLo ∧
        (∀ N : ℝ, 1 ≤ N → SrcRows S μ p fi od W s N) ∧
    ∀ N : ℝ, 1 ≤ N → C.N0 ≤ N → 0 < od N ∧
      C.a * N ^ Exp.val A r (fans n.op.op).1 ≤ fi N ∧ (fi N : ℝ) ≤ C.b * N ^ Exp.val A r (fans n.op.op).1 ∧
      C.sLo * N ^ (2 * Exp.val A r σ) ≤ s N ^ 2 ∧ s N ^ 2 ≤ C.sHi * N ^ (2 * Exp.val A r σ) ∧
      C.kLo * N ^ (2 * Exp.val A r k) ≤ kf N ^ 2 ∧ kf N ^ 2 ≤ C.kHi * N ^ (2 * Exp.val A r k)

/-- Channel `c`'s window at position `(b, t)` (sequence `b`, time `t`) of input `x` (entry `((b, t), c)` at
    `ix N ((b, t), c)`): tap `j` reads `x_((b, t−j), c)`, zero before the sequence's first position. -/
def shortconvWindow {B T Ch d : ℝ → ℕ} (ix : ∀ N, (Fin (B N) × Fin (T N)) × Fin (Ch N) ≃ Fin (d N))
    (N : ℝ)
    (x : ℕ → ℝ) (bt : Fin (B N) × Fin (T N)) (c : Fin (Ch N)) (j : ℕ) : ℝ :=
  if j ≤ bt.2 then x (ix N ((bt.1, ⟨bt.2 - j, lt_of_le_of_lt (Nat.sub_le _ _) bt.2.2⟩), c)) else 0

/-- The short causal convolution: `Ops.shortConv` (`primitives.shortconv.short_conv`) on each sequence `b` of input 0
    (position `t`, channel `c` at `ix N ((b, t), c)`) with channel `c`'s taps `W_(c, j)`, `j < K`; output entry
    `((b, t), c)` in the input's layout, zero past it. -/
noncomputable def shortconvWindowExec {B T Ch d : ℝ → ℕ} (K : ℝ → ℕ)
    (ix : ∀ N, (Fin (B N) × Fin (T N)) × Fin (Ch N) ≃ Fin (d N)) (W : ℝ → Ω → ℕ → ℕ → ℝ) :
    ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ := fun N ω xs i =>
  if h : i < d N then
    Ops.shortConv (fun t c => (xs.headD fun _ => 0) (ix N ((((ix N).symm ⟨i, h⟩).1.1, t), c)))
      (fun c (j : Fin (K N)) => W N ω c j) ((ix N).symm ⟨i, h⟩).1.2 ((ix N).symm ⟨i, h⟩).2
  else 0

omit [MeasurableSpace Ω] in
/-- `shortconvWindowExec` as the tap sum over the zero-padded windows: `Σ_(j < K) W_(c, j) x_((b, t−j), c)`. -/
theorem shortconvWindowExec_apply {B T Ch d : ℝ → ℕ} (K : ℝ → ℕ)
    (ix : ∀ N, (Fin (B N) × Fin (T N)) × Fin (Ch N) ≃ Fin (d N)) (W : ℝ → Ω → ℕ → ℕ → ℝ)
        (N : ℝ) (ω : Ω)
    (xs : List (ℕ → ℝ)) (i : ℕ) :
    shortconvWindowExec K ix W N ω xs i = if h : i < d N then
      ∑ j : Fin (K N), W N ω ((ix N).symm ⟨i, h⟩).2 j *
        shortconvWindow ix N (xs.headD fun _ => 0) ((ix N).symm ⟨i, h⟩).1 ((ix N).symm ⟨i, h⟩).2 j
    else 0 := by
  unfold shortconvWindowExec
  split_ifs
  · simp [shortconvWindow]
  · rfl

/-- A short convolution's declared constants: taps' `s² ∈ [a, b] N^(2σ)`, `1 ≤ K ≤ CK`, beyond `N0`. -/
structure ShortconvConsts where
  a : ℝ
  b : ℝ
  CK : ℝ
  N0 : ℝ

/-- The constants of a short convolution: upper `b CK hi` (each input position in at most K windows), lower `a lo`
    (in at least one: its own position's tap), beyond the larger threshold. -/
def shortconvκ (C : ShortconvConsts) : List Cert → ℝ × Option ℝ × ℝ
  | [c] => (C.b * C.CK * c.hi, c.lo.map (C.a * ·), max c.N0 C.N0)
  | _ => (0, none, 0)

/-- Short convolution at init with random taps: one input (sequences × positions × channels, layout `ix`), the
    output in its layout, random taps (σ present) from the node's own source `p` (channel `c`'s `K` taps
    L²-orthogonal of second moment `s²`, `SrcRows`) in a model of independent sources, no pretrained part, a kernel
    size whose rule exponent vanishes on the ray (K fixed); beyond `C.N0`, `1 ≤ K ≤ CK` and `s²` within
    `[a, b] N^(2σ)`; constants `shortconvκ C`, no law fact. -/
def shortconvRandomTaps (C : ShortconvConsts) : Precond Ω := fun A r _ S n μ ins od =>
  ∃ (d : ℝ → ℕ) (v : ℝ → Ω → ℕ → ℝ) (σ kt : Exp) (mu g : Option Exp), ∃ B T Ch K : ℝ → ℕ,
    ∃ ix : ∀ N, (Fin (B N) × Fin (T N)) × Fin (Ch N) ≃ Fin (d N),
        ∃ (s : ℝ → ℝ) (W : ℝ → Ω → ℕ → ℕ → ℝ)
    (p : String),
    ins.dims = [d] ∧ ins.vals = [v] ∧ od = d ∧ n.op.p = some ⟨some σ, mu, g⟩ ∧
        n.op.op.paramName = some p ∧
    pretrainedShape n.op.p = false ∧ n.op.op.kernel = some kt ∧ Exp.val A r kt = 0 ∧
    n.exec = shortconvWindowExec K ix W ∧ n.κ = shortconvκ C ∧ n.law = (fun _ => {}) ∧ Sources S μ ∧
    IsProbabilityMeasure μ ∧ 0 < C.a ∧ (∀ N : ℝ, 1 ≤ N → SrcRows S μ p K Ch W s N) ∧
    ∀ N : ℝ, 1 ≤ N → C.N0 ≤ N → 1 ≤ K N ∧ (K N : ℝ) ≤ C.CK ∧
      C.a * N ^ (2 * Exp.val A r σ) ≤ s N ^ 2 ∧ s N ^ 2 ≤ C.b * N ^ (2 * Exp.val A r σ)

end TensorEngine.AbsInt.Pre
