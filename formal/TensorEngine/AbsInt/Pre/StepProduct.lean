/- Step preconditions of the parameter-product kinds (`gain`, `lerp`, `shortconv`): the kind's init obligation
   (`KindSound kind pre`) and `pre` on the init values, a trainable parameter (scales `(σ, μ, μ)`, `solve._scales`)
   whose init weights `W0` (any law) have `E ms4(W0) ≤ Cw N^(4σ)`, the op executed with `W0` at init and `W0 + U` at
   step t; the change is certified from above at order 2 from the order-4 moments of its factors (the declared
   update's, the inputs' changes', the inputs' init `m4e`). -/
import TensorEngine.AbsInt.Obligation
import TensorEngine.AbsInt.Pre.Lerp
import TensorEngine.AbsInt.Pre.LinearMore
import TensorEngine.AbsInt.StepBasic

namespace TensorEngine.AbsInt.Pre

open Rules MeasureTheory

variable {Ω : Type*} [MeasurableSpace Ω]

/-- The exponents of the channels in which a change certificate is nonzero. -/
def chanList (c : DCert) : List Exp := [c.chans.1, c.chans.2.1, c.chans.2.2.1, c.chans.2.2.2].filterMap id

/-- Their number. -/
def chanCount (c : DCert) : ℝ := (chanList c).length

/-- `torch_ops.gain` (`x * w`, `w` varying along a suffix of x's dims) with drawn weights: entrywise `Ops.gainMul` of
    input 0 by the weights `w` of `m N` entries, entry `i` reading `w (i % m)` (`gainExec` of a deterministic gain). -/
def bcastGainExec (m : ℝ → ℕ) (w : ℝ → Ω → ℕ → ℝ) : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ := fun N ω xs i =>
  Ops.gainMul ((xs.headD fun _ => 0) i) (w N ω (i % m N))

/-- Weights `w` of `m N` entries broadcast over a tensor's leading dims: entry `i` reads `w (i % m)`. -/
def bcast (m : ℝ → ℕ) (w : ℝ → Ω → ℕ → ℝ) : ℝ → Ω → ℕ → ℝ := fun N ω i => w N ω (i % m N)

/-- Weights `w` read as a row-major matrix of `n N` columns. -/
def rows (w : ℝ → Ω → ℕ → ℝ) (n : ℝ → ℕ) : ℝ → Ω → ℕ → ℕ → ℝ := fun N ω i l => w N ω (i * n N + l)

/-- `gain`'s change constants: upper `3 (n √(Cw hi_Δ) + √(M C4) + n √(C4 hi_Δ))` (`n` the input change's channel
    count, `M` the input's `m4e`, `C4` the update's declared fourth-moment constant), beyond the input's thresholds
    and `N0`; none without `M` or `C4`. -/
noncomputable def gainκΔ (p : String) (Cw N0 : ℝ) : UpdateDecl → List StepCert → Option (ℝ × Option ℝ × ℝ)
  | d, [c] => c.1.m4e.bind fun M => (d.moment p 4).map fun e =>
    (3 * (chanCount c.2 * √(Cw * c.2.hi) + √(e.2 * M) + chanCount c.2 * √(e.2 * c.2.hi)), none,
      max (max c.1.N0 c.2.N0) N0)
  | _, _ => none

/-- `lerp`'s change constants: upper `7` times the sum over `LERP_DELTA`'s terms `Δa, w Δb, w Δa, U a, U b, U Δb, U Δa`
    of `n_Δ √(C C')` (`n_Δ` the change's channel count, else 1; `C`, `C'` the factors' fourth-moment constants), beyond
    the inputs' thresholds and `N0`; none without both inputs' `m4e` or `C4`. -/
noncomputable def lerpκΔ (p : String) (Cw N0 : ℝ) : UpdateDecl → List StepCert → Option (ℝ × Option ℝ × ℝ)
  | d, [ca, cb] => ca.1.m4e.bind fun Ma => cb.1.m4e.bind fun Mb => (d.moment p 4).map fun e =>
    (7 * (chanCount ca.2 * √ca.2.hi + chanCount cb.2 * √(Cw * cb.2.hi) + chanCount ca.2 * √(Cw * ca.2.hi) +
      √(e.2 * Ma) + √(e.2 * Mb) + chanCount cb.2 * √(e.2 * cb.2.hi) + chanCount ca.2 * √(e.2 * ca.2.hi)), none,
      max (max (max ca.1.N0 ca.2.N0) (max cb.1.N0 cb.2.N0)) N0)
  | _, _ => none

/-- `shortconv`'s change constants with at most `CK` taps: upper `3 CK² (n √(Cw hi_Δ) + √(C4 M) + n √(C4 hi_Δ))`, as
    `gainκΔ`. -/
noncomputable def shortconvκΔ (CK : ℝ) (p : String) (Cw N0 : ℝ) : UpdateDecl → List StepCert → Option (ℝ × Option ℝ × ℝ)
  | d, [c] => c.1.m4e.bind fun M => (d.moment p 4).map fun e =>
    (3 * CK ^ 2 * (chanCount c.2 * √(Cw * c.2.hi) + √(e.2 * M) + chanCount c.2 * √(e.2 * c.2.hi)), none,
      max (max c.1.N0 c.2.N0) N0)
  | _, _ => none

/-- The step data of a kind multiplying its inputs by a trainable parameter `p` of scales `(σ, m, m)`: the law a
    probability measure, the node's order 2 and needs 4, the inputs' step entries a.e.-measurable; beyond `N0` the
    update of `msz N` entries, the init weights `W0` (any law) and the update a.e.-measurable, `ms4(W0)` integrable
    with `E ms4(W0) ≤ Cw N^(4σ)`. -/
def ProductStep (A : Finset String) (r : String → ℝ) (n : StepNode Ω) (μ : Measure Ω) (U : Update Ω)
    (ins : List (ℕ × Tensor Ω)) (σ m : Exp) (p : String) (msz : ℝ → ℕ) (W0 : ℝ → Ω → ℕ → ℝ) (Cw N0 : ℝ) : Prop :=
  IsProbabilityMeasure μ ∧ n.op.p = some ⟨some σ, some m, some m⟩ ∧ n.op.op.paramName = some p ∧ n.order = 2 ∧
    n.needs = 4 ∧ (∀ t ∈ ins, ∀ N j, j < t.2.dim N → AEStronglyMeasurable (fun ω => t.2.vt N ω j) μ) ∧
    ∀ N : ℝ, 1 ≤ N → N0 ≤ N → U.size p N = msz N ∧ (∀ j, AEStronglyMeasurable (fun ω => U.val p N ω j) μ) ∧
      (∀ j, AEStronglyMeasurable (fun ω => W0 N ω j) μ) ∧ Integrable (fun ω => ms4 (msz N) (W0 N ω)) μ ∧
      ∫ ω, ms4 (msz N) (W0 N ω) ∂μ ≤ Cw * N ^ (4 * Exp.val A r σ)

/-- `gain` at step t: `KindSound "gain" pre` and `pre` on the input `t`'s init values, `ProductStep`, the gain's
    `msz N` entries broadcast over the input's `P N` copies (`bcastGainExec`), constants `gainκΔ`. -/
def gainStep (pre : Precond Ω) (Cw N0 : ℝ) : StepPrecond Ω := fun A r asm S _ n μ U ins od =>
  ∃ j t σ m p msz, ∃ P : ℝ → ℕ, ∃ W0, ins = [(j, t)] ∧ KindSound "gain" pre ∧
    pre A r asm S n.toNode μ ⟨[t.dim], [t.v0]⟩ od ∧ ProductStep A r n μ U ins σ m p msz W0 Cw N0 ∧ od = t.dim ∧
    (∀ N, t.dim N = P N * msz N) ∧ n.exec = bcastGainExec msz W0 ∧
    n.execT U = bcastGainExec msz (fun N ω l => W0 N ω l + U.val p N ω l) ∧ n.κΔ = gainκΔ p Cw N0

/-- `lerp` at step t: `KindSound "lerp" pre` and `pre` on the inputs `a`, `b` (of equal size), `ProductStep`, the
    weights broadcast as in `gainStep` (`lerpExec`), constants `lerpκΔ`. -/
def lerpStep (pre : Precond Ω) (Cw N0 : ℝ) : StepPrecond Ω := fun A r asm S _ n μ U ins od =>
  ∃ ja ta jb tb σ m p msz, ∃ P : ℝ → ℕ, ∃ W0, ins = [(ja, ta), (jb, tb)] ∧ KindSound "lerp" pre ∧
    pre A r asm S n.toNode μ ⟨[ta.dim, tb.dim], [ta.v0, tb.v0]⟩ od ∧
    ProductStep A r n μ U ins σ m p msz W0 Cw N0 ∧ od = ta.dim ∧ tb.dim = ta.dim ∧
    (∀ N, ta.dim N = P N * msz N) ∧ n.exec = lerpExec (bcast msz W0) ∧
    n.execT U = lerpExec (bcast msz fun N ω l => W0 N ω l + U.val p N ω l) ∧ n.κΔ = lerpκΔ p Cw N0

/-- `shortconv` at step t: `KindSound "shortconv" pre` and `pre` on the input `t` (layout `ix`: sequences ×
    positions × `Ch N` channels), `ProductStep` with the taps `(Ch N, K N)` row-major (`rows`), at most `CK`
    taps, the rule's kernel size `kz` with `val kz ≥ 0`, `shortconvWindowExec`, constants `shortconvκΔ`. -/
def shortconvStep (pre : Precond Ω) (CK Cw N0 : ℝ) : StepPrecond Ω := fun A r asm S _ n μ U ins od =>
  ∃ j t σ m p, ∃ B T Ch K : ℝ → ℕ, ∃ ix : ∀ N, (Fin (B N) × Fin (T N)) × Fin (Ch N) ≃ Fin (t.dim N), ∃ kz W0,
    ins = [(j, t)] ∧ KindSound "shortconv" pre ∧ pre A r asm S n.toNode μ ⟨[t.dim], [t.v0]⟩ od ∧
    ProductStep A r n μ U ins σ m p (fun N => Ch N * K N) W0 Cw N0 ∧ od = t.dim ∧ (∀ N, (K N : ℝ) ≤ CK) ∧
    n.op.op.kernel = some kz ∧ 0 ≤ Exp.val A r kz ∧ n.exec = shortconvWindowExec K ix (rows W0 K) ∧
    n.execT U = shortconvWindowExec K ix (rows (fun N ω l => W0 N ω l + U.val p N ω l) K) ∧
    n.κΔ = shortconvκΔ CK p Cw N0

end TensorEngine.AbsInt.Pre
