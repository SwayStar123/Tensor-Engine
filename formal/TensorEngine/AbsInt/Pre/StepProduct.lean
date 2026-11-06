/- Step preconditions of the parameter-product kinds (`gain`, `lerp`, `shortconv`): the kind's init precondition
   (`Pre/Gain.lean`, `Pre/Lerp.lean`, `Pre/LinearMore.lean`) on the init values, a trainable parameter (scales
   `(σ, μ, μ)`, `solve._scales`), the same op executed with the init weights `W0` at init and `W0 + U` at step t; the
   change is certified from above at order 2 from the order-4 moments of its factors (`W0`'s, the declared update's,
   the inputs' changes', the inputs' init `m4e`). -/
import TensorEngine.AbsInt.Pre.Gain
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

/-- Weights `w` read as a row-major matrix of `n N` columns. -/
def rows (w : ℝ → Ω → ℕ → ℝ) (n : ℝ → ℕ) : ℝ → Ω → ℕ → ℕ → ℝ := fun N ω i l =>
    w N ω (i * n N + l)

/-- `gain`'s change constants: upper `3 (n √(Cw hi_Δ) + √(M C4) + n √(C4 hi_Δ))` (`n` the input change's channel
    count, `M` the input's `m4e`, `C4` the update's declared fourth-moment constant), beyond the input's thresholds
    and `N0`; none without `M` or `C4`. -/
noncomputable def gainκΔ (p : String) (Cw N0 : ℝ) : UpdateDecl → List StepCert →
    Option (ℝ × Option ℝ × ℝ)
  | d, [c] => c.1.m4e.bind fun M => (d.moment p 4).map fun e =>
    (3 * (chanCount c.2 * √(Cw * c.2.hi) + √(e.2 * M) + chanCount c.2 * √(e.2 * c.2.hi)), none,
      max (max c.1.N0 c.2.N0) N0)
  | _, _ => none

/-- `lerp`'s change constants: upper `7` times the sum over `LERP_DELTA`'s terms
    `Δa, w Δb, w Δa, U a, U b, U Δb, U Δa` of `n_Δ √(C C')` (`n_Δ` the change's channel count, else 1; `C`,
    `C'` the factors' fourth-moment constants), beyond the inputs' thresholds and `N0`; none without both inputs'
    `m4e` or `C4`. -/
noncomputable def lerpκΔ (p : String) (Cw N0 : ℝ) : UpdateDecl → List StepCert →
    Option (ℝ × Option ℝ × ℝ)
  | d, [ca, cb] => ca.1.m4e.bind fun Ma => cb.1.m4e.bind fun Mb => (d.moment p 4).map fun e =>
    (7 * (chanCount ca.2 * √ca.2.hi + chanCount cb.2 * √(Cw * cb.2.hi) + chanCount ca.2 * √(Cw * ca.2.hi) +
      √(e.2 * Ma) + √(e.2 * Mb) + chanCount cb.2 * √(e.2 * cb.2.hi) + chanCount ca.2 * √(e.2 * ca.2.hi)), none,
      max (max (max ca.1.N0 ca.2.N0) (max cb.1.N0 cb.2.N0)) N0)
  | _, _ => none

/-- `shortconv`'s change constants with at most `CK` taps: upper `3 CK² (n √(Cw hi_Δ) + √(C4 M) + n √(C4
    hi_Δ))`, as `gainκΔ`. -/
noncomputable def shortconvκΔ (CK : ℝ) (p : String) (Cw N0 : ℝ) : UpdateDecl → List StepCert →
    Option (ℝ × Option ℝ × ℝ)
  | d, [c] => c.1.m4e.bind fun M => (d.moment p 4).map fun e =>
    (3 * CK ^ 2 * (chanCount c.2 * √(Cw * c.2.hi) + √(e.2 * M) + chanCount c.2 * √(e.2 * c.2.hi)), none,
      max (max c.1.N0 c.2.N0) N0)
  | _, _ => none

/-- The step data of a kind multiplying its inputs by a trainable parameter `p` of scales `(σ, m, m)`: the law a
    probability measure, the node's order 2 and needs 4, the inputs' step entries a.e.-measurable; beyond `N0` the
    update of `msz N` entries, a.e.-measurable. -/
def ProductStep (n : StepNode Ω) (μ : Measure Ω) (U : Update Ω) (ins : List (ℕ × Tensor Ω)) (σ m : Exp)
    (p : String)
    (msz : ℝ → ℕ) (N0 : ℝ) : Prop :=
  IsProbabilityMeasure μ ∧ n.op.p = some ⟨some σ, some m, some m⟩ ∧ n.op.op.paramName = some p ∧
      n.order = 2 ∧
    n.needs = 4 ∧ (∀ t ∈ ins, ∀ N j, j < t.2.dim N → AEStronglyMeasurable (fun ω => t.2.vt N ω j) μ) ∧
    ∀ N : ℝ, 1 ≤ N → N0 ≤ N → U.size p N = msz N ∧
        ∀ j, AEStronglyMeasurable (fun ω => U.val p N ω j) μ

/-- Drawn init weights `W0` of `sz N` entries (any law): beyond `N0` a.e.-measurable, `ms4(W0)` integrable with
    `E ms4(W0) ≤ Cw N^(4σ)`. -/
def WeightM4 (A : Finset String) (r : String → ℝ) (μ : Measure Ω) (σ : Exp) (sz : ℝ → ℕ)
    (W0 : ℝ → Ω → ℕ → ℝ)
    (Cw N0 : ℝ) : Prop :=
  ∀ N : ℝ, 1 ≤ N → N0 ≤ N → (∀ j, AEStronglyMeasurable (fun ω => W0 N ω j) μ) ∧
    Integrable (fun ω => ms4 (sz N) (W0 N ω)) μ ∧
        ∫ ω, ms4 (sz N) (W0 N ω) ∂μ ≤ Cw * N ^ (4 * Exp.val A r σ)

/-- `gain` at step t: `gainBounded w cHi cLo N0` on the input `t`'s init values, `ProductStep`, the update's `msz N`
    entries broadcast over the input's `P N` copies (entry `i` reads `U (i % msz)`) added to `w` (`gainExec`),
    constants `gainκΔ` with `Cw = cHi²` (`w⁴ ≤ cHi² N^(4σ)`). -/
def gainStep (w : ℝ → ℕ → ℝ) (cHi cLo N0 : ℝ) : StepPrecond Ω := fun A r asm S _ n μ U ins od =>
  ∃ j t σ m p msz, ∃ P : ℝ → ℕ, ins = [(j, t)] ∧
    gainBounded w cHi cLo N0 A r asm S n.toNode μ ⟨[t.dim], [t.v0]⟩ od ∧ ProductStep n μ U ins σ m p msz N0 ∧
    (∀ N, t.dim N = P N * msz N) ∧ n.execT U = gainExec (fun N ω i => w N i + U.val p N ω (i % msz N)) ∧
    n.κΔ = gainκΔ p (cHi ^ 2) N0

/-- `lerp` at step t with a drawn init weight: `lerpOrthogonal C` on the inputs `a`, `b`'s init values, executed as
    `lerpExec W0` (`WeightM4` with `Cw`, `N0`), `ProductStep`, the update broadcast as in `gainStep` added to `W0`,
    constants `lerpκΔ`. -/
def lerpStep (C : DrawConsts) (Cw N0 : ℝ) : StepPrecond Ω := fun A r asm S _ n μ U ins od =>
  ∃ ja ta jb tb σ m p msz, ∃ P : ℝ → ℕ, ∃ W0, ins = [(ja, ta), (jb, tb)] ∧
    lerpOrthogonal C A r asm S n.toNode μ ⟨[ta.dim, tb.dim], [ta.v0, tb.v0]⟩ od ∧
    ProductStep n μ U ins σ m p msz N0 ∧ WeightM4 A r μ σ ta.dim W0 Cw N0 ∧ (∀ N, ta.dim N = P N * msz N) ∧
    n.exec = lerpExec W0 ∧ n.execT U = lerpExec (fun N ω i => W0 N ω i + U.val p N ω (i % msz N)) ∧
    n.κΔ = lerpκΔ p Cw N0

/-- `lerp` at step t with a deterministic init weight: `lerpDeterministic w sHi N0` on the inputs' init values,
    `ProductStep`, the update broadcast as in `gainStep` added to `w`, constants `lerpκΔ` with `Cw = sHi²`. -/
def lerpDetStep (w : ℝ → ℕ → ℝ) (sHi N0 : ℝ) : StepPrecond Ω := fun A r asm S _ n μ U ins od =>
  ∃ ja ta jb tb σ m p msz, ∃ P : ℝ → ℕ, ins = [(ja, ta), (jb, tb)] ∧
    lerpDeterministic w sHi N0 A r asm S n.toNode μ ⟨[ta.dim, tb.dim], [ta.v0, tb.v0]⟩ od ∧
    ProductStep n μ U ins σ m p msz N0 ∧ (∀ N, ta.dim N = P N * msz N) ∧
    n.execT U = lerpExec (fun N ω i => w N i + U.val p N ω (i % msz N)) ∧ n.κΔ = lerpκΔ p (sHi ^ 2) N0

/-- `shortconv` at step t: `shortconvRandomTaps C` on the input `t`'s init values (layout `ix`: sequences × positions
    × `Ch N` channels), executed with the `(Ch N, K N)` taps row-major (`rows`) from the flat `W0` (`WeightM4` with
    `Cw`, `N0`), `K N ≤ C.CK`, `ProductStep` with the update added to `W0` entrywise, constants `shortconvκΔ`. -/
def shortconvStep (C : ShortconvConsts) (Cw N0 : ℝ) : StepPrecond Ω := fun A r asm S _ n μ U ins od =>
  ∃ j t σ m p, ∃ B T Ch K : ℝ →
      ℕ, ∃ ix : ∀ N, (Fin (B N) × Fin (T N)) × Fin (Ch N) ≃ Fin (t.dim N), ∃ W0,
    ins = [(j, t)] ∧ shortconvRandomTaps C A r asm S n.toNode μ ⟨[t.dim], [t.v0]⟩ od ∧
    ProductStep n μ U ins σ m p (fun N => Ch N * K N) N0 ∧ WeightM4 A r μ σ (fun N => Ch N * K N) W0 Cw N0 ∧
    (∀ N, (K N : ℝ) ≤ C.CK) ∧ n.exec = shortconvWindowExec K ix (rows W0 K) ∧
    n.execT U = shortconvWindowExec K ix (rows (fun N ω l => W0 N ω l + U.val p N ω l) K) ∧
    n.κΔ = shortconvκΔ C.CK p Cw N0

end TensorEngine.AbsInt.Pre
