/- Preconditions at init of the sums with orthogonal parts (`add` of independent inputs one of them centred, `offset`
   of a centred input by a fixed table, `bias` / `score_bias` with the node's own fresh mean-zero draw) and of `gain`
   by a deterministic gain, with the constant map of a sum of terms (`termsκ`). -/
import TensorEngine.AbsInt.Pre.Add
import TensorEngine.AbsInt.Pre.Shape

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory

variable {Ω : Type*} [MeasurableSpace Ω]

/-- A term of a transfer: its exponent, upper and lower constants. -/
abbrev Term := Exp × ℝ × Option ℝ

/-- A certificate's term. -/
def Cert.term (c : Cert) : Term := (c.exp, c.hi, c.lo)

/-- The terms whose exponent is componentwise at least every term's. -/
def termsDom (ts : List Term) : List Term := ts.filter fun t => (ts.map (·.1)).all fun e => e.le t.1

/-- The lower constant of a sum of terms: the sum of the dominant terms' lower constants, `none` if none has one. -/
noncomputable def termsLo (ts : List Term) : Option ℝ :=
  if (termsDom ts).any (·.2.2.isSome) then some ((termsDom ts).map (·.2.2.getD 0)).sum else none

/-- The constants of a sum of terms: the sum of the upper constants, `termsLo`, the threshold `N0`. -/
noncomputable def termsκ (ts : List Term) (N0 : ℝ) : ℝ × Option ℝ × ℝ := ((ts.map (·.2.1)).sum, termsLo ts, N0)

/-- Two certificates certify orthogonal tensors: tracked disjoint sources (independent under `Sources`) and one of
    them a Gaussian mixture (centred entries). -/
def Cert.orth (ca cb : Cert) : Bool :=
  match ca.deps, cb.deps with
  | some Da, some Db => Da.all (fun l => !Db.contains l) && (ca.law.gmix.isSome || cb.law.gmix.isSome)
  | _, _ => false

/-- `add`'s constants for orthogonal inputs (`Cert.orth`): `termsκ` of the inputs' terms (E ms(a + b) = E ms(a) +
    E ms(b)); otherwise `addκ`. -/
noncomputable def addOrthκ (A : Finset String) (r : String → ℝ) : List Cert → ℝ × Option ℝ × ℝ
  | [ca, cb] => if ca.orth cb then termsκ [ca.term, cb.term] (max ca.N0 cb.N0) else addκ A r [ca, cb]
  | _ => (0, none, 0)

/-- `add` of two inputs of the output's size, `add`'s law, independent sources, a probability law. -/
def Pre.addOrthogonal : Precond Ω := fun A r _ S n μ ins od => ∃ va vb, ins.dims = [od, od] ∧
  ins.vals = [va, vb] ∧ n.exec = addExec ∧ n.κ = addOrthκ A r ∧ n.law = addLaw ∧ pretrainedShape n.op.p = false ∧
  Sources S μ ∧ IsProbabilityMeasure μ

/-- The executed `offset`: entrywise `Ops.offsetBy` of input 0 by the fixed table `c`. -/
def offsetExec (c : ℝ → ℕ → ℝ) : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ := fun N _ xs j =>
  Ops.offsetBy ((xs.headD fun _ => 0) j) (c N j)

/-- A fixed table's certificate: exponent 0, its mean square within `[cLo, cHi]` beyond `N0`, a function of no draw. -/
def tableCert (cLo cHi N0 : ℝ) : Cert := ⟨Exp.one, cHi, some cLo, N0, [], {}, some []⟩

/-- `offset`'s constants: for a Gaussian-mixture input (centred), `termsκ` of the input's and the table's terms
    (E ms(x + c) = E ms(x) + ms(c)); otherwise `addκ` of the input and the table. -/
noncomputable def offsetκ (A : Finset String) (r : String → ℝ) (cLo cHi N0 : ℝ) : List Cert → ℝ × Option ℝ × ℝ
  | [c] => if c.law.gmix.isSome then termsκ [c.term, (tableCert cLo cHi N0).term] (max c.N0 N0)
    else addκ A r [c, tableCert cLo cHi N0]
  | _ => (0, none, 0)

/-- `offset` by a fixed table `c` whose mean square lies within `[cLo, cHi]` beyond `N0` (`0 < cLo`), the input's
    size, no law claimed, a probability law. -/
def Pre.offsetCentered (c : ℝ → ℕ → ℝ) (cLo cHi N0 : ℝ) : Precond Ω := fun A r _ _ n μ ins od => ∃ v,
  ins.dims = [od] ∧ ins.vals = [v] ∧ n.exec = offsetExec c ∧ n.κ = offsetκ A r cLo cHi N0 ∧ n.law = (fun _ => {}) ∧
  pretrainedShape n.op.p = false ∧ IsProbabilityMeasure μ ∧ 0 < cLo ∧
  ∀ N : ℝ, 1 ≤ N → N0 ≤ N → cLo ≤ ms (od N) (c N) ∧ ms (od N) (c N) ≤ cHi

/-- A draw's declared second moment: within `[sLo, sHi] N^(2σ)` beyond `N0`. -/
structure DrawConsts where
  sLo : ℝ
  sHi : ℝ
  N0 : ℝ

/-- A mean-zero draw of source `p`: at every `N ≥ 1` its first `d N` entries are a function of `p`'s draw, each in L²
    of mean zero. -/
def MeanZeroDraw (S : String → ℝ → MeasurableSpace Ω) (μ : Measure Ω) (p : String) (d : ℝ → ℕ)
    (B : ℝ → Ω → ℕ → ℝ) : Prop :=
  ∀ N : ℝ, 1 ≤ N → Measurable[S p N] (fun ω (j : Fin (d N)) => B N ω j) ∧
    ∀ j < d N, MemLp (fun ω => B N ω j) 2 μ ∧ ∫ ω, B N ω j ∂μ = 0

/-- The executed `bias` (and `score_bias`): entrywise `Ops.biasAdd` of input 0 and the drawn entries `B` (the bias
    vector broadcast, or the score table's entry at each index, as executed). -/
def biasExec (B : ℝ → Ω → ℕ → ℝ) : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ := fun N ω xs j =>
  Ops.biasAdd ((xs.headD fun _ => 0) j) (B N ω j)

/-- `bias`'s constants for a draw of exponent `σ`: `termsκ` of the input's and the draw's terms. -/
noncomputable def biasκ (C : DrawConsts) (σ : Exp) : List Cert → ℝ × Option ℝ × ℝ
  | [c] => termsκ [c.term, (σ, C.sHi, some C.sLo)] (max c.N0 C.N0)
  | _ => (0, none, 0)

/-- `bias` by the node's own draw `B` of its parameter `p` (random part σ): a mean-zero draw of `p`
    (`MeanZeroDraw`), `E ms(B)` within `[sLo, sHi] N^(2σ)` beyond `C.N0`, independent sources, the input's size, no
    law claimed. -/
def Pre.biasRandom (C : DrawConsts) : Precond Ω := fun A r _ S n μ ins od =>
  ∃ v σ mu g p B, ins.dims = [od] ∧ ins.vals = [v] ∧ n.op.p = some ⟨some σ, mu, g⟩ ∧ n.op.op.paramName = some p ∧
    pretrainedShape n.op.p = false ∧ n.exec = biasExec B ∧ n.κ = biasκ C σ ∧ n.law = (fun _ => {}) ∧ Sources S μ ∧
    IsProbabilityMeasure μ ∧ 0 < C.sLo ∧ MeanZeroDraw S μ p od B ∧
    ∀ N : ℝ, 1 ≤ N → C.N0 ≤ N → C.sLo * N ^ (2 * val A r σ) ≤ ∫ ω, ms (od N) (B N ω) ∂μ ∧
      ∫ ω, ms (od N) (B N ω) ∂μ ≤ C.sHi * N ^ (2 * val A r σ)

/-- The executed `gain`: entrywise `Ops.gainMul` of input 0 by the deterministic gain `w`. -/
def gainExec (w : ℝ → ℕ → ℝ) : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ := fun N _ xs j =>
  Ops.gainMul ((xs.headD fun _ => 0) j) (w N j)

/-- `gain` by a deterministic gain `w` whose squared entries lie within `[cLo, cHi] N^(2σ)` beyond `N0` (`0 < cLo`, the
    output nonempty there), σ the parameter's scale, the input's size; `scale`'s constants and law (`Pre.scaleκ`,
    `Pre.scaleLaw`). -/
def Pre.gainBounded (w : ℝ → ℕ → ℝ) (cHi cLo N0 : ℝ) : Precond Ω := fun A r _ _ n _ ins od =>
  ∃ v σ mu g, ins.dims = [od] ∧ ins.vals = [v] ∧ n.op.p = some ⟨some σ, mu, g⟩ ∧ pretrainedShape n.op.p = false ∧
    n.exec = gainExec w ∧ n.κ = Pre.scaleκ cHi cLo N0 ∧ n.law = Pre.scaleLaw cHi ∧ 0 < cLo ∧
    ∀ N : ℝ, 1 ≤ N → N0 ≤ N → 0 < od N ∧ ∀ j < od N,
      w N j ^ 2 ≤ cHi * N ^ (2 * val A r σ) ∧ cLo * N ^ (2 * val A r σ) ≤ w N j ^ 2

end TensorEngine.AbsInt
