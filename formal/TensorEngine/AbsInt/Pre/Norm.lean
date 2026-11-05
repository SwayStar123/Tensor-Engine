/- Precondition of an RMS or unit-L2 norm at init: the executed `Ops.rmsnormGain` / `Ops.l2normGain` per position
   with a deterministic gain within explicit bounds of the rule's gain exponent, and the norm's eps at most the input's
   expected statistic given the kind's stated assumptions (`norm eps dominance`). -/
import TensorEngine.AbsInt.Node
import TensorEngine.OpsReal.Norm

namespace TensorEngine.AbsInt.Pre

open Rules MeasureTheory

variable {Ω : Type*} [MeasurableSpace Ω]

/-- A norm's declared constants: the gain's squared entries in `[gLo, gHi] N^(2γ)`, the normalised size `D` in
    `[cD, CD] N^size` (l2), beyond `N0`. -/
structure NormConsts where
  gLo : ℝ
  gHi : ℝ
  cD : ℝ
  CD : ℝ
  N0 : ℝ

/-- The norm of one position: `Ops.l2normGain` (`l2`) or `Ops.rmsnormGain`. -/
noncomputable def normOp (l2 : Bool) {D : ℕ} (eps : ℝ) (g x : Fin D → ℝ) : Fin D → ℝ :=
  if l2 then Ops.l2normGain eps g x else Ops.rmsnormGain eps g x

/-- The norm over positions (`torch_ops.norm`, kind "rms" or "l2", the gain along the normalised dims): entry
    `ix N (q, j)` of the output is entry `j` of `normOp` of position `q`'s `D N` entries of input 0, the same layout;
    zero past the output. -/
noncomputable def normExec {P D d : ℝ → ℕ} (l2 : Bool) (ix : ∀ N, Fin (P N) × Fin (D N) ≃ Fin (d N)) (eps : ℝ)
    (g : ℝ → ℕ → ℝ) : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ := fun N _ xs i =>
  if h : i < d N then
    normOp l2 eps (fun j => g N j) (fun j => (xs.headD fun _ => 0) (ix N (((ix N).symm ⟨i, h⟩).1, j)))
      ((ix N).symm ⟨i, h⟩).2
  else 0

/-- The constants of a norm: upper `gHi` (rms) or `gHi / cD` (l2); lower, from the input's lower constant `l` and
    effective entry fourth moment `M` (`Cert.m4e`), `gLo l² / (4 M)` (rms) or that over `CD` (l2); beyond the
    larger threshold. -/
noncomputable def normκ (C : NormConsts) (l2 : Bool) : List Cert → ℝ × Option ℝ × ℝ
  | [c] => (if l2 then C.gHi / C.cD else C.gHi,
      c.lo.bind fun l => c.m4e.map fun M => C.gLo * l ^ 2 / (4 * M) / (if l2 then C.CD else 1), max c.N0 C.N0)
  | _ => (0, none, 0)

/-- RMS (`l2 = false`) or unit-L2 norm at init: one input (size `d`, entries `v`) laid out as `P` positions of `D`
    normalised entries (`ix`), the output in its layout, no pretrained part, the gain exponent `γ` the rule reads (a
    gain parameter's σ, or `Exp.one` without one), `normExec` with `eps ≥ 0` and a deterministic gain `g`; given the
    node's stated assumptions, `eps ≤ E ms(x)` (rms) or `eps ≤ D E ms(x)` (l2: the expected sum of squares of a
    position) beyond `C.N0`; beyond `C.N0` the output is nonempty, the gain's squared entries within
    `[gLo, gHi] N^(2γ)` (`gLo > 0`) and, l2, `D` within `[cD, CD] N^(val o)` (`cD > 0`), `o` the norm's size;
    constants `normκ C l2`, no law fact. -/
def normEpsDominated (C : NormConsts) (l2 : Bool) : Precond Ω := fun A r asm _ n μ ins od =>
  ∃ (d : ℝ → ℕ) (v : ℝ → Ω → ℕ → ℝ) (γ o : Exp), ∃ P D : ℝ → ℕ, ∃ ix : ∀ N, Fin (P N) × Fin (D N) ≃ Fin (d N),
    ∃ (eps : ℝ) (g : ℝ → ℕ → ℝ), ins.dims = [d] ∧ ins.vals = [v] ∧ od = d ∧ pretrainedShape n.op.p = false ∧
    ((n.op.p = none ∧ γ = Exp.one) ∨ ∃ mu gr, n.op.p = some ⟨some γ, mu, gr⟩) ∧
    n.op.op.normKind = (if l2 then "l2" else "rms") ∧ n.op.op.over = some o ∧ n.exec = normExec l2 ix eps g ∧
    n.κ = normκ C l2 ∧ n.law = (fun _ => {}) ∧ IsProbabilityMeasure μ ∧ 0 ≤ eps ∧ 0 < C.gLo ∧
    (l2 = true → 0 < C.cD) ∧
    ((∀ s ∈ n.stated, asm s) → ∀ N : ℝ, 1 ≤ N → C.N0 ≤ N → eps ≤ (if l2 then (D N : ℝ) else 1) * ems μ d v N) ∧
    ∀ N : ℝ, 1 ≤ N → C.N0 ≤ N → 0 < d N ∧
      (∀ j < D N, C.gLo * N ^ (2 * Exp.val A r γ) ≤ g N j ^ 2 ∧ g N j ^ 2 ≤ C.gHi * N ^ (2 * Exp.val A r γ)) ∧
      (l2 = true → C.cD * N ^ Exp.val A r o ≤ D N ∧ (D N : ℝ) ≤ C.CD * N ^ Exp.val A r o)

end TensorEngine.AbsInt.Pre
