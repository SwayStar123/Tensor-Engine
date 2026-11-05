/- Step preconditions of expand, keymask, rope, spatial_transform, zero and two-part concat: the kind's init
   obligation (`KindSound kind pre`) and `pre` on the init values, the executed op's form, the same op at step t,
   and the change constants. -/
import TensorEngine.AbsInt.Pre.StepShape
import TensorEngine.AbsInt.Obligation
import TensorEngine.OpsReal

namespace TensorEngine.AbsInt.Pre

open Rules

variable {Ω : Type*} [MeasurableSpace Ω]

/-- `pre` with its kind's init obligation and the executed op's form `ex`. -/
def soundWith (kind : String) (pre ex : Precond Ω) : Precond Ω := fun A r asm S n μ ins od =>
  KindSound kind pre ∧ pre A r asm S n μ ins od ∧ ex A r asm S n μ ins od

/-- The inputs' changes have measurable entries. -/
def ChangeMeas (ins : List (ℕ × Tensor Ω)) : Prop :=
  ∀ x ∈ ins, ∀ N, Measurable fun ω (j : Fin (x.2.dim N)) => x.2.vt N ω j - x.2.v0 N ω j

/-- `Ops.expandCopies` by `K N ≥ 1` copies, flattened as `torch.repeat_interleave` lays it out (output entry
    `K j + c` is input entry `j`). -/
def expandExec : Precond Ω := fun _ _ _ _ n _ ins od => ∃ (d K : ℝ → ℕ), ins.dims = [d] ∧ (∀ N, 0 < K N) ∧
  od = (fun N => d N * K N) ∧ n.exec = fun N _ xs i => if h : i < d N * K N then
    Ops.expandCopies (K N) (fun j : Fin (d N) => (xs.headD fun _ => 0) j) (finProdFinEquiv.symm ⟨i, h⟩).1
      (finProdFinEquiv.symm ⟨i, h⟩).2 else 0

/-- Expand at step t: constants `passκΔ`. -/
def expandStep (pre : Precond Ω) : StepPrecond Ω := stepOf (soundWith "expand" pre expandExec) passκΔ

/-- A key mask's visible scores, the visible set the same at init and at step t: `Ops.reindex` by an injection `ι N`
    of the `od N` visible entries into the `d N` scores, beyond `N ≥ 1` some visible and `d N ≤ a od N`. The masked
    entries (−inf, which no real entry holds) are not part of the real tensor: the softmax after the mask reads only
    the visible ones. -/
def keymaskExec (a : ℝ) : Precond Ω := fun _ _ _ _ n _ ins od => ∃ d, ins.dims = [d] ∧
  ∃ ι : ∀ N, Fin (od N) → Fin (d N), (∀ N, Function.Injective (ι N)) ∧
    (∀ N : ℝ, 1 ≤ N → 0 < od N ∧ (d N : ℝ) ≤ a * od N) ∧
    n.exec = fun N _ xs i => if h : i < od N then
      Ops.reindex (ι N) (fun t : Fin (d N) => (xs.headD fun _ => 0) t) ⟨i, h⟩ else 0

/-- The change constants of `keymask`: upper only, `a` times the input's. -/
def keymaskκΔ (a : ℝ) : UpdateDecl → List StepCert → Option (ℝ × Option ℝ × ℝ)
  | _, [c] => some (a * c.2.hi, none, c.2.N0)
  | _, _ => none

/-- Keymask at step t: `keymaskExec a`, constants `keymaskκΔ a`, the change's entries measurable. -/
def keymaskStep (pre : Precond Ω) (a : ℝ) : StepPrecond Ω := fun A r asm S d n μ U ins od =>
  stepOf (soundWith "keymask" pre (keymaskExec a)) (keymaskκΔ a) A r asm S d n μ U ins od ∧ ChangeMeas ins

/-- `Ops.rope` of `P N` blocks of `h N + h N` features, block `p` at position `pos N p` (any base). -/
def ropeExec : Precond Ω := fun _ _ _ _ n _ ins od => ∃ (P h : ℝ → ℕ) (pos : ℝ → ℕ → ℕ) (base : ℝ),
  ins.dims = [fun N => P N * (h N + h N)] ∧ od = (fun N => P N * (h N + h N)) ∧
    n.exec = fun N _ xs i => if hi : i < P N * (h N + h N) then
      Ops.rope base (pos N (finProdFinEquiv.symm ⟨i, hi⟩).1) (h N)
        (fun c => (xs.headD fun _ => 0) (finProdFinEquiv ((finProdFinEquiv.symm ⟨i, hi⟩).1, c)))
        (finProdFinEquiv.symm ⟨i, hi⟩).2 else 0

/-- The change constants of `rope` at the input's order `k`: `2^(k/2 − 1)` (upper) and `2^(1 − k/2)` (lower) times
    the input's. -/
noncomputable def ropeκΔ : UpdateDecl → List StepCert → Option (ℝ × Option ℝ × ℝ)
  | _, [c] => some ((2 : ℝ) ^ ((c.2.order : ℝ) / 2 - 1) * c.2.hi,
    c.2.lo.map ((2 : ℝ) ^ (1 - (c.2.order : ℝ) / 2) * ·), c.2.N0)
  | _, _ => none

/-- Rope at step t: `ropeExec`, constants `ropeκΔ`, order at least 2, the change's entries measurable. -/
def ropeStep (pre : Precond Ω) : StepPrecond Ω := fun A r asm S d n μ U ins od =>
  stepOf (soundWith "rope" pre ropeExec) ropeκΔ A r asm S d n μ U ins od ∧ 2 ≤ n.order ∧ ChangeMeas ins

/-- Constant padding and nearest resizing (no crop): `Ops.reindex` by `σ N` of the input with the pad constant
    `cst N` appended (`Ops.concat2`), every input entry copied `K N` times, beyond `N ≥ 1` the output nonempty and
    the copies a fraction at least `ρ > 0` of it. -/
def spatialExec (ρ : ℝ) : Precond Ω := fun _ _ _ _ n _ ins od => ∃ d, ins.dims = [d] ∧
  ∃ (cst : ℝ → ℝ) (σ : ∀ N, Fin (od N) → Fin (d N + 1)) (K : ℝ → ℕ),
    (∀ N (j : Fin (d N)), (Finset.univ.filter fun i => σ N i = Fin.castAdd 1 j).card = K N) ∧ 0 < ρ ∧
    (∀ N : ℝ, 1 ≤ N → 0 < od N ∧ ρ * od N ≤ K N * d N) ∧
    n.exec = fun N _ xs i => if h : i < od N then
      Ops.reindex (σ N) (Ops.concat2 (fun t : Fin (d N) => (xs.headD fun _ => 0) t) fun _ : Fin 1 => cst N) ⟨i, h⟩
    else 0

/-- The change constants of `spatial_transform`: the input's upper, `ρ` times its lower. -/
def spatialκΔ (ρ : ℝ) : UpdateDecl → List StepCert → Option (ℝ × Option ℝ × ℝ)
  | _, [c] => some (c.2.hi, c.2.lo.map (ρ * ·), c.2.N0)
  | _, _ => none

/-- Spatial transform at step t: `spatialExec ρ`, constants `spatialκΔ ρ`. -/
def spatialStep (pre : Precond Ω) (ρ : ℝ) : StepPrecond Ω :=
  stepOf (soundWith "spatial_transform" pre (spatialExec ρ)) (spatialκΔ ρ)

/-- The zero tensor. -/
def zeroExec : Precond Ω := fun _ _ _ _ n _ _ _ => n.exec = fun _ _ _ _ => 0

/-- The change constants of `zero`: none needed (no channel), upper `0`. -/
def zeroκΔ : UpdateDecl → List StepCert → Option (ℝ × Option ℝ × ℝ) := fun _ _ => some (0, none, 0)

/-- Zero at step t: `zeroExec`, constants `zeroκΔ`. -/
def zeroStep (pre : Precond Ω) : StepPrecond Ω := stepOf (soundWith "zero" pre zeroExec) zeroκΔ

/-- `Ops.concat2` of two inputs. -/
def concatExec : Precond Ω := fun _ _ _ _ n _ ins od => ∃ ma mb : ℝ → ℕ, ins.dims = [ma, mb] ∧
  od = (fun N => ma N + mb N) ∧ n.exec = fun N _ xs i => if h : i < ma N + mb N then
    Ops.concat2 (fun j : Fin (ma N) => xs.getD 0 0 j) (fun j : Fin (mb N) => xs.getD 1 0 j) ⟨i, h⟩ else 0

/-- Two-part concat's size constants: beyond `N0`, the parts' sizes within `[ca, Ca] N^sa` and `[cb, Cb] N^sb`, their
    total within `[ct, Ct] N^t`, at the rule's sizes `sa`, `sb` and `t = max sa sb`. -/
structure ConcatConsts where
  ca : ℝ
  Ca : ℝ
  cb : ℝ
  Cb : ℝ
  ct : ℝ
  Ct : ℝ
  N0 : ℝ

/-- The change constants of two-part concat: upper `(Ca hi_a⁺ + Cb hi_b⁺) / ct`; lower `ca lo_a / Ct` when only part
    `a` changes (`cb lo_b / Ct` when only `b`), none when both do; beyond the inputs' and the sizes' thresholds. -/
noncomputable def concatκΔ (C : ConcatConsts) : UpdateDecl → List StepCert → Option (ℝ × Option ℝ × ℝ)
  | _, [a, b] => some ((C.Ca * max a.2.hi 0 + C.Cb * max b.2.hi 0) / C.ct,
    if !b.2.changed then a.2.lo.map (C.ca / C.Ct * ·) else if !a.2.changed then b.2.lo.map (C.cb / C.Ct * ·)
    else none, max (max a.2.N0 b.2.N0) C.N0)
  | _, _ => none

/-- Two-part concat at step t: inputs `a`, `b` at the rule's sizes `[sa, sb]` with `t = max sa sb` one of them, the
    init part (`pre`, `concatExec`), the size bounds `C` (`0 < ca, cb, ct`), for each part order 2 or its size `t`
    along the ray, the same op at step t, constants `concatκΔ C`. -/
def concatStep (pre : Precond Ω) (C : ConcatConsts) : StepPrecond Ω := fun A r asm S _ n μ U ins od =>
  ∃ ja ta jb tb sa sb, ins = [(ja, ta), (jb, tb)] ∧
    soundWith "concat" pre concatExec A r asm S n.toNode μ ⟨[ta.dim, tb.dim], [ta.v0, tb.v0]⟩ od ∧
    n.op.op.inputSizes = [sa, sb] ∧ (sa.max sb = sa ∨ sa.max sb = sb) ∧
    (n.order = 2 ∨ Exp.val A r sa = Exp.val A r (sa.max sb)) ∧
    (n.order = 2 ∨ Exp.val A r sb = Exp.val A r (sa.max sb)) ∧ 0 < C.ca ∧ 0 < C.cb ∧ 0 < C.ct ∧
    (∀ N : ℝ, 1 ≤ N → C.N0 ≤ N →
      C.ca * N ^ Exp.val A r sa ≤ ta.dim N ∧ (ta.dim N : ℝ) ≤ C.Ca * N ^ Exp.val A r sa ∧
      C.cb * N ^ Exp.val A r sb ≤ tb.dim N ∧ (tb.dim N : ℝ) ≤ C.Cb * N ^ Exp.val A r sb ∧
      C.ct * N ^ Exp.val A r (sa.max sb) ≤ ta.dim N + tb.dim N ∧
      (ta.dim N + tb.dim N : ℝ) ≤ C.Ct * N ^ Exp.val A r (sa.max sb)) ∧
    n.execT U = n.exec ∧ n.κΔ = concatκΔ C ∧ n.needs = n.order ∧ 0 < n.order

end TensorEngine.AbsInt.Pre
