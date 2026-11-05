/- Precondition of `position_reduce` at init: the executed sum over the K reduced positions of each output entry
   (`Ops.sumFin`, scaled by `Ops.scaleBy`: `torch`'s sum or mean), the positions pairwise orthogonal in L² given the
   kind's stated assumptions (`Node.stated`), the count and the multiplier's square within explicit bounds. -/
import TensorEngine.AbsInt.Node
import TensorEngine.Ops.Elementwise

namespace TensorEngine.AbsInt.Pre

open Rules MeasureTheory

variable {Ω : Type*} [MeasurableSpace Ω]

/-- A reduction's declared constants: `cK N^s ≤ K ≤ CK N^s`, `kLo N^(2k) ≤ kf² ≤ kHi N^(2k)`, beyond `N0`. -/
structure ReduceConsts where
  cK : ℝ
  CK : ℝ
  kLo : ℝ
  kHi : ℝ
  N0 : ℝ

/-- The constants of a reduction: the input's times the products of the upper (lower) constants, beyond the larger
    threshold. -/
def reduceκ (C : ReduceConsts) : List Cert → ℝ × Option ℝ × ℝ
  | [c] => (C.kHi * C.CK * c.hi, c.lo.map (C.kLo * C.cK * ·), max c.N0 C.N0)
  | _ => (0, none, 0)

/-- `kf N` times the sum over the `K N` positions of output entry `i` of input 0, entry `(p, i)` at `ix N (p, i)`
    (zero past the output). -/
noncomputable def reduceExec (K od d : ℝ → ℕ) (ix : ∀ N, Fin (K N) × Fin (od N) ≃ Fin (d N)) (kf : ℝ → ℝ) :
    ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ := fun N _ xs i =>
  if h : i < od N then Ops.scaleBy (Ops.sumFin (K N) fun p => (xs.headD fun _ => 0) (ix N (p, ⟨i, h⟩))) (kf N)
  else 0

/-- Position reduce at init on the ray `(A, r)`: the node reads one tensor (size `d`, entries `v`, in L²), has no
    pretrained part, reduces `size = s` positions with multiplier exponent `k`, and runs `reduceExec` over a bijection
    `ix` of (position, output entry) onto the input's entries; given the node's stated assumptions, the positions of
    each output entry are pairwise orthogonal in L² at every `N ≥ 1`; beyond `C.N0` the count `K` is within
    `[cK, CK] N^(val s)` and `kf²` within `[kLo, kHi] N^(2 val k)` (lower constants positive). Constants `reduceκ C`, no law fact, deterministic. -/
def positionReduceOrthogonal (C : ReduceConsts) : Precond Ω := fun A r asm _ n μ ins od =>
  ∃ d v K ix kf s k, ins.dims = [d] ∧ ins.vals = [v] ∧ pretrainedShape n.op.p = false ∧ n.op.op.size = some s ∧
    n.op.ctx.factor = some k ∧ n.exec = reduceExec K od d ix kf ∧ n.κ = reduceκ C ∧ n.law = (fun _ => {}) ∧ n.src = some [] ∧ 0 < C.cK ∧ 0 < C.kLo ∧
    (∀ N : ℝ, 1 ≤ N → ∀ j : Fin (d N), MemLp (fun ω => v N ω j) 2 μ) ∧
    ((∀ s ∈ n.stated, asm s) → ∀ N : ℝ, 1 ≤ N → ∀ (i : Fin (od N)) (p q : Fin (K N)), p ≠ q →
      ∫ ω, v N ω (ix N (p, i)) * v N ω (ix N (q, i)) ∂μ = 0) ∧
    ∀ N : ℝ, 1 ≤ N → C.N0 ≤ N →
      C.cK * N ^ Exp.val A r s ≤ K N ∧ (K N : ℝ) ≤ C.CK * N ^ Exp.val A r s ∧
      C.kLo * N ^ (2 * Exp.val A r k) ≤ kf N ^ 2 ∧ kf N ^ 2 ≤ C.kHi * N ^ (2 * Exp.val A r k)

end TensorEngine.AbsInt.Pre
