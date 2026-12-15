/- Preconditions of the exact, restricted and zero-valued transfers at init: `expand` (the copies of
   `Ops.expandCopies`), `rope` (`Ops.ropeFreq` on each row), `keymask` (its visible scores, `Ops.reindex`), `zero`, a
   zero-initialised `linear`, a zero-initialised `bias` / `score_bias` (`Ops.biasAdd`) and `spatial_transform`
   (`Ops.reindex` of the input with a pad constant appended). The step preconditions (`Pre/StepShapeMore.lean`) reuse
   each one's executed op. -/
import TensorEngine.AbsInt.Pre.Linear
import TensorEngine.AbsInt.Pre.Shape
import TensorEngine.Ops.Rope
import TensorEngine.OpsReal

namespace TensorEngine.AbsInt.Pre

open Rules MeasureTheory ProbabilityTheory

variable {Ω : Type*} [MeasurableSpace Ω]

/-- The constants of an output that is exactly zero: upper constant 0, no lower one, every `N ≥ 1`. -/
def zeroκ : List Cert → ℝ × Option ℝ × ℝ := fun _ => (0, none, 0)

/-- The law of an output that is exactly zero: entry fourth moment 0. -/
def zeroLaw : List Cert → Law := fun _ => { m4 := some 0 }

/-- The law of `rope`: twice the input's effective entry fourth moment (a rotation of a pair at most doubles
    `a⁴ + b⁴`). -/
noncomputable def ropeLaw : List Cert → Law
  | [c] => { m4 := c.m4e.map (2 * ·) }
  | _ => {}

/-- The constants of a zero-initialised bias (grown exponent `g`): the input's, the lower one only when `g` is at most
    the input's exponent componentwise (the rule's max is then the input's). -/
def biasZeroκ (g : Exp) : List Cert → ℝ × Option ℝ × ℝ
  | [c] => (c.hi, if g.le c.exp then c.lo else none, c.N0)
  | _ => (0, none, 0)

/-- The constants of `keymask` with `d ≤ a od`: upper only, `a` times the input's. -/
def keymaskκ (a : ℝ) : List Cert → ℝ × Option ℝ × ℝ
  | [c] => (a * c.hi, none, c.N0)
  | _ => (0, none, 0)

/-- The law of `keymask` with `d ≤ a od`: the entry fourth moment times `a`, the Gaussian mixture entrywise. -/
def keymaskLaw (a : ℝ) : List Cert → Law
  | [c] => { m4 := c.law.m4.map (a * ·), gmix := c.law.gmix }
  | _ => {}

/-- The constants of `spatial_transform` with a pad fraction in `[πlo, πhi]` of value `c` (`ins`: the rule's
    `insertsConstant` flag): upper `hi + πhi c²`; lower `(1 − πhi) lo` when the rule's exponent is the input's (no
    constant inserted, or the input's exponent nonnegative componentwise), `πlo c²` when it is 0 (a constant inserted,
    the input's exponent nonpositive componentwise), else none. -/
def spatialκ (πlo πhi c : ℝ) (ins : Bool) : List Cert → ℝ × Option ℝ × ℝ
  | [c0] => (c0.hi + πhi * c ^ 2,
      if !ins || Exp.one.le c0.exp then c0.lo.map ((1 - πhi) * ·)
      else if c0.exp.le Exp.one then some (πlo * c ^ 2) else none, c0.N0)
  | _ => (0, none, 0)

/-- The law of `spatial_transform`: the input's effective entry fourth moment plus `πhi c⁴`. -/
noncomputable def spatialLaw (πhi c : ℝ) : List Cert → Law
  | [c0] => { m4 := c0.m4e.map (· + πhi * c ^ 4) }
  | _ => {}

/-- Expand: one input of size `d`, no pretrained part, output entry `i` is copy `(ix N i).2` of feature `(ix N i).1`
    in `Ops.expandCopies (K N)` (`ix` a bijection of the output onto feature × copy, `K N ≥ 1` copies: any layout of
    the copies, `torch.repeat_interleave` or a broadcast), constants `passκ`, law `passLaw`. -/
def expandRepeat : Precond Ω := fun _ _ _ _ n _ ins od =>
  ∃ d v, ∃ K : ℝ → ℕ, ∃ ix : ∀ N, Fin (od N) ≃ Fin (d N) × Fin (K N), ins.dims = [d] ∧
      ins.vals = [v] ∧
    pretrainedShape n.op.p = false ∧ (∀ N, 0 < K N) ∧
    n.exec = (fun N _ xs i => if h : i < od N then
      Ops.expandCopies (K N) (fun j : Fin (d N) => (xs.headD fun _ => 0) j) (ix N ⟨i, h⟩).1 (ix N ⟨i, h⟩).2
      else 0) ∧ n.κ = passκ ∧ n.law = passLaw

/-- RoPE: one input of the output's size, no pretrained part, its entries the `P N` rows of `h N + h N` features
    (`ix` a bijection onto row × feature), row `p` rotated by `Ops.ropeFreq (freq N) (scale N) (inverse N)` at its
    position `t N p` (`torch_ops.rope`: any frequencies, position scale and direction), constants `passκ`, law
    `ropeLaw`. -/
def ropeRows : Precond Ω := fun _ _ _ _ n _ ins od =>
  ∃ v, ∃ P h : ℝ → ℕ, ∃ ix : ∀ N, Fin (od N) ≃ Fin (P N) × Fin (h N + h N),
      ∃ (freq : ∀ N, Fin (h N) → ℝ) (scale : ℝ → ℝ) (inverse : ℝ → Bool)
        (t : ∀ N, Fin (P N) → ℕ),
    ins.dims = [od] ∧ ins.vals = [v] ∧ pretrainedShape n.op.p = false ∧
    n.exec = (fun N _ xs i => if hi : i < od N then
      Ops.ropeFreq (freq N) (scale N) (inverse N) (t N (ix N ⟨i, hi⟩).1)
        (fun f => (xs.headD fun _ => 0) ((ix N).symm ((ix N ⟨i, hi⟩).1, f))) (ix N ⟨i, hi⟩).2 else 0) ∧
    n.κ = passκ ∧ n.law = ropeLaw

/-- Keymask, as its visible scores: there is no keymask op on reals (the torch `keymask`, `primitives/keymask.py`,
    fills the masked scores with −∞, which no real tensor holds; the softmax after it reads only the visible
    ones), so the node's `exec` is the visible scores, `Ops.reindex` of the input by an injection `σ N` of the
    `od N` visible entries into the `d N` scores, a fixed set (the window and block modes; top-k, chosen by a
    selector draw, is not covered). One input, no pretrained part, the rule's restriction branch (no hidden
    self-contraction diagonal, `keymask.hidden_diagonal`), beyond `N ≥ 1` some entry visible and `d N ≤ a od N`;
    constants `keymaskκ a`, law `keymaskLaw a`. -/
def keymaskVisible (a : ℝ) : Precond Ω := fun _ _ _ _ n _ ins od =>
  ∃ d v, ∃ σ : ∀ N, Fin (od N) → Fin (d N), ins.dims = [d] ∧ ins.vals = [v] ∧
      pretrainedShape n.op.p = false ∧ n.op.op.hiddenDiagonal = none ∧
    (∀ N, Function.Injective (σ N)) ∧ (∀ N : ℝ, 1 ≤ N → 0 < od N ∧ (d N : ℝ) ≤ a * od N) ∧
    n.exec = (fun N _ xs i => if h : i < od N then
      Ops.reindex (σ N) (fun j : Fin (d N) => (xs.headD fun _ => 0) j) ⟨i, h⟩ else 0) ∧
    n.κ = keymaskκ a ∧ n.law = keymaskLaw a

/-- Zero: one input, `exec` the zero tensor (`torch_ops`' `new_zeros`), constants `zeroκ`, law `zeroLaw`. -/
def zeroTensor : Precond Ω := fun _ _ _ _ n _ ins _ =>
  ∃ d v, ins.dims = [d] ∧ ins.vals = [v] ∧ n.exec = (fun _ _ _ _ => 0) ∧ n.κ = zeroκ ∧ n.law = zeroLaw

/-- Zero-initialised linear: one input of size `d`, the parameter's random part absent (`σ` none: the rule's
    zero-init branch), `exec` is `Ops.linear` by `kf` with weights `W ≡ 0`, constants `zeroκ`, law `zeroLaw`. -/
def linearZero : Precond Ω := fun _ _ _ _ n _ ins od =>
  ∃ d v mu g, ∃ (kf : ℝ → ℝ) (W : ℝ → Ω → ℕ → ℕ → ℝ), ins.dims = [d] ∧ ins.vals = [v] ∧
    n.op.p = some ⟨none, mu, g⟩ ∧ n.exec = linearExec od d kf W ∧ (∀ N ω i l, W N ω i l = 0) ∧
        n.κ = zeroκ ∧
    n.law = zeroLaw

/-- Zero-initialised bias: one input of the output's size, the parameter's random part absent and its grown part of
    exponent `g` (the rule reads it), `exec` is `Ops.biasAdd` of the bias entries `B ≡ 0` (broadcast or indexed),
    constants `biasZeroκ g`, law `passLaw`. -/
def biasZero : Precond Ω := fun _ _ _ _ n _ ins od =>
  ∃ v mu g, ∃ B : ℝ → Ω → ℕ → ℝ, ins.dims = [od] ∧ ins.vals = [v] ∧
      n.op.p = some ⟨none, mu, some g⟩ ∧
    n.exec = (fun N ω xs j => Ops.biasAdd ((xs.headD fun _ => 0) j) (B N ω j)) ∧ (∀ N ω j, B N ω j = 0) ∧
    n.κ = biasZeroκ g ∧ n.law = passLaw

/-- Spatial transform (constant padding and nearest resizing, no cropping): one input of size `d`, no pretrained part,
    executed as `Ops.reindex` by `σ N` of the input with the pad constant `c` appended (`Ops.concat2`), every input
    entry read `K N` times; beyond `N ≥ 1` the output nonempty and the copies a fraction
    `K d / od ∈ [1 − πhi, 1 − πlo]` of it (the pad fraction in `[πlo, πhi]`, `0 ≤ πlo ≤ πhi < 1`);
    the rule's `insertsConstant` flag set only when `c ≠ 0` and `πlo > 0`, and unset only when `c = 0` or
    `πhi = 0`; the law a probability measure; constants `spatialκ πlo πhi c`, law `spatialLaw πhi c`. -/
def spatialPad (πlo πhi c : ℝ) : Precond Ω := fun _ _ _ _ n μ ins od =>
  ∃ d v, ∃ (σ : ∀ N, Fin (od N) → Fin (d N + 1)) (K : ℝ → ℕ), ins.dims = [d] ∧ ins.vals = [v] ∧
    pretrainedShape n.op.p = false ∧
    (∀ N (j : Fin (d N)), (Finset.univ.filter fun i => σ N i = Fin.castAdd 1 j).card = K N) ∧
    n.exec = (fun N _ xs i => if h : i < od N then
      Ops.reindex (σ N) (Ops.concat2 (fun t : Fin (d N) => (xs.headD fun _ => 0) t) fun _ : Fin 1 => c) ⟨i, h⟩
      else 0) ∧
    n.κ = spatialκ πlo πhi c n.op.op.insertsConstant ∧ n.law = spatialLaw πhi c ∧ IsProbabilityMeasure μ ∧
    0 ≤ πlo ∧ πlo ≤ πhi ∧ πhi < 1 ∧ (n.op.op.insertsConstant = true → c ≠ 0 ∧ 0 < πlo) ∧
    (n.op.op.insertsConstant = false → c = 0 ∨ πhi = 0) ∧
    ∀ N : ℝ, 1 ≤ N → 0 < od N ∧ (1 - πhi) * od N ≤ K N * d N ∧ (K N * d N : ℝ) ≤ (1 - πlo) * od N

end TensorEngine.AbsInt.Pre
