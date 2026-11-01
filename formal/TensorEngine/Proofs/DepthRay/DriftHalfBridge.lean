/- `DriftHalf`'s linear stack is the executed residual network (`Programs.ResNet`, `Ops.residualAdd` / `Ops.linear`)
   with identity activation (dact ≡ 1) and the linear loss ℓ(f) = -f (ℓ' ≡ -1), blocks B_l = W_l / √n:
   `netX_eq_xs`: the executed stream is `xs`; `gb_eq_netDk`: `gb` is n⁻¹ times the executed backward signal;
   `dxs_hasDerivAt`: `dxs` is the derivative at t = 0 of the executed stream after one executed SGD step
   (`ResNet.netStep`) at rates (tη, tηE/n); `prefix_tangent_executed` restates `prefix_tangent` on that derivative. -/
import Mathlib.Analysis.Calculus.Deriv.Prod
import TensorEngine.OpsReal
import TensorEngine.Proofs.ResidualLimit.Net
import TensorEngine.Proofs.DepthRay.DriftHalf

open Finset Matrix MeasureTheory ProbabilityTheory TensorEngine.DepthRay.DriftHalf

noncomputable section

namespace TensorEngine.DepthRay.DriftHalf

open TensorEngine.Programs TensorEngine.Rules.Trained.Witness

variable {n : ℕ} (L : ℕ) (c η ηE ηv : ℝ) (W : ℕ → Fin n → Fin n → ℝ) (e v : Fin n → ℝ)

/-- The blocks B_l = W_l / √n of the executed network (`Ops.linear` (1/√n) W_l). -/
def Bof (l : ℕ) : Matrix (Fin n) (Fin n) ℝ := (Real.sqrt n)⁻¹ • Matrix.of (W l)

/-- The executed weights after one SGD step at rates (tη on every block, tηE/n on the embedding): `ResNet.netStep`
    with the identity activation and the linear loss. -/
def stepAt (t : ℝ) : (Fin n → ℝ) × (ℕ → Fin n → Fin n → ℝ) × (Fin n → ℝ) :=
  ResNet.netStep id (fun _ => 1) (fun _ => -1) c L (t * ηE / n) (t * η) ηv (e, W, v)

lemma mulVec_Bof (l : ℕ) (x : Fin n → ℝ) (i : Fin n) :
    (Bof W l *ᵥ x) i = (∑ j, W l i j * x j) * (1 / Real.sqrt n) := by
  simp only [Bof, mulVec, dotProduct, Matrix.smul_apply, Matrix.of_apply, smul_eq_mul, Finset.sum_mul]
  exact Finset.sum_congr rfl fun j _ => by ring

lemma blockMap_id (l : ℕ) (x : Fin n → ℝ) (i : Fin n) :
    ResNet.blockMap id c (W l) x i = x i + c * ((∑ j, W l i j * x j) * (1 / Real.sqrt n)) := by
  simp [ResNet.blockMap, Ops.residualAdd, Ops.linear_apply]

/-- (1) The executed stream is `xs`. -/
theorem netX_eq_xs : ∀ l, ResNet.netX id c W e l = xs c e (Bof W) l
  | 0 => rfl
  | l + 1 => by
    funext i
    rw [ResNet.netX, blockMap_id, netX_eq_xs l, xs, Pi.add_apply, Pi.smul_apply, mulVec_Bof, smul_eq_mul]

/-- (2) `gb` at stream L - k is n⁻¹ times the executed backward signal δ_(L-k) (dact ≡ 1, ℓ' ≡ -1). -/
theorem gb_eq_netDk : ∀ k ≤ L, gb L c (Bof W) v (L - k) =
    (n : ℝ)⁻¹ • ResNet.netDk id (fun _ => 1) (fun _ => -1) c L W e v k
  | 0, _ => by
    rw [Nat.sub_zero, gb_ge L c _ _ le_rfl]
    funext i
    simp [ResNet.netDk]
  | k + 1, hk => by
    have hj : L - (k + 1) < L := by omega
    rw [gb]
    simp only [hj, ↓reduceIte]
    rw [show L - (k + 1) + 1 = L - k by omega, gb_eq_netDk k (by omega)]
    funext i
    simp only [ResNet.netDk, Pi.add_apply, Pi.smul_apply, smul_eq_mul, mulVec, dotProduct, transpose_apply, Bof,
      Matrix.smul_apply, Matrix.of_apply, Ops.linearT_apply, Finset.mul_sum, Finset.sum_mul]
    rw [mul_add, Finset.mul_sum]
    congr 1
    exact Finset.sum_congr rfl fun j _ => by ring

variable {W e v}

lemma stepAt_emb (hn : n ≠ 0) (t : ℝ) (i : Fin n) :
    (stepAt L c η ηE ηv W e v t).1 i = e i - t * ηE * gb L c (Bof W) v 0 i := by
  have hg := congrFun (gb_eq_netDk L c W e v L le_rfl) i
  rw [Nat.sub_self] at hg
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hn
  simp only [stepAt, ResNet.netStep, ResNet.gradU, Pi.smul_apply, smul_eq_mul] at hg ⊢
  rw [hg]
  field_simp

lemma stepAt_blk (hn : n ≠ 0) (t : ℝ) {l : ℕ} (hl : l < L) (i j : Fin n) :
    (stepAt L c η ηE ηv W e v t).2.1 l i j =
      W l i j - t * (η * c * Real.sqrt n * gb L c (Bof W) v (l + 1) i * xs c e (Bof W) l j) := by
  have hg := congrFun (gb_eq_netDk L c W e v (L - (l + 1)) (by omega)) i
  rw [show L - (L - (l + 1)) = l + 1 by omega, Pi.smul_apply, smul_eq_mul] at hg
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hn
  have hs : Real.sqrt n ≠ 0 := (Real.sqrt_pos.2 (by positivity)).ne'
  have hsq : Real.sqrt n * Real.sqrt n = n := Real.mul_self_sqrt (Nat.cast_nonneg n)
  simp only [stepAt, ResNet.netStep, ResNet.gradW, id]
  rw [← netX_eq_xs, hg]
  field_simp
  linear_combination ((t * η * c * ResNet.netDk id (fun _ => 1) (fun _ => -1) c L W e v (L - (l + 1)) i *
    ResNet.netX id c W e l j)) * hsq

lemma stepAt_zero : (stepAt L c η ηE ηv W e v 0).1 = e ∧ (stepAt L c η ηE ηv W e v 0).2.1 = W := by
  simp [stepAt, ResNet.netStep]

/-- (3) `dxs` is the derivative at t = 0 of the executed stream after one executed SGD step at rates
    (tη on every block, tηE/n on the embedding). -/
theorem dxs_hasDerivAt (hn : n ≠ 0) : ∀ l ≤ L,
    HasDerivAt (fun t => ResNet.netX id c (stepAt L c η ηE ηv W e v t).2.1 (stepAt L c η ηE ηv W e v t).1 l)
      (dxs L c η ηE e (Bof W) v l) 0
  | 0, _ => by
    refine hasDerivAt_pi.2 fun i => ?_
    simp only [ResNet.netX, stepAt_emb L c η ηE ηv hn, mul_assoc]
    simpa [dxs] using ((hasDerivAt_id (0 : ℝ)).mul_const (ηE * gb L c (Bof W) v 0 i)).const_sub (e i)
  | l + 1, hl => by
    have hl' : l < L := by omega
    have ih := dxs_hasDerivAt hn l (by omega)
    refine hasDerivAt_pi.2 fun i => ?_
    have hW : ∀ j, HasDerivAt (fun t => (stepAt L c η ηE ηv W e v t).2.1 l i j)
        (-(η * c * Real.sqrt n * gb L c (Bof W) v (l + 1) i * xs c e (Bof W) l j)) 0 := fun j => by
      have : (fun t => (stepAt L c η ηE ηv W e v t).2.1 l i j) = fun t : ℝ =>
          W l i j - t * (η * c * Real.sqrt n * gb L c (Bof W) v (l + 1) i * xs c e (Bof W) l j) :=
        funext fun t => stepAt_blk L c η ηE ηv hn t hl' i j
      rw [this]
      simpa using ((hasDerivAt_id (0 : ℝ)).mul_const
        (η * c * Real.sqrt n * gb L c (Bof W) v (l + 1) i * xs c e (Bof W) l j)).const_sub (W l i j)
    have hsum := HasDerivAt.fun_sum (u := univ) fun j _ => (hW j).fun_mul (hasDerivAt_pi.1 ih j)
    have hd := (hasDerivAt_pi.1 ih i).add ((hsum.mul_const (1 / Real.sqrt n)).const_mul c)
    have hf : (fun t => ResNet.netX id c (stepAt L c η ηE ηv W e v t).2.1 (stepAt L c η ηE ηv W e v t).1 (l + 1) i)
        = (fun t => ResNet.netX id c (stepAt L c η ηE ηv W e v t).2.1 (stepAt L c η ηE ηv W e v t).1 l i) +
          fun y => c * ((∑ j, (stepAt L c η ηE ηv W e v y).2.1 l i j *
            ResNet.netX id c (stepAt L c η ηE ηv W e v y).2.1 (stepAt L c η ηE ηv W e v y).1 l j) *
              (1 / Real.sqrt n)) := by
      funext t
      rw [ResNet.netX, blockMap_id]
      rfl
    rw [hf]
    refine hd.congr_deriv ?_
    simp only [(stepAt_zero L c η ηE ηv).1, (stepAt_zero L c η ηE ηv).2, netX_eq_xs, dxs, Pi.add_apply, Pi.sub_apply,
      Pi.smul_apply, smul_eq_mul, mulVec_Bof]
    have hS : ∑ x, (-(η * c * Real.sqrt n * gb L c (Bof W) v (l + 1) i * xs c e (Bof W) l x) * xs c e (Bof W) l x +
        W l i x * dxs L c η ηE e (Bof W) v l x) = -(η * c * Real.sqrt n * gb L c (Bof W) v (l + 1) i) *
          (xs c e (Bof W) l ⬝ᵥ xs c e (Bof W) l) + ∑ j, W l i j * dxs L c η ηE e (Bof W) v l j := by
      simp only [dotProduct, Finset.mul_sum, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun x _ => by ring
    rw [hS]
    field_simp
    ring

variable (e)

/-- The Gaussian network's block weights Z_m (iid N(0, 1), zero for m ≥ L) as the executed network's `W`. -/
def Zof (ω : Idx n L → ℝ) (m : ℕ) : Fin n → Fin n → ℝ :=
  fun i j => if h : m < L then ω (.inl (⟨m, h⟩, i, j)) else 0

lemma Wt_eq_Bof (ω : Idx n L → ℝ) : Wt L ω = Bof (Zof L ω) := by
  funext m i j
  by_cases h : m < L <;> simp [Wt, Bof, Zof, h, div_eq_inv_mul]

/-- The first-order change of the executed stream x_l under one executed SGD step (derivative at t = 0). -/
def execDX (ω : Idx n L → ℝ) (l : ℕ) : Fin n → ℝ :=
  deriv (fun t => ResNet.netX id c (stepAt L c η ηE ηv (Zof L ω) e (rd L ω) t).2.1
    (stepAt L c η ηE ηv (Zof L ω) e (rd L ω) t).1 l) 0

lemma execDX_eq (hn : n ≠ 0) (ω : Idx n L → ℝ) {l : ℕ} (hl : l ≤ L) :
    execDX L c η ηE ηv e ω l = DX L c η ηE e ω l := by
  rw [execDX, (dxs_hasDerivAt L c η ηE ηv hn l hl).deriv, DX, Wt_eq_Bof]

/-- `prefix_tangent` on the executed network: with c = c0/√L, E|Σ_{l<j} c B_l δx_l|² ≤ e^{3c0²} c0² (5 + 3c0²)/L ·
    Σ_{l<j} E|δx_l|² for δx_l the derivative of the executed stream (`ResNet.netX`, `ResNet.netStep` at rates
    (tη, tηE/n), identity activation, linear loss) and B_l = W_l/√n, at the Gaussian initialisation. -/
theorem prefix_tangent_executed [NeZero n] (hL : 0 < L) (c0 ηv : ℝ) (j : ℕ) (hj : j ≤ L) :
    ∫ ω, (∑ l ∈ range j, (c0 / Real.sqrt L) • (Bof (Zof L ω) l *ᵥ execDX L (c0 / Real.sqrt L) η ηE ηv e ω l)) ⬝ᵥ
          (∑ l ∈ range j, (c0 / Real.sqrt L) • (Bof (Zof L ω) l *ᵥ execDX L (c0 / Real.sqrt L) η ηE ηv e ω l))
        ∂(gaussPi (Idx n L))
      ≤ Real.exp (3 * c0 ^ 2) * c0 ^ 2 * (5 + 3 * c0 ^ 2) / L *
          ∑ l ∈ range j, ∫ ω, execDX L (c0 / Real.sqrt L) η ηE ηv e ω l ⬝ᵥ
            execDX L (c0 / Real.sqrt L) η ηE ηv e ω l ∂(gaussPi (Idx n L)) := by
  have hn : n ≠ 0 := NeZero.ne n
  have hsum : ∀ ω, ∑ l ∈ range j, (c0 / Real.sqrt L) • (Bof (Zof L ω) l *ᵥ execDX L (c0 / Real.sqrt L) η ηE ηv e ω l)
      = ∑ l ∈ range j, Qv L (c0 / Real.sqrt L) η ηE e ω l := fun ω =>
    Finset.sum_congr rfl fun l hl => by
      rw [execDX_eq L _ η ηE ηv e hn ω (by have := mem_range.1 hl; omega), Qv, Wt_eq_Bof]
  have hI : ∀ l ∈ range j, ∫ ω, execDX L (c0 / Real.sqrt L) η ηE ηv e ω l ⬝ᵥ
      execDX L (c0 / Real.sqrt L) η ηE ηv e ω l ∂(gaussPi (Idx n L)) =
        ∫ ω, DX L (c0 / Real.sqrt L) η ηE e ω l ⬝ᵥ DX L (c0 / Real.sqrt L) η ηE e ω l ∂(gaussPi (Idx n L)) :=
    fun l hl => by
      congr 1
      funext ω
      rw [execDX_eq L _ η ηE ηv e hn ω (by have := mem_range.1 hl; omega)]
  simp only [hsum]
  rw [Finset.sum_congr rfl hI]
  exact prefix_tangent L η ηE e hL c0 j hj
