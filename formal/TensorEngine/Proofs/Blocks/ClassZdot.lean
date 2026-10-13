/- The class-level (dimension-class) adjoint identity behind the Z-dot term. For ANY block program, a forward use t and a
   transposed use k of the same dense matrix w (dO x dI blocks) satisfy, EXACTLY at every width m and for every value of
   the weights,
       sum_j sum_b (vector k)(j, b) * (input of t)(j, b)  =  sum_j sum_a (input of k)(j, a) * (vector t)(j, a),
   the two sides being the flat inner products <W^T y, x> = <y, W x> with the same fused factor 1/sqrt(m dI) (the
   channels beyond a vector's block size are 0). The left side sums over the dI input-side channels of w, the right side
   over its dO output-side channels: when the channels are exchangeable the identity is the ratio-weighted statement
   dI E[(Z_k) x~_t] = dO E[y~_k Z_t], i.e. the transposed use of w carries Z-dot coefficient (dO / dI) E[y~ Z] / E[x~^2]
   along the forward input x~_t, the class ratio dO / dI. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Blocks.Stat
import TensorEngine.Proofs.Blocks.AttnWitness

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs
open Limits (PseudoLipschitz)

variable {D : ℕ} (S : Spec D)

variable {S}

/-- A forward use of the dense matrix w on the block input x (the executed `Ops.linear` on the flattened input). -/
def fwdUse (m : ℕ) (W : DIdx S m → ℝ) (w : Fin S.M) (x : Fin m → Fin D → ℝ) : Fin m → Fin D → ℝ :=
  readOut m (S.dO w) (Ops.linear (1 / Real.sqrt (m * S.dI w : ℕ)) (wblk W w) (flatIn m (S.dI w) x))

/-- A transposed use of w on the block input y (the executed `Ops.linearT`, the same fused factor). -/
def bwdUse (m : ℕ) (W : DIdx S m → ℝ) (w : Fin S.M) (y : Fin m → Fin D → ℝ) : Fin m → Fin D → ℝ :=
  readOut m (S.dI w) (Ops.linearT (1 / Real.sqrt (m * S.dI w : ℕ)) (wblk W w) (flatIn m (S.dO w) y))

lemma bnext_fwd {m : ℕ} (W : DIdx S m → ℝ) {k : ℕ} (G : Fin m → Fin k → Fin D → ℝ) (h : S.tr k = false) :
    bnext S m W G = fwdUse m W (S.mat k) (binp S m G) := by
  unfold bnext fwdUse
  simp [h]

lemma bnext_bwd {m : ℕ} (W : DIdx S m → ℝ) {k : ℕ} (G : Fin m → Fin k → Fin D → ℝ) (h : S.tr k = true) :
    bnext S m W G = bwdUse m W (S.mat k) (binp S m G) := by
  unfold bnext bwdUse
  simp [h]

lemma readOut_castLE (m d : ℕ) (hd : d ≤ D) (v : Fin (m * d) → ℝ) (j : Fin m) (b : Fin d) :
    readOut (D := D) m d v j (Fin.castLE hd b) = v (finProdFinEquiv (j, b)) := by
  unfold readOut
  rw [dif_pos (by simpa using b.isLt)]
  rfl

/-- **The adjoint identity of a dimension class**: <W^T y, x> = <y, W x> with the common factor. -/
theorem adjoint_blocks (m : ℕ) (W : DIdx S m → ℝ) (w : Fin S.M) (x y : Fin m → Fin D → ℝ) :
    ∑ j : Fin m, ∑ b : Fin (S.dI w), bwdUse m W w y j (Fin.castLE (S.hI w) b) * x j (Fin.castLE (S.hI w) b)
      = ∑ j : Fin m, ∑ a : Fin (S.dO w), y j (Fin.castLE (S.hO w) a) * fwdUse m W w x j (Fin.castLE (S.hO w) a) := by
  unfold bwdUse fwdUse
  simp only [readOut_castLE]
  have hl : ∑ j : Fin m, ∑ b : Fin (S.dI w), Ops.linearT (1 / Real.sqrt (m * S.dI w : ℕ)) (wblk W w)
        (flatIn m (S.dO w) y) (finProdFinEquiv (j, b)) * x j (Fin.castLE (S.hI w) b)
      = ∑ i : Fin (m * S.dI w), Ops.linearT (1 / Real.sqrt (m * S.dI w : ℕ)) (wblk W w) (flatIn m (S.dO w) y) i
          * flatIn m (S.dI w) x i := by
    rw [sum_flat]
    refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun b _ => ?_
    rw [flatIn_flat (S.hI w)]
  have hr : ∑ j : Fin m, ∑ a : Fin (S.dO w), y j (Fin.castLE (S.hO w) a) * Ops.linear (1 / Real.sqrt (m * S.dI w : ℕ)) (wblk W w)
        (flatIn m (S.dI w) x) (finProdFinEquiv (j, a))
      = ∑ i : Fin (m * S.dO w), flatIn m (S.dO w) y i * Ops.linear (1 / Real.sqrt (m * S.dI w : ℕ)) (wblk W w)
          (flatIn m (S.dI w) x) i := by
    rw [sum_flat]
    refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun a _ => ?_
    rw [flatIn_flat (S.hO w)]
  rw [hl, hr]
  simp only [Ops.linearT_apply, Ops.linear_apply, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun i _ => ?_
  simp only [wblk]
  ring

/-- **Class-level adjoint identity of a block program**: a forward use t and a transposed use k of the same dense matrix
    (any program, any nonlinearities, any width, any weights). The left side sums the transposed output against the
    forward input over the dI input-side channels of the matrix, the right side the transposed input against the forward
    output over its dO output-side channels. -/
theorem class_adjoint (m : ℕ) (W : DIdx S m → ℝ) {t k K : ℕ} (htK : t < K) (hkK : k < K)
    (hmat : S.mat t = S.mat k) (htf : S.tr t = false) (hkt : S.tr k = true) :
    ∑ j : Fin m, ∑ b : Fin (S.dI (S.mat k)), bvars S m W K j ⟨k, hkK⟩ (Fin.castLE (S.hI (S.mat k)) b)
        * binp S m (bvars S m W t) j (Fin.castLE (S.hI (S.mat k)) b)
      = ∑ j : Fin m, ∑ a : Fin (S.dO (S.mat k)), binp S m (bvars S m W k) j (Fin.castLE (S.hO (S.mat k)) a)
        * bvars S m W K j ⟨t, htK⟩ (Fin.castLE (S.hO (S.mat k)) a) := by
  have e1 : ∀ j, bvars S m W K j ⟨k, hkK⟩ = bwdUse m W (S.mat k) (binp S m (bvars S m W k)) j := fun j => by
    rw [bvars_col S m W hkK j, bnext_bwd W _ hkt]
  have e2 : ∀ j, bvars S m W K j ⟨t, htK⟩ = fwdUse m W (S.mat k) (binp S m (bvars S m W t)) j := fun j => by
    rw [bvars_col S m W htK j, bnext_fwd W _ htf, hmat]
  simp only [e1, e2]
  exact adjoint_blocks m W (S.mat k) _ _

/-! ### The limit identity -/

/-- The input of instruction t as a function of the first t block rows (moment free programs read 0 moments). -/
def inpRows (t : ℕ) (r : Fin t → Fin D → ℝ) (b : Fin D) : ℝ := S.σ t * S.Φ t 0 r b

/-- The first t block rows of K, as a joint-like flat vector (moments 0). -/
def restrictFlat {K : ℕ} (t : ℕ) (ht : t ≤ K) (u : Fin (K * D) → ℝ) : Fin (t + t * D) → ℝ :=
  Fin.append (fun _ : Fin t => (0 : ℝ)) (fun q : Fin (t * D) => u (finProdFinEquiv (Fin.castLE ht (finProdFinEquiv.symm q).1,
    (finProdFinEquiv.symm q).2)))

lemma norm_restrictFlat_sub {K : ℕ} (t : ℕ) (ht : t ≤ K) (u u' : Fin (K * D) → ℝ) :
    ‖restrictFlat t ht u - restrictFlat t ht u'‖ ≤ ‖u - u'‖ := by
  refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun i => ?_
  refine Fin.addCases (fun j => ?_) (fun q => ?_) i
  · simp only [restrictFlat, Pi.sub_apply, Fin.append_left, sub_self, norm_zero]
    exact norm_nonneg _
  · simp only [restrictFlat, Pi.sub_apply, Fin.append_right]
    exact norm_le_pi_norm (u - u') _

lemma restrictFlat_zero {K : ℕ} (t : ℕ) (ht : t ≤ K) : restrictFlat (D := D) t ht (0 : Fin (K * D) → ℝ) = 0 := by
  funext i
  refine Fin.addCases (fun j => ?_) (fun q => ?_) i <;> simp [restrictFlat]

/-- The input of t, evaluated on the rows of a block array, is pseudo-Lipschitz in the flat rows (for a pseudo-Lipschitz
    moment free program). -/
lemma plx_inpRows (hPL : BlockPL S) (hMF : BlockMomentFree S) {K : ℕ} (t : ℕ) (ht : t ≤ K) (b : Fin D) :
    PLx (fun u : Fin (K * D) → ℝ => inpRows (S := S) t (fun (t' : Fin t) (c : Fin D) =>
      u (finProdFinEquiv (Fin.castLE ht t', c))) b) := by
  obtain ⟨L, p, hL⟩ := (hPL t).1 b
  have := pl_comp_lin hL (restrictFlat (D := D) t ht) 1 le_rfl (restrictFlat_zero t ht)
    (fun u u' => by simpa using norm_restrictFlat_sub t ht u u')
  have hσ := PLx.const_mul (S.σ t) (⟨_, _, this⟩ : PLx _)
  have key : ∀ u : Fin (K * D) → ℝ, inpRows (S := S) t (fun (t' : Fin t) (c : Fin D) =>
      u (finProdFinEquiv (Fin.castLE ht t', c))) b
      = S.σ t * S.Φ t (viewM (restrictFlat t ht u)) (viewB (restrictFlat t ht u)) b := by
    intro u
    unfold inpRows
    have hrows : (fun (t' : Fin t) (c : Fin D) => u (finProdFinEquiv (Fin.castLE ht t', c)))
        = viewB (restrictFlat t ht u) := by
      funext t' c
      simp only [viewB, restrictFlat, Fin.append_right, Equiv.symm_apply_apply]
    have hmom : viewM (restrictFlat t ht u) = 0 := by
      funext i
      simp [viewM, restrictFlat]
    rw [hrows, hmom]
  simp_rw [key]
  exact hσ

/-- The transposed output against the forward input, over the dI input-side channels (a block test function). -/
def zLeft {K : ℕ} (t k : ℕ) (htK : t ≤ K) (hkK : k < K) (r : Fin K → Fin D → ℝ) : ℝ :=
  ∑ b : Fin (S.dI (S.mat k)), r ⟨k, hkK⟩ (Fin.castLE (S.hI (S.mat k)) b)
    * inpRows (S := S) t (fun (t' : Fin t) (c : Fin D) => r (Fin.castLE htK t') c) (Fin.castLE (S.hI (S.mat k)) b)

/-- The transposed input against the forward output, over the dO output-side channels. -/
def zRight {K : ℕ} (t k : ℕ) (htK : t < K) (hkK : k ≤ K) (r : Fin K → Fin D → ℝ) : ℝ :=
  ∑ a : Fin (S.dO (S.mat k)), inpRows (S := S) k (fun (t' : Fin k) (c : Fin D) => r (Fin.castLE hkK t') c)
      (Fin.castLE (S.hO (S.mat k)) a) * r ⟨t, htK⟩ (Fin.castLE (S.hO (S.mat k)) a)

lemma binp_eq (hMF : BlockMomentFree S) (m : ℕ) (W : DIdx S m → ℝ) {K t : ℕ} (ht : t ≤ K) (j : Fin m) (b : Fin D) :
    binp S m (bvars S m W t) j b = inpRows (S := S) t (fun (t' : Fin t) (c : Fin D) => bvars S m W K j (Fin.castLE ht t') c) b := by
  unfold binp inpRows
  rw [hMF t _ 0]
  have := congrFun (congrFun (bvars_restrict S m W ht) j)
  congr 3
  funext t' c
  exact (congrFun (this t') c).symm

lemma blockFlat_zLeft (hPL : BlockPL S) (hMF : BlockMomentFree S) {K : ℕ} (t k : ℕ) (htK : t ≤ K) (hkK : k < K) :
    ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (blockFlat (zLeft (S := S) t k htK hkK)) L p := by
  have : PLx (fun v : Fin (K * D) → ℝ => ∑ b : Fin (S.dI (S.mat k)), v (finProdFinEquiv (⟨k, hkK⟩, Fin.castLE (S.hI (S.mat k)) b))
      * inpRows (S := S) t (fun (t' : Fin t) (c : Fin D) => v (finProdFinEquiv (Fin.castLE htK t', c)))
          (Fin.castLE (S.hI (S.mat k)) b)) :=
    PLx.sum _ fun b _ => (PLx.coord _).mul (plx_inpRows hPL hMF t htK _)
  obtain ⟨L, p, h⟩ := this
  refine ⟨L, p, ?_⟩
  convert h using 1
  funext v
  simp only [blockFlat, zLeft, Equiv.symm_apply_apply]

lemma blockFlat_zRight (hPL : BlockPL S) (hMF : BlockMomentFree S) {K : ℕ} (t k : ℕ) (htK : t < K) (hkK : k ≤ K) :
    ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (blockFlat (zRight (S := S) t k htK hkK)) L p := by
  have : PLx (fun v : Fin (K * D) → ℝ => ∑ a : Fin (S.dO (S.mat k)),
      inpRows (S := S) k (fun (t' : Fin k) (c : Fin D) => v (finProdFinEquiv (Fin.castLE hkK t', c)))
        (Fin.castLE (S.hO (S.mat k)) a) * v (finProdFinEquiv (⟨t, htK⟩, Fin.castLE (S.hO (S.mat k)) a))) :=
    PLx.sum _ fun a _ => (plx_inpRows hPL hMF k hkK _).mul (PLx.coord _)
  obtain ⟨L, p, h⟩ := this
  refine ⟨L, p, ?_⟩
  convert h using 1
  funext v
  simp only [blockFlat, zRight, Equiv.symm_apply_apply]

/-- **The class-level Z-dot identity in the limit.** For a block program satisfying the hypotheses of the master theorem
    without rank conditions (pseudo-Lipschitz, inputs not reading moments), a forward use t and a transposed use k > t
    of the same matrix: the limit of the transposed output against the forward input, summed over the dI input-side
    channels, equals the limit of the transposed input against the forward output, summed over the dO output-side channels
    (`blockLimit` of `zLeft` and `zRight`). With exchangeable channels it reads
    dI E[Z_k(c) x~_t(c)] = dO E[y~_k(a) Z_t(a)]: the Z-dot part of the transposed use along the forward input is
    (dO / dI) E[y~ Z_t] / E[x~_t^2], the dimension-class ratio times the Stein-type correlation of the transposed input
    with the forward output. -/
theorem class_zdot_limit (hPL : BlockPL S) (hMF : BlockMomentFree S) {t k K : ℕ} (htK : t < K) (hkK : k < K)
    (hmat : S.mat t = S.mat k) (htf : S.tr t = false) (hkt : S.tr k = true) :
    blockLimit S K (zLeft (S := S) t k htK.le hkK) = blockLimit S K (zRight (S := S) t k htK hkK.le) := by
  haveI : ∀ m, IsProbabilityMeasure (denseLaw S m) := fun m => denseLaw_prob S m
  have hsum : ∀ m (W : DIdx S m → ℝ),
      (∑ j, zLeft (S := S) t k htK.le hkK (bvars S m W K j)) / m
        = (∑ j, zRight (S := S) t k htK hkK.le (bvars S m W K j)) / m := by
    intro m W
    congr 1
    have h := class_adjoint (S := S) m W htK hkK hmat htf hkt
    have hL : ∀ j, zLeft (S := S) t k htK.le hkK (bvars S m W K j)
        = ∑ b : Fin (S.dI (S.mat k)), bvars S m W K j ⟨k, hkK⟩ (Fin.castLE (S.hI (S.mat k)) b)
            * binp S m (bvars S m W t) j (Fin.castLE (S.hI (S.mat k)) b) := fun j => by
      unfold zLeft
      simp only [binp_eq hMF m W htK.le j]
    have hR : ∀ j, zRight (S := S) t k htK hkK.le (bvars S m W K j)
        = ∑ a : Fin (S.dO (S.mat k)), binp S m (bvars S m W k) j (Fin.castLE (S.hO (S.mat k)) a)
            * bvars S m W K j ⟨t, htK⟩ (Fin.castLE (S.hO (S.mat k)) a) := fun j => by
      unfold zRight
      simp only [binp_eq hMF m W hkK.le j]
    simp only [hL, hR]
    exact h
  refine prob_limit_unique (fun m => denseLaw S m)
    (fun m W => (∑ j, zLeft (S := S) t k htK.le hkK (bvars S m W K j)) / m) ?_ ?_
  · intro ε hε
    exact block_master_free S hPL hMF K _ (blockFlat_zLeft hPL hMF t k htK.le hkK) ε hε
  · intro ε hε
    have := block_master_free S hPL hMF K _ (blockFlat_zRight hPL hMF t k htK hkK.le) ε hε
    simpa only [hsum] using this

end TensorEngine.Blocks
