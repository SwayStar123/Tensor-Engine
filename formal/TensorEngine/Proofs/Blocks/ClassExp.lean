/- The class-level Z-dot coefficient of an MLP expansion with an activation, evaluated: one dense matrix U (d m rows, m
   columns) used forward on the constant 1 (the hidden pre-activation g1 = U 1/√m, iid N(0, 1) exactly), the
   activation act applied channelwise, and the matrix used TRANSPOSED on act(g1) (the backward pass through the up
   projection of the hidden gradient act(g1)). The class-level adjoint identity (`class_zdot_limit`) gives the limit of
   the transposed output as dO/dI = d times the limit of the mean of act(g1) g1, i.e. d E[xi act(xi)]
   = d E[act'(xi)] (Stein): the Z-dot coefficient is the dimension-class ratio d times the Stein coefficient E act'. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Blocks.ClassZdot
import TensorEngine.Proofs.Blocks.TrainWit
import TensorEngine.Proofs.Blocks.Moe
import TensorEngine.Proofs.Composition3.ReuseMoments

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs
open Limits (PseudoLipschitz)

/-- U used forward on the constant 1, then transposed on act of its output. -/
abbrev expActSpec (d : ℕ) (hd : 0 < d) (act : ℝ → ℝ) : Spec d :=
  Spec.mk' 1 (fun _ => d) (fun _ => 1) (fun _ => 0) (fun k => decide (k = 1)) (fun _ => 1)
    (fun k _ u b => if k = 1 then act (rdc u 0 b) else if k = 0 then 1 else 0)
    (fun _ _ _ => 0) hd (fun _ => le_rfl) (fun _ => hd)

lemma expActSpec_blockPL (d : ℕ) (hd : 0 < d) (act : ℝ → ℝ) (Ca : ℝ) (hCa : 0 ≤ Ca)
    (ha : ∀ x y, |act x - act y| ≤ Ca * |x - y|) : BlockPL (expActSpec d hd act) := by
  intro k
  refine ⟨fun b => ?_, ⟨0, 0, pl_const 0⟩⟩
  show PLx (fun v : Fin (k + k * d) → ℝ => if k = 1 then act (rdc (viewB v) 0 b) else if k = 0 then (1 : ℝ) else 0)
  by_cases h1 : k = 1
  · simp only [h1, if_true]
    exact plx_lip_rdc _ _ _ _ act Ca hCa ha
  · simp only [h1, if_false]
    split_ifs <;> exact PLx.const _

lemma expActSpec_momentFree (d : ℕ) (hd : 0 < d) (act : ℝ → ℝ) : BlockMomentFree (expActSpec d hd act) := by
  intro k m m' u b
  rfl


section Rows

variable (d : ℕ) (hd : 0 < d) (act : ℝ → ℝ)

/-- The matrix of the program. -/
abbrev eaW : Fin (expActSpec d hd act).M := ⟨0, Nat.one_pos⟩

/-- The hidden layer g1 = U 1 / sqrt m, d m coordinates. -/
def eaG1 (m : ℕ) (Wd : DIdx (expActSpec d hd act) m → ℝ) : Fin (m * d) → ℝ :=
  Ops.linear (1 / Real.sqrt ((m * 1 : ℕ) : ℝ)) (wblk Wd (eaW d hd act)) (fun _ => 1)

lemma ea_binp0 (m : ℕ) (G : Fin m → Fin 0 → Fin d → ℝ) : binp (expActSpec d hd act) m G = fun _ _ => 1 := by
  funext j b
  simp [binp, expActSpec, Spec.mk']

/-- Vector 0 of the program at any K >= 1 is the hidden layer (as a block array). -/
lemma ea_bvars0 (m : ℕ) (Wd : DIdx (expActSpec d hd act) m → ℝ) {K : ℕ} (hK : 0 < K) (j : Fin m) (b : Fin d) :
    bvars (expActSpec d hd act) m Wd K j ⟨0, hK⟩ b = eaG1 d hd act m Wd (finProdFinEquiv (j, b)) := by
  rw [bvars_col _ m Wd hK j]
  unfold bnext
  have htr : (expActSpec d hd act).tr 0 = false := by simp [expActSpec, Spec.mk']
  simp only [htr, Bool.false_eq_true, if_false]
  rw [ea_binp0]
  change readOut m d (Ops.linear (1 / Real.sqrt ((m * 1 : ℕ) : ℝ)) (wblk Wd (eaW d hd act))
    (flatIn (D := d) m 1 (fun _ _ => (1 : ℝ)))) j b = _
  rw [flatIn_const m d hd]
  unfold readOut
  rw [dif_pos b.isLt]
  rfl

lemma eaG1_eq (m : ℕ) (hm : 0 < m) (Wd : DIdx (expActSpec d hd act) m → ℝ) (p : Fin (m * d)) :
    eaG1 d hd act m Wd p = (∑ j' : Fin m, Wd ⟨eaW d hd act, p, finProdFinEquiv (j', (0 : Fin 1))⟩) / Real.sqrt m := by
  unfold eaG1
  rw [Ops.linear_apply, sum_flat m 1 (fun q => wblk Wd (eaW d hd act) p q * 1)]
  simp only [mul_one, wblk]
  simp [div_eq_mul_inv, mul_comm]

/-- The weights summed into row (j, a) of vector 0. -/
def eaT (m : ℕ) (i : Fin m × Fin d) : Finset (DIdx (expActSpec d hd act) m) :=
  (Finset.univ : Finset (Fin m)).image (fun j' => ⟨eaW d hd act, finProdFinEquiv i, finProdFinEquiv (j', (0 : Fin 1))⟩)

lemma eaT_card (m : ℕ) (i : Fin m × Fin d) : (eaT d hd act m i).card = m := by
  unfold eaT
  rw [Finset.card_image_of_injective _ (fun a b h => by
    simp only [Sigma.mk.inj_iff, heq_eq_eq, Prod.mk.injEq, EmbeddingLike.apply_eq_iff_eq] at h
    exact h.2.2.1)]
  simp

lemma eaT_disjoint (m : ℕ) (i i' : Fin m × Fin d) (h : i ≠ i') :
    Disjoint (eaT d hd act m i) (eaT d hd act m i') := by
  rw [Finset.disjoint_left]
  intro a ha ha'
  unfold eaT at ha ha'
  obtain ⟨j1, _, e1⟩ := Finset.mem_image.1 ha
  obtain ⟨j2, _, e2⟩ := Finset.mem_image.1 ha'
  rw [← e1] at e2
  simp only [Sigma.mk.inj_iff, heq_eq_eq, Prod.mk.injEq, EmbeddingLike.apply_eq_iff_eq] at e2
  exact h e2.2.1.symm

/-- The hidden layer as an array of rows (head j, channel a). -/
def eaRows (m : ℕ) (W : DIdx (expActSpec d hd act) m → ℝ) : Fin m → Fin d → ℝ :=
  fun j a => (∑ x ∈ eaT d hd act m (j, a), W x) / Real.sqrt (eaT d hd act m (j, a)).card

lemma eaRows_eq (m : ℕ) (hm : 0 < m) (W : DIdx (expActSpec d hd act) m → ℝ) (j : Fin m) (a : Fin d) :
    eaRows d hd act m W j a = eaG1 d hd act m W (finProdFinEquiv (j, a)) := by
  unfold eaRows
  rw [eaG1_eq d hd act m hm, eaT_card]
  congr 1
  unfold eaT
  rw [Finset.sum_image (fun a _ b _ h => by
    simp only [Sigma.mk.inj_iff, heq_eq_eq, Prod.mk.injEq, EmbeddingLike.apply_eq_iff_eq] at h
    exact h.2.2.1)]

lemma measurable_eaRows (m : ℕ) : Measurable (eaRows d hd act m) :=
  measurable_pi_iff.2 fun j => measurable_pi_iff.2 fun a =>
    (Finset.measurable_sum _ fun x _ => measurable_pi_apply x).div_const _

/-- The rows of the hidden layer are EXACTLY an iid N(0, 1) array (normalised sums of disjoint sets of m iid weights). -/
theorem eaRows_law (m : ℕ) (hm : 0 < m) :
    (denseLaw (expActSpec d hd act) m).map (eaRows d hd act m) = Limits.weightLaw m d := by
  have h1 := map_sel_sum_var (A := DIdx (expActSpec d hd act) m) (ι := Fin m × Fin d) (eaT d hd act m)
    (fun i => by rw [eaT_card]; exact hm) (eaT_disjoint d hd act m)
  have hflat : Measurable (fun (x : DIdx (expActSpec d hd act) m → ℝ) (i : Fin m × Fin d) =>
      (∑ a ∈ eaT d hd act m i, x a) / Real.sqrt (eaT d hd act m i).card) :=
    measurable_pi_iff.2 fun i => (Finset.measurable_sum _ fun a _ => measurable_pi_apply a).div_const _
  have hcurry : Measurable (fun (x : Fin m × Fin d → ℝ) (i : Fin m) (l : Fin d) => x (i, l)) :=
    measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun l => measurable_pi_apply _
  have e : eaRows d hd act m = (fun (x : Fin m × Fin d → ℝ) (i : Fin m) (l : Fin d) => x (i, l)) ∘
      (fun (x : DIdx (expActSpec d hd act) m → ℝ) (i : Fin m × Fin d) =>
        (∑ a ∈ eaT d hd act m i, x a) / Real.sqrt (eaT d hd act m i).card) := rfl
  rw [e, ← Measure.map_map hcurry hflat]
  have hd' : denseLaw (expActSpec d hd act) m = stdG (DIdx (expActSpec d hd act) m) := rfl
  rw [hd', h1, stdG_nested]

/-- Row averages of a pseudo-Lipschitz function of the hidden layer converge to the Gaussian expectation. -/
theorem ea_cvp {g : (Fin d → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hg : PseudoLipschitz g L p) (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun m => denseLaw (expActSpec d hd act) m
      {W | ε ≤ |(∑ j, g (eaRows d hd act m W j)) / m - ∫ ξ, g ξ ∂(stdPi d)|}) atTop (𝓝 0) := by
  have hl := lln_rows hg ε hε
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hl
    (Eventually.of_forall fun n => zero_le) ?_
  filter_upwards [eventually_gt_atTop 0] with m hm
  have := Measure.le_map_apply (μ := denseLaw (expActSpec d hd act) m) (measurable_eaRows d hd act m).aemeasurable
    {E : Fin m → Fin d → ℝ | ε ≤ |(∑ i, g (E i)) / m - ∫ ξ, g ξ ∂(stdPi d)|}
  rw [eaRows_law d hd act m hm] at this
  exact le_trans (le_of_eq rfl) this

end Rows

section Limit

variable (d : ℕ) (hd : 0 < d) (act : ℝ → ℝ) (Ca : ℝ) (hCa : 0 ≤ Ca) (ha : ∀ x y, |act x - act y| ≤ Ca * |x - y|)

/-- The test function of the transposed input against the forward output: sum_a act(v_a) v_a. -/
def eaTest (v : Fin d → ℝ) : ℝ := ∑ a, act (v a) * v a

include hCa ha in
lemma plx_ea_term (a : Fin d) : PLx (fun v : Fin d → ℝ => act (v a) * v a) :=
  (plx_lip_coord act Ca hCa ha a).mul (PLx.coord a)

include hCa ha in
lemma plx_eaTest : PLx (eaTest d act) :=
  PLx.sum _ fun a _ => plx_ea_term d act Ca hCa ha a

lemma ea_Phi1 (μ : Fin 1 → ℝ) (u : Fin 1 → Fin d → ℝ) (b : Fin d) : (expActSpec d hd act).Φ 1 μ u b = act (rdc u 0 b) := by
  simp [expActSpec, Spec.mk']

lemma ea_Phi0 (μ : Fin 0 → ℝ) (u : Fin 0 → Fin d → ℝ) (b : Fin d) : (expActSpec d hd act).Φ 0 μ u b = 1 := by
  simp [expActSpec, Spec.mk']

lemma ea_sigma (k : ℕ) : (expActSpec d hd act).σ k = 1 := rfl

lemma ea_zRight (m : ℕ) (hm : 0 < m) (W : DIdx (expActSpec d hd act) m → ℝ) (j : Fin m) :
    zRight (S := expActSpec d hd act) 0 1 (by norm_num) (by norm_num) (bvars (expActSpec d hd act) m W 2 j)
      = eaTest d act (eaRows d hd act m W j) := by
  have hv : ∀ b : Fin d, bvars (expActSpec d hd act) m W 2 j ⟨0, by norm_num⟩ b = eaRows d hd act m W j b :=
    fun b => by rw [ea_bvars0 d hd act m W (by norm_num) j b, eaRows_eq d hd act m hm W j b]
  unfold zRight eaTest inpRows
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [ea_sigma, ea_Phi1, one_mul]
  have e1 : rdc (fun (t' : Fin 1) (c : Fin d) => bvars (expActSpec d hd act) m W 2 j (Fin.castLE (by norm_num) t') c) 0
      (Fin.castLE (by exact le_rfl) a : Fin d) = eaRows d hd act m W j (Fin.castLE (by exact le_rfl) a) := by
    unfold rdc
    rw [dif_pos Nat.one_pos, dif_pos (Fin.castLE (by exact le_rfl) a : Fin d).isLt]
    exact hv _
  rw [e1]
  have e2 := hv (Fin.castLE (by exact le_rfl) a)
  rw [e2]
  rfl

lemma ea_zLeft (m : ℕ) (W : DIdx (expActSpec d hd act) m → ℝ) (j : Fin m) :
    zLeft (S := expActSpec d hd act) 0 1 (by norm_num) (by norm_num) (bvars (expActSpec d hd act) m W 2 j)
      = bvars (expActSpec d hd act) m W 2 j ⟨1, by norm_num⟩ ⟨0, hd⟩ := by
  unfold zLeft inpRows
  rw [Fin.sum_univ_one, ea_sigma, ea_Phi0, one_mul, mul_one]
  rfl

include hCa ha in
/-- The limit of the transposed input against the forward output is the Gaussian expectation of sum_a act(xi_a) xi_a. -/
theorem ea_blockLimit_zRight :
    blockLimit (expActSpec d hd act) 2 (zRight (S := expActSpec d hd act) 0 1 (by norm_num) (by norm_num))
      = ∫ ξ, eaTest d act ξ ∂(stdPi d) := by
  haveI : ∀ m, IsProbabilityMeasure (denseLaw (expActSpec d hd act) m) := fun m => denseLaw_prob _ m
  have hPL := expActSpec_blockPL d hd act Ca hCa ha
  have hMF := expActSpec_momentFree d hd act
  obtain ⟨L, p, hg⟩ := plx_eaTest d act Ca hCa ha
  refine prob_limit_unique (fun m => denseLaw (expActSpec d hd act) m)
    (fun m W => (∑ j, zRight (S := expActSpec d hd act) 0 1 (by norm_num) (by norm_num)
      (bvars (expActSpec d hd act) m W 2 j)) / m) ?_ ?_
  · intro ε hε
    exact block_master_free _ hPL hMF 2 _ (blockFlat_zRight hPL hMF 0 1 (by norm_num) (by norm_num)) ε hε
  · intro ε hε
    refine (ea_cvp d hd act hg ε hε).congr' ?_
    filter_upwards [eventually_gt_atTop 0] with m hm
    congr 2
    ext W
    simp_rw [ea_zRight d hd act m hm W]

include hCa ha in
lemma ea_integral_eaTest :
    ∫ ξ, eaTest d act ξ ∂(stdPi d) = d * ∫ x, act x * x ∂(gaussianReal 0 1) := by
  have hlip : LipschitzWith ⟨Ca, hCa⟩ act :=
    LipschitzWith.of_dist_le_mul fun x y => by
      rw [Real.dist_eq, Real.dist_eq]
      exact ha x y
  have hmeas : Measurable (fun x : ℝ => act x * x) := hlip.continuous.measurable.mul measurable_id
  have hcoord : ∀ a : Fin d, ∫ ξ, act (ξ a) * ξ a ∂(stdPi d) = ∫ x, act x * x ∂(gaussianReal 0 1) := by
    intro a
    have h := measurePreserving_eval (fun _ : Fin d => gaussianReal 0 1) a
    conv_rhs => rw [← h.map_eq]
    rw [integral_map (measurable_pi_apply a).aemeasurable hmeas.aestronglyMeasurable]
    rfl
  unfold eaTest
  rw [integral_finset_sum _ (fun a _ => by
    obtain ⟨L, p, h⟩ := plx_ea_term d act Ca hCa ha a
    exact Limits.integrable_pi_gaussian h (fun _ => 1))]
  simp [hcoord]

include hCa ha in
/-- **The class-level Z-dot coefficient of an MLP expansion with an activation.** The transposed output of U (used
    forward on 1 and then transposed on act of the hidden layer), averaged over the heads and read in its one
    channel, converges to d E[xi act(xi)] with d = dO / dI the dimension-class ratio. -/
theorem class_exp_zdot :
    blockLimit (expActSpec d hd act) 2 (zLeft (S := expActSpec d hd act) 0 1 (by norm_num) (by norm_num))
      = d * ∫ x, act x * x ∂(gaussianReal 0 1) := by
  rw [class_zdot_limit (expActSpec_blockPL d hd act Ca hCa ha) (expActSpec_momentFree d hd act)
    (t := 0) (k := 1) (K := 2) (by norm_num) (by norm_num) rfl rfl rfl,
    ea_blockLimit_zRight d hd act Ca hCa ha, ea_integral_eaTest d act Ca hCa ha]

include hCa ha in
/-- With Stein's lemma the coefficient is d E[act'(xi)]: for the identity activation it is d = dO / dI. -/
theorem class_exp_zdot_stein (act' : ℝ → ℝ) (hder : ∀ x, HasDerivAt act (act' x) x) (hb : ∀ x, |act' x| ≤ Ca) :
    blockLimit (expActSpec d hd act) 2 (zLeft (S := expActSpec d hd act) 0 1 (by norm_num) (by norm_num))
      = d * ∫ x, act' x ∂(gaussianReal 0 1) := by
  rw [class_exp_zdot d hd act Ca hCa ha]
  have hs := stein_gaussianReal 1 hder (C := |act 0| + Ca) (q := 1)
    (fun x => by
      have h1 := ha x 0
      have h2 : |act x| ≤ |act x - act 0| + |act 0| := by
        have := abs_sub_abs_le_abs_sub (act x) (act 0)
        linarith [abs_nonneg (act 0)]
      rw [sub_zero] at h1
      simp only [pow_one]
      nlinarith [abs_nonneg x, abs_nonneg (act 0), mul_nonneg (abs_nonneg (act 0)) (abs_nonneg x)])
    (fun x => by
      have := hb x
      simp only [pow_one]
      nlinarith [abs_nonneg x, abs_nonneg (act 0), hCa])
  simp_rw [mul_comm (act _) _]
  congr 1
  rw [hs]
  simp

lemma ea_bvars1 (m : ℕ) (Wd : DIdx (expActSpec d hd act) m → ℝ) (j : Fin m) :
    bvars (expActSpec d hd act) m Wd 2 j ⟨1, by norm_num⟩ ⟨0, hd⟩
      = (∑ p, act (eaG1 d hd act m Wd p) * Wd ⟨eaW d hd act, p, finProdFinEquiv (j, (0 : Fin 1))⟩)
        * (1 / Real.sqrt ((m * 1 : ℕ) : ℝ)) := by
  rw [bvars_col _ m Wd (by norm_num : 1 < 2) j]
  unfold bnext
  have htr : (expActSpec d hd act).tr 1 = true := by simp [expActSpec, Spec.mk']
  simp only [htr, if_true]
  have hb : binp (expActSpec d hd act) m (bvars (expActSpec d hd act) m Wd 1)
      = readOut m d (fun p => act (eaG1 d hd act m Wd p)) := by
    funext j' b
    unfold binp
    rw [ea_sigma, ea_Phi1, one_mul]
    unfold rdc
    rw [dif_pos Nat.one_pos, dif_pos b.isLt]
    have := ea_bvars0 d hd act m Wd (K := 1) Nat.one_pos j' b
    simp only [readOut, dif_pos b.isLt]
    exact congrArg act this
  rw [hb]
  change readOut m 1 (Ops.linearT (1 / Real.sqrt ((m * 1 : ℕ) : ℝ)) (wblk Wd (eaW d hd act))
    (flatIn (D := d) m d (readOut m d (fun p => act (eaG1 d hd act m Wd p))))) j ⟨0, hd⟩ = _
  rw [flatIn_readOut]
  unfold readOut
  rw [dif_pos Nat.one_pos]
  exact Ops.linearT_apply _ _ _ _

end Limit

section Engine

variable (d : ℕ) (hd : 0 < d)

lemma stdG_coord_mul {A : Type*} [Fintype A] [DecidableEq A] (a b : A) :
    ∫ x : A → ℝ, x a * x b ∂(stdG A) = if a = b then 1 else 0 := by
  have hc := cov_coord (A := A) a b
  rw [covariance_eq_sub (memLp_coord a) (memLp_coord b)] at hc
  have hm : ∀ c : A, ∫ x : A → ℝ, x c ∂(stdG A) = 0 := fun c => by
    have h : (stdG A).map (fun x : A → ℝ => x c) = gaussianReal 0 1 :=
      (measurePreserving_eval (fun _ : A => gaussianReal 0 1) c).map_eq
    have := integral_map (μ := stdG A) (φ := fun x : A → ℝ => x c) (f := fun y : ℝ => y)
      (measurable_pi_apply c).aemeasurable measurable_id.aestronglyMeasurable
    rw [h, integral_id_gaussianReal] at this
    exact this.symm
  simp only [Pi.mul_apply, hm, mul_zero, sub_zero] at hc
  exact hc

/-- **The class-level coefficient is the engine's transpose-reuse coefficient.** For the identity activation the
    transposed output of the expansion program is exactly the engine's pattern z = k² W W^T dy of
    `transpose_reuse_action` with W = U^T (fan_in m d, fan_out m, entries iid N(0, 1), k = 1 / sqrt(m dI), dy = 1,
    dI = 1): its mean at every width is the engine's coherent term k² fan_in s² dy_i = k² (m d) = d, the dimension-class
    ratio dO / dI. This is `transpose_reuse_mean` instantiated at the dense weights of the block program. -/
theorem ea_engine_mean (m : ℕ) (hm : 0 < m) (j : Fin m) :
    ∫ W, bvars (expActSpec d hd id) m W 2 j ⟨1, by norm_num⟩ ⟨0, hd⟩ ∂(denseLaw (expActSpec d hd id) m)
      = (1 / Real.sqrt ((m * 1 : ℕ) : ℝ)) ^ 2 * (((m * d : ℕ) : ℝ) * 1 ^ 2) * 1 := by
  letI : MeasureSpace (DIdx (expActSpec d hd id) m → ℝ) := ⟨denseLaw (expActSpec d hd id) m⟩
  haveI : IsProbabilityMeasure (volume : Measure (DIdx (expActSpec d hd id) m → ℝ)) := denseLaw_prob _ m
  set k : ℝ := 1 / Real.sqrt ((m * 1 : ℕ) : ℝ) with hk
  let Wt : Fin (m * 1) → Fin (m * d) → (DIdx (expActSpec d hd id) m → ℝ) → ℝ :=
    fun a p ω => ω ⟨eaW d hd id, p, a⟩
  have hvol : (volume : Measure (DIdx (expActSpec d hd id) m → ℝ)) = stdG (DIdx (expActSpec d hd id) m) := rfl
  have hW : ∀ a p, MemLp (Wt a p) 2 := fun a p => by
    show MemLp (fun ω : DIdx (expActSpec d hd id) m → ℝ => ω ⟨eaW d hd id, p, a⟩) 2 (volume)
    rw [hvol]
    exact memLp_coord _
  have horth : ∀ i p, ∀ a, a ≠ i → ∫ ω, Wt i p ω * Wt a p ω = 0 := fun i p a h => by
    show ∫ ω : DIdx (expActSpec d hd id) m → ℝ, ω ⟨eaW d hd id, p, i⟩ * ω ⟨eaW d hd id, p, a⟩ ∂(volume) = 0
    rw [hvol, stdG_coord_mul, if_neg]
    intro he
    exact h (by simpa using (Sigma.mk.inj_iff.1 he).2 |> fun h' => (Prod.mk.inj (eq_of_heq h')).2.symm)
  have hvar : ∀ i p, ∫ ω, (Wt i p ω) ^ 2 = 1 ^ 2 := fun i p => by
    show ∫ ω : DIdx (expActSpec d hd id) m → ℝ, (ω ⟨eaW d hd id, p, i⟩) ^ 2 ∂(volume) = 1 ^ 2
    rw [hvol]
    simp_rw [sq]
    rw [stdG_coord_mul, if_pos rfl]
    norm_num
  have key := transpose_reuse_mean (m := m * d) (p := m * 1) k 1 Wt (fun _ => 1) (finProdFinEquiv (j, (0 : Fin 1)))
    hW (fun a p h => horth _ p a h) (fun p => hvar _ p)
  refine Eq.trans ?_ key
  refine integral_congr_ae (Filter.Eventually.of_forall fun W => ?_)
  show bvars (expActSpec d hd id) m W 2 j ⟨1, by norm_num⟩ ⟨0, hd⟩ = _
  rw [ea_bvars1]
  simp only [Ops.linear_apply, Ops.linearT_apply, id, eaG1, wblk, Wt]
  congr 1
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [mul_comm]
  congr 1
  simp only [mul_one, one_mul]
  simp [hk]

/-- For the identity activation the limit is the dimension-class ratio d = dO / dI, which is the engine's coherent term
    k² fan_in s² (`ea_engine_mean`, at every width). -/
theorem class_exp_zdot_id :
    blockLimit (expActSpec d hd id) 2 (zLeft (S := expActSpec d hd id) 0 1 (by norm_num) (by norm_num)) = d := by
  rw [class_exp_zdot_stein d hd id 1 zero_le_one (fun x y => by simp) (fun _ => 1) (fun x => hasDerivAt_id x)
    (fun _ => by simp)]
  simp

end Engine


end TensorEngine.Blocks
