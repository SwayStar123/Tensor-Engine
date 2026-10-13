/- The output projection W_O of the random-stream attention layer (`rgSpec`, any S, any stream kernel): the rows
   y_p = W_O o_p, o_p the executed per-head causal softmax attention output.

   `rg_out_limit`: for every bounded continuous statistic H of one head's output rows (block statistic
   pseudo-Lipschitz), the master theorem's limit is E H(y) with y ~ N(0, I ⊗ K_o): per channel the output rows over the
   positions are Gaussian with covariance K_o, the master-theorem limit of the empirical Gram (1/n)⟨o_p, o_q⟩ of the
   attention outputs. No nondegeneracy hypothesis: K_o may be singular.

   Proof: W_O's rows of head j are independent of everything the attention output reads (`ro_joint_law`), so given the
   rest the rows are N(0, I ⊗ G_o) with G_o the empirical output Gram (`integral_mulVec_stdG`); G_o → K_o in probability
   by the master theorem itself (`block_master_free` for the block statistic (1/dh) Σ_c o_pc o_qc), and N(0, I ⊗ G)
   is weakly continuous in G over positive semidefinite matrices (`gaussInt_tendsto`, Lévy). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Blocks.RandGen

open MeasureTheory ProbabilityTheory Filter Topology Matrix

noncomputable section

namespace TensorEngine.Blocks

open Programs
open Limits (PseudoLipschitz)

/-! ### Continuity of the attention output -/

lemma continuous_softmaxRow {S : ℕ} (p k : Fin S) : Continuous (fun u : Fin S → ℝ => Ops.causalSoftmaxRow p u k) := by
  refine (LipschitzWith.of_dist_le_mul (K := 2) fun u u' => ?_).continuous
  rw [Real.dist_eq, dist_eq_norm]
  have := AttnNet.softmaxRow_lip p k u' u
  simpa using this

lemma continuous_headOut {X : Type*} [TopologicalSpace X] {S dh : ℕ} (τ : ℝ) {Q K V : X → Fin S → Fin dh → ℝ}
    (hQ : Continuous Q) (hK : Continuous K) (hV : Continuous V) (p : Fin S) (c : Fin dh) :
    Continuous (fun x => headOut S dh τ (Q x) (K x) (V x) p c) := by
  simp_rw [headOut_eq]
  refine continuous_finsetSum _ fun k _ => Continuous.mul ?_ ?_
  · refine (continuous_softmaxRow p k).comp (continuous_pi fun k' => ?_)
    refine (continuous_finsetSum _ fun c' _ => Continuous.mul ?_ ?_).mul continuous_const
    · exact (continuous_apply c').comp ((continuous_apply p).comp hQ)
    · exact (continuous_apply c').comp ((continuous_apply k').comp hK)
  · exact (continuous_apply c).comp ((continuous_apply k).comp hV)

/-! ### The output rows -/

/-- The output rows y_p of a block (rows d + 3 S + p). -/
def outRows {S d dh : ℕ} (r : Fin (d + 4 * S) → Fin dh → ℝ) : Fin S → Fin dh → ℝ :=
  fun p b => r ⟨d + 3 * S + p, by omega⟩ b

lemma rgMat_out {S d : ℕ} (p : Fin S) : rgMat S d (d + 3 * S + p) = ⟨d + 3, by omega⟩ := Fin.ext (by
  show rgMatN S d (d + 3 * S + p) = d + 3
  unfold rgMatN
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega)])

section Rows

variable {S d dh : ℕ} {τ : ℝ} {xh : Fin S → Fin d → ℝ} {hdh : 0 < dh} {m : ℕ}
  (W : DIdx (rgSpec S d dh τ xh hdh) m → ℝ)

/-- The flat attention output o_p: coordinate (head j, channel c) is the executed head output of block j. -/
def oF (p : Fin S) (i : Fin (m * dh)) : ℝ :=
  headOut S dh τ (qkvRows (bvars (rgSpec S d dh τ xh hdh) m W (d + 4 * S) (finProdFinEquiv.symm i).1) 0)
    (qkvRows (bvars (rgSpec S d dh τ xh hdh) m W (d + 4 * S) (finProdFinEquiv.symm i).1) 1)
    (qkvRows (bvars (rgSpec S d dh τ xh hdh) m W (d + 4 * S) (finProdFinEquiv.symm i).1) 2) p
    (finProdFinEquiv.symm i).2

lemma rg_arr {t : ℕ} (ht : d + 3 * S ≤ t) (ht' : t ≤ d + 4 * S) (j : Fin m) (a : ℕ) (ha : a < 3) :
    rgArr S d dh (bvars (rgSpec S d dh τ xh hdh) m W t j) a
      = qkvRows (bvars (rgSpec S d dh τ xh hdh) m W (d + 4 * S) j) ⟨a, ha⟩ := by
  funext p c
  have hp := p.isLt
  have h2 : a * S ≤ 2 * S := Nat.mul_le_mul_right S (by omega)
  have hr : d + a * S + p < t := by omega
  unfold rgArr rdc
  rw [dif_pos hr, dif_pos c.isLt]
  exact (congrFun (congrFun (congrFun (bvars_restrict (rgSpec S d dh τ xh hdh) m W ht') j) ⟨_, hr⟩) c).symm

lemma rg_out_in (p : Fin S) :
    (mg fun j' b => rgPhi S d dh τ xh (bvars (rgSpec S d dh τ xh hdh) m W (d + 3 * S + p) j') b) = oF W p := by
  have hp := p.isLt
  funext i
  unfold mg rgPhi
  dsimp only
  rw [if_neg (by omega), if_neg (by omega), if_pos (by omega)]
  unfold rgOut
  have hq : d + 3 * S + (p : ℕ) - (d + 3 * S) = p := by omega
  rw [dif_pos (by omega)]
  have hpp : (⟨d + 3 * S + (p : ℕ) - (d + 3 * S), by omega⟩ : Fin S) = p := Fin.ext hq
  rw [hpp, rg_arr W (by omega) (by omega) _ 0 (by norm_num), rg_arr W (by omega) (by omega) _ 1 (by norm_num),
    rg_arr W (by omega) (by omega) _ 2 (by norm_num)]
  rfl

/-- Rows d + 3 S + p: the output projection of the attention output. -/
lemma rg_y (p : Fin S) (j : Fin m) (b : Fin dh) :
    bvars (rgSpec S d dh τ xh hdh) m W (d + 4 * S) j ⟨d + 3 * S + p, by omega⟩ b
      = (∑ i, W ⟨⟨d + 3, show d + 3 < d + 4 by omega⟩, finProdFinEquiv (j, b), i⟩ * oF W p i) * cn dh m := by
  rw [rg_row W (t := d + 3 * S + p) (K := d + 4 * S), rgMat_out p, Ops.linear_apply]
  have hin := rg_out_in W p
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  congr 1
  exact congrFun hin i

/-- W with the entries of W_O set to zero. -/
def maskO (W : DIdx (rgSpec S d dh τ xh hdh) m → ℝ) : DIdx (rgSpec S d dh τ xh hdh) m → ℝ :=
  fun a => if ((a.1 : Fin (d + 4)) : ℕ) = d + 3 then 0 else W a

lemma qkv_maskO (j : Fin m) :
    qkvRows (bvars (rgSpec S d dh τ xh hdh) m (maskO W) (d + 4 * S) j)
      = qkvRows (bvars (rgSpec S d dh τ xh hdh) m W (d + 4 * S) j) := by
  funext a p b
  have e : ∀ W' : DIdx (rgSpec S d dh τ xh hdh) m → ℝ, qkvRows (bvars (rgSpec S d dh τ xh hdh) m W' (d + 4 * S) j) a p b
      = bvars (rgSpec S d dh τ xh hdh) m W' (d + 4 * S) j
          ⟨d + (a : ℕ) * S + p, by
            have h1 := p.isLt
            have h2 : (a : ℕ) * S ≤ 2 * S := Nat.mul_le_mul_right S (by omega)
            omega⟩ b := fun W' => rfl
  rw [e, e, rg_qkv _ a a.isLt p (by omega), rg_qkv _ a a.isLt p (by omega)]
  have hE : ∀ c i, rgE (maskO W) c i = rgE W c i := by
    intro c i
    unfold rgE maskO
    congr 1
    refine Finset.sum_congr rfl fun q _ => ?_
    rw [if_neg (by have := c.isLt; dsimp only; omega)]
  have hX : ∀ i, rgX (maskO W) p i = rgX W p i := fun i => by
    unfold rgX
    simp only [hE]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [hX]
  unfold maskO
  rw [if_neg (by have := a.isLt; dsimp only; omega)]

lemma oF_maskO : oF (maskO W) = oF W := by
  funext p i
  simp only [oF, qkv_maskO]

end Rows

/-! ### One head: W_O's rows are independent of the attention output -/

section Joint

variable (S d dh : ℕ) (τ : ℝ) (xh : Fin S → Fin d → ℝ) (hdh : 0 < dh) (m : ℕ)

/-- The entries outside W_O. -/
abbrev NIdx : Type := {a : DIdx (rgSpec S d dh τ xh hdh) m // ((a.1 : Fin (d + 4)) : ℕ) ≠ d + 3}

/-- The entry ((j, b), i) of W_O. -/
def oIdx (j : Fin m) (x : Fin dh × Fin (m * dh)) : DIdx (rgSpec S d dh τ xh hdh) m :=
  ⟨⟨d + 3, show d + 3 < d + 4 by omega⟩, finProdFinEquiv (j, x.1), x.2⟩

/-- The index map of the split: entries outside W_O, and the rows of W_O of head j. -/
def oSel (j : Fin m) : NIdx S d dh τ xh hdh m ⊕ (Fin dh × Fin (m * dh)) → DIdx (rgSpec S d dh τ xh hdh) m
  | .inl a => a.1
  | .inr x => oIdx S d dh τ xh hdh m j x

lemma oSel_injective (j : Fin m) : Function.Injective (oSel S d dh τ xh hdh m j) := by
  rintro (a | ⟨b, i⟩) (a' | ⟨b', i'⟩) h
  · exact congrArg Sum.inl (Subtype.ext h)
  · exfalso
    apply a.2
    have := congrArg (fun w : DIdx (rgSpec S d dh τ xh hdh) m => ((w.1 : Fin (d + 4)) : ℕ)) h
    simpa [oSel, oIdx] using this
  · exfalso
    apply a'.2
    have := congrArg (fun w : DIdx (rgSpec S d dh τ xh hdh) m => ((w.1 : Fin (d + 4)) : ℕ)) h
    simpa [oSel, oIdx] using this.symm
  · have h2 := congrArg (fun w : DIdx (rgSpec S d dh τ xh hdh) m => ((w.2.1 : ℕ), (w.2.2 : ℕ))) h
    dsimp only [oSel, oIdx] at h2
    obtain ⟨h3, h4⟩ := Prod.mk.inj h2
    have hb : b = b' := by
      have := finProdFinEquiv.injective (Fin.ext h3 : (finProdFinEquiv (j, b) : Fin (m * dh)) = finProdFinEquiv (j, b'))
      exact (Prod.mk.inj this).2
    rw [hb, Fin.ext h4]

/-- The split of the weights: the entries outside W_O, and W_O's rows of head j. -/
def oTheta (j : Fin m) (W : DIdx (rgSpec S d dh τ xh hdh) m → ℝ) :
    (NIdx S d dh τ xh hdh m → ℝ) × (Fin dh × Fin (m * dh) → ℝ) :=
  (fun a => W a.1, fun x => W (oIdx S d dh τ xh hdh m j x))

lemma measurable_oTheta (j : Fin m) : Measurable (oTheta S d dh τ xh hdh m j) :=
  (measurable_pi_iff.2 fun a => measurable_pi_apply _).prodMk (measurable_pi_iff.2 fun x => measurable_pi_apply _)

/-- **The entries outside W_O and W_O's rows of head j are independent iid N(0, 1) arrays.** -/
theorem ro_joint_law (j : Fin m) :
    (denseLaw (rgSpec S d dh τ xh hdh) m).map (oTheta S d dh τ xh hdh m j)
      = (stdG (NIdx S d dh τ xh hdh m)).prod (stdG (Fin dh × Fin (m * dh))) := by
  have h1 := stdG_map_comp (A := DIdx (rgSpec S d dh τ xh hdh) m)
    (B := NIdx S d dh τ xh hdh m ⊕ (Fin dh × Fin (m * dh))) (oSel_injective S d dh τ xh hdh m j)
  have hsel : Measurable (fun (x : DIdx (rgSpec S d dh τ xh hdh) m → ℝ)
      (ι : NIdx S d dh τ xh hdh m ⊕ (Fin dh × Fin (m * dh))) => x (oSel S d dh τ xh hdh m j ι)) :=
    measurable_pi_iff.2 fun ι => measurable_pi_apply _
  have hsplit : MeasurePreserving
      (MeasurableEquiv.sumPiEquivProdPi (fun _ : NIdx S d dh τ xh hdh m ⊕ (Fin dh × Fin (m * dh)) => ℝ))
      (stdG (NIdx S d dh τ xh hdh m ⊕ (Fin dh × Fin (m * dh))))
      ((stdG (NIdx S d dh τ xh hdh m)).prod (stdG (Fin dh × Fin (m * dh)))) :=
    measurePreserving_sumPiEquivProdPi (X := fun _ : NIdx S d dh τ xh hdh m ⊕ (Fin dh × Fin (m * dh)) => ℝ)
      (fun _ => gaussianReal 0 1)
  have e : oTheta S d dh τ xh hdh m j
      = (MeasurableEquiv.sumPiEquivProdPi (fun _ : NIdx S d dh τ xh hdh m ⊕ (Fin dh × Fin (m * dh)) => ℝ)) ∘
        (fun (x : DIdx (rgSpec S d dh τ xh hdh) m → ℝ) (ι : NIdx S d dh τ xh hdh m ⊕ (Fin dh × Fin (m * dh))) =>
          x (oSel S d dh τ xh hdh m j ι)) := by
    funext W
    rfl
  rw [e, ← Measure.map_map hsplit.measurable hsel]
  have hd : denseLaw (rgSpec S d dh τ xh hdh) m = stdG (DIdx (rgSpec S d dh τ xh hdh) m) := rfl
  rw [hd, h1, hsplit.map_eq]

/-- The weights rebuilt from the entries outside W_O (W_O set to zero). -/
def extO (R : NIdx S d dh τ xh hdh m → ℝ) : DIdx (rgSpec S d dh τ xh hdh) m → ℝ :=
  fun a => if h : ((a.1 : Fin (d + 4)) : ℕ) = d + 3 then 0 else R ⟨a, h⟩

lemma extO_oTheta (j : Fin m) (W : DIdx (rgSpec S d dh τ xh hdh) m → ℝ) :
    extO S d dh τ xh hdh m (oTheta S d dh τ xh hdh m j W).1 = maskO W := by
  funext a
  unfold extO maskO oTheta
  split_ifs <;> rfl

lemma continuous_extO : Continuous (extO S d dh τ xh hdh m) := by
  refine continuous_pi fun a => ?_
  unfold extO
  split_ifs
  · exact continuous_const
  · exact continuous_apply _

/-- The attention output as a function of the entries outside W_O. -/
def oX (R : NIdx S d dh τ xh hdh m → ℝ) : Fin S × Fin (m * dh) → ℝ :=
  fun pi => oF (extO S d dh τ xh hdh m R) pi.1 pi.2

lemma continuous_qkvRows (j : Fin m) :
    Continuous (fun W : DIdx (rgSpec S d dh τ xh hdh) m → ℝ => qkvRows (bvars (rgSpec S d dh τ xh hdh) m W (d + 4 * S) j)) := by
  refine continuous_pi fun a => continuous_pi fun p => continuous_pi fun b => ?_
  have e : ∀ W' : DIdx (rgSpec S d dh τ xh hdh) m → ℝ, qkvRows (bvars (rgSpec S d dh τ xh hdh) m W' (d + 4 * S) j) a p b
      = bvars (rgSpec S d dh τ xh hdh) m W' (d + 4 * S) j
          ⟨d + (a : ℕ) * S + p, by
            have h1 := p.isLt
            have h2 : (a : ℕ) * S ≤ 2 * S := Nat.mul_le_mul_right S (by omega)
            omega⟩ b := fun W' => rfl
  have e2 := fun W' : DIdx (rgSpec S d dh τ xh hdh) m → ℝ => rg_qkv W' a a.isLt p (K := d + 4 * S) (by omega) j b
  simp_rw [e, e2]
  unfold rgX rgE
  refine (continuous_finsetSum _ fun i _ => Continuous.mul ?_ ?_).mul continuous_const
  · exact continuous_apply _
  · refine continuous_finsetSum _ fun c _ => continuous_const.mul (Continuous.mul ?_ continuous_const)
    exact continuous_finsetSum _ fun q _ => continuous_apply _

lemma continuous_oF (p : Fin S) (i : Fin (m * dh)) :
    Continuous (fun W : DIdx (rgSpec S d dh τ xh hdh) m → ℝ => oF W p i) := by
  unfold oF
  have h := continuous_qkvRows S d dh τ xh hdh m (finProdFinEquiv.symm i).1
  exact continuous_headOut τ ((continuous_apply 0).comp h) ((continuous_apply 1).comp h)
    ((continuous_apply 2).comp h) p _

lemma continuous_oX : Continuous (oX S d dh τ xh hdh m) :=
  continuous_pi fun pi => (continuous_oF S d dh τ xh hdh m pi.1 pi.2).comp (continuous_extO S d dh τ xh hdh m)

/-- **The output rows of head j are fresh rows on the attention output.** -/
lemma ro_rows (j : Fin m) (W : DIdx (rgSpec S d dh τ xh hdh) m → ℝ) :
    outRows (bvars (rgSpec S d dh τ xh hdh) m W (d + 4 * S) j)
      = fun p b => yRows (oTheta S d dh τ xh hdh m j W).2 (oX S d dh τ xh hdh m (oTheta S d dh τ xh hdh m j W).1) (b, p) := by
  funext p b
  show bvars (rgSpec S d dh τ xh hdh) m W (d + 4 * S) j ⟨d + 3 * S + p, by omega⟩ b = _
  rw [rg_y]
  unfold yRows oX
  rw [extO_oTheta, oF_maskO, div_eq_mul_one_div]
  rfl

end Joint


/-! ### The limit -/

open scoped MatrixOrder in
lemma kronK_posSemidef {ι : Type*} [Fintype ι] [DecidableEq ι] {S : ℕ} {K : Matrix (Fin S) (Fin S) ℝ}
    (hK : K.PosSemidef) : (kronK (ι := ι) K).PosSemidef := by
  obtain ⟨y, hy⟩ := CStarAlgebra.nonneg_iff_eq_star_mul_self.mp hK.nonneg
  have e : kronK (ι := ι) K = bdMat (ι := ι) (fun p c => y c p) * (bdMat (ι := ι) (fun p c => y c p)).transpose := by
    funext x x'
    rw [bdMat_gram]
    unfold kronK
    rw [hy]
    rfl
  rw [e]
  exact posSemidef_mul_transpose _

section Limit

variable (S d dh : ℕ) (τ : ℝ) (xh : Fin S → Fin d → ℝ) (hdh : 0 < dh)

/-- The output Gram block statistic (1/dh) Σ_c o_pc o_qc of one block's head output. -/
def gO (p q : Fin S) (r : Fin (d + 4 * S) → Fin dh → ℝ) : ℝ :=
  (∑ c, headOut S dh τ (qkvRows r 0) (qkvRows r 1) (qkvRows r 2) p c
      * headOut S dh τ (qkvRows r 0) (qkvRows r 1) (qkvRows r 2) q c) / dh

/-- **The limit output kernel**: the master-theorem limit of the empirical Gram (1/n)⟨o_p, o_q⟩ of the attention
    outputs. -/
def Ko : Matrix (Fin S) (Fin S) ℝ := fun p q => blockLimit (rgSpec S d dh τ xh hdh) (d + 4 * S) (gO S d dh τ p q)

lemma plx_gO (p q : Fin S) : ∃ (L : ℝ) (k : ℕ), PseudoLipschitz (blockFlat (gO S d dh τ p q)) L k := by
  have hrow : ∀ (a : Fin 3) (p' : Fin S) (c : Fin dh), PLx (fun v : Fin ((d + 4 * S) * dh) → ℝ =>
      qkvRows (fun t c => v (finProdFinEquiv (t, c))) a p' c) := fun a p' c => PLx.coord _
  have ho : ∀ (p' : Fin S) (c : Fin dh), PLx (fun v : Fin ((d + 4 * S) * dh) → ℝ =>
      headOut S dh τ (qkvRows (fun t c => v (finProdFinEquiv (t, c))) 0) (qkvRows (fun t c => v (finProdFinEquiv (t, c))) 1)
        (qkvRows (fun t c => v (finProdFinEquiv (t, c))) 2) p' c) := fun p' c =>
    plx_headOut τ _ _ _ (hrow 0) (hrow 1) (hrow 2) p' c
  have h := (PLx.sum Finset.univ fun c _ => (ho p c).mul (ho q c)).mul_const ((dh : ℝ)⁻¹)
  unfold blockFlat gO
  simp only [div_eq_mul_inv]
  exact h

variable {S d dh τ xh hdh}

/-- The normalised attention outputs as an S x n matrix. -/
def oA {m : ℕ} (W : DIdx (rgSpec S d dh τ xh hdh) m → ℝ) : Matrix (Fin S) (Fin (m * dh)) ℝ :=
  fun p i => oF W p i / Real.sqrt ((m * dh : ℕ) : ℝ)

/-- The empirical output Gram (1/n)⟨o_p, o_q⟩. -/
def gramO {m : ℕ} (W : DIdx (rgSpec S d dh τ xh hdh) m → ℝ) : Matrix (Fin S) (Fin S) ℝ := oA W * (oA W).transpose

lemma gramO_avg {m : ℕ} (W : DIdx (rgSpec S d dh τ xh hdh) m → ℝ) (p q : Fin S) :
    gramO W p q = (∑ j, gO S d dh τ p q (bvars (rgSpec S d dh τ xh hdh) m W (d + 4 * S) j)) / m := by
  unfold gramO
  rw [mul_apply]
  simp only [transpose_apply]
  unfold oA
  have e1 : ∀ i, oF W p i / Real.sqrt ((m * dh : ℕ) : ℝ) * (oF W q i / Real.sqrt ((m * dh : ℕ) : ℝ))
      = oF W p i * oF W q i / ((m * dh : ℕ) : ℝ) := fun i => by
    rw [div_mul_div_comm, Real.mul_self_sqrt (Nat.cast_nonneg _)]
  simp_rw [e1]
  rw [← Finset.sum_div, sum_hv]
  have e2 : ∀ (j : Fin m) (c : Fin dh), oF W p (finProdFinEquiv (j, c)) * oF W q (finProdFinEquiv (j, c))
      = headOut S dh τ (qkvRows (bvars (rgSpec S d dh τ xh hdh) m W (d + 4 * S) j) 0)
          (qkvRows (bvars (rgSpec S d dh τ xh hdh) m W (d + 4 * S) j) 1)
          (qkvRows (bvars (rgSpec S d dh τ xh hdh) m W (d + 4 * S) j) 2) p c
        * headOut S dh τ (qkvRows (bvars (rgSpec S d dh τ xh hdh) m W (d + 4 * S) j) 0)
          (qkvRows (bvars (rgSpec S d dh τ xh hdh) m W (d + 4 * S) j) 1)
          (qkvRows (bvars (rgSpec S d dh τ xh hdh) m W (d + 4 * S) j) 2) q c := fun j c => by
    unfold oF
    simp only [Equiv.symm_apply_apply]
  simp_rw [e2]
  unfold gO
  rw [← Finset.sum_div, div_div]
  push_cast
  ring

lemma gramO_cvp (p q : Fin S) :
    CvP (fun m => denseLaw (rgSpec S d dh τ xh hdh) m) (fun m W => gramO W p q) (Ko S d dh τ xh hdh p q) := by
  intro ε hε
  have h := block_master_free (rgSpec S d dh τ xh hdh) (rgSpec_blockPL S d dh τ xh hdh)
    (rgSpec_momentFree S d dh τ xh hdh) (d + 4 * S) (gO S d dh τ p q) (plx_gO S d dh τ p q) ε hε
  simp_rw [gramO_avg]
  exact h

lemma gramO_posSemidef {m : ℕ} (W : DIdx (rgSpec S d dh τ xh hdh) m → ℝ) : (gramO W).PosSemidef :=
  posSemidef_mul_transpose _

lemma Ko_posSemidef : (Ko S d dh τ xh hdh).PosSemidef := by
  haveI : ∀ m, IsProbabilityMeasure (denseLaw (rgSpec S d dh τ xh hdh) m) := fun m => denseLaw_prob _ m
  rw [posSemidef_iff_dotProduct_mulVec]
  refine ⟨?_, fun x => ?_⟩
  · funext p q
    show Ko S d dh τ xh hdh q p = Ko S d dh τ xh hdh p q
    unfold Ko
    congr 1
    funext r
    unfold gO
    congr 1
    exact Finset.sum_congr rfl fun c _ => mul_comm _ _
  · have hq : CvP (fun m => denseLaw (rgSpec S d dh τ xh hdh) m)
        (fun m W => star x ⬝ᵥ (gramO W *ᵥ x)) (star x ⬝ᵥ (Ko S d dh τ xh hdh *ᵥ x)) := by
      simp only [dotProduct, mulVec]
      exact CvP.finset_sum _ fun p _ => (CvP.const _).mul
        (CvP.finset_sum _ fun q _ => (gramO_cvp p q).mul (CvP.const _))
    exact CvP.nonneg hq fun m W => ((posSemidef_iff_dotProduct_mulVec.1 (gramO_posSemidef W)).2 x)

end Limit


section Main

variable {S d dh : ℕ} {τ : ℝ} {xh : Fin S → Fin d → ℝ} {hdh : 0 < dh}

/-- The output statistic of fresh rows Y indexed by (channel b, position p). -/
def outH (H : (Fin S → Fin dh → ℝ) → ℝ) (Y : Fin dh × Fin S → ℝ) : ℝ := H (fun p b => Y (b, p))

lemma continuous_outH {H : (Fin S → Fin dh → ℝ) → ℝ} (hH : Continuous H) : Continuous (outH H) :=
  hH.comp (continuous_pi fun p => continuous_pi fun b => continuous_apply _)

/-- The Gaussian expectation of H over output rows N(0, I ⊗ G). -/
def PhiO (H : (Fin S → Fin dh → ℝ) → ℝ) (G : Matrix (Fin S) (Fin S) ℝ) : ℝ :=
  ∫ y, H (fun p b => WithLp.ofLp y (b, p)) ∂(multivariateGaussian 0 (kronK (ι := Fin dh) G))

/-- The attention outputs as an array (position, coordinate). -/
def oFX {m : ℕ} (W : DIdx (rgSpec S d dh τ xh hdh) m → ℝ) : Fin S × Fin (m * dh) → ℝ := fun pi => oF W pi.1 pi.2

lemma continuous_yRows {ι : Type*} {d' n : ℕ} :
    Continuous (fun x : (ι × Fin n → ℝ) × (Fin d' × Fin n → ℝ) => yRows x.1 x.2) :=
  continuous_pi fun rc => by
    unfold yRows
    refine (continuous_finsetSum _ fun i _ => Continuous.mul ?_ ?_).div_const _
    · exact (continuous_apply (rc.1, i)).comp continuous_fst
    · exact (continuous_apply (rc.2, i)).comp continuous_snd

/-- The conditional expectation over the rows of W_O at given attention outputs. -/
def condX {n : ℕ} (H : (Fin S → Fin dh → ℝ) → ℝ) (X : Fin S × Fin n → ℝ) : ℝ :=
  ∫ Z, outH H (yRows Z X) ∂(stdG (Fin dh × Fin n))

lemma continuous_condX {n : ℕ} {H : (Fin S → Fin dh → ℝ) → ℝ} (hH : Continuous H) {B : ℝ} (hB : ∀ y, |H y| ≤ B) :
    Continuous (condX (n := n) H) := by
  haveI : IsProbabilityMeasure (stdG (Fin dh × Fin n)) := by unfold stdG; infer_instance
  unfold condX
  refine continuous_of_dominated (bound := fun _ => B) (fun X => ?_) (fun X => ?_) (integrable_const _)
    (Eventually.of_forall fun Z => ?_)
  · exact ((continuous_outH hH).comp (continuous_yRows.comp (continuous_id.prodMk continuous_const))).aestronglyMeasurable
  · exact Eventually.of_forall fun Z => by rw [Real.norm_eq_abs]; exact hB _
  · exact (continuous_outH hH).comp (continuous_yRows.comp (continuous_const.prodMk continuous_id))

lemma abs_condX_le {n : ℕ} {H : (Fin S → Fin dh → ℝ) → ℝ} {B : ℝ} (hB : ∀ y, |H y| ≤ B) (X : Fin S × Fin n → ℝ) :
    |condX H X| ≤ B := by
  haveI : IsProbabilityMeasure (stdG (Fin dh × Fin n)) := by unfold stdG; infer_instance
  unfold condX
  have := norm_integral_le_of_norm_le_const (μ := stdG (Fin dh × Fin n)) (f := fun Z => outH H (yRows Z X)) (C := B)
    (Eventually.of_forall fun Z => by rw [Real.norm_eq_abs]; exact hB _)
  simpa using this

/-- **Given the attention outputs, the output rows are N(0, I ⊗ G_o).** -/
lemma condX_oFX {m : ℕ} {H : (Fin S → Fin dh → ℝ) → ℝ} (hH : Continuous H) (W : DIdx (rgSpec S d dh τ xh hdh) m → ℝ) :
    condX H (oFX W) = PhiO H (gramO W) := by
  unfold condX PhiO
  simp_rw [yRows_eq]
  rw [integral_mulVec_stdG _ _ (continuous_outH hH).measurable]
  have e : bdMat (ι := Fin dh) (fun c i => oFX W (c, i) / Real.sqrt ((m * dh : ℕ) : ℝ))
      * (bdMat (ι := Fin dh) (fun c i => oFX W (c, i) / Real.sqrt ((m * dh : ℕ) : ℝ))).transpose
      = kronK (ι := Fin dh) (gramO W) := by
    funext x y
    rw [bdMat_gram]
    unfold kronK gramO
    rw [mul_apply]
    rfl
  rw [e]
  rfl

variable (S d dh τ xh hdh)

/-- **One head: the output statistic's expectation is the expectation of the conditional Gaussian integral.** -/
theorem ro_block_integral (m : ℕ) (j : Fin m) (H : (Fin S → Fin dh → ℝ) → ℝ) (hH : Continuous H) {B : ℝ}
    (hB : ∀ y, |H y| ≤ B) :
    ∫ W, H (outRows (bvars (rgSpec S d dh τ xh hdh) m W (d + 4 * S) j)) ∂(denseLaw (rgSpec S d dh τ xh hdh) m)
      = ∫ W, PhiO H (gramO W) ∂(denseLaw (rgSpec S d dh τ xh hdh) m) := by
  haveI : IsProbabilityMeasure (stdG (NIdx S d dh τ xh hdh m)) := by unfold stdG; infer_instance
  haveI : IsProbabilityMeasure (stdG (Fin dh × Fin (m * dh))) := by unfold stdG; infer_instance
  let F : (NIdx S d dh τ xh hdh m → ℝ) × (Fin dh × Fin (m * dh) → ℝ) → ℝ :=
    fun x => outH H (yRows x.2 (oX S d dh τ xh hdh m x.1))
  let C : (NIdx S d dh τ xh hdh m → ℝ) × (Fin dh × Fin (m * dh) → ℝ) → ℝ :=
    fun x => condX H (oX S d dh τ xh hdh m x.1)
  have hF : Continuous F := (continuous_outH hH).comp (continuous_yRows.comp
    (continuous_snd.prodMk ((continuous_oX S d dh τ xh hdh m).comp continuous_fst)))
  have hC : Continuous C := (continuous_condX hH hB).comp ((continuous_oX S d dh τ xh hdh m).comp continuous_fst)
  have hoX : ∀ W, oX S d dh τ xh hdh m (oTheta S d dh τ xh hdh m j W).1 = oFX W := fun W => by
    funext pi
    unfold oX oFX
    rw [extO_oTheta, oF_maskO]
  have e1 : ∀ W, H (outRows (bvars (rgSpec S d dh τ xh hdh) m W (d + 4 * S) j)) = F (oTheta S d dh τ xh hdh m j W) :=
    fun W => by rw [ro_rows]; rfl
  have e2 : ∀ W, PhiO H (gramO W) = C (oTheta S d dh τ xh hdh m j W) := fun W => by
    show _ = condX H (oX S d dh τ xh hdh m (oTheta S d dh τ xh hdh m j W).1)
    rw [hoX, condX_oFX hH]
  simp_rw [e1, e2]
  have hm := measurable_oTheta S d dh τ xh hdh m j
  rw [← integral_map hm.aemeasurable hF.aestronglyMeasurable, ← integral_map hm.aemeasurable hC.aestronglyMeasurable,
    ro_joint_law]
  have hiF : Integrable F ((stdG (NIdx S d dh τ xh hdh m)).prod (stdG (Fin dh × Fin (m * dh)))) :=
    Integrable.of_bound hF.aestronglyMeasurable B (Eventually.of_forall fun x => by
      rw [Real.norm_eq_abs]; exact hB _)
  have hiC : Integrable C ((stdG (NIdx S d dh τ xh hdh m)).prod (stdG (Fin dh × Fin (m * dh)))) :=
    Integrable.of_bound hC.aestronglyMeasurable B (Eventually.of_forall fun x => by
      rw [Real.norm_eq_abs]; exact abs_condX_le hB _)
  rw [integral_prod _ hiF, integral_prod _ hiC]
  simp only [C, integral_const, probReal_univ, one_smul]
  rfl

/-- **The output projection of the random-stream layer at initialisation, S positions, any stream kernel.** For a
    bounded continuous statistic H of one head's output rows y_p = W_O o_p whose block statistic is pseudo-Lipschitz, the
    master-theorem limit is E H(y) with y ~ N(0, I ⊗ K_o): per channel the output rows over the positions are Gaussian
    with covariance K_o, the master-theorem limit of the empirical Gram (1/n)⟨o_p, o_q⟩ of the attention outputs.
    No nondegeneracy hypothesis (K_o may be singular). -/
theorem rg_out_limit (H : (Fin S → Fin dh → ℝ) → ℝ) (hH : Continuous H) {B : ℝ} (hB0 : 0 ≤ B) (hB : ∀ y, |H y| ≤ B)
    (hPL : ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (blockFlat (fun r : Fin (d + 4 * S) → Fin dh → ℝ => H (outRows r))) L p) :
    blockLimit (rgSpec S d dh τ xh hdh) (d + 4 * S) (fun r => H (outRows r))
      = ∫ y, H (fun p b => WithLp.ofLp y (b, p)) ∂(multivariateGaussian 0 (kronK (ι := Fin dh) (Ko S d dh τ xh hdh))) := by
  haveI : ∀ m, IsProbabilityMeasure (denseLaw (rgSpec S d dh τ xh hdh) m) := fun m => denseLaw_prob _ m
  set L := blockLimit (rgSpec S d dh τ xh hdh) (d + 4 * S) (fun r => H (outRows r)) with hL
  have hcontJ : ∀ (m : ℕ) (j : Fin m), Continuous (fun W : DIdx (rgSpec S d dh τ xh hdh) m → ℝ =>
      H (outRows (bvars (rgSpec S d dh τ xh hdh) m W (d + 4 * S) j))) := by
    intro m j
    have e : (fun W : DIdx (rgSpec S d dh τ xh hdh) m → ℝ => H (outRows (bvars (rgSpec S d dh τ xh hdh) m W (d + 4 * S) j)))
        = (fun x : (NIdx S d dh τ xh hdh m → ℝ) × (Fin dh × Fin (m * dh) → ℝ) =>
            outH H (yRows x.2 (oX S d dh τ xh hdh m x.1))) ∘ oTheta S d dh τ xh hdh m j :=
      funext fun W => by simp only [Function.comp]; rw [ro_rows]; rfl
    rw [e]
    refine ((continuous_outH hH).comp (continuous_yRows.comp
      (continuous_snd.prodMk ((continuous_oX S d dh τ xh hdh m).comp continuous_fst)))).comp ?_
    exact (continuous_pi fun a => continuous_apply _).prodMk (continuous_pi fun x => continuous_apply _)
  have hbound : ∀ (m : ℕ) (W : DIdx (rgSpec S d dh τ xh hdh) m → ℝ),
      |(∑ j, H (outRows (bvars (rgSpec S d dh τ xh hdh) m W (d + 4 * S) j))) / m| ≤ B := by
    intro m W
    rcases Nat.eq_zero_or_pos m with h0 | hm
    · subst h0
      simpa using hB0
    · have hm' : (0 : ℝ) < m := by exact_mod_cast hm
      rw [abs_div, abs_of_pos hm', div_le_iff₀ hm']
      refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
      calc ∑ j, |H (outRows (bvars (rgSpec S d dh τ xh hdh) m W (d + 4 * S) j))| ≤ ∑ _j : Fin m, B :=
            Finset.sum_le_sum fun j _ => hB _
        _ = B * m := by simp [mul_comm]
  -- (1) the master theorem and bounded convergence
  have h1 : Tendsto (fun m : ℕ => ∫ W, (∑ j, H (outRows (bvars (rgSpec S d dh τ xh hdh) m W (d + 4 * S) j))) / m
      ∂(denseLaw (rgSpec S d dh τ xh hdh) m)) atTop (𝓝 L) := by
    refine integral_tendsto_of_cvp (fun m : ℕ => denseLaw (rgSpec S d dh τ xh hdh) m)
      (fun m W => (∑ j, H (outRows (bvars (rgSpec S d dh τ xh hdh) m W (d + 4 * S) j))) / m)
      (fun m => (Finset.measurable_sum _ fun j _ => (hcontJ m j).measurable).div_const _) hB0 hbound ?_
    intro ε hε
    exact block_master_free (rgSpec S d dh τ xh hdh) (rgSpec_blockPL S d dh τ xh hdh)
      (rgSpec_momentFree S d dh τ xh hdh) (d + 4 * S) (fun r => H (outRows r)) hPL ε hε
  -- (2) the conditional Gaussian integral converges: G_o → K_o and Lévy continuity
  have hPhi : Tendsto (fun m : ℕ => ∫ W, PhiO H (gramO W) ∂(denseLaw (rgSpec S d dh τ xh hdh) m)) atTop
      (𝓝 (PhiO H (Ko S d dh τ xh hdh))) := by
    have hH' : Continuous (fun y : Fin dh × Fin S → ℝ => H (fun p b => y (b, p))) := continuous_outH hH
    have hF : ContinuousWithinAt (fun v : Fin S × Fin S → ℝ => PhiO H (Matrix.of fun p q => v (p, q)))
        {v | (Matrix.of fun p q => v (p, q)).PosSemidef} (fun pq => Ko S d dh τ xh hdh pq.1 pq.2) := by
      refine continuousWithinAt_of_seq fun x hx hlim => ?_
      unfold PhiO
      refine gaussInt_tendsto (fun y : Fin dh × Fin S → ℝ => H (fun p b => y (b, p))) hH' (fun y => hB _)
        (fun n => kronK_posSemidef (hx n)) (kronK_posSemidef Ko_posSemidef) fun a b => ?_
      unfold kronK
      by_cases hab : a.1 = b.1
      · simp only [hab, if_true, Matrix.of_apply]
        exact tendsto_pi_nhds.1 hlim (a.2, b.2)
      · simp only [hab, if_false]
        exact tendsto_const_nhds
    have hcvp := CvP.comp_within (κ := Fin S × Fin S)
      (X := fun pq m (W : DIdx (rgSpec S d dh τ xh hdh) m → ℝ) => gramO W pq.1 pq.2)
      (a := fun pq => Ko S d dh τ xh hdh pq.1 pq.2) (fun pq => gramO_cvp pq.1 pq.2)
      (s := {v | (Matrix.of fun p q => v (p, q)).PosSemidef}) (fun m W => gramO_posSemidef W) _ hF
    refine integral_tendsto_of_cvp (fun m : ℕ => denseLaw (rgSpec S d dh τ xh hdh) m)
      (fun m W => PhiO H (gramO W)) (fun m => ?_) hB0 (fun m W => ?_) hcvp
    · have e : (fun W : DIdx (rgSpec S d dh τ xh hdh) m → ℝ => PhiO H (gramO W)) = fun W => condX H (oFX W) :=
        funext fun W => (condX_oFX hH W).symm
      rw [e]
      exact ((continuous_condX hH hB).comp (continuous_pi fun pi =>
        continuous_oF S d dh τ xh hdh m pi.1 pi.2)).measurable
    · rw [← condX_oFX hH W]
      exact abs_condX_le hB _
  have h2 : Tendsto (fun m : ℕ => ∫ W, (∑ j, H (outRows (bvars (rgSpec S d dh τ xh hdh) m W (d + 4 * S) j))) / m
      ∂(denseLaw (rgSpec S d dh τ xh hdh) m)) atTop (𝓝 (PhiO H (Ko S d dh τ xh hdh))) := by
    refine hPhi.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with m hm
    have hm' : (m : ℝ) ≠ 0 := by exact_mod_cast hm.ne'
    have hint : ∀ j : Fin m, Integrable (fun W : DIdx (rgSpec S d dh τ xh hdh) m → ℝ =>
        H (outRows (bvars (rgSpec S d dh τ xh hdh) m W (d + 4 * S) j))) (denseLaw (rgSpec S d dh τ xh hdh) m) := fun j =>
      Integrable.of_bound (hcontJ m j).aestronglyMeasurable B (Eventually.of_forall fun W => by
        rw [Real.norm_eq_abs]; exact hB _)
    rw [integral_div, integral_finsetSum _ fun j _ => hint j]
    simp_rw [ro_block_integral S d dh τ xh hdh m _ H hH hB]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
  exact tendsto_nhds_unique h1 h2

end Main

end TensorEngine.Blocks
