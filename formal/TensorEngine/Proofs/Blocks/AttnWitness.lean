/- Nondegeneracy witness for the per-head attention program: two positions with deterministic orthogonal inputs.
   The block vectors (Q_0, Q_1, K_0, K_1, V_0, V_1 of head j) are then EXACTLY iid N(0, 1) across heads and
   coordinates at every width, so the head average of a test function is a row average of an iid Gaussian array,
   the master theorem's limit is a Gaussian expectation over one head, and the per-head softmax weight is not
   uniform in the limit. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AttentionLimit.Softmax
import TensorEngine.Proofs.Blocks.Iid
import TensorEngine.Proofs.Blocks.PLx

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs
open Limits (PseudoLipschitz)

variable {D : ℕ} (S : Spec D)

/-- The first k vectors of the program run to K vectors are the program run to k vectors. -/
lemma bvars_restrict (m : ℕ) (Wd : DIdx S m → ℝ) {k K : ℕ} (h : k ≤ K) :
    (fun j (c : Fin k) => bvars S m Wd K j (Fin.castLE h c)) = bvars S m Wd k := by
  induction K, h using Nat.le_induction with
  | base => rfl
  | succ K hK ih =>
      funext j c
      have hc : ∀ p, (Fin.castLE p c : Fin (K + 1)) = Fin.castSucc (Fin.castLE hK c) := fun p => rfl
      rw [hc]
      show Fin.snoc (α := fun _ => Fin D → ℝ) (bvars S m Wd K j) _ (Fin.castSucc (Fin.castLE hK c)) = _
      rw [Fin.snoc_castSucc]
      exact congrFun (congrFun ih j) c

/-- Vector t of the program is the executed op on the first t vectors. -/
lemma bvars_col (m : ℕ) (Wd : DIdx S m → ℝ) {t K : ℕ} (ht : t < K) (j : Fin m) :
    bvars S m Wd K j ⟨t, ht⟩ = bnext S m Wd (bvars S m Wd t) j := by
  have h : bvars S m Wd K j (Fin.castLE (Nat.succ_le_of_lt ht) (Fin.last t))
      = bvars S m Wd (t + 1) j (Fin.last t) :=
    congrFun (congrFun (bvars_restrict S m Wd (Nat.succ_le_of_lt ht)) j) (Fin.last t)
  refine h.trans ?_
  show Fin.snoc (α := fun _ => Fin D → ℝ) (bvars S m Wd t j) _ (Fin.last t) = _
  rw [Fin.snoc_last]


/-- The matrix of vector t: queries (t < 2), keys (2 ≤ t < 4), values (4 ≤ t). -/
def attnWitMat (k : ℕ) : Fin 3 := if k < 2 then 0 else if k < 4 then 1 else 2

/-- Two positions, deterministic orthogonal inputs x_p(c) = √dh [c = p] (mean square 1), dense dh-block matrices
    W_Q, W_K, W_V: the vectors Q_0, Q_1, K_0, K_1, V_0, V_1 (instructions 0..5). -/
abbrev attnWit (dh : ℕ) (hdh : 2 ≤ dh) : Spec dh :=
  Spec.mk' 3 (fun _ => dh) (fun _ => dh) attnWitMat (fun _ => false) (fun _ => 1)
    (fun k _ _ b => if k < 6 then (if (b : ℕ) = k % 2 then Real.sqrt dh else 0) else 0)
    (fun _ _ _ => 0) (by omega) (fun _ => le_rfl) (fun _ => le_rfl)

/-- Vector t of the witness at head j, channel b: a normalised sum of m weights of its row of the matrix. -/
lemma attnWit_row (dh : ℕ) (hdh : 2 ≤ dh) (m : ℕ) (hm : 0 < m) (Wd : DIdx (attnWit dh hdh) m → ℝ) {t : ℕ}
    (ht : t < 6) (j : Fin m) (b : Fin dh) :
    bvars (attnWit dh hdh) m Wd 6 j ⟨t, ht⟩ b
      = (∑ j' : Fin m, Wd ⟨attnWitMat t, finProdFinEquiv (j, b), finProdFinEquiv (j', ⟨t % 2, (by show t % 2 < dh; omega)⟩)⟩)
        / Real.sqrt m := by
  rw [bvars_col _ m Wd ht j]
  unfold bnext
  simp only [Bool.false_eq_true, if_false]
  have hb : (b : ℕ) < dh := b.isLt
  unfold readOut
  rw [dif_pos hb]
  change Ops.linear (1 / Real.sqrt ((m * dh : ℕ) : ℝ)) (wblk Wd (attnWitMat t))
    (flatIn m dh (binp (attnWit dh hdh) m (bvars (attnWit dh hdh) m Wd t))) (finProdFinEquiv (j, ⟨b, hb⟩)) = _
  rw [Ops.linear_apply, sum_flat, Finset.sum_mul]
  have hx : ∀ (j' : Fin m) (c : Fin dh), flatIn (D := dh) m dh
      (binp (attnWit dh hdh) m (bvars (attnWit dh hdh) m Wd t)) (finProdFinEquiv (j', c))
      = if (c : ℕ) = t % 2 then Real.sqrt dh else 0 := by
    intro j' c
    rw [flatIn_flat le_rfl]
    simp [binp, ht]
  have hs : ∀ j' : Fin m, ∑ c : Fin dh, wblk Wd (attnWitMat t) (finProdFinEquiv (j, b)) (finProdFinEquiv (j', c))
      * flatIn (D := dh) m dh (binp (attnWit dh hdh) m (bvars (attnWit dh hdh) m Wd t)) (finProdFinEquiv (j', c))
      = Wd ⟨attnWitMat t, finProdFinEquiv (j, b), finProdFinEquiv (j', ⟨t % 2, (by show t % 2 < dh; omega)⟩)⟩
        * Real.sqrt dh := by
    intro j'
    simp_rw [hx]
    rw [Finset.sum_eq_single (⟨t % 2, (by show t % 2 < dh; omega)⟩ : Fin dh)]
    · simp [wblk]
    · intro c _ hc
      have : (c : ℕ) ≠ t % 2 := fun h => hc (Fin.ext h)
      simp [this]
    · intro h
      exact absurd (Finset.mem_univ _) h
  simp_rw [← Finset.sum_mul]
  rw [show (⟨(b : ℕ), hb⟩ : Fin dh) = b from Fin.eta b hb]
  simp_rw [hs]
  rw [← Finset.sum_mul]
  have hdh' : (0 : ℝ) < dh := by exact_mod_cast (by omega : 0 < dh)
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  push_cast
  rw [Real.sqrt_mul hm'.le]
  have h1 : 0 < Real.sqrt dh := Real.sqrt_pos.2 hdh'
  have h2 : 0 < Real.sqrt m := Real.sqrt_pos.2 hm'
  field_simp


/-- The weight (head j, vector t, channel b, column j') the head's row sum is made of. -/
def attnPhi (dh : ℕ) (hdh : 2 ≤ dh) (m : ℕ) : Fin m × Fin 6 × Fin dh × Fin m → DIdx (attnWit dh hdh) m :=
  fun x => ⟨attnWitMat x.2.1, finProdFinEquiv (x.1, x.2.2.1),
    finProdFinEquiv (x.2.2.2, ⟨(x.2.1 : ℕ) % 2, (by show (x.2.1 : ℕ) % 2 < dh; omega)⟩)⟩

lemma attnPhi_injective (dh : ℕ) (hdh : 2 ≤ dh) (m : ℕ) : Function.Injective (attnPhi dh hdh m) := by
  rintro ⟨j, t, b, j'⟩ ⟨j2, t2, b2, j2'⟩ h
  simp only [attnPhi, Sigma.mk.inj_iff, heq_eq_eq, Prod.mk.injEq, EmbeddingLike.apply_eq_iff_eq] at h
  obtain ⟨hw, ⟨hj, hb⟩, ⟨hj', hc⟩⟩ := h
  have hc' : (t : ℕ) % 2 = (t2 : ℕ) % 2 := congrArg Fin.val hc
  have hw' : (attnWitMat t : ℕ) = attnWitMat t2 := congrArg Fin.val hw
  have ht : t = t2 := by
    apply Fin.ext
    have := t.isLt
    have := t2.isLt
    unfold attnWitMat at hw'
    split_ifs at hw' <;> simp at hw' <;> omega
  subst ht hj hb hj'
  rfl


/-- The entries of the dense family that head j's vector (t, b) = index q sums over (m of them). -/
def attnT (dh : ℕ) (hdh : 2 ≤ dh) (m : ℕ) (i : Fin m × Fin (6 * dh)) : Finset (DIdx (attnWit dh hdh) m) :=
  Finset.univ.image fun j' => attnPhi dh hdh m (i.1, (finProdFinEquiv.symm i.2).1, (finProdFinEquiv.symm i.2).2, j')

lemma attnT_card (dh : ℕ) (hdh : 2 ≤ dh) (m : ℕ) (i : Fin m × Fin (6 * dh)) : (attnT dh hdh m i).card = m := by
  unfold attnT
  rw [Finset.card_image_of_injective _ (fun a b h => by
    have := attnPhi_injective dh hdh m h
    simpa using this)]
  simp

lemma attnT_disjoint (dh : ℕ) (hdh : 2 ≤ dh) (m : ℕ) (i i' : Fin m × Fin (6 * dh)) (h : i ≠ i') :
    Disjoint (attnT dh hdh m i) (attnT dh hdh m i') := by
  rw [Finset.disjoint_left]
  intro a ha ha'
  unfold attnT at ha ha'
  obtain ⟨j1, _, rfl⟩ := Finset.mem_image.1 ha
  obtain ⟨j2, _, h2⟩ := Finset.mem_image.1 ha'
  have := attnPhi_injective dh hdh m h2
  simp only [Prod.mk.injEq] at this
  obtain ⟨hj, ht, hb, _⟩ := this
  apply h
  refine Prod.ext hj.symm ?_
  apply finProdFinEquiv.symm.injective
  exact Prod.ext ht.symm hb.symm

/-- The row array of the witness: row j (head j), entry q = (vector, channel). -/
def attnRows (dh : ℕ) (hdh : 2 ≤ dh) (m : ℕ) (Wd : DIdx (attnWit dh hdh) m → ℝ) : Fin m → Fin (6 * dh) → ℝ :=
  fun j q => (∑ a ∈ attnT dh hdh m (j, q), Wd a) / Real.sqrt m

lemma measurable_attnRows (dh : ℕ) (hdh : 2 ≤ dh) (m : ℕ) : Measurable (attnRows dh hdh m) :=
  measurable_pi_iff.2 fun j => measurable_pi_iff.2 fun q =>
    (Finset.measurable_sum _ fun a _ => measurable_pi_apply a).div_const _

/-- The head array of the witness is an iid N(0, 1) array: m heads x 6 dh coordinates. -/
theorem attnRows_law (dh : ℕ) (hdh : 2 ≤ dh) (m : ℕ) (hm : 0 < m) :
    (denseLaw (attnWit dh hdh) m).map (attnRows dh hdh m) = Limits.weightLaw m (6 * dh) := by
  have h1 := map_sel_sum (A := DIdx (attnWit dh hdh) m) (ι := Fin m × Fin (6 * dh)) m hm (attnT dh hdh m)
    (attnT_card dh hdh m) (attnT_disjoint dh hdh m)
  have hflat : Measurable (fun (x : DIdx (attnWit dh hdh) m → ℝ) (i : Fin m × Fin (6 * dh)) =>
      (∑ a ∈ attnT dh hdh m i, x a) / Real.sqrt m) :=
    measurable_pi_iff.2 fun i => (Finset.measurable_sum _ fun a _ => measurable_pi_apply a).div_const _
  have hcurry : Measurable (fun (x : Fin m × Fin (6 * dh) → ℝ) (i : Fin m) (l : Fin (6 * dh)) => x (i, l)) :=
    measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun l => measurable_pi_apply _
  have e : attnRows dh hdh m = (fun (x : Fin m × Fin (6 * dh) → ℝ) (i : Fin m) (l : Fin (6 * dh)) => x (i, l)) ∘
      (fun (x : DIdx (attnWit dh hdh) m → ℝ) (i : Fin m × Fin (6 * dh)) =>
        (∑ a ∈ attnT dh hdh m i, x a) / Real.sqrt m) := rfl
  rw [e, ← Measure.map_map hcurry hflat]
  have hd : denseLaw (attnWit dh hdh) m = stdG (DIdx (attnWit dh hdh) m) := rfl
  rw [hd, h1, stdG_nested]


lemma attnWit_bvars (dh : ℕ) (hdh : 2 ≤ dh) (m : ℕ) (hm : 0 < m) (Wd : DIdx (attnWit dh hdh) m → ℝ) (j : Fin m)
    (t : Fin 6) (b : Fin dh) :
    bvars (attnWit dh hdh) m Wd 6 j t b = attnRows dh hdh m Wd j (finProdFinEquiv (t, b)) := by
  have h := attnWit_row dh hdh m hm Wd t.isLt j b
  simp only [Fin.eta] at h
  rw [h]
  unfold attnRows attnT
  simp only [Equiv.symm_apply_apply]
  congr 1
  rw [Finset.sum_image (fun a _ b _ h => by
    have := attnPhi_injective dh hdh m h
    simpa using this)]
  rfl

/-- The head average of a test function of the witness is the row average of the iid array. -/
lemma attnWit_avg (dh : ℕ) (hdh : 2 ≤ dh) (m : ℕ) (hm : 0 < m) (Wd : DIdx (attnWit dh hdh) m → ℝ)
    (f : (Fin 6 → Fin dh → ℝ) → ℝ) :
    (∑ j, f (bvars (attnWit dh hdh) m Wd 6 j)) / m = (∑ j, blockFlat f (attnRows dh hdh m Wd j)) / m := by
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  unfold blockFlat
  congr 1
  funext t b
  exact attnWit_bvars dh hdh m hm Wd j t b

/-- The head average converges (in probability) to the Gaussian expectation over ONE head: the LLN for the iid
    rows (`Programs.lln_rows`) transported to the dense weights. -/
theorem attnWit_cvp (dh : ℕ) (hdh : 2 ≤ dh) (f : (Fin 6 → Fin dh → ℝ) → ℝ)
    (hf : ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (blockFlat f) L p) (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun m => denseLaw (attnWit dh hdh) m
      {Wd | ε ≤ |(∑ j, f (bvars (attnWit dh hdh) m Wd 6 j)) / m - ∫ ξ, blockFlat f ξ ∂(stdPi (6 * dh))|})
      atTop (𝓝 0) := by
  obtain ⟨L, p, hf⟩ := hf
  have hl := lln_rows hf ε hε
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hl
    (Eventually.of_forall fun n => zero_le) ?_
  filter_upwards [eventually_gt_atTop 0] with m hm
  have := Measure.le_map_apply (μ := denseLaw (attnWit dh hdh) m) (measurable_attnRows dh hdh m).aemeasurable
    {E : Fin m → Fin (6 * dh) → ℝ | ε ≤ |(∑ i, blockFlat f (E i)) / m - ∫ ξ, blockFlat f ξ ∂(stdPi (6 * dh))|}
  rw [attnRows_law dh hdh m hm] at this
  refine le_trans (le_of_eq ?_) this
  congr 1
  ext Wd
  simp only [Set.mem_setOf_eq, Set.mem_preimage]
  rw [attnWit_avg dh hdh m hm Wd f]


lemma attnWit_blockPL (dh : ℕ) (hdh : 2 ≤ dh) : BlockPL (attnWit dh hdh) := by
  intro k
  refine ⟨fun b => ?_, ⟨0, 0, pl_const 0⟩⟩
  exact PLx.const _

lemma attnWit_momentFree (dh : ℕ) (hdh : 2 ≤ dh) : BlockMomentFree (attnWit dh hdh) := by
  intro k m m' u b
  rfl

/-- **The master theorem's limit of the witness is the Gaussian expectation over one head.** -/
theorem attnWit_blockLimit (dh : ℕ) (hdh : 2 ≤ dh) (f : (Fin 6 → Fin dh → ℝ) → ℝ)
    (hf : ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (blockFlat f) L p) :
    blockLimit (attnWit dh hdh) 6 f = ∫ ξ, blockFlat f ξ ∂(stdPi (6 * dh)) := by
  haveI : ∀ m, IsProbabilityMeasure (denseLaw (attnWit dh hdh) m) := fun m => denseLaw_prob _ m
  refine prob_limit_unique (fun m => denseLaw (attnWit dh hdh) m)
    (fun m Wd => (∑ j, f (bvars (attnWit dh hdh) m Wd 6 j)) / m) ?_ (fun ε hε => attnWit_cvp dh hdh f hf ε hε)
  intro ε hε
  exact block_master_free (attnWit dh hdh) (attnWit_blockPL dh hdh) (attnWit_momentFree dh hdh) 6 f hf ε hε


/-- Head weights with the executed ops: the softmax over the two positions of the scores `Ops.contract τ` of the
    queries (rows 0, 1) against the keys (rows 2, 3). -/
def attnW (dh : ℕ) (τ : ℝ) (r : Fin 6 → Fin dh → ℝ) : Fin 2 → Fin 2 → ℝ :=
  Ops.causalSoftmax (Ops.contract τ ![r 0, r 1] ![r 2, r 3])

/-- The test function: how far the weight of position 1 on key 0 is from uniform, squared. -/
def attnTest (dh : ℕ) (τ : ℝ) : (Fin 6 → Fin dh → ℝ) → ℝ := fun r => (attnW dh τ r 1 0 - 1 / 2) ^ 2

lemma plx_attnTest (dh : ℕ) (τ : ℝ) : PLx (blockFlat (attnTest dh τ)) := by
  have hs : ∀ k : Fin 2, PLx (fun v : Fin (6 * dh) → ℝ =>
      (∑ c : Fin dh, v (finProdFinEquiv ((1 : Fin 6), c)) * v (finProdFinEquiv (![2, 3] k, c))) * τ) := fun k =>
    PLx.mul_const (PLx.sum _ fun c _ => (PLx.coord _).mul (PLx.coord _)) τ
  have hw : PLx (fun v : Fin (6 * dh) → ℝ => blockFlat (fun r => attnW dh τ r 1 0) v) := by
    have := PLx.comp_lip (g := fun s : Fin 2 → ℝ => Ops.causalSoftmaxRow (1 : Fin 2) s 0)
      (s := fun k v => (∑ c : Fin dh, v (finProdFinEquiv ((1 : Fin 6), c)) * v (finProdFinEquiv (![2, 3] k, c))) * τ)
      2 (fun u u' => AttnNet.softmaxRow_lip 1 0 u' u) hs
    convert this using 2
    rename_i v
    unfold blockFlat attnW
    have h : Ops.contract τ ![fun c => v (finProdFinEquiv ((0 : Fin 6), c)), fun c => v (finProdFinEquiv ((1 : Fin 6), c))]
        ![fun c => v (finProdFinEquiv ((2 : Fin 6), c)), fun c => v (finProdFinEquiv ((3 : Fin 6), c))] 1
        = fun k => (∑ c : Fin dh, v (finProdFinEquiv ((1 : Fin 6), c)) * v (finProdFinEquiv (![2, 3] k, c))) * τ := by
      funext k
      rw [Ops.contract_apply]
      fin_cases k <;> rfl
    simp only [Ops.causalSoftmax]
    rw [h]
  have := (hw.const_mul (-1)).add (PLx.const (1 / 2))
  have h2 := (hw.add (PLx.const (-(1 / 2)))).mul (hw.add (PLx.const (-(1 / 2))))
  convert h2 using 2
  rename_i v
  unfold blockFlat attnTest
  ring


/-- Rows at which head 0 sees query 1 and key 0 aligned in channel 0: the score of key 0 is τ, of key 1 is 0. -/
def attnR0 (dh : ℕ) (hdh : 2 ≤ dh) : Fin 6 → Fin dh → ℝ :=
  fun t c => if (t = 1 ∨ t = 2) ∧ (c : ℕ) = 0 then 1 else 0

lemma attnR0_sum2 (dh : ℕ) (hdh : 2 ≤ dh) :
    ∑ c : Fin dh, attnR0 dh hdh 1 c * attnR0 dh hdh 2 c = 1 := by
  rw [Finset.sum_eq_single (⟨0, by omega⟩ : Fin dh)]
  · simp [attnR0]
  · intro c _ hc
    have : (c : ℕ) ≠ 0 := fun h => hc (Fin.ext h)
    simp [attnR0, this]
  · intro h
    exact absurd (Finset.mem_univ _) h

lemma attnR0_sum3 (dh : ℕ) (hdh : 2 ≤ dh) :
    ∑ c : Fin dh, attnR0 dh hdh 1 c * attnR0 dh hdh 3 c = 0 := by
  refine Finset.sum_eq_zero fun c _ => ?_
  simp [attnR0]

lemma attnW_R0 (dh : ℕ) (hdh : 2 ≤ dh) (τ : ℝ) :
    attnW dh τ (attnR0 dh hdh) 1 0 = Real.exp τ / (Real.exp τ + 1) := by
  have hs : Ops.contract τ ![attnR0 dh hdh 0, attnR0 dh hdh 1] ![attnR0 dh hdh 2, attnR0 dh hdh 3] 1
      = fun k : Fin 2 => if k = 0 then τ else 0 := by
    funext k
    rw [Ops.contract_apply]
    fin_cases k
    · have := attnR0_sum2 dh hdh
      simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Fin.zero_eta, Fin.mk_one, if_true] at this ⊢
      simp [this]
    · have := attnR0_sum3 dh hdh
      simp only [Matrix.cons_val_zero, Matrix.cons_val_one] at this ⊢
      simp [this]
  unfold attnW
  simp only [Ops.causalSoftmax]
  rw [hs, Ops.causalSoftmaxRow_eq]
  have h1 : ((0 : Fin 2) ≤ 1) := by decide
  simp only [h1, if_true, Fin.sum_univ_two]
  simp
  
/-- Gaussian measures charge every nonempty open set. -/
lemma openPos_stdPi (k : ℕ) : (stdPi k).IsOpenPosMeasure := by
  haveI : (gaussianReal 0 1).IsOpenPosMeasure :=
    ⟨fun U hU hne h0 => (hU.measure_ne_zero volume hne) (gaussianReal_absolutelyContinuous' 0 one_ne_zero h0)⟩
  unfold stdPi
  infer_instance

/-- The head-weight test function is not a.e. zero for `τ ≠ 0`: its Gaussian expectation is positive. -/
theorem attnTest_integral_pos (dh : ℕ) (hdh : 2 ≤ dh) {τ : ℝ} (hτ : τ ≠ 0) :
    0 < ∫ ξ, blockFlat (attnTest dh τ) ξ ∂(stdPi (6 * dh)) := by
  obtain ⟨L, p, hpl⟩ := plx_attnTest dh τ
  have := openPos_stdPi (6 * dh)
  let x : Fin (6 * dh) → ℝ := fun i => attnR0 dh hdh (finProdFinEquiv.symm i).1 (finProdFinEquiv.symm i).2
  have hx : blockFlat (attnTest dh τ) x = (Real.exp τ / (Real.exp τ + 1) - 1 / 2) ^ 2 := by
    have h : (fun (t : Fin 6) (c : Fin dh) => x (finProdFinEquiv (t, c))) = attnR0 dh hdh := by
      funext t c
      simp only [x, Equiv.symm_apply_apply]
    unfold blockFlat attnTest
    rw [h, attnW_R0]
  have hne : (Real.exp τ / (Real.exp τ + 1) - 1 / 2) ^ 2 ≠ 0 := by
    have hpos : 0 < Real.exp τ + 1 := by positivity
    have : Real.exp τ / (Real.exp τ + 1) - 1 / 2 = (Real.exp τ - 1) / (2 * (Real.exp τ + 1)) := by
      field_simp
      ring
    rw [this]
    have h1 : Real.exp τ - 1 ≠ 0 := by
      intro h
      have : Real.exp τ = Real.exp 0 := by rw [Real.exp_zero]; linarith
      exact hτ (Real.exp_injective this)
    positivity
  exact integral_pos_of_integrable_nonneg_nonzero (μ := stdPi (6 * dh)) (x := x) hpl.continuous
    (Limits.integrable_pi_gaussian hpl (fun _ => 1))
    (fun v => by unfold blockFlat attnTest; positivity) (hx ▸ hne)

/-- Nondegeneracy witness for the per-head attention block program with fixed head dimension `dh`: the limit of the
    averaged head-weight test statistic is a strictly positive Gaussian expectation (the head weights do not
    concentrate on the uniform value 1/2) for every logit scale `τ ≠ 0`. -/
theorem attnWit_limit_pos (dh : ℕ) (hdh : 2 ≤ dh) {τ : ℝ} (hτ : τ ≠ 0) :
    0 < blockLimit (attnWit dh hdh) 6 (attnTest dh τ) := by
  rw [attnWit_blockLimit dh hdh _ (plx_attnTest dh τ)]
  exact attnTest_integral_pos dh hdh hτ

end TensorEngine.Blocks
