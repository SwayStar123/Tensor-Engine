import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Blocks.RandStream.Rows
import TensorEngine.Proofs.Blocks.RandStream.GramSchmidt

/-! The joint law of the random-stream rows and the block integral. -/

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs
open Limits (PseudoLipschitz)

section Joint

variable {dh : ℕ} (hdh : 0 < dh) (m : ℕ)

/-- The weight of the Gaussian array: (query/key, channel, stream coordinate) of head j. -/
def idxZ (j : Fin m) : Jt dh (m * dh) → DIdx (Rs dh hdh) m := fun x =>
  if x.1 = 0 then ⟨(Rs dh hdh).mat 2, finProdFinEquiv (j, x.2.1), x.2.2⟩
  else ⟨(Rs dh hdh).mat 4, finProdFinEquiv (j, x.2.1), x.2.2⟩

lemma idxZ_zero (j : Fin m) (b : Fin dh) (i : Fin (m * dh)) :
    idxZ hdh m j (0, b, i) = ⟨(Rs dh hdh).mat 2, finProdFinEquiv (j, b), i⟩ := by
  simp [idxZ]

lemma idxZ_one (j : Fin m) (b : Fin dh) (i : Fin (m * dh)) :
    idxZ hdh m j (1, b, i) = ⟨(Rs dh hdh).mat 4, finProdFinEquiv (j, b), i⟩ := by
  simp [idxZ]

lemma rs_mat2 : (((Rs dh hdh).mat 2 : Fin (Rs dh hdh).M) : ℕ) = 2 := rfl
lemma rs_mat4 : (((Rs dh hdh).mat 4 : Fin (Rs dh hdh).M) : ℕ) = 3 := rfl

lemma idxZ_injective (j : Fin m) : Function.Injective (idxZ hdh m j) := by
  rintro ⟨mq, b, i⟩ ⟨mq', b', i'⟩ h
  by_cases h0 : mq = 0 <;> by_cases h0' : mq' = 0
  · subst h0 h0'
    rw [idxZ_zero, idxZ_zero] at h
    simp only [Sigma.mk.inj_iff, heq_eq_eq, Prod.mk.injEq, EmbeddingLike.apply_eq_iff_eq] at h
    obtain ⟨h1, h2⟩ := Prod.mk.inj h.2
    have hb := (Prod.mk.inj (finProdFinEquiv.injective h1)).2
    simp [hb, h2]
  · subst h0
    rw [Fin.eq_one_of_ne_zero mq' h0'] at h
    rw [idxZ_zero, idxZ_one] at h
    have := congrArg (fun a : DIdx (Rs dh hdh) m => (a.1 : ℕ)) h
    simp only [rs_mat2 hdh, rs_mat4 hdh] at this
    omega
  · subst h0'
    rw [Fin.eq_one_of_ne_zero mq h0] at h
    rw [idxZ_zero, idxZ_one] at h
    have := congrArg (fun a : DIdx (Rs dh hdh) m => (a.1 : ℕ)) h
    simp only [rs_mat2 hdh, rs_mat4 hdh] at this
    omega
  · rw [Fin.eq_one_of_ne_zero mq h0, Fin.eq_one_of_ne_zero mq' h0'] at h
    rw [idxZ_one, idxZ_one] at h
    simp only [Sigma.mk.inj_iff, heq_eq_eq, Prod.mk.injEq, EmbeddingLike.apply_eq_iff_eq] at h
    obtain ⟨h1, h2⟩ := Prod.mk.inj h.2
    have hb := (Prod.mk.inj (finProdFinEquiv.injective h1)).2
    rw [Fin.eq_one_of_ne_zero mq h0, Fin.eq_one_of_ne_zero mq' h0']
    simp [hb, h2]

lemma rs_dI_pos (w : Fin (Rs dh hdh).M) : 0 < (Rs dh hdh).dI w := by
  show 0 < trDI 2 dh w
  unfold trDI
  split_ifs <;> omega

/-- The weights summed into the normalised coordinates of the joint array: the stream coordinates (p, i) and the
    selected Gaussian weights of head j. -/
def Tset (j : Fin m) : (Fin 2 × Fin (m * dh)) ⊕ Jt dh (m * dh) → Finset (DIdx (Rs dh hdh) m)
  | .inl (p, i) => (Finset.univ : Finset (Fin (m * (Rs dh hdh).dI ((Rs dh hdh).mat p)))).image
      (fun q => ⟨(Rs dh hdh).mat p, i, q⟩)
  | .inr x => {idxZ hdh m j x}

lemma Tset_inl_card (j : Fin m) (p : Fin 2) (i : Fin (m * dh)) :
    (Tset hdh m j (.inl (p, i))).card = m * (Rs dh hdh).dI ((Rs dh hdh).mat p) := by
  unfold Tset
  rw [Finset.card_image_of_injective _ (fun a b h => by
    simp only [Sigma.mk.inj_iff, heq_eq_eq] at h
    exact (Prod.mk.inj h.2).2)]
  simp

lemma Tset_card_pos (hm : 0 < m) (j : Fin m) (ι : (Fin 2 × Fin (m * dh)) ⊕ Jt dh (m * dh)) :
    0 < (Tset hdh m j ι).card := by
  rcases ι with ⟨p, i⟩ | x
  · rw [Tset_inl_card]
    exact Nat.mul_pos hm (rs_dI_pos hdh _)
  · simp [Tset]

lemma mat_val_stream (p : Fin 2) : (((Rs dh hdh).mat p : Fin (Rs dh hdh).M) : ℕ) = p := by
  fin_cases p <;> rfl

lemma idxZ_mat_val (j : Fin m) (x : Jt dh (m * dh)) :
    (((idxZ hdh m j x).1 : Fin (Rs dh hdh).M) : ℕ) = if x.1 = 0 then 2 else 3 := by
  unfold idxZ
  split_ifs
  · exact rs_mat2 hdh
  · exact rs_mat4 hdh

lemma Tset_disjoint (j : Fin m) (ι ι' : (Fin 2 × Fin (m * dh)) ⊕ Jt dh (m * dh)) (h : ι ≠ ι') :
    Disjoint (Tset hdh m j ι) (Tset hdh m j ι') := by
  rw [Finset.disjoint_left]
  intro a ha ha'
  rcases ι with ⟨p, i⟩ | x <;> rcases ι' with ⟨p', i'⟩ | x'
  · unfold Tset at ha ha'
    obtain ⟨q1, _, rfl⟩ := Finset.mem_image.1 ha
    obtain ⟨q2, _, h2⟩ := Finset.mem_image.1 ha'
    have hv := congrArg (fun a : DIdx (Rs dh hdh) m => (((a.1 : Fin (Rs dh hdh).M) : ℕ), ((a.2.1 : ℕ)))) h2
    simp only [mat_val_stream hdh, Prod.mk.injEq] at hv
    have hp : p = p' := Fin.ext hv.1.symm
    subst hp
    exact h (by rw [Sum.inl.injEq, Prod.mk.injEq]; exact ⟨rfl, Fin.ext hv.2.symm⟩)
  · unfold Tset at ha ha'
    obtain ⟨q1, _, rfl⟩ := Finset.mem_image.1 ha
    rw [Finset.mem_singleton] at ha'
    have h1 := congrArg (fun a : DIdx (Rs dh hdh) m => ((a.1 : Fin (Rs dh hdh).M) : ℕ)) ha'
    simp only [mat_val_stream hdh, idxZ_mat_val] at h1
    have := p.isLt
    split_ifs at h1 <;> omega
  · unfold Tset at ha ha'
    obtain ⟨q1, _, rfl⟩ := Finset.mem_image.1 ha'
    rw [Finset.mem_singleton] at ha
    have h1 := congrArg (fun a : DIdx (Rs dh hdh) m => ((a.1 : Fin (Rs dh hdh).M) : ℕ)) ha
    simp only [mat_val_stream hdh, idxZ_mat_val] at h1
    have := p'.isLt
    split_ifs at h1 <;> omega
  · unfold Tset at ha ha'
    rw [Finset.mem_singleton] at ha ha'
    exact h (by rw [Sum.inr.injEq]; exact idxZ_injective hdh m j (ha.symm.trans ha'))

lemma xvec_eq_sum (W : DIdx (Rs dh hdh) m → ℝ) (p : Fin 2) (i : Fin (m * dh)) :
    xvec hdh m W p i = (∑ q : Fin (m * (Rs dh hdh).dI ((Rs dh hdh).mat p)), W ⟨(Rs dh hdh).mat p, i, q⟩)
      / Real.sqrt ((m * (Rs dh hdh).dI ((Rs dh hdh).mat p) : ℕ) : ℝ) := by
  unfold xvec
  rw [rs_stream hdh m W p _ _]
  have hrow : (finProdFinEquiv ((finProdFinEquiv.symm i).1, (finProdFinEquiv.symm i).2) :
      Fin (m * (Rs dh hdh).dO ((Rs dh hdh).mat p))) = i :=
    Fin.ext (by simp only [finProdFinEquiv_apply_val, Equiv.apply_symm_apply]; exact Nat.mod_add_div _ _)
  refine congrArg (· / _) (Finset.sum_congr rfl fun q _ => ?_)
  rw [hrow]

/-- The stream coordinates and the selected Gaussian weights of head j. -/
def Theta (j : Fin m) (W : DIdx (Rs dh hdh) m → ℝ) :
    (Fin 2 × Fin (m * dh) → ℝ) × (Jt dh (m * dh) → ℝ) :=
  (fun pi => xvec hdh m W pi.1 pi.2, fun x => W (idxZ hdh m j x))

lemma Theta_eq (hm : 0 < m) (j : Fin m) (W : DIdx (Rs dh hdh) m → ℝ) :
    Theta hdh m j W = MeasurableEquiv.sumPiEquivProdPi (fun _ : (Fin 2 × Fin (m * dh)) ⊕ Jt dh (m * dh) => ℝ)
      (fun ι => (∑ a ∈ Tset hdh m j ι, W a) / Real.sqrt (Tset hdh m j ι).card) := by
  refine Prod.ext (funext fun pi => ?_) (funext fun x => ?_)
  · obtain ⟨p, i⟩ := pi
    show xvec hdh m W p i = (∑ a ∈ Tset hdh m j (.inl (p, i)), W a) / Real.sqrt (Tset hdh m j (.inl (p, i))).card
    rw [Tset_inl_card, xvec_eq_sum]
    congr 1
    unfold Tset
    rw [Finset.sum_image (fun a _ b _ h => by
      simp only [Sigma.mk.inj_iff, heq_eq_eq] at h
      exact (Prod.mk.inj h.2).2)]
  · show W (idxZ hdh m j x) = (∑ a ∈ Tset hdh m j (.inr x), W a) / Real.sqrt (Tset hdh m j (.inr x)).card
    simp [Tset]

/-- **The stream coordinates and the Gaussian weights of a head are independent iid N(0, 1) arrays.** -/
theorem rs_joint_law (hm : 0 < m) (j : Fin m) :
    (denseLaw (Rs dh hdh) m).map (Theta hdh m j)
      = (stdG (Fin 2 × Fin (m * dh))).prod (stdG (Jt dh (m * dh))) := by
  have h1 := map_sel_sum_var (A := DIdx (Rs dh hdh) m) (ι := (Fin 2 × Fin (m * dh)) ⊕ Jt dh (m * dh))
    (Tset hdh m j) (Tset_card_pos hdh m hm j) (Tset_disjoint hdh m j)
  have hflat : Measurable (fun (x : DIdx (Rs dh hdh) m → ℝ) (ι : (Fin 2 × Fin (m * dh)) ⊕ Jt dh (m * dh)) =>
      (∑ a ∈ Tset hdh m j ι, x a) / Real.sqrt (Tset hdh m j ι).card) :=
    measurable_pi_iff.2 fun ι => (Finset.measurable_sum _ fun a _ => measurable_pi_apply a).div_const _
  have hsplit : MeasurePreserving
      (MeasurableEquiv.sumPiEquivProdPi (fun _ : (Fin 2 × Fin (m * dh)) ⊕ Jt dh (m * dh) => ℝ))
      (stdG ((Fin 2 × Fin (m * dh)) ⊕ Jt dh (m * dh))) ((stdG (Fin 2 × Fin (m * dh))).prod (stdG (Jt dh (m * dh)))) :=
    measurePreserving_sumPiEquivProdPi (X := fun _ : (Fin 2 × Fin (m * dh)) ⊕ Jt dh (m * dh) => ℝ)
      (fun _ => gaussianReal 0 1)
  have e : Theta hdh m j = (MeasurableEquiv.sumPiEquivProdPi (fun _ : (Fin 2 × Fin (m * dh)) ⊕ Jt dh (m * dh) => ℝ)) ∘
      (fun (x : DIdx (Rs dh hdh) m → ℝ) (ι : (Fin 2 × Fin (m * dh)) ⊕ Jt dh (m * dh)) =>
        (∑ a ∈ Tset hdh m j ι, x a) / Real.sqrt (Tset hdh m j ι).card) := by
    funext W
    exact Theta_eq hdh m hm j W
  rw [e, ← Measure.map_map hsplit.measurable hflat]
  have hd : denseLaw (Rs dh hdh) m = stdG (DIdx (Rs dh hdh) m) := rfl
  rw [hd, h1, hsplit.map_eq]

/-- The two stream vectors of a stream-coordinate array. -/
def xs {n : ℕ} (X : Fin 2 × Fin n → ℝ) : Fin 2 → Fin n → ℝ := ![fun i => X (0, i), fun i => X (1, i)]

/-- The query and key rows (positions 0, 1) of a block of the program. -/
def qkRows (r : Fin 9 → Fin dh → ℝ) : (Fin 2 → Fin dh → ℝ) × (Fin 2 → Fin dh → ℝ) :=
  (fun p b => r ⟨2 + (p : ℕ), by omega⟩ b, fun p b => r ⟨4 + (p : ℕ), by omega⟩ b)

lemma rs_rows (j : Fin m) (W : DIdx (Rs dh hdh) m → ℝ) :
    qkRows (bvars (Rs dh hdh) m W 9 j) = rowsFrom (Theta hdh m j W).2 (xs (Theta hdh m j W).1) := by
  have hx : ∀ p : Fin 2, xs (Theta hdh m j W).1 p = xvec hdh m W p := by
    intro p
    fin_cases p <;> rfl
  refine Prod.ext (funext fun p => funext fun b => ?_) (funext fun p => funext fun b => ?_)
  · fin_cases p
    · show bvars (Rs dh hdh) m W 9 j ⟨2, by omega⟩ b = rowOf _ _
      rw [rs_q0 hdh m W j b]
      unfold rowOf
      rw [hx]
      simp only [Theta, idxZ_zero]
      rfl
    · show bvars (Rs dh hdh) m W 9 j ⟨3, by omega⟩ b = rowOf _ _
      rw [rs_q1 hdh m W j b]
      unfold rowOf
      rw [hx]
      simp only [Theta, idxZ_zero]
      rfl
  · fin_cases p
    · show bvars (Rs dh hdh) m W 9 j ⟨4, by omega⟩ b = rowOf _ _
      rw [rs_k0 hdh m W j b]
      unfold rowOf
      rw [hx]
      simp only [Theta, idxZ_one]
      rfl
    · show bvars (Rs dh hdh) m W 9 j ⟨5, by omega⟩ b = rowOf _ _
      rw [rs_k1 hdh m W j b]
      unfold rowOf
      rw [hx]
      simp only [Theta, idxZ_one]
      rfl

lemma continuous_xs {n : ℕ} (p : Fin 2) (i : Fin n) : Continuous (fun X : Fin 2 × Fin n → ℝ => xs X p i) := by
  fin_cases p <;> exact continuous_apply _

lemma continuous_rowsFrom {n : ℕ} :
    Continuous (fun x : (Jt dh n → ℝ) × (Fin 2 × Fin n → ℝ) => rowsFrom x.1 (xs x.2)) := by
  refine Continuous.prodMk ?_ ?_
  · refine continuous_pi fun p => continuous_pi fun b => ?_
    unfold rowOf
    refine Continuous.div_const (continuous_finsetSum _ fun i _ => Continuous.mul ?_ ?_) _
    · exact (continuous_apply _).comp continuous_fst
    · exact (continuous_xs p i).comp continuous_snd
  · refine continuous_pi fun p => continuous_pi fun b => ?_
    unfold rowOf
    refine Continuous.div_const (continuous_finsetSum _ fun i _ => Continuous.mul ?_ ?_) _
    · exact (continuous_apply _).comp continuous_fst
    · exact (continuous_xs p i).comp continuous_snd

lemma measurable_Theta (j : Fin m) : Measurable (Theta hdh m j) := by
  refine Measurable.prodMk ?_ ?_
  · refine measurable_pi_iff.2 fun pi => ?_
    show Measurable fun W : DIdx (Rs dh hdh) m → ℝ => xvec hdh m W pi.1 pi.2
    simp_rw [xvec_eq_sum]
    exact (Finset.measurable_sum _ fun q _ =>
      measurable_pi_apply (⟨(Rs dh hdh).mat pi.1, pi.2, q⟩ : DIdx (Rs dh hdh) m)).div_const _
  · exact measurable_pi_iff.2 fun x => measurable_pi_apply (idxZ hdh m j x)

/-- **One block of the random-stream program: stream coordinates outside, Gaussian coordinates inside.** -/
theorem rs_block_integral (hm : 0 < m) (j : Fin m)
    (H : (Fin 2 → Fin dh → ℝ) × (Fin 2 → Fin dh → ℝ) → ℝ) (hH : Continuous H) {B : ℝ} (hB : ∀ y, |H y| ≤ B) :
    ∫ W, H (qkRows (bvars (Rs dh hdh) m W 9 j)) ∂(denseLaw (Rs dh hdh) m)
      = ∫ X, ∫ Z, H (rowsFrom Z (xs X)) ∂(stdG (Jt dh (m * dh))) ∂(stdG (Fin 2 × Fin (m * dh))) := by
  haveI : IsProbabilityMeasure (stdG (Fin 2 × Fin (m * dh))) := by unfold stdG; infer_instance
  haveI : IsProbabilityMeasure (stdG (Jt dh (m * dh))) := by unfold stdG; infer_instance
  let G : (Fin 2 × Fin (m * dh) → ℝ) × (Jt dh (m * dh) → ℝ) → ℝ := fun x => H (rowsFrom x.2 (xs x.1))
  have hG : Continuous G := hH.comp (continuous_rowsFrom.comp (continuous_snd.prodMk continuous_fst))
  have e : ∀ W, H (qkRows (bvars (Rs dh hdh) m W 9 j)) = G (Theta hdh m j W) := fun W => by
    rw [rs_rows hdh m j W]
  simp_rw [e]
  rw [← integral_map (measurable_Theta hdh m j).aemeasurable hG.aestronglyMeasurable,
    show denseLaw (Rs dh hdh) m = stdG (DIdx (Rs dh hdh) m) from rfl]
  rw [show (stdG (DIdx (Rs dh hdh) m)) = denseLaw (Rs dh hdh) m from rfl, rs_joint_law hdh m hm j]
  have hi : Integrable G ((stdG (Fin 2 × Fin (m * dh))).prod (stdG (Jt dh (m * dh)))) :=
    Integrable.of_bound hG.aestronglyMeasurable B (Eventually.of_forall fun x => by
      rw [Real.norm_eq_abs]; exact hB _)
  exact integral_prod _ hi

end Joint

end TensorEngine.Blocks
