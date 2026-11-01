/- Swapping the latent coordinates of input-channel copies preserves every assembled Gaussian hat. -/
import TensorEngine.Proofs.Blocks.CDCZdotChol
import TensorEngine.Proofs.Blocks.CDCRecursionLaw

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Blocks.CDC

open Programs Programs.GenX

variable {C : Type} [DecidableEq C] {D : ℕ} (S : Spec C D)

/-- Coefficient of one latent Gaussian coordinate in an assembled hat. -/
def hatWeight {K : ℕ} (k : Fin K) (a : Fin D) (j : Fin (K * (D * D))) : ℝ :=
  ∑ b ∈ inputChannels S k,
    cholRec (cls (eMat S.blocks) (eTr S.blocks))
      (GenX.gramG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (K * (D * D))
        (thetaStarG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (eψ S.blocks)
          (K * (D * D)) (K * (D * D)))) (subIndex k a b) j

lemma blockHat_eq_sum {K : ℕ} (k : Fin K) (a : Fin D) (ξ : Fin (K * (D * D)) → ℝ) :
    blockHat S k a ξ = ∑ j, hatWeight S k a j * ξ j := by
  unfold blockHat squareHat hatG mv hatWeight
  rw [Finset.sum_comm]
  simp only [Finset.sum_mul]

/-- A latent coordinate occurs only in the matching input-channel submatrix. -/
lemma hatWeight_subIndex {K : ℕ} (k t : Fin K) (a c b : Fin D)
    (hb : b.val < S.blocks.inD t) :
    hatWeight S k a ⟨subIndex t c b, subIndex_lt t.isLt c b⟩ =
      if cls S.mat S.tr t = cls S.mat S.tr k ∧ c = a then
        cholRec (cls (eMat S.blocks) (eTr S.blocks))
          (GenX.gramG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (K * (D * D))
            (thetaStarG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (eψ S.blocks)
              (K * (D * D)) (K * (D * D)))) (subIndex k a b) (subIndex t c b)
      else 0 := by
  let Γ := GenX.gramG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (K * (D * D))
    (thetaStarG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (eψ S.blocks)
      (K * (D * D)) (K * (D * D)))
  change (∑ d ∈ inputChannels S k,
    cholRec (cls (eMat S.blocks) (eTr S.blocks)) Γ (subIndex k a d) (subIndex t c b)) = _
  by_cases h : cls S.mat S.tr t = cls S.mat S.tr k ∧ c = a
  · rw [ite_eq_left h]
    have hbk : b ∈ inputChannels S k := by
      rw [mem_inputChannels]
      rwa [← (dims_of_cls S h.1).2]
    apply sum_eq_single b
    · intro d _ hdb
      apply cholRec_eq_zero_of_ne
      intro he
      have hd := (ecls_subIndex S t k c b a d).mp he
      exact hdb hd.2.2.symm
    · intro hn
      exact (hn hbk).elim
  · rw [ite_eq_right h]
    apply sum_eq_zero
    intro d _
    apply cholRec_eq_zero_of_ne
    intro he
    have hd := (ecls_subIndex S t k c b a d).mp he
    exact h ⟨hd.1, hd.2.1⟩

/-- All active input-channel copies at one earlier instruction have equal hat coefficients. -/
theorem hatWeight_input_eq (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K : ℕ} (k t : Fin K) (a c b b' : Fin D) (ha : a.val < S.blocks.outD k)
    (hb : b.val < S.blocks.inD t) (hb' : b'.val < S.blocks.inD t) :
    hatWeight S k a ⟨subIndex t c b, subIndex_lt t.isLt c b⟩ =
      hatWeight S k a ⟨subIndex t c b', subIndex_lt t.isLt c b'⟩ := by
  rw [hatWeight_subIndex S k t a c b hb, hatWeight_subIndex S k t a c b' hb']
  split_ifs with hc
  · obtain ⟨hcls, hca⟩ := hc
    subst c
    have hbk : b.val < S.blocks.inD k := by rwa [← (dims_of_cls S hcls).2]
    have hbk' : b'.val < S.blocks.inD k := by rwa [← (dims_of_cls S hcls).2]
    by_cases htk : (t : ℕ) ≤ k
    · rw [← pg_star_chol (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eψ S.blocks)
          (jointPL_eφ S.blocks hPL) (subIndex_lt k.isLt a b) ((subIndex_strictMono a b).monotone htk),
        ← pg_star_chol (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eψ S.blocks)
          (jointPL_eφ S.blocks hPL) (subIndex_lt k.isLt a b') ((subIndex_strictMono a b').monotone htk)]
      exact pg_chol_channels_eq S hPL hMF k.isLt htk a a b b' ha ha hbk hbk'
    · rw [cholRec_gt _ _ ((subIndex_strictMono a b) (lt_of_not_ge htk)),
        cholRec_gt _ _ ((subIndex_strictMono a b') (lt_of_not_ge htk))]
  · rfl

/-- Exchange two independent Gaussian innovations contributing to one assembled hat. -/
def hatSwap {K : ℕ} (t : Fin K) (c b b' : Fin D) : Equiv.Perm (Fin (K * (D * D))) :=
  Equiv.swap ⟨subIndex t c b, subIndex_lt t.isLt c b⟩ ⟨subIndex t c b', subIndex_lt t.isLt c b'⟩

lemma sum_mul_swap {J : Type*} [Fintype J] [DecidableEq J] (w ξ : J → ℝ) (i j : J)
    (h : w i = w j) :
    (∑ x, w x * ξ (Equiv.swap i j x)) = ∑ x, w x * ξ x := by
  have hw (x : J) : w (Equiv.swap i j x) = w x := by
    by_cases hxi : x = i
    · subst x
      simpa only [Equiv.swap_apply_left] using h.symm
    · by_cases hxj : x = j
      · subst x
        simpa only [Equiv.swap_apply_right] using h
      · rw [Equiv.swap_apply_of_ne_of_ne hxi hxj]
  have he := Equiv.sum_comp (Equiv.swap i j) (fun x => w x * ξ x)
  simpa only [hw] using he

/-- Every actual assembled Gaussian hat is unchanged by an input-channel latent swap. -/
theorem blockHat_hatSwap (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K : ℕ} (k t : Fin K) (a c b b' : Fin D) (ha : a.val < S.blocks.outD k)
    (hb : b.val < S.blocks.inD t) (hb' : b'.val < S.blocks.inD t)
    (ξ : Fin (K * (D * D)) → ℝ) :
    blockHat S k a (ξ ∘ hatSwap t c b b') = blockHat S k a ξ := by
  rw [blockHat_eq_sum, blockHat_eq_sum]
  exact sum_mul_swap (hatWeight S k a) ξ _ _ (hatWeight_input_eq S hPL hMF k t a c b b' ha hb hb')

#print axioms hatWeight_input_eq
#print axioms blockHat_hatSwap

end TensorEngine.Blocks.CDC
