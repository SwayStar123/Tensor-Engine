/- Gaussian covariance transport under a symmetry of the actual limit input. -/
import TensorEngine.Proofs.Blocks.CDCZdotHatSwap
import TensorEngine.Proofs.Blocks.CDCClassFunction

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Blocks.CDC

open Programs Programs.GenX

/-- An input invariant under swapping two Gaussian coordinates has equal covariance with them. -/
lemma integral_coord_swap {n : ℕ} (i j : Fin n) {F : (Fin n → ℝ) → ℝ}
    (hF : Continuous F) (h : ∀ ξ, F (ξ ∘ Equiv.swap i j) = F ξ) :
    (∫ ξ, ξ i * F ξ ∂stdPi n) = ∫ ξ, ξ j * F ξ ∂stdPi n := by
  have hm : Measurable (fun ξ : Fin n → ℝ => ξ ∘ Equiv.swap i j) :=
    measurable_pi_iff.mpr fun _ => measurable_pi_apply _
  have hmap : (stdPi n).map (fun ξ : Fin n → ℝ => ξ ∘ Equiv.swap i j) = stdPi n :=
    pi_map_comp_inj (Equiv.swap i j) (Equiv.swap i j).injective
  have hi := integral_map (μ := stdPi n) hm.aemeasurable ((continuous_apply i).mul hF).aestronglyMeasurable
  rw [hmap] at hi
  simpa only [Pi.mul_apply, Function.comp_apply, Equiv.swap_apply_left, h] using hi

variable {C : Type} [DecidableEq C] {D : ℕ} (S : Spec C D)

/-- The actual scalar input of an original instruction in one CDC channel. -/
def actualInput {K : ℕ} (k : Fin K) (b : Fin D)
    (ξ : Fin (K * (D * D)) → ℝ) : ℝ :=
  inputTest S k k.isLt.le (S.history (S.inputClass k) (blockZ S.blocks K ξ) b)

/-- The actual scalar history cannot detect a permutation within one hat's latent inputs. -/
lemma history_hatSwap (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K : ℕ} (cl : C) (d : Fin D) (hd : d.val < S.size cl)
    (t : Fin K) (c b b' : Fin D) (hb : b.val < S.blocks.inD t)
    (hb' : b'.val < S.blocks.inD t) (ξ : Fin (K * (D * D)) → ℝ) :
    S.history cl (blockZ S.blocks K (ξ ∘ hatSwap t c b b')) d =
      S.history cl (blockZ S.blocks K ξ) d := by
  apply history_congr_of_blockHat S hPL hMF cl d hd
  intro k hk
  apply blockHat_hatSwap S hPL hMF k t d c b b' _ hb hb'
  rw [outD_eq_size_outputClass, hk]
  exact hd

lemma actualInput_hatSwap (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K : ℕ} (k t : Fin K) (d c b b' : Fin D) (hd : d.val < S.blocks.inD k)
    (hb : b.val < S.blocks.inD t) (hb' : b'.val < S.blocks.inD t)
    (ξ : Fin (K * (D * D)) → ℝ) :
    actualInput S k d (ξ ∘ hatSwap t c b b') = actualInput S k d ξ := by
  unfold actualInput
  rw [history_hatSwap S hPL hMF (S.inputClass k) d
    (by rwa [inD_eq_size_inputClass] at hd) t c b b' hb hb']

/-- Two current output channels have identical covariance with corresponding opposite-use
    innovations. This is derived from symmetry of the actual limit input, not assumed. -/
theorem cxU_output_eq (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K : ℕ} (k t : Fin K) (a a' b : Fin D)
    (ha : a.val < S.blocks.outD k) (ha' : a'.val < S.blocks.outD k)
    (hb : b.val < S.blocks.inD k)
    (hat : a.val < S.blocks.inD t) (hat' : a'.val < S.blocks.inD t) :
    cxU (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (eψ S.blocks)
      (K * (D * D)) (K * (D * D)) (subIndex k a b) (subIndex t b a) =
    cxU (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (eψ S.blocks)
      (K * (D * D)) (K * (D * D)) (subIndex k a' b) (subIndex t b a') := by
  let θ := thetaStarG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks)
    (eψ S.blocks) (K * (D * D)) (K * (D * D))
  let F := fun ξ : Fin (K * (D * D)) → ℝ =>
    inpM (eσ S.blocks) (eφ S.blocks) θ (K * (D * D)) (subIndex k a b)
      (zG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks)
        (K * (D * D)) θ ξ)
  have hf (ξ : Fin (K * (D * D)) → ℝ) :
      F ξ = (1 / Real.sqrt (S.size (S.source (S.mat k)))) * actualInput S k b ξ := by
    dsimp [F]
    simp only [subIndex]
    exact embedded_input S hMF k.isLt a b ha hb θ _
  have hswap (ξ : Fin (K * (D * D)) → ℝ) :
      F (ξ ∘ hatSwap t b a a') = F ξ := by
    rw [hf, hf, actualInput_hatSwap S hPL hMF k t b b a a' hb hat hat']
  have hcont : Continuous F :=
    (locPL_inp_zGM (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks)
      (jointPL_eφ S.blocks hPL) θ (subIndex k a b)).continuous_at₀
  have heq := integral_coord_swap
    (⟨subIndex t b a, subIndex_lt t.isLt b a⟩ : Fin (K * (D * D)))
    (⟨subIndex t b a', subIndex_lt t.isLt b a'⟩ : Fin (K * (D * D))) hcont hswap
  unfold cxU
  simp_rw [eg_fin _ (subIndex_lt t.isLt b a), eg_fin _ (subIndex_lt t.isLt b a')]
  change (∫ ξ, ξ ⟨subIndex t b a, _⟩ * F ξ ∂stdPi _) = _
  rw [heq]
  apply integral_congr_ae
  filter_upwards [] with ξ
  congr 1
  rw [hf]
  symm
  simp only [subIndex]
  exact embedded_input S hMF k.isLt a' b ha' hb θ _

/-- Compressed coefficients are independent of the selected active current output channel. -/
theorem directionCoeff_output_eq (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K : ℕ} (k : Fin K) (t : Fin k) (a a' : Fin D)
    (ha : a.val < S.blocks.outD k) (ha' : a'.val < S.blocks.outD k)
    (hop : cls S.mat S.tr t = oppClass S.mat S.tr k) :
    directionCoeff S k a t = directionCoeff S k a' t := by
  unfold directionCoeff
  refine Finset.sum_congr rfl fun b hb => ?_
  apply cxU_output_eq S hPL hMF k ⟨t, t.isLt.trans k.isLt⟩ a a' b ha ha'
    ((mem_inputChannels S k b).mp hb)
  · simpa only [(dims_of_opp S hop).2] using ha
  · simpa only [(dims_of_opp S hop).2] using ha'

#print axioms integral_coord_swap
#print axioms cxU_output_eq
#print axioms directionCoeff_output_eq

end TensorEngine.Blocks.CDC
