/- The actual CDC correction satisfies the source-scaled scalar regression normal equations. -/
import TensorEngine.Proofs.Blocks.CDCZdotCov
import TensorEngine.Proofs.Blocks.CDCZdotFunctional
import TensorEngine.Proofs.Blocks.CDCScalarHat

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Blocks.CDC

open Programs Programs.GenX

variable {C : Type} [DecidableEq C] {D : ℕ} (S : Spec C D)

/-- The source-normalized scalar input evaluated on an actual class history. -/
def scalarInputAt {K : ℕ} (k : Fin K) (b : Fin D)
    (ξ : Fin (K * (D * D)) → ℝ) : ℝ :=
  scalarInput S K k (S.history (S.inputClass k) (blockZ S.blocks K ξ) b)

lemma scalarInputAt_eq {K : ℕ} (k : Fin K) (b : Fin D)
    (ξ : Fin (K * (D * D)) → ℝ) :
    scalarInputAt S k b ξ =
      (1 / Real.sqrt (S.size (S.source (S.mat k)))) * actualInput S k b ξ := by
  simp only [scalarInputAt, scalarInput, dif_pos k.isLt, actualInput]

lemma inputM_eq_scalarInputAt (hMF : BlockMomentFree S.blocks) {K : ℕ}
    (k : Fin K) (a b : Fin D) (ha : a.val < S.blocks.outD k)
    (hb : b.val < S.blocks.inD k) (ξ : Fin (K * (D * D)) → ℝ) :
    inpM (eσ S.blocks) (eφ S.blocks)
      (thetaStarG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (eψ S.blocks)
        (K * (D * D)) (K * (D * D)))
      (K * (D * D)) (subIndex k a b)
      (zG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks)
        (K * (D * D))
        (thetaStarG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (eψ S.blocks)
          (K * (D * D)) (K * (D * D))) ξ) = scalarInputAt S k b ξ := by
  rw [scalarInputAt_eq]
  simp only [subIndex]
  exact embedded_input S hMF k.isLt a b ha hb _ _

lemma scalarInputAt_pl (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K : ℕ} (k : Fin K) (b : Fin D) (hb : b.val < S.blocks.inD k) :
    ∃ L p, Limits.PseudoLipschitz (scalarInputAt S k b) L p := by
  let θ := thetaStarG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks)
    (eψ S.blocks) (K * (D * D)) (K * (D * D))
  have hz : (0 : ℕ) < S.blocks.outD k := by
    rw [outD_eq_size_outputClass]
    exact S.size_pos _
  obtain ⟨L, p, h⟩ := (locPL_inp_zGM (eMat S.blocks) (eTr S.blocks) (eσ S.blocks)
    (eφ S.blocks) (jointPL_eφ S.blocks hPL) θ (subIndex k ⟨0, S.hD⟩ b)).pl_at
  refine ⟨L, p, ?_⟩
  convert h using 1
  funext ξ
  exact (inputM_eq_scalarInputAt S hMF k ⟨0, S.hD⟩ b hz hb ξ).symm

lemma integrable_coord_scalarInputAt (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K : ℕ} (k : Fin K) (b : Fin D) (hb : b.val < S.blocks.inD k)
    (i : Fin (K * (D * D))) :
    Integrable (fun ξ => ξ i * scalarInputAt S k b ξ) (stdPi (K * (D * D))) := by
  obtain ⟨L, p, h⟩ := scalarInputAt_pl S hPL hMF k b hb
  exact integrable_coord_mul_pl i h

lemma cxU_eq_scalarInputAt (hMF : BlockMomentFree S.blocks) {K : ℕ}
    (k t : Fin K) (a b c d : Fin D) (ha : a.val < S.blocks.outD k)
    (hb : b.val < S.blocks.inD k) :
    cxU (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (eψ S.blocks)
      (K * (D * D)) (K * (D * D)) (subIndex k a b) (subIndex t c d) =
      ∫ ξ, ξ ⟨subIndex t c d, subIndex_lt t.isLt c d⟩ * scalarInputAt S k b ξ
        ∂stdPi (K * (D * D)) := by
  unfold cxU
  simp_rw [eg_fin _ (subIndex_lt t.isLt c d), inputM_eq_scalarInputAt S hMF k a b ha hb]

lemma outputClass_of_opp {t k : ℕ} (hop : cls S.mat S.tr t = oppClass S.mat S.tr k) :
    S.outputClass t = S.inputClass k := by
  obtain ⟨hm, ht⟩ := (Programs.cls_eq_opp_iff S.mat S.tr).mp hop
  simp only [Spec.outputClass, Spec.inputClass, hm]
  cases htk : S.tr k <;> cases htt : S.tr t <;> simp_all

/-- A covariance of the assembled hat with the current source-normalized input. -/
def hatInputCov {K : ℕ} (k t : Fin K) : ℝ :=
  classLimit S K (S.inputClass k) (fun r => hatTest S t r * scalarInput S K k r)

lemma integral_blockHat_scalarInputAt (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K : ℕ} (t k : Fin K) (b : Fin D)
    (hb : b.val < S.blocks.inD k) (hclass : S.outputClass t = S.inputClass k) :
    (∫ ξ, blockHat S t b ξ * scalarInputAt S k b ξ ∂stdPi (K * (D * D))) =
      hatInputCov S k t := by
  have hbsize : b.val < S.size (S.inputClass k) := by
    rwa [inD_eq_size_inputClass] at hb
  have hbt : b.val < S.blocks.outD t := by
    rw [outD_eq_size_outputClass, hclass]
    exact hbsize
  have hp := (hatTest_pl S hPL hMF t).mul (scalarInput_pl S hPL hMF K k)
  unfold hatInputCov
  rw [classLimit_of_channel hPL hMF K (S.inputClass k) ⟨b.val, hbsize⟩ _ hp]
  have hbcast : Fin.castLE (S.size_le (S.inputClass k))
      (⟨b.val, hbsize⟩ : Fin (S.size (S.inputClass k))) = b := Fin.ext rfl
  simp only [blockLimit, channelTest, hbcast]
  apply integral_congr_ae
  filter_upwards [] with ξ
  rw [blockHat_eq_hatTest S hPL hMF t b hbt ξ, hclass]
  rfl

/-- Contracting one assembled hat against the actual input collects all opposite latent copies. -/
lemma hatInputCov_eq_channel_contraction (hPL : BlockPL S.blocks)
    (hMF : BlockMomentFree S.blocks) {K : ℕ} (k : Fin K) (j : Fin k)
    (hop : cls S.mat S.tr j = oppClass S.mat S.tr k)
    (a b : Fin D) (ha : a.val < S.blocks.outD k) (hb : b.val < S.blocks.inD k) :
    hatInputCov S k ⟨j, j.isLt.trans k.isLt⟩ = (S.blocks.outD k : ℝ) *
      ∑ t : Fin k, if cls S.mat S.tr t = oppClass S.mat S.tr k then
        scalarChol S K j t *
          cxU (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (eψ S.blocks)
            (K * (D * D)) (K * (D * D)) (subIndex k a b) (subIndex t b a) else 0 := by
  let jK : Fin K := ⟨j, j.isLt.trans k.isLt⟩
  have hbj : b.val < S.blocks.outD j := by rw [(dims_of_opp S hop).1]; exact hb
  have he (ξ : Fin (K * (D * D)) → ℝ) :
      blockHat S jK b ξ * scalarInputAt S k b ξ =
        ∑ t : Fin k, if cls S.mat S.tr t = oppClass S.mat S.tr k then
          ∑ d ∈ inputChannels S j,
            scalarChol S K j t *
              (ξ ⟨subIndex t b d, subIndex_lt (t.isLt.trans k.isLt) b d⟩ * scalarInputAt S k b ξ)
          else 0 := by
    rw [blockHat_eq_scalar_prefix S hPL hMF k.isLt.le jK j.isLt b hbj ξ, sum_mul]
    apply sum_congr rfl
    intro t _
    change (if cls S.mat S.tr t = cls S.mat S.tr j then _ else _) * _ = _
    rw [hop]
    split_ifs
    · rw [mul_assoc, sum_mul, mul_sum]
    · simp
  have hi (t : Fin k) (d : Fin D) : Integrable
      (fun ξ => scalarChol S K j t *
        (ξ ⟨subIndex t b d, subIndex_lt (t.isLt.trans k.isLt) b d⟩ * scalarInputAt S k b ξ))
      (stdPi (K * (D * D))) :=
    (integrable_coord_scalarInputAt S hPL hMF k b hb _).const_mul _
  have hi' (t : Fin k) : Integrable
      (fun ξ => if cls S.mat S.tr t = oppClass S.mat S.tr k then
        ∑ d ∈ inputChannels S j, scalarChol S K j t *
          (ξ ⟨subIndex t b d, subIndex_lt (t.isLt.trans k.isLt) b d⟩ * scalarInputAt S k b ξ)
        else 0) (stdPi (K * (D * D))) := by
    split_ifs
    · exact integrable_finset_sum _ (fun d _ => hi t d)
    · exact integrable_const (0 : ℝ)
  rw [← integral_blockHat_scalarInputAt S hPL hMF jK k b hb (outputClass_of_opp S hop)]
  simp_rw [he]
  rw [integral_finset_sum _ (fun t _ => hi' t), mul_sum]
  apply sum_congr rfl
  intro t _
  split_ifs with ht
  · rw [integral_finset_sum _ (fun d _ => hi t d)]
    have heq (d : Fin D) (hd : d ∈ inputChannels S j) :
        (∫ ξ, scalarChol S K j t *
          (ξ ⟨subIndex t b d, subIndex_lt (t.isLt.trans k.isLt) b d⟩ * scalarInputAt S k b ξ)
          ∂stdPi (K * (D * D))) =
          scalarChol S K j t *
            cxU (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (eψ S.blocks)
              (K * (D * D)) (K * (D * D)) (subIndex k a b) (subIndex t b a) := by
      have hdk : d.val < S.blocks.outD k := by
        rw [← (dims_of_opp S hop).2]
        exact (mem_inputChannels S j d).mp hd
      have hdt : d.val < S.blocks.inD t := by rw [(dims_of_opp S ht).2]; exact hdk
      have hat : a.val < S.blocks.inD t := by rw [(dims_of_opp S ht).2]; exact ha
      rw [integral_const_mul, ← cxU_eq_scalarInputAt S hMF k ⟨t, t.isLt.trans k.isLt⟩ d b b d hdk hb,
        cxU_output_eq S hPL hMF k ⟨t, t.isLt.trans k.isLt⟩ d a b hdk ha hb hdt hat]
    rw [sum_congr rfl heq]
    simp only [sum_const, nsmul_eq_mul, card_inputChannels]
    rw [← inD_eq_size_inputClass, (dims_of_opp S hop).2]
  · simp

/-- The exact triangular normal equations for the actual compressed correction. -/
theorem directionCoeff_contraction (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K : ℕ} (k : Fin K) (j : Fin k)
    (hop : cls S.mat S.tr j = oppClass S.mat S.tr k)
    (a : Fin D) (ha : a.val < S.blocks.outD k) :
    (S.blocks.outD k : ℝ) *
      (∑ t : Fin k, if cls S.mat S.tr t = oppClass S.mat S.tr k then
        scalarChol S K j t * directionCoeff S k a t else 0) =
      (S.blocks.inD k : ℝ) * hatInputCov S k ⟨j, j.isLt.trans k.isLt⟩ := by
  have he := sum_congr (s₁ := inputChannels S k) rfl (fun b hb =>
    hatInputCov_eq_channel_contraction S hPL hMF k j hop a b ha ((mem_inputChannels S k b).mp hb))
  simp only [sum_const, nsmul_eq_mul, card_inputChannels, ← inD_eq_size_inputClass] at he
  rw [← mul_sum, sum_comm] at he
  rw [he]
  congr 1
  apply sum_congr rfl
  intro t _
  split_ifs with ht
  · simp only [ht, ite_true, directionCoeff, mul_sum]
  · simp only [ht, ite_false, sum_const_zero]

#print axioms directionCoeff_contraction

end TensorEngine.Blocks.CDC
