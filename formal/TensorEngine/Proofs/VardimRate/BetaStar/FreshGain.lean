import TensorEngine.Proofs.VardimRate.BetaStar.FreshSquare
import TensorEngine.Proofs.VardimRate.BetaStar.GaussianMatrixRows
import TensorEngine.Proofs.VardimRate.BetaStar.VarianceReadoutMean

open MeasureTheory ProbabilityTheory Finset
open scoped Matrix ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- A fresh square readout with a variance lower bound converts a prefix event to an average event. -/
theorem fresh_gain_lower (S : Spec C) (n : C → ℕ) (c : C) (hn : 0 < n c)
    (hs : ∀ m, S.source m = c) (ht : ∀ m, S.target m = c) (m : Fin S.M)
    (emit payload : (WIdx S n → ℝ) → Fin (n c) → ℝ) (hEmit : Measurable emit)
    (he : ∀ W A, emit (replaceSquare S n c hs ht m W A) =
      ((1/Real.sqrt (n c:ℝ)) • A).mulVec (payload W))
    {E : Set (WIdx S n → ℝ)} (hE : MeasurableSet E)
    (hstable : ∀ W A, replaceSquare S n c hs ht m W A ∈ E ↔ W ∈ E)
    (p : ℕ) (hp : 0 < p) (v ε : ℝ) (hv : 0 ≤ v) (hε : 0 ≤ ε)
    (hvar : ∀ W ∈ E, v ≤ (∑ i, payload W i^2)/n c) :
    ENNReal.ofReal (gainMean p v-ε)*law S n E ≤
      law S n {W | ε ≤ (∑ i, absClip (emit W i)^p)/n c} := by
  let G (z : Fin (n c) → ℝ) := (∑ i, absClip (z i)^p)/n c
  have hG : Measurable G :=
    (measurable_sum _ (fun i _ => ((absClip_continuous.measurable).comp (measurable_pi_apply i)).pow_const _)).div_const _
  have hG01 (z : Fin (n c) → ℝ) : 0 ≤ G z ∧ G z ≤ 1 := by
    have h₀ : (0:ℝ) < n c := by exact_mod_cast hn
    have h1 (i : Fin (n c)) : absClip (z i)^p ≤ 1 :=
      pow_le_one₀ (absClip_nonneg _) (absClip_le_one _)
    constructor
    · exact div_nonneg (sum_nonneg fun _ _ => pow_nonneg (absClip_nonneg _) _) h₀.le
    · apply (div_le_iff₀ h₀).2
      simpa only [one_mul,sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul,mul_one] using sum_le_sum (s := (univ : Finset (Fin (n c)))) (fun i _ => h1 i)
  let F := {W | ε ≤ G (emit W)}
  have hF : MeasurableSet F := measurableSet_le measurable_const (hG.comp hEmit)
  refine fresh_square_section_lower S n c hs ht m hE hF hstable _ fun W hW => ?_
  let u := payload W
  let Q := (∑ j, u j^2)/n c
  let ν := Measure.pi fun _ : Fin (n c) => gaussianReal 0 Q.toNNReal
  have hQ : 0 ≤ Q := by
    unfold Q
    positivity
  have hVU : v ≤ Q := hvar W hW
  have hμ : gainMean p v ≤ gainMean p Q := by
    rcases lt_or_eq_of_le hVU with h|rfl
    · exact (gainMean_strictMono p hp hv h).le
    · exact le_rfl
  have hLaw := gaussian_square_gain_law (n c) hn u
  have heq : (replaceSquare S n c hs ht m W) ⁻¹' F =
      (fun A : Matrix (Fin (n c)) (Fin (n c)) ℝ => ((1/Real.sqrt (n c:ℝ)) • A).mulVec u) ⁻¹'
        {z | ε ≤ G z} := by
    ext A
    simp only [F,Set.mem_preimage,Set.mem_setOf_eq,he,u]
  have hEvent := (congrArg (Programs.Univ.blockLaw (gaussianReal 0 1) (n c)) heq).trans
    (hLaw.measure_preimage (measurableSet_le measurable_const hG).nullMeasurableSet)
  refine le_trans ?_ hEvent.symm.le
  have hI : Integrable (fun x : ℝ => absClip x^p) (gaussianReal 0 Q.toNNReal) :=
    (integrable_const (1:ℝ)).mono' (absClip_continuous.pow p).aestronglyMeasurable
      (ae_of_all _ fun z => by
        rw [Real.norm_eq_abs,abs_of_nonneg (pow_nonneg (absClip_nonneg _) _)]
        exact pow_le_one₀ (absClip_nonneg _) (absClip_le_one _))
  have h := bounded_observable_lower ν G hG hG01 ε hε
  have hMean : (∫ z, G z ∂ν) = gainMean p Q :=
    (integral_iid_average hn _ _ hI).trans (gainMean_gaussian p Q hQ)
  exact (ENNReal.ofReal_le_ofReal (sub_le_sub_right hμ _)).trans (by simpa only [hMean] using h)

end TensorEngine.VardimReal.BetaStar
