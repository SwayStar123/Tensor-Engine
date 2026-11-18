/- Restricted absolute continuity propagates through a positive-innovation step (P76 §5.6; gap G5a).

   Limit side (5.23): the next row law is ν ⊗ N(m_*(u), q_*) with q_* > 0, so a null Borel set B has Lebesgue-null
   sections B_u off a ν-null set of prefixes (`ae_volume_section_eq_zero`). Finite-width side: on the prefix event
   F ∈ S the new coordinate of row i is a_i(F) + σ_i(F) ζ_i with σ_i ≠ 0 and ζ_i ~ N(0, 1) independent of the
   prefix F (on the structural event, σ_i = s_n √(1 − ℓ_i) ≥ √(q_*)/2 and ζ_i the normalised projected fresh
   coordinate). Then no row hits B on the event, almost surely (`restricted_ac_step`). -/
import TensorEngine.Proofs.Programs.Measurable.ZeroInnovation
import Mathlib.Probability.Distributions.Gaussian.Real

open MeasureTheory ProbabilityTheory
open scoped NNReal ENNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

variable {α : Type*} [MeasurableSpace α] {ν : Measure α} {m : α → ℝ} {q : ℝ≥0} {B : Set (α × ℝ)}

/-- The section law v ↦ N(m(v), q)(B_v) is measurable. -/
lemma measurable_gaussian_section (hm : Measurable m) (hq : q ≠ 0) (hB : MeasurableSet B) :
    Measurable fun v => gaussianReal (m v) q (Prod.mk v ⁻¹' B) := by
  have hf : Measurable fun p : α × ℝ => B.indicator (fun p => gaussianPDF (m p.1) q p.2) p := by
    refine Measurable.indicator ?_ hB
    unfold gaussianPDF gaussianPDFReal
    fun_prop
  have h : (fun v => gaussianReal (m v) q (Prod.mk v ⁻¹' B))
      = fun v => ∫⁻ y, B.indicator (fun p => gaussianPDF (m p.1) q p.2) (v, y) := funext fun v => by
    rw [gaussianReal_apply _ hq, ← lintegral_indicator (measurable_prodMk_left hB)]
    rfl
  rw [h]
  exact hf.lintegral_prod_right'

/-- (5.23): a set null for ν ⊗ N(m(u), q) with q > 0 has Lebesgue-null sections ν-almost everywhere. -/
theorem ae_volume_section_eq_zero (hm : Measurable m) (hq : q ≠ 0) (hB : MeasurableSet B)
    (hnull : ∫⁻ v, gaussianReal (m v) q (Prod.mk v ⁻¹' B) ∂ν = 0) :
    ∀ᵐ v ∂ν, volume (Prod.mk v ⁻¹' B) = 0 := by
  filter_upwards [(lintegral_eq_zero_iff (measurable_gaussian_section hm hq hB)).1 hnull] with v hv
  exact gaussianReal_absolutelyContinuous' (m v) hq hv

/-- A Lebesgue-null set is N(0, 1)-null under every nondegenerate affine map z ↦ a + σ z. -/
lemma gaussian_affine_preimage_null {a σ : ℝ} (hσ : σ ≠ 0) {C : Set ℝ} (hC : volume C = 0) :
    gaussianReal 0 1 ((fun z => a + σ * z) ⁻¹' C) = 0 := by
  refine gaussianReal_absolutelyContinuous 0 one_ne_zero ?_
  change volume ((σ * ·) ⁻¹' ((a + ·) ⁻¹' C)) = 0
  rw [Real.volume_preimage_mul_left hσ, measure_preimage_add, hC, mul_zero]

variable {Ω β ι : Type*} [MeasurableSpace Ω] [MeasurableSpace β] {P : Measure Ω} [IsProbabilityMeasure P]

/-- **Restricted absolute continuity propagates** (P76 §5.6): rows on the prefix event F ∈ S restrictedly absolutely
    continuous w.r.t. ν, new coordinates a_i(F) + σ_i(F) ζ_i with σ_i ≠ 0 on S and ζ_i ~ N(0, 1) independent of F:
    every set null for the limit law ν ⊗ N(m(u), q) (q > 0) is hit by no new row on the event, almost surely. -/
theorem restricted_ac_step {F : Ω → β} (hF : Measurable F) {S : Set β} (hS : MeasurableSet S) {u : ι → β → α}
    (hu : ∀ i, Measurable (u i)) (hac : RestrictedAC P ν (F ⁻¹' S) fun i ω => u i (F ω)) {a σ : ι → β → ℝ}
    (ha : ∀ i, Measurable (a i)) (hσm : ∀ i, Measurable (σ i)) (hσ : ∀ i, ∀ f ∈ S, σ i f ≠ 0) {ζ : ι → Ω → ℝ}
    (hζ : ∀ i, Measurable (ζ i)) (hind : ∀ i, IndepFun F (ζ i) P) (hlaw : ∀ i, P.map (ζ i) = gaussianReal 0 1)
    (hm : Measurable m) (hq : q ≠ 0) (hB : MeasurableSet B)
    (hnull : ∫⁻ v, gaussianReal (m v) q (Prod.mk v ⁻¹' B) ∂ν = 0) (i : ι) :
    P (F ⁻¹' S ∩ {ω | (u i (F ω), a i (F ω) + σ i (F ω) * ζ i ω) ∈ B}) = 0 := by
  set E := {v : α | volume (Prod.mk v ⁻¹' B) ≠ 0}
  have hE : MeasurableSet E := (measurable_measure_prodMk_left hB) (MeasurableSet.singleton 0).compl
  have hνE : ν E = 0 := ae_iff.1 (ae_volume_section_eq_zero hm hq hB hnull)
  set T := {p : β × ℝ | p.1 ∈ S ∧ (u i p.1, a i p.1 + σ i p.1 * p.2) ∈ B}
  have hT : MeasurableSet T :=
    (hS.preimage measurable_fst).inter (hB.preimage (by fun_prop))
  have hmap : P.map (fun ω => (F ω, ζ i ω)) = (P.map F).prod (gaussianReal 0 1) := by
    rw [(indepFun_iff_map_prod_eq_prod_map_map hF.aemeasurable (hζ i).aemeasurable).1 (hind i), hlaw i]
  have hle : ∀ f, gaussianReal 0 1 (Prod.mk f ⁻¹' T) ≤ (S ∩ u i ⁻¹' E).indicator 1 f := fun f => by
    by_cases hf : f ∈ S ∩ u i ⁻¹' E
    · rw [Set.indicator_of_mem hf, Pi.one_apply]
      exact prob_le_one
    rw [Set.indicator_of_notMem hf]
    by_cases hfS : f ∈ S
    · have hv : volume (Prod.mk (u i f) ⁻¹' B) = 0 := not_not.1 fun h => hf ⟨hfS, h⟩
      have hsec : Prod.mk f ⁻¹' T = (fun z => a i f + σ i f * z) ⁻¹' (Prod.mk (u i f) ⁻¹' B) := by
        ext z
        simp [T, hfS]
      rw [hsec, gaussian_affine_preimage_null (hσ i f hfS) hv]
    · have hsec : Prod.mk f ⁻¹' T = ∅ := by
        ext z
        simp [T, hfS]
      rw [hsec, measure_empty]
  have hP : P (F ⁻¹' S ∩ {ω | (u i (F ω), a i (F ω) + σ i (F ω) * ζ i ω) ∈ B})
      = P.map (fun ω => (F ω, ζ i ω)) T := by
    rw [Measure.map_apply (hF.prodMk (hζ i)) hT]
    rfl
  rw [hP, hmap, Measure.prod_apply hT]
  refine le_antisymm ((lintegral_mono hle).trans ?_) bot_le
  rw [lintegral_indicator_one (hS.inter ((hu i) hE)), Measure.map_apply hF (hS.inter ((hu i) hE))]
  exact (hac E hE hνE i).le

end TensorEngine.Programs.Measurable
