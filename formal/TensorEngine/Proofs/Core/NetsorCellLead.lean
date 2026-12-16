/- Cell leads (P488, Lemmas 1–3 and Corollary 1): the no-atom and open-gate facts a step-1 relu pre-activation needs,
   for the premises `Prog.GateOpen` (`NetsorTrainBackward`) and `Prog.TrainNoKink` (`NetsorTrain`).

   Under `stdPi K`, take a finite measurable cover where on each cell `f` either leads in a coordinate the cell does not
   read (`CellLead`; a global `Lead` gives one on any such cell) or is a nonzero linear form of the row. Then `f` maps
   Lebesgue-null sets to null sets (`cells_null`; no atom at the kink, `cells_noAtom`), is positive with positive
   probability given a lead cell of positive mass (`cells_pos`), and has a law equivalent to Lebesgue measure when the
   linear form is one fixed form on every non-lead cell (`cells_equiv`). A continuous nonconstant function of a lead
   differs from any map not reading its coordinate with positive probability (`cellLead_ne`). -/
import TensorEngine.Proofs.Core.NetsorRowGrowth
import TensorEngine.Proofs.Programs.NonSmooth.PivPW

open MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Programs TensorEngine.Programs.GenX.NonSmooth

variable {K : ℕ}

/-- `g` does not read coordinate `t`: updating that coordinate leaves it unchanged. -/
def Omits {α : Sort*} (t : Fin K) (g : (Fin K → ℝ) → α) : Prop :=
  ∀ ξ x, g (Function.update ξ t x) = g ξ

/-- On cell `C`, `f` leads in coordinate `t`: membership in `C` does not read `t`, and on `C` `f` is affine in `t` with
    nonzero slope (so slope and intercept are functions of the other coordinates alone). -/
def CellLead (t : Fin K) (C : Set (Fin K → ℝ)) (f : (Fin K → ℝ) → ℝ) : Prop :=
  Omits t (· ∈ C) ∧ ∀ ξ ∈ C, ∃ a b : ℝ, a ≠ 0 ∧ ∀ x, f (Function.update ξ t x) = a * x + b

/-- A lead gives a cell lead on every cell not reading its coordinate. -/
theorem Lead.cellLead {t : Fin K} {f : (Fin K → ℝ) → ℝ} (h : Lead t f) {C : Set (Fin K → ℝ)}
    (hC : Omits t (· ∈ C)) : CellLead t C f :=
  ⟨hC, fun ξ _ => h.2 ξ⟩

/-- A nonzero linear form leads, on the whole space, in a coordinate it reads. -/
theorem lin_cellLead {w : Fin K → ℝ} {j : Fin K} (hw : w j ≠ 0) :
    CellLead j Set.univ fun ξ => ∑ i, w i * ξ i := by
  refine ⟨fun _ _ => rfl, fun ξ _ => ⟨w j, ∑ i ∈ Finset.univ \ {j}, w i * ξ i, hw, fun x => ?_⟩⟩
  have e : (fun i => w i * Function.update ξ j x i) = Function.update (fun i => w i * ξ i) j (w j * x) := by
    funext i
    by_cases hi : i = j
    · subst hi
      simp
    · simp [hi]
  change ∑ i, (fun i => w i * Function.update ξ j x i) i = _
  rw [e, Finset.sum_update_of_mem (Finset.mem_univ j)]

/-- A set whose sections along `t` have positive length at every point of a positive-mass cell not reading `t` meets
    that cell with positive mass. -/
theorem cell_pos_of_sections {t : Fin K} {C S : Set (Fin K → ℝ)} (hC : MeasurableSet C) (hCt : Omits t (· ∈ C))
    (hS : MeasurableSet S) (hpos : 0 < stdPi K C) (h : ∀ ξ ∈ C, volume {x | Function.update ξ t x ∈ S} ≠ 0) :
    0 < stdPi K (C ∩ S) := by
  refine pos_iff_ne_zero.2 (stdPi_pos_of_sections t (hC.inter hS) hC (fun ξ x => Iff.of_eq (hCt ξ x)) hpos.ne'
    fun ξ hξ => ?_)
  have e : {x | Function.update ξ t x ∈ C ∩ S} = {x | Function.update ξ t x ∈ S} := by
    ext x
    exact ⟨And.right, fun hx => ⟨cast (hCt ξ x).symm hξ, hx⟩⟩
  rw [e]
  exact h ξ hξ

/-- **Lemma 1, null part.** A cell lead maps Lebesgue-null sets to null sets on its cell. -/
theorem cellLead_null {t : Fin K} {C : Set (Fin K → ℝ)} {f : (Fin K → ℝ) → ℝ} (hf : Measurable f)
    (hC : MeasurableSet C) (h : CellLead t C f) {N : Set ℝ} (hN : MeasurableSet N) (hN0 : volume N = 0) :
    stdPi K (C ∩ f ⁻¹' N) = 0 := by
  refine stdPi_null_of_sections t (hC.inter (hf hN)) fun ξ => ?_
  by_cases hξ : ξ ∈ C
  · obtain ⟨a, b, ha, hab⟩ := h.2 ξ hξ
    refine measure_mono_null (t := (fun x => a * x) ⁻¹' ((· + b) ⁻¹' N)) (fun x hx => ?_) ?_
    · have := hx.2
      simp only [Set.mem_preimage, hab] at this ⊢
      exact this
    · rw [Real.volume_preimage_mul_left ha, measure_preimage_add_right, hN0, mul_zero]
  · exact measure_mono_null (t := ∅) (fun x hx => hξ (cast (h.1 ξ x) hx.1)) measure_empty

/-- **Lemma 1, positive part.** On a cell of positive mass, a cell lead charges every set of positive length. -/
theorem cellLead_pos {t : Fin K} {C : Set (Fin K → ℝ)} {f : (Fin K → ℝ) → ℝ} (hf : Measurable f)
    (hC : MeasurableSet C) (h : CellLead t C f) (hpos : 0 < stdPi K C) {N : Set ℝ} (hN : MeasurableSet N)
    (hN0 : volume N ≠ 0) : 0 < stdPi K (C ∩ f ⁻¹' N) := by
  refine cell_pos_of_sections hC h.1 (hf hN) hpos fun ξ hξ => ?_
  obtain ⟨a, b, ha, hab⟩ := h.2 ξ hξ
  have e : {x | Function.update ξ t x ∈ f ⁻¹' N} = (fun x => a * x) ⁻¹' ((· + b) ⁻¹' N) := by
    ext x
    simp [hab]
  rw [e, Real.volume_preimage_mul_left ha, measure_preimage_add_right]
  exact mul_ne_zero (by simpa using ha) hN0

/-- **Lemma 2.** A nonzero linear form of the row maps Lebesgue-null sets to null sets and charges every set of
    positive length. -/
theorem lin_null_iff {w : Fin K → ℝ} (hw : ∃ j, w j ≠ 0) {N : Set ℝ} (hN : MeasurableSet N) :
    stdPi K ((fun ξ => ∑ i, w i * ξ i) ⁻¹' N) = 0 ↔ volume N = 0 := by
  obtain ⟨j, hj⟩ := hw
  have hm : Measurable fun ξ : Fin K → ℝ => ∑ i, w i * ξ i :=
    Finset.measurable_sum _ fun i _ => measurable_const.mul (measurable_pi_apply i)
  refine ⟨fun h0 => by_contra fun hN0 => ?_, fun hN0 => ?_⟩
  · have := cellLead_pos hm MeasurableSet.univ (lin_cellLead hj) (by simp) hN hN0
    rw [Set.univ_inter, h0] at this
    exact lt_irrefl _ this
  · simpa using cellLead_null hm MeasurableSet.univ (lin_cellLead hj) hN hN0

/-- On each cell, `f` leads in a coordinate the cell does not read, or is a nonzero linear form of the row. -/
def CellsLead {ι : Type*} (C : ι → Set (Fin K → ℝ)) (f : (Fin K → ℝ) → ℝ) : Prop :=
  ∀ k, (∃ t, CellLead t (C k) f) ∨ ∃ w : Fin K → ℝ, (∃ j, w j ≠ 0) ∧ ∀ ξ ∈ C k, f ξ = ∑ i, w i * ξ i

/-- **Theorem 1, null part.** On a finite measurable cover by cells where `f` leads or is a nonzero linear form, `f`
    maps Lebesgue-null sets to null sets. -/
theorem cells_null {ι : Type*} [Finite ι] {C : ι → Set (Fin K → ℝ)} {f : (Fin K → ℝ) → ℝ} (hf : Measurable f)
    (hC : ∀ k, MeasurableSet (C k)) (hcov : ⋃ k, C k = Set.univ) (h : CellsLead C f) {N : Set ℝ}
    (hN : MeasurableSet N) (hN0 : volume N = 0) : stdPi K (f ⁻¹' N) = 0 := by
  refine measure_mono_null (t := ⋃ k, C k ∩ f ⁻¹' N) (fun ξ hξ => ?_) (measure_iUnion_null fun k => ?_)
  · obtain ⟨k, hk⟩ := Set.mem_iUnion.1 (hcov.symm ▸ Set.mem_univ ξ : ξ ∈ ⋃ k, C k)
    exact Set.mem_iUnion.2 ⟨k, hk, hξ⟩
  rcases h k with ⟨t, ht⟩ | ⟨w, hw, hwf⟩
  · exact cellLead_null hf (hC k) ht hN hN0
  · refine measure_mono_null (fun ξ hξ => ?_) ((lin_null_iff hw hN).2 hN0)
    show ∑ i, w i * ξ i ∈ N
    rw [← hwf ξ hξ.1]
    exact hξ.2

/-- **Theorem 1, no atom.** Such an `f` is zero with probability 0: no atom at a relu kink. -/
theorem cells_noAtom {ι : Type*} [Finite ι] {C : ι → Set (Fin K → ℝ)} {f : (Fin K → ℝ) → ℝ} (hf : Measurable f)
    (hC : ∀ k, MeasurableSet (C k)) (hcov : ⋃ k, C k = Set.univ) (h : CellsLead C f) :
    stdPi K {ξ | f ξ = 0} = 0 :=
  cells_null hf hC hcov h (measurableSet_singleton 0) Real.volume_singleton

/-- **Theorem 1, positive part.** `f` is positive with positive probability when it leads on a cell of positive mass,
    or is on some cell a linear form positive there with positive probability. -/
theorem cells_pos {ι : Type*} {C : ι → Set (Fin K → ℝ)} {f : (Fin K → ℝ) → ℝ} (hf : Measurable f)
    (hC : ∀ k, MeasurableSet (C k))
    (h : (∃ k t, CellLead t (C k) f ∧ 0 < stdPi K (C k)) ∨ ∃ k, ∃ w : Fin K → ℝ, (∀ ξ ∈ C k, f ξ = ∑ i, w i * ξ i) ∧
      0 < stdPi K (C k ∩ {ξ | 0 < ∑ i, w i * ξ i})) :
    0 < stdPi K {ξ | 0 < f ξ} := by
  rcases h with ⟨k, t, ht, hpos⟩ | ⟨k, w, hwf, hpos⟩
  · refine (cellLead_pos hf (hC k) ht hpos (N := Set.Ioi 0) measurableSet_Ioi (by simp)).trans_le (measure_mono fun ξ hξ => ?_)
    exact hξ.2
  · refine hpos.trans_le (measure_mono fun ξ hξ => ?_)
    show 0 < f ξ
    rw [hwf ξ hξ.1]
    exact hξ.2

/-- **Corollary 1.** If on every cell `f` leads or equals one fixed nonzero linear form, `f`'s law is equivalent to
    Lebesgue measure. -/
theorem cells_equiv {ι : Type*} [Finite ι] {C : ι → Set (Fin K → ℝ)} {f : (Fin K → ℝ) → ℝ} (hf : Measurable f)
    (hC : ∀ k, MeasurableSet (C k)) (hcov : ⋃ k, C k = Set.univ) {w : Fin K → ℝ} (hw : ∃ j, w j ≠ 0)
    (h : ∀ k, (∃ t, CellLead t (C k) f) ∨ ∀ ξ ∈ C k, f ξ = ∑ i, w i * ξ i) {N : Set ℝ} (hN : MeasurableSet N) :
    stdPi K (f ⁻¹' N) = 0 ↔ volume N = 0 := by
  refine ⟨fun h0 => by_contra fun hN0 => ?_, cells_null hf hC hcov (fun k => (h k).imp_right fun hk => ⟨w, hw, hk⟩) hN⟩
  refine (lt_irrefl (0 : ℝ≥0∞)) ?_
  nth_rw 2 [← h0]
  by_cases hL : ∃ k t, CellLead t (C k) f ∧ 0 < stdPi K (C k)
  · obtain ⟨k, t, ht, hpos⟩ := hL
    exact (cellLead_pos hf (hC k) ht hpos hN hN0).trans_le (measure_mono Set.inter_subset_right)
  push Not at hL
  set B := ⋃ (k) (_ : ∃ t, CellLead t (C k) f), C k
  have hB : stdPi K B = 0 := measure_iUnion_null fun k => measure_iUnion_null fun ⟨t, ht⟩ =>
    nonpos_iff_eq_zero.1 (hL k t ht)
  have hH : 0 < stdPi K ((fun ξ => ∑ i, w i * ξ i) ⁻¹' N \ B) := by
    rw [measure_sdiff_null hB, pos_iff_ne_zero]
    exact fun h' => hN0 ((lin_null_iff hw hN).1 h')
  refine hH.trans_le (measure_mono fun ξ ⟨hξN, hξB⟩ => ?_)
  obtain ⟨k, hk⟩ := Set.mem_iUnion.1 (hcov.symm ▸ Set.mem_univ ξ : ξ ∈ ⋃ k, C k)
  rcases h k with hl | hf'
  · exact (hξB (Set.mem_biUnion hl hk)).elim
  · show f ξ ∈ N
    rw [hf' ξ hk]
    exact hξN

/-- **Lemma 3.** On a positive-mass cell, a continuous nonconstant function of a cell lead differs with positive
    probability from any measurable map not reading the lead's coordinate. -/
theorem cellLead_ne {t : Fin K} {C : Set (Fin K → ℝ)} {f Q : (Fin K → ℝ) → ℝ} (hf : Measurable f)
    (hC : MeasurableSet C) (h : CellLead t C f) (hpos : 0 < stdPi K C) (hQ : Measurable Q) (hQt : Omits t Q)
    {F : ℝ → ℝ} (hF : Continuous F) (hFc : ∃ u v, F u ≠ F v) : 0 < stdPi K (C ∩ {ξ | F (f ξ) ≠ Q ξ}) := by
  refine cell_pos_of_sections hC h.1 (measurableSet_eq_fun (hF.measurable.comp hf) hQ).compl hpos fun ξ hξ => ?_
  obtain ⟨a, b, ha, hab⟩ := h.2 ξ hξ
  set U := {x : ℝ | F (a * x + b) ≠ Q ξ}
  have e : {x | Function.update ξ t x ∈ {ξ | F (f ξ) ≠ Q ξ}} = U := by
    ext x
    simp [U, hab, hQt ξ x]
  have hU : IsOpen U :=
    isOpen_ne_fun (hF.comp ((continuous_const.mul continuous_id).add continuous_const)) continuous_const
  obtain ⟨u, v, huv⟩ := hFc
  obtain ⟨y, hy⟩ : ∃ y, F y ≠ Q ξ := by
    by_cases hu : F u = Q ξ
    · exact ⟨v, fun hv => huv (hu.trans hv.symm)⟩
    · exact ⟨u, hu⟩
  have hne : U.Nonempty := ⟨(y - b) / a, by simp [U, mul_div_cancel₀ _ ha, hy]⟩
  rw [e]
  exact (hU.measure_pos volume hne).ne'

end TensorEngine.Core.Netsor
