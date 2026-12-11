-- owner: S-G5b
import TensorEngine.Proofs.ParamControlled.StageCoordinates
import TensorEngine.Proofs.ParamControlled.LLNRate
import TensorEngine.Proofs.Programs.NonSmooth.Master

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NonSmooth

variable {M : ℕ} (p : Spec M) {I : (ℕ → ℝ≥0∞) → Prop}

/-- The empirical Gram matrix built from the already processed columns of a Gaussian array. -/
def stageGram (k n : ℕ) (E : Fin n → Fin (k+1) → ℝ) : ℕ → ℕ → ℝ :=
  let θ := p.hat k n (initCol E)
  empGramM p.σ p.φ θ (fun i => zG p.mat p.tr p.σ p.φ k θ (Fin.init (E i)))

lemma stageGram_cvI {k : ℕ} (hI : RateIdeal I 2) (hA : p.Global) (hk : k < p.K)
    (h : StageCvI p I k) (a b : ℕ) :
    CvI I (fun n => Limits.weightLaw n (k+1)) (fun n E => stageGram p k n E a b)
      (gramG p.mat p.tr p.σ p.φ k (p.star k) a b) := by
  let θ := p.star k
  have hC := contAt_star p.mat p.tr p.σ hA hk.le
  have hreg : ∀ a, LocReg (fun θ e => inpM p.σ p.φ θ k a (zG p.mat p.tr p.σ p.φ k θ e)) θ :=
    fun a => locReg_inp_zGA p.mat p.tr p.σ hA.1 θ hC a fun ha =>
      (regAt_lift p.mat p.tr p.σ k ha).2 (hA.2.2.1 a (ha.trans_lt hk))
  have h0 := lln_param_reg_I hI ((hreg a).mul (hreg b)) (fun n E => p.hat k n E)
    (cvI_norm_parGM hI h)
  exact CvI.transport hI (μ' := fun n => Limits.weightLaw n (k+1)) (f := fun _ => initCol)
    (fun n => measurable_initCol n k) (fun n => weightLaw_map_initCol n k) h0

lemma stageGram_pivot_event {k u : ℕ} (hA : p.Global) (hk : k < p.K) (hu : u ≤ k)
    (hOK : p.pivots I (k+1)) (hl : usedLater p.mat p.K u) :
    cholRec (cls p.mat p.tr) (gramG p.mat p.tr p.σ p.φ k (p.star k)) u u ≠ 0 ∨
      I (fun n => Limits.weightLaw n (k+1) {E | cholRec (cls p.mat p.tr) (stageGram p k n E) u u ≠ 0}) := by
  obtain ⟨j, hj, hm⟩ := hl
  obtain ⟨huj, hjK⟩ := Finset.mem_Ioo.1 hj
  rw [cholRec_congr (cls p.mat p.tr) u (fun c d hc hd =>
    gramA_stage p.mat p.tr p.σ hA.1 hu hc hd) u]
  rcases hOK u j huj hjK (Nat.lt_succ_of_le hu) hm.symm with hr | hr
  · exact Or.inl hr
  · refine Or.inr ?_
    simp_rw [stageGram, rowPivot_measure_init_A p.mat p.tr p.σ hA.1 hA.2.1 hk.le hu]
    exact hr

lemma stageGram_cholesky {k : ℕ} (hI : RateIdeal I 2) (hA : p.Global) (hk : k < p.K)
    (hOK : p.pivots I (k+1)) (h : StageCvI p I k) (t : ℕ) :
    CvI I (fun n => Limits.weightLaw n (k+1))
      (fun n E => cholRec (cls p.mat p.tr) (stageGram p k n E) k t)
      (cholRec (cls p.mat p.tr) (gramG p.mat p.tr p.σ p.φ k (p.star k)) k t) :=
  cholRec_cvI_deg (cls p.mat p.tr) hI _ _ (stageGram_cvI p hI hA hk h) k
    (fun _ hu hc => stageGram_pivot_event p hA hk hu.le hOK
      (usedLater_of p.mat hu hk ((cls_eq_iff p.mat p.tr).1 hc).1.symm)) t

lemma stageSlot_zero {k : ℕ} (hI : RateIdeal I 2) (hA : p.Global) (hk : k < p.K)
    (hOK : p.pivots I (k+1)) (h : StageCvI p I k) : RowSlotCvI p I k 0 :=
  fun t => stageGram_cholesky p hI hA hk hOK h t

lemma stageSlot_inverse {k : ℕ} (hI : RateIdeal I 2) (hA : p.Global) (hk : k < p.K)
    (hOK : p.pivots I (k+1)) (h : StageCvI p I k) : RowSlotCvI p I k 3 := by
  intro t
  change CvI I (fun n => Limits.weightLaw n (k+1)) (fun n E =>
    if (t : ℕ) = k ∧ usedLater p.mat p.K k then
      (cholRec (cls p.mat p.tr) (stageGram p k n E) k k)⁻¹ else 0)
    (if (t : ℕ) = k ∧ usedLater p.mat p.K k then
      (cholRec (cls p.mat p.tr) (gramG p.mat p.tr p.σ p.φ k (p.star k)) k k)⁻¹ else 0)
  by_cases ht : (t : ℕ) = k ∧ usedLater p.mat p.K k
  · simp only [ht]
    exact inv_pivot_cvI_deg hI (stageGram_cholesky p hI hA hk hOK h k)
      (stageGram_pivot_event p hA hk le_rfl hOK ht.2)
  · simp only [ht]
    exact CvI.const hI 0

end TensorEngine.Programs.GenX.ParamControlled
