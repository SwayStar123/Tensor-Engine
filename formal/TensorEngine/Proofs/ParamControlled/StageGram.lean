import TensorEngine.Proofs.ParamControlled.StageCoordinates
import TensorEngine.Proofs.ParamControlled.StageKernel
import TensorEngine.Proofs.Programs.NonSmooth.Master

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NonSmooth

variable {M : ℕ} (p : Spec M) {I : (ℕ → ℝ≥0∞) → Prop}

/-- The empirical Gram matrix built from the already processed columns of a Gaussian array. -/
def stageGram (k n : ℕ) (E : Fin n → Fin (k+1) → ℝ) : ℕ → ℕ → ℝ :=
  StageKernel.prefixGram p.mat p.tr p.σ id (fun _ => p.φ) (p.hat k n (initCol E)) E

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
    simp_rw [stageGram, StageKernel.prefixGram, id_eq, rowPivot_measure_init_A p.mat p.tr p.σ hA.1 hA.2.1 hk.le hu]
    exact hr


/-- The fixed program's stage parameters pulled through column deletion. -/
abbrev fixedPrefix (k n : ℕ) (E : Fin n → Fin (k+1) → ℝ) := p.hat k n (initCol E)

lemma fixedStageRegular {k : ℕ} (hA : p.Global) (hk : k < p.K) :
    StageKernel.Regular p.mat p.tr p.σ id (fun _ => p.φ) (fun _ => p.ψ) (p.star k) := by
  have hC := contAt_star p.mat p.tr p.σ hA hk.le
  refine ⟨fun q i j => locReg_pgM _ q i j, locReg_stGA p.mat p.tr p.σ hA.1 k _ hC, ?_, ?_⟩
  · intro a
    exact locReg_inp_zGA p.mat p.tr p.σ hA.1 _ hC a fun ha =>
      (regAt_lift p.mat p.tr p.σ k ha).2 (hA.2.2.1 a (ha.trans_lt hk))
  · exact locReg_mom_zGA p.mat p.tr p.σ hA.1 hA.2.1 _ hC (hA.2.2.2 k hk.le)

lemma fixedAverage {k : ℕ} (hI : RateIdeal I 2) (h : StageCvI p I k) :
    StageKernel.Average (I := I) (μ := fun n => Limits.weightLaw n (k+1)) (p.star k) (fixedPrefix p k) := by
  let vhat := fixedPrefix p k
  have hnorm := cvI_norm_parGM hI (θ := vhat)
    (fun s t q => CvI.transport hI (μ' := fun n => Limits.weightLaw n (k+1)) (f := fun _ => initCol)
      (fun n => measurable_initCol n k) (fun n => weightLaw_map_initCol n k) (h s t q))
  intro F hF
  exact lln_param_reg_I hI hF vhat hnorm

lemma fixedPivot {k : ℕ} (hA : p.Global) (hk : k < p.K) (hOK : p.pivots I (k+1)) :
    StageKernel.PivotOK p.mat p.tr p.σ id (fun _ => p.φ) (I := I) (μ := fun n => Limits.weightLaw n (k+1))
      (p.star k) (fixedPrefix p k) p.K :=
  fun _ hu hl => stageGram_pivot_event p hA hk hu hOK hl

lemma stageGram_cholesky {k : ℕ} (hI : RateIdeal I 2) (hA : p.Global) (hk : k < p.K)
    (hOK : p.pivots I (k+1)) (h : StageCvI p I k) (t : ℕ) :
    CvI I (fun n => Limits.weightLaw n (k+1))
      (fun n E => cholRec (cls p.mat p.tr) (stageGram p k n E) k t)
      (cholRec (cls p.mat p.tr) (gramG p.mat p.tr p.σ p.φ k (p.star k)) k t) :=
  StageKernel.cholesky p.mat p.tr p.σ id (fun _ => p.φ) hI (p.star k) (fixedPrefix p k) p.K hk
    (fixedStageRegular p hA hk).input (fixedAverage p hI h) (fixedPivot p hA hk hOK) t

lemma stageSlot_zero {k : ℕ} (hI : RateIdeal I 2) (hA : p.Global) (hk : k < p.K)
    (hOK : p.pivots I (k+1)) (h : StageCvI p I k) : RowSlotCvI p I k 0 :=
  fun t => stageGram_cholesky p hI hA hk hOK h t

lemma stageSlot_inverse {k : ℕ} (hI : RateIdeal I 2) (hA : p.Global) (hk : k < p.K)
    (hOK : p.pivots I (k+1)) (h : StageCvI p I k) : RowSlotCvI p I k 3 :=
  fun t => StageKernel.inverseSlot p.mat p.tr p.σ id (fun _ => p.φ) hI (fun _ => p.ψ) (p.star k)
    (fixedPrefix p k) p.K (fixedStageRegular p hA hk) (fixedAverage p hI h) t
    (stageGram_cholesky p hI hA hk hOK h) (fixedPivot p hA hk hOK)

end TensorEngine.Programs.GenX.ParamControlled
