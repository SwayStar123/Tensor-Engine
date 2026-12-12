import TensorEngine.Proofs.ParamControlled.StageGram
import TensorEngine.Proofs.ParamControlled.StageKernel

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NonSmooth

variable {M : ℕ} (p : Spec M) {I : (ℕ → ℝ≥0∞) → Prop} {k : ℕ}

/-- Run the regular LLN before adjoining the fresh column. -/
private lemma stagePrefixAverage (hI : RateIdeal I 2) (h : StageCvI p I k)
    {F : ParG k → (Fin k → ℝ) → ℝ} (hF : LocReg F (p.star k)) :
    CvI I (fun n => Limits.weightLaw n (k+1))
      (fun n E => (∑ i, F (p.hat k n (initCol E)) (Fin.init (E i))) / n)
      (∫ ξ, F (p.star k) ξ ∂(stdPi k)) :=
  CvI.transport hI (μ' := fun n => Limits.weightLaw n (k+1)) (f := fun _ => initCol)
    (fun n => measurable_initCol n k) (fun n => weightLaw_map_initCol n k)
    (lln_param_reg_I hI hF (fun n E => p.hat k n E) (cvI_norm_parGM hI h))

/-- Centering the last independent Gaussian coordinate gives the noise cross term. -/
lemma stageSlot_noise (hI : RateIdeal I 2) (hA : p.Global) (hk : k < p.K)
    (h : StageCvI p I k) : RowSlotCvI p I k 1 := by
  intro t
  change CvI I (fun n => Limits.weightLaw n (k+1)) (fun n E =>
      if cls p.mat p.tr t = oppClass p.mat p.tr k then
        (∑ i, sg (stG p.mat p.tr p.σ p.φ k (p.hat k n (initCol E)) (Fin.init (E i))) 1 t *
          E i (Fin.last k)) / n else 0) 0
  by_cases ht : cls p.mat p.tr t = oppClass p.mat p.tr k
  · simp only [ht]
    have hS := locReg_stGA p.mat p.tr p.σ hA.1 k (p.star k) (contAt_star p.mat p.tr p.σ hA hk.le)
    have hSi : ∀ (s : Fin k) (q : Fin 2), LocReg
        (fun (θ : ParG k) (e : Fin (k+1) → ℝ) => stG p.mat p.tr p.σ p.φ k θ (Fin.init e) s q)
        (p.star k) := fun s q =>
      (hS s q).comp_map (g := id) rfl (fun _ _ => le_rfl)
        (r := fun (e : Fin (k+1) → ℝ) => Fin.init e) (measurable_init k)
        (fun a => norm_init_le a) (stdPi_map_init k)
    have hF : LocReg
        (fun (θ : ParG k) (e : Fin (k+1) → ℝ) =>
          sg (stG p.mat p.tr p.σ p.φ k θ (Fin.init e)) 1 t * e (Fin.last k)) (p.star k) :=
      (locReg_sg hSi 1 t).mul (LocReg.of_pl (pseudoLipschitz_coord _))
    have hn := cvI_norm_parGM hI (θ := fun n (E : Fin n → Fin (k+1) → ℝ) => p.hat k n (initCol E))
      (fun s t q => CvI.transport hI (μ' := fun n => Limits.weightLaw n (k+1)) (f := fun _ => initCol)
        (fun n => measurable_initCol n k) (fun n => weightLaw_map_initCol n k) (h s t q))
    have h := lln_param_reg_I hI hF (fun n E => p.hat k n (initCol E)) hn
    rw [integral_init_mul_last_meas (locReg_sg hS 1 t).1] at h
    exact h
  · simp only [ht]
    exact CvI.const hI 0

set_option maxHeartbeats 2000000 in
/-- Combine the transpose cross-averages with the convergent Cholesky coefficients. -/
lemma stageSlot_transpose (hI : RateIdeal I 2) (hA : p.Global) (hk : k < p.K)
    (h : StageCvI p I k)
    (hL : ∀ t, CvI I (fun n => Limits.weightLaw n (k+1))
      (fun n E => cholRec (cls p.mat p.tr) (stageGram p k n E) k t)
      (cholRec (cls p.mat p.tr) (gramG p.mat p.tr p.σ p.φ k (p.star k)) k t)) :
    RowSlotCvI p I k 2 := by
  intro t
  let Θ := p.star k
  let ψhat := fun n (E : Fin n → Fin (k+1) → ℝ) => p.hat k n (initCol E)
  let A := fun (θ : ParG k) (e : Fin k → ℝ) =>
    aRow p.mat p.tr θ (stG p.mat p.tr p.σ p.φ k θ e) (eg e) t
  let X := fun (θ : ParG k) e => inpM p.σ p.φ θ k k (zG p.mat p.tr p.σ p.φ k θ e)
  let D := fun (θ : ParG k) e (u : Fin k) => sg (stG p.mat p.tr p.σ p.φ k θ e) 1 u
  change CvI I (fun n => Limits.weightLaw n (k+1)) (fun n E =>
    if cls p.mat p.tr t = oppClass p.mat p.tr k then
      (∑ i, A (ψhat n E) (Fin.init (E i)) * X (ψhat n E) (Fin.init (E i))) / n -
      ∑ u : Fin k, if cls p.mat p.tr u = cls p.mat p.tr k then
        cholRec (cls p.mat p.tr) (stageGram p k n E) k u *
          ((∑ i, A (ψhat n E) (Fin.init (E i)) * D (ψhat n E) (Fin.init (E i)) u) / n)
        else 0
    else 0)
    (if cls p.mat p.tr t = oppClass p.mat p.tr k then
      (∫ ξ, A Θ ξ * X Θ ξ ∂(stdPi k)) -
        ∑ u : Fin k, if cls p.mat p.tr u = cls p.mat p.tr k then
          cholRec (cls p.mat p.tr) (gramG p.mat p.tr p.σ p.φ k Θ) k u *
            (∫ ξ, A Θ ξ * D Θ ξ u ∂(stdPi k)) else 0
    else 0)
  by_cases hc : cls p.mat p.tr t = oppClass p.mat p.tr k
  · simp only [hc]
    have hC := contAt_star p.mat p.tr p.σ hA hk.le
    have hs := locReg_stGA p.mat p.tr p.σ hA.1 k Θ hC
    have hArow : LocReg A Θ :=
      locReg_aRow p.mat p.tr (P := id) (fun q s t => locReg_pgM Θ q s t) hs
        (fun s => locReg_eg s) t
    have hX : LocReg X Θ :=
      locReg_inp_zGA p.mat p.tr p.σ hA.1 Θ hC k fun ha =>
        (regAt_lift p.mat p.tr p.σ k ha).2 (hA.2.2.1 k hk)
    have hAX := stagePrefixAverage p hI h (F := fun θ ξ => A θ ξ * X θ ξ) (hArow.mul hX)
    let U : Fin k → ∀ n, (Fin n → Fin (k+1) → ℝ) → ℝ := fun u n E =>
      if cls p.mat p.tr u = cls p.mat p.tr k then
        cholRec (cls p.mat p.tr) (stageGram p k n E) k u *
          ((∑ i, A (ψhat n E) (Fin.init (E i)) * D (ψhat n E) (Fin.init (E i)) u) / n)
      else 0
    let V : Fin k → ℝ := fun u =>
      if cls p.mat p.tr u = cls p.mat p.tr k then
        cholRec (cls p.mat p.tr) (gramG p.mat p.tr p.σ p.φ k Θ) k u *
          (∫ ξ, A Θ ξ * D Θ ξ u ∂(stdPi k))
      else 0
    have huv : ∀ u, CvI I (fun n => Limits.weightLaw n (k+1)) (U u) (V u) := by
      intro u
      by_cases hu : cls p.mat p.tr u = cls p.mat p.tr k
      · simp only [U, V, hu]
        exact CvI.mul hI (hL u)
          (stagePrefixAverage p hI h (F := fun θ ξ => A θ ξ * D θ ξ u)
            (hArow.mul (locReg_sg hs 1 u)))
      · simp only [U, V, hu]
        exact CvI.const hI 0
    have hsum := CvI.finset_sum hI Finset.univ (X := U) (a := V) (fun u _ => huv u)
    exact CvI.sub hI hAX hsum
  · simp only [hc]
    exact CvI.const hI 0

/-- The regular LLN gives convergence of the new stored moment. -/
lemma stageSlot_moment (hI : RateIdeal I 2) (hA : p.Global) (hk : k < p.K)
    (h : StageCvI p I k) : RowSlotCvI p I k 4 := by
  intro t
  change CvI I (fun n => Limits.weightLaw n (k+1)) (fun n E =>
    if (t : ℕ) = k then
      (∑ i, p.ψ k (fun b : Fin k => pg (p.hat k n (initCol E)) 4 b b)
        (zG p.mat p.tr p.σ p.φ k (p.hat k n (initCol E)) (Fin.init (E i)))) / n
    else 0)
    (if (t : ℕ) = k then ∫ ξ, p.ψ k (fun b : Fin k => pg (p.star k) 4 b b) (p.row k ξ) ∂(stdPi k)
    else 0)
  by_cases ht : (t : ℕ) = k
  · simp only [ht]
    exact stagePrefixAverage p hI h
      (locReg_mom_zGA p.mat p.tr p.σ hA.1 hA.2.1 (p.star k)
        (contAt_star p.mat p.tr p.σ hA hk.le) (hA.2.2.2 k hk.le))
  · simp only [ht]
    exact CvI.const hI 0

section Unrestricted

/-- The unrestricted rate ideal supplies the Gaussian average and the pivot event bounds. -/
lemma stage_newRow {M k : ℕ} (p : Spec M) {I : (ℕ → ℝ≥0∞) → Prop}
    (hI : RateIdeal I 2) (hA : p.Global) (hk : k < p.K)
    (hOK : p.pivots I (k+1)) (h : StageCvI p I k) :
    ∀ q, RowSlotCvI p I k q := by
  let vhat (n : ℕ) (E : Fin n → Fin (k+1) → ℝ) := p.hat k n (initCol E)
  have hC := contAt_star p.mat p.tr p.σ hA hk.le
  have hreg : StageKernel.Regular p.mat p.tr p.σ id (fun _ => p.φ) (fun _ => p.ψ) (p.star k) := by
    refine ⟨fun q i j => locReg_pgM _ q i j, locReg_stGA p.mat p.tr p.σ hA.1 k _ hC, ?_, ?_⟩
    · intro a
      exact locReg_inp_zGA p.mat p.tr p.σ hA.1 _ hC a fun ha =>
        (regAt_lift p.mat p.tr p.σ k ha).2 (hA.2.2.1 a (ha.trans_lt hk))
    · exact locReg_mom_zGA p.mat p.tr p.σ hA.1 hA.2.1 _ hC (hA.2.2.2 k hk.le)
  have hnorm := cvI_norm_parGM hI (θ := vhat)
    (fun s t q => CvI.transport hI (μ' := fun n => Limits.weightLaw n (k+1)) (f := fun _ => initCol)
      (fun n => measurable_initCol n k) (fun n => weightLaw_map_initCol n k) (h s t q))
  have hAvg : StageKernel.Average (I := I) (μ := fun n => Limits.weightLaw n (k+1)) (p.star k) vhat :=
    fun hF => lln_param_reg_I hI hF vhat hnorm
  have hRows := StageKernel.newRow p.mat p.tr p.σ id (fun _ => p.φ) hI
    (fun _ => p.ψ) (p.star k) vhat p.K hk hreg hAvg (fun u hu hl => stageGram_pivot_event p hA hk hu hOK hl)
  exact fun q t => hRows t q

end Unrestricted

end TensorEngine.Programs.GenX.ParamControlled
