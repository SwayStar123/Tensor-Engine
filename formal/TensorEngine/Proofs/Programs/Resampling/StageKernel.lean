/- The five new resampling slots under Gaussian average and pivot control. -/
import TensorEngine.Proofs.Programs.General.X.MRowAlg
import TensorEngine.Proofs.Programs.Rate.Param
import TensorEngine.Proofs.Programs.Resampling.StageLaws

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

variable {order : ℕ}

open Rate NonSmooth

/-- A stage input or moment map; its parameter can carry an external covariate. -/
abbrev StageMap := (j : ℕ) → (Fin j → ℝ) → (Fin j → ℝ) → ℝ

namespace StageKernel

variable {M k : ℕ} {V : Type*} [SeminormedAddCommGroup V]
  (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (get : V → ParG k) (φ : V → StageMap)

abbrev state (v : V) (ξ : Fin k → ℝ) := stG mat tr σ (φ v) k (get v) ξ
abbrev input (j : ℕ) (v : V) (ξ : Fin k → ℝ) :=
  inpM σ (φ v) (get v) k j (zG mat tr σ (φ v) k (get v) ξ)

abbrev prefixGram (v : V) {n : ℕ} (E : Fin n → Fin (k+1) → ℝ) :=
  empGramM σ (φ v) (get v) (fun i => zG mat tr σ (φ v) k (get v) (Fin.init (E i)))

abbrev popGram (v : V) := gramG mat tr σ (φ v) k (get v)

/-- Regularity needed for the five new slots, at the limiting stage parameter. -/
structure Regular (ψ : V → StageMap) (v₀ : V) : Prop where
  slot : ∀ q a b, LocReg (fun v (_ : Fin k → ℝ) => pg (get v) q a b) v₀
  state : ∀ i j, LocReg (fun v ξ => state mat tr σ get φ v ξ i j) v₀
  input : ∀ j, LocReg (input mat tr σ get φ j) v₀
  moment : LocReg (fun v ξ => ψ v k (fun b => pg (get v) 4 b b)
    (zG mat tr σ (φ v) k (get v) ξ)) v₀

variable {I : (ℕ → ℝ≥0∞) → Prop} {μ : ∀ n, Measure (Fin n → Fin (k+1) → ℝ)}
  (hI : RateIdeal I order) (ψ : V → StageMap) (v₀ : V)
  (vhat : ∀ n, (Fin n → Fin (k+1) → ℝ) → V)

/-- The boundary supplies concentration of regular Gaussian averages. -/
abbrev Average : Prop :=
  ∀ {F : V → (Fin (k+1) → ℝ) → ℝ}, LocReg F v₀ →
    CvI I μ (fun n E => (∑ i, F (vhat n E) (E i)) / n)
      (∫ ξ, F v₀ ξ ∂(stdPi (k+1)))

/-- A used pivot is nonzero at the limit or is zero outside an event in the ideal. -/
abbrev PivotOK (K : ℕ) : Prop :=
  ∀ u ≤ k, usedLater mat K u →
    cholRec (cls mat tr) (popGram mat tr σ get φ v₀) u u ≠ 0 ∨
      I (fun n => μ n {E | cholRec (cls mat tr) (prefixGram mat tr σ get φ (vhat n E) E) u u ≠ 0})

private lemma averagePrefix (hAvg : Average (I := I) (μ := μ) v₀ vhat)
    {F : V → (Fin k → ℝ) → ℝ} (hF : LocReg F v₀) :
    CvI I μ (fun n E => (∑ i, F (vhat n E) (Fin.init (E i))) / n)
      (∫ ξ, F v₀ ξ ∂(stdPi k)) := by
  have h := hAvg (hF.comp_map (g := id) rfl (fun _ _ => le_rfl)
    (r := Fin.init) (measurable_init k) norm_init_le (stdPi_map_init k))
  simp only [id_eq] at h
  rw [← integral_map (measurable_init k).aemeasurable hF.1.aestronglyMeasurable, stdPi_map_init] at h
  exact h

/-- One slot of the established stage-array convergence. -/
abbrev RowCvI (K : ℕ) (t : Fin (k+1)) (q : Fin 5) :=
  CvI I μ (fun n E => newRowHat mat tr σ (φ (vhat n E)) (ψ (vhat n E)) K k (get (vhat n E)) E t q)
    (newRowStar mat tr σ (φ v₀) (ψ v₀) K k (get v₀) t q)

abbrev CholCvI :=
  ∀ t, CvI I μ
    (fun n E => cholRec (cls mat tr) (prefixGram mat tr σ get φ (vhat n E) E) k t)
    (cholRec (cls mat tr) (popGram mat tr σ get φ v₀) k t)

include hI in
set_option maxHeartbeats 1000000 in
lemma cholesky (K : ℕ) (hk : k < K)
    (hInput : ∀ j, LocReg (input mat tr σ get φ j) v₀)
    (hAvg : Average (I := I) (μ := μ) v₀ vhat)
    (hPiv : PivotOK mat tr σ get φ (I := I) (μ := μ) v₀ vhat K) :
    CholCvI mat tr σ get φ (I := I) (μ := μ) v₀ vhat := by
  let Γ (n : ℕ) (E : Fin n → Fin (k+1) → ℝ) := prefixGram mat tr σ get φ (vhat n E) E
  let Γ₀ := popGram mat tr σ get φ v₀
  have hΓ (a b : ℕ) : CvI I μ (fun n E => Γ n E a b) (Γ₀ a b) :=
    averagePrefix v₀ vhat hAvg ((hInput a).mul (hInput b))
  exact cholRec_cvI_deg (cls mat tr) hI Γ Γ₀ hΓ k
    (fun u hu hc => hPiv u hu.le (usedLater_of mat hu hk ((cls_eq_iff mat tr).1 hc).1.symm))

set_option maxHeartbeats 1000000 in
include hI in
lemma noiseSlot (K : ℕ) (reg : Regular mat tr σ get φ ψ v₀)
    (hAvg : Average (I := I) (μ := μ) v₀ vhat) (t : Fin (k+1))
     : RowCvI mat tr σ get φ (I := I) (μ := μ) ψ v₀ vhat K t 1 := by
  let D (v : V) (ξ : Fin k → ℝ) := sg (state mat tr σ get φ v ξ) 1 t
  change CvI I μ (fun n E => if cls mat tr t = oppClass mat tr k then
    (∑ i, D (vhat n E) (Fin.init (E i)) * E i (Fin.last k)) / n else 0) 0
  by_cases ht : cls mat tr t = oppClass mat tr k
  · simp only [ite_eq_left ht]
    have hD : LocReg D v₀ := locReg_sg reg.state 1 t
    have hF := (hD.comp_map (g := id) rfl (fun _ _ => le_rfl)
      (r := Fin.init) (measurable_init k) norm_init_le (stdPi_map_init k)).mul
        (LocReg.of_pl (pseudoLipschitz_coord (Fin.last k)))
    have hv := hAvg hF
    simp only [id_eq] at hv
    rw [integral_init_mul_last_meas hD.1] at hv
    exact hv
  · simp only [ite_eq_right ht]
    exact CvI.const hI 0

set_option maxHeartbeats 1000000 in
include hI in
lemma transposeSlot (K : ℕ) (reg : Regular mat tr σ get φ ψ v₀)
    (hAvg : Average (I := I) (μ := μ) v₀ vhat) (t : Fin (k+1))
    (hL : CholCvI mat tr σ get φ (I := I) (μ := μ) v₀ vhat) : RowCvI mat tr σ get φ (I := I) (μ := μ) ψ v₀ vhat K t 2 := by
  let Γ (n : ℕ) (E : Fin n → Fin (k+1) → ℝ) := prefixGram mat tr σ get φ (vhat n E) E
  let Γ₀ := popGram mat tr σ get φ v₀
  let A (v : V) (ξ : Fin k → ℝ) := aRow mat tr (get v) (state mat tr σ get φ v ξ) (eg ξ) t
  let X := input mat tr σ get φ k
  let D (u : Fin k) (v : V) (ξ : Fin k → ℝ) := sg (state mat tr σ get φ v ξ) 1 u
  let U (u : Fin k) (n : ℕ) (E : Fin n → Fin (k+1) → ℝ) :=
    if cls mat tr u = cls mat tr k then cholRec (cls mat tr) (Γ n E) k u *
      ((∑ i, A (vhat n E) (Fin.init (E i)) * D u (vhat n E) (Fin.init (E i))) / n) else 0
  let B (u : Fin k) := if cls mat tr u = cls mat tr k then cholRec (cls mat tr) Γ₀ k u *
    (∫ ξ, A v₀ ξ * D u v₀ ξ ∂(stdPi k)) else 0
  change CvI I μ
    (fun n E => if cls mat tr t = oppClass mat tr k then
      (∑ i, A (vhat n E) (Fin.init (E i)) * X (vhat n E) (Fin.init (E i))) / n - ∑ u, U u n E else 0)
    (if cls mat tr t = oppClass mat tr k then
      (∫ ξ, A v₀ ξ * X v₀ ξ ∂(stdPi k)) - ∑ u, B u else 0)
  by_cases ht : cls mat tr t = oppClass mat tr k
  · simp only [ite_eq_left ht]
    have hA : LocReg A v₀ := locReg_aRow mat tr (P := get) reg.slot reg.state (fun j => locReg_eg j) t
    have hAX := averagePrefix v₀ vhat hAvg (hA.mul (reg.input k))
    have hU (u : Fin k) : CvI I μ (U u) (B u) := by
      by_cases hu : cls mat tr u = cls mat tr k
      · simp only [U, B, ite_eq_left hu]
        have hD : LocReg (D u) v₀ := locReg_sg reg.state 1 u
        exact CvI.mul hI (hL u) (averagePrefix v₀ vhat hAvg (hA.mul hD))
      · simp only [U, B, ite_eq_right hu]
        exact CvI.const hI 0
    exact CvI.sub hI hAX (CvI.finset_sum hI Finset.univ (fun u _ => hU u))
  · simp only [ite_eq_right ht]
    exact CvI.const hI 0

set_option maxHeartbeats 1000000 in
include hI in
lemma inverseSlot (K : ℕ) (reg : Regular mat tr σ get φ ψ v₀)
    (hAvg : Average (I := I) (μ := μ) v₀ vhat) (t : Fin (k+1))
    (hL : CholCvI mat tr σ get φ (I := I) (μ := μ) v₀ vhat)
    (hPiv : PivotOK mat tr σ get φ (I := I) (μ := μ) v₀ vhat K) : RowCvI mat tr σ get φ (I := I) (μ := μ) ψ v₀ vhat K t 3 := by
  let Γ (n : ℕ) (E : Fin n → Fin (k+1) → ℝ) := prefixGram mat tr σ get φ (vhat n E) E
  let Γ₀ := popGram mat tr σ get φ v₀
  change CvI I μ (fun n E => if (t : ℕ) = k ∧ usedLater mat K k then
    (cholRec (cls mat tr) (Γ n E) k k)⁻¹ else 0)
    (if (t : ℕ) = k ∧ usedLater mat K k then (cholRec (cls mat tr) Γ₀ k k)⁻¹ else 0)
  by_cases ht : (t : ℕ) = k ∧ usedLater mat K k
  · simp only [ite_eq_left ht]
    exact inv_pivot_cvI_deg hI (hL k) (hPiv k le_rfl ht.2)
  · simp only [ite_eq_right ht]
    exact CvI.const hI 0

set_option maxHeartbeats 1000000 in
include hI in
lemma momentSlot (K : ℕ) (reg : Regular mat tr σ get φ ψ v₀)
    (hAvg : Average (I := I) (μ := μ) v₀ vhat) (t : Fin (k+1))
     : RowCvI mat tr σ get φ (I := I) (μ := μ) ψ v₀ vhat K t 4 := by
  change CvI I μ (fun n E => if (t : ℕ) = k then
    (∑ i, ψ (vhat n E) k (fun b => pg (get (vhat n E)) 4 b b)
      (zG mat tr σ (φ (vhat n E)) k (get (vhat n E)) (Fin.init (E i)))) / n else 0)
    (if (t : ℕ) = k then ∫ ξ, ψ v₀ k (fun b => pg (get v₀) 4 b b)
      (zG mat tr σ (φ v₀) k (get v₀) ξ) ∂(stdPi k) else 0)
  by_cases ht : (t : ℕ) = k
  · simp only [ite_eq_left ht]
    exact averagePrefix v₀ vhat hAvg reg.moment
  · simp only [ite_eq_right ht]
    exact CvI.const hI 0


set_option maxHeartbeats 1000000 in
include hI in
/-- The same five-slot calculation works on unrestricted or rate-restricted width laws. -/
theorem newRow (K : ℕ) (hk : k < K) (reg : Regular mat tr σ get φ ψ v₀)
    (hAvg : Average (I := I) (μ := μ) v₀ vhat)
    (hPiv : PivotOK mat tr σ get φ (I := I) (μ := μ) v₀ vhat K) :
    ∀ t q, CvI I μ
      (fun n E => newRowHat mat tr σ (φ (vhat n E)) (ψ (vhat n E)) K k (get (vhat n E)) E t q)
      (newRowStar mat tr σ (φ v₀) (ψ v₀) K k (get v₀) t q) := by
  have hL := cholesky mat tr σ get φ hI v₀ vhat K hk reg.input hAvg hPiv
  intro t q
  fin_cases q
  · exact hL t
  · exact noiseSlot mat tr σ get φ hI ψ v₀ vhat K reg hAvg t
  · exact transposeSlot mat tr σ get φ hI ψ v₀ vhat K reg hAvg t hL
  · exact inverseSlot mat tr σ get φ hI ψ v₀ vhat K reg hAvg t hL hPiv
  · exact momentSlot mat tr σ get φ hI ψ v₀ vhat K reg hAvg t

end StageKernel
end TensorEngine.Programs.GenX.ParamControlled
