import TensorEngine.Proofs.VardimRate.BorelTails.KernelBall

open Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ} {A : Design mat tr σ φ θ}
    {β : ℝ} {k : ℕ}

lemma measurable_moving (Z : Predictor k) (z : A.ι) (o : A.O)
    {f : (Fin k → ℝ) → ℝ} (hf : Measurable f) (t : ℝ) :
    MeasurableSet (movingEvent A k Z z o f t) :=
  measurableSet_le measurable_const (continuous_abs.measurable.comp ((measurable_winAvg _ fun i =>
    hf.comp ((measurable_pi_apply i).comp (GenX.measurable_resGen mat tr _ (A.meas z) k))).sub_const _))

/-- Charge bad pasts by outer probability; integrate the uniform section bound on the rest. -/
lemma joint_section {n : ℕ} {S : Set (Fin n → Fin k → ℝ)}
    {T : Set (Fin n → Fin (k+1) → ℝ)} (hm : MeasurableSet T)
    {U : (Fin n → Fin k → ℝ) → ℝ≥0∞}
    (h : ∀ᵐ e ∂Limits.weightLaw n k, e ∉ S → stdPi n {w | snocCol (e,w) ∈ T} ≤ U e) :
    Limits.weightLaw n (k+1) T ≤ Limits.weightLaw n k S + ∫⁻ e, U e ∂Limits.weightLaw n k := by
  let μ := Limits.weightLaw n k
  let G := toMeasurable μ S
  let V := initCol ⁻¹' Gᶜ
  have hg : MeasurableSet G := measurableSet_toMeasurable _ _
  have hv : MeasurableSet V := measurable_initCol n k hg.compl
  refine le_trans (measure_mono (t := Vᶜ ∪ V ∩ T) fun e he => ?_)
    ((measure_union_le _ _).trans (add_le_add ?_ ?_))
  · by_cases he' : e ∈ V
    · exact Or.inr ⟨he',he⟩
    exact Or.inl he'
  · rw [weightLaw_initCol_compl hg.compl,compl_compl,measure_toMeasurable]
  have hT := hv.inter hm
  rw [weightLaw_eq_snocCol,Measure.map_apply (measurable_snocCol _ _) hT,
    Measure.prod_apply ((measurable_snocCol _ _) hT)]
  refine lintegral_mono_ae ?_
  filter_upwards [h] with e he
  by_cases hs : e ∈ S
  · refine le_trans (measure_mono (t := ∅) ?_) (by simp)
    intro w hw
    have hu : e ∉ G := by simpa only [V,Set.mem_preimage,Set.mem_compl_iff,initCol_snocCol] using hw.1
    exact hu (subset_toMeasurable μ S hs)
  exact (measure_mono fun w hw => hw.2).trans (he hs)

lemma Design.Adm.off_snoc {o : A.O} {f : (Fin (k+1) → ℝ) → ℝ}
    (h : A.Adm o f) (ho : A.oOut k ≠ o)
    (u v : Fin k → ℝ) (x y : ℝ) (hu : ∀ i : Fin k, A.oOut i = o → u i = v i) :
    f (Fin.snoc (α := fun _ => ℝ) u x) = f (Fin.snoc (α := fun _ => ℝ) v y) := by
  refine h _ _ fun i hi => ?_
  cases i using Fin.lastCases with
  | last => exact (ho hi).elim
  | cast j =>
    rw [Fin.snoc_castSucc,Fin.snoc_castSucc]
    exact hu j hi

lemma Design.Adm.off_average {o : A.O} {f : (Fin (k+1) → ℝ) → ℝ}
    (h : A.Adm o f) (ho : A.oOut k ≠ o) (ν : Measure (Fin k → ℝ))
    (a : EuclideanSpace ℝ (RegIdx mat tr σ φ ν)) (s : ℝ) (u : Fin k → ℝ) (y : ℝ) :
    averagedStep mat tr σ φ ν a s f u = f (Fin.snoc (α := fun _ => ℝ) u y) := by
  simp [averagedStep,rowSmooth,h.off_snoc ho u u _ y fun _ _ => rfl]

lemma Design.Adm.step_average {o : A.O} {f : (Fin (k+1) → ℝ) → ℝ}
    (h : A.Adm o f) (ν : Measure (Fin k → ℝ))
    (a : EuclideanSpace ℝ (RegIdx mat tr σ φ ν)) (s : ℝ) :
    A.Adm o (averagedStep mat tr σ φ ν a s f) := by
  by_cases ho : A.oOut k = o
  · subst o
    exact h.averaged a s
  intro u v huv
  rw [h.off_average ho ν a s u 0,h.off_average ho ν a s v 0]
  exact h.off_snoc ho _ _ _ _ huv

end TensorEngine.Programs.Measurable
