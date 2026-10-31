/- Convergence in probability with bad events in a rate ideal I (`CvI`): the calculus of `CvP` (Programs/Plumbing,
   Degenerate/Chol, General/X/MRowCvp) with `Tendsto … (𝓝 0)` replaced by membership in I. `CvI ProbRate` is `CvP`. -/
import TensorEngine.Proofs.Programs.General.X.MDefs
import TensorEngine.Proofs.Programs.Plumbing
import TensorEngine.Proofs.ProgramsAS.Ideal

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.ProgramsAS

/-- X n → c with every ε-bad-event sequence in I. -/
def CvI (I : (ℕ → ℝ≥0∞) → Prop) {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] (μ : ∀ n, Measure (Ω n))
    (X : ∀ n, Ω n → ℝ) (c : ℝ) : Prop :=
  ∀ ε > 0, I fun n => μ n {ω | ε ≤ |X n ω - c|}

section CvI

variable {I : (ℕ → ℝ≥0∞) → Prop} {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}

lemma CvI.const (hI : RateIdeal I) (c : ℝ) : CvI I μ (fun _ _ => c) c := by
  intro ε hε
  have : ∀ n, {ω : Ω n | ε ≤ |c - c|} = ∅ := fun n => by
    ext ω
    simp [not_le.mpr hε]
  simp_rw [this, measure_empty]
  exact hI.zero

lemma CvI.congr {X Y : ∀ n, Ω n → ℝ} {c : ℝ} (hXY : ∀ n ω, X n ω = Y n ω) (h : CvI I μ X c) : CvI I μ Y c := by
  intro ε hε
  simpa [hXY] using h ε hε

lemma CvI.congr_lim {X : ∀ n, Ω n → ℝ} {c d : ℝ} (hcd : c = d) (h : CvI I μ X c) : CvI I μ X d :=
  hcd ▸ h

lemma CvI.toCvP (hI : RateIdeal I) {X : ∀ n, Ω n → ℝ} {c : ℝ} (h : CvI I μ X c) : Programs.CvP μ X c :=
  fun ε hε => hI.null (h ε hε)

/-- Transport along measure-preserving maps. -/
lemma CvI.transport (hI : RateIdeal I) {Ω' : ℕ → Type*} [∀ n, MeasurableSpace (Ω' n)]
    {μ' : ∀ n, Measure (Ω' n)} [∀ n, IsProbabilityMeasure (μ' n)] {f : ∀ n, Ω' n → Ω n}
    (hf : ∀ n, Measurable (f n)) (hmap : ∀ n, (μ' n).map (f n) = μ n) {X : ∀ n, Ω n → ℝ} {c : ℝ} (h : CvI I μ X c) :
    CvI I μ' (fun n ω => X n (f n ω)) c := by
  intro ε hε
  refine hI.of_le (fun n => prob_le_one) (fun n => ?_) (h ε hε)
  have := Measure.le_map_apply (μ := μ' n) (hf n).aemeasurable {ω | ε ≤ |X n ω - c|}
  rw [hmap n] at this
  exact this

variable [∀ n, IsProbabilityMeasure (μ n)]

/-- Continuous mapping in two variables. -/
lemma CvI.comp₂ (hI : RateIdeal I) {X Y : ∀ n, Ω n → ℝ} {a b : ℝ} (hX : CvI I μ X a) (hY : CvI I μ Y b)
    (F : ℝ → ℝ → ℝ) (hF : ContinuousAt (fun p : ℝ × ℝ => F p.1 p.2) (a, b)) :
    CvI I μ (fun n ω => F (X n ω) (Y n ω)) (F a b) := by
  intro ε hε
  obtain ⟨δ, hδ, hball⟩ := Metric.continuousAt_iff.mp hF ε hε
  have hsub : ∀ n, {ω : Ω n | ε ≤ |F (X n ω) (Y n ω) - F a b|}
      ⊆ {ω | δ ≤ |X n ω - a|} ∪ {ω | δ ≤ |Y n ω - b|} := by
    intro n ω hω
    by_contra hc
    simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at hc
    have hd : dist (X n ω, Y n ω) (a, b) < δ := by
      rw [Prod.dist_eq, Real.dist_eq, Real.dist_eq]
      exact max_lt hc.1 hc.2
    have := hball hd
    rw [Real.dist_eq] at this
    exact absurd hω (not_le.mpr this)
  exact hI.of_le (fun n => prob_le_one) (fun n => (measure_mono (hsub n)).trans (measure_union_le _ _))
    (hI.add (hX δ hδ) (hY δ hδ))

/-- Continuous mapping in one variable. -/
lemma CvI.comp (hI : RateIdeal I) {X : ∀ n, Ω n → ℝ} {a : ℝ} (hX : CvI I μ X a) (F : ℝ → ℝ)
    (hF : ContinuousAt F a) : CvI I μ (fun n ω => F (X n ω)) (F a) :=
  hX.comp₂ hI hX (fun x _ => F x) (hF.comp continuousAt_fst)

lemma CvI.add (hI : RateIdeal I) {X Y : ∀ n, Ω n → ℝ} {a b : ℝ} (hX : CvI I μ X a) (hY : CvI I μ Y b) :
    CvI I μ (fun n ω => X n ω + Y n ω) (a + b) :=
  hX.comp₂ hI hY (· + ·) continuous_add.continuousAt

lemma CvI.sub (hI : RateIdeal I) {X Y : ∀ n, Ω n → ℝ} {a b : ℝ} (hX : CvI I μ X a) (hY : CvI I μ Y b) :
    CvI I μ (fun n ω => X n ω - Y n ω) (a - b) :=
  hX.comp₂ hI hY (· - ·) continuous_sub.continuousAt

lemma CvI.mul (hI : RateIdeal I) {X Y : ∀ n, Ω n → ℝ} {a b : ℝ} (hX : CvI I μ X a) (hY : CvI I μ Y b) :
    CvI I μ (fun n ω => X n ω * Y n ω) (a * b) :=
  hX.comp₂ hI hY (· * ·) continuous_mul.continuousAt

lemma CvI.div (hI : RateIdeal I) {X Y : ∀ n, Ω n → ℝ} {a b : ℝ} (hX : CvI I μ X a) (hY : CvI I μ Y b)
    (hb : b ≠ 0) : CvI I μ (fun n ω => X n ω / Y n ω) (a / b) :=
  hX.comp₂ hI hY (· / ·) (continuousAt_fst.div continuousAt_snd hb)

lemma CvI.sqrt (hI : RateIdeal I) {X : ∀ n, Ω n → ℝ} {a : ℝ} (hX : CvI I μ X a) :
    CvI I μ (fun n ω => Real.sqrt (X n ω)) (Real.sqrt a) :=
  hX.comp hI Real.sqrt Real.continuous_sqrt.continuousAt

lemma CvI.finset_sum (hI : RateIdeal I) {ι : Type*} (s : Finset ι) {X : ι → ∀ n, Ω n → ℝ} {a : ι → ℝ}
    (h : ∀ i ∈ s, CvI I μ (X i) (a i)) : CvI I μ (fun n ω => ∑ i ∈ s, X i n ω) (∑ i ∈ s, a i) := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using CvI.const (μ := μ) hI 0
  | insert j s hj ih =>
      simp_rw [Finset.sum_insert hj]
      exact ((h j (Finset.mem_insert_self j s)).add hI) (ih fun i hi => h i (Finset.mem_insert_of_mem hi))

/-- A quotient whose denominator is nonzero only on events in I converges to a / 0 = 0. -/
lemma CvI.div_of_den_zero (hI : RateIdeal I) {X Y : ∀ n, Ω n → ℝ} (hY : I fun n => μ n {ω | Y n ω ≠ 0}) (a : ℝ) :
    CvI I μ (fun n ω => X n ω / Y n ω) (a / 0) := by
  intro ε hε
  refine hI.of_le (fun n => prob_le_one) (fun n => measure_mono fun ω hω => ?_) hY
  simp only [Set.mem_ofPred_eq, div_zero, sub_zero] at hω ⊢
  intro h0
  rw [h0, div_zero, abs_zero] at hω
  exact absurd hω (not_le.mpr hε)

lemma CvI.inv_of_zero (hI : RateIdeal I) {Y : ∀ n, Ω n → ℝ} (hY : I fun n => μ n {ω | Y n ω ≠ 0}) :
    CvI I μ (fun n ω => (Y n ω)⁻¹) (0 : ℝ)⁻¹ := by
  have h := CvI.div_of_den_zero (μ := μ) hI (X := fun _ _ => (1 : ℝ)) hY 1
  simp only [one_div] at h
  exact h

/-- Entrywise `CvI` of parameter arrays gives convergence in norm with bad events in I. -/
lemma cvI_norm_parGM (hI : RateIdeal I) {k : ℕ} {θ : ∀ n, Ω n → Programs.GenX.ParG k}
    {θ₀ : Programs.GenX.ParG k} (h : ∀ s t q, CvI I μ (fun n ω => θ n ω s t q) (θ₀ s t q)) :
    ∀ δ > 0, I fun n => μ n {ω | δ ≤ ‖θ n ω - θ₀‖} := by
  intro δ hδ
  have hsub : ∀ n, {ω | δ ≤ ‖θ n ω - θ₀‖}
      ⊆ ⋃ p : Fin k × Fin k × Fin 5, {ω | δ ≤ |θ n ω p.1 p.2.1 p.2.2 - θ₀ p.1 p.2.1 p.2.2|} := by
    intro n ω hω
    by_contra hc
    simp only [Set.mem_iUnion, Set.mem_ofPred_eq, not_exists, not_le] at hc
    have : ‖θ n ω - θ₀‖ < δ := by
      refine (pi_norm_lt_iff hδ).2 fun s => (pi_norm_lt_iff hδ).2 fun t => (pi_norm_lt_iff hδ).2 fun q => ?_
      rw [Real.norm_eq_abs]
      exact hc (s, t, q)
    exact absurd hω (not_le.mpr this)
  exact hI.of_le (fun n => prob_le_one) (fun n => (measure_mono (hsub n)).trans (measure_iUnion_fintype_le _ _))
    (hI.finset_sum (a := fun (p : Fin k × Fin k × Fin 5) n => μ n {ω | δ ≤ |θ n ω p.1 p.2.1 p.2.2 - θ₀ p.1 p.2.1 p.2.2|}) Finset.univ
      fun p _ => h p.1 p.2.1 p.2.2 δ hδ)

end CvI

end TensorEngine.ProgramsAS
