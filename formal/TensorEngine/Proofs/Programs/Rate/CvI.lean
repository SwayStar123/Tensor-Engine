/- Convergence in probability with bad events in a rate ideal I (`CvI`): the calculus of `CvP` with `Tendsto … (𝓝 0)`
   replaced by membership in I. `CvI ProbRate` is `CvP`. -/
import TensorEngine.Proofs.Programs.Rate.Ideal

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Rate

/-- X n → c with every ε-bad-event sequence in I. -/
def CvI {ι : Type*} (I : (ι → ℝ≥0∞) → Prop) {Ω : ι → Type*} [∀ n, MeasurableSpace (Ω n)] (μ : ∀ n, Measure (Ω n))
    (X : ∀ n, Ω n → ℝ) (c : ℝ) : Prop :=
  ∀ ε > 0, I fun n => μ n {ω | ε ≤ |X n ω - c|}

section CvI

variable {ι : Type*} {I : (ι → ℝ≥0∞) → Prop} {Ω : ι → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}

lemma CvI.const (hI : RateClosed I) (c : ℝ) : CvI I μ (fun _ _ => c) c := by
  intro ε hε
  have : ∀ n, {ω : Ω n | ε ≤ |c - c|} = ∅ := fun n => by
    ext ω
    simp [not_le.mpr hε]
  simp_rw [this, measure_empty]
  exact hI.zero

lemma CvI.congr {X Y : ∀ n, Ω n → ℝ} {c : ℝ} (hXY : ∀ n ω, X n ω = Y n ω) (h : CvI I μ X c) : CvI I μ Y c := by
  intro ε hε
  simpa [hXY] using h ε hε

/-- Transport along measure-preserving maps. -/
lemma CvI.transport (hI : RateClosed I) {Ω' : ι → Type*} [∀ n, MeasurableSpace (Ω' n)]
    {μ' : ∀ n, Measure (Ω' n)} {f : ∀ n, Ω' n → Ω n}
    (hf : ∀ n, Measurable (f n)) (hmap : ∀ n, (μ' n).map (f n) = μ n) {X : ∀ n, Ω n → ℝ} {c : ℝ} (h : CvI I μ X c) :
    CvI I μ' (fun n ω => X n (f n ω)) c := by
  intro ε hε
  refine hI.mono (fun n => ?_) (h ε hε)
  have := Measure.le_map_apply (μ := μ' n) (hf n).aemeasurable {ω | ε ≤ |X n ω - c|}
  rw [hmap n] at this
  exact this

/-- A smaller ideal gives a stronger convergence. -/
lemma CvI.of_subset {J : (ι → ℝ≥0∞) → Prop} (hIJ : ∀ {a}, I a → J a) {X : ∀ n, Ω n → ℝ} {c : ℝ} (h : CvI I μ X c) :
    CvI J μ X c :=
  fun ε hε => hIJ (h ε hε)

lemma CvI.congr_lim {X : ∀ n, Ω n → ℝ} {c c' : ℝ} (h : CvI I μ X c) (e : c = c') : CvI I μ X c' := e ▸ h

lemma CvI.abs_sub {X : ∀ n, Ω n → ℝ} {c : ℝ} (h : CvI I μ X c) : CvI I μ (fun n ω => |X n ω - c|) 0 :=
  fun ε hε => by simpa only [sub_zero, abs_abs] using h ε hε

/-- Continuous mapping in two variables. -/
lemma CvI.comp₂ (hI : RateClosed I) {X Y : ∀ n, Ω n → ℝ} {a b : ℝ} (hX : CvI I μ X a) (hY : CvI I μ Y b)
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
  exact hI.mono (fun n => (measure_mono (hsub n)).trans (measure_union_le _ _))
    (hI.add (hX δ hδ) (hY δ hδ))

/-- Continuous mapping in one variable. -/
lemma CvI.comp (hI : RateClosed I) {X : ∀ n, Ω n → ℝ} {a : ℝ} (hX : CvI I μ X a) (F : ℝ → ℝ)
    (hF : ContinuousAt F a) : CvI I μ (fun n ω => F (X n ω)) (F a) :=
  hX.comp₂ hI hX (fun x _ => F x) (hF.comp continuousAt_fst)

lemma CvI.add (hI : RateClosed I) {X Y : ∀ n, Ω n → ℝ} {a b : ℝ} (hX : CvI I μ X a) (hY : CvI I μ Y b) :
    CvI I μ (fun n ω => X n ω + Y n ω) (a + b) :=
  hX.comp₂ hI hY (· + ·) continuous_add.continuousAt

lemma CvI.sub (hI : RateClosed I) {X Y : ∀ n, Ω n → ℝ} {a b : ℝ} (hX : CvI I μ X a) (hY : CvI I μ Y b) :
    CvI I μ (fun n ω => X n ω - Y n ω) (a - b) :=
  hX.comp₂ hI hY (· - ·) continuous_sub.continuousAt

lemma CvI.mul (hI : RateClosed I) {X Y : ∀ n, Ω n → ℝ} {a b : ℝ} (hX : CvI I μ X a) (hY : CvI I μ Y b) :
    CvI I μ (fun n ω => X n ω * Y n ω) (a * b) :=
  hX.comp₂ hI hY (· * ·) continuous_mul.continuousAt

lemma CvI.div (hI : RateClosed I) {X Y : ∀ n, Ω n → ℝ} {a b : ℝ} (hX : CvI I μ X a) (hY : CvI I μ Y b)
    (hb : b ≠ 0) : CvI I μ (fun n ω => X n ω / Y n ω) (a / b) :=
  hX.comp₂ hI hY (· / ·) (continuousAt_fst.div continuousAt_snd hb)

lemma CvI.sqrt (hI : RateClosed I) {X : ∀ n, Ω n → ℝ} {a : ℝ} (hX : CvI I μ X a) :
    CvI I μ (fun n ω => Real.sqrt (X n ω)) (Real.sqrt a) :=
  hX.comp hI Real.sqrt Real.continuous_sqrt.continuousAt

lemma CvI.finset_sum (hI : RateClosed I) {κ : Type*} (S : Finset κ) {X : κ → ∀ n, Ω n → ℝ} {a : κ → ℝ}
    (h : ∀ i ∈ S, CvI I μ (X i) (a i)) : CvI I μ (fun n ω => ∑ i ∈ S, X i n ω) (∑ i ∈ S, a i) := by
  classical
  induction S using Finset.induction_on with
  | empty => simpa using CvI.const (μ := μ) hI 0
  | insert j S hj ih =>
      simp_rw [Finset.sum_insert hj]
      exact ((h j (Finset.mem_insert_self j S)).add hI) (ih fun i hi => h i (Finset.mem_insert_of_mem hi))

/-- A quotient whose denominator is nonzero only on events in I converges to a / 0 = 0. -/
lemma CvI.div_of_den_zero (hI : RateClosed I) {X Y : ∀ n, Ω n → ℝ} (hY : I fun n => μ n {ω | Y n ω ≠ 0}) (a : ℝ) :
    CvI I μ (fun n ω => X n ω / Y n ω) (a / 0) := by
  intro ε hε
  refine hI.mono (fun n => measure_mono fun ω hω => ?_) hY
  simp only [Set.mem_ofPred_eq, div_zero, sub_zero] at hω ⊢
  intro h0
  rw [h0, div_zero, abs_zero] at hω
  exact absurd hω (not_le.mpr hε)

lemma CvI.inv_of_zero (hI : RateClosed I) {Y : ∀ n, Ω n → ℝ} (hY : I fun n => μ n {ω | Y n ω ≠ 0}) :
    CvI I μ (fun n ω => (Y n ω)⁻¹) (0 : ℝ)⁻¹ := by
  have h := CvI.div_of_den_zero (μ := μ) hI (X := fun _ _ => (1 : ℝ)) hY 1
  simp only [one_div] at h
  exact h

/-- **Approximation.** A family within every tolerance of c, up to an error converging to a smaller limit and off
    an event in I, converges to c with rate I. -/
theorem CvI.of_approx (hI : RateClosed I) {X : ∀ n, Ω n → ℝ} {c : ℝ}
    (h : ∀ ε > 0, ∃ (B : ∀ n, Set (Ω n)) (Y : ∀ n, Ω n → ℝ) (y : ℝ), (I fun n => μ n (B n)) ∧ CvI I μ Y y ∧ y < ε ∧
      ∀ n ω, ω ∉ B n → |X n ω - c| ≤ Y n ω) : CvI I μ X c := by
  intro ε hε
  obtain ⟨B, Y, y, hB, hY, hy, hle⟩ := h ε hε
  refine hI.subset (fun n ω hω => ?_) (hI.union hB (hY (ε - y) (sub_pos.2 hy)))
  by_cases hb : ω ∈ B n
  · exact Or.inl hb
  · exact Or.inr ((sub_le_sub_right (hω.trans (hle n ω hb)) y).trans (le_abs_self _))

/-- A sequence dominated by one that tends to 0 with rate I, off an event in I, tends to 0 with rate I. -/
lemma CvI.of_dom (hI : RateClosed I) {B : ∀ n, Set (Ω n)} {X Y : ∀ n, Ω n → ℝ} (hB : I fun n => μ n (B n))
    (hY : CvI I μ Y 0) (h : ∀ n ω, ω ∉ B n → |X n ω| ≤ Y n ω) : CvI I μ X 0 :=
  .of_approx hI fun _ hε => ⟨B, Y, 0, hB, hY, hε, fun n ω hω => by simpa only [sub_zero] using h n ω hω⟩

/-- A sequence dominated pointwise in absolute value by one tending to 0 with rate I does too. -/
lemma CvI.zero_of_abs_le (hI : RateClosed I) {X Y : ∀ n, Ω n → ℝ} (hY : CvI I μ Y 0) (h : ∀ n ω, |X n ω| ≤ Y n ω) :
    CvI I μ X 0 :=
  CvI.of_dom hI (B := fun _ => ∅) (hI.of_eq_zero fun _ => measure_empty) hY fun n ω _ => h n ω

/-- The sup norm of a vector of sequences tends to 0 with rate I when every coordinate does. -/
lemma CvI.norm_pi (hI : RateClosed I) {a : ℕ} {Z : Fin a → ∀ n, Ω n → ℝ} {z : Fin a → ℝ}
    (h : ∀ c, CvI I μ (Z c) (z c)) : CvI I μ (fun n ω => ‖(fun c => Z c n ω) - z‖) 0 := by
  have hs := (CvI.finset_sum hI Finset.univ fun c _ => (h c).abs_sub).congr_lim (c' := 0) (by simp)
  refine CvI.zero_of_abs_le hI hs fun n ω => ?_
  rw [abs_of_nonneg (norm_nonneg _)]
  exact (pi_norm_le_iff_of_nonneg (Finset.sum_nonneg fun c _ => abs_nonneg _)).2 fun c => by
    simpa only [Pi.sub_apply, Real.norm_eq_abs] using
      Finset.single_le_sum (f := fun c => |Z c n ω - z c|) (fun c _ => abs_nonneg _) (Finset.mem_univ c)

end CvI

end TensorEngine.Rate
