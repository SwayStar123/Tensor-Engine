/- The `CvI` calculus only needs closure of the class of bad-event probabilities.
   For a null class such as a rate ideal it implies convergence in probability; `CvI ProbRate` is `CvP`. -/
import Mathlib.Dynamics.Ergodic.MeasurePreserving
import Mathlib.MeasureTheory.Constructions.BorelSpace.Real
import TensorEngine.Proofs.Programs.Rate.Ideal

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Rate

/-- For each ε > 0, the probabilities of deviations from c by at least ε belong to I. -/
def CvI {ι : Type*} (I : (ι → ℝ≥0∞) → Prop) {Ω : ι → Type*} [∀ n, MeasurableSpace (Ω n)] (μ : ∀ n, Measure (Ω n))
    (X : ∀ n, Ω n → ℝ) (c : ℝ) : Prop :=
  ∀ ε > 0, I fun n => μ n {ω | ε ≤ |X n ω - c|}

section CvI

variable {ι : Type*} {I : (ι → ℝ≥0∞) → Prop} {Ω : ι → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}

lemma CvI.const (hI : RateClosed I) (c : ℝ) : CvI I μ (fun _ _ => c) c := by
  intro ε hε
  exact hI.of_eq_zero fun _ => by simp [not_le.mpr hε]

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

/-- Continuous mapping of a finite tuple that stays in a set, F continuous within it. -/
lemma CvI.comp_pi_within (hI : RateClosed I) {κ : Type*} [Fintype κ] {X : κ → ∀ n, Ω n → ℝ} {a : κ → ℝ}
    (h : ∀ i, CvI I μ (X i) (a i)) {s : Set (κ → ℝ)} (hs : ∀ n ω, (fun i => X i n ω) ∈ s) (F : (κ → ℝ) → ℝ)
    (hF : ContinuousWithinAt F s a) : CvI I μ (fun n ω => F (fun i => X i n ω)) (F a) := by
  intro ε hε
  obtain ⟨δ, hδ, hball⟩ := Metric.continuousWithinAt_iff.mp hF ε hε
  refine hI.subset (fun n ω hω => ?_) (hI.biUnion Finset.univ fun i _ => h i δ hδ)
  by_contra hc
  have hd : dist (fun i => X i n ω) a < δ :=
    (dist_pi_lt_iff hδ).2 fun i => by
      rw [Real.dist_eq]
      exact lt_of_not_ge fun hi => hc (Set.mem_iUnion₂.mpr ⟨i, Finset.mem_univ i, hi⟩)
  have hf := hball (hs n ω) hd
  rw [Real.dist_eq] at hf
  exact hf.not_ge hω

/-- Continuous mapping of a finite tuple. -/
lemma CvI.comp_pi (hI : RateClosed I) {κ : Type*} [Fintype κ] {X : κ → ∀ n, Ω n → ℝ} {a : κ → ℝ}
    (h : ∀ i, CvI I μ (X i) (a i)) (F : (κ → ℝ) → ℝ) (hF : ContinuousAt F a) :
    CvI I μ (fun n ω => F (fun i => X i n ω)) (F a) :=
  CvI.comp_pi_within hI h (fun _ _ => Set.mem_univ _) F hF.continuousWithinAt

/-- Continuous mapping in two variables. -/
lemma CvI.comp₂ (hI : RateClosed I) {X Y : ∀ n, Ω n → ℝ} {a b : ℝ} (hX : CvI I μ X a) (hY : CvI I μ Y b)
    (F : ℝ → ℝ → ℝ) (hF : ContinuousAt (fun p : ℝ × ℝ => F p.1 p.2) (a, b)) :
    CvI I μ (fun n ω => F (X n ω) (Y n ω)) (F a b) :=
  CvI.comp_pi hI (X := fun i => cond i X Y) (a := fun i => cond i a b)
    (by intro i; cases i; exact hY; exact hX) (fun p => F (p true) (p false))
    (hF.comp (x := fun i : Bool => cond i a b) (f := fun p : Bool → ℝ => (p true, p false))
      ((continuous_apply true).prodMk (continuous_apply false)).continuousAt)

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
  · exact Or.inr ((sub_le_sub_right (le_trans hω (hle n ω hb)) y).trans (le_abs_self _))

/-- Equality off an event in I transfers the limit. -/
lemma CvI.congr_off (hI : RateClosed I) {B : ∀ n, Set (Ω n)} {X Y : ∀ n, Ω n → ℝ} {c : ℝ}
    (hB : I fun n => μ n (B n)) (h : ∀ n ω, ω ∉ B n → X n ω = Y n ω) (hY : CvI I μ Y c) : CvI I μ X c :=
  .of_approx hI fun _ hε => ⟨B, _, 0, hB, hY.abs_sub, hε, fun n ω hω => by rw [h n ω hω]⟩

/-- Deviation probabilities depend only on the laws: equal laws transfer the limit. -/
lemma CvI.of_map_eq {Ω' : ι → Type*} [∀ n, MeasurableSpace (Ω' n)] {μ' : ∀ n, Measure (Ω' n)}
    {X : ∀ n, Ω n → ℝ} {Y : ∀ n, Ω' n → ℝ} {c : ℝ} (hX : ∀ n, Measurable (X n)) (hY : ∀ n, Measurable (Y n))
    (hlaw : ∀ n, (μ n).map (X n) = (μ' n).map (Y n)) (h : CvI I μ' Y c) : CvI I μ X c := by
  intro ε hε
  have hs : MeasurableSet {v : ℝ | ε ≤ |v - c|} := measurableSet_le measurable_const
    (continuous_abs.measurable.comp (measurable_id.sub_const c))
  have he (n : ι) : μ n {ω | ε ≤ |X n ω - c|} = μ' n {ω | ε ≤ |Y n ω - c|} := by
    have := congrArg (fun m : Measure ℝ => m {v : ℝ | ε ≤ |v - c|}) (hlaw n)
    rw [Measure.map_apply (hX n) hs, Measure.map_apply (hY n) hs] at this
    exact this
  simpa only [he] using h ε hε

/-- A limit along measure-preserving maps is a limit under the target laws. -/
lemma CvI.of_measurePreserving {Ω' : ι → Type*} [∀ n, MeasurableSpace (Ω' n)] {μ' : ∀ n, Measure (Ω' n)}
    {f : ∀ n, Ω' n → Ω n} (hf : ∀ n, MeasurePreserving (f n) (μ' n) (μ n)) {X : ∀ n, Ω n → ℝ}
    (hX : ∀ n, Measurable (X n)) {c : ℝ} (h : CvI I μ' (fun n ω => X n (f n ω)) c) : CvI I μ X c :=
  of_map_eq hX (fun n => (hX n).comp (hf n).measurable)
    (fun n => by rw [← (hf n).map_eq, Measure.map_map (hX n) (hf n).measurable] <;> rfl) h

/-- A sequence dominated by one that tends to 0 with rate I, off an event in I, tends to 0 with rate I. -/
lemma CvI.of_dom (hI : RateClosed I) {B : ∀ n, Set (Ω n)} {X Y : ∀ n, Ω n → ℝ} (hB : I fun n => μ n (B n))
    (hY : CvI I μ Y 0) (h : ∀ n ω, ω ∉ B n → |X n ω| ≤ Y n ω) : CvI I μ X 0 :=
  .of_approx hI fun _ hε => ⟨B, Y, 0, hB, hY, hε, fun n ω hω => by simpa only [sub_zero] using h n ω hω⟩

/-- A sequence dominated pointwise in absolute value by one tending to 0 with rate I does too. -/
lemma CvI.zero_of_abs_le (hI : RateClosed I) {X Y : ∀ n, Ω n → ℝ} (hY : CvI I μ Y 0) (h : ∀ n ω, |X n ω| ≤ Y n ω) :
    CvI I μ X 0 :=
  CvI.of_dom hI (B := fun _ => ∅) (hI.of_eq_zero fun _ => measure_empty) hY fun n ω _ => h n ω

/-- X² ≤ W with W tending to 0 with rate I: X does too. -/
lemma CvI.zero_of_sq_le (hI : RateClosed I) {X W : ∀ n, Ω n → ℝ} (hW : CvI I μ W 0)
    (h : ∀ n ω, X n ω ^ 2 ≤ W n ω) : CvI I μ X 0 := by
  intro ε hε
  refine hI.mono (fun n => measure_mono fun ω (hω : ε ≤ |X n ω - 0|) => ?_) (hW (ε ^ 2) (by positivity))
  show ε ^ 2 ≤ |W n ω - 0|
  rw [sub_zero] at hω ⊢
  have := pow_le_pow_left₀ hε.le hω 2
  rw [sq_abs] at this
  exact this.trans ((h n ω).trans (le_abs_self _))

/-- X − Y tending to 0 and Y to c with rate I: X tends to c. -/
lemma CvI.of_sub (hI : RateClosed I) {X Y : ∀ n, Ω n → ℝ} {c : ℝ} (hY : CvI I μ Y c)
    (hd : CvI I μ (fun n ω => X n ω - Y n ω) 0) : CvI I μ X c :=
  ((hd.add hI hY).congr fun n ω => sub_add_cancel _ _).congr_lim (zero_add c)

lemma CvI.zero_of_abs_le_abs (hI : RateClosed I) {X Y : ∀ n, Ω n → ℝ} (hY : CvI I μ Y 0)
    (h : ∀ n ω, |X n ω| ≤ |Y n ω|) : CvI I μ X 0 :=
  CvI.zero_of_abs_le hI hY.abs_sub fun n ω => (h n ω).trans_eq (by rw [sub_zero])

/-- Coordinatewise convergence gives convergence in sup norm. -/
lemma CvI.norm_pi (hI : RateClosed I) {κ : Type*} [Fintype κ] {Z : κ → ∀ n, Ω n → ℝ} {z : κ → ℝ}
    (h : ∀ c, CvI I μ (Z c) (z c)) : CvI I μ (fun n ω => ‖(fun c => Z c n ω) - z‖) 0 :=
  (CvI.comp_pi hI h (fun x => ‖x - z‖) (continuous_id.sub continuous_const).norm.continuousAt).congr_lim (by simp)

end CvI

section Ideal

variable {I : (ℕ → ℝ≥0∞) → Prop} {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}

/-- A deterministic convergent sequence converges with bad events in every rate ideal. -/
lemma CvI.of_tendsto {s : ℕ} (hI : RateIdeal I s) [∀ n, IsProbabilityMeasure (μ n)] {a : ℕ → ℝ} {c : ℝ}
    (h : Tendsto a atTop (𝓝 c)) : CvI I μ (fun n _ => a n) c := by
  intro ε hε
  refine hI.mono_eventually (fun _ => prob_le_one) ?_ hI.zero
  filter_upwards [Metric.tendsto_nhds.1 h ε hε] with n hn
  rw [Real.dist_eq] at hn
  simp [not_le.mpr hn]

end Ideal

end TensorEngine.Rate
