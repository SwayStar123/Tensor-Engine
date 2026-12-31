/- Bounded in probability under a measure family (`Tight`): its algebra (sums, products, powers, domination, tail
   bounds). `Stab.BddInProb` is `Tight` for `matsLaw`. -/
import Mathlib.Probability.Moments.Basic

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs

section Tight

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}

/-- Bounded in probability under the family μ. -/
def Tight (μ : ∀ n, Measure (Ω n)) (Y : ∀ n, Ω n → ℝ) : Prop :=
  ∀ δ : ENNReal, 0 < δ → ∃ B : ℝ, ∀ᶠ n in atTop, μ n {ω | B < Y n ω} ≤ δ

/-- Convergence in probability to a constant implies boundedness in probability. -/
lemma Tight.of_tendsto {Y : ∀ n, Ω n → ℝ} (c : ℝ)
    (h : ∀ ε : ℝ, 0 < ε → Tendsto (fun n => μ n {ω | ε ≤ |Y n ω - c|}) atTop (𝓝 0)) : Tight μ Y := by
  intro δ hδ
  refine ⟨c + 1, ?_⟩
  filter_upwards [ENNReal.tendsto_nhds_zero.1 (h 1 one_pos) δ hδ] with n hn
  refine (measure_mono fun ω (hω : c + 1 < Y n ω) => ?_).trans hn
  show 1 ≤ |Y n ω - c|
  linarith [le_abs_self (Y n ω - c)]

lemma Tight.mono {Y Y' : ∀ n, Ω n → ℝ} (h : ∀ᶠ n in atTop, ∀ ω, Y n ω ≤ Y' n ω) (hY' : Tight μ Y') :
    Tight μ Y := by
  intro δ hδ
  obtain ⟨B, hB⟩ := hY' δ hδ
  refine ⟨B, ?_⟩
  filter_upwards [h, hB] with n hn hB'
  exact (measure_mono fun ω (hω : B < Y n ω) => hω.trans_le (hn ω)).trans hB'

lemma tight_const (a : ℝ) : Tight μ fun _ _ => a := fun δ _ => ⟨a, Eventually.of_forall fun n => by simp⟩

lemma Tight.const_mul {Y : ∀ n, Ω n → ℝ} (hY : Tight μ Y) {a : ℝ} (ha : 0 ≤ a) :
    Tight μ fun n ω => a * Y n ω := by
  intro δ hδ
  obtain ⟨B, hB⟩ := hY δ hδ
  refine ⟨a * |B|, hB.mono fun n hn => (measure_mono fun ω (hω : a * |B| < a * Y n ω) => ?_).trans hn⟩
  show B < Y n ω
  by_contra hc
  push Not at hc
  have : a * Y n ω ≤ a * |B| := mul_le_mul_of_nonneg_left (hc.trans (le_abs_self B)) ha
  linarith

lemma Tight.add {Y Z : ∀ n, Ω n → ℝ} (hY : Tight μ Y) (hZ : Tight μ Z) :
    Tight μ fun n ω => Y n ω + Z n ω := by
  intro δ hδ
  obtain ⟨B, hB⟩ := hY (δ / 2) (ENNReal.half_pos hδ.ne')
  obtain ⟨B', hB'⟩ := hZ (δ / 2) (ENNReal.half_pos hδ.ne')
  refine ⟨B + B', ?_⟩
  filter_upwards [hB, hB'] with n h1 h2
  refine (measure_mono (t := {ω | B < Y n ω} ∪ {ω | B' < Z n ω}) ?_).trans
    ((measure_union_le _ _).trans ((add_le_add h1 h2).trans (ENNReal.add_halves δ).le))
  intro ω hω
  have hω' : B + B' < Y n ω + Z n ω := hω
  by_contra hc
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_lt] at hc
  linarith [hc.1, hc.2]

lemma Tight.mul {Y Z : ∀ n, Ω n → ℝ} (hY : Tight μ Y) (hZ : Tight μ Z) (h0 : ∀ n ω, 0 ≤ Z n ω) :
    Tight μ fun n ω => Y n ω * Z n ω := by
  intro δ hδ
  obtain ⟨B, hB⟩ := hY (δ / 2) (ENNReal.half_pos hδ.ne')
  obtain ⟨B', hB'⟩ := hZ (δ / 2) (ENNReal.half_pos hδ.ne')
  refine ⟨|B| * |B'|, ?_⟩
  filter_upwards [hB, hB'] with n h1 h2
  refine (measure_mono (t := {ω | B < Y n ω} ∪ {ω | B' < Z n ω}) ?_).trans
    ((measure_union_le _ _).trans ((add_le_add h1 h2).trans (ENNReal.add_halves δ).le))
  intro ω hω
  have hω' : |B| * |B'| < Y n ω * Z n ω := hω
  by_contra hc
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_lt] at hc
  have := mul_le_mul (hc.1.trans (le_abs_self B)) (hc.2.trans (le_abs_self B')) (h0 n ω) (abs_nonneg B)
  linarith

lemma Tight.pow {Y : ∀ n, Ω n → ℝ} (hY : Tight μ Y) (h0 : ∀ n ω, 0 ≤ Y n ω) (p : ℕ) :
    Tight μ fun n ω => Y n ω ^ p := by
  intro δ hδ
  obtain ⟨B, hB⟩ := hY δ hδ
  refine ⟨|B| ^ p, hB.mono fun n hn => (measure_mono fun ω (hω : |B| ^ p < Y n ω ^ p) => ?_).trans hn⟩
  show B < Y n ω
  by_contra hc
  push Not at hc
  have := pow_le_pow_left₀ (h0 n ω) (hc.trans (le_abs_self B)) p
  linarith

lemma Tight.sum {ι : Type*} (S : Finset ι) {Y : ι → ∀ n, Ω n → ℝ} (h : ∀ i ∈ S, Tight μ (Y i)) :
    Tight μ fun n ω => ∑ i ∈ S, Y i n ω := by
  classical
  induction S using Finset.induction_on with
  | empty => simpa using tight_const (μ := μ) 0
  | insert j S hj ih =>
      simp_rw [Finset.sum_insert hj]
      exact (h j (mem_insert_self j S)).add (ih fun i hi => h i (mem_insert_of_mem hi))

/-- Tightness from tail bounds at every level ε > 0 (reals). -/
lemma tight_of_tail {Y : ∀ n, Ω n → ℝ}
    (h : ∀ ε : ℝ, 0 < ε → ∃ B : ℝ, ∀ᶠ n in atTop, μ n {ω | B < Y n ω} ≤ ENNReal.ofReal ε) :
    Tight μ Y := by
  intro δ hδ
  obtain ⟨ε, hε0, hεδ⟩ := ENNReal.lt_iff_exists_nnreal_btwn.1 hδ
  obtain ⟨B, hB⟩ := h ε (NNReal.coe_pos.2 (ENNReal.coe_pos.1 hε0))
  refine ⟨B, hB.mono fun n hn => hn.trans ?_⟩
  rw [ENNReal.ofReal_coe_nnreal]
  exact hεδ.le

end Tight

end TensorEngine.Programs
