/- Bounded in probability under a measure family (`Tight`): its algebra (sums, products, powers, domination, tail
   bounds). `Stab.BddInProb` is `Tight` for `matsLaw`. -/
import Mathlib.Probability.Moments.Basic
import Mathlib.MeasureTheory.Function.ConvergenceInDistribution
import TensorEngine.Proofs.Programs.Plumbing

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs

section Tight

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ P : ∀ n, Measure (Ω n)}

/-- Bounded in probability under the family μ. -/
def Tight (μ : ∀ n, Measure (Ω n)) (Y : ∀ n, Ω n → ℝ) : Prop :=
  ∀ δ : ENNReal, 0 < δ → ∃ B : ℝ, ∀ᶠ n in atTop, μ n {ω | B < Y n ω} ≤ δ

/-- Convergence in probability implies boundedness in probability. -/
lemma cvp_tight {Y : ∀ n, Ω n → ℝ} {τ : ℝ} (h : CvP P Y τ) : Tight P Y := by
  intro δ hδ
  refine ⟨τ + 1, ?_⟩
  filter_upwards [(tendsto_order.1 (h 1 one_pos)).2 δ hδ] with n hn
  refine le_trans (measure_mono fun ω (hω : τ + 1 < Y n ω) => ?_) hn.le
  show 1 ≤ |Y n ω - τ|
  rw [abs_of_nonneg (by linarith)]
  linarith

/-- A vanishing factor times a tight nonnegative factor still converges to zero in probability. -/
theorem small_mul_tight {X Y : ∀ n, Ω n → ℝ} (hX : CvP P X 0) (hY : Tight P Y)
    (hY₀ : ∀ n x, 0 ≤ Y n x) :
    CvP P (fun n x => X n x * Y n x) 0 := by
  intro ε hε
  simp only [sub_zero]
  rw [ENNReal.tendsto_nhds_zero]
  intro δ hδ
  have hδ₂ := ENNReal.half_pos hδ.ne'
  obtain ⟨B, hY⟩ := hY (δ / 2) hδ₂
  let M := |B| + 1
  have hM : 0 < M := by positivity
  have hBM : B < M := (le_abs_self B).trans_lt (lt_add_one _)
  have hX' := (ENNReal.tendsto_nhds_zero.mp (hX (ε / M) (div_pos hε hM))) _ hδ₂
  simp only [sub_zero] at hX'
  filter_upwards [hX', hY] with n hXn hYn
  refine ((measure_mono (t := {x | ε / M ≤ |X n x|} ∪ {x | B < Y n x}) ?_).trans
    ((measure_union_le _ _).trans (add_le_add hXn hYn))).trans (ENNReal.add_halves δ).le
  intro x hx
  by_contra hh
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le, not_lt] at hh
  have hlt := mul_lt_mul'' hh.1 (hh.2.trans_lt hBM) (abs_nonneg _) (hY₀ n x)
  change ε ≤ |X n x * Y n x| at hx
  exact (not_lt_of_ge hx) (by
    rw [abs_mul, abs_of_nonneg (hY₀ n x)]
    exact hlt.trans_eq (div_mul_cancel₀ _ hM.ne'))

/-- A continuous real statistic of a sequence converging in law is bounded in probability. -/
lemma tight_of_tendstoInDistribution [∀ n, IsProbabilityMeasure (μ n)]
    {Ξ E : Type*} [MeasurableSpace Ξ] [TopologicalSpace E] [MeasurableSpace E]
    [OpensMeasurableSpace E] [HasOuterApproxClosed E] {ν : Measure Ξ} [IsProbabilityMeasure ν]
    {X : ∀ n, Ω n → E} {Z : Ξ → E} {g : E → ℝ}
    (h : TendstoInDistribution X atTop Z μ ν) (hg : Continuous g) :
    Tight μ (fun n ω => g (X n ω)) := by
  let E (j : ℕ) : Set (E) := {x | (j : ℝ) ≤ g x}
  have hclosed (j : ℕ) : IsClosed (E j) := isClosed_le continuous_const hg
  have hanti : Antitone E := fun i j hij x hx => (Nat.cast_le.mpr hij : (i : ℝ) ≤ j).trans hx
  have hempty : (⋂ j, E j) = ∅ := by
    ext x
    simp only [Set.mem_iInter, E, Set.mem_ofPred_eq, Set.mem_empty_iff_false, iff_false]
    intro hx
    obtain ⟨j, hj⟩ := exists_nat_gt (g x)
    exact (not_le_of_gt hj) (hx j)
  have ht := tendsto_measure_iInter_atTop (μ := ν.map Z)
    (fun j => (hclosed j).measurableSet.nullMeasurableSet) hanti ⟨0, measure_ne_top _ _⟩
  rw [hempty, measure_empty] at ht
  intro δ hδ
  obtain ⟨j, hj⟩ := (ht.eventually (gt_mem_nhds hδ)).exists
  have hls := ProbabilityMeasure.limsup_measure_closed_le_of_tendsto h.tendsto (hclosed j)
  have hev : ∀ᶠ n in atTop, (μ n).map (X n) (E j) < δ :=
    eventually_lt_of_limsup_lt (hls.trans_lt hj)
  refine ⟨j, hev.mono fun n hn => ?_⟩
  rw [Measure.map_apply_of_aemeasurable (h.forall_aemeasurable n) (hclosed j).measurableSet] at hn
  exact (measure_mono (fun W (hW : (j : ℝ) < g (X n W)) => hW.le)).trans hn.le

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
