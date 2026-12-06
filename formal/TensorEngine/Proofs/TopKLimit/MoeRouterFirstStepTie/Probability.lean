import TensorEngine.Proofs.TopKLimit.Defs
import TensorEngine.Proofs.Limits.Gaussian
import Mathlib.MeasureTheory.Integral.Lebesgue.Markov

open MeasureTheory ProbabilityTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.TopKLimit.FirstStepTie

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
variable {P : ∀ n, Measure (Ω n)}

/-- Uniform eventual control of the tails, without a measurability requirement. -/
def Tight (P : ∀ n, Measure (Ω n)) (X : ∀ n, Ω n → ℝ) : Prop :=
  ∀ δ : ℝ≥0∞, 0 < δ → ∃ M : ℝ, 0 < M ∧ ∀ᶠ n in atTop, P n {x | M ≤ |X n x|} < δ

theorem small_iff {X : ∀ n, Ω n → ℝ} :
    Programs.CvP P X 0 ↔
      ∀ ε : ℝ, 0 < ε → ∀ δ : ℝ≥0∞, 0 < δ → ∀ᶠ n in atTop, P n {x | ε ≤ |X n x|} < δ := by
  simp only [Programs.CvP, sub_zero, ENNReal.tendsto_nhds_zero]
  constructor
  · intro h ε hε δ hδ
    have hh := h ε hε (min δ 1 / 2) (ENNReal.div_pos (lt_min hδ zero_lt_one).ne' (by simp))
    filter_upwards [hh] with n hn
    have hmin : min δ 1 ≠ ⊤ := ne_top_of_le_ne_top ENNReal.one_ne_top (min_le_right _ _)
    have hlt := ENNReal.half_lt_self (lt_min hδ zero_lt_one).ne' hmin
    exact hn.trans_lt (hlt.trans_le (min_le_left _ _))
  · intro h ε hε δ hδ
    exact (h ε hε δ hδ).mono fun _ hn => hn.le

theorem Tight.mono {X Y : ∀ n, Ω n → ℝ} (hY : Tight P Y)
    (h : ∀ᶠ n in atTop, ∀ x, |X n x| ≤ |Y n x|) : Tight P X := by
  intro δ hδ
  obtain ⟨M, hM, hY⟩ := hY δ hδ
  refine ⟨M, hM, ?_⟩
  filter_upwards [h, hY] with n hn hYn
  exact (measure_mono fun x hx => hx.trans (hn x)).trans_lt hYn

theorem small_mono {X Y : ∀ n, Ω n → ℝ} (hY : Programs.CvP P Y 0)
    (h : ∀ᶠ n in atTop, ∀ x, |X n x| ≤ |Y n x|) : Programs.CvP P X 0 := by
  rw [small_iff] at hY ⊢
  intro ε hε δ hδ
  filter_upwards [h, hY ε hε δ hδ] with n hn hYn
  exact (measure_mono fun x hx => hx.trans (hn x)).trans_lt hYn

theorem small_tight {X : ∀ n, Ω n → ℝ} (h : Programs.CvP P X 0) : Tight P X :=
  fun δ hδ => ⟨1, one_pos, (small_iff.mp h) 1 one_pos δ hδ⟩

theorem tight_const (c : ℝ) : Tight P (fun _ _ => c) := by
  intro δ hδ
  refine ⟨|c| + 1, by positivity, Eventually.of_forall fun n => ?_⟩
  have he : {x : Ω n | |c| + 1 ≤ |c|} = ∅ := by ext x; simp
  rw [he, measure_empty]; exact hδ

private theorem two_bad {n : ℕ} {μ : MeasureTheory.Measure (Ω n)} {A B C : Set (Ω n)}
    {δ : ℝ≥0∞} (_hδ : 0 < δ) (hA : μ A < min δ 1 / 2) (hB : μ B < min δ 1 / 2)
    (hC : C ⊆ A ∪ B) : μ C < δ := by
  calc
    μ C ≤ μ A + μ B := (measure_mono hC).trans (measure_union_le A B)
    _ < min δ 1 / 2 + min δ 1 / 2 :=
      ENNReal.add_lt_add hA hB
    _ = min δ 1 := ENNReal.add_halves _
    _ ≤ δ := min_le_left _ _

private theorem half_pos {δ : ℝ≥0∞} (hδ : 0 < δ) : 0 < min δ 1 / 2 :=
  ENNReal.div_pos (lt_min hδ zero_lt_one).ne' (by norm_num)

theorem tight_add {X Y : ∀ n, Ω n → ℝ} (hX : Tight P X) (hY : Tight P Y) :
    Tight P (fun n x => X n x + Y n x) := by
  intro δ hδ
  obtain ⟨A, hA, hX⟩ := hX _ (half_pos hδ)
  obtain ⟨B, hB, hY⟩ := hY _ (half_pos hδ)
  refine ⟨A + B, by positivity, ?_⟩
  filter_upwards [hX, hY] with n hXn hYn
  apply two_bad hδ hXn hYn
  intro x hx
  by_contra hh
  simp only [Set.mem_union, Set.mem_setOf_eq, not_or, not_le] at hh
  exact (not_lt_of_ge hx) ((abs_add_le ..).trans_lt (add_lt_add hh.1 hh.2))

theorem tight_mul {X Y : ∀ n, Ω n → ℝ} (hX : Tight P X) (hY : Tight P Y) :
    Tight P (fun n x => X n x * Y n x) := by
  intro δ hδ
  obtain ⟨A, hA, hX⟩ := hX _ (half_pos hδ)
  obtain ⟨B, hB, hY⟩ := hY _ (half_pos hδ)
  refine ⟨A * B, by positivity, ?_⟩
  filter_upwards [hX, hY] with n hXn hYn
  apply two_bad hδ hXn hYn
  intro x hx
  by_contra hh
  simp only [Set.mem_union, Set.mem_setOf_eq, not_or, not_le] at hh
  exact (not_lt_of_ge hx) ((abs_mul ..).trans_lt
    (mul_lt_mul'' hh.1 hh.2 (abs_nonneg _) (abs_nonneg _)))

theorem small_mul_tight {X Y : ∀ n, Ω n → ℝ} (hX : Programs.CvP P X 0) (hY : Tight P Y) :
    Programs.CvP P (fun n x => X n x * Y n x) 0 := by
  rw [small_iff] at hX ⊢
  intro ε hε δ hδ
  obtain ⟨B, hB, hY⟩ := hY _ (half_pos hδ)
  filter_upwards [hX (ε / B) (div_pos hε hB) _ (half_pos hδ), hY] with n hXn hYn
  apply two_bad hδ hXn hYn
  intro x hx
  by_contra hh
  simp only [Set.mem_union, Set.mem_setOf_eq, not_or, not_le] at hh
  exact (not_lt_of_ge hx) ((abs_mul ..).trans_lt
    ((mul_lt_mul'' hh.1 hh.2 (abs_nonneg _) (abs_nonneg _)).trans_eq (div_mul_cancel₀ _ hB.ne')))

theorem small_add {X Y : ∀ n, Ω n → ℝ} (hX : Programs.CvP P X 0) (hY : Programs.CvP P Y 0) :
    Programs.CvP P (fun n x => X n x + Y n x) 0 := by
  rw [small_iff] at hX hY ⊢
  intro ε hε δ hδ
  filter_upwards [hX (ε / 2) (by positivity) _ (half_pos hδ),
    hY (ε / 2) (by positivity) _ (half_pos hδ)] with n hXn hYn
  apply two_bad hδ hXn hYn
  intro x hx
  by_contra hh
  simp only [Set.mem_union, Set.mem_setOf_eq, not_or, not_le] at hh
  exact (not_lt_of_ge hx) ((abs_add_le ..).trans_lt ((add_lt_add hh.1 hh.2).trans_eq (by ring)))

theorem small_sum {ι : Type*} (s : Finset ι) {X : ι → ∀ n, Ω n → ℝ}
    (h : ∀ i ∈ s, Programs.CvP P (X i) 0) :
    Programs.CvP P (fun n x => ∑ i ∈ s, X i n x) 0 := by
  classical
  induction s using Finset.induction_on with
  | empty =>
    rw [small_iff]
    intro ε hε δ hδ
    refine .of_forall fun n => ?_
    simp only [Finset.sum_empty, abs_zero]
    have he : {x : Ω n | ε ≤ (0 : ℝ)} = ∅ := by ext x; simp [hε.not_ge]
    rw [he, measure_empty]
    exact hδ
  | insert i s hi ih =>
    simp only [Finset.sum_insert hi]
    apply small_add (h i (Finset.mem_insert_self ..))
    exact ih fun j hj => h j (Finset.mem_insert_of_mem hj)

theorem tight_sum {ι : Type*} (s : Finset ι) {X : ι → ∀ n, Ω n → ℝ}
    (h : ∀ i ∈ s, Tight P (X i)) : Tight P (fun n x => ∑ i ∈ s, X i n x) := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa only [Finset.sum_empty] using (tight_const (P := P) 0)
  | insert i s hi ih =>
    simp only [Finset.sum_insert hi]
    apply tight_add (h i (Finset.mem_insert_self ..))
    exact ih fun j hj => h j (Finset.mem_insert_of_mem hj)

/-- A finite family can be evaluated at an arbitrary, possibly data-dependent index. -/
theorem small_choose {ι : Type*} [Fintype ι] {X : ι → ∀ n, Ω n → ℝ}
    (h : ∀ i, Programs.CvP P (X i) 0) (i : ∀ n, Ω n → ι) :
    Programs.CvP P (fun n x => X (i n x) n x) 0 := by
  classical
  have ha (j : ι) : Programs.CvP P (fun n x => |X j n x|) 0 :=
    small_mono (h j) (.of_forall fun _ _ => by rw [abs_abs])
  apply small_mono (small_sum Finset.univ fun j _ => ha j)
  exact .of_forall fun n x => by
    rw [abs_of_nonneg (Finset.sum_nonneg fun j _ => abs_nonneg (X j n x))]
    exact Finset.single_le_sum (f := fun j => |X j n x|) (fun j _ => abs_nonneg _) (Finset.mem_univ _)

theorem tight_choose {ι : Type*} [Fintype ι] {X : ι → ∀ n, Ω n → ℝ}
    (h : ∀ i, Tight P (X i)) (i : ∀ n, Ω n → ι) :
    Tight P (fun n x => X (i n x) n x) := by
  classical
  have ha (j : ι) : Tight P (fun n x => |X j n x|) :=
    (h j).mono (.of_forall fun _ _ => by rw [abs_abs])
  apply Tight.mono (tight_sum Finset.univ fun j _ => ha j)
  exact .of_forall fun n x => by
    rw [abs_of_nonneg (Finset.sum_nonneg fun j _ => abs_nonneg (X j n x))]
    exact Finset.single_le_sum (f := fun j => |X j n x|) (fun j _ => abs_nonneg _) (Finset.mem_univ _)

theorem small_of_sqMoment {X : ∀ n, Ω n → ℝ} (hX : ∀ n, Measurable (X n))
    {C : ℝ} (h : ∀ᶠ n in atTop, (∫⁻ x, ENNReal.ofReal (X n x ^ 2) ∂P n) ≤
      ENNReal.ofReal (C / (n : ℝ))) : Programs.CvP P X 0 := by
  intro ε hε
  simp only [sub_zero]
  have hlim : Tendsto (fun n : ℕ => ENNReal.ofReal (C / (n : ℝ)) / ENNReal.ofReal (ε ^ 2))
      atTop (𝓝 0) := by
    have hh : Tendsto (fun n : ℕ => C / (n : ℝ)) atTop (𝓝 0) :=
      tendsto_const_nhds.div_atTop tendsto_natCast_atTop_atTop
    have he : Tendsto (fun n : ℕ => ENNReal.ofReal (C / (n : ℝ))) atTop (𝓝 0) := by
      simpa [Function.comp_def] using ENNReal.continuous_ofReal.continuousAt.tendsto.comp hh
    simpa [div_eq_mul_inv] using ENNReal.Tendsto.mul_const he
      (b := (ENNReal.ofReal (ε ^ 2))⁻¹) (Or.inr (by simp [ENNReal.ofReal_eq_zero, hε.ne']))
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hlim
  · exact .of_forall fun _ => bot_le
  filter_upwards [h] with n hn
  have hm := meas_ge_le_lintegral_div (μ := P n)
    (f := fun x => ENNReal.ofReal (X n x ^ 2)) ((hX n).pow_const 2 |>.ennreal_ofReal.aemeasurable)
    (ε := ENNReal.ofReal (ε ^ 2)) (by simp [ENNReal.ofReal_eq_zero, hε.ne']) ENNReal.ofReal_ne_top
  refine ((measure_mono ?_).trans hm).trans (ENNReal.div_le_div_right hn _)
  intro x hx
  apply ENNReal.ofReal_le_ofReal
  rw [← sq_abs (X n x)]
  exact pow_le_pow_left₀ hε.le hx 2

theorem tight_of_moment {X : ∀ n, Ω n → ℝ} (hX : ∀ n, Measurable (X n))
    {C : ℝ} (h : ∀ᶠ n in atTop, (∫⁻ x, ENNReal.ofReal |X n x| ∂P n) ≤
      ENNReal.ofReal C) : Tight P X := by
  intro δ hδ
  obtain ⟨M, hM⟩ := ENNReal.exists_nat_gt (r := ENNReal.ofReal C / (min δ 1))
    (ENNReal.div_ne_top ENNReal.ofReal_ne_top (lt_min hδ zero_lt_one).ne')
  refine ⟨(M : ℝ) + 1, by positivity, ?_⟩
  filter_upwards [h] with n hn
  have h₀ : (0 : ℝ) < M + 1 := by positivity
  have hx_m := hX n
  have hm := meas_ge_le_lintegral_div (μ := P n)
    (f := fun x => ENNReal.ofReal |X n x|) (by simp_rw [abs_eq_max_neg]; fun_prop)
    (ε := ENNReal.ofReal ((M : ℝ) + 1)) (by simp [ENNReal.ofReal_eq_zero, h₀]) ENNReal.ofReal_ne_top
  refine (((measure_mono ?_).trans hm).trans (ENNReal.div_le_div_right hn _)).trans_lt ?_
  · intro x hx
    exact ENNReal.ofReal_le_ofReal hx
  have hM' : (M : ℝ≥0∞) ≤ ENNReal.ofReal ((M : ℝ) + 1) := by
    rw [← ENNReal.ofReal_natCast]
    exact ENNReal.ofReal_le_ofReal (by linarith)
  refine (ENNReal.div_lt_of_lt_mul ?_).trans_le (min_le_left δ (1 : ℝ≥0∞))
  exact (ENNReal.div_lt_iff (Or.inl (lt_min hδ zero_lt_one).ne')
    (Or.inl (ne_top_of_le_ne_top ENNReal.one_ne_top (min_le_right _ _)))).mp
      (hM.trans_le hM') |>.trans_eq (mul_comm _ _)

/-- Continuous tests of finitely many vanishing real coordinates. -/
theorem small_continuous {ι : Type*} [Fintype ι] {X : ∀ n, Ω n → ι → ℝ}
    (hX : ∀ i, Programs.CvP P (fun n x => X n x i) 0)
    {f : (ι → ℝ) → ℝ} (hf : ContinuousAt f 0) :
    Programs.CvP P (fun n x => f (X n x) - f 0) 0 := by
  classical
  rw [small_iff]
  intro ε hε δ hδ
  obtain ⟨r, hr, hfr⟩ := Metric.continuousAt_iff.mp hf ε hε
  have hs (i : ι) : Programs.CvP P (fun n x => |X n x i|) 0 :=
    small_mono (hX i) (.of_forall fun _ _ => by rw [abs_abs])
  filter_upwards [small_iff.mp (small_sum Finset.univ fun i _ => hs i) r hr δ hδ] with n hn
  apply lt_of_le_of_lt (measure_mono ?_) hn
  intro x hx
  by_contra hb
  have hsum : ∑ i, |X n x i| < r := (le_abs_self _).trans_lt (lt_of_not_ge hb)
  have hdist : dist (X n x) 0 < r := (dist_pi_lt_iff hr).2 fun i => by
    rw [Pi.zero_apply, Real.dist_eq, sub_zero]
    exact (Finset.single_le_sum (f := fun i => |X n x i|) (fun i _ => abs_nonneg _)
      (Finset.mem_univ _)).trans_lt hsum
  exact (not_lt_of_ge hx) (by simpa only [Real.dist_eq] using hfr hdist)

theorem small_of_truncations {X T : ∀ n, Ω n → ℝ}
    (hT : ∀ δ : ℝ≥0∞, 0 < δ → ∃ M : ℝ, (∀ᶠ n in atTop, P n {x | M ≤ |T n x|} < δ) ∧
      ∃ Y : ∀ n, Ω n → ℝ, Programs.CvP P Y 0 ∧ ∀ n x, |T n x| < M → X n x = Y n x) :
    Programs.CvP P X 0 := by
  rw [small_iff]
  intro ε hε δ hδ
  obtain ⟨M, hM, Y, hY, heq⟩ := hT _ (half_pos hδ)
  filter_upwards [hM, small_iff.mp hY ε hε _ (half_pos hδ)] with n hn hy
  apply two_bad hδ hn hy
  intro x hx
  by_cases hh : M ≤ |T n x|
  · exact Or.inl hh
  · exact Or.inr (by simpa only [Set.mem_setOf_eq, ← heq n x (lt_of_not_ge hh)] using hx)

theorem tight_measurePreserving {Ξ : ℕ → Type*} [∀ n, MeasurableSpace (Ξ n)]
    {Q : ∀ n, Measure (Ξ n)} {f : ∀ n, Ω n → Ξ n}
    (hf : ∀ n, MeasurePreserving (f n) (P n) (Q n)) {X : ∀ n, Ξ n → ℝ}
    (hX : ∀ n, Measurable (X n)) :
    Tight P (fun n x => X n (f n x)) ↔ Tight Q X := by
  have he (n : ℕ) (M : ℝ) :
      P n {x | M ≤ |X n (f n x)|} = Q n {x | M ≤ |X n x|} := by
    have hx_m := hX n
    rw [← (hf n).map_eq, Measure.map_apply (hf n).measurable (measurableSet_le measurable_const (show Measurable (fun x => |X n x|) from by
      simp_rw [abs_eq_max_neg]; fun_prop))] <;> rfl
  simp only [Tight, he]

theorem small_measurePreserving {Ξ : ℕ → Type*} [∀ n, MeasurableSpace (Ξ n)]
    {Q : ∀ n, Measure (Ξ n)} {f : ∀ n, Ω n → Ξ n}
    (hf : ∀ n, MeasurePreserving (f n) (P n) (Q n)) {X : ∀ n, Ξ n → ℝ}
    (hX : ∀ n, Measurable (X n)) :
    Programs.CvP P (fun n x => X n (f n x)) 0 ↔ Programs.CvP Q X 0 := by
  have he (n : ℕ) (M : ℝ) :
      P n {x | M ≤ |X n (f n x)|} = Q n {x | M ≤ |X n x|} := by
    have hx_m := hX n
    rw [← (hf n).map_eq, Measure.map_apply (hf n).measurable (measurableSet_le measurable_const (show Measurable (fun x => |X n x|) from by
      simp_rw [abs_eq_max_neg]; fun_prop))] <;> rfl
  simp only [small_iff, he]

end TensorEngine.TopKLimit.FirstStepTie
