import TensorEngine.Proofs.BorelFeedback.Master
import TensorEngine.Proofs.GaussMoments
import TensorEngine.Proofs.ActLower.Gaussian
import TensorEngine.Proofs.Programs.Resampling.FreshColumn
import TensorEngine.Proofs.ZeroPivot.ExecEmbed

open Finset MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

/-- An appended Gaussian innovation adds its variance to the second moment of any combination. -/
lemma sq_innovation_le_integral {m : ℕ} (ν : Measure (Row m)) [IsProbabilityMeasure ν] (A : Row m → ℝ)
    (c : ℝ) (hint : Integrable (fun p : Row m × ℝ => (A p.1 + c * p.2) ^ 2) (ν.prod (gaussianReal 0 1))) :
    c ^ 2 ≤ ∫ p, (A p.1 + c * p.2) ^ 2 ∂ν.prod (gaussianReal 0 1) := by
  have hz1 : Integrable (fun z : ℝ => z) (gaussianReal 0 1) := (memLp_id_gaussianReal 1).integrable le_rfl
  have hz2 : Integrable (fun z : ℝ => z ^ 2) (gaussianReal 0 1) := TensorEngine.ActLower.integrable_sq_gauss 1
  have hinner (u : Row m) : ∫ z, (A u + c * z) ^ 2 ∂gaussianReal 0 1 = A u ^ 2 + c ^ 2 := by
    have hexp : ∀ z : ℝ, (A u + c * z) ^ 2 = A u ^ 2 + (2 * A u * c) * z + c ^ 2 * z ^ 2 := fun z => by ring
    simp_rw [hexp]
    have h1 : Integrable (fun z : ℝ => A u ^ 2 + (2 * A u * c) * z) (gaussianReal 0 1) :=
      (integrable_const _).add (hz1.const_mul _)
    have h2 : Integrable (fun z : ℝ => c ^ 2 * z ^ 2) (gaussianReal 0 1) := hz2.const_mul _
    calc ∫ z, A u ^ 2 + (2 * A u * c) * z + c ^ 2 * z ^ 2 ∂gaussianReal 0 1
        = (∫ z, A u ^ 2 + (2 * A u * c) * z ∂gaussianReal 0 1) + ∫ z, c ^ 2 * z ^ 2 ∂gaussianReal 0 1 :=
          integral_add h1 h2
      _ = A u ^ 2 + c ^ 2 := by
          rw [integral_add (integrable_const _) (hz1.const_mul _), integral_const, integral_const_mul,
            integral_const_mul, integral_id_gaussianReal, TensorEngine.integral_sq_std]
          simp
  rw [integral_prod _ hint]
  simp_rw [hinner]
  have hg := hint.integral_prod_left
  simp_rw [hinner] at hg
  calc c ^ 2 = ∫ _ : Row m, c ^ 2 ∂ν := by simp
    _ ≤ _ := integral_mono (integrable_const _) hg fun u => by nlinarith [sq_nonneg (A u)]

/-- The combination of earlier coordinates with a given weight vector. -/
def combo (S : Finset ℕ) (v : ℕ → ℝ) {k : ℕ} (u : Row k) : ℝ := ∑ a ∈ S, v a * eg u a

lemma combo_snoc {S : Finset ℕ} {v : ℕ → ℝ} {m : ℕ} (hm : m ∈ S) (hmax : ∀ a ∈ S, v a ≠ 0 → a ≤ m)
    (u : Row m) (x : ℝ) :
    combo S v (Fin.snoc (α := fun _ => ℝ) u x : Row (m + 1)) =
      (∑ a ∈ S, if a < m then v a * eg u a else 0) + v m * x := by
  unfold combo
  have hterm : ∀ a ∈ S, v a * eg (Fin.snoc (α := fun _ => ℝ) u x : Row (m + 1)) a =
      (if a < m then v a * eg u a else 0) + (if a = m then v m * x else 0) := by
    intro a ha
    rcases lt_trichotomy a m with h | rfl | h
    · rw [if_pos h, if_neg h.ne, add_zero, eg_of_lt u ⟨a, h⟩]
      exact congrArg (v a * ·) (GenX.NonSmooth.eg_snoc_lt u x ⟨a, h⟩)
    · simp [GenX.NonSmooth.eg_snoc_last]
    · have : v a = 0 := by
        by_contra hv
        exact absurd (hmax a ha hv) (not_le.2 h)
      simp [this, h.ne', not_lt.2 h.le]
  rw [Finset.sum_congr rfl hterm, Finset.sum_add_distrib, Finset.sum_ite_eq' S m, if_pos hm]

lemma combo_restr {S : Finset ℕ} {v : ℕ → ℝ} {m K : ℕ} (hmK : m + 1 ≤ K)
    (hmax : ∀ a ∈ S, v a ≠ 0 → a ≤ m) (u : Row K) :
    combo S v u = combo S v (GenX.restrRow hmK u) := by
  unfold combo
  refine Finset.sum_congr rfl fun a ha => ?_
  by_cases hv : v a = 0
  · simp [hv]
  · rw [Programs.Measurable.eg_restrRow hmK (Nat.lt_succ_of_le (hmax a ha hv))]

variable {M L K : ℕ} {P : Program M L}

/-- The population law at the next stage appends the regression mean and the innovation to the previous law. -/
lemma pop_succ_law (h : Standing P K) {m : ℕ} (hm : m < K) :
    (P.pop (m + 1)).law = ((P.pop m).law.prod (gaussianReal 0 1)).map
      (Programs.Measurable.stepRow P.mat P.tr 1 P.freeze 1 (P.pop m).law) := by
  rw [pop_eq_frozen P (m + 1), pop_eq_frozen P m]
  rfl

lemma measurable_pop_step (h : Standing P K) {m : ℕ} (hm : m < K) :
    Measurable (Programs.Measurable.stepRow P.mat P.tr 1 P.freeze 1 (P.pop m).law) := by
  rw [stepRow_congr_prefix (P.pop m).law P.mat P.tr (g := clipFrozen P K) fun a ha => by
    simp [clipFrozen, lt_of_le_of_lt ha hm]]
  exact Programs.Measurable.measurable_stepRow h.measurable_clip _

lemma abs_eg_le_norm' {k : ℕ} (u : Row k) (a : ℕ) : |eg u a| ≤ ‖u‖ := by
  by_cases h : a < k
  · rw [eg_of_lt u ⟨a, h⟩, ← Real.norm_eq_abs]
    exact norm_le_pi_norm _ _
  · simpa only [eg, dif_neg h, abs_zero] using norm_nonneg u

lemma abs_combo_le (S : Finset ℕ) (v : ℕ → ℝ) {k : ℕ} (u : Row k) :
    |combo S v u| ≤ (∑ a ∈ S, |v a|) * ‖u‖ := by
  unfold combo
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  rw [Finset.sum_mul]
  exact Finset.sum_le_sum fun a _ => by
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_left (abs_eg_le_norm' u a) (abs_nonneg _)

lemma measurable_combo (S : Finset ℕ) (v : ℕ → ℝ) (k : ℕ) : Measurable (combo S v (k := k)) := by
  refine Finset.measurable_sum _ fun a _ => Measurable.const_mul ?_ _
  unfold eg
  split_ifs with h
  · exact measurable_pi_apply _
  · exact measurable_const

lemma integrable_combo_sq (S : Finset ℕ) (v : ℕ → ℝ) {k : ℕ} {ν : Measure (Row k)}
    (hν : Programs.Measurable.PolyMoments ν) : Integrable (fun u => combo S v u ^ 2) ν := by
  refine hν.integrable ((measurable_combo S v k).pow_const 2).aestronglyMeasurable
    ⟨(∑ a ∈ S, |v a|) ^ 2, 2, fun u => ?_⟩
  show |combo S v u ^ 2| ≤ _
  rw [abs_of_nonneg (sq_nonneg _)]
  calc combo S v u ^ 2 = |combo S v u| ^ 2 := (sq_abs _).symm
    _ ≤ ((∑ a ∈ S, |v a|) * ‖u‖) ^ 2 :=
        pow_le_pow_left₀ (abs_nonneg _) (abs_combo_le S v u) 2
    _ ≤ (∑ a ∈ S, |v a|) ^ 2 * (1 + ‖u‖) ^ 2 := by
        rw [mul_pow]
        exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) (by linarith) 2) (sq_nonneg _)

/-- The last innovation of a weight vector contributes its variance to the population second moment. -/
lemma pop_sq_lower (h : Standing P K) {S : Finset ℕ} (hS : ∀ a ∈ S, a < K) {v : ℕ → ℝ} {m : ℕ}
    (hm : m ∈ S) (hmax : ∀ a ∈ S, v a ≠ 0 → a ≤ m) :
    v m ^ 2 * P.pivot m ≤ ∫ u, combo S v u ^ 2 ∂(P.pop K).law := by
  have hmK : m < K := hS m hm
  have hmK' : m + 1 ≤ K := hmK
  obtain ⟨hprob, hpoly⟩ := probability_moments_pop h (m + 1) hmK'
  obtain ⟨hprobm, -⟩ := probability_moments_pop h m hmK.le
  have hstep := measurable_pop_step h hmK
  have hint := integrable_combo_sq S v hpoly
  -- restrict the population law to the first m + 1 coordinates
  have h1 : ∫ u, combo S v u ^ 2 ∂(P.pop K).law = ∫ w, combo S v w ^ 2 ∂(P.pop (m + 1)).law := by
    rw [← population_law_restrRow h hmK' le_rfl,
      integral_map (GenX.measurable_restrRow hmK').aemeasurable
        ((measurable_combo S v _).pow_const 2).aestronglyMeasurable]
    exact integral_congr_ae (Filter.Eventually.of_forall fun u => by simp only [combo_restr hmK' hmax u])
  rw [h1, pop_succ_law h hmK,
    integral_map hstep.aemeasurable ((measurable_combo S v _).pow_const 2).aestronglyMeasurable]
  rw [pop_succ_law h hmK, integrable_map_measure ((measurable_combo S v _).pow_const 2).aestronglyMeasurable
    hstep.aemeasurable] at hint
  set A : Row m → ℝ := fun u => (∑ a ∈ S, if a < m then v a * eg u a else 0) +
    v m * Programs.Measurable.meanStar P.mat P.tr 1 P.freeze 1 (P.pop m).law u with hA
  set c : ℝ := v m * √(P.pivot m) with hc
  have hform (p : Row m × ℝ) : combo S v (Programs.Measurable.stepRow P.mat P.tr 1 P.freeze 1 (P.pop m).law p) =
      A p.1 + c * p.2 := by
    unfold Programs.Measurable.stepRow
    rw [combo_snoc hm hmax]
    simp only [hA, hc, Program.pivot]
    ring
  simp_rw [Function.comp_def, hform] at hint ⊢
  have := sq_innovation_le_integral (P.pop m).law A c hint
  rwa [hc, mul_pow, Real.sq_sqrt (pivot_nonneg P m)] at this

end TensorEngine.BorelFeedback
