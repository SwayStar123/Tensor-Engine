/- A positive definite quadratic form has a floor against the squared norm, and a measure below a family of measures
   transfers the independence of a finite family of tests to a common floor for their quadratic forms. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.DyckTracking

/-- A positive definite quadratic form on a finite-dimensional space is bounded below by a multiple of the squared
Euclidean norm. -/
lemma exists_quad_floor {ι : Type} [Fintype ι] (G : ι → ι → ℝ)
    (hpos : ∀ v : ι → ℝ, v ≠ 0 → 0 < ∑ a, ∑ b, v a * v b * G a b) :
    ∃ c : ℝ, 0 < c ∧ ∀ v : ι → ℝ, c * ∑ a, v a ^ 2 ≤ ∑ a, ∑ b, v a * v b * G a b := by
  classical
  rcases isEmpty_or_nonempty ι with hι | ⟨⟨a₀⟩⟩
  · exact ⟨1, one_pos, fun v => by simp⟩
  set Q : (ι → ℝ) → ℝ := fun v => ∑ a, ∑ b, v a * v b * G a b with hQ
  have hQc : Continuous Q := by
    simp only [hQ]
    fun_prop
  have hscale (t : ℝ) (v : ι → ℝ) : Q (t • v) = t ^ 2 * Q v := by
    simp only [hQ, Pi.smul_apply, smul_eq_mul, mul_sum]
    exact sum_congr rfl fun a _ => sum_congr rfl fun b _ => by ring
  set S : Set (ι → ℝ) := {v | ∑ a, v a ^ 2 = 1} with hS
  have hSc : IsCompact S := by
    refine Metric.isCompact_of_isClosed_isBounded (isClosed_eq (by fun_prop) continuous_const) ?_
    refine (Metric.isBounded_closedBall (x := (0 : ι → ℝ)) (r := 1)).subset fun v hv => ?_
    rw [mem_closedBall_zero_iff]
    refine (pi_norm_le_iff_of_nonneg zero_le_one).2 fun a => ?_
    rw [Real.norm_eq_abs, ← sq_le_one_iff_abs_le_one]
    exact (single_le_sum (f := fun a => v a ^ 2) (fun _ _ => sq_nonneg _) (mem_univ a)).trans hv.le
  have hne : S.Nonempty := ⟨Pi.single a₀ 1, by simp only [hS, Set.mem_ofPred_eq]; simp [Pi.single_apply]⟩
  obtain ⟨v₀, hv₀, hmin⟩ := hSc.exists_isMinOn hne hQc.continuousOn
  have hv0 : v₀ ≠ 0 := fun h => by simp [hS, h] at hv₀
  refine ⟨Q v₀, hpos v₀ hv0, fun v => ?_⟩
  by_cases hz : ∑ a, v a ^ 2 = 0
  · have h0 : v = 0 := funext fun a => by
      simpa using (sum_eq_zero_iff_of_nonneg (fun _ _ => sq_nonneg _)).1 hz a (mem_univ a)
    simp [hQ, h0]
  have hp : 0 < ∑ a, v a ^ 2 := lt_of_le_of_ne (sum_nonneg fun _ _ => sq_nonneg _) (Ne.symm hz)
  set r := √(∑ a, v a ^ 2)
  have hr : 0 < r := Real.sqrt_pos.2 hp
  have hr2 : r ^ 2 = ∑ a, v a ^ 2 := Real.sq_sqrt hp.le
  have hw : r⁻¹ • v ∈ S := by
    simp only [hS, Set.mem_ofPred_eq, Pi.smul_apply, smul_eq_mul, mul_pow, ← mul_sum, ← hr2]
    field_simp
  calc Q v₀ * ∑ a, v a ^ 2 = r ^ 2 * Q v₀ := by rw [hr2]; ring
    _ ≤ r ^ 2 * Q (r⁻¹ • v) := mul_le_mul_of_nonneg_left (isMinOn_iff.1 hmin _ hw) (sq_nonneg _)
    _ = Q (r • r⁻¹ • v) := (hscale _ _).symm
    _ = Q v := by rw [smul_inv_smul₀ hr.ne']

variable {α : Type*} [MeasurableSpace α] {ι κ : Type}

omit [MeasurableSpace α] in
lemma sq_sum_eq (s : Finset κ) (v : κ → ℝ) (F : κ → α → ℝ) (u : α) :
    (∑ a ∈ s, v a * F a u) ^ 2 = ∑ a ∈ s, ∑ b ∈ s, v a * v b * (F a u * F b u) := by
  rw [sq, sum_mul_sum]
  exact sum_congr rfl fun a _ => sum_congr rfl fun b _ => by ring

lemma integrable_sq_sum {μ : Measure α} {s : Finset κ} {F : κ → α → ℝ}
    (hint : ∀ a ∈ s, ∀ b ∈ s, Integrable (fun u => F a u * F b u) μ) (v : κ → ℝ) :
    Integrable (fun u => (∑ a ∈ s, v a * F a u) ^ 2) μ := by
  simp_rw [sq_sum_eq]
  exact integrable_finsetSum _ fun a ha => integrable_finsetSum _ fun b hb => (hint a ha b hb).const_mul _

/-- The quadratic form of a finite family of tests in terms of their Gram matrix. -/
lemma integral_sq_sum {μ : Measure α} {s : Finset κ} {F : κ → α → ℝ}
    (hint : ∀ a ∈ s, ∀ b ∈ s, Integrable (fun u => F a u * F b u) μ) (v : κ → ℝ) :
    ∫ u, (∑ a ∈ s, v a * F a u) ^ 2 ∂μ = ∑ a ∈ s, ∑ b ∈ s, v a * v b * ∫ u, F a u * F b u ∂μ := by
  simp_rw [sq_sum_eq]
  rw [integral_finsetSum _ fun a ha => integrable_finsetSum _ fun b hb => (hint a ha b hb).const_mul _]
  refine sum_congr rfl fun a ha => ?_
  rw [integral_finsetSum _ fun b hb => (hint a ha b hb).const_mul _]
  exact sum_congr rfl fun b _ => integral_const_mul _ _

variable [Fintype κ]

private lemma gram_floor_fin {F : κ → α → ℝ} {μ : ι → Measure α} {β : Measure α} (hle : ∀ i, β ≤ μ i)
    (hint : ∀ a b, Integrable (fun u => F a u * F b u) β)
    (hli : ∀ v : κ → ℝ, (∀ᵐ u ∂β, ∑ a, v a * F a u = 0) → v = 0)
    (hsq : ∀ i, ∀ v : κ → ℝ, Integrable (fun u => (∑ a, v a * F a u) ^ 2) (μ i)) :
    ∃ c : ℝ, 0 < c ∧ ∀ i, ∀ v : κ → ℝ, c * ∑ a, v a ^ 2 ≤ ∫ u, (∑ a, v a * F a u) ^ 2 ∂μ i := by
  have hi : ∀ a ∈ (univ : Finset κ), ∀ b ∈ (univ : Finset κ), Integrable (fun u => F a u * F b u) β :=
    fun a _ b _ => hint a b
  obtain ⟨c, hc, hcf⟩ := exists_quad_floor (fun a b => ∫ u, F a u * F b u ∂β) fun v hv => by
    rw [← integral_sq_sum hi]
    refine (integral_nonneg fun u => sq_nonneg _).lt_of_ne fun h0 => hv (hli v ?_)
    filter_upwards [(integral_eq_zero_iff_of_nonneg (fun u => sq_nonneg _) (integrable_sq_sum hi v)).1 h0.symm]
      with u hu
    exact pow_eq_zero_iff two_ne_zero |>.1 hu
  refine ⟨c, hc, fun i v => (hcf v).trans ?_⟩
  rw [← integral_sq_sum hi]
  exact integral_mono_measure (hle i) (ae_of_all _ fun u => sq_nonneg _) (hsq i v)

variable {s : Finset κ}

omit [Fintype κ] in
/-- A measure `β` below every `μ i`, with the finite family `F` of tests independent modulo `β`-null sets, gives a
floor `c ‖v‖²` for every quadratic form `∫ (Σ v F)² dμ i`. -/
lemma gram_floor {F : κ → α → ℝ} {μ : ι → Measure α} {β : Measure α} (hle : ∀ i, β ≤ μ i)
    (hint : ∀ a ∈ s, ∀ b ∈ s, Integrable (fun u => F a u * F b u) β)
    (hli : ∀ v : κ → ℝ, (∀ᵐ u ∂β, ∑ a ∈ s, v a * F a u = 0) → ∀ a ∈ s, v a = 0)
    (hsq : ∀ i, ∀ v : κ → ℝ, Integrable (fun u => (∑ a ∈ s, v a * F a u) ^ 2) (μ i)) :
    ∃ c : ℝ, 0 < c ∧ ∀ i, ∀ v : κ → ℝ, c * ∑ a ∈ s, v a ^ 2 ≤ ∫ u, (∑ a ∈ s, v a * F a u) ^ 2 ∂μ i := by
  classical
  set ext : (s → ℝ) → κ → ℝ := fun v a => if h : a ∈ s then v ⟨a, h⟩ else 0 with hext
  have e (v : s → ℝ) (u : α) : ∑ a ∈ s, ext v a * F a u = ∑ a : s, v a * F a.1 u := by
    rw [← sum_coe_sort s]
    exact sum_congr rfl fun a _ => by simp [hext]
  obtain ⟨c, hc, hcf⟩ := gram_floor_fin (F := fun a : s => F a.1) (μ := μ) hle (fun a b => hint a.1 a.2 b.1 b.2)
    (fun v hv => funext fun a => by
      have := hli (ext v) (by simpa only [e] using hv) a.1 a.2
      simpa [hext] using this)
    fun i v => by simpa only [e] using hsq i (ext v)
  refine ⟨c, hc, fun i v => ?_⟩
  have key (u : α) : ∑ a : s, v a.1 * F a.1 u = ∑ a ∈ s, v a * F a u := sum_coe_sort s fun a => v a * F a u
  have h := hcf i fun a => v a.1
  simp_rw [key] at h
  rwa [sum_coe_sort s fun a => v a ^ 2] at h

/-- A positive function on a finite type has a positive lower bound. -/
lemma exists_pos_le_fin {κ : Type} [Fintype κ] (f : κ → ℝ) (hf : ∀ a, 0 < f a) :
    ∃ c : ℝ, 0 < c ∧ ∀ a, c ≤ f a := by
  classical
  refine ⟨(insert 1 (univ.image f)).min' (insert_nonempty _ _), ?_, fun a => ?_⟩
  · rw [lt_min'_iff]
    intro x hx
    rcases mem_insert.1 hx with rfl | hx
    · exact one_pos
    · obtain ⟨a, -, rfl⟩ := mem_image.1 hx
      exact hf a
  · exact min'_le _ _ (mem_insert_of_mem (mem_image_of_mem _ (mem_univ a)))

end TensorEngine.DyckTracking
