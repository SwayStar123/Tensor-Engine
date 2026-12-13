import TensorEngine.Proofs.BorelFeedback.Transfer

open Filter MeasureTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded)
open TensorEngine.Rate (FastRate rateClosed_fastRate)

/-- Finite sums of fast rates are fast. -/
lemma fastRate_finset_sum {ι : Type*} (S : Finset ι) {a : ι → ℕ → ℝ≥0∞} (h : ∀ i ∈ S, FastRate (a i)) :
    FastRate fun n => ∑ i ∈ S, a i n := by
  classical
  induction S using Finset.induction_on with
  | empty => simpa using rateClosed_fastRate.zero
  | insert j S hj ih =>
    simp only [Finset.sum_insert hj]
    exact rateClosed_fastRate.add (h j (Finset.mem_insert_self j S)) (ih fun i hi => h i (Finset.mem_insert_of_mem hi))

/-- Shrinking the radius keeps an envelope. -/
lemma Envelope.mono {d : ℕ} {ν : Measure (Row d)} {r₀ r : ℝ} {D : ℝ → Row d → ℝ}
    (h : Envelope ν r₀ D) (hr : 0 < r) (hle : r ≤ r₀) : Envelope ν r D := by
  obtain ⟨C, p, hb⟩ := h.bound
  exact ⟨hr, ⟨C, p, fun s hs hsr => hb s hs (hsr.trans hle)⟩,
    fun s hs hsr => h.integrable s hs (hsr.trans hle), h.vanishes⟩

/-- An (H1) test transfers from parameter-free rates on the sample and a rate for the parameter. -/
lemma h1_rate_transfer {α : ℕ → Type*} [∀ n, MeasurableSpace (α n)] (μ : ∀ n, Measure (α n)) {d l : ℕ} {ν : Measure (Row d)}
    {θ : Row l} (y : ∀ n, α n → Fin n → Row d) (t : ∀ n, α n → Row l)
    (hy : ∀ g : Row d → ℝ, Measurable g → PolyBounded g → ∀ η > 0,
      FastRate fun n => μ n {a | η ≤ |avg (fun i => g (y n a i)) - ∫ u, g u ∂ν|})
    (ht : ∀ δ > 0, FastRate fun n => μ n {a | δ ≤ ‖t n a - θ‖})
    {F : Row d × Row l → ℝ} (hF : H1 ν θ F) {ε : ℝ} (hε : 0 < ε) :
    FastRate fun n => μ n {a | ε ≤ |avg (fun i => F (y n a i, t n a)) - ∫ u, F (u, θ) ∂ν|} := by
  obtain ⟨⟨hFm, r₁, hr₁, C, p, hb⟩, r₀, D, hD, N, hNm, hN, hosc⟩ := hF
  have hC : 0 ≤ C := by
    have h0 := hb 0 θ (by simpa using hr₁.le)
    simpa using (abs_nonneg _).trans h0
  obtain ⟨r, hr, hrr, hmean, hDm, hpoly⟩ :=
    (hD.mono (lt_min hD.positive hr₁) (min_le_left _ _)).small_slice (Y := fun _ => 0) tendsto_const_nhds (show 0 < ε / 8 by positivity)
  have hrr₀ : r ≤ r₀ := hrr.trans (min_le_left _ _)
  have hrr₁ : r ≤ r₁ := hrr.trans (min_le_right _ _)
  let gN : Row d → ℝ := N.indicator fun u => 2 * C * (1 + ‖u‖) ^ p
  have hgNm : Measurable gN := (by fun_prop : Measurable fun u : Row d => 2 * C * (1 + ‖u‖) ^ p).indicator hNm
  have hgN0 (u : Row d) : 0 ≤ gN u := by
    unfold gN
    exact Set.indicator_nonneg (fun u _ => by positivity) u
  have hgNp : PolyBounded gN := ⟨2 * C, p, fun u => by
    rw [abs_of_nonneg (hgN0 u)]
    unfold gN
    by_cases hu : u ∈ N
    · simp [hu]
    · simp only [hu, not_false_eq_true, Set.indicator_of_notMem]
      positivity⟩
  have hgN : ∫ u, gN u ∂ν = 0 := by
    refine integral_eq_zero_of_ae ?_
    have : ∀ᵐ u ∂ν, u ∉ N := by
      rw [ae_iff]
      simpa using hN
    filter_upwards [this] with u hu
    simp [gN, hu]
  have hFθm : Measurable fun u : Row d => F (u, θ) := hFm.comp (measurable_id.prodMk measurable_const)
  have hFθp : PolyBounded fun u : Row d => F (u, θ) := ⟨C, p, fun u => hb u θ (by simpa using hr₁.le)⟩
  have h1 := hy _ hDm hpoly (ε / 8) (by positivity)
  have h2 := hy _ hgNm hgNp (ε / 4) (by positivity)
  have h3 := hy _ hFθm hFθp (ε / 2) (by positivity)
  have h0 := ht r hr
  refine FastRate.mono (fun n _ => ?_) (rateClosed_fastRate.add (rateClosed_fastRate.add (rateClosed_fastRate.add h0 h1) h2) h3)
  refine (measure_mono ?_).trans (measure_union_le _ _ |>.trans
    (add_le_add ((measure_union_le _ _).trans (add_le_add (measure_union_le _ _) le_rfl)) le_rfl))
  intro a ha
  change ε ≤ _ at ha
  by_contra hcon
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at hcon
  obtain ⟨⟨⟨hc0, hc1⟩, hc2⟩, hc3⟩ := hcon
  have hpt (i : Fin n) : |F (y n a i, t n a) - F (y n a i, θ)| ≤ D r (y n a i) + gN (y n a i) := by
    have hDnn : 0 ≤ D r (y n a i) := ((hD.bound.choose_spec.choose_spec r hr (hrr.trans (min_le_left _ _))).2 _).1
    by_cases hu : y n a i ∈ N
    · have hg : gN (y n a i) = 2 * C * (1 + ‖y n a i‖) ^ p := by simp [gN, hu]
      have := hb (y n a i) (t n a) (hc0.le.trans hrr₁)
      have h' := hb (y n a i) θ (by simpa using hr₁.le)
      rw [hg]
      calc _ ≤ |F (y n a i, t n a)| + |F (y n a i, θ)| := abs_sub _ _
        _ ≤ _ := by nlinarith
    · exact (hosc r hr hrr₀ _ hu _ hc0.le).trans (le_add_of_nonneg_right (hgN0 _))
  have hdiff : |avg (fun i => F (y n a i, t n a)) - avg (fun i => F (y n a i, θ))| ≤
      avg (fun i => D r (y n a i)) + avg (fun i => gN (y n a i)) := by
    unfold avg
    rw [← Programs.Measurable.winAvg_sub]
    refine (Programs.Measurable.abs_winAvg_le _ _).trans ?_
    rw [Programs.Measurable.winAvg_self, Programs.Measurable.winAvg_self, Programs.Measurable.winAvg_self,
      ← mul_add, ← Finset.sum_add_distrib]
    refine mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun i _ => hpt i) (by positivity)
  have hD' : avg (fun i => D r (y n a i)) < ε / 4 := by
    have := (abs_lt.1 hc1).2
    linarith
  have hg' : avg (fun i => gN (y n a i)) < ε / 4 := by
    have := (abs_lt.1 hc2).2
    linarith
  have hfin := (abs_sub_le (avg fun i => F (y n a i, t n a)) (avg fun i => F (y n a i, θ))
    (∫ u, F (u, θ) ∂ν))
  linarith [ha, hc3]

end TensorEngine.BorelFeedback
