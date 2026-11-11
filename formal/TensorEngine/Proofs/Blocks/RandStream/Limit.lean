import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Blocks.RandStream.Joint

/-! Gram convergence in probability, bounded convergence of expectations, and the inner limit. -/

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs
open Limits (PseudoLipschitz)

section Gram

variable {dh : ℕ}

/-- The empirical stream Gram entry. -/
def gram (n : ℕ) (p q : Fin 2) (X : Fin 2 × Fin n → ℝ) : ℝ := (∑ i, X (p, i) * X (q, i)) / n

lemma stream_array_law (n : ℕ) :
    (stdG (Fin 2 × Fin n)).map (fun (X : Fin 2 × Fin n → ℝ) (i : Fin n) (l : Fin 2) => X (l, i))
      = Limits.weightLaw n 2 := by
  have h1 : (stdG (Fin 2 × Fin n)).map (fun (X : Fin 2 × Fin n → ℝ) (a : Fin n × Fin 2) => X (a.2, a.1))
      = stdG (Fin n × Fin 2) :=
    stdG_map_comp (g := fun a : Fin n × Fin 2 => (a.2, a.1)) (fun a b h => by
      simp only [Prod.mk.injEq] at h
      exact Prod.ext h.2 h.1)
  have hm1 : Measurable (fun (X : Fin 2 × Fin n → ℝ) (a : Fin n × Fin 2) => X (a.2, a.1)) :=
    measurable_pi_iff.2 fun a => measurable_pi_apply _
  have hm2 : Measurable (fun (x : Fin n × Fin 2 → ℝ) (i : Fin n) (l : Fin 2) => x (i, l)) :=
    measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun l => measurable_pi_apply _
  have := Measure.map_map hm2 hm1 (μ := stdG (Fin 2 × Fin n))
  rw [h1, stdG_nested] at this
  exact this.symm

/-- **The stream Gram converges to the identity** (the stream coordinates are iid N(0, 1)). -/
theorem gram_cvp (hdh : 0 < dh) (p q : Fin 2) {ε : ℝ} (hε : 0 < ε) :
    Tendsto (fun m : ℕ => (stdG (Fin 2 × Fin (m * dh))) {X | ε ≤ |gram (m * dh) p q X - if p = q then 1 else 0|})
      atTop (𝓝 0) := by
  have hf : PseudoLipschitz (fun u : Fin 2 → ℝ => u p * u q) _ _ :=
    PseudoLipschitz.mul' (pseudoLipschitz_coord p) (pseudoLipschitz_coord q)
  have hl := lln_rows hf ε hε
  rw [integral_coord_mul] at hl
  have hn : Tendsto (fun m : ℕ => m * dh) atTop atTop :=
    tendsto_atTop_mono (fun m => Nat.le_mul_of_pos_right m hdh) tendsto_id
  refine (hl.comp hn).congr' (Eventually.of_forall fun m => ?_)
  simp only [Function.comp]
  have hmeas : Measurable (fun (X : Fin 2 × Fin (m * dh) → ℝ) (i : Fin (m * dh)) (l : Fin 2) => X (l, i)) :=
    measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun l => measurable_pi_apply _
  rw [← stream_array_law (m * dh), Measure.map_apply hmeas]
  · congr 1
  · refine measurableSet_le measurable_const ?_
    refine Measurable.abs (Measurable.sub ?_ measurable_const)
    have hc : ∀ (i : Fin (m * dh)) (l : Fin 2), Measurable (fun E : Fin (m * dh) → Fin 2 → ℝ => E i l) :=
      fun i l => (measurable_pi_apply l).comp (measurable_pi_apply i)
    exact (Finset.measurable_sum _ fun i _ => (hc i p).mul (hc i q)).div_const _

end Gram

/-- Bounded convergence in probability implies convergence of expectations. -/
theorem integral_tendsto_of_cvp {Ω : ℕ → Type*} [∀ m, MeasurableSpace (Ω m)] (μ : ∀ m, Measure (Ω m))
    [∀ m, IsProbabilityMeasure (μ m)] (f : ∀ m, Ω m → ℝ) (hmeas : ∀ m, Measurable (f m)) {B L : ℝ} (hB0 : 0 ≤ B)
    (hB : ∀ m ω, |f m ω| ≤ B) (hcvp : ∀ ε > 0, Tendsto (fun m => μ m {ω | ε ≤ |f m ω - L|}) atTop (𝓝 0)) :
    Tendsto (fun m => ∫ ω, f m ω ∂(μ m)) atTop (𝓝 L) := by
  rw [Metric.tendsto_atTop]
  intro ε hε
  set C : ℝ := B + |L| + 1 with hC
  have hCpos : 0 < C := by positivity
  have hpos : 0 < ε / (2 * C) := by positivity
  have h1 : ∀ᶠ m in atTop, (μ m {ω | ε / 2 ≤ |f m ω - L|}).toReal < ε / (2 * C) := by
    have := hcvp (ε / 2) (half_pos hε)
    filter_upwards [this.eventually (gt_mem_nhds (ENNReal.ofReal_pos.2 hpos))] with m hm
    exact ENNReal.toReal_lt_of_lt_ofReal hm
  obtain ⟨N, hN⟩ := eventually_atTop.1 h1
  refine ⟨N, fun m hm => ?_⟩
  rw [Real.dist_eq]
  set S : Set (Ω m) := {ω | ε / 2 ≤ |f m ω - L|} with hS
  have hSm : MeasurableSet S := measurableSet_le measurable_const (((hmeas m).sub measurable_const).abs)
  have hfi : Integrable (f m) (μ m) :=
    Integrable.of_bound (hmeas m).aestronglyMeasurable B (Eventually.of_forall fun ω => by
      rw [Real.norm_eq_abs]; exact hB m ω)
  have hI : ∫ ω, f m ω ∂(μ m) - L = ∫ ω, (f m ω - L) ∂(μ m) := by
    rw [integral_sub hfi (integrable_const _)]
    simp
  have hpt : ∀ ω, |f m ω - L| ≤ ε / 2 + C * S.indicator (fun _ => (1 : ℝ)) ω := by
    intro ω
    by_cases h : ω ∈ S
    · rw [Set.indicator_of_mem h]
      have h1 := abs_sub (f m ω) L
      have h2 := hB m ω
      nlinarith [abs_nonneg L, abs_nonneg (f m ω - L)]
    · rw [Set.indicator_of_notMem h]
      simp only [hS, Set.mem_setOf_eq, not_le] at h
      linarith
  have hind : Integrable (fun ω => S.indicator (fun _ => (1 : ℝ)) ω) (μ m) :=
    (integrable_const (1 : ℝ)).indicator hSm
  have hint : ∫ ω, (ε / 2 + C * S.indicator (fun _ => (1 : ℝ)) ω) ∂(μ m) = ε / 2 + C * (μ m S).toReal := by
    rw [integral_add (integrable_const _) (hind.const_mul C), integral_const_mul, integral_indicator_const (1 : ℝ) hSm]
    simp [Measure.real]
  have hle : |∫ ω, (f m ω - L) ∂(μ m)| ≤ ∫ ω, |f m ω - L| ∂(μ m) := by
    simpa [Real.norm_eq_abs] using norm_integral_le_integral_norm (μ := μ m) (fun ω => f m ω - L)
  have hle2 : ∫ ω, |f m ω - L| ∂(μ m) ≤ ε / 2 + C * (μ m S).toReal := by
    rw [← hint]
    refine integral_mono (hfi.sub (integrable_const L)).abs ((integrable_const _).add (hind.const_mul C)) hpt
  have hbad := hN m hm
  rw [hI]
  calc |∫ ω, (f m ω - L) ∂(μ m)| ≤ ε / 2 + C * (μ m S).toReal := hle.trans hle2
    _ < ε / 2 + C * (ε / (2 * C)) := by
        have := mul_lt_mul_of_pos_left hbad hCpos
        linarith
    _ = ε := by field_simp; ring

section Limit

variable {dh : ℕ}

/-- The Gaussian integral of H on the Cholesky-mixed coordinates. -/
def Psi (H : (Fin 2 → Fin dh → ℝ) × (Fin 2 → Fin dh → ℝ) → ℝ) (c : ℝ × ℝ × ℝ) : ℝ :=
  ∫ ζ, H (asm c.1 c.2.1 c.2.2 ζ) ∂(stdG (Fin 4 × Fin dh))

lemma continuous_asm : Continuous (fun x : (ℝ × ℝ × ℝ) × (Fin 4 × Fin dh → ℝ) => asm (dh := dh) x.1.1 x.1.2.1 x.1.2.2 x.2) := by
  have hz : ∀ (r : Fin 4) (b : Fin dh), Continuous (fun x : (ℝ × ℝ × ℝ) × (Fin 4 × Fin dh → ℝ) => x.2 (r, b)) :=
    fun r b => (continuous_apply _).comp continuous_snd
  have h1 : Continuous (fun x : (ℝ × ℝ × ℝ) × (Fin 4 × Fin dh → ℝ) => x.1.1) := continuous_fst.comp continuous_fst
  have h2 : Continuous (fun x : (ℝ × ℝ × ℝ) × (Fin 4 × Fin dh → ℝ) => x.1.2.1) :=
    (continuous_fst.comp continuous_snd).comp continuous_fst
  have h3 : Continuous (fun x : (ℝ × ℝ × ℝ) × (Fin 4 × Fin dh → ℝ) => x.1.2.2) :=
    (continuous_snd.comp continuous_snd).comp continuous_fst
  refine Continuous.prodMk ?_ ?_
  · refine continuous_pi fun p => continuous_pi fun b => ?_
    fin_cases p
    · exact h1.mul (hz 0 b)
    · exact (h2.mul (hz 0 b)).add (h3.mul (hz 1 b))
  · refine continuous_pi fun p => continuous_pi fun b => ?_
    fin_cases p
    · exact h1.mul (hz 2 b)
    · exact (h2.mul (hz 2 b)).add (h3.mul (hz 3 b))

lemma continuous_Psi (H : (Fin 2 → Fin dh → ℝ) × (Fin 2 → Fin dh → ℝ) → ℝ) (hH : Continuous H) {B : ℝ}
    (hB : ∀ y, |H y| ≤ B) : Continuous (Psi H) := by
  unfold Psi
  refine continuous_of_dominated (bound := fun _ => B) (fun c => ?_) (fun c => ?_) (integrable_const _)
    (Eventually.of_forall fun ζ => ?_)
  · have h := hH.comp (continuous_asm.comp ((continuous_const (y := c)).prodMk continuous_id))
    exact h.aestronglyMeasurable
  · exact Eventually.of_forall fun ζ => by rw [Real.norm_eq_abs]; exact hB _
  · have h := hH.comp (continuous_asm.comp (continuous_id.prodMk (continuous_const (y := ζ))))
    exact h

/-- The conditional expectation over the Gaussian weights at fixed stream coordinates. -/
def inner (H : (Fin 2 → Fin dh → ℝ) × (Fin 2 → Fin dh → ℝ) → ℝ) (n : ℕ) (X : Fin 2 × Fin n → ℝ) : ℝ :=
  ∫ Z, H (rowsFrom Z (xs X)) ∂(stdG (Jt dh n))

lemma continuous_inner (H : (Fin 2 → Fin dh → ℝ) × (Fin 2 → Fin dh → ℝ) → ℝ) (hH : Continuous H) {B : ℝ}
    (hB : ∀ y, |H y| ≤ B) (n : ℕ) : Continuous (inner H n) := by
  haveI : IsProbabilityMeasure (stdG (Jt dh n)) := by unfold stdG; infer_instance
  unfold inner
  refine continuous_of_dominated (bound := fun _ => B) (fun X => ?_) (fun X => ?_) (integrable_const _)
    (Eventually.of_forall fun Z => ?_)
  · have h := hH.comp (continuous_rowsFrom.comp ((continuous_id.prodMk (continuous_const (y := X))) :
      Continuous fun Z : Jt dh n → ℝ => (Z, X)))
    exact h.aestronglyMeasurable
  · exact Eventually.of_forall fun Z => by rw [Real.norm_eq_abs]; exact hB _
  · have h := hH.comp (continuous_rowsFrom.comp ((continuous_const (y := Z)).prodMk continuous_id))
    exact h

lemma abs_inner_le (H : (Fin 2 → Fin dh → ℝ) × (Fin 2 → Fin dh → ℝ) → ℝ) {B : ℝ} (hB : ∀ y, |H y| ≤ B) (n : ℕ)
    (X : Fin 2 × Fin n → ℝ) : |inner H n X| ≤ B := by
  haveI : IsProbabilityMeasure (stdG (Jt dh n)) := by unfold stdG; infer_instance
  unfold inner
  have := norm_integral_le_of_norm_le_const (μ := stdG (Jt dh n)) (f := fun Z => H (rowsFrom Z (xs X))) (C := B)
    (Eventually.of_forall fun Z => by rw [Real.norm_eq_abs]; exact hB _)
  simpa using this

/-- At stream coordinates with nonsingular Gram, the inner expectation is the Cholesky-mixed Gaussian integral. -/
lemma inner_eq_Psi (H : (Fin 2 → Fin dh → ℝ) × (Fin 2 → Fin dh → ℝ) → ℝ) (hH : Continuous H) {n : ℕ} (hn : 0 < n)
    (X : Fin 2 × Fin n → ℝ) (h0 : 0 < gram n 0 0 X) (h1 : 0 < gram n 1 1 X - gram n 0 1 X ^ 2 / gram n 0 0 X) :
    inner H n X = Psi H (chol00 (gram n 0 0 X), chol10 (gram n 0 0 X) (gram n 0 1 X),
      chol11 (gram n 0 0 X) (gram n 0 1 X) (gram n 1 1 X)) := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  set x0 : Fin n → ℝ := fun i => X (0, i) with hx0
  set x1 : Fin n → ℝ := fun i => X (1, i) with hx1
  have e00 : ipv x0 x0 / n = gram n 0 0 X := rfl
  have e01 : ipv x0 x1 / n = gram n 0 1 X := rfl
  have e11 : ipv x1 x1 / n = gram n 1 1 X := rfl
  have hp0 : 0 < ipv x0 x0 := by
    have : ipv x0 x0 = n * gram n 0 0 X := by rw [← e00]; field_simp
    rw [this]; positivity
  have hp1 : 0 < ipv (gsW x0 x1) (gsW x0 x1) := by
    rw [ipv_w x1 hp0]
    have : ipv x1 x1 - ipv x0 x1 ^ 2 / ipv x0 x0 = n * (gram n 1 1 X - gram n 0 1 X ^ 2 / gram n 0 0 X) := by
      rw [← e00, ← e01, ← e11]
      field_simp
    rw [this]; positivity
  unfold inner
  have := cond_gauss (dh := dh) hn hp0 hp1 H hH.measurable
  rw [e00, e01, e11] at this
  exact this

lemma chol_star : (chol00 1, chol10 1 0, chol11 1 0 1) = ((1 : ℝ), (0 : ℝ), (1 : ℝ)) := by
  simp [chol00, chol10, chol11]

/-- The Cholesky map is continuous at the identity Gram matrix. -/
lemma continuousAt_chol_psi (H : (Fin 2 → Fin dh → ℝ) × (Fin 2 → Fin dh → ℝ) → ℝ) (hH : Continuous H) {B : ℝ}
    (hB : ∀ y, |H y| ≤ B) :
    ContinuousAt (fun g : ℝ × ℝ × ℝ => Psi H (chol00 g.1, chol10 g.1 g.2.1, chol11 g.1 g.2.1 g.2.2)) ((1 : ℝ), (0 : ℝ), (1 : ℝ)) := by
  have hg1 : ContinuousAt (fun g : ℝ × ℝ × ℝ => g.1) ((1 : ℝ), (0 : ℝ), (1 : ℝ)) := continuousAt_fst
  have hg2 : ContinuousAt (fun g : ℝ × ℝ × ℝ => g.2.1) ((1 : ℝ), (0 : ℝ), (1 : ℝ)) :=
    (continuous_fst.comp continuous_snd).continuousAt
  have hg3 : ContinuousAt (fun g : ℝ × ℝ × ℝ => g.2.2) ((1 : ℝ), (0 : ℝ), (1 : ℝ)) :=
    (continuous_snd.comp continuous_snd).continuousAt
  have hs : ContinuousAt (fun g : ℝ × ℝ × ℝ => Real.sqrt g.1) ((1 : ℝ), (0 : ℝ), (1 : ℝ)) :=
    Real.continuous_sqrt.continuousAt.comp hg1
  have h00 : ContinuousAt (fun g : ℝ × ℝ × ℝ => chol00 g.1) ((1 : ℝ), (0 : ℝ), (1 : ℝ)) := hs
  have h10 : ContinuousAt (fun g : ℝ × ℝ × ℝ => chol10 g.1 g.2.1) ((1 : ℝ), (0 : ℝ), (1 : ℝ)) :=
    hg2.div hs (by simp)
  have h11 : ContinuousAt (fun g : ℝ × ℝ × ℝ => chol11 g.1 g.2.1 g.2.2) ((1 : ℝ), (0 : ℝ), (1 : ℝ)) := by
    have : ContinuousAt (fun g : ℝ × ℝ × ℝ => g.2.2 - g.2.1 ^ 2 / g.1) ((1 : ℝ), (0 : ℝ), (1 : ℝ)) :=
      hg3.sub ((hg2.pow 2).div hg1 (by simp))
    exact Real.continuous_sqrt.continuousAt.comp this
  have hmap : ContinuousAt (fun g : ℝ × ℝ × ℝ => (chol00 g.1, chol10 g.1 g.2.1, chol11 g.1 g.2.1 g.2.2))
      ((1 : ℝ), (0 : ℝ), (1 : ℝ)) := h00.prodMk (h10.prodMk h11)
  exact (continuous_Psi H hH hB).continuousAt.comp hmap

/-- **The block expectation converges to the Gaussian integral at the identity kernel.** -/
theorem inner_tendsto (hdh : 0 < dh) (H : (Fin 2 → Fin dh → ℝ) × (Fin 2 → Fin dh → ℝ) → ℝ) (hH : Continuous H) {B : ℝ}
    (hB0 : 0 ≤ B) (hB : ∀ y, |H y| ≤ B) :
    Tendsto (fun m : ℕ => ∫ X, inner H (m * dh) X ∂(stdG (Fin 2 × Fin (m * dh)))) atTop
      (𝓝 (Psi H ((1 : ℝ), (0 : ℝ), (1 : ℝ)))) := by
  have hprob : ∀ m : ℕ, IsProbabilityMeasure (stdG (Fin 2 × Fin (m * dh))) := fun m => by
    unfold stdG; infer_instance
  refine integral_tendsto_of_cvp (fun m : ℕ => stdG (Fin 2 × Fin (m * dh))) (fun m X => inner H (m * dh) X)
    (fun m => (continuous_inner H hH hB (m * dh)).measurable) hB0 (fun m X => abs_inner_le H hB (m * dh) X) ?_
  intro ε hε
  have hc := continuousAt_chol_psi H hH hB
  rw [Metric.continuousAt_iff] at hc
  obtain ⟨δ, hδ, hcδ⟩ := hc ε hε
  set η : ℝ := min δ (1 / 4) with hη
  have hηpos : 0 < η := lt_min hδ (by norm_num)
  have hηδ : η ≤ δ := min_le_left _ _
  have hη4 : η ≤ 1 / 4 := min_le_right _ _
  -- the three gram events
  have h00 := gram_cvp hdh 0 0 hηpos
  have h01 := gram_cvp hdh 0 1 hηpos
  have h11 := gram_cvp hdh 1 1 hηpos
  have hsum := (h00.add h01).add h11
  rw [add_zero, add_zero] at hsum
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hsum
    (Eventually.of_forall fun m => zero_le) ?_
  filter_upwards [eventually_gt_atTop 0] with m hm
  have hn : 0 < m * dh := Nat.mul_pos hm hdh
  have hsub : {X : Fin 2 × Fin (m * dh) → ℝ | ε ≤ |inner H (m * dh) X - Psi H ((1 : ℝ), (0 : ℝ), (1 : ℝ))|}
      ⊆ ({X | η ≤ |gram (m * dh) 0 0 X - if (0 : Fin 2) = 0 then 1 else 0|}
          ∪ {X | η ≤ |gram (m * dh) 0 1 X - if (0 : Fin 2) = 1 then 1 else 0|})
        ∪ {X | η ≤ |gram (m * dh) 1 1 X - if (1 : Fin 2) = 1 then 1 else 0|} := by
    intro X hX
    simp only [Set.mem_setOf_eq, Set.mem_union] at hX ⊢
    by_contra hcon
    push_neg at hcon
    obtain ⟨⟨c00, c01⟩, c11⟩ := hcon
    simp only [if_true] at c00 c11
    have e01 : ((if (0 : Fin 2) = 1 then (1 : ℝ) else 0)) = 0 := by simp
    rw [e01, sub_zero] at c01
    set g00 := gram (m * dh) 0 0 X with hg00
    set g01 := gram (m * dh) 0 1 X with hg01
    set g11 := gram (m * dh) 1 1 X with hg11
    have a00 : |g00 - 1| < η := c00
    have a01 : |g01| < η := c01
    have a11 : |g11 - 1| < η := c11
    have b00 := abs_lt.1 a00
    have b01 := abs_lt.1 a01
    have b11 := abs_lt.1 a11
    have hg0 : 0 < g00 := by linarith [b00.1]
    have hg1 : 0 < g11 - g01 ^ 2 / g00 := by
      have h34 : 3 / 4 < g00 := by linarith [b00.1]
      have hsq : g01 ^ 2 ≤ (1 / 4) ^ 2 := by
        have : |g01| ≤ 1 / 4 := by linarith
        nlinarith [abs_nonneg g01, sq_abs g01]
      have : g01 ^ 2 / g00 ≤ (1 / 16) / (3 / 4) := by
        rw [div_le_div_iff₀ hg0 (by norm_num)]
        nlinarith
      linarith [b11.1]
    have hinner := inner_eq_Psi H hH hn X hg0 hg1
    have hdist : dist (g00, g01, g11) ((1 : ℝ), (0 : ℝ), (1 : ℝ)) < δ := by
      rw [Prod.dist_eq, Prod.dist_eq, Real.dist_eq, Real.dist_eq, Real.dist_eq]
      simp only [sub_zero]
      exact max_lt (lt_of_lt_of_le a00 hηδ) (max_lt (lt_of_lt_of_le a01 hηδ) (lt_of_lt_of_le a11 hηδ))
    have hres := hcδ hdist
    rw [Real.dist_eq] at hres
    simp only [chol_star] at hres
    have : ε ≤ |inner H (m * dh) X - Psi H ((1 : ℝ), (0 : ℝ), (1 : ℝ))| := hX
    rw [hinner] at this
    linarith
  exact (measure_mono hsub).trans ((measure_union_le _ _).trans (add_le_add (measure_union_le _ _) le_rfl))

end Limit

end TensorEngine.Blocks
