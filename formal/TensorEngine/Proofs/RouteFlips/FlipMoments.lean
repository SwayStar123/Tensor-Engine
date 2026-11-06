import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.MeasureTheory.Integral.Bochner.Set
import TensorEngine.Proofs.RouteFlips.Gate

/-!
# The flip part's mean square is `p` times its conditional size (RMS law, expert-contrast bounds, truncated moment)

The flip part vanishes off the flip event, so its mean square is the flip probability times its
conditional mean square: its RMS is `Θ(√p)` when the conditional jump energy is two-sided bounded. The
expert-contrast (Gram) condition supplies that two-sided bound pointwise; the truncated moment bound is the version
for an unbounded diameter.
-/

namespace TensorEngine.RouteFlips

open MeasureTheory Finset

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

/-- If the flip part `j` (any real "size" variable, e.g. `‖J‖`) vanishes off the flip event
`Φ` and its conditional mean square on `Φ` lies in `[j₋², j₊²]`, its RMS lies in `[j₋ √p, j₊ √p]`,
`p = μ Φ`. -/
theorem flip_rms_bounds (j : Ω → ℝ) (Φ : Set Ω) (hΦ : MeasurableSet Φ)
    (hj : Integrable (fun ω => j ω ^ 2) μ) (hoff : ∀ ω ∉ Φ, j ω = 0) (jlo jhi : ℝ)
    (hjlo : 0 ≤ jlo) (hjhi : 0 ≤ jhi)
    (hlo : jlo ^ 2 * (μ Φ).toReal ≤ ∫ ω in Φ, j ω ^ 2 ∂μ)
    (hhi : ∫ ω in Φ, j ω ^ 2 ∂μ ≤ jhi ^ 2 * (μ Φ).toReal) :
    (∫ ω, j ω ^ 2 ∂μ = ∫ ω in Φ, j ω ^ 2 ∂μ) ∧
      jlo * Real.sqrt (μ Φ).toReal ≤ Real.sqrt (∫ ω, j ω ^ 2 ∂μ) ∧
      Real.sqrt (∫ ω, j ω ^ 2 ∂μ) ≤ jhi * Real.sqrt (μ Φ).toReal := by
  have heq : ∫ ω, j ω ^ 2 ∂μ = ∫ ω in Φ, j ω ^ 2 ∂μ := by
    rw [← integral_indicator hΦ]
    congr 1
    funext ω
    by_cases hω : ω ∈ Φ
    · simp [hω]
    · simp [hω, hoff ω hω]
  refine ⟨heq, ?_, ?_⟩
  · rw [heq]
    have hs := Real.sqrt_le_sqrt hlo
    rw [Real.sqrt_mul (sq_nonneg jlo), Real.sqrt_sq_eq_abs, abs_of_nonneg hjlo] at hs
    exact hs
  · rw [heq]
    have hs := Real.sqrt_le_sqrt hhi
    rw [Real.sqrt_mul (sq_nonneg jhi), Real.sqrt_sq_eq_abs, abs_of_nonneg hjhi] at hs
    exact hs

/-- With `|j| ≤ D` and `j = 0` off `Φ`, the mean square is at most `R² p + E[D² 1{D > R}]`. -/
theorem flip_moment_le (j D : Ω → ℝ) (Φ : Set Ω) (hΦ : MeasurableSet Φ) (hD : Measurable D)
    (hD2 : Integrable (fun ω => D ω ^ 2) μ) (hj : AEStronglyMeasurable j μ)
    (hjD : ∀ ω, |j ω| ≤ D ω) (hoff : ∀ ω ∉ Φ, j ω = 0) (R : ℝ) (hR : 0 ≤ R) :
    ∫ ω, j ω ^ 2 ∂μ ≤ R ^ 2 * (μ Φ).toReal + ∫ ω in {ω | R < D ω}, D ω ^ 2 ∂μ := by
  have hD0 : ∀ ω, 0 ≤ D ω := fun ω => (abs_nonneg (j ω)).trans (hjD ω)
  have hj2 : Integrable (fun ω => j ω ^ 2) μ := by
    apply hD2.mono' (hj.pow 2)
    filter_upwards [] with ω
    rw [Pi.pow_apply, Real.norm_eq_abs, abs_of_nonneg (sq_nonneg (j ω))]
    rw [← sq_abs (j ω)]
    exact (sq_le_sq₀ (abs_nonneg _) (hD0 ω)).2 (hjD ω)
  have hpoint : ∀ ω, j ω ^ 2 ≤ R ^ 2 * Φ.indicator (fun _ => (1 : ℝ)) ω +
      {ω | R < D ω}.indicator (fun ω => D ω ^ 2) ω := by
    intro ω
    by_cases hω : ω ∈ Φ
    · by_cases hlarge : R < D ω
      · simp [hω, hlarge]
        have hj_sq : j ω ^ 2 ≤ D ω ^ 2 := by
          rw [← sq_abs (j ω)]
          exact (sq_le_sq₀ (abs_nonneg _) (hD0 ω)).2 (hjD ω)
        nlinarith [sq_nonneg R]
      · simp [hω, hlarge]
        have hj_sq : j ω ^ 2 ≤ D ω ^ 2 := by
          rw [← sq_abs (j ω)]
          exact (sq_le_sq₀ (abs_nonneg _) (hD0 ω)).2 (hjD ω)
        have hDR : D ω ^ 2 ≤ R ^ 2 := (sq_le_sq₀ (hD0 ω) hR).2 (le_of_not_gt hlarge)
        exact hj_sq.trans hDR
    · rw [hoff ω hω, zero_pow (by norm_num : (2 : ℕ) ≠ 0)]
      exact add_nonneg (mul_nonneg (sq_nonneg R) (Set.indicator_nonneg (fun _ _ => zero_le_one) _))
        (Set.indicator_nonneg (fun _ _ => sq_nonneg _) _)
  have hfirst : Integrable (fun ω => R ^ 2 * Φ.indicator (fun _ => (1 : ℝ)) ω) μ := by
    simpa only [Pi.one_apply] using
      ((integrable_const (1 : ℝ) : Integrable (fun _ : Ω => (1 : ℝ)) μ).indicator hΦ).const_mul (R ^ 2)
  have hsecond : Integrable ({ω | R < D ω}.indicator fun ω => D ω ^ 2) μ :=
    Integrable.indicator hD2 (measurableSet_lt measurable_const hD)
  calc
    ∫ ω, j ω ^ 2 ∂μ ≤ ∫ ω, (R ^ 2 * Φ.indicator (fun _ => (1 : ℝ)) ω +
        {ω | R < D ω}.indicator (fun ω => D ω ^ 2) ω) ∂μ :=
      integral_mono_ae hj2 (hfirst.add hsecond)
        (Filter.Eventually.of_forall hpoint)
    _ = R ^ 2 * (μ Φ).toReal + ∫ ω in {ω | R < D ω}, D ω ^ 2 ∂μ := by
      rw [integral_add hfirst hsecond, integral_const_mul, integral_indicator_const (1 : ℝ) hΦ,
        integral_indicator (measurableSet_lt measurable_const hD)]
      simp [Measure.real]


/-- The generic truncated-moment bound applied to the routed flip and its expert diameter. -/
theorem routed_flip_moment_le {E : ℕ} {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    (k : ℕ) (A B : Ω → Finset (Fin E)) (s' : Ω → Fin E → ℝ) (F' : Ω → Fin E → V)
    (D : Ω → ℝ) (hk : 0 < k) (hAk : ∀ ω, (A ω).card = k)
    (hB : ∀ ω, TopK k (B ω) (s' ω)) (hdiam : ∀ ω a b, ‖F' ω a - F' ω b‖ ≤ D ω)
    (hΦ : MeasurableSet {ω | B ω ≠ A ω}) (hD : Measurable D)
    (hD2 : Integrable (fun ω => D ω ^ 2) μ)
    (hj : AEStronglyMeasurable (fun ω => ‖routed (B ω) (s' ω) (F' ω) - routed (A ω) (s' ω) (F' ω)‖) μ)
    (R : ℝ) (hR : 0 ≤ R) :
    ∫ ω, ‖routed (B ω) (s' ω) (F' ω) - routed (A ω) (s' ω) (F' ω)‖ ^ 2 ∂μ ≤
      R ^ 2 * (μ {ω | B ω ≠ A ω}).toReal + ∫ ω in {ω | R < D ω}, D ω ^ 2 ∂μ := by
  apply flip_moment_le _ D {ω | B ω ≠ A ω} hΦ hD hD2 hj
  · intro ω
    rw [abs_of_nonneg (norm_nonneg _)]
    by_cases h : A ω = B ω
    · have hne : (A ω).Nonempty := Finset.card_pos.mp ((hAk ω).symm ▸ hk)
      obtain ⟨e, he⟩ := hne
      have hD0 : 0 ≤ D ω := by simpa using hdiam ω e e
      rw [h]
      simpa using hD0
    · simpa [h] using flip_part_le_diam k (A ω) (B ω) (s' ω) (F' ω) (D ω) hk
        (hAk ω) (hB ω) (hdiam ω)
  · intro ω hω
    simp only [Set.mem_setOf_eq, not_not] at hω
    rw [hω]
    simp
  · exact hR

variable {E : ℕ} {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]

private lemma gate_lower_of_span (k : ℕ) (hk : 0 < k) (A : Finset (Fin E))
    (hAk : A.card = k) (s : Fin E → ℝ) (B0 : ℝ) (e : Fin E) (he : e ∈ A)
    (hspan : ∀ i ∈ A, s i - s e ≤ B0) : Real.exp (-B0) / k ≤ gate A s e := by
  have hden_pos : 0 < ∑ j ∈ A, Real.exp (s j) :=
    Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨e, he⟩
  have hterm : ∀ j ∈ A, Real.exp (s j) ≤ Real.exp (s e + B0) := by
    intro j hj
    rw [Real.exp_le_exp]
    linarith [hspan j hj]
  have hden : ∑ j ∈ A, Real.exp (s j) ≤ k * Real.exp (s e + B0) := by
    calc
      ∑ j ∈ A, Real.exp (s j) ≤ ∑ _j ∈ A, Real.exp (s e + B0) :=
        Finset.sum_le_sum fun j hj => hterm j hj
      _ = k * Real.exp (s e + B0) := by simp [hAk]
  simp only [gate, if_pos he]
  rw [div_le_div_iff₀ (by positivity : (0 : ℝ) < k) hden_pos]
  calc
    Real.exp (-B0) * ∑ j ∈ A, Real.exp (s j) ≤
        Real.exp (-B0) * (k * Real.exp (s e + B0)) := mul_le_mul_of_nonneg_left hden (Real.exp_pos _).le
    _ = Real.exp (s e) * k := by
      rw [Real.exp_add, Real.exp_neg]
      field_simp

private lemma gate_le_one (A : Finset (Fin E)) (hA : A.Nonempty) (s : Fin E → ℝ)
    (e : Fin E) : gate A s e ≤ 1 := by
  have hsum := sum_gate A hA s
  calc
    gate A s e ≤ ∑ i, gate A s i := Finset.single_le_sum (fun i _ => gate_nonneg A s i) (Finset.mem_univ e)
    _ = 1 := hsum

/-- Pointwise: if the post-step experts' Gram form is two-sided bounded on zero-sum weight
vectors supported on `A ∪ B` (`λ‖x‖² ≤ ‖Σ x_e F' e‖² ≤ Λ‖x‖²` for `Σ x = 0`) and the post-step scores of the old and new
selections span at most `B0`, a flip's part satisfies `2λ e^{-2B0}/k² ≤ ‖J‖² ≤ 2Λ`. -/
theorem flip_part_sq_bounds (k : ℕ) (hk : 0 < k) (A B : Finset (Fin E)) (s' : Fin E → ℝ)
    (F' : Fin E → V) (lam Lam B0 : ℝ) (hAk : A.card = k) (hB : TopK k B s') (hflip : A ≠ B)
    (hspan : ∀ i ∈ A ∪ B, ∀ j ∈ A ∪ B, s' i - s' j ≤ B0)
    (hgram : ∀ x : Fin E → ℝ, (∀ e ∉ A ∪ B, x e = 0) → ∑ e, x e = 0 →
      lam * ∑ e, x e ^ 2 ≤ ‖∑ e, x e • F' e‖ ^ 2 ∧ ‖∑ e, x e • F' e‖ ^ 2 ≤ Lam * ∑ e, x e ^ 2) :
    2 * lam * Real.exp (-2 * B0) / k ^ 2 ≤ ‖routed B s' F' - routed A s' F'‖ ^ 2 ∧
      ‖routed B s' F' - routed A s' F'‖ ^ 2 ≤ 2 * Lam := by
  classical
  have hBk : B.card = k := hB.1
  have hAne : A.Nonempty := Finset.card_pos.mp (hAk.symm ▸ hk)
  have hBne : B.Nonempty := Finset.card_pos.mp (hBk.symm ▸ hk)
  let x : Fin E → ℝ := fun e => gate B s' e - gate A s' e
  have hxsum : ∑ e, x e = 0 := by
    simp only [x, Finset.sum_sub_distrib, sum_gate A hAne s', sum_gate B hBne s', sub_self]
  have hjump : routed B s' F' - routed A s' F' = ∑ e, x e • F' e := by
    simp only [routed, x, ← Finset.sum_sub_distrib, sub_smul]
  have hAB : ∃ e, e ∈ B ∧ e ∉ A := by
    by_contra hn
    push Not at hn
    have hsub : B ⊆ A := fun e he => hn e he
    exact hflip (Finset.eq_of_subset_of_card_le hsub (by omega)).symm
  have hBA : ∃ e, e ∈ A ∧ e ∉ B := by
    by_contra hn
    push Not at hn
    have hsub : A ⊆ B := fun e he => hn e he
    exact hflip (Finset.eq_of_subset_of_card_le hsub (by omega))
  obtain ⟨eb, hebB, hebA⟩ := hAB
  obtain ⟨ea, heaA, heaB⟩ := hBA
  have hgb : Real.exp (-B0) / k ≤ gate B s' eb :=
    gate_lower_of_span k hk B hBk s' B0 eb hebB fun i hi =>
      hspan i (Finset.mem_union_right A hi) eb (Finset.mem_union_right A hebB)
  have hga : Real.exp (-B0) / k ≤ gate A s' ea :=
    gate_lower_of_span k hk A hAk s' B0 ea heaA fun i hi =>
      hspan i (Finset.mem_union_left B hi) ea (Finset.mem_union_left B heaA)
  have hxeb : x eb = gate B s' eb := by simp [x, gate, hebA]
  have hxea : x ea = -gate A s' ea := by simp [x, gate, heaB]
  have hpair : x eb ^ 2 + x ea ^ 2 ≤ ∑ e, x e ^ 2 := by
    calc
      x eb ^ 2 + x ea ^ 2 = ∑ e ∈ {eb, ea}, x e ^ 2 :=
        (Finset.sum_pair (f := fun e => x e ^ 2)
          (show eb ≠ ea by intro h; subst h; exact hebA heaA)).symm
      _ ≤ ∑ e, x e ^ 2 :=
        Finset.sum_le_sum_of_subset_of_nonneg (by simp) (fun _ _ _ => sq_nonneg _)
  have hxlo : 2 * (Real.exp (-B0) / k) ^ 2 ≤ ∑ e, x e ^ 2 := by
    calc
      2 * (Real.exp (-B0) / k) ^ 2 ≤ x eb ^ 2 + x ea ^ 2 := by
        rw [hxeb, hxea, neg_sq]
        nlinarith [sq_le_sq₀ (by positivity : 0 ≤ Real.exp (-B0) / (k : ℝ)) (gate_nonneg B s' eb) |>.2 hgb,
          sq_le_sq₀ (by positivity : 0 ≤ Real.exp (-B0) / (k : ℝ)) (gate_nonneg A s' ea) |>.2 hga]
      _ ≤ _ := hpair
  have hxhi : ∑ e, x e ^ 2 ≤ 2 := by
    calc
      ∑ e, x e ^ 2 ≤ ∑ e, (gate B s' e + gate A s' e) := by
        apply Finset.sum_le_sum
        intro e _
        have hb0 := gate_nonneg B s' e
        have ha0 := gate_nonneg A s' e
        have hb1 := gate_le_one B hBne s' e
        have ha1 := gate_le_one A hAne s' e
        simp only [x]
        nlinarith [sq_nonneg (gate B s' e - gate A s' e)]
      _ = 2 := by rw [Finset.sum_add_distrib, sum_gate B hBne, sum_gate A hAne]; norm_num
  rw [hjump]
  have hxsupp : ∀ e ∉ A ∪ B, x e = 0 := by
    intro e he
    simp only [x]
    have heA : e ∉ A := fun h => he (Finset.mem_union_left B h)
    have heB : e ∉ B := fun h => he (Finset.mem_union_right A h)
    simp [gate, heA, heB]
  obtain ⟨hgl, hgu⟩ := hgram x hxsupp hxsum
  constructor
  · have hid : 2 * lam * Real.exp (-2 * B0) / (k : ℝ) ^ 2 =
        lam * (2 * (Real.exp (-B0) / k) ^ 2) := by
      have hexp : Real.exp (-2 * B0) = Real.exp (-B0) ^ 2 := by
        rw [show -2 * B0 = -B0 + -B0 by ring, Real.exp_add]
        ring
      rw [hexp]
      field_simp
    rw [hid]
    by_cases hlam : 0 ≤ lam
    · exact (mul_le_mul_of_nonneg_left hxlo hlam).trans hgl
    · exact (mul_nonpos_of_nonpos_of_nonneg (le_of_not_ge hlam) (by positivity)).trans (sq_nonneg _)
  · have hLam : 0 ≤ Lam := by
      by_contra hn
      have hs : 0 < ∑ e, x e ^ 2 := lt_of_lt_of_le (by positivity) hxlo
      have : Lam * ∑ e, x e ^ 2 < 0 := mul_neg_of_neg_of_pos (lt_of_not_ge hn) hs
      nlinarith [sq_nonneg ‖∑ e, x e • F' e‖]
    calc
      ‖∑ e, x e • F' e‖ ^ 2 ≤ Lam * ∑ e, x e ^ 2 := hgu
      _ ≤ Lam * 2 := mul_le_mul_of_nonneg_left hxhi hLam
      _ = 2 * Lam := mul_comm _ _

/-- Over a family: with the Gram and span conditions of `flip_part_sq_bounds` on an event `G`, the flip part's mean
square is at least `c (p - P(Φ \ G))` and at most `2Λ p + E[‖J‖²; Φ \ G]`, for `c = 2λe^{-2B0}/k²`, `p = P(Φ)`,
`Φ` the flip event; with `Φ ⊆ G`, `c p ≤ E‖J‖² ≤ 2Λ p`. -/
theorem routed_flip_sq_moment_bounds (k : ℕ) (hk : 0 < k) (A B : Ω → Finset (Fin E)) (s' : Ω → Fin E → ℝ)
    (F' : Ω → Fin E → V) (lam Lam B0 : ℝ) (hLam : 0 ≤ Lam) (G : Set Ω) (hG : MeasurableSet G)
    (hΦ : MeasurableSet {ω | B ω ≠ A ω}) (hAk : ∀ ω, (A ω).card = k) (hB : ∀ ω, TopK k (B ω) (s' ω))
    (hJ : Integrable (fun ω => ‖routed (B ω) (s' ω) (F' ω) - routed (A ω) (s' ω) (F' ω)‖ ^ 2) μ)
    (hspan : ∀ ω ∈ G, ∀ i ∈ A ω ∪ B ω, ∀ j ∈ A ω ∪ B ω, s' ω i - s' ω j ≤ B0)
    (hgram : ∀ ω ∈ G, ∀ x : Fin E → ℝ, (∀ e ∉ A ω ∪ B ω, x e = 0) → ∑ e, x e = 0 →
      lam * ∑ e, x e ^ 2 ≤ ‖∑ e, x e • F' ω e‖ ^ 2 ∧ ‖∑ e, x e • F' ω e‖ ^ 2 ≤ Lam * ∑ e, x e ^ 2) :
    2 * lam * Real.exp (-2 * B0) / k ^ 2 * ((μ {ω | B ω ≠ A ω}).toReal - (μ ({ω | B ω ≠ A ω} \ G)).toReal) ≤
        ∫ ω, ‖routed (B ω) (s' ω) (F' ω) - routed (A ω) (s' ω) (F' ω)‖ ^ 2 ∂μ ∧
      ∫ ω, ‖routed (B ω) (s' ω) (F' ω) - routed (A ω) (s' ω) (F' ω)‖ ^ 2 ∂μ ≤
        2 * Lam * (μ {ω | B ω ≠ A ω}).toReal +
          ∫ ω in {ω | B ω ≠ A ω} \ G, ‖routed (B ω) (s' ω) (F' ω) - routed (A ω) (s' ω) (F' ω)‖ ^ 2 ∂μ := by
  set Φ := {ω | B ω ≠ A ω}
  set J : Ω → ℝ := fun ω => ‖routed (B ω) (s' ω) (F' ω) - routed (A ω) (s' ω) (F' ω)‖ ^ 2 with hJdef
  set c := 2 * lam * Real.exp (-2 * B0) / k ^ 2
  have hon : ∀ ω ∈ Φ ∩ G, c ≤ J ω ∧ J ω ≤ 2 * Lam := fun ω hω =>
    flip_part_sq_bounds k hk (A ω) (B ω) (s' ω) (F' ω) lam Lam B0 (hAk ω) (hB ω) (Ne.symm hω.1)
      (hspan ω hω.2) (hgram ω hω.2)
  have hoff : ∀ ω ∉ Φ, J ω = 0 := by
    intro ω hω
    have hAB : B ω = A ω := not_not.mp hω
    simp [J, hAB]
  have hΦG := hΦ.inter hG
  have hΦmG := hΦ.diff hG
  have hsplit : (μ (Φ ∩ G)).toReal = (μ Φ).toReal - (μ (Φ \ G)).toReal := by
    rw [← measure_inter_add_sdiff Φ hG, ENNReal.toReal_add (measure_ne_top μ _) (measure_ne_top μ _)]
    ring
  have hind : Integrable ((Φ ∩ G).indicator fun _ => (1 : ℝ)) μ := (integrable_const 1).indicator hΦG
  have hconst (b : ℝ) : ∫ ω, b * (Φ ∩ G).indicator (fun _ => (1 : ℝ)) ω ∂μ = b * (μ (Φ ∩ G)).toReal := by
    rw [integral_const_mul, integral_indicator_const (1 : ℝ) hΦG]
    simp [Measure.real]
  constructor
  · rw [← hsplit, ← hconst]
    refine integral_mono (hind.const_mul c) hJ fun ω => ?_
    by_cases hω : ω ∈ Φ ∩ G
    · rw [Set.indicator_of_mem hω, mul_one]
      exact (hon ω hω).1
    · rw [Set.indicator_of_notMem hω, mul_zero]
      positivity
  · have hdiff : Integrable ((Φ \ G).indicator J) μ := hJ.indicator hΦmG
    have hpoint : ∀ ω, J ω ≤ 2 * Lam * (Φ ∩ G).indicator (fun _ => (1 : ℝ)) ω + (Φ \ G).indicator J ω := by
      intro ω
      by_cases hω : ω ∈ Φ
      · by_cases hωG : ω ∈ G
        · rw [Set.indicator_of_mem (show ω ∈ Φ ∩ G from ⟨hω, hωG⟩),
            Set.indicator_of_notMem fun h => h.2 hωG, mul_one, add_zero]
          exact (hon ω ⟨hω, hωG⟩).2
        · rw [Set.indicator_of_notMem fun h => hωG h.2, Set.indicator_of_mem (show ω ∈ Φ \ G from ⟨hω, hωG⟩),
            mul_zero, zero_add]
      · rw [Set.indicator_of_notMem fun h => hω h.1, Set.indicator_of_notMem fun h => hω h.1, hoff ω hω]
        simp
    have hmono : (μ (Φ ∩ G)).toReal ≤ (μ Φ).toReal :=
      ENNReal.toReal_mono (measure_ne_top μ _) (measure_mono Set.inter_subset_left)
    calc
      ∫ ω, J ω ∂μ ≤ ∫ ω, (2 * Lam * (Φ ∩ G).indicator (fun _ => (1 : ℝ)) ω + (Φ \ G).indicator J ω) ∂μ :=
        integral_mono hJ ((hind.const_mul _).add hdiff) hpoint
      _ = 2 * Lam * (μ (Φ ∩ G)).toReal + ∫ ω in Φ \ G, J ω ∂μ := by
        rw [integral_add (hind.const_mul _) hdiff, hconst, integral_indicator hΦmG]
      _ ≤ 2 * Lam * (μ Φ).toReal + ∫ ω in Φ \ G, J ω ∂μ := by
        gcongr

end TensorEngine.RouteFlips
