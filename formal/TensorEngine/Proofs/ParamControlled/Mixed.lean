import TensorEngine.Proofs.ParamControlled.Defs
import TensorEngine.Proofs.Programs.NonSmooth.PB
import TensorEngine.Proofs.Programs.Tight
import TensorEngine.Proofs.Programs.Stability.Transfer

open Filter MeasureTheory Topology
open scoped ENNReal
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NonSmooth

/-- Sup norm on the selected coordinates (zero for the empty set). -/
def maskedNorm {k : ℕ} (S : Set ℕ) (u : Fin k → ℝ) : ℝ := by
  classical
  exact ‖fun j : Fin k => if (j : ℕ) ∈ S then u j else 0‖

/-- Pure polynomial growth on the selected coordinates within a neighbourhood of the parameter. -/
def PureGrowth {P : Type*} [NormedAddCommGroup P] {k : ℕ}
    (f : P → (Fin k → ℝ) → ℝ) (p₀ : P) (S : Set ℕ) : Prop :=
  ∃ δ > 0, ∃ (C : ℝ) (r : ℕ), 0 ≤ C ∧ ∀ m u, ‖m - p₀‖ ≤ δ →
    |f m u| ≤ C * (1 + maskedNorm S u)^r

/-- Admissibility of the mixed term requires α strictly below the critical 2/q exponent. -/
def Admissible {P : Type*} [NormedAddCommGroup P] [MeasurableSpace P] {k : ℕ}
    (S : Set ℕ) (q : ℕ) (f : P → (Fin k → ℝ) → ℝ) (p₀ : P)
    (z : (Fin k → ℝ) → Fin k → ℝ) : Prop :=
  LocalRegAt f p₀ z ∧ ∃ δ > 0, ∃ (C α : ℝ) (r s : ℕ), 0 ≤ C ∧ 0 ≤ α ∧ α < 2 / (q : ℝ) ∧
    ∀ m u, ‖m - p₀‖ ≤ δ →
      |f m u| ≤ C * ((1 + maskedNorm S u)^r +
        (1 + maskedNorm S u)^s * Real.rpow (1 + maskedNorm Sᶜ u) α +
        Real.rpow (1 + maskedNorm Sᶜ u) (2 / (q : ℝ)))

section Split

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
  (μ : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (μ n)]
  {P : Type*} [NormedAddCommGroup P] [MeasurableSpace P] {k : ℕ}

/-- Tight moments of the selected row coordinates. -/
def MaskedMomBdd (S : Set ℕ) (G : ∀ n, Ω n → Fin n → Fin k → ℝ) : Prop :=
  ∀ j : Fin k, (j : ℕ) ∈ S → ∀ q : ℕ,
    Tight μ (fun n ω => (∑ i, |G n ω i j|^q) / n)

/-- Frozen averages converge for all Borel tests of polynomial growth. -/
def FrozenReadout (G : ∀ n, Ω n → Fin n → Fin k → ℝ)
    (z : (Fin k → ℝ) → Fin k → ℝ) : Prop :=
  ∀ f, PB f → CvI ProbRate μ (fun n ω => (∑ i, f (G n ω i)) / n)
    (∫ ξ, f (z ξ) ∂(stdPi k))

/-- The mean-square row discrepancy tends to zero. -/
abbrev RowsClose (G F : ∀ n, Ω n → Fin n → Fin k → ℝ) :=
  CvI ProbRate μ (fun n ω => (∑ i, ‖G n ω i - F n ω i‖^2) / n) 0

/-- Parameter convergence on a width-indexed family of spaces. -/
def ParamClose (m : ∀ n, Ω n → P) (m₀ : P) : Prop :=
  ∀ ε > 0, ProbRate fun n => μ n {ω | ε ≤ ‖m n ω - m₀‖}

/-- Rowwise powered error of a map and its frozen evaluation. -/
def readError (q : ℕ) (f : P → (Fin k → ℝ) → ℝ) (m : ∀ n, Ω n → P)
    (m₀ : P) (G F : ∀ n, Ω n → Fin n → Fin k → ℝ) (n : ℕ) (ω : Ω n) (i : Fin n) : ℝ :=
  |f (m n ω) (G n ω i) - f m₀ (F n ω i)|^q

variable {μ} {S : Set ℕ} {q : ℕ} {f : P → (Fin k → ℝ) → ℝ} {m₀ : P}
  {m : ∀ n, Ω n → P} {G F : ∀ n, Ω n → Fin n → Fin k → ℝ} {z : (Fin k → ℝ) → Fin k → ℝ}

private lemma frozen_limit_aemeasurable (hF : FrozenReadout μ F z) : AEMeasurable z (stdPi k) := by
  apply aemeasurable_pi_iff.2
  intro j
  by_contra hn
  have h₀ : (∫ ξ, z ξ j ∂(stdPi k)) = 0 :=
    integral_undef fun h => hn h.aemeasurable
  have h₁ : (∫ ξ, (z ξ j + 1) ∂(stdPi k)) = 0 :=
    integral_undef fun h => hn (by
      have hm := h.aemeasurable.sub (aemeasurable_const (b := (1 : ℝ)))
      exact hm.congr (Eventually.of_forall fun ξ => by
        change z ξ j + 1 - 1 = z ξ j
        ring))
  have h := ((hF _ ((PB.coord j).add (PB.const 1))).congr_lim h₁).sub rateIdeal_probRate
    ((hF _ (PB.coord j)).congr_lim h₀)
  rw [sub_self] at h
  have ht := h (1/2) (by norm_num)
  have hall (n : ℕ) (hn : 1 ≤ n) :
      μ n {ω | 1/2 ≤ |((∑ i, (F n ω i j + 1)) / n - (∑ i, F n ω i j) / n) - 0|} = 1 := by
    have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hn)
    have he : ∀ ω : Ω n, (∑ i, (F n ω i j + 1)) / n - (∑ i, F n ω i j) / n = 1 := by
      intro ω
      rw [Finset.sum_add_distrib, add_div, add_sub_cancel_left]
      simp [hn']
    simp only [he, sub_zero, abs_one]
    norm_num [measure_univ]
  have hsmall := ENNReal.tendsto_nhds_zero.1 ht (1/2) (by norm_num)
  obtain ⟨n, hn', hbad⟩ := ((eventually_ge_atTop 1).and hsmall).exists
  change μ n {ω | 1/2 ≤ |((∑ i, (F n ω i j + 1)) / n - (∑ i, F n ω i j) / n) - 0|} ≤ 1/2 at hbad
  rw [hall n hn'] at hbad
  norm_num at hbad

/-- Bound the good rows using the oscillation of a parameter-clamped map. -/
lemma good_rows_mixed (hf : Admissible S q f m₀ z)
    (hF : FrozenReadout μ F z) (hMom : ∀ s : ℕ, Integrable (fun ξ => (1 + ‖z ξ‖)^s) (stdPi k))
    (hm : ParamClose μ m m₀) :
    ∀ ε > 0, ∃ r > 0, ProbRate (fun n => μ n {ω | ε ≤
      (∑ i with ‖G n ω i - F n ω i‖ < r, readError q f m m₀ G F n ω i) / n}) := by
  classical
  obtain ⟨δ, hδ, C, d, hC, hg⟩ := hf.1.growth
  have hq : q ≠ 0 := by
    obtain ⟨_, _, _, α, _, _, _, hα, hαq, _⟩ := hf.2
    intro h
    subst q
    norm_num at hαq
    linarith
  let r (j : ℕ) := min δ 1 * (1 / ((j : ℝ) + 1))
  have hr (j : ℕ) : 0 < r j := by dsimp [r]; positivity
  have hle (j : ℕ) : r j ≤ min δ 1 := by
    dsimp [r]
    rw [mul_one_div]
    exact div_le_self (le_of_lt (lt_min hδ one_pos))
      (show (1 : ℝ) ≤ (j : ℝ)+1 by linarith [Nat.cast_nonneg (α := ℝ) j])
  have hrt : Tendsto r atTop (𝓝 0) := by
    simpa only [r, mul_zero] using
      (tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ)).const_mul (min δ 1)
  let A (j : ℕ) (u : Fin k → ℝ) : Set ℝ :=
    {b | ∃ (m : P) (v w : Fin k → ℝ), ‖m-m₀‖ < r j ∧ ‖v-u‖ < r j ∧ ‖w-u‖ < r j ∧
      b = |f m v - f m₀ w|^q}
  let U (j : ℕ) (u : Fin k → ℝ) := sSup (A j u)
  let D : ℝ := (2 * C * 2^d)^q
  have hne (j : ℕ) (u : Fin k → ℝ) : (A j u).Nonempty :=
    ⟨0, m₀, u, u, by simpa only [sub_self, norm_zero] using hr j,
      by simpa only [sub_self, norm_zero] using hr j, by simpa only [sub_self, norm_zero] using hr j,
      by simp [hq]⟩
  have hbd (j : ℕ) (u : Fin k → ℝ) :
      ∀ b ∈ A j u, b ≤ D * (1 + ‖u‖)^(d*q) := by
    rintro _ ⟨m, v, w, hm, hv, hw, rfl⟩
    have hw' (y : Fin k → ℝ) (hy : ‖y-u‖ < r j) : 1 + ‖y‖ ≤ 2 * (1 + ‖u‖) := by
      have h := norm_add_le (y-u) u
      rw [sub_add_cancel] at h
      linarith [hy.le.trans ((hle j).trans (min_le_right δ 1)), norm_nonneg u]
    have hp (y : Fin k → ℝ) (hy : ‖y-u‖ < r j) : C * (1 + ‖y‖)^d ≤ C * (2 * (1 + ‖u‖))^d :=
      mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (hw' y hy) d) hC
    have h1 := (hg m v (hm.le.trans ((hle j).trans (min_le_left δ 1)))).trans (hp v hv)
    have h2 := (hg m₀ w (by simpa only [sub_self, norm_zero] using hδ.le)).trans (hp w hw)
    calc
      _ ≤ (2 * (C * (2 * (1 + ‖u‖))^d))^q :=
        pow_le_pow_left₀ (abs_nonneg _) (by linarith [abs_sub (f m v) (f m₀ w)]) q
      _ = _ := by simp only [D, mul_pow, ← pow_mul]; ring
  have hU0 (j : ℕ) (u : Fin k → ℝ) : 0 ≤ U j u := by
    have hmem : 0 ∈ A j u := ⟨m₀, u, u, by simpa only [sub_self, norm_zero] using hr j,
      by simpa only [sub_self, norm_zero] using hr j, by simpa only [sub_self, norm_zero] using hr j, by simp [hq]⟩
    exact le_csSup ⟨_, hbd j u⟩ hmem
  have hUB (j : ℕ) (u : Fin k → ℝ) : U j u ≤ D * (1 + ‖u‖)^(d*q) :=
    csSup_le (hne j u) (hbd j u)
  have hUm (j : ℕ) : Measurable (U j) := by
    refine measurable_of_Ioi fun b => IsOpen.measurableSet ?_
    rw [Metric.isOpen_iff]
    intro u hu
    obtain ⟨_, ⟨m, v, w, hm, hv, hw, rfl⟩, hb⟩ := exists_lt_of_lt_csSup (hne j u) hu
    let s := min (r j - ‖v-u‖) (r j - ‖w-u‖)
    refine ⟨s, lt_min (sub_pos.mpr hv) (sub_pos.mpr hw), ?_⟩
    intro u' hu'
    have hd : ‖u'-u‖ < s := by simpa only [Metric.mem_ball, dist_eq_norm] using hu'
    have hh (y : Fin k → ℝ) (hy : s ≤ r j - ‖y-u‖) : ‖y-u'‖ < r j := by
      have htri := norm_add_le (y-u) (u-u')
      rw [show y-u+(u-u') = y-u' by abel, norm_sub_rev u u'] at htri
      linarith
    exact hb.trans_le (le_csSup ⟨_, hbd j u'⟩
      ⟨m, v, w, hm, hh v (min_le_left _ _), hh w (min_le_right _ _), rfl⟩)
  have hUt : ∀ᵐ ξ ∂(stdPi k), Tendsto (fun j => U j (z ξ)) atTop (𝓝 0) := by
    filter_upwards [hf.1.continuous] with ξ hξ
    rw [Metric.tendsto_atTop]
    intro ε hε
    let η := min (1/4 : ℝ) (ε/4)
    have hη : 0 < η := lt_min (by norm_num) (by positivity)
    obtain ⟨τ, hτ, hball⟩ := Metric.continuousAt_iff.1 hξ η hη
    obtain ⟨N, hN⟩ := eventually_atTop.1 (hrt.eventually_lt_const hτ)
    refine ⟨N, fun j hj => ?_⟩
    have hh (m : P) (v : Fin k → ℝ) (hm : ‖m-m₀‖ < r j) (hv : ‖v-z ξ‖ < r j) :
        |f m v - f m₀ (z ξ)| ≤ η := by
      have hdist : dist (m,v) (m₀,z ξ) < τ := by
        rw [dist_eq_norm, Prod.norm_def, max_lt_iff]
        exact ⟨hm.trans (hN j hj), hv.trans (hN j hj)⟩
      exact (hball hdist).le
    have hsup : U j (z ξ) ≤ 2 * η := by
      refine csSup_le (hne j (z ξ)) ?_
      rintro _ ⟨m, v, w, hm, hv, hw, rfl⟩
      have hdiff : |f m v - f m₀ w| ≤ 2 * η := by
        linarith [abs_sub_le (f m v) (f m₀ (z ξ)) (f m₀ w),
          hh m v hm hv, hh m₀ w (by simpa only [sub_self, norm_zero] using hr j) hw,
          abs_sub_comm (f m₀ w) (f m₀ (z ξ))]
      have hη1 : 2 * η ≤ 1 := by linarith [min_le_left (1/4 : ℝ) (ε/4)]
      exact (pow_le_pow_left₀ (abs_nonneg _) hdiff q).trans
        (pow_le_of_le_one (by positivity) hη1 hq)
    rw [Real.dist_eq, sub_zero, abs_of_nonneg (hU0 j (z ξ))]
    linarith [min_le_right (1/4 : ℝ) (ε/4)]
  have hzm := frozen_limit_aemeasurable hF
  have hint : Tendsto (fun j => ∫ ξ, U j (z ξ) ∂(stdPi k)) atTop (𝓝 0) := by
    have h := tendsto_integral_of_dominated_convergence (μ := stdPi k)
      (F := fun j ξ => U j (z ξ)) (f := fun _ => 0) (fun ξ => D * (1 + ‖z ξ‖)^(d*q))
      (fun j => ((hUm j).comp_aemeasurable hzm).aestronglyMeasurable)
      ((hMom (d*q)).const_mul D)
      (fun j => Eventually.of_forall fun ξ => by
        rw [Real.norm_eq_abs, abs_of_nonneg (hU0 j _)]
        exact hUB j _) hUt
    simpa using h
  intro ε hε
  obtain ⟨j, hj⟩ := (hint.eventually_lt_const (show 0 < ε/2 by positivity)).exists
  have hPB : PB (U j) := ⟨hUm j, D, d*q, by positivity, fun u => by
    rw [abs_of_nonneg (hU0 j u)]
    exact hUB j u⟩
  refine ⟨r j, hr j, rateIdeal_probRate.mono (fun n => ?_) (rateIdeal_probRate.add
    (hm (r j) (hr j)) (hF (U j) hPB (ε/2) (by positivity)))⟩
  refine (measure_mono (t := {ω | r j ≤ ‖m n ω - m₀‖} ∪ {ω | ε/2 ≤
    |(∑ i, U j (F n ω i)) / n - ∫ ξ, U j (z ξ) ∂(stdPi k)|}) ?_).trans (measure_union_le _ _)
  intro ω hω
  by_cases hnear : ‖m n ω - m₀‖ < r j
  · apply Or.inr
    have hdom : ε ≤ (∑ i, U j (F n ω i)) / n := by
      refine hω.trans (div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg n))
      refine (Finset.sum_le_sum fun i hi => le_csSup ⟨_, hbd j (F n ω i)⟩
        ⟨m n ω, G n ω i, F n ω i, hnear, (Finset.mem_filter.mp hi).2,
          by simpa only [sub_self, norm_zero] using hr j, rfl⟩).trans ?_
      exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _) fun i _ _ => hU0 j _
    exact (show ε/2 ≤ (∑ i, U j (F n ω i)) / n - ∫ ξ, U j (z ξ) ∂(stdPi k) by linarith).trans (le_abs_self _)
  · exact Or.inl (le_of_not_gt hnear)

lemma tight_of_cvI_prob {Y : ∀ n, Ω n → ℝ} {c : ℝ} (hY : CvI ProbRate μ Y c) :
    Tight μ Y := by
  intro ε hε
  refine ⟨c+1, ?_⟩
  filter_upwards [ENNReal.tendsto_nhds_zero.1 (hY 1 one_pos) ε hε] with n hn
  exact (measure_mono fun ω (hω : c+1 < Y n ω) =>
    show 1 ≤ |Y n ω - c| from (show 1 ≤ Y n ω - c by linarith).trans (le_abs_self _)).trans hn

private def selectedAvg (B : ∀ n, Ω n → Finset (Fin n))
    (X : ∀ n, Ω n → Fin n → ℝ) (n : ℕ) (ω : Ω n) : ℝ :=
  (∑ i ∈ B n ω, X n ω i) / n

private lemma selectedAvg_cvI_of_sq_tight {B : ∀ n, Ω n → Finset (Fin n)}
    {X : ∀ n, Ω n → Fin n → ℝ} (hn : ∀ n ω i, 0 ≤ X n ω i)
    (hB : CvI ProbRate μ (fun n ω => ((B n ω).card : ℝ) / n) 0)
    (hX : Tight μ (fun n ω => (∑ i, X n ω i ^ 2) / n)) :
    CvI ProbRate μ (selectedAvg B X) 0 := by
  intro ε hε
  refine ENNReal.tendsto_nhds_zero.2 fun η hη => ?_
  obtain ⟨C, hC⟩ := hX (η/2) (ENNReal.half_pos hη.ne')
  let t : ℝ := 2 * |C| / ε + 1
  have ht : 0 < t := by dsimp [t]; positivity
  have htC : C / t ≤ ε/2 := by
    rw [div_le_iff₀ ht]
    dsimp [t]
    have h := div_mul_cancel₀ (2 * |C|) hε.ne'
    nlinarith [le_abs_self C]
  have hfrac := hB (ε / (2*t)) (by positivity)
  filter_upwards [hC, ENNReal.tendsto_nhds_zero.1 hfrac _ (ENNReal.half_pos hη.ne')] with n hc hb
  refine (measure_mono (t := {ω | C < (∑ i, X n ω i ^ 2) / n} ∪
      {ω | ε / (2*t) ≤ |((B n ω).card : ℝ) / n - 0|}) ?_).trans
    ((measure_union_le _ _).trans ((add_le_add hc hb).trans (ENNReal.add_halves η).le))
  intro ω hω
  have hnonneg : 0 ≤ selectedAvg B X n ω :=
    div_nonneg (Finset.sum_nonneg fun i _ => hn n ω i) (Nat.cast_nonneg n)
  change ε ≤ |selectedAvg B X n ω - 0| at hω
  rw [sub_zero, abs_of_nonneg hnonneg] at hω
  by_cases hbad : C < (∑ i, X n ω i^2) / n
  · exact Or.inl hbad
  · apply Or.inr
    have he : selectedAvg B X n ω ≤ t * (((B n ω).card : ℝ) / n) +
        ((∑ i, X n ω i^2) / n) / t := by
      unfold selectedAvg
      calc
        _ ≤ (∑ i ∈ B n ω, (t + X n ω i^2 / t)) / n := by
          refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => ?_) (Nat.cast_nonneg n)
          have h : X n ω i - t ≤ X n ω i^2 / t :=
            (le_div_iff₀ ht).2 (by nlinarith [sq_nonneg (X n ω i-t)])
          linarith
        _ = t * (((B n ω).card : ℝ) / n) + ((∑ i ∈ B n ω, X n ω i^2) / n) / t := by
          rw [Finset.sum_add_distrib, ← Finset.sum_div, add_div, Finset.sum_const, nsmul_eq_mul]
          ring
        _ ≤ _ := add_le_add le_rfl
          (div_le_div_of_nonneg_right (div_le_div_of_nonneg_right
            (Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun i _ _ => sq_nonneg _)
            (Nat.cast_nonneg n)) ht.le)
    have hSq := (div_le_div_of_nonneg_right (le_of_not_gt hbad) ht.le).trans htC
    have hfrac' : ε/2 ≤ t * (((B n ω).card : ℝ) / n) := by linarith
    change ε / (2*t) ≤ |((B n ω).card : ℝ) / n - 0|
    rw [sub_zero]
    refine le_trans ?_ (le_abs_self _)
    apply (div_le_iff₀ (by positivity : 0 < 2*t)).2
    nlinarith

lemma pb_one_add_norm_pow (d : ℕ) : PB (fun u : Fin k → ℝ => (1 + ‖u‖)^d) :=
  ⟨((continuous_const.add continuous_norm).pow d).measurable, 1, d, zero_le_one, fun u => by
    rw [abs_of_nonneg (by positivity), one_mul]⟩

private lemma tight_maskedNorm_pow (hS : MaskedMomBdd μ S G) (d : ℕ) :
    Tight μ (fun n ω => (∑ i, maskedNorm S (G n ω i)^d) / n) := by
  classical
  cases Nat.eq_zero_or_pos d with
  | inl hd =>
    subst d
    refine (tight_const (μ := μ) 1).mono (Eventually.of_forall fun n ω => ?_)
    simpa only [pow_zero, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one] using
      (div_self_le_one (n : ℝ))
  | inr hd =>
    let X (j : Fin k) (n : ℕ) (ω : Ω n) := (∑ i, |if (j : ℕ) ∈ S then G n ω i j else 0|^d) / n
    have ht (j : Fin k) : Tight μ (X j) := by
      by_cases hj : (j : ℕ) ∈ S
      · simpa only [X, if_pos hj] using hS j hj d
      · simpa only [X, if_neg hj, abs_zero, zero_pow hd.ne', Finset.sum_const_zero, zero_div] using
          (tight_const (μ := μ) 0)
    refine (Tight.sum Finset.univ fun j _ => ht j).mono (Eventually.of_forall fun n ω => ?_)
    change _ ≤ ∑ j : Fin k, (∑ i : Fin n, |if (j : ℕ) ∈ S then G n ω i j else 0|^d) / (n : ℝ)
    rw [← Finset.sum_div, Finset.sum_comm]
    exact div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ =>
      Stab.norm_pow_le_sum _ hd.ne') (Nat.cast_nonneg _)

lemma tight_add_one_masked_pow (hS : MaskedMomBdd μ S G) (d : ℕ) :
    Tight μ (fun n ω => (∑ i, (1 + maskedNorm S (G n ω i))^d) / n) := by
  refine (((tight_const (μ := μ) 1).add (tight_maskedNorm_pow hS d)).const_mul
    (a := (2 : ℝ)^d) (by positivity)).mono (Eventually.of_forall fun n ω => ?_)
  calc
    _ ≤ (∑ i, 2^d * (1 + maskedNorm S (G n ω i)^d)) / n := by
      refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => ?_) (Nat.cast_nonneg n)
      have hm : 0 ≤ maskedNorm S (G n ω i) := norm_nonneg _
      simpa only [abs_of_nonneg hm] using Limits.one_add_pow_le (maskedNorm S (G n ω i)) hm d
    _ = 2^d * ((n : ℝ) / n + (∑ i, maskedNorm S (G n ω i)^d) / n) := by
      rw [← Finset.mul_sum, Finset.sum_add_distrib, mul_div_assoc, add_div]
      simp
    _ ≤ _ := mul_le_mul_of_nonneg_left (add_le_add (div_self_le_one _) le_rfl) (by positivity)

private lemma mixed_product_bound {β : ℝ} (hβ : 0 ≤ β)
    (hβ' : β < 2) (s : ℕ) : ∃ N : ℕ, ∀ A B : ℝ, 1 ≤ A → 1 ≤ B →
      A^s * Real.rpow B β ≤ A^N + B^2 := by
  let γ := 1 - β/2
  have hγ : 0 < γ := by dsimp [γ]; linarith
  obtain ⟨N, hN⟩ := exists_nat_gt ((s : ℝ) / γ)
  have hs : (s : ℝ) ≤ (N : ℝ) * γ := (div_le_iff₀ hγ).mp hN.le
  refine ⟨N, fun A B hA hB => ?_⟩
  let T := max (A^N) (B^2)
  have hTpos : 0 < T := by
    have h : 0 < B := by linarith
    exact (sq_pos_of_pos h).trans_le (le_max_right _ _)
  have hT := hTpos.le
  have h1 : A^s ≤ Real.rpow T γ := by
    calc
      _ = Real.rpow A s := (Real.rpow_natCast _ _).symm
      _ ≤ Real.rpow A ((N : ℝ)*γ) := Real.rpow_le_rpow_of_exponent_le hA hs
      _ = (A^(N : ℝ))^γ := Real.rpow_mul (by linarith) _ _
      _ = Real.rpow (A^N) γ := congrArg (fun x => Real.rpow x γ) (Real.rpow_natCast A N)
      _ ≤ _ := Real.rpow_le_rpow (by positivity : 0 ≤ A^N) (le_max_left _ _) hγ.le
  have h2 : Real.rpow B β ≤ Real.rpow T (β/2) := by
    calc
      _ = Real.rpow B ((2 : ℝ)*(β/2)) := congrArg (Real.rpow B) (by ring)
      _ = (B^(2 : ℝ))^(β/2) := Real.rpow_mul (by linarith) _ _
      _ = Real.rpow (B^2) (β/2) := congrArg (fun x => Real.rpow x (β/2)) (Real.rpow_two B)
      _ ≤ _ := Real.rpow_le_rpow (sq_nonneg _) (le_max_right _ _) (by positivity)
  calc
    _ ≤ Real.rpow T γ * Real.rpow T (β/2) :=
      mul_le_mul h1 h2 (Real.rpow_nonneg (by linarith) _) (Real.rpow_nonneg hT _)
    _ = T := by
      change T^γ * T^(β/2) = T
      rw [← Real.rpow_add hTpos, show γ + β/2 = 1 by dsimp [γ]; ring, Real.rpow_one]
    _ ≤ _ := max_le (le_add_of_nonneg_right (sq_nonneg _)) (le_add_of_nonneg_left (by positivity))

/-- Bound the bad rows, using three-factor Hölder on the strictly subcritical product term. -/
lemma bad_rows_mixed (hq : q = 1 ∨ q = 2) (hf : Admissible S q f m₀ z)
    (hF : FrozenReadout μ F z) (hm : ParamClose μ m m₀)
    (hGF : RowsClose μ G F) (hS : MaskedMomBdd μ S G) (r : ℝ) (hr : 0 < r) :
    CvI ProbRate μ (fun n ω =>
      (∑ i with r ≤ ‖G n ω i - F n ω i‖, readError q f m m₀ G F n ω i) / n) 0 := by
  classical
  let B (n : ℕ) (ω : Ω n) := Finset.univ.filter fun i => r ≤ ‖G n ω i - F n ω i‖
  have hB : CvI ProbRate μ (fun n ω => ((B n ω).card : ℝ) / n) 0 := by
    have hf := (CvI.const (μ := μ) rateIdeal_probRate (1 / r^2)).mul rateIdeal_probRate hGF
    rw [mul_zero] at hf
    refine CvI.zero_of_abs_le rateIdeal_probRate hf fun n ω => ?_
    rw [abs_of_nonneg (by positivity)]
    calc
      _ = (∑ i ∈ B n ω, (1 : ℝ)) / n := by simp
      _ ≤ (∑ i ∈ B n ω, ‖G n ω i - F n ω i‖^2 / r^2) / n := by
        refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun i hi => ?_) (Nat.cast_nonneg n)
        have h := (Finset.mem_filter.mp hi).2
        exact (le_div_iff₀ (sq_pos_of_pos hr)).2
          (by simpa using pow_le_pow_left₀ hr.le h 2)
      _ = (1 / r^2) * ((∑ i ∈ B n ω, ‖G n ω i - F n ω i‖^2) / n) := by
        rw [← Finset.sum_div]
        ring
      _ ≤ _ := mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_right
        (Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun i _ _ => sq_nonneg _)
        (Nat.cast_nonneg n)) (by positivity)
  let A (n : ℕ) (ω : Ω n) (i : Fin n) := 1 + maskedNorm S (G n ω i)
  let D (n : ℕ) (ω : Ω n) (i : Fin n) := 1 + maskedNorm Sᶜ (G n ω i)
  let V (n : ℕ) (ω : Ω n) (i : Fin n) := 1 + ‖F n ω i‖
  have hA (d : ℕ) : CvI ProbRate μ (selectedAvg B (fun n ω i => A n ω i^d)) 0 := by
    refine selectedAvg_cvI_of_sq_tight (fun _ _ _ => pow_nonneg (add_nonneg zero_le_one (norm_nonneg _)) _) hB ?_
    simpa only [← pow_mul, A] using tight_add_one_masked_pow hS (d*2)
  have hV (d : ℕ) : CvI ProbRate μ (selectedAvg B (fun n ω i => V n ω i^d)) 0 := by
    refine selectedAvg_cvI_of_sq_tight (fun _ _ _ => by unfold V; positivity) hB ?_
    simpa only [← pow_mul, V] using tight_of_cvI_prob
      (hF _ (pb_one_add_norm_pow (d*2)))
  have hD : CvI ProbRate μ (selectedAvg B (fun n ω i => D n ω i^2)) 0 := by
    have h2 := CvI.const (μ := μ) rateIdeal_probRate 2
    have hsum := (h2.mul rateIdeal_probRate (hV 2)).add rateIdeal_probRate
      (h2.mul rateIdeal_probRate hGF)
    simp only [mul_zero, add_zero] at hsum
    refine CvI.zero_of_abs_le rateIdeal_probRate hsum fun n ω => ?_
    rw [abs_of_nonneg (by unfold selectedAvg; positivity)]
    have hi (i : Fin n) : D n ω i^2 ≤ 2 * (V n ω i)^2 + 2 * ‖G n ω i - F n ω i‖^2 := by
      have hmask : maskedNorm Sᶜ (G n ω i) ≤ ‖G n ω i‖ := by
        refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun j => ?_
        split_ifs
        · exact norm_le_pi_norm _ _
        · simp
      have htri := norm_add_le (G n ω i - F n ω i) (F n ω i)
      rw [sub_add_cancel] at htri
      have hbound : D n ω i ≤ V n ω i + ‖G n ω i - F n ω i‖ := by
        dsimp [D, V]
        linarith
      exact (pow_le_pow_left₀ (show 0 ≤ D n ω i from add_nonneg zero_le_one (norm_nonneg _)) hbound 2).trans
        (by nlinarith [sq_nonneg (V n ω i - ‖G n ω i - F n ω i‖)])
    unfold selectedAvg
    calc
      _ ≤ (∑ i ∈ B n ω, (2 * (V n ω i)^2 + 2 * ‖G n ω i - F n ω i‖^2)) / (n : ℝ) :=
        div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => hi i) (Nat.cast_nonneg _)
      _ = 2 * ((∑ i ∈ B n ω, V n ω i^2) / n) + 2 * ((∑ i ∈ B n ω, ‖G n ω i - F n ω i‖^2) / n) := by
        rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, add_div, mul_div_assoc, mul_div_assoc]
      _ ≤ _ := add_le_add le_rfl (mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_right
        (Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun i _ _ => sq_nonneg _)
        (Nat.cast_nonneg n)) (by norm_num))
  obtain ⟨δ, hδ, C, α, u, v, hC, hα, hα', hg⟩ := hf.2
  obtain ⟨δ₀, hδ₀, C₀, d₀, hC₀, hbase⟩ := hf.1.growth
  have hqpos : (0 : ℝ) < q := by rcases hq with rfl | rfl <;> norm_num
  have hβ : α * (q : ℝ) < 2 := (lt_div_iff₀ hqpos).mp hα'
  obtain ⟨N, hN⟩ := mixed_product_bound (mul_nonneg hα hqpos.le) hβ (v*q)
  let C' := (max C C₀)^q * 4
  have hrow (n : ℕ) (ω : Ω n) (i : Fin n) (hm' : ‖m n ω - m₀‖ ≤ δ) :
      readError q f m m₀ G F n ω i ≤ C' *
        (A n ω i^(u*q) + A n ω i^N + D n ω i^2 + D n ω i^2 + V n ω i^(d₀*q)) := by
    let a := A n ω i
    let b := D n ω i
    let c := V n ω i
    have ha : 1 ≤ a := le_add_of_nonneg_right (norm_nonneg _)
    have hb : 1 ≤ b := le_add_of_nonneg_right (norm_nonneg _)
    have hc : 1 ≤ c := le_add_of_nonneg_right (norm_nonneg _)
    have h₁ := hg (m n ω) (G n ω i) hm'
    have h₂ := hbase m₀ (F n ω i) (by simpa only [sub_self, norm_zero] using hδ₀.le)
    let x := a^u
    let y := a^v * Real.rpow b α
    let z := Real.rpow b (2/(q : ℝ))
    let w := c^d₀
    have hx : 0 ≤ x := by dsimp [x]; positivity
    have hy : 0 ≤ y := mul_nonneg (by positivity) (Real.rpow_nonneg (by linarith) _)
    have hz : 0 ≤ z := Real.rpow_nonneg (by linarith) _
    have hw : 0 ≤ w := by dsimp [w]; positivity
    have htotal : |f (m n ω) (G n ω i) - f m₀ (F n ω i)| ≤ max C C₀ * (x+y+z+w) := by
      calc
        _ ≤ |f (m n ω) (G n ω i)| + |f m₀ (F n ω i)| := abs_sub _ _
        _ ≤ max C C₀ * (x+y+z) + max C C₀ * w :=
          add_le_add (h₁.trans (mul_le_mul_of_nonneg_right (le_max_left _ _) (by positivity : 0 ≤ x+y+z)))
            (h₂.trans (mul_le_mul_of_nonneg_right (le_max_right _ _) hw))
        _ = _ := by ring
    have hfour : (x+y+z+w)^q ≤ 4 * (x^q+y^q+z^q+w^q) := by
      rcases hq with rfl | rfl
      · simp only [pow_one]
        linarith
      · nlinarith [sq_nonneg (x-y), sq_nonneg (x-z), sq_nonneg (x-w),
          sq_nonneg (y-z), sq_nonneg (y-w), sq_nonneg (z-w)]
    have hpow (e : ℝ) : (b^e)^q = b^(e*(q : ℝ)) :=
      (Real.rpow_natCast _ _).symm.trans (Real.rpow_mul (by linarith) _ _).symm
    have hyq : y^q ≤ a^N + b^2 := by
      dsimp [y]
      rw [mul_pow, ← pow_mul, hpow]
      exact hN _ _ ha hb
    have hzq : z^q = b^2 := by
      dsimp [z]
      rw [hpow, div_mul_cancel₀ _ hqpos.ne']
      exact Real.rpow_natCast _ _
    have hfinal : x^q+y^q+z^q+w^q ≤ a^(u*q)+a^N+b^2+b^2+c^(d₀*q) := by
      rw [hzq]
      dsimp only [x, w]
      rw [← pow_mul, ← pow_mul]
      linarith
    have hCmax : 0 ≤ (max C C₀)^q := pow_nonneg (hC.trans (le_max_left _ _)) q
    calc
      _ ≤ (max C C₀ * (x+y+z+w))^q := pow_le_pow_left₀ (abs_nonneg _) htotal q
      _ = (max C C₀)^q * (x+y+z+w)^q := mul_pow _ _ _
      _ ≤ (max C C₀)^q * (4 * (x^q+y^q+z^q+w^q)) :=
        mul_le_mul_of_nonneg_left hfour hCmax
      _ ≤ _ := by
        dsimp only [C', a, b, c] at *
        rw [mul_assoc]
        exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hfinal (by norm_num)) hCmax
  have H := ((((hA (u*q)).add rateIdeal_probRate (hA N)).add rateIdeal_probRate hD).add
    rateIdeal_probRate hD).add rateIdeal_probRate (hV (d₀*q))
  simp only [add_zero] at H
  have H' := (CvI.const (μ := μ) rateIdeal_probRate C').mul rateIdeal_probRate H
  rw [mul_zero] at H'
  refine CvI.of_dom rateIdeal_probRate (hm δ hδ) H' fun n ω hnear => ?_
  have hnear' : ‖m n ω - m₀‖ ≤ δ := (lt_of_not_ge hnear).le
  rw [abs_of_nonneg (by unfold readError; positivity)]
  calc
    _ ≤ (∑ i ∈ B n ω, C' *
        (A n ω i^(u*q) + A n ω i^N + D n ω i^2 + D n ω i^2 + V n ω i^(d₀*q))) / n :=
      div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => hrow n ω i hnear') (Nat.cast_nonneg _)
    _ = _ := by
      unfold selectedAvg
      rw [← Finset.mul_sum, mul_div_assoc]
      simp only [Finset.sum_add_distrib, add_div]

lemma combine_row_split
    (hg : ∀ ε > 0, ∃ r > 0, ProbRate (fun n => μ n {ω | ε ≤
      (∑ i with ‖G n ω i - F n ω i‖ < r, readError q f m m₀ G F n ω i) / n}))
    (hb : ∀ r > 0, CvI ProbRate μ (fun n ω =>
      (∑ i with r ≤ ‖G n ω i - F n ω i‖, readError q f m m₀ G F n ω i) / n) 0) :
    CvI ProbRate μ (fun n ω => (∑ i, readError q f m m₀ G F n ω i) / n) 0 := by
  intro ε hε
  have hε' : 0 < ε / 2 := by positivity
  obtain ⟨r, hr, hR⟩ := hg _ hε'
  let A (n : ℕ) (ω : Ω n) := (∑ i with ‖G n ω i - F n ω i‖ < r, readError q f m m₀ G F n ω i) / n
  let B (n : ℕ) (ω : Ω n) := (∑ i with r ≤ ‖G n ω i - F n ω i‖, readError q f m m₀ G F n ω i) / n
  have hB (n : ℕ) (ω : Ω n) : 0 ≤ B n ω := by unfold B readError; positivity
  have hTail : ProbRate (fun n => μ n {ω | ε/2 ≤ B n ω}) := by
    have hh := hb r hr _ hε'
    change ProbRate (fun n => μ n {ω | ε/2 ≤ |B n ω - 0|}) at hh
    simpa only [sub_zero, abs_of_nonneg (hB _ _)] using hh
  refine rateIdeal_probRate.mono (fun n =>
    (measure_mono (t := {ω | ε/2 ≤ A n ω} ∪ {ω | ε/2 ≤ B n ω}) ?_).trans (measure_union_le _ _))
    (rateIdeal_probRate.add hR hTail)
  intro ω hd
  have hsum : (∑ i, readError q f m m₀ G F n ω i) / n = A n ω + B n ω := by
    unfold A B
    rw [← add_div]
    simp only [← not_lt]
    rw [Finset.sum_filter_add_sum_filter_not]
  have hpos : 0 ≤ (∑ i, readError q f m m₀ G F n ω i) / n := by unfold readError; positivity
  change ε ≤ |(∑ i, readError q f m m₀ G F n ω i) / n - 0| at hd
  rw [sub_zero, abs_of_nonneg hpos, hsum] at hd
  by_cases h : ε/2 ≤ A n ω
  · exact Or.inl h
  · exact Or.inr (by linarith [lt_of_not_ge h] : ε/2 ≤ B n ω)

/-- Mixed-growth split, abstracted over the parameter (moments, or moments × external parameter). -/
theorem goodBad_split_mixed (hq : q = 1 ∨ q = 2) (hf : Admissible S q f m₀ z)
    (hF : FrozenReadout μ F z) (hMom : ∀ s : ℕ, Integrable (fun ξ => (1 + ‖z ξ‖)^s) (stdPi k))
    (hm : ParamClose μ m m₀) (hGF : RowsClose μ G F) (hS : MaskedMomBdd μ S G) :
    CvI ProbRate μ (fun n ω => (∑ i, readError q f m m₀ G F n ω i) / n) 0 :=
  combine_row_split (good_rows_mixed hf hF hMom hm) (bad_rows_mixed hq hf hF hm hGF hS)

lemma admissible_average_cvI (hf : Admissible S 1 f m₀ z)
    (hF : FrozenReadout μ F z) (hMom : ∀ s : ℕ, Integrable (fun ξ => (1 + ‖z ξ‖)^s) (stdPi k))
    (hm : ParamClose μ m m₀) (hGF : RowsClose μ G F) (hS : MaskedMomBdd μ S G) :
    CvI ProbRate μ (fun n ω => (∑ i, f (m n ω) (G n ω i)) / n)
      (∫ ξ, f m₀ (z ξ) ∂(stdPi k)) := by
  have hp : PB (f m₀) := by
    obtain ⟨δ, hδ, C, d, hC, hb⟩ := hf.1.growth
    exact ⟨hf.1.measurable.comp (measurable_const.prodMk measurable_id), C, d, hC,
      fun u => hb m₀ u (by simpa only [sub_self, norm_zero] using hδ.le)⟩
  have herr := goodBad_split_mixed (Or.inl rfl) hf hF hMom hm hGF hS
  have hd : CvI ProbRate μ
      (fun n ω => (∑ i, f (m n ω) (G n ω i)) / n - (∑ i, f m₀ (F n ω i)) / n) 0 := by
    refine CvI.zero_of_abs_le rateIdeal_probRate herr fun n ω => ?_
    have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
    rw [← sub_div, abs_div, abs_of_nonneg hn, ← Finset.sum_sub_distrib]
    simp only [readError, pow_one]
    exact div_le_div_of_nonneg_right (Finset.abs_sum_le_sum_abs _ _) hn
  have ha := hd.add rateIdeal_probRate (hF _ hp)
  rw [zero_add] at ha
  exact ha.congr fun n ω => sub_add_cancel _ _

end Split

#print axioms goodBad_split_mixed

end TensorEngine.Programs.GenX.ParamControlled
