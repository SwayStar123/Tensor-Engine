/- Random functions over iid rows: `cvP_sup_randFun` (equicontinuous random functions converge in the weighted sup
   norm). -/
import TensorEngine.Proofs.Programs.Plumbing
import TensorEngine.Proofs.Programs.Tight

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs (Tight CvP stdPi)

/-! ### Random functions -/

section RandFun

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}

/-- `sup_t |F n t - Fl t| / (1 + |t|) → 0` in probability (as `ε (1 + |t|) < |F n t - Fl t|` for some `t`). -/
def SupCvP (μ : ∀ n, Measure (Ω n)) (F : ∀ n, Ω n → ℝ → ℝ) (Fl : ℝ → ℝ) : Prop :=
  ∀ ε > 0, Tendsto (fun n => μ n {ω | ∃ t, ε * (1 + |t|) < |F n ω t - Fl t|}) atTop (𝓝 0)

/-- Linear random functions `a n ω * t` (the SGD case) converge in the weighted sup norm with their slope. -/
lemma supCvP_linear {a : ∀ n, Ω n → ℝ} {a₀ : ℝ} (h : CvP μ a a₀) :
    SupCvP μ (fun n ω t => a n ω * t) fun t => a₀ * t := by
  intro ε hε
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds (h ε hε)
    (Eventually.of_forall fun n => zero_le) (Eventually.of_forall fun n => measure_mono fun ω hω => ?_)
  obtain ⟨t, ht⟩ := hω
  have h1 : |a n ω * t - a₀ * t| = |a n ω - a₀| * |t| := by
    rw [← sub_mul, abs_mul]
  rw [h1] at ht
  show ε ≤ |a n ω - a₀|
  by_contra hc
  push Not at hc
  have := mul_le_mul_of_nonneg_right hc.le (add_nonneg zero_le_one (abs_nonneg t))
  nlinarith [abs_nonneg t, abs_nonneg (a n ω - a₀)]

private lemma exists_mem_compl {Ω' : Type*} [MeasurableSpace Ω'] (ν : Measure Ω') [IsProbabilityMeasure ν]
    {S T U : Set Ω'} (h : ν S + ν T + ν U < 1) : ∃ ω, ω ∉ S ∧ ω ∉ T ∧ ω ∉ U := by
  by_contra hc
  push Not at hc
  have hcov : (Set.univ : Set Ω') ⊆ S ∪ T ∪ U := fun ω _ => by
    by_contra h'
    simp only [Set.mem_union, not_or] at h'
    exact h'.2 (hc ω h'.1.1 h'.1.2)
  have h1 : ν Set.univ ≤ ν S + ν T + ν U :=
    (measure_mono hcov).trans ((measure_union_le _ _).trans (add_le_add (measure_union_le _ _) le_rfl))
  rw [measure_univ] at h1
  exact absurd (h1.trans_lt h) (lt_irrefl _)

private lemma three_eighths : ENNReal.ofReal (1 / 8) + ENNReal.ofReal (1 / 8) + ENNReal.ofReal (1 / 8) < 1 := by
  rw [← ENNReal.ofReal_add (by norm_num) (by norm_num), ← ENNReal.ofReal_add (by norm_num) (by norm_num)]
  exact ENNReal.ofReal_lt_one.2 (by norm_num)

/-- The in-probability limit of equi-Lipschitz functions is Lipschitz. -/
private lemma lip_limit [∀ n, IsProbabilityMeasure (μ n)] {F : ∀ n, Ω n → ℝ → ℝ} {Fl : ℝ → ℝ}
    {L : ∀ n, Ω n → ℝ} (hF : ∀ t, CvP μ (fun n ω => F n ω t) (Fl t)) (hL : Tight μ L)
    (hlip : ∀ n ω s t, |F n ω s - F n ω t| ≤ L n ω * |s - t|) : ∃ M, ∀ s t, |Fl s - Fl t| ≤ M * |s - t| := by
  have hδ : (0 : ENNReal) < ENNReal.ofReal (1 / 8) := by simp
  obtain ⟨B, hB⟩ := hL _ hδ
  refine ⟨|B|, fun s t => ?_⟩
  refine le_of_forall_pos_lt_add fun η hη => ?_
  have hs := ENNReal.tendsto_nhds_zero.1 (hF s (η / 2) (half_pos hη)) _ hδ
  have ht := ENNReal.tendsto_nhds_zero.1 (hF t (η / 2) (half_pos hη)) _ hδ
  obtain ⟨n, h1, h2, h3⟩ := (hs.and (ht.and hB)).exists
  obtain ⟨ω, hω1, hω2, hω3⟩ := exists_mem_compl (μ n) (S := {ω | η / 2 ≤ |F n ω s - Fl s|})
    (T := {ω | η / 2 ≤ |F n ω t - Fl t|}) (U := {ω | B < L n ω})
    (lt_of_le_of_lt (add_le_add (add_le_add h1 h2) h3) three_eighths)
  simp only [Set.mem_ofPred_eq, not_le, not_lt] at hω1 hω2 hω3
  have h4 : |F n ω s - F n ω t| ≤ |B| * |s - t| :=
    (hlip n ω s t).trans (mul_le_mul_of_nonneg_right (hω3.trans (le_abs_self B)) (abs_nonneg _))
  have h5 : Fl s - Fl t = (Fl s - F n ω s) + (F n ω s - F n ω t) + (F n ω t - Fl t) := by ring
  have h6 := abs_add_three (Fl s - F n ω s) (F n ω s - F n ω t) (F n ω t - Fl t)
  rw [← h5] at h6
  linarith [abs_sub_comm (Fl s) (F n ω s)]

/-- The in-probability limit of uniformly bounded functions is bounded. -/
private lemma bdd_limit [∀ n, IsProbabilityMeasure (μ n)] {F : ∀ n, Ω n → ℝ → ℝ} {Fl : ℝ → ℝ}
    {C : ∀ n, Ω n → ℝ} (hF : ∀ t, CvP μ (fun n ω => F n ω t) (Fl t)) (hC : Tight μ C)
    (hbd : ∀ n ω t, |F n ω t| ≤ C n ω) : ∃ M, ∀ t, |Fl t| ≤ M := by
  have hδ : (0 : ENNReal) < ENNReal.ofReal (1 / 8) := by simp
  obtain ⟨B, hB⟩ := hC _ hδ
  refine ⟨|B|, fun t => ?_⟩
  refine le_of_forall_pos_lt_add fun η hη => ?_
  have ht := ENNReal.tendsto_nhds_zero.1 (hF t η hη) _ hδ
  obtain ⟨n, h1, h2⟩ := (ht.and hB).exists
  obtain ⟨ω, hω1, -, hω3⟩ := exists_mem_compl (μ n) (S := {ω | η ≤ |F n ω t - Fl t|})
    (T := {ω | η ≤ |F n ω t - Fl t|}) (U := {ω | B < C n ω})
    (lt_of_le_of_lt (add_le_add (add_le_add h1 h1) h2) three_eighths)
  simp only [Set.mem_ofPred_eq, not_le, not_lt] at hω1 hω3
  have h4 := abs_sub_abs_le_abs_sub (Fl t) (F n ω t)
  rw [abs_sub_comm] at h4
  linarith [hbd n ω t, le_abs_self B]

/-- Equi-Lipschitz, uniformly bounded random functions converging pointwise in probability converge in the weighted
    sup norm (`M max(0, t - n)` shows both bounds are needed). -/
theorem cvP_sup_randFun [∀ n, IsProbabilityMeasure (μ n)] {F : ∀ n, Ω n → ℝ → ℝ} {Fl : ℝ → ℝ}
    (hF : ∀ t, CvP μ (fun n ω => F n ω t) (Fl t)) {L C : ∀ n, Ω n → ℝ} (hL : Tight μ L) (hC : Tight μ C)
    (hlip : ∀ n ω s t, |F n ω s - F n ω t| ≤ L n ω * |s - t|) (hbd : ∀ n ω t, |F n ω t| ≤ C n ω) :
    SupCvP μ F Fl := by
  obtain ⟨Lf, hLf⟩ := lip_limit hF hL hlip
  obtain ⟨Cf, hCf⟩ := bdd_limit hF hC hbd
  intro ε hε
  refine ENNReal.tendsto_nhds_zero.2 fun δ hδ => ?_
  have hδ2 : 0 < δ / 2 := ENNReal.half_pos hδ.ne'
  obtain ⟨B, hB⟩ := hL _ (ENNReal.half_pos hδ2.ne')
  obtain ⟨D, hD⟩ := hC _ (ENNReal.half_pos hδ2.ne')
  set M : ℝ := |B| + |Lf| with hM
  set h : ℝ := ε / (2 * (M + 1)) with hh
  set T : ℝ := (|D| + |Cf|) / ε with hT
  set N : ℕ := ⌈T / h⌉₊ + 1 with hN
  have hM0 : 0 ≤ M := by positivity
  have hh0 : 0 < h := by positivity
  have hMh : M * h ≤ ε / 2 := by
    have : (M + 1) * h = ε / 2 := by
      rw [hh]
      field_simp
    nlinarith
  have hgrid : ∀ᶠ n in atTop, ∑ k ∈ Finset.Icc (-(N : ℤ)) N,
      μ n {ω | ε / 2 ≤ |F n ω (k * h) - Fl (k * h)|} ≤ δ / 2 := by
    have := tendsto_finsetSum (Finset.Icc (-(N : ℤ)) N) fun k _ => hF (k * h) (ε / 2) (half_pos hε)
    exact ENNReal.tendsto_nhds_zero.1 (by simpa using this) _ hδ2
  filter_upwards [hB, hD, hgrid] with n h1 h2 h3
  have hsub : {ω | ∃ t, ε * (1 + |t|) < |F n ω t - Fl t|} ⊆
      ({ω | B < L n ω} ∪ {ω | D < C n ω}) ∪
        ⋃ k ∈ Finset.Icc (-(N : ℤ)) N, {ω | ε / 2 ≤ |F n ω (k * h) - Fl (k * h)|} := by
    intro ω hω
    by_contra hc
    simp only [Set.mem_union, Set.mem_iUnion, not_or, not_lt, not_le, Set.mem_ofPred_eq, exists_prop, not_exists,
      not_and, Finset.mem_Icc] at hc
    obtain ⟨⟨hL', hC'⟩, hk⟩ := hc
    obtain ⟨t, ht⟩ := hω
    by_cases htT : T ≤ |t|
    · have h1 : |F n ω t - Fl t| ≤ |D| + |Cf| :=
        (abs_sub _ _).trans (add_le_add ((hbd n ω t).trans (hC'.trans (le_abs_self D)))
          ((hCf t).trans (le_abs_self Cf)))
      have h2 : |D| + |Cf| = ε * T := by
        rw [hT]
        field_simp
      nlinarith [abs_nonneg t]
    · push Not at htT
      have hq : |t / h| ≤ ⌈T / h⌉₊ := by
        rw [abs_div, abs_of_pos hh0]
        exact (div_le_div_of_nonneg_right htT.le hh0.le).trans (Nat.le_ceil _)
      obtain ⟨hq1, hq2⟩ := abs_le.1 hq
      have hk1 := Int.floor_le (t / h)
      have hk2 := Int.lt_floor_add_one (t / h)
      have hlo : -(N : ℤ) ≤ ⌊t / h⌋ := by
        have : (-(N : ℝ)) ≤ ⌊t / h⌋ := by
          rw [hN]
          push_cast
          linarith
        exact_mod_cast this
      have hhi : ⌊t / h⌋ ≤ (N : ℤ) := by
        have : (⌊t / h⌋ : ℝ) ≤ N := by
          rw [hN]
          push_cast
          linarith
        exact_mod_cast this
      have hmem := hk ⌊t / h⌋ ⟨hlo, hhi⟩
      have hdist : |t - ⌊t / h⌋ * h| ≤ h := by
        rw [abs_le]
        constructor
        · nlinarith [(le_div_iff₀ hh0).1 hk1]
        · nlinarith [(div_lt_iff₀ hh0).1 hk2]
      have hFl : |F n ω t - F n ω (⌊t / h⌋ * h)| ≤ |B| * |t - ⌊t / h⌋ * h| :=
        (hlip n ω _ _).trans (mul_le_mul_of_nonneg_right (hL'.trans (le_abs_self B)) (abs_nonneg _))
      have hLl : |Fl t - Fl (⌊t / h⌋ * h)| ≤ |Lf| * |t - ⌊t / h⌋ * h| :=
        (hLf _ _).trans (mul_le_mul_of_nonneg_right (le_abs_self Lf) (abs_nonneg _))
      have h5 : F n ω t - Fl t = (F n ω t - F n ω (⌊t / h⌋ * h)) + (F n ω (⌊t / h⌋ * h) - Fl (⌊t / h⌋ * h))
          - (Fl t - Fl (⌊t / h⌋ * h)) := by ring
      have h6 := abs_sub (((F n ω t - F n ω (⌊t / h⌋ * h)) + (F n ω (⌊t / h⌋ * h) - Fl (⌊t / h⌋ * h))))
        (Fl t - Fl (⌊t / h⌋ * h))
      have h7 := abs_add_le (F n ω t - F n ω (⌊t / h⌋ * h)) (F n ω (⌊t / h⌋ * h) - Fl (⌊t / h⌋ * h))
      rw [← h5] at h6
      have h8 : M * |t - ⌊t / h⌋ * h| ≤ M * h := mul_le_mul_of_nonneg_left hdist hM0
      nlinarith [abs_nonneg t, abs_nonneg (t - ⌊t / h⌋ * h)]
  calc μ n _ ≤ _ := measure_mono hsub
    _ ≤ (μ n {ω | B < L n ω} + μ n {ω | D < C n ω}) +
        ∑ k ∈ Finset.Icc (-(N : ℤ)) N, μ n {ω | ε / 2 ≤ |F n ω (k * h) - Fl (k * h)|} :=
      (measure_union_le _ _).trans (add_le_add (measure_union_le _ _) (measure_biUnion_finset_le _ _))
    _ ≤ (δ / 2 / 2 + δ / 2 / 2) + δ / 2 := add_le_add (add_le_add h1 h2) h3
    _ = δ := by rw [ENNReal.add_halves, ENNReal.add_halves]

end RandFun

end TensorEngine.Soundness
