/- Laws of large numbers over iid rows with random parameters and random functions: `lln_paramProdN` (the past
   times q-dimensional Gaussian rows), `cvP_sup_randFun` (equicontinuous random functions converge in the weighted
   sup norm) and the substitution of a random function by its limit inside a row average. -/
import TensorEngine.Soundness.Rates

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs (Tight CvP stdPi)
open Programs.Training (lln_memLp)

/-! ### Rows of dimension q on a product space -/

section Prod

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] (μ : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (μ n)]
  {q : ℕ}

omit [∀ n, IsProbabilityMeasure (μ n)] in
private lemma cvP_past {X : ∀ n, Ω n → ℝ} {c : ℝ} (h : CvP μ X c) :
    CvP (fun n => (μ n).prod (Limits.weightLaw n q)) (fun n p => X n p.1) c :=
  h.transport (fun _ => measurable_fst) fun n => by
    rw [Measure.map_fst_prod, measure_univ, one_smul]

private lemma cvP_rows {X : ∀ n, (Fin n → Fin q → ℝ) → ℝ} {c : ℝ}
    (h : CvP (fun n => Limits.weightLaw n q) X c) :
    CvP (fun n => (μ n).prod (Limits.weightLaw n q)) (fun n p => X n p.2) c :=
  h.transport (fun _ => measurable_snd) fun n => by
    rw [Measure.map_snd_prod, measure_univ, one_smul]

/-- `lln_paramN` on the past times fresh rows, the random parameters depending on both. -/
theorem lln_paramProdN_joint {r : ℕ} (Ψ : (Fin r → ℝ) → (Fin q → ℝ) → ℝ) (θs : Fin r → ℝ) (K : (Fin q → ℝ) → ℝ)
    (hΨ : MemLp (Ψ θs) 2 (stdPi q)) (hK : MemLp K 2 (stdPi q))
    (hlip : ∀ θ x, ‖θ - θs‖ ≤ 1 → |Ψ θ x - Ψ θs x| ≤ ‖θ - θs‖ * K x)
    {θ : ∀ n, Ω n × (Fin n → Fin q → ℝ) → Fin r → ℝ}
    (hθ : ∀ c, CvP (fun n => (μ n).prod (Limits.weightLaw n q)) (fun n p => θ n p c) (θs c)) :
    CvP (fun n => (μ n).prod (Limits.weightLaw n q)) (fun n p => (∑ i, Ψ (θ n p) (p.2 i)) / n)
      (∫ x, Ψ θs x ∂(stdPi q)) :=
  lln_param_of_cvP (μ := fun n => (μ n).prod (Limits.weightLaw n q)) Ψ θs K hlip (fun _ p i => p.2 i)
    (a := ∫ x, Ψ θs x ∂(stdPi q)) (b := ∫ x, K x ∂(stdPi q))
    (cvP_rows μ (X := fun n E => (∑ i, Ψ θs (E i)) / n) (lln_memLp hΨ))
    (cvP_rows μ (X := fun n E => (∑ i, K (E i)) / n) (lln_memLp hK)) hθ

/-- `lln_paramProd` with q-dimensional iid Gaussian rows: parameters `θ n ω` of the past `ω ~ μ n`. -/
theorem lln_paramProdN {r : ℕ} (Ψ : (Fin r → ℝ) → (Fin q → ℝ) → ℝ) (θs : Fin r → ℝ) (K : (Fin q → ℝ) → ℝ)
    (hΨ : MemLp (Ψ θs) 2 (stdPi q)) (hK : MemLp K 2 (stdPi q))
    (hlip : ∀ θ x, ‖θ - θs‖ ≤ 1 → |Ψ θ x - Ψ θs x| ≤ ‖θ - θs‖ * K x)
    {θ : ∀ n, Ω n → Fin r → ℝ} (hθ : ∀ c, CvP μ (fun n ω => θ n ω c) (θs c)) :
    CvP (fun n => (μ n).prod (Limits.weightLaw n q)) (fun n p => (∑ i, Ψ (θ n p.1) (p.2 i)) / n)
      (∫ x, Ψ θs x ∂(stdPi q)) :=
  lln_paramProdN_joint μ Ψ θs K hΨ hK hlip (θ := fun n p => θ n p.1) fun c => cvP_past μ (hθ c)

end Prod

/-! ### Random functions -/

section RandFun

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}

/-- `sup_t |F n t - Fl t| / (1 + |t|) → 0` in probability (as `ε (1 + |t|) < |F n t - Fl t|` for some `t`). -/
def SupCvP (μ : ∀ n, Measure (Ω n)) (F : ∀ n, Ω n → ℝ → ℝ) (Fl : ℝ → ℝ) : Prop :=
  ∀ ε > 0, Tendsto (fun n => μ n {ω | ∃ t, ε * (1 + |t|) < |F n ω t - Fl t|}) atTop (𝓝 0)

lemma SupCvP.cvP_iSup {F : ∀ n, Ω n → ℝ → ℝ} {Fl : ℝ → ℝ} (h : SupCvP μ F Fl) :
    CvP μ (fun n ω => ⨆ t, |F n ω t - Fl t| / (1 + |t|)) 0 := by
  intro ε hε
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds (h (ε / 2) (half_pos hε))
    (Eventually.of_forall fun n => zero_le) (Eventually.of_forall fun n => measure_mono fun ω hω => ?_)
  have hω' : ε ≤ ⨆ t, |F n ω t - Fl t| / (1 + |t|) := by
    have h : ε ≤ |(⨆ t, |F n ω t - Fl t| / (1 + |t|)) - 0| := hω
    rwa [sub_zero, abs_of_nonneg (Real.iSup_nonneg fun t => by positivity)] at h
  obtain ⟨t, ht⟩ := exists_lt_of_lt_ciSup (lt_of_lt_of_le (half_lt_self hε) hω')
  refine ⟨t, ?_⟩
  rwa [lt_div_iff₀ (by positivity)] at ht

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

/-- Equi-Lipschitz, uniformly bounded random functions converging pointwise in probability converge in the
    weighted sup norm. Both bounds are needed: `M max(0, t - n)` is equi-Lipschitz and tends to 0 pointwise but not
    in the weighted sup norm. -/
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
        (abs_sub _ _).trans (add_le_add ((hbd n ω t).trans (hC'.trans (le_abs_self D))) ((hCf t).trans (le_abs_self Cf)))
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

/-- Coordinatewise convergence in probability gives the sup norm (as `tendsto_norm_of_cvP` in `Rates`). -/
private lemma tendsto_norm_of_cvP' {r : ℕ} {θs : Fin r → ℝ} {θ : ∀ n, Ω n → Fin r → ℝ}
    (hθ : ∀ a, CvP μ (fun n ω => θ n ω a) (θs a)) {δ : ℝ} (hδ : 0 < δ) :
    Tendsto (fun n => μ n {ω | δ ≤ ‖θ n ω - θs‖}) atTop (𝓝 0) := by
  have hsum : Tendsto (fun n => ∑ a, μ n {ω | δ ≤ |θ n ω a - θs a|}) atTop (𝓝 0) := by
    simpa using tendsto_finsetSum Finset.univ fun a _ => hθ a δ hδ
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hsum
    (Eventually.of_forall fun n => zero_le) (Eventually.of_forall fun n => ?_)
  refine le_trans (measure_mono fun ω hω => ?_) (measure_iUnion_fintype_le _ _)
  simp only [Set.mem_ofPred_eq] at hω
  simp only [Set.mem_iUnion, Set.mem_ofPred_eq]
  by_contra hc
  push Not at hc
  exact absurd hω (not_le.2 ((pi_norm_lt_iff hδ).2 fun a => by simpa using hc a))

/-- A random function may be replaced by its limit inside a row average: `Ψ θ f x` is Lipschitz in `f` for the weighted
    sup norm, with a constant `K x` whose row average converges. -/
theorem avg_sub_randFun {X : Type*} {r : ℕ} (Ψ : (Fin r → ℝ) → (ℝ → ℝ) → X → ℝ) (θs : Fin r → ℝ) (K : X → ℝ)
    (hlip : ∀ θ f g x δ, ‖θ - θs‖ ≤ 1 → 0 ≤ δ → (∀ t, |f t - g t| ≤ δ * (1 + |t|)) →
      |Ψ θ f x - Ψ θ g x| ≤ δ * K x)
    (s : ∀ n, Ω n → Fin n → X) {θ : ∀ n, Ω n → Fin r → ℝ} {F : ∀ n, Ω n → ℝ → ℝ} {Fl : ℝ → ℝ} {b : ℝ}
    (hB : CvP μ (fun n ω => (∑ i, K (s n ω i)) / n) b) (hθ : ∀ c, CvP μ (fun n ω => θ n ω c) (θs c))
    (hF : SupCvP μ F Fl) :
    CvP μ (fun n ω => (∑ i, Ψ (θ n ω) (F n ω) (s n ω i)) / n - (∑ i, Ψ (θ n ω) Fl (s n ω i)) / n) 0 := by
  intro ε hε
  set δ : ℝ := ε / (2 * (|b| + 1)) with hδ
  have hδ0 : 0 < δ := by positivity
  have hδb : δ * (|b| + 1) = ε / 2 := by
    rw [hδ]
    field_simp
  have hsub : ∀ n, {ω : Ω n | ε ≤ |(∑ i, Ψ (θ n ω) (F n ω) (s n ω i)) / n - (∑ i, Ψ (θ n ω) Fl (s n ω i)) / n - 0|}
      ⊆ ({ω | ∃ t, δ * (1 + |t|) < |F n ω t - Fl t|} ∪ {ω | 1 ≤ ‖θ n ω - θs‖})
        ∪ {ω | 1 ≤ |(∑ i, K (s n ω i)) / n - b|} := by
    intro n ω hω
    by_contra hc
    simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le, not_exists, not_lt] at hc hω
    obtain ⟨⟨hF', hθ'⟩, hB'⟩ := hc
    have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
    have hBle : (∑ i, K (s n ω i)) / n ≤ |b| + 1 := by
      have := (abs_lt.1 hB').2
      linarith [le_abs_self b]
    have hdiff : |(∑ i, Ψ (θ n ω) (F n ω) (s n ω i)) / n - (∑ i, Ψ (θ n ω) Fl (s n ω i)) / n|
        ≤ δ * ((∑ i, K (s n ω i)) / n) := by
      rw [← sub_div, abs_div, abs_of_nonneg hn, ← Finset.sum_sub_distrib, mul_div_assoc', Finset.mul_sum]
      exact div_le_div_of_nonneg_right ((Finset.abs_sum_le_sum_abs _ _).trans
        (Finset.sum_le_sum fun i _ => hlip _ _ _ _ _ hθ'.le hδ0.le hF')) hn
    have h1 : δ * ((∑ i, K (s n ω i)) / n) ≤ δ * (|b| + 1) := mul_le_mul_of_nonneg_left hBle hδ0.le
    rw [sub_zero] at hω
    linarith
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
    (by simpa using ((hF δ hδ0).add (tendsto_norm_of_cvP' hθ one_pos)).add (hB 1 one_pos))
    (Eventually.of_forall fun n => zero_le)
    (Eventually.of_forall fun n => (measure_mono (hsub n)).trans
      ((measure_union_le _ _).trans (add_le_add_left (measure_union_le _ _) _)))

/-- `lln_param_of_cvP` with a random function as well: the parameter `θ` and the function `F` (any dependence on the
    samples) converge to `θs` and `Fl`; `Ψ θ Fl` is Lipschitz in `θ` (constant `K₁`) and `Ψ θ` in the function for the
    weighted sup norm (constant `K₂`). -/
theorem lln_param_randFun {X : Type*} {r : ℕ} (Ψ : (Fin r → ℝ) → (ℝ → ℝ) → X → ℝ) (θs : Fin r → ℝ) (Fl : ℝ → ℝ)
    (K₁ K₂ : X → ℝ)
    (hlipθ : ∀ θ x, ‖θ - θs‖ ≤ 1 → |Ψ θ Fl x - Ψ θs Fl x| ≤ ‖θ - θs‖ * K₁ x)
    (hlipF : ∀ θ f g x δ, ‖θ - θs‖ ≤ 1 → 0 ≤ δ → (∀ t, |f t - g t| ≤ δ * (1 + |t|)) →
      |Ψ θ f x - Ψ θ g x| ≤ δ * K₂ x)
    (s : ∀ n, Ω n → Fin n → X) {θ : ∀ n, Ω n → Fin r → ℝ} {F : ∀ n, Ω n → ℝ → ℝ} {a b₁ b₂ : ℝ}
    (hA : CvP μ (fun n ω => (∑ i, Ψ θs Fl (s n ω i)) / n) a)
    (hB₁ : CvP μ (fun n ω => (∑ i, K₁ (s n ω i)) / n) b₁)
    (hB₂ : CvP μ (fun n ω => (∑ i, K₂ (s n ω i)) / n) b₂)
    (hθ : ∀ c, CvP μ (fun n ω => θ n ω c) (θs c)) (hF : SupCvP μ F Fl) :
    CvP μ (fun n ω => (∑ i, Ψ (θ n ω) (F n ω) (s n ω i)) / n) a := by
  have h1 := lln_param_of_cvP (μ := μ) (fun θ x => Ψ θ Fl x) θs K₁ hlipθ s hA hB₁ hθ
  have h2 := avg_sub_randFun Ψ θs K₂ hlipF s hB₂ hθ hF
  refine CvP.congr_lim (add_zero a) (CvP.congr (fun n ω => ?_) (h1.add h2))
  ring

end RandFun

/-! ### Random functions of the past inside a row average -/

section ProdRandFun

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] (μ : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (μ n)]
  {q : ℕ}

omit [∀ n, IsProbabilityMeasure (μ n)] in
private lemma supCvP_past {F : ∀ n, Ω n → ℝ → ℝ} {Fl : ℝ → ℝ} (h : SupCvP μ F Fl) :
    SupCvP (fun n => (μ n).prod (Limits.weightLaw n q)) (fun n p => F n p.1) Fl := by
  intro ε hε
  refine (h ε hε).congr fun n => ?_
  have : {p : Ω n × (Fin n → Fin q → ℝ) | ∃ t, ε * (1 + |t|) < |F n p.1 t - Fl t|}
      = {ω | ∃ t, ε * (1 + |t|) < |F n ω t - Fl t|} ×ˢ Set.univ := by
    ext p
    simp
  rw [this, Measure.prod_prod, measure_univ, mul_one]

/-- `lln_paramProdN` with a random function `F n ω` of the past as well, replaced by its limit `Fl` (`SupCvP`). -/
theorem lln_paramProdN_randFun {r : ℕ} (Ψ : (Fin r → ℝ) → (ℝ → ℝ) → (Fin q → ℝ) → ℝ) (θs : Fin r → ℝ)
    (Fl : ℝ → ℝ) (K₁ K₂ : (Fin q → ℝ) → ℝ) (hΨ : MemLp (Ψ θs Fl) 2 (stdPi q)) (hK₁ : MemLp K₁ 2 (stdPi q))
    (hK₂ : MemLp K₂ 2 (stdPi q))
    (hlipθ : ∀ θ x, ‖θ - θs‖ ≤ 1 → |Ψ θ Fl x - Ψ θs Fl x| ≤ ‖θ - θs‖ * K₁ x)
    (hlipF : ∀ θ f g x δ, ‖θ - θs‖ ≤ 1 → 0 ≤ δ → (∀ t, |f t - g t| ≤ δ * (1 + |t|)) →
      |Ψ θ f x - Ψ θ g x| ≤ δ * K₂ x)
    {θ : ∀ n, Ω n → Fin r → ℝ} {F : ∀ n, Ω n → ℝ → ℝ} (hθ : ∀ c, CvP μ (fun n ω => θ n ω c) (θs c))
    (hF : SupCvP μ F Fl) :
    CvP (fun n => (μ n).prod (Limits.weightLaw n q))
      (fun n p => (∑ i, Ψ (θ n p.1) (F n p.1) (p.2 i)) / n) (∫ x, Ψ θs Fl x ∂(stdPi q)) :=
  lln_param_randFun (μ := fun n => (μ n).prod (Limits.weightLaw n q)) Ψ θs Fl K₁ K₂ hlipθ hlipF
    (fun _ p i => p.2 i) (θ := fun n p => θ n p.1) (F := fun n p => F n p.1)
    (a := ∫ x, Ψ θs Fl x ∂(stdPi q)) (b₁ := ∫ x, K₁ x ∂(stdPi q)) (b₂ := ∫ x, K₂ x ∂(stdPi q))
    (cvP_rows μ (X := fun n E => (∑ i, Ψ θs Fl (E i)) / n) (lln_memLp hΨ))
    (cvP_rows μ (X := fun n E => (∑ i, K₁ (E i)) / n) (lln_memLp hK₁))
    (cvP_rows μ (X := fun n E => (∑ i, K₂ (E i)) / n) (lln_memLp hK₂))
    (fun c => cvP_past μ (hθ c)) (supCvP_past μ hF)

end ProdRandFun

end TensorEngine.Soundness
