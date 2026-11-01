/- Laws of large numbers with a VECTOR of random scalar parameters (several training steps: one loss gradient
   χ_t per step, each a row average converging given the earlier ones), and a closure calculus for the
   functions they apply to.

   Parameters are sequences θ : ℕ → ℝ of which only the first T entries matter; their distance is
   `pd T θ θ'` = max_(s<T) |θ s − θ' s|.
   * `lln_param_of_dist` (the one proof; `lln_param_of_cvP` for a `Fin r` parameter) and `lln_paramT`: if
     θ_n s → θ* s in probability for s < T and |Ψ(θ, r) − Ψ(θ*, r)| ≤ pd T θ θ* · K(r) near θ*,
     with Ψ(θ*, ·), K ∈ L², then (1/n) Σ_i Ψ(θ_n, E i) → E Ψ(θ*, ξ).
   * `LocPoly T F θ0`: F(θ, ·) measurable, and near θ0 (pd ≤ 1) both |F| and its Lipschitz constant in θ are
     bounded by C (1 + ‖r‖)^q. Closed under rows of polynomial growth, coordinates θ s (s < T), +, −, ×,
     constants and composition with Lipschitz functions (`LocPoly.add` ...); `lln_locPoly` is the LLN. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Training.ParamLLN

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.Training

/-- Distance of two parameter sequences on their first T entries (sup norm). -/
def pd (T : ℕ) (θ θ' : ℕ → ℝ) : ℝ := ‖fun s : Fin T => θ s - θ' s‖

lemma pd_nonneg (T : ℕ) (θ θ' : ℕ → ℝ) : 0 ≤ pd T θ θ' := norm_nonneg _

lemma pd_self (T : ℕ) (θ : ℕ → ℝ) : pd T θ θ = 0 := by
  have : (fun s : Fin T => θ s - θ s) = 0 := funext fun s => by simp
  rw [pd, this, norm_zero]

lemma abs_sub_le_pd {T s : ℕ} (hs : s < T) (θ θ' : ℕ → ℝ) : |θ s - θ' s| ≤ pd T θ θ' := by
  have := norm_le_pi_norm (fun s : Fin T => θ s - θ' s) ⟨s, hs⟩
  simpa [pd, Real.norm_eq_abs] using this

/-- If every coordinate s < T is within δ, so is the parameter. -/
lemma pd_lt_of_forall {T : ℕ} {θ θ' : ℕ → ℝ} {δ : ℝ} (hδ : 0 < δ) (h : ∀ s < T, |θ s - θ' s| < δ) :
    pd T θ θ' < δ :=
  (pi_norm_lt_iff hδ).2 fun s => by simpa [Real.norm_eq_abs] using h s s.2

/-- Coordinatewise convergence in probability gives the sup norm: `‖θ − θs‖` is eventually small. -/
lemma tendsto_norm_of_cvP {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    {r : ℕ} {θs : Fin r → ℝ} {θ : ∀ n, Ω n → Fin r → ℝ}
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

/-- The LLN proof with a vector of random parameters `θ` of any type `P`: `d` measures the distance to `θs`, and the
    averages of `Ψ θs` and of the Lipschitz constant `K` over any samples `s` converge. -/
theorem lln_param_of_dist {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)} {X P : Type*}
    (Ψ : P → X → ℝ) (θs : P) (d : P → ℝ) (K : X → ℝ) (hd0 : ∀ θ, 0 ≤ d θ)
    (hlip : ∀ θ x, d θ ≤ 1 → |Ψ θ x - Ψ θs x| ≤ d θ * K x) (s : ∀ n, Ω n → Fin n → X)
    {θ : ∀ n, Ω n → P} {a b : ℝ}
    (hA : CvP μ (fun n ω => (∑ i, Ψ θs (s n ω i)) / n) a)
    (hB : CvP μ (fun n ω => (∑ i, K (s n ω i)) / n) b)
    (hθ : ∀ δ, 0 < δ → Tendsto (fun n => μ n {ω | δ ≤ d (θ n ω)}) atTop (𝓝 0)) :
    CvP μ (fun n ω => (∑ i, Ψ (θ n ω) (s n ω i)) / n) a := by
  intro ε hε
  set δ : ℝ := min 1 (ε / (2 * (|b| + 1))) with hδ
  have hδ0 : 0 < δ := lt_min one_pos (div_pos hε (by positivity))
  have hδ1 : δ ≤ 1 := min_le_left _ _
  have hδb : δ * (|b| + 1) ≤ ε / 2 := by
    have h1 : δ ≤ ε / (2 * (|b| + 1)) := min_le_right _ _
    calc δ * (|b| + 1) ≤ ε / (2 * (|b| + 1)) * (|b| + 1) := by gcongr
      _ = ε / 2 := by field_simp
  have hsub : ∀ n, {ω : Ω n | ε ≤ |(∑ i, Ψ (θ n ω) (s n ω i)) / n - a|}
      ⊆ ({ω | ε / 2 ≤ |(∑ i, Ψ θs (s n ω i)) / n - a|} ∪ {ω | δ ≤ d (θ n ω)})
        ∪ {ω | 1 ≤ |(∑ i, K (s n ω i)) / n - b|} := by
    intro n ω hω
    by_contra hc
    simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at hc hω
    obtain ⟨⟨hA', hθ'⟩, hB'⟩ := hc
    have hθ1 : d (θ n ω) ≤ 1 := hθ'.le.trans hδ1
    have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
    have hBle : (∑ i, K (s n ω i)) / n ≤ |b| + 1 := by
      have := (abs_lt.1 hB').2
      linarith [le_abs_self b]
    have hdiff : |(∑ i, Ψ (θ n ω) (s n ω i)) / n - (∑ i, Ψ θs (s n ω i)) / n|
        ≤ d (θ n ω) * ((∑ i, K (s n ω i)) / n) := by
      rw [← sub_div, abs_div, abs_of_nonneg hn, ← Finset.sum_sub_distrib, mul_div_assoc', Finset.mul_sum]
      exact div_le_div_of_nonneg_right ((abs_sum_le_sum_abs _ _).trans
        (sum_le_sum fun i _ => hlip _ _ hθ1)) hn
    have h1 : d (θ n ω) * ((∑ i, K (s n ω i)) / n) ≤ d (θ n ω) * (|b| + 1) :=
      mul_le_mul_of_nonneg_left hBle (hd0 _)
    have h2 : d (θ n ω) * (|b| + 1) < δ * (|b| + 1) := mul_lt_mul_of_pos_right hθ' (by positivity)
    have h3 := abs_sub_le ((∑ i, Ψ (θ n ω) (s n ω i)) / n) ((∑ i, Ψ θs (s n ω i)) / n) a
    linarith
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
    (by simpa using ((hA (ε / 2) (by positivity)).add (hθ δ hδ0)).add (hB 1 one_pos))
    (Eventually.of_forall fun n => zero_le)
    (Eventually.of_forall fun n => (measure_mono (hsub n)).trans
      ((measure_union_le _ _).trans (add_le_add_left (measure_union_le _ _) _)))

/-- `lln_param_of_dist` for a `Fin r` parameter converging coordinatewise. -/
theorem lln_param_of_cvP {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)} {X : Type*}
    {r : ℕ} (Ψ : (Fin r → ℝ) → X → ℝ) (θs : Fin r → ℝ) (K : X → ℝ)
    (hlip : ∀ θ x, ‖θ - θs‖ ≤ 1 → |Ψ θ x - Ψ θs x| ≤ ‖θ - θs‖ * K x) (s : ∀ n, Ω n → Fin n → X)
    {θ : ∀ n, Ω n → Fin r → ℝ} {a b : ℝ}
    (hA : CvP μ (fun n ω => (∑ i, Ψ θs (s n ω i)) / n) a)
    (hB : CvP μ (fun n ω => (∑ i, K (s n ω i)) / n) b)
    (hθ : ∀ c, CvP μ (fun n ω => θ n ω c) (θs c)) :
    CvP μ (fun n ω => (∑ i, Ψ (θ n ω) (s n ω i)) / n) a :=
  lln_param_of_dist Ψ θs (fun θ => ‖θ - θs‖) K (fun _ => norm_nonneg _) hlip s hA hB
    fun _ hδ => tendsto_norm_of_cvP hθ hδ

/-- **LLN with a vector of random scalar parameters.** -/
theorem lln_paramT {k T : ℕ} (Ψ : (ℕ → ℝ) → (Fin k → ℝ) → ℝ) (θs : ℕ → ℝ) (K : (Fin k → ℝ) → ℝ)
    (hΨ : MemLp (Ψ θs) 2 (stdPi k)) (hK : MemLp K 2 (stdPi k))
    (hlip : ∀ θ r, pd T θ θs ≤ 1 → |Ψ θ r - Ψ θs r| ≤ pd T θ θs * K r)
    {θ : ∀ n, (Fin n → Fin k → ℝ) → ℕ → ℝ}
    (hθ : ∀ s < T, CvP (fun n => Limits.weightLaw n k) (fun n E => θ n E s) (θs s)) :
    CvP (fun n => Limits.weightLaw n k) (fun n E => (∑ i, Ψ (θ n E) (E i)) / n)
      (∫ r, Ψ θs r ∂(stdPi k)) := by
  refine lln_param_of_dist (μ := fun n => Limits.weightLaw n k) (θ := θ) Ψ θs (fun θ => pd T θ θs) K
    (fun _ => pd_nonneg _ _ _) hlip (fun _ E i => E i) (lln_memLp hΨ) (lln_memLp hK) fun δ hδ => ?_
  have hU : Tendsto (fun n => ∑ s : Fin T, Limits.weightLaw n k {E | δ ≤ |θ n E s - θs s|}) atTop (𝓝 0) := by
    simpa using tendsto_finsetSum (Finset.univ : Finset (Fin T)) fun s _ => hθ s s.2 δ hδ
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hU
    (Eventually.of_forall fun n => zero_le) (Eventually.of_forall fun n => ?_)
  refine le_trans (measure_mono fun E hE => ?_) (measure_iUnion_fintype_le _ _)
  simp only [Set.mem_iUnion, Set.mem_ofPred_eq]
  by_contra hc
  push Not at hc
  exact absurd hE (not_le.2 (pd_lt_of_forall hδ fun s hs => hc ⟨s, hs⟩))

/-! ### Locally Lipschitz in the parameters, polynomially bounded in the row -/

/-- F(θ, ·) measurable; for θ, θ' within 1 of θ0: |F θ r| ≤ C(1 + ‖r‖)^q and
    |F θ r − F θ' r| ≤ C(1 + ‖r‖)^q · pd T θ θ'. -/
def LocPoly {k : ℕ} (T : ℕ) (F : (ℕ → ℝ) → (Fin k → ℝ) → ℝ) (θ0 : ℕ → ℝ) : Prop :=
  (∀ θ, Measurable (F θ)) ∧ ∃ C : ℝ, 0 ≤ C ∧ ∃ q : ℕ, ∀ θ θ' r, pd T θ θ0 ≤ 1 → pd T θ' θ0 ≤ 1 →
    |F θ r| ≤ C * (1 + ‖r‖) ^ q ∧ |F θ r - F θ' r| ≤ C * (1 + ‖r‖) ^ q * pd T θ θ'

section LocPoly

variable {k T : ℕ} {θ0 : ℕ → ℝ}

lemma one_le_one_add_norm (r : Fin k → ℝ) : 1 ≤ 1 + ‖r‖ := by linarith [norm_nonneg r]

lemma pow_le_pow_add_left (r : Fin k → ℝ) (q q' : ℕ) : (1 + ‖r‖) ^ q ≤ (1 + ‖r‖) ^ (q + q') :=
  pow_le_pow_right₀ (one_le_one_add_norm r) (Nat.le_add_right q q')

lemma pow_le_pow_add_right (r : Fin k → ℝ) (q q' : ℕ) : (1 + ‖r‖) ^ q' ≤ (1 + ‖r‖) ^ (q + q') :=
  pow_le_pow_right₀ (one_le_one_add_norm r) (Nat.le_add_left q' q)

/-- A function of the row only, of polynomial growth. -/
lemma LocPoly.of_row {a : (Fin k → ℝ) → ℝ} (ha : Measurable a) {C : ℝ} (hC : 0 ≤ C) (q : ℕ)
    (hb : ∀ r, |a r| ≤ C * (1 + ‖r‖) ^ q) : LocPoly T (fun _ => a) θ0 :=
  ⟨fun _ => ha, C, hC, q, fun θ θ' r _ _ => ⟨hb r, by
    simp only [sub_self, abs_zero]; exact mul_nonneg (by positivity) (pd_nonneg _ _ _)⟩⟩

lemma LocPoly.const (c : ℝ) : LocPoly (k := k) T (fun _ _ => c) θ0 :=
  LocPoly.of_row measurable_const (abs_nonneg c) 0 fun r => by simp

/-- A coordinate θ s of the parameter, s < T. -/
lemma LocPoly.coord {s : ℕ} (hs : s < T) : LocPoly (k := k) T (fun θ _ => θ s) θ0 := by
  refine ⟨fun _ => measurable_const, |θ0 s| + 1, by positivity, 0, fun θ θ' r h _ => ⟨?_, ?_⟩⟩
  · simp only [pow_zero, mul_one]
    have := (abs_sub_le_pd hs θ θ0).trans h
    have := abs_sub_abs_le_abs_sub (θ s) (θ0 s)
    linarith
  · simp only [pow_zero, mul_one]
    calc |θ s - θ' s| ≤ pd T θ θ' := abs_sub_le_pd hs θ θ'
      _ ≤ (|θ0 s| + 1) * pd T θ θ' := le_mul_of_one_le_left (pd_nonneg _ _ _) (by linarith [abs_nonneg (θ0 s)])

lemma LocPoly.add {F G : (ℕ → ℝ) → (Fin k → ℝ) → ℝ} (hF : LocPoly T F θ0) (hG : LocPoly T G θ0) :
    LocPoly T (fun θ r => F θ r + G θ r) θ0 := by
  obtain ⟨hFm, C1, hC1, q1, hF⟩ := hF
  obtain ⟨hGm, C2, hC2, q2, hG⟩ := hG
  refine ⟨fun θ => (hFm θ).add (hGm θ), C1 + C2, by positivity, q1 + q2, fun θ θ' r h h' => ?_⟩
  obtain ⟨hF1, hF2⟩ := hF θ θ' r h h'
  obtain ⟨hG1, hG2⟩ := hG θ θ' r h h'
  have e1 := pow_le_pow_add_left r q1 q2
  have e2 := pow_le_pow_add_right r q1 q2
  have hp := pd_nonneg T θ θ'
  constructor
  · calc |F θ r + G θ r| ≤ |F θ r| + |G θ r| := abs_add_le _ _
      _ ≤ C1 * (1 + ‖r‖) ^ q1 + C2 * (1 + ‖r‖) ^ q2 := add_le_add hF1 hG1
      _ ≤ C1 * (1 + ‖r‖) ^ (q1 + q2) + C2 * (1 + ‖r‖) ^ (q1 + q2) :=
          add_le_add (mul_le_mul_of_nonneg_left e1 hC1) (mul_le_mul_of_nonneg_left e2 hC2)
      _ = _ := by ring
  · calc |F θ r + G θ r - (F θ' r + G θ' r)| ≤ |F θ r - F θ' r| + |G θ r - G θ' r| := by
          rw [show F θ r + G θ r - (F θ' r + G θ' r) = (F θ r - F θ' r) + (G θ r - G θ' r) by ring]
          exact abs_add_le _ _
      _ ≤ C1 * (1 + ‖r‖) ^ (q1 + q2) * pd T θ θ' + C2 * (1 + ‖r‖) ^ (q1 + q2) * pd T θ θ' := by
          gcongr
          · exact hF2.trans (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left e1 hC1) hp)
          · exact hG2.trans (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left e2 hC2) hp)
      _ = _ := by ring

lemma LocPoly.mul {F G : (ℕ → ℝ) → (Fin k → ℝ) → ℝ} (hF : LocPoly T F θ0) (hG : LocPoly T G θ0) :
    LocPoly T (fun θ r => F θ r * G θ r) θ0 := by
  obtain ⟨hFm, C1, hC1, q1, hF⟩ := hF
  obtain ⟨hGm, C2, hC2, q2, hG⟩ := hG
  refine ⟨fun θ => (hFm θ).mul (hGm θ), 2 * (C1 * C2), by positivity, q1 + q2, fun θ θ' r h h' => ?_⟩
  obtain ⟨hF1, hF2⟩ := hF θ θ' r h h'
  obtain ⟨hG1, hG2⟩ := hG θ θ' r h h'
  obtain ⟨hG1', -⟩ := hG θ' θ r h' h
  have hp := pd_nonneg T θ θ'
  have hs : 0 ≤ (1 + ‖r‖) := by positivity
  constructor
  · rw [abs_mul]
    calc |F θ r| * |G θ r| ≤ (C1 * (1 + ‖r‖) ^ q1) * (C2 * (1 + ‖r‖) ^ q2) := by gcongr
      _ = C1 * C2 * (1 + ‖r‖) ^ (q1 + q2) := by ring
      _ ≤ 2 * (C1 * C2) * (1 + ‖r‖) ^ (q1 + q2) := by
          linarith [mul_nonneg (mul_nonneg hC1 hC2) (pow_nonneg hs (q1 + q2))]
  · calc |F θ r * G θ r - F θ' r * G θ' r| = |F θ r * (G θ r - G θ' r) + G θ' r * (F θ r - F θ' r)| := by
          ring_nf
      _ ≤ |F θ r| * |G θ r - G θ' r| + |G θ' r| * |F θ r - F θ' r| := by
          refine (abs_add_le _ _).trans (le_of_eq ?_)
          rw [abs_mul, abs_mul]
      _ ≤ (C1 * (1 + ‖r‖) ^ q1) * (C2 * (1 + ‖r‖) ^ q2 * pd T θ θ')
          + (C2 * (1 + ‖r‖) ^ q2) * (C1 * (1 + ‖r‖) ^ q1 * pd T θ θ') := by gcongr
      _ = 2 * (C1 * C2) * (1 + ‖r‖) ^ (q1 + q2) * pd T θ θ' := by ring

lemma LocPoly.comp {F : (ℕ → ℝ) → (Fin k → ℝ) → ℝ} (hF : LocPoly T F θ0) {φ : ℝ → ℝ} {L : ℝ}
    (hφ : ∀ x y, |φ x - φ y| ≤ L * |x - y|) : LocPoly T (fun θ r => φ (F θ r)) θ0 := by
  obtain ⟨hFm, C1, hC1, q1, hF⟩ := hF
  have hL := lip_nonneg hφ
  refine ⟨fun θ => (continuous_of_lip hφ).measurable.comp (hFm θ), |φ 0| + L * C1, by positivity, q1,
    fun θ θ' r h h' => ?_⟩
  obtain ⟨hF1, hF2⟩ := hF θ θ' r h h'
  have hs : 1 ≤ (1 + ‖r‖) ^ q1 := one_le_pow₀ (one_le_one_add_norm r)
  constructor
  · calc |φ (F θ r)| ≤ |φ 0| + L * |F θ r| := abs_le_of_lip hφ _
      _ ≤ |φ 0| * (1 + ‖r‖) ^ q1 + L * (C1 * (1 + ‖r‖) ^ q1) := by
          gcongr
          exact le_mul_of_one_le_right (abs_nonneg _) hs
      _ = _ := by ring
  · calc |φ (F θ r) - φ (F θ' r)| ≤ L * |F θ r - F θ' r| := hφ _ _
      _ ≤ L * (C1 * (1 + ‖r‖) ^ q1 * pd T θ θ') := by gcongr
      _ ≤ (|φ 0| + L * C1) * (1 + ‖r‖) ^ q1 * pd T θ θ' := by
          have := mul_nonneg (mul_nonneg (abs_nonneg (φ 0)) (pow_nonneg (by positivity : (0:ℝ) ≤ 1 + ‖r‖) q1))
            (pd_nonneg T θ θ')
          nlinarith

lemma LocPoly.const_mul {F : (ℕ → ℝ) → (Fin k → ℝ) → ℝ} (hF : LocPoly T F θ0) (c : ℝ) :
    LocPoly T (fun θ r => c * F θ r) θ0 :=
  (LocPoly.const c).mul hF

lemma LocPoly.neg {F : (ℕ → ℝ) → (Fin k → ℝ) → ℝ} (hF : LocPoly T F θ0) :
    LocPoly T (fun θ r => -F θ r) θ0 := by
  have h := hF.const_mul (-1)
  simpa using h

lemma LocPoly.sub {F G : (ℕ → ℝ) → (Fin k → ℝ) → ℝ} (hF : LocPoly T F θ0) (hG : LocPoly T G θ0) :
    LocPoly T (fun θ r => F θ r - G θ r) θ0 := by
  have h := hF.add hG.neg
  simpa [sub_eq_add_neg] using h

lemma LocPoly.sum {ι : Type*} (s : Finset ι) {F : ι → (ℕ → ℝ) → (Fin k → ℝ) → ℝ}
    (hF : ∀ j ∈ s, LocPoly T (F j) θ0) : LocPoly T (fun θ r => ∑ j ∈ s, F j θ r) θ0 := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using (LocPoly.const (k := k) (T := T) (θ0 := θ0) 0)
  | insert j s hj ih =>
      simp_rw [Finset.sum_insert hj]
      exact (hF j (Finset.mem_insert_self j s)).add (ih fun i hi => hF i (Finset.mem_insert_of_mem hi))

lemma LocPoly.congr {F G : (ℕ → ℝ) → (Fin k → ℝ) → ℝ} (hF : LocPoly T F θ0) (h : ∀ θ r, F θ r = G θ r) :
    LocPoly T G θ0 := by
  have : F = G := funext fun θ => funext fun r => h θ r
  exact this ▸ hF

/-- A function bounded by C (1 + ‖r‖)^q is square integrable under N(0, I_k). -/
lemma memLp_of_pow_bound {f : (Fin k → ℝ) → ℝ} (hf : AEStronglyMeasurable f (stdPi k)) {C : ℝ}
    (hC : 0 ≤ C) (q : ℕ) (hb : ∀ r, |f r| ≤ C * (1 + ‖r‖) ^ q) : MemLp f 2 (stdPi k) := by
  have hg : MemLp (fun r : Fin k → ℝ => C * (1 + ‖r‖) ^ (q + 1)) 2 (stdPi k) :=
    (memLp_two_of_pl (Limits.pseudoLipschitz_one_add_norm_pow (k := k) q)).const_mul C
  refine hg.of_le hf (Eventually.of_forall fun r => ?_)
  rw [Real.norm_eq_abs, Real.norm_eq_abs]
  refine (hb r).trans ((mul_le_mul_of_nonneg_left (pow_le_pow_add_left r q 1) hC).trans (le_abs_self _))

/-- **LLN for a `LocPoly` function at random parameters converging coordinatewise (s < T).** -/
theorem lln_locPoly {F : (ℕ → ℝ) → (Fin k → ℝ) → ℝ} {θs : ℕ → ℝ} (hF : LocPoly T F θs)
    {θ : ∀ n, (Fin n → Fin k → ℝ) → ℕ → ℝ}
    (hθ : ∀ s < T, CvP (fun n => Limits.weightLaw n k) (fun n E => θ n E s) (θs s)) :
    CvP (fun n => Limits.weightLaw n k) (fun n E => (∑ i, F (θ n E) (E i)) / n)
      (∫ r, F θs r ∂(stdPi k)) := by
  obtain ⟨hFm, C, hC, q, hb⟩ := hF
  have h0 : pd T θs θs ≤ 1 := by rw [pd_self]; exact zero_le_one
  refine lln_paramT F θs (fun r => C * (1 + ‖r‖) ^ q)
    (memLp_of_pow_bound (hFm θs).aestronglyMeasurable hC q fun r => (hb θs θs r h0 h0).1)
    (memLp_of_pow_bound (by fun_prop) hC q fun r => by
      rw [abs_of_nonneg (by positivity)])
    (fun θ' r h => ?_) hθ
  rw [mul_comm]
  exact (hb θ' θs r h h0).2

end LocPoly

end TensorEngine.Programs.Training
