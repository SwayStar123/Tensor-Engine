/- A-priori bounds for the universality programme (task 41), G7: the cancellation lemma (Golikov–Yang J.4). The mean
   of `(∏ e, W e ^ c e) * Z` against a product law of the class is small, `(1/√n)^k`, when the monomial has k
   singletons `c e = 1` and `Z` has scaled partials of order ≤ k in L². Each singleton is peeled by one
   fundamental theorem of calculus in its entry (`sub_update_zero_eq`): the zeroth term dies by independence, and the
   remainder is the same problem with one singleton fewer for `Z` shrunk along that entry, a function evaluated at
   a law again in the class. -/
import TensorEngine.Proofs.Programs.Univ.Apriori.Tame
import TensorEngine.Proofs.Programs.Univ.Apriori.Update

open MeasureTheory
open scoped ContDiff

noncomputable section

namespace TensorEngine.Programs.Univ

variable {M n : ℕ} {m : ℕ → ℝ}

theorem continuous_prod_pow (c : Idx M n → ℕ) : Continuous fun W : Idx M n → ℝ => ∏ e, W e ^ c e :=
  continuous_finsetProd _ fun e _ => (continuous_apply e).pow _

/-- A monomial of degree ≤ 2D times an L² function is integrable, with the Cauchy–Schwarz bound. -/
theorem integrable_mul_prod_pow {ν : Idx M n → Measure ℝ} (hν : ∀ e, InClass m (ν e)) {D : ℕ}
    {c : Idx M n → ℕ} (hc : ∑ e, c e ≤ 2 * D) {Z : (Idx M n → ℝ) → ℝ} (hZ : Continuous Z) {B : ℝ}
    (hB : MomLe (prodLaw ν) Z 2 B) :
    Integrable (fun W => (∏ e, W e ^ c e) * Z W) (prodLaw ν) ∧
      ∫ W, |(∏ e, W e ^ c e) * Z W| ∂prodLaw ν ≤ (momC m D + B) / 2 := by
  have hΩ : MomLe (prodLaw ν) (fun W => ∏ e, W e ^ c e) (2 * 1) (momC m D) := by
    unfold MomLe
    simp only [mul_one, sq_abs]
    exact integral_prod_pow_sq_le hν c hc
  have hm := MomLe.mul (q := 1) (continuous_prod_pow c) hZ hΩ hB
  refine ⟨?_, by simpa using hm.2⟩
  have h1 : Integrable (fun W => |(∏ e, W e ^ c e) * Z W|) (prodLaw ν) := by simpa using hm.1
  exact (integrable_norm_iff ((continuous_prod_pow c).mul hZ).aestronglyMeasurable).1 h1

/-- Moment bounds uniform over the class transfer to the law of the shrunk entry. -/
theorem MomLe.comp_scaleAt {F : (Idx M n → ℝ) → ℝ} {q : ℕ} {B : ℝ} {ν : Idx M n → Measure ℝ}
    (hν : ∀ e, InClass m (ν e)) (hF : Continuous F) (γ : Idx M n) {θ : ℝ} (hθ : θ ∈ Set.Icc (0 : ℝ) 1)
    (h : ∀ ν' : Idx M n → Measure ℝ, (∀ e, InClass m (ν' e)) → MomLe (prodLaw ν') F q B) :
    MomLe (prodLaw ν) (fun W => F (scaleAt γ θ W)) q B := by
  have : ∀ e, IsProbabilityMeasure (ν e) := fun e => (hν e).prob
  obtain ⟨hi, hle⟩ := h _ (inClass_update_map (γ := γ) hν hθ)
  have hmap : (prodLaw ν).map (scaleAt γ θ) = _ := map_scaleAt γ θ
  rw [← hmap] at hi hle
  have hs : Measurable (scaleAt γ θ) := (contDiff_scaleAt γ θ).continuous.measurable
  have hq : Continuous fun W => |F W| ^ q := (continuous_abs.comp hF).pow q
  refine ⟨(integrable_map_measure hi.aestronglyMeasurable hs.aemeasurable).1 hi, ?_⟩
  rwa [integral_map hs.aemeasurable hq.aestronglyMeasurable] at hle

/-- The shrunk derivative `dir γ Z ∘ scaleAt γ θ` keeps the moment bounds of `Z` one order lower. -/
theorem momLe_spd_dir_scaleAt {Z : (Idx M n → ℝ) → ℝ} (hZ : ContDiff ℝ ∞ Z) (γ : Idx M n) {θ : ℝ}
    (hθ : θ ∈ Set.Icc (0 : ℝ) 1) {r : ℕ} {B : ℝ}
    (H : ∀ ν' : Idx M n → Measure ℝ, (∀ e, InClass m (ν' e)) →
      ∀ es : List (Idx M n), es.length ≤ r + 1 → MomLe (prodLaw ν') (spd es Z) 2 B) :
    ∀ ν' : Idx M n → Measure ℝ, (∀ e, InClass m (ν' e)) →
      ∀ es : List (Idx M n), es.length ≤ r →
        MomLe (prodLaw ν') (spd es fun W => dir γ Z (scaleAt γ θ W)) 2 B := by
  intro ν' hν' es hes
  rw [spd_comp_scaleAt γ θ (hZ.dir γ) es]
  have hc : Continuous fun W => spd es (dir γ Z) (scaleAt γ θ W) :=
    ((hZ.dir γ).spd es).continuous.comp (contDiff_scaleAt γ θ).continuous
  have hθc : |θ ^ es.count γ| ≤ 1 := by
    rw [abs_pow, abs_of_nonneg hθ.1]
    exact pow_le_one₀ hθ.1 hθ.2
  have h : MomLe (prodLaw ν') (fun W => spd es (dir γ Z) (scaleAt γ θ W)) 2 B :=
    MomLe.comp_scaleAt hν' ((hZ.dir γ).spd es).continuous γ hθ fun ν'' hν'' =>
      H ν'' hν'' (γ :: es) (by simpa using hes)
  exact (h.const_mul hθc hc).mono (by simp)

/-- A jointly continuous family on `(0, 1] × E` with integrals of absolute values bounded is integrable. -/
theorem integrable_uncurry_Ioc {μ : Measure (Idx M n → ℝ)} [IsProbabilityMeasure μ]
    {f : ℝ → (Idx M n → ℝ) → ℝ} (hf : Continuous (Function.uncurry f))
    (hint : ∀ θ ∈ Set.Ioc (0 : ℝ) 1, Integrable (f θ) μ) {C : ℝ}
    (hC : ∀ θ ∈ Set.Ioc (0 : ℝ) 1, ∫ W, |f θ W| ∂μ ≤ C) :
    Integrable (Function.uncurry f) ((volume.restrict (Set.Ioc (0 : ℝ) 1)).prod μ) := by
  rw [integrable_prod_iff hf.aestronglyMeasurable]
  refine ⟨(ae_restrict_iff' measurableSet_Ioc).2 (ae_of_all _ hint), ?_⟩
  refine Integrable.of_bound (C := C) hf.norm.aestronglyMeasurable.integral_prod_right' ?_
  refine (ae_restrict_iff' measurableSet_Ioc).2 (ae_of_all _ fun θ hθ => ?_)
  rw [Real.norm_of_nonneg (integral_nonneg fun _ => norm_nonneg _)]
  simpa [Real.norm_eq_abs] using hC θ hθ

/-- The monomial with a singleton at γ replaced by a square: `Ω' = Ω * W γ`. -/
theorem prod_update_two {c : Idx M n → ℕ} {γ : Idx M n} (hγ : c γ = 1) (W : Idx M n → ℝ) :
    (∏ e, W e ^ Function.update c γ 2 e) = (∏ e, W e ^ c e) * W γ := by
  have h1 := Finset.mul_prod_erase Finset.univ (fun e => W e ^ Function.update c γ 2 e) (Finset.mem_univ γ)
  have h2 := Finset.mul_prod_erase Finset.univ (fun e => W e ^ c e) (Finset.mem_univ γ)
  have h3 : ∏ e ∈ Finset.univ.erase γ, W e ^ Function.update c γ 2 e = ∏ e ∈ Finset.univ.erase γ, W e ^ c e :=
    Finset.prod_congr rfl fun e he => by rw [Function.update_of_ne (Finset.ne_of_mem_erase he)]
  rw [← h1, ← h2, h3]
  simp only [Function.update_self, hγ]
  ring

/-- Peeling one singleton at γ leaves one fewer singleton, and the degree budget `Σc + k` is preserved. -/
theorem update_two_counts {c : Idx M n → ℕ} {γ : Idx M n} (hγ : c γ = 1) :
    (Finset.univ.filter fun e => Function.update c γ 2 e = 1).card + 1
        = (Finset.univ.filter fun e => c e = 1).card ∧
      ∑ e, Function.update c γ 2 e = ∑ e, c e + 1 := by
  constructor
  · have : (Finset.univ.filter fun e => Function.update c γ 2 e = 1)
        = (Finset.univ.filter fun e => c e = 1).erase γ := by
      ext e
      by_cases h : e = γ
      · subst h
        simp
      · simp [h]
    rw [this, Finset.card_erase_add_one (by simp [hγ])]
  · have h1 := Finset.add_sum_erase Finset.univ (Function.update c γ 2) (Finset.mem_univ γ)
    have h2 := Finset.add_sum_erase Finset.univ c (Finset.mem_univ γ)
    have h3 : ∑ e ∈ Finset.univ.erase γ, Function.update c γ 2 e = ∑ e ∈ Finset.univ.erase γ, c e :=
      Finset.sum_congr rfl fun e he => by rw [Function.update_of_ne (Finset.ne_of_mem_erase he)]
    simp only [Function.update_self] at h1
    omega

/-- Peeling the singleton at γ (fundamental theorem of calculus in the entry γ). -/
theorem prod_mul_eq_add {n : ℕ} (hn : 1 ≤ n) {Z : (Idx M n → ℝ) → ℝ} (hZ : ContDiff ℝ ∞ Z) {c : Idx M n → ℕ}
    {γ : Idx M n} (hγ : c γ = 1) (W : Idx M n → ℝ) :
    (∏ e, W e ^ c e) * Z W = (∏ e, W e ^ c e) * Z (scaleAt γ 0 W)
      + (Real.sqrt n)⁻¹ * ∫ θ in Set.Ioc (0 : ℝ) 1,
          (∏ e, W e ^ Function.update c γ 2 e) * dir γ Z (scaleAt γ θ W) := by
  have h0 : scaleAt γ 0 W = Function.update W γ 0 := by simp [scaleAt]
  have hftc := sub_update_zero_eq hn hZ γ W
  simp_rw [prod_update_two hγ, ← h0] at hftc ⊢
  rw [intervalIntegral.integral_const_mul] at hftc
  rw [integral_const_mul, ← intervalIntegral.integral_of_le zero_le_one]
  have h2 : Z W = Z (scaleAt γ 0 W) + W γ / Real.sqrt n * ∫ θ in (0 : ℝ)..1, dir γ Z (scaleAt γ θ W) := by
    linarith
  rw [h2]
  ring

/-- Fubini on a decomposition `F = F₀ + a ∫₀¹ f θ dθ` of an integrand whose first term has mean zero. -/
theorem integral_eq_of_decomp {μ : Measure (Idx M n → ℝ)} [IsProbabilityMeasure μ]
    {F F₀ : (Idx M n → ℝ) → ℝ} {f : ℝ → (Idx M n → ℝ) → ℝ} {a : ℝ} (hF : Integrable F μ) (hF₀ : Integrable F₀ μ)
    (h₀ : ∫ W, F₀ W ∂μ = 0)
    (hfub : Integrable (Function.uncurry f) ((volume.restrict (Set.Ioc (0 : ℝ) 1)).prod μ))
    (hdec : ∀ W, F W = F₀ W + a * ∫ θ in Set.Ioc (0 : ℝ) 1, f θ W) :
    ∫ W, F W ∂μ = a * ∫ θ in (0 : ℝ)..1, ∫ W, f θ W ∂μ := by
  rw [intervalIntegral.integral_of_le zero_le_one, integral_integral_swap hfub, ← integral_const_mul]
  have := integral_sub hF hF₀
  rw [h₀, sub_zero] at this
  rw [← this]
  exact integral_congr_ae (ae_of_all _ fun W => by linarith [hdec W])

/-- **Cancellation.** A monomial with k singletons against an L² function with k tame scaled derivatives. -/
theorem cancel_bound {m : ℕ → ℝ} {n : ℕ} (hn : 1 ≤ n) (D : ℕ) (B : ℝ) (k : ℕ) :
    ∀ (Z : (Idx M n → ℝ) → ℝ) (c : Idx M n → ℕ), ContDiff ℝ ∞ Z →
      (Finset.univ.filter fun e => c e = 1).card = k → ∑ e, c e + k ≤ 2 * D →
      (∀ ν' : Idx M n → Measure ℝ, (∀ e, InClass m (ν' e)) →
        ∀ es : List (Idx M n), es.length ≤ k → MomLe (prodLaw ν') (spd es Z) 2 B) →
      ∀ ν : Idx M n → Measure ℝ, (∀ e, InClass m (ν e)) →
        Integrable (fun W => (∏ e, W e ^ c e) * Z W) (prodLaw ν) ∧
        |∫ W, (∏ e, W e ^ c e) * Z W ∂prodLaw ν| ≤ ((Real.sqrt n)⁻¹) ^ k * (momC m D + B) / 2 := by
  induction k with
  | zero =>
    intro Z c hZ _ hsum H ν hν
    obtain ⟨hi, hb⟩ := integrable_mul_prod_pow hν (by omega) hZ.continuous (H ν hν [] le_rfl)
    exact ⟨hi, by simpa using abs_integral_le_integral_abs.trans hb⟩
  | succ k ih =>
    intro Z c hZ hcard hsum H ν hν
    have : ∀ e, IsProbabilityMeasure (ν e) := fun e => (hν e).prob
    have hc : ∑ e, c e ≤ 2 * D := by omega
    have hint := (integrable_mul_prod_pow hν hc hZ.continuous (H ν hν [] (Nat.zero_le _))).1
    refine ⟨hint, ?_⟩
    -- (2) a singleton γ
    obtain ⟨γ, hγ⟩ : ∃ γ, c γ = 1 := by
      obtain ⟨γ, hγ⟩ := Finset.card_pos.1 (by omega : 0 < (Finset.univ.filter fun e => c e = 1).card)
      exact ⟨γ, (Finset.mem_filter.1 hγ).2⟩
    obtain ⟨hcard', hsum'⟩ := update_two_counts hγ
    set Zt : ℝ → (Idx M n → ℝ) → ℝ := fun θ W => dir γ Z (scaleAt γ θ W) with hZt
    have hZtd : ∀ θ, ContDiff ℝ ∞ (Zt θ) := fun θ => (hZ.dir γ).comp (contDiff_scaleAt γ θ)
    have hZtH := fun θ (hθ : θ ∈ Set.Icc (0 : ℝ) 1) => momLe_spd_dir_scaleAt hZ γ hθ H
    -- (3) factor out W γ
    have hfac : ∀ W : Idx M n → ℝ, (∏ e, W e ^ c e) = W γ * ∏ e ∈ Finset.univ.erase γ, W e ^ c e := fun W => by
      rw [← Finset.mul_prod_erase Finset.univ (fun e => W e ^ c e) (Finset.mem_univ γ), hγ, pow_one]
    -- (5) the zeroth term has mean zero
    have hZ0 : MomLe (prodLaw ν) (fun W => Z (scaleAt γ 0 W)) 2 B :=
      MomLe.comp_scaleAt hν hZ.continuous γ ⟨le_rfl, zero_le_one⟩ fun ν' hν' => H ν' hν' [] (Nat.zero_le _)
    have hT1 : Integrable (fun W => (∏ e, W e ^ c e) * Z (scaleAt γ 0 W)) (prodLaw ν) :=
      (integrable_mul_prod_pow hν hc (hZ.comp (contDiff_scaleAt γ 0)).continuous hZ0).1
    have hzero : ∫ W, (∏ e, W e ^ c e) * Z (scaleAt γ 0 W) ∂prodLaw ν = 0 := by
      have hY : ∀ (W : Idx M n → ℝ) x, (∏ e ∈ Finset.univ.erase γ, (Function.update W γ x) e ^ c e)
          * Z (scaleAt γ 0 (Function.update W γ x))
          = (∏ e ∈ Finset.univ.erase γ, W e ^ c e) * Z (scaleAt γ 0 W) := fun W x => by
        rw [Finset.prod_congr rfl fun e he => by rw [Function.update_of_ne (Finset.ne_of_mem_erase he)]]
        simp [scaleAt]
      simp_rw [hfac, mul_assoc] at hT1 ⊢
      exact integral_coord_mul_eq_zero (Y := fun W => (∏ e ∈ Finset.univ.erase γ, W e ^ c e)
        * Z (scaleAt γ 0 W)) (hν γ).mean hY hT1
    -- (4) the pointwise FTC decomposition
    have hdec := prod_mul_eq_add hn hZ hγ
    -- (6) Fubini
    have hjoint : Continuous (Function.uncurry fun θ W => (∏ e, W e ^ Function.update c γ 2 e) * Zt θ W) := by
      have hs : Continuous fun p : ℝ × (Idx M n → ℝ) => scaleAt γ p.1 p.2 :=
        continuous_snd.update γ (continuous_fst.mul ((continuous_apply γ).comp continuous_snd))
      exact ((continuous_prod_pow _).comp continuous_snd).mul ((hZ.dir γ).continuous.comp hs)
    have hbase := fun θ (hθ : θ ∈ Set.Icc (0 : ℝ) 1) =>
      integrable_mul_prod_pow hν (D := D) (c := Function.update c γ 2) (by omega) (hZtd θ).continuous
        (hZtH θ hθ ν hν [] (Nat.zero_le _))
    have hfub := integrable_uncurry_Ioc (μ := prodLaw ν) hjoint
      (fun θ hθ => (hbase θ ⟨hθ.1.le, hθ.2⟩).1) (fun θ hθ => (hbase θ ⟨hθ.1.le, hθ.2⟩).2)
    -- (7), (8) the induction hypothesis at every θ ∈ [0, 1]
    have hih := fun θ (hθ : θ ∈ Set.Icc (0 : ℝ) 1) =>
      ih (Zt θ) (Function.update c γ 2) (hZtd θ) (by omega) (by omega) (hZtH θ hθ) ν hν
    -- (9) integrate the bound over θ
    have hexp := integral_eq_of_decomp (f := fun θ W => (∏ e, W e ^ Function.update c γ 2 e) * Zt θ W)
      hint hT1 hzero hfub hdec
    rw [hexp, abs_mul, abs_of_nonneg (inv_nonneg.2 (Real.sqrt_nonneg _)), pow_succ]
    have hle := intervalIntegral.norm_integral_le_of_norm_le_const (a := 0) (b := 1)
      (f := fun θ => ∫ W, (∏ e, W e ^ Function.update c γ 2 e) * Zt θ W ∂prodLaw ν)
      (C := ((Real.sqrt n)⁻¹) ^ k * (momC m D + B) / 2) fun θ hθ => by
        rw [Set.uIoc_of_le zero_le_one] at hθ
        exact (hih θ ⟨hθ.1.le, hθ.2⟩).2
    rw [Real.norm_eq_abs] at hle
    simp only [sub_zero, abs_one, mul_one] at hle
    calc (Real.sqrt n)⁻¹ * |∫ θ in (0 : ℝ)..1, ∫ W, (∏ e, W e ^ Function.update c γ 2 e) * Zt θ W ∂prodLaw ν|
        ≤ (Real.sqrt n)⁻¹ * (((Real.sqrt n)⁻¹) ^ k * (momC m D + B) / 2) :=
          mul_le_mul_of_nonneg_left hle (inv_nonneg.2 (Real.sqrt_nonneg _))
      _ = ((Real.sqrt n)⁻¹) ^ k * (Real.sqrt n)⁻¹ * (momC m D + B) / 2 := by ring

end TensorEngine.Programs.Univ
