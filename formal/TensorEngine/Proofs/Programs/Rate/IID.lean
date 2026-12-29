import Mathlib.Analysis.MeanInequalities
import Mathlib.MeasureTheory.Function.LpSeminorm.LpNorm
import Mathlib.MeasureTheory.Integral.Pi
import TensorEngine.Proofs.Programs.Univ.Apriori.Count
import TensorEngine.Proofs.Programs.Univ.Markov

open MeasureTheory Finset
open scoped ENNReal

namespace TensorEngine.Rate

open Programs

private lemma word_moment {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    {d : ℕ} (hd : 0 < d) {Z : Fin d → Ω → ℝ} {M : ℝ}
    (hm : ∀ t, AEStronglyMeasurable (Z t) μ)
    (hi : ∀ t, Integrable (fun x => |Z t x| ^ d) μ)
    (hb : ∀ t, (∫ x, |Z t x| ^ d ∂μ) ≤ M) :
    Integrable (fun x => ∏ t, Z t x) μ ∧ (∫ x, ∏ t, Z t x ∂μ) ≤ M := by
  classical
  have hd' : (d : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hd.ne'
  -- Equal-weight AM–GM bounds a monomial even when some of its factors coincide.
  have hdom (x : Ω) : |∏ t, Z t x| ≤ (d : ℝ)⁻¹ * ∑ t, |Z t x| ^ d := by
    have h := Real.geom_mean_le_arith_mean_weighted Finset.univ
      (fun _ : Fin d => (d : ℝ)⁻¹) (fun t => |Z t x| ^ d)
      (fun _ _ => by positivity) (by simp [nsmul_eq_mul, hd']) (fun _ _ => by positivity)
    have hroot (t : Fin d) : (|Z t x| ^ d) ^ (d : ℝ)⁻¹ = |Z t x| := by
      rw [← Real.rpow_natCast_mul (abs_nonneg _), mul_inv_cancel₀ hd', Real.rpow_one]
    simpa only [Finset.abs_prod, hroot, Finset.mul_sum] using h
  have hI := (integrable_finsetSum Finset.univ (fun t _ => hi t)).const_mul (d : ℝ)⁻¹
  have hZ : Integrable (fun x => ∏ t, Z t x) μ :=
    hI.mono' (Finset.univ.aestronglyMeasurable_fun_prod fun t _ => hm t) (ae_of_all _ fun x => by
      simpa only [Real.norm_eq_abs] using hdom x)
  refine ⟨hZ, (integral_mono hZ hI fun x => (le_abs_self _).trans (hdom x)).trans ?_⟩
  rw [integral_const_mul, integral_finsetSum _ fun t _ => hi t]
  calc
    _ ≤ (d : ℝ)⁻¹ * ∑ _ : Fin d, M :=
      mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun t _ => hb t) (by positivity)
    _ = M := by simp [nsmul_eq_mul, hd']

private lemma mean_moment_of_words {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    {n p K : ℕ} (hn : 0 < n) (hp : 0 < p) (X : Fin n → Ω → ℝ) {M : ℝ} (hM : 0 ≤ M)
    (hm : ∀ i, AEStronglyMeasurable (X i) μ)
    (hi : ∀ i, Integrable (fun x => |X i x| ^ (2 * p)) μ)
    (hb : ∀ i, (∫ x, |X i x| ^ (2 * p) ∂μ) ≤ M)
    (S : Finset (Fin (2 * p) → Fin n)) (hcard : S.card ≤ K * n ^ p)
    (hzero : ∀ w ∉ S, Integrable (fun x => ∏ t, X (w t) x) μ →
      (∫ x, ∏ t, X (w t) x ∂μ) = 0) :
    Integrable (fun x => |(∑ i, X i x) / n| ^ (2 * p)) μ ∧
      (∫ x, |(∑ i, X i x) / n| ^ (2 * p) ∂μ) ≤ K * M / (n : ℝ) ^ p := by
  classical
  have hw (w : Fin (2 * p) → Fin n) := word_moment (μ := μ) (Z := fun t => X (w t))
    (show 0 < 2 * p by omega) (fun t => hm (w t)) (fun t => hi (w t)) (fun t => hb (w t))
  -- Expand the even power before integrating, so that signed singleton terms cancel.
  have hex (x : Ω) : |(∑ i, X i x) / n| ^ (2 * p) =
      (∑ w : Fin (2 * p) → Fin n, ∏ t, X (w t) x) / (n : ℝ) ^ (2 * p) := by
    rw [(even_two_mul p).pow_abs, div_pow, Univ.sum_pow_eq_sum_prod]
  simp_rw [hex]
  refine ⟨(integrable_finsetSum _ fun w _ => (hw w).1).div_const _, ?_⟩
  rw [integral_div, integral_finsetSum _ fun w _ => (hw w).1]
  have hrestrict := Finset.sum_subset (s₁ := S) (s₂ := Finset.univ)
    (f := fun w => ∫ x, ∏ t, X (w t) x ∂μ) (Finset.subset_univ _)
    (fun w _ h => hzero w h (hw w).1)
  rw [← hrestrict]
  have hc : (S.card : ℝ) ≤ (K : ℝ) * (n : ℝ) ^ p := by exact_mod_cast hcard
  have hsum : (∑ w ∈ S, ∫ x, ∏ t, X (w t) x ∂μ) ≤ (K : ℝ) * (n : ℝ) ^ p * M := by
    calc
      _ ≤ ∑ _ ∈ S, M := Finset.sum_le_sum fun w _ => (hw w).2
      _ = (S.card : ℝ) * M := by simp [nsmul_eq_mul]
      _ ≤ _ := mul_le_mul_of_nonneg_right hc hM
  refine (div_le_div_of_nonneg_right hsum (by positivity : 0 ≤ (n : ℝ) ^ (2 * p))).trans_eq ?_
  rw [two_mul p, pow_add]
  field_simp [show (n : ℝ) ≠ 0 by exact_mod_cast hn.ne']

private lemma card_words_with_pins {n s p : ℕ} (hn : 0 < n) (a : Fin s → Fin n) :
    (Finset.univ.filter (fun w : Fin (2 * p) → Fin n =>
      ∀ t, (∃ l, a l = w t) ∨ ∃ u, t ≠ u ∧ w t = w u)).card ≤
        (s + p) ^ (2 * p) * n ^ p := by
  classical
  let decode (z : (Fin (2 * p) → Fin s ⊕ Fin p) × (Fin p → Fin n)) (t : Fin (2 * p)) :=
    Sum.elim a z.2 (z.1 t)
  refine (Finset.card_le_card (t := Finset.univ.image decode) ?_).trans
    (Finset.card_image_le.trans_eq (by simp))
  intro w hw
  have hrep := (Finset.mem_filter.mp hw).2
  let I := Finset.univ.image w
  let F := I.filter (fun i => ¬ ∃ l, a l = i)
  -- Every unpinned label uses at least two of the available positions.
  have htwo (i : Fin n) (hi : i ∈ F) : 2 ≤ (Finset.univ.filter (w · = i)).card := by
    obtain ⟨hiI, hpin⟩ := Finset.mem_filter.mp hi
    obtain ⟨t, -, rfl⟩ := Finset.mem_image.mp hiI
    obtain ⟨u, htu, he⟩ := (hrep t).resolve_left hpin
    exact Finset.one_lt_card.mpr ⟨t, by simp, u, by simp [he], htu⟩
  have hF : F.card ≤ p := by
    have h : F.card * 2 ≤ 2 * p := calc
      _ = ∑ _ ∈ F, 2 := by simp
      _ ≤ ∑ i ∈ F, (Finset.univ.filter (w · = i)).card := Finset.sum_le_sum htwo
      _ ≤ ∑ i ∈ I, (Finset.univ.filter (w · = i)).card :=
        Finset.sum_le_sum_of_subset (Finset.filter_subset _ _)
      _ = 2 * p := by simpa [I] using (Finset.card_eq_sum_card_image w Finset.univ).symm
    omega
  -- Encode each position by a pin or by an index in the free-label table.
  let tag : ↥F ↪ Fin p := (Fintype.equivFin ↥F).toEmbedding.trans (Fin.castLEEmb (by simpa using hF))
  let labels := Function.extend tag (fun i : F => i.val) (fun _ => (⟨0, hn⟩ : Fin n))
  have htag (i : F) : labels (tag i) = i.val := tag.injective.extend_apply _ _ i
  have hpos (t : Fin (2 * p)) : ∃ v : Fin s ⊕ Fin p, Sum.elim a labels v = w t := by
    by_cases h : ∃ l, a l = w t
    · obtain ⟨l, hl⟩ := h
      exact ⟨Sum.inl l, hl⟩
    · have hi : w t ∈ F := Finset.mem_filter.mpr ⟨Finset.mem_image_of_mem _ (Finset.mem_univ t), h⟩
      exact ⟨Sum.inr (tag ⟨w t, hi⟩), htag ⟨w t, hi⟩⟩
  choose code hc using hpos
  exact Finset.mem_image.mpr ⟨(code, labels), Finset.mem_univ _, funext hc⟩

private lemma singleton_integral {A : Type*} [MeasurableSpace A] (ν : Measure A) [IsProbabilityMeasure ν]
    {n s d : ℕ} (a : Fin s → Fin n) (g : (Fin s → A) → A → ℝ) (w : Fin d → Fin n) (t : Fin d)
    (ha : ∀ l, a l ≠ w t) (hw : ∀ u, u ≠ t → w u ≠ w t) (hg : ∀ u, (∫ z, g u z ∂ν) = 0)
    (hi : Integrable (fun x => ∏ u, g (fun l => x (a l)) (x (w u))) (Measure.pi fun _ => ν)) :
    (∫ x, ∏ u, g (fun l => x (a l)) (x (w u)) ∂(Measure.pi fun _ => ν)) = 0 := by
  classical
  have hn := (w t).isLt
  obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
  obtain ⟨z₀⟩ := nonempty_of_isProbabilityMeasure ν
  let i := w t
  let e := (MeasurableEquiv.piFinSuccAbove (fun _ : Fin (m + 1) => A) i).symm
  let Y (x : Fin (m + 1) → A) := ∏ u, g (fun l => x (a l)) (x (w u))
  have he := (measurePreserving_piFinSuccAbove (fun _ : Fin (m + 1) => ν) i).symm
  have hI : Integrable (fun z => Y (e z)) (ν.prod (Measure.pi fun _ : Fin m => ν)) :=
    (he.integrable_comp_emb e.measurableEmbedding).mpr hi
  -- Integrate the unique free occurrence first, holding all other rows fixed.
  change (∫ x, Y x ∂(Measure.pi fun _ => ν)) = 0
  rw [← he.integral_comp' Y, integral_prod_symm _ hI]
  have hslice (y : Fin m → A) : (∫ z, Y (e (z, y)) ∂ν) = 0 := by
    let base := e (z₀, y)
    have hoff (j : Fin (m + 1)) (hj : j ≠ i) (z : A) : e (z, y) j = base j := by
      obtain ⟨v, rfl⟩ := Fin.exists_succAbove_eq hj
      simp [base, e, MeasurableEquiv.piFinSuccAbove_symm_apply, Fin.insertNthEquiv]
    let u₀ := fun l => base (a l)
    have hprod (z : A) : Y (e (z, y)) = g u₀ z * ∏ u ∈ Finset.univ.erase t, g u₀ (base (w u)) := by
      have hu : (fun l => e (z, y) (a l)) = u₀ := funext fun l => hoff _ (ha l) z
      have ht : e (z, y) (w t) = z := by
        change e (z, y) i = z
        simp [e, MeasurableEquiv.piFinSuccAbove_symm_apply, Fin.insertNthEquiv]
      unfold Y
      rw [hu, ← Finset.mul_prod_erase _ _ (Finset.mem_univ t), ht]
      exact congrArg (g u₀ z * ·) (Finset.prod_congr rfl fun u h =>
        congrArg (g u₀) (hoff _ (hw u (Finset.mem_erase.mp h).1) z))
    simp_rw [hprod]
    rw [integral_mul_const, hg, zero_mul]
  simp only [hslice, integral_zero]

/-- Even moment of an empirical mean centered in its last slot, allowing any fixed number of pinned rows. -/
lemma mean_moment_of_sections {A : Type*} [MeasurableSpace A] (ν : Measure A) [IsProbabilityMeasure ν]
    {n p s : ℕ} (hn : 0 < n) (hp : 0 < p) (a : Fin s → Fin n) (g : (Fin s → A) → A → ℝ)
    (hg : ∀ u, (∫ z, g u z ∂ν) = 0) {M : ℝ} (hM : 0 ≤ M) :
    let X := fun (i : Fin n) (x : Fin n → A) => g (fun l => x (a l)) (x i)
    let μ := Measure.pi fun _ : Fin n => ν
    (∀ i, AEStronglyMeasurable (X i) μ) → (∀ i, Integrable (fun x => |X i x| ^ (2 * p)) μ) →
    (∀ i, (∫ x, |X i x| ^ (2 * p) ∂μ) ≤ M) →
    Integrable (fun x => |(∑ i, X i x) / n| ^ (2 * p)) μ ∧
      (∫ x, |(∑ i, X i x) / n| ^ (2 * p) ∂μ) ≤ ((s + p) ^ (2 * p) : ℕ) * M / (n : ℝ) ^ p := by
  classical
  dsimp only
  intro hm hi hb
  apply mean_moment_of_words hn hp _ hM hm hi hb _ (card_words_with_pins hn a)
  intro w hw hI
  have hbad : ¬ ∀ t, (∃ l, a l = w t) ∨ ∃ u, t ≠ u ∧ w t = w u :=
    fun h => hw (Finset.mem_filter.mpr ⟨Finset.mem_univ _, h⟩)
  obtain ⟨t, ht⟩ := not_forall.mp hbad
  exact singleton_integral ν a g w t (fun l h => ht (.inl ⟨l, h⟩))
    (fun u h e => ht (.inr ⟨u, h.symm, e.symm⟩)) hg hI

/-- Even moments of an iid mean, in a form uniform in the test when conditioning on a finite set of rows. -/
theorem iid_mean_even_moment {A : Type*} [MeasurableSpace A] (ν : Measure A) [IsProbabilityMeasure ν]
    {f : A → ℝ} {p n : ℕ} (hp : 0 < p) (hn : 0 < n) (hf : MemLp f (2 * p : ℕ) ν) :
    Integrable (fun x : Fin n → A => |(∑ i, f (x i)) / n - ∫ a, f a ∂ν| ^ (2 * p))
      (Measure.pi fun _ : Fin n => ν) ∧
    (∫ x : Fin n → A, |(∑ i, f (x i)) / n - ∫ a, f a ∂ν| ^ (2 * p)
      ∂(Measure.pi fun _ : Fin n => ν)) ≤
      (2 * p : ℝ) ^ (2 * p) * (∫ a, |f a - ∫ b, f b ∂ν| ^ (2 * p) ∂ν) / (n : ℝ) ^ p := by
  classical
  let m := ∫ z, f z ∂ν
  let φ := fun z => f z - m
  have hφ : MemLp φ (2 * p : ℕ) ν := hf.sub (memLp_const m)
  have hI : Integrable (fun z => |φ z| ^ (2 * p)) ν := by
    simpa only [Real.norm_eq_abs] using hφ.integrable_norm_pow'
  have hc : (∫ z, φ z ∂ν) = 0 := by
    have h1 : (1 : ENNReal) ≤ (↑(2 * p : ℕ) : ENNReal) := by
      exact_mod_cast (show 1 ≤ 2 * p by omega)
    change (∫ z, f z - m ∂ν) = 0
    rw [integral_sub (hf.integrable h1) (integrable_const m)]
    simp [m]
  let M := ∫ z, |φ z| ^ (2 * p) ∂ν
  have hM : 0 ≤ M := integral_nonneg fun _ => pow_nonneg (abs_nonneg _) _
  -- With no pins, each isolated row integrates to the centered first moment.
  obtain ⟨hi, hb⟩ := mean_moment_of_sections ν hn hp (Fin.elim0 : Fin 0 → Fin n)
    (fun _ z => φ z) (fun _ => hc) hM
    (fun i => (hφ.comp_measurePreserving (measurePreserving_eval (fun _ : Fin n => ν) i)).aestronglyMeasurable)
    (fun i => integrable_comp_eval (μ := fun _ : Fin n => ν) (i := i) hI)
    (fun i => (integral_comp_eval (μ := fun _ : Fin n => ν) (i := i) hI.aestronglyMeasurable).le)
  have hav (x : Fin n → A) : (∑ i, f (x i)) / n - m = (∑ i, φ (x i)) / n := by
    simp only [φ, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [show (n : ℝ) ≠ 0 by exact_mod_cast hn.ne']
  change Integrable (fun x : Fin n → A => |(∑ i, f (x i)) / n - m| ^ (2 * p)) _ ∧
    (∫ x : Fin n → A, |(∑ i, f (x i)) / n - m| ^ (2 * p) ∂(Measure.pi fun _ => ν)) ≤
      (2 * p : ℝ) ^ (2 * p) * M / (n : ℝ) ^ p
  simp_rw [hav]
  have hcoef : (((0 + p) ^ (2 * p) : ℕ) : ℝ) ≤ (2 * p : ℝ) ^ (2 * p) := by
    simp only [zero_add, Nat.cast_pow]
    exact pow_le_pow_left₀ (by positivity) (by linarith [show 0 ≤ (p : ℝ) by positivity]) _
  exact ⟨hi, hb.trans (div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right hcoef hM) (by positivity))⟩

private lemma lpNorm_pow_eq_abs_moment {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    {f : Ω → ℝ} {k : ℕ} (hk : k ≠ 0) (hf : AEStronglyMeasurable f μ) :
    lpNorm f k μ ^ k = ∫ x, |f x| ^ k ∂μ := by
  rw [lpNorm_eq_integral_norm_rpow_toReal (by exact_mod_cast hk) (ENNReal.natCast_ne_top k) hf]
  simp only [ENNReal.toReal_natCast, Real.norm_eq_abs, Real.rpow_natCast]
  exact Real.rpow_inv_natCast_pow (integral_nonneg fun x => pow_nonneg (abs_nonneg (f x)) k) hk

private lemma centered_abs_moment_le {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    [IsProbabilityMeasure μ] {f : Ω → ℝ} {q : ℕ} (hq : 0 < q) (hf : MemLp f q μ) :
    (∫ x, |f x - ∫ y, f y ∂μ| ^ q ∂μ) ≤ 2 ^ q * ∫ x, |f x| ^ q ∂μ := by
  have hq₁ : 1 ≤ (q : ℝ≥0∞) := by exact_mod_cast (show 1 ≤ q from hq)
  have hmean : |∫ y, f y ∂μ| ≤ lpNorm f q μ := calc
    _ ≤ ∫ y, |f y| ∂μ := abs_integral_le_integral_abs
    _ = lpNorm f 1 μ := by
      simp only [lpNorm_one_eq_integral_norm hf.aestronglyMeasurable, Real.norm_eq_abs]
    _ ≤ _ := ENNReal.toReal_mono hf.eLpNorm_ne_top
      (eLpNorm_le_eLpNorm_of_exponent_le (f := f) (μ := μ) hq₁)
  let g := fun y => f y - ∫ z, f z ∂μ
  have hg : MemLp g q μ := hf.sub (memLp_const _)
  have hcenter : lpNorm g q μ ≤ 2 * lpNorm f q μ := calc
    _ ≤ lpNorm f q μ + lpNorm (fun _ : Ω => ∫ y, f y ∂μ) q μ :=
      lpNorm_sub_le (g := fun _ : Ω => ∫ y, f y ∂μ) hf hq₁
    _ = lpNorm f q μ + |∫ y, f y ∂μ| := by
      rw [lpNorm_const' (by exact_mod_cast hq.ne') (ENNReal.natCast_ne_top q),
        probReal_univ, Real.one_rpow, mul_one, Real.norm_eq_abs]
    _ ≤ _ := by linarith
  rw [← lpNorm_pow_eq_abs_moment hq.ne' hg.aestronglyMeasurable,
    ← lpNorm_pow_eq_abs_moment hq.ne' hf.aestronglyMeasurable, ← mul_pow]
  exact pow_le_pow_left₀ lpNorm_nonneg hcenter q

/-- An explicit polynomial tail bound for iid averages. -/
theorem iid_average_tail_even {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (f : Ω → ℝ) {s : ℕ} (hs : 0 < s) (hL : MemLp f (2 * (s : ℝ≥0∞)) μ)
    {t : ℝ} (ht : 0 < t) {n : ℕ} (hn : 0 < n) :
    (Measure.pi fun _ : Fin n => μ) {x | t ≤ |(∑ i, f (x i)) / n - ∫ y, f y ∂μ|} ≤
      ENNReal.ofReal (((4 * (s : ℝ)) ^ (2 * s) * ∫ y, |f y| ^ (2 * s) ∂μ) /
        (t ^ (2 * s) * (n : ℝ) ^ s)) := by
  have hf : MemLp f (2 * s : ℕ) μ := by simpa using hL
  obtain ⟨hi, hb⟩ := iid_mean_even_moment μ hs hn hf
  have hraw := centered_abs_moment_le (by positivity : 0 < 2 * s) hf
  let A (x : Fin n → Ω) := |(∑ i, f (x i)) / n - ∫ y, f y ∂μ|
  have hsub : {x | t ≤ A x} ⊆ {x | t ^ (2 * s) ≤ A x ^ (2 * s)} :=
    fun _ hx => pow_le_pow_left₀ ht.le hx _
  refine (measure_mono hsub).trans ((Univ.meas_ge_le_ofReal_integral hi
    (fun _ => pow_nonneg (abs_nonneg _) _) (pow_pos ht (2 * s))).trans (ENNReal.ofReal_le_ofReal ?_))
  rw [mul_comm (t ^ (2 * s)), ← div_div]
  refine div_le_div_of_nonneg_right (hb.trans (div_le_div_of_nonneg_right ?_ (by positivity))) (by positivity)
  refine (mul_le_mul_of_nonneg_left hraw (by positivity : 0 ≤ (2 * (s : ℝ)) ^ (2 * s))).trans_eq ?_
  rw [← mul_assoc, ← mul_pow, show 2 * (s : ℝ) * 2 = 4 * s by ring]

end TensorEngine.Rate
