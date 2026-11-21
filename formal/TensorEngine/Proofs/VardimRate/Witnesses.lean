import Mathlib.MeasureTheory.Function.LpSeminorm.LpNorm
import TensorEngine.Proofs.Programs.Rate.Rows
import TensorEngine.Proofs.Programs.Univ.Lindeberg.Moment
import TensorEngine.Proofs.VardimRate.Resampling

open MeasureTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.Forward

open Programs

private lemma card_image_le_of_no_singletons {n s : ℕ} (a : Fin (2 * s) → Fin n)
    (ha : ∀ t, ∃ u, u ≠ t ∧ a u = a t) : (univ.image a).card ≤ s := by
  -- Each used label accounts for at least two of the 2s positions.
  have h : 2 * (univ.image a).card ≤ (univ : Finset (Fin (2 * s))).card := by
    apply Finset.mul_card_image_le_card (f := a) univ 2
    intro b hb
    obtain ⟨t, _, rfl⟩ := Finset.mem_image.mp hb
    obtain ⟨u, hut, hu⟩ := ha t
    exact Finset.one_lt_card.mpr ⟨u, mem_filter.mpr ⟨mem_univ _, hu⟩,
      t, mem_filter.mpr ⟨mem_univ _, rfl⟩, hut⟩
  rw [Finset.card_univ, Fintype.card_fin] at h
  omega

/-- P72 Lemma 2 counts words in which every used sample index occurs at least twice. -/
theorem card_words_without_singletons (n s : ℕ) (hs : 0 < s) :
    (univ.filter (fun a : Fin (2 * s) → Fin n =>
      ∀ t, ∃ u, u ≠ t ∧ a u = a t)).card ≤ (2 * s) ^ (2 * s) * n ^ s := by
  classical
  let Code := (Fin (2 * s) → Fin s) × (Fin s → Fin n)
  calc
    _ ≤ (univ : Finset Code).card := by
      -- Decode a position pattern and its label table by composition.
      apply Finset.card_le_card_of_surjOn (fun p : Code => p.2 ∘ p.1)
      intro a ha
      let labels := univ.image a
      have hlabels : labels.card ≤ s := card_image_le_of_no_singletons a (mem_filter.mp ha).2
      let slot : labels ↪ Fin s := labels.equivFin.toEmbedding.trans (Fin.castLEEmb hlabels)
      let used (t : Fin (2 * s)) : labels := ⟨a t, mem_image_of_mem a (mem_univ t)⟩
      -- Pad unused slots with the first label, which exists for every word since s > 0.
      let pad : Fin s → Fin n := fun _ => a ⟨0, by omega⟩
      refine ⟨(slot ∘ used, Function.extend slot Subtype.val pad), mem_univ _, ?_⟩
      funext t
      exact slot.injective.extend_apply Subtype.val pad (used t)
    _ = s ^ (2 * s) * n ^ s := by
      simp only [Code, Finset.card_univ, Fintype.card_prod, Fintype.card_fun, Fintype.card_fin]
    _ ≤ _ := Nat.mul_le_mul_right _ (Nat.pow_le_pow_left (by omega : s ≤ 2 * s) _)

private lemma lpNorm_pow_eq_abs_moment {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    {f : Ω → ℝ} {k : ℕ} (hk : k ≠ 0) (hf : AEStronglyMeasurable f μ) :
    lpNorm f k μ ^ k = ∫ x, |f x| ^ k ∂μ := by
  rw [lpNorm_eq_integral_norm_rpow_toReal (by exact_mod_cast hk) (ENNReal.natCast_ne_top k) hf]
  simp only [ENNReal.toReal_natCast, Real.norm_eq_abs, Real.rpow_natCast]
  exact Real.rpow_inv_natCast_pow (integral_nonneg fun x => pow_nonneg (abs_nonneg (f x)) k) hk

private lemma abs_integral_pow_le_lpNorm_pow {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    [IsProbabilityMeasure μ] {f : Ω → ℝ} {k q : ℕ} (hf : MemLp f q μ) (hkq : k ≤ q) :
    |∫ x, f x ^ k ∂μ| ≤ lpNorm f q μ ^ k := by
  rcases eq_or_ne k 0 with rfl | hk
  · simp
  -- On a probability space the norm increases with the exponent.
  have hle : lpNorm f k μ ≤ lpNorm f q μ :=
    ENNReal.toReal_mono hf.eLpNorm_ne_top (eLpNorm_le_eLpNorm_of_exponent_le
      (f := f) (μ := μ) (show (k : ℝ≥0∞) ≤ q by exact_mod_cast hkq))
  calc
    |∫ x, f x ^ k ∂μ| ≤ ∫ x, |f x ^ k| ∂μ := abs_integral_le_integral_abs
    _ = lpNorm f k μ ^ k := by
      rw [lpNorm_pow_eq_abs_moment hk hf.aestronglyMeasurable]
      simp only [abs_pow]
    _ ≤ _ := pow_le_pow_left₀ lpNorm_nonneg hle k

private lemma iid_centered_moment_factorial {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    [IsProbabilityMeasure μ] {g : Ω → ℝ} {n s : ℕ} (hn : 1 ≤ n)
    (hg : MemLp g ((2 * s : ℕ) : ℝ≥0∞) μ) (hmean : ∫ y, g y ∂μ = 0) :
    (∫ x : Fin n → Ω, (∑ i, g (x i)) ^ (2 * s) ∂(Measure.pi fun _ => μ)) ≤
      lpNorm g (2 * s : ℕ) μ ^ (2 * s) * (n : ℝ) ^ s * (2 * s).factorial := by
  classical
  let q := 2 * s
  let L := lpNorm g q μ
  have hL : 0 ≤ L := lpNorm_nonneg
  have hn₁ : (1 : ℝ) ≤ n := by exact_mod_cast hn
  have hn₀ : (0 : ℝ) < n := lt_of_lt_of_le zero_lt_one hn₁
  -- Group repeated coordinates so product-measure integration factors over independent samples.
  have grouped (a : Fin q → Fin n) (x : Fin n → Ω) :
      (∏ t, g (x (a t))) = ∏ i, g (x i) ^ Univ.mult a i :=
    Univ.prod_comp_mult a (fun i => g (x i))
  refine Univ.integral_sum_pow_le (P := Measure.pi fun _ : Fin n => μ) hn
    (fun i x => g (x i)) q (L ^ q * (n : ℝ) ^ s) ?_ ?_
  · intro a
    simp_rw [grouped a]
    refine Integrable.fintype_prod (f := fun i y => g y ^ Univ.mult a i) fun i => ?_
    have hi : MemLp g (Univ.mult a i : ℝ≥0∞) μ :=
      hg.mono_exponent (by exact_mod_cast Univ.mult_le a i)
    exact (integrable_norm_iff (hi.aestronglyMeasurable.pow (Univ.mult a i))).1
      (by simpa only [norm_pow] using hi.integrable_norm_pow')
  · intro a
    simp_rw [grouped a]
    rw [integral_fintype_prod_eq_prod (μ := fun _ : Fin n => μ) (fun i y => g y ^ Univ.mult a i)]
    by_cases hsingle : ∃ i, Univ.mult a i = 1
    · obtain ⟨i, hi⟩ := hsingle
      -- A singleton supplies one factor equal to the centered mean.
      have hz : (∫ y, g y ^ Univ.mult a i ∂μ) = 0 := by simpa only [hi, pow_one] using hmean
      rw [Finset.prod_eq_zero (f := fun j => ∫ y, g y ^ Univ.mult a j ∂μ) (mem_univ i) hz, abs_zero]
      positivity
    · -- With no singleton the word uses at most s sample indices.
      have hempty : (univ.filter fun i => Univ.mult a i = 1) = ∅ :=
        filter_eq_empty_iff.2 fun {_} _ hi => hsingle ⟨_, hi⟩
      have hc := Univ.two_mul_card_image_le a
      change 2 * (univ.image a).card ≤ q + (univ.filter fun i => Univ.mult a i = 1).card at hc
      rw [hempty, card_empty, Nat.add_zero] at hc
      change 2 * (univ.image a).card ≤ 2 * s at hc
      have hcard : (univ.image a).card ≤ s := by omega
      -- The multiplicities add to q, so their moment bounds multiply to L^q.
      rw [Finset.abs_prod]
      calc
        _ ≤ ∏ i, L ^ Univ.mult a i := Finset.prod_le_prod₀ (fun _ _ => abs_nonneg _)
          fun i _ => abs_integral_pow_le_lpNorm_pow hg (Univ.mult_le a i)
        _ = L ^ q := by
          rw [← Univ.prod_comp_mult a (fun _ => L)]
          simp
        _ ≤ L ^ q * (n : ℝ) ^ s * ((n : ℝ)⁻¹) ^ (univ.image a).card := by
          rw [inv_pow, ← div_eq_mul_inv, le_div_iff₀ (pow_pos hn₀ _)]
          exact mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hn₁ hcard) (pow_nonneg hL q)

/-- P72 (4), the centered even-moment estimate before applying Markov's inequality. -/
theorem iid_centered_sum_even {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (f : Ω → ℝ) {s : ℕ} (hs : 0 < s) (hf : Measurable f) (hL : MemLp f (2 * (s : ℝ≥0∞)) μ)
    (n : ℕ) :
    (∫ x : Fin n → Ω, (∑ i, (f (x i) - ∫ y, f y ∂μ)) ^ (2 * s) ∂(Measure.pi fun _ => μ)) ≤
      (4 * (s : ℝ)) ^ (2 * s) * (n : ℝ) ^ s * ∫ y, |f y| ^ (2 * s) ∂μ := by
  let q := 2 * s
  have hq : 0 < q := Nat.mul_pos (by norm_num) hs
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp [hs.ne', show 2 * s ≠ 0 from hq.ne']
  let g : Ω → ℝ := fun y => f y - ∫ z, f z ∂μ
  have hfL : MemLp f q μ := by simpa [q] using hL
  have hq₁ : 1 ≤ (q : ℝ≥0∞) := by exact_mod_cast (show 1 ≤ q from hq)
  have hg : MemLp g q μ := hfL.sub (memLp_const _)
  have hg₀ : ∫ y, g y ∂μ = 0 := by
    dsimp only [g]
    rw [integral_sub (hfL.integrable hq₁) (integrable_const _)]
    simp
  -- The triangle inequality and the bound on the mean control the norm after centering.
  have hmean : |∫ y, f y ∂μ| ≤ lpNorm f q μ := by
    simpa only [pow_one] using abs_integral_pow_le_lpNorm_pow hfL (show 1 ≤ q from hq)
  have hcenter : lpNorm g q μ ≤ 2 * lpNorm f q μ := by
    calc
      _ ≤ lpNorm f q μ + lpNorm (fun _ : Ω => ∫ y, f y ∂μ) q μ :=
        lpNorm_sub_le (g := fun _ : Ω => ∫ y, f y ∂μ) hfL hq₁
      _ = lpNorm f q μ + |∫ y, f y ∂μ| := by
        rw [lpNorm_const' (by exact_mod_cast hq.ne') (ENNReal.natCast_ne_top q),
          probReal_univ, Real.one_rpow, mul_one, Real.norm_eq_abs]
      _ ≤ _ := by linarith
  -- Bound the factorial by q^q and combine it with the centering factor 2^q.
  have hfac : (q.factorial : ℝ) ≤ (q : ℝ) ^ q := by exact_mod_cast Nat.factorial_le_pow q
  have hf₀ : 0 ≤ lpNorm f q μ := lpNorm_nonneg
  calc
    _ ≤ lpNorm g q μ ^ q * (n : ℝ) ^ s * q.factorial :=
      iid_centered_moment_factorial (s := s) hn hg hg₀
    _ ≤ (2 * lpNorm f q μ) ^ q * (n : ℝ) ^ s * (q : ℝ) ^ q :=
      mul_le_mul (mul_le_mul_of_nonneg_right (pow_le_pow_left₀ lpNorm_nonneg hcenter q)
        (by positivity)) hfac (by positivity) (by positivity)
    _ = ((q : ℝ) * 2) ^ q * (n : ℝ) ^ s * lpNorm f q μ ^ q := by
      simp only [mul_pow]
      ring
    _ = _ := by
      have hscale : (q : ℝ) * 2 = 4 * (s : ℝ) := by
        simp only [q, Nat.cast_mul, Nat.cast_ofNat]
        ring
      rw [hscale, lpNorm_pow_eq_abs_moment hq.ne' hf.aestronglyMeasurable]

/-- P72 Lemma 2, with the sample-size-independent constant in (4). -/
theorem iid_average_tail_even {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (f : Ω → ℝ) {s : ℕ} (hs : 0 < s) (hf : Measurable f) (hL : MemLp f (2 * (s : ℝ≥0∞)) μ)
    {t : ℝ} (ht : 0 < t) {n : ℕ} (hn : 0 < n) :
    (Measure.pi fun _ : Fin n => μ) {x | t ≤ |(∑ i, f (x i)) / n - ∫ y, f y ∂μ|} ≤
      ENNReal.ofReal (((4 * (s : ℝ)) ^ (2 * s) * ∫ y, |f y| ^ (2 * s) ∂μ) /
        (t ^ (2 * s) * (n : ℝ) ^ s)) := by
  sorry

variable {C : Type} [Fintype C] [Nonempty C] {T : ℕ}

/-- All fixed-threshold errors of a statistic on the innovation space have the profile rate. -/
def Tracks {V : Type*} [SeminormedAddCommGroup V] (T : ℕ)
    (X : (n : C → ℕ) → Seeds n T → V) (x : V) : Prop :=
  ∀ ε > (0 : ℝ), ∀ s : ℕ, ProfileBound s fun n =>
    Limits.weightLaw (outerWidth n) T {E | ε ≤ ‖X n E - x‖}

def linearAverage {k : ℕ} (n : C → ℕ) (c : C) (f : (Fin k → ℝ) → ℝ)
    (A : Fin k → Fin k → ℝ) (E : Seeds n T) : ℝ :=
  (∑ i : Fin (n c), f (mv A (prefixRows (n := n) k E (rowIndex n c i)))) / n c

/-- P72 (16) for one fixed PL witness on the rows of its own class. -/
theorem fixed_class_average_tracks {k : ℕ} (hk : k ≤ T) (c : C) (f : (Fin k → ℝ) → ℝ)
    {L : ℝ} {p : ℕ} (hf : Limits.PseudoLipschitz f L p) :
    Tracks T (fun n E => (∑ i : Fin (n c), f (prefixRows (n := n) k E (rowIndex n c i))) / n c)
      (∫ ξ, f ξ ∂stdPi k) := by
  sorry

/-- P72 Lemma 5, one class average with random linear row coefficients as in (22). -/
theorem class_average_tracks {k : ℕ} (hk : k ≤ T) (c : C)
    (A : (n : C → ℕ) → Seeds n T → Fin k → Fin k → ℝ) (A₀ : Fin k → Fin k → ℝ)
    (hA : Tracks T A A₀) (f : (Fin k → ℝ) → ℝ) {L : ℝ} {p : ℕ}
    (hf : Limits.PseudoLipschitz f L p) :
    Tracks T (fun n E => linearAverage n c f (A n E) E)
      (∫ ξ, f (mv A₀ ξ) ∂stdPi k) := by
  sorry

/-- Local continuity of the singular Cholesky recursion on its exact zero-pivot branch. -/
theorem chol_tracks {M : ℕ} (mat : ℕ → Fin M) (k : ℕ)
    (Γ : (n : C → ℕ) → Seeds n T → ℕ → ℕ → ℝ) (Γ₀ : ℕ → ℕ → ℝ)
    (hΓ : ∀ a ≤ k, ∀ b ≤ k, mat a = mat b →
      Tracks T (fun n E => Γ n E a b) (Γ₀ a b))
    (hz : ∀ u < k, mat u = mat k → cholRec mat Γ₀ u u = 0 →
      ∀ n : C → ℕ, (∀ c, 0 < n c) → ∀ᵐ E ∂Limits.weightLaw (outerWidth n) T,
        cholRec mat (Γ n E) u u = 0) (t : ℕ) :
    Tracks T (fun n E => cholRec mat (Γ n E) k t) (cholRec mat Γ₀ k t) := by
  sorry

end TensorEngine.VardimReal.Forward
