import Mathlib.MeasureTheory.Function.LpSeminorm.LpNorm
import TensorEngine.Proofs.Blocks.MqaG
import TensorEngine.Proofs.Programs.Outer.Vstat
import TensorEngine.Proofs.Programs.Univ.Lindeberg.Moment
import TensorEngine.Proofs.Programs.Univ.Markov
import TensorEngine.Proofs.VardimRate.Defs
import TensorEngine.Proofs.VardimRate.Resampling

open MeasureTheory Finset
open scoped NNReal ENNReal

noncomputable section

namespace TensorEngine.VardimReal.Forward

open Programs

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
    -- Evaluate the pointwise power before taking its norm.
    exact (integrable_norm_iff (hi.aestronglyMeasurable.pow (Univ.mult a i))).1
      (by simpa only [Pi.pow_apply, norm_pow] using hi.integrable_norm_pow')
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
  classical
  let m := ∫ y, f y ∂μ
  let S (x : Fin n → Ω) := ∑ i, (f (x i) - m)
  let P := Measure.pi fun _ : Fin n => μ
  have hnR : 0 < (n : ℝ) := by exact_mod_cast hn
  -- Expand pointwise subtraction and cast the natural exponent into ℝ≥0∞.
  have hcenter : MemLp (fun y => f y - m) ((2 * s : ℕ) : ℝ≥0∞) μ := by
    simpa only [Pi.sub_def, Nat.cast_mul, Nat.cast_ofNat] using hL.sub (memLp_const m)
  -- Pull each centered summand back along its measure-preserving coordinate projection.
  have hS : MemLp S ((2 * s : ℕ) : ℝ≥0∞) P :=
    memLp_finsetSum (f := fun i (x : Fin n → Ω) => f (x i) - m) univ fun i _ =>
      hcenter.comp_measurePreserving (measurePreserving_eval (fun _ : Fin n => μ) i)
  have hInt : Integrable (fun x => S x ^ (2 * s)) P := by
    simpa only [Real.norm_eq_abs, (even_two_mul s).pow_abs] using hS.integrable_norm_pow'
  -- Clear the positive sample size before raising the deviation to its even power.
  have hsub : {x : Fin n → Ω | t ≤ |(∑ i, f (x i)) / n - m|} ⊆
      {x | (t * n) ^ (2 * s) ≤ S x ^ (2 * s)} := by
    intro x hx
    have havg : (∑ i, f (x i)) / n - m = S x / n := by
      simp only [S, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ,
        Fintype.card_fin, nsmul_eq_mul]
      field_simp [hnR.ne'] <;> ring
    change t ≤ |(∑ i, f (x i)) / n - m| at hx
    rw [havg, abs_div, abs_of_pos hnR] at hx
    -- In the target event the even power removes the absolute value of the centered sum.
    change (t * (n : ℝ)) ^ (2 * s) ≤ S x ^ (2 * s)
    calc
      (t * (n : ℝ)) ^ (2 * s) ≤ |S x| ^ (2 * s) :=
        pow_le_pow_left₀ (mul_nonneg ht.le hnR.le) ((le_div_iff₀ hnR).mp hx) (2 * s)
      _ = S x ^ (2 * s) := (even_two_mul s).pow_abs (S x)
  have hnonneg (x : Fin n → Ω) : 0 ≤ S x ^ (2 * s) := (even_two_mul s).pow_nonneg _
  -- Markov costs (tn)^(2s), while the centered moment contributes only n^s.
  refine (measure_mono (μ := P) hsub).trans
    ((Univ.meas_ge_le_ofReal_integral hInt hnonneg (pow_pos (mul_pos ht hnR) (2 * s))).trans
      (ENNReal.ofReal_le_ofReal ?_))
  refine (div_le_div_of_nonneg_right (iid_centered_sum_even μ f hs hf hL n)
    (pow_nonneg (mul_nonneg ht.le hnR.le) (2 * s))).trans_eq ?_
  rw [mul_pow t (n : ℝ) (2 * s), show (n : ℝ) ^ (2 * s) = (n : ℝ) ^ s * (n : ℝ) ^ s by
    rw [two_mul, pow_add]]
  field_simp [hnR.ne', ht.ne'] <;> ring

variable {C : Type} [Fintype C] [Nonempty C] {T : ℕ}

/-- All fixed-threshold errors of a statistic on the innovation space have the profile rate. -/
def Tracks {V : Type*} [SeminormedAddCommGroup V] (T : ℕ)
    (X : (n : C → ℕ) → Seeds n T → V) (x : V) : Prop :=
  ∀ ε > (0 : ℝ), ∀ s : ℕ, ProfileBound s fun n =>
    Limits.weightLaw (outerWidth n) T {E | ε ≤ ‖X n E - x‖}

def linearAverage {k : ℕ} (n : C → ℕ) (c : C) (f : (Fin k → ℝ) → ℝ)
    (A : Fin k → Fin k → ℝ) (E : Seeds n T) : ℝ :=
  (∑ i : Fin (n c), f (mv A (prefixRows (n := n) k E (rowIndex n c i)))) / n c

/-- The class average of a fixed test of the first k innovation columns. -/
def rowAverage {k : ℕ} (n : C → ℕ) (c : C) (g : (Fin k → ℝ) → ℝ) (E : Seeds n T) : ℝ :=
  (∑ i : Fin (n c), g (prefixRows (n := n) k E (rowIndex n c i))) / n c

lemma memLp_nat_of_pl {k q : ℕ} (hq : 0 < q) {f : (Fin k → ℝ) → ℝ}
    {L : ℝ} {p : ℕ} (hf : Limits.PseudoLipschitz f L p) : MemLp f (q : ℝ≥0∞) (stdPi k) := by
  refine (integrable_norm_rpow_iff hf.continuous.aestronglyMeasurable
    (by exact_mod_cast hq.ne') (ENNReal.natCast_ne_top q)).1 ?_
  simp only [ENNReal.toReal_natCast, Real.rpow_natCast, Real.norm_eq_abs]
  -- The q-th power of the PL growth envelope is still a Gaussian-integrable polynomial bound.
  refine integrable_stdPi_of_growth (hf.continuous.abs.pow q).aestronglyMeasurable
    (C := (|f 0| + |L|) ^ q) (r := (p + 1) * q) fun x => ?_
  rw [abs_of_nonneg (pow_nonneg (abs_nonneg (f x)) q), pow_mul, ← mul_pow]
  exact pow_le_pow_left₀ (abs_nonneg _) (hf.growth x) q

omit [Fintype C] [Nonempty C] in
/-- The first k innovation columns of one N(0, I_T) row are N(0, I_k). -/
theorem prefix_measurePreserving {k : ℕ} (hk : k ≤ T) :
    MeasurePreserving (fun (x : Fin T → ℝ) (j : Fin k) => eg x j) (stdPi T) (stdPi k) := by
  -- On the selected columns, the zero-extended lookup agrees with ordinary restriction.
  have heq : (fun (x : Fin T → ℝ) (j : Fin k) => eg x j) = fun x j => x (Fin.castLE hk j) := by
    funext x j
    exact eg_of_lt x (Fin.castLE hk j)
  rw [heq]
  exact ⟨measurable_restrict_castLE hk, stdPi_map_castLE T k hk⟩

lemma classPrefix_measurePreserving {k : ℕ} (hk : k ≤ T) (n : C → ℕ) (c : C) :
    MeasurePreserving (fun (E : Seeds n T) (i : Fin (n c)) => prefixRows (n := n) k E (rowIndex n c i))
      (Limits.weightLaw (outerWidth n) T) (Limits.weightLaw (n c) k) := by
  -- Selecting distinct rows preserves their product law.
  have hwidth : n c ≤ outerWidth n := Finset.le_sup (mem_univ c)
  have hrows : MeasurePreserving (fun (E : Seeds n T) (i : Fin (n c)) => E (rowIndex n c i))
      (Limits.weightLaw (outerWidth n) T) (Limits.weightLaw (n c) T) :=
    ⟨measurable_pi_iff.2 fun i => measurable_pi_apply (rowIndex n c i),
      Blocks.pi_map_inj (stdPi T) (e := rowIndex n c) (Fin.castLE_injective hwidth)⟩
  exact (measurePreserving_pi (fun _ : Fin (n c) => stdPi T) (fun _ => stdPi k)
    (f := fun _ x j => eg x j) (fun _ => prefix_measurePreserving hk)).comp hrows

/-- P72 (16) for one fixed PL witness on the rows of its own class. -/
theorem fixed_class_average_tracks {k : ℕ} (hk : k ≤ T) (c : C) (f : (Fin k → ℝ) → ℝ)
    {L : ℝ} {p : ℕ} (hf : Limits.PseudoLipschitz f L p) :
    Tracks T (fun n E => (∑ i : Fin (n c), f (prefixRows (n := n) k E (rowIndex n c i))) / n c)
      (∫ ξ, f ξ ∂stdPi k) := by
  classical
  intro ε hε s
  by_cases hs : s = 0
  · subst s
    refine ⟨1, fun n _ => ?_⟩
    simp only [pow_zero, mul_one, ENNReal.coe_one]
    exact prob_le_one
  have hs' : 0 < s := Nat.pos_of_ne_zero hs
  have hL : MemLp f (2 * (s : ℝ≥0∞)) (stdPi k) := by
    simpa only [Nat.cast_mul, Nat.cast_ofNat] using memLp_nat_of_pl (by positivity : 0 < 2 * s) hf
  let K := ((4 * (s : ℝ)) ^ (2 * s) * ∫ ξ, |f ξ| ^ (2 * s) ∂stdPi k) / ε ^ (2 * s)
  refine ⟨K.toNNReal, fun n hn => ?_⟩
  let bad := {X : Fin (n c) → Fin k → ℝ | ε ≤ |(∑ i, f (X i)) / n c - ∫ ξ, f ξ ∂stdPi k|}
  have hm : Measurable (fun X : Fin (n c) → Fin k → ℝ => ∑ i, f (X i)) :=
    Finset.measurable_sum univ fun i _ => hf.continuous.measurable.comp (measurable_pi_apply i)
  have hbad : MeasurableSet bad := measurableSet_le measurable_const (((hm.div_const _).sub_const _).abs)
  -- Transport the deviation event to an iid sample of exactly the class width.
  simp only [Real.norm_eq_abs]
  change Limits.weightLaw (outerWidth n) T
    ((fun (E : Seeds n T) i => prefixRows (n := n) k E (rowIndex n c i)) ⁻¹' bad) ≤ _
  rw [(classPrefix_measurePreserving hk n c).measure_preimage hbad.nullMeasurableSet]
  refine (iid_average_tail_even (stdPi k) f hs' hf.continuous.measurable hL hε (hn c)).trans ?_
  -- Replacing the class width by the minimum gives one constant for every profile.
  rw [← div_div]
  change ENNReal.ofReal (K / (n c : ℝ) ^ s) ≤ ENNReal.ofReal K * _
  have hnc : 0 < (n c : ℝ) := by exact_mod_cast hn c
  rw [ENNReal.ofReal_div_of_pos (pow_pos hnc s), ENNReal.ofReal_pow hnc.le, ENNReal.ofReal_natCast,
    div_eq_mul_inv, ENNReal.inv_pow]
  have hmin : minDim n ≤ n c := Finset.inf'_le n (mem_univ c)
  exact mul_le_mul_right (pow_le_pow_left' (ENNReal.inv_le_inv.2 (Nat.cast_le.2 hmin)) s) _

/-- A fixed polynomial envelope controls coefficient perturbations on the reference unit ball. -/
lemma linear_test_envelope {k : ℕ} (A₀ : Fin k → Fin k → ℝ)
    {f : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : Limits.PseudoLipschitz f L p) :
    ∃ (w : (Fin k → ℝ) → ℝ) (Lw : ℝ), Limits.PseudoLipschitz w Lw p ∧
      ∀ (D : Fin k → Fin k → ℝ) (u : Fin k → ℝ), ‖D - A₀‖ ≤ 1 →
        |f (mv D u) - f (mv A₀ u)| ≤ ‖D - A₀‖ * w u := by
  -- Bound the sup norm of any matrix-vector product by k times the matrix and vector norms.
  have hmv (Λ : Fin k → Fin k → ℝ) (u : Fin k → ℝ) : ‖mv Λ u‖ ≤ k * ‖Λ‖ * ‖u‖ := by
    refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun a => ?_
    calc
      ‖mv Λ u a‖ ≤ ∑ b, ‖Λ a b * u b‖ := norm_sum_le _ _
      _ ≤ ∑ _b : Fin k, ‖Λ‖ * ‖u‖ := sum_le_sum fun b _ => by
        rw [norm_mul]
        exact mul_le_mul ((norm_le_pi_norm (Λ a) b).trans (norm_le_pi_norm Λ a)) (norm_le_pi_norm u b)
          (norm_nonneg _) (norm_nonneg _)
      _ = k * ‖Λ‖ * ‖u‖ := by
        rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_assoc]
  let R : ℝ := k * (‖A₀‖ + 1)
  have hR : 0 ≤ R := mul_nonneg (Nat.cast_nonneg k) (by positivity)
  let H : ℝ := |L| * k * (1 + 2 * R) ^ p
  let w (u : Fin k → ℝ) : ℝ := H * (1 + ‖u‖) ^ (p + 1)
  refine ⟨w, _, (Limits.pseudoLipschitz_one_add_norm_pow (k := k) p).const_mul H, fun D u hD => ?_⟩
  have hDn : ‖D‖ ≤ ‖A₀‖ + 1 := by linarith [norm_sub_norm_le D A₀]
  have h1 : ‖mv D u‖ ≤ R * ‖u‖ :=
    (hmv D u).trans (mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_left hDn (Nat.cast_nonneg k)) (norm_nonneg u))
  have h2 : ‖mv A₀ u‖ ≤ R * ‖u‖ :=
    (hmv A₀ u).trans (mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_left (by linarith : ‖A₀‖ ≤ ‖A₀‖ + 1) (Nat.cast_nonneg k)) (norm_nonneg u))
  have h3 : ‖mv D u - mv A₀ u‖ ≤ k * ‖D - A₀‖ * (1 + ‖u‖) := by
    rw [mv_sub_left]
    exact (hmv (D - A₀) u).trans (mul_le_mul_of_nonneg_left (by linarith) (by positivity))
  have hb1 : 1 + ‖mv D u‖ + ‖mv A₀ u‖ ≤ (1 + 2 * R) * (1 + ‖u‖) := by
    nlinarith [norm_nonneg u]
  calc
    |f (mv D u) - f (mv A₀ u)| ≤ |L| * (1 + ‖mv D u‖ + ‖mv A₀ u‖) ^ p * ‖mv D u - mv A₀ u‖ :=
      hf.abs_const (mv D u) (mv A₀ u)
    _ ≤ |L| * ((1 + 2 * R) * (1 + ‖u‖)) ^ p * (k * ‖D - A₀‖ * (1 + ‖u‖)) := by gcongr
    _ = ‖D - A₀‖ * w u := by
      dsimp only [w, H]
      rw [mul_pow]
      ring

open Filter Topology

omit [Nonempty C] in
/-- Pathwise step for linear row coefficients: converging coefficients and two fixed averages, any filter. -/
theorem linearAverage_tendsto {ι : Type*} {l : Filter ι} {k : ℕ} (c : C) (n : ι → C → ℕ)
    (E : (z : ι) → Seeds (n z) T) {Λ : ι → Fin k → Fin k → ℝ} {A₀ : Fin k → Fin k → ℝ}
    {f w : (Fin k → ℝ) → ℝ} {a b : ℝ}
    (hrow : ∀ D u, ‖D - A₀‖ ≤ 1 → |f (mv D u) - f (mv A₀ u)| ≤ ‖D - A₀‖ * w u)
    (hΛ : Tendsto Λ l (𝓝 A₀)) (hw : Tendsto (fun z => rowAverage (n z) c w (E z)) l (𝓝 b))
    (hf : Tendsto (fun z => rowAverage (n z) c (fun u => f (mv A₀ u)) (E z)) l (𝓝 a)) :
    Tendsto (fun z => linearAverage (n z) c f (Λ z) (E z)) l (𝓝 a) := by
  refine Metric.tendsto_nhds.2 fun ε hε => ?_
  -- Reserve half the tolerance for moving the coefficients while the envelope average is bounded.
  let δ := min 1 ((ε / 2) / (|b| + 1))
  have hb : 0 < |b| + 1 := by positivity
  have hδ : 0 < δ := lt_min one_pos (div_pos (half_pos hε) hb)
  have hbudget : δ * (|b| + 1) ≤ ε / 2 := (le_div_iff₀ hb).mp (min_le_right _ _)
  filter_upwards [Metric.tendsto_nhds.1 hΛ δ hδ, Metric.tendsto_nhds.1 hw 1 one_pos,
    Metric.tendsto_nhds.1 hf (ε / 2) (half_pos hε)] with z hcoeff hwavg hfavg
  rw [dist_eq_norm] at hcoeff
  rw [Real.dist_eq] at hwavg hfavg ⊢
  let row (i : Fin (n z c)) := prefixRows (n := n z) k (E z) (rowIndex (n z) c i)
  have hupper : rowAverage (n z) c w (E z) ≤ |b| + 1 := by linarith [(abs_lt.mp hwavg).2, le_abs_self b]
  have hdiff : |linearAverage (n z) c f (Λ z) (E z) - rowAverage (n z) c (fun u => f (mv A₀ u)) (E z)| ≤
      ε / 2 := by
    calc
      _ ≤ ‖Λ z - A₀‖ * rowAverage (n z) c w (E z) :=
        Outer.avg_sub_le_mul (fun i => f (mv (Λ z) (row i))) (fun i => f (mv A₀ (row i)))
          (fun i => w (row i)) (fun i => hrow _ _ (hcoeff.le.trans (min_le_left _ _)))
      _ ≤ ‖Λ z - A₀‖ * (|b| + 1) := mul_le_mul_of_nonneg_left hupper (norm_nonneg _)
      _ ≤ δ * (|b| + 1) := mul_le_mul_of_nonneg_right hcoeff.le hb.le
      _ ≤ ε / 2 := hbudget
  have h1 := abs_sub_lt_iff.mp hfavg
  have h2 := abs_le.mp hdiff
  rw [abs_sub_lt_iff]
  constructor <;> linarith [h1.1, h1.2, h2.1, h2.2]

/-- Events whose complements' masses obey one bound up to a constant form a filter. -/
theorem exists_bound_filter {Z J : Type*} (valid : J → Prop) (w : J → ℝ≥0∞) (mass : J → Set Z → ℝ≥0∞)
    (hempty : ∀ j, mass j ∅ = 0) (hmono : ∀ j ⦃U V : Set Z⦄, U ⊆ V → mass j U ≤ mass j V)
    (hunion : ∀ j U V, mass j (U ∪ V) ≤ mass j U + mass j V) :
    ∃ l : Filter Z, ∀ p : Z → Prop,
      (∀ᶠ z in l, p z) ↔ ∃ K : ℝ≥0, ∀ j, valid j → mass j {z | ¬ p z} ≤ K * w j := by
  refine ⟨Filter.comk (fun U => ∃ K : ℝ≥0, ∀ j, valid j → mass j U ≤ K * w j) ⟨0, fun j _ => by simp [hempty j]⟩
    (fun V ⟨K, hK⟩ U hUV => ⟨K, fun j hj => (hmono j hUV).trans (hK j hj)⟩) (fun U ⟨K, hK⟩ V ⟨K', hK'⟩ => ?_),
    fun _ => Iff.rfl⟩
  -- The same weight multiplies both constants in the union bound.
  exact ⟨K + K', fun j hj => (hunion j U V).trans
    (by simpa only [ENNReal.coe_add, add_mul] using add_le_add (hK j hj) (hK' j hj))⟩

/-- At fixed order, events whose complements have the profile bound form a filter. -/
private lemma exists_profile_filter (s : ℕ) :
    ∃ l : Filter (Σ n : C → ℕ, Seeds n T), ∀ p : (Σ n : C → ℕ, Seeds n T) → Prop,
      (∀ᶠ z in l, p z) ↔ ProfileBound s (fun n =>
        Limits.weightLaw (outerWidth n) T {E | ¬ p ⟨n, E⟩}) := by
  refine exists_bound_filter (fun n : C → ℕ => ∀ c, 0 < n c) (fun n => ((minDim n : ℝ≥0∞)⁻¹) ^ s)
    (fun n (U : Set (Σ n : C → ℕ, Seeds n T)) => Limits.weightLaw (outerWidth n) T {E : Seeds n T | Sigma.mk n E ∈ U})
    (fun _ => by simp) (fun _ _ _ h => measure_mono fun _ hE => ?_) (fun _ _ _ => measure_union_le _ _)
  exact h hE

/-- A tracked statistic converges along each fixed-order profile filter. -/
theorem Tracks.tendsto {V : Type*} [SeminormedAddCommGroup V] {X : (n : C → ℕ) → Seeds n T → V} {x : V}
    (hX : Tracks T X x) {s : ℕ} {l : Filter (Σ n : C → ℕ, Seeds n T)}
    (hl : ∀ p : (Σ n : C → ℕ, Seeds n T) → Prop,
      (∀ᶠ z in l, p z) ↔ ProfileBound s (fun n => Limits.weightLaw (outerWidth n) T {E | ¬ p ⟨n, E⟩})) :
    Tendsto (fun z => X z.1 z.2) l (𝓝 x) :=
  Metric.tendsto_nhds.mpr fun δ hδ => (hl _).2 (by simpa only [dist_eq_norm, not_lt] using hX δ hδ s)

/-- Convergence along every fixed-order profile filter is profile tracking. -/
theorem tracks_of_tendsto {V : Type*} [SeminormedAddCommGroup V] {X : (n : C → ℕ) → Seeds n T → V} {x : V}
    (h : ∀ (s : ℕ) (l : Filter (Σ n : C → ℕ, Seeds n T)), (∀ p : (Σ n : C → ℕ, Seeds n T) → Prop,
      (∀ᶠ z in l, p z) ↔ ProfileBound s (fun n => Limits.weightLaw (outerWidth n) T {E | ¬ p ⟨n, E⟩})) →
        Tendsto (fun z => X z.1 z.2) l (𝓝 x)) :
    Tracks T X x := by
  intro ε hε s
  obtain ⟨l, hl⟩ := exists_profile_filter (C := C) (T := T) s
  simpa only [dist_eq_norm, not_lt] using (hl _).1 (Metric.tendsto_nhds.mp (h s l hl) ε hε)

/-- One class average with random linear row coefficients tracks its Gaussian limit. -/
theorem class_average_tracks {k : ℕ} (hk : k ≤ T) (c : C)
    (A : (n : C → ℕ) → Seeds n T → Fin k → Fin k → ℝ) (A₀ : Fin k → Fin k → ℝ)
    (hA : Tracks T A A₀) (f : (Fin k → ℝ) → ℝ) {L : ℝ} {p : ℕ}
    (hf : Limits.PseudoLipschitz f L p) :
    Tracks T (fun n E => linearAverage n c f (A n E) E)
      (∫ ξ, f (mv A₀ ξ) ∂stdPi k) := by
  obtain ⟨w, Lw, hw, hrow⟩ := linear_test_envelope A₀ hf
  refine tracks_of_tendsto fun s l hl => ?_
  have hw' : Tendsto (fun z : Σ n : C → ℕ, Seeds n T => rowAverage z.1 c w z.2) l
      (𝓝 (∫ ξ, w ξ ∂stdPi k)) := (fixed_class_average_tracks hk c w hw).tendsto hl
  have hf' : Tendsto (fun z : Σ n : C → ℕ, Seeds n T => rowAverage z.1 c (fun u => f (mv A₀ u)) z.2) l
      (𝓝 (∫ ξ, f (mv A₀ ξ) ∂stdPi k)) :=
    (fixed_class_average_tracks hk c _ (Programs.PseudoLipschitz.comp_mv hf A₀)).tendsto hl
  exact linearAverage_tendsto (ι := Σ n : C → ℕ, Seeds n T) (Λ := fun z => A z.1 z.2) c (fun z => z.1)
    (fun z => z.2) hrow (hA.tendsto hl) hw' hf'

/-- Local continuity of the singular Cholesky recursion on its exact zero-pivot branch, along any filter. -/
theorem cholRec_tendsto {M : ℕ} (mat : ℕ → Fin M) (k : ℕ) {ι : Type*} {l : Filter ι}
    (G : ι → ℕ → ℕ → ℝ) (Γ₀ : ℕ → ℕ → ℝ)
    (gram : ∀ a ≤ k, ∀ b ≤ k, mat a = mat b → Tendsto (fun z => G z a b) l (𝓝 (Γ₀ a b)))
    (pivot : ∀ u < k, mat u = mat k → cholRec mat Γ₀ u u = 0 → ∀ᶠ z in l, cholRec mat (G z) u u = 0)
    (t : ℕ) : Tendsto (fun z => cholRec mat (G z) k t) l (𝓝 (cholRec mat Γ₀ k t)) := by
  classical
  -- Earlier rows are needed only for the queried matrix, earlier columns within each row.
  have row : ∀ a, a ≤ k → mat a = mat k → ∀ b,
      Tendsto (fun z => cholRec mat (G z) a b) l (𝓝 (cholRec mat Γ₀ a b)) := by
    intro a
    induction a using Nat.strong_induction_on with
    | _ a iha =>
    intro ha hma b
    induction b using Nat.strong_induction_on with
    | _ b ihb =>
    rcases lt_trichotomy b a with hba | heq | hab
    · by_cases hm : mat b = mat a
      · have hbk : b < k := lt_of_lt_of_le hba ha
        have hmb : mat b = mat k := hm.trans hma
        simp only [fun B => cholRec_lt_same mat B hba hm]
        by_cases h0 : cholRec mat Γ₀ b b = 0
        · -- On the exact zero-pivot event, the entire quotient vanishes.
          rw [h0, div_zero]
          apply tendsto_const_nhds.congr'
          filter_upwards [pivot b hbk hmb h0] with z hz'
          rw [hz', div_zero]
        · -- Division is continuous at the nonzero reference pivot.
          refine ((gram a ha b hbk.le hm.symm).sub ?_).div (iha b hba hbk.le hmb b) h0
          refine tendsto_finsetSum (f := fun (j : Fin b) z => if mat j = mat a then
            cholRec mat (G z) b j * cholRec mat (G z) a j else 0) univ fun j _ => ?_
          by_cases hj : mat (j : ℕ) = mat a
          · simp only [hj, ite_true]
            exact (iha b hba hbk.le hmb j).mul (ihb j j.isLt)
          · simp only [hj, ite_false]
            exact tendsto_const_nhds
      · simp only [fun B => cholRec_lt_ne mat B hba hm]
        exact tendsto_const_nhds
    · subst b
      -- The diagonal uses the continuous real square root, including at zero.
      simp only [fun B => cholRec_diag mat B a]
      refine ((gram a ha a ha rfl).sub ?_).sqrt
      refine tendsto_finsetSum (f := fun (j : Fin a) z => if mat j = mat a then
        cholRec mat (G z) a j ^ 2 else 0) univ fun j _ => ?_
      by_cases hj : mat (j : ℕ) = mat a
      · simp only [hj, ite_true]
        exact (ihb j j.isLt).pow 2
      · simp only [hj, ite_false]
        exact tendsto_const_nhds
    · simp only [fun B => cholRec_gt mat B hab]
      exact tendsto_const_nhds
  exact row k le_rfl rfl t

end TensorEngine.VardimReal.Forward
