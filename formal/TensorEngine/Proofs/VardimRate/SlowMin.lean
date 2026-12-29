import Mathlib.Analysis.Complex.ExponentialBounds
import TensorEngine.Proofs.Programs.Measurable.Controlled
import TensorEngine.Proofs.VardimRate.Initial

/-! The slow-minimum counterexample uses fresh matrices at distinct profiles with logarithmic output width. -/

open Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimRate

open VardimReal

/-- The rectangular ones-input program, with the orientation of its single use selectable. -/
def onesMatmulSpec (tr : Bool) : Spec Bool :=
  { witnessSpec with tr := fun _ => tr }

/-- The linear test reads the only G-var in its output class. -/
def onesMatmulAverage (tr : Bool) (n : Bool → ℕ) (W : WIdx (onesMatmulSpec tr) n → ℝ) : ℝ :=
  empiricalAverage (onesMatmulSpec tr) n (execute (onesMatmulSpec tr) n W 1)
    ((onesMatmulSpec tr).outputClass 0) (fun u => u 0)

theorem controlled_coordinate {d : ℕ} (i : Fin d) :
    Programs.Measurable.Controlled (fun u : Fin d → ℝ => u i) := by
  apply Programs.Measurable.controlled_norm.of_abs_le
  intro u
  simpa only [abs_norm, Real.norm_eq_abs] using norm_le_pi_norm u i

/-- The ones vector is the constant nonlinearity of a genuine standard Gaussian input G-var. -/
def slowMinInputs : GaussianInputs Bool where
  d := 1
  cls := fun _ => false
  mean := 0
  loading := 1

/-- The forward witness and its native test meet TP1's controlled-growth assumptions. -/
theorem slowMin_forward_controlled :
    (∀ k, witnessSpec.tr k = false) ∧
    Programs.Measurable.Controlled (fun _ : Fin 1 → ℝ => (1 : ℝ)) ∧
    Programs.Measurable.Controlled (fun u : Fin 2 → ℝ => u 1) :=
  ⟨fun _ => rfl, Programs.Measurable.controlled_const 1, controlled_coordinate 1⟩

private lemma sum_onesMatmul_entries (tr : Bool) (n : Bool → ℕ) (f : WIdx (onesMatmulSpec tr) n → ℝ) :
    (∑ a, f a) =
      ∑ i : Fin (n true), ∑ j : Fin (n false), f ⟨(onesMatmulSpec tr).mat 0, i, j⟩ := by
  -- Expose the singleton matrix index and its row and column types for the sum lemmas.
  let entry : (Σ _ : Fin 1, Fin (n true) × Fin (n false)) → ℝ := f
  change (∑ a, entry a) = ∑ i : Fin (n true), ∑ j : Fin (n false), entry ⟨0, i, j⟩
  rw [Fintype.sum_sigma, Fin.sum_univ_one, Fintype.sum_prod_type]

/-- In either orientation each raw matrix entry contributes once with the original fan-in factor. -/
theorem onesMatmulAverage_eq_sum (tr : Bool) (n : Bool → ℕ) (W : WIdx (onesMatmulSpec tr) n → ℝ) :
    onesMatmulAverage tr n W =
      ∑ a, W a * (factor (onesMatmulSpec tr) n ((onesMatmulSpec tr).mat 0) /
        n ((onesMatmulSpec tr).outputClass 0)) := by
  rw [← Finset.sum_mul, sum_onesMatmul_entries tr n W]
  cases tr with
  | false =>
    -- The only history entry is the forward output, with gain and input both one.
    change (∑ i : Fin (n true), Programs.eg (Ops.linear (m := n true) (n := n false)
      (factor (onesMatmulSpec false) n ((onesMatmulSpec false).mat 0))
      (fun r s => W ⟨(onesMatmulSpec false).mat 0, r, s⟩) (fun _ => (1 : ℝ) * 1)) i) /
        (n true : ℝ) =
      _ * (factor (onesMatmulSpec false) n ((onesMatmulSpec false).mat 0) / (n true : ℝ))
    simp only [Programs.eg_of_lt, Ops.linear_apply, mul_one]
    rw [← Finset.sum_mul, mul_div_assoc]
  | true =>
    -- The transpose sums each column first, so exchange the sums to recover row order.
    change (∑ j : Fin (n false), Programs.eg (Ops.linearT (m := n true) (n := n false)
      (factor (onesMatmulSpec true) n ((onesMatmulSpec true).mat 0))
      (fun r s => W ⟨(onesMatmulSpec true).mat 0, r, s⟩) (fun _ => (1 : ℝ) * 1)) j) /
        (n false : ℝ) =
      _ * (factor (onesMatmulSpec true) n ((onesMatmulSpec true).mat 0) / (n false : ℝ))
    simp only [Programs.eg_of_lt, Ops.linearT_apply, one_mul]
    rw [← Finset.sum_mul, Finset.sum_comm, mul_div_assoc]

/-- With s columns and t rows the average has variance 1/t forward and t/s² transposed. -/
theorem onesMatmulAverage_law (tr : Bool) (n : Bool → ℕ) (hn : ∀ c, 0 < n c) :
    MeasurePreserving (onesMatmulAverage tr n) (law (onesMatmulSpec tr) n)
      (gaussianReal 0 (if tr then (n true : ℝ) / (n false : ℝ) ^ 2 else (n true : ℝ)⁻¹).toNNReal) := by
  let c : ℝ := factor (onesMatmulSpec tr) n ((onesMatmulSpec tr).mat 0) /
    n ((onesMatmulSpec tr).outputClass 0)
  have havg : onesMatmulAverage tr n = fun W => ∑ a, W a * c :=
    funext (onesMatmulAverage_eq_sum tr n)
  -- Squaring the common coefficient exposes the original fan-in in both orientations.
  have hc : c ^ 2 = (1 / (n false : ℝ)) / (n ((onesMatmulSpec tr).outputClass 0) : ℝ) ^ 2 := by
    change ((1 / Real.sqrt (n false)) / (n ((onesMatmulSpec tr).outputClass 0) : ℝ)) ^ 2 = _
    rw [div_pow, div_pow, one_pow, Real.sq_sqrt (Nat.cast_nonneg _)]
  have hs : (n false : ℝ) ≠ 0 := by exact_mod_cast (hn false).ne'
  have hvar : (∑ _ : WIdx (onesMatmulSpec tr) n, c ^ 2) =
      if tr then (n true : ℝ) / (n false : ℝ) ^ 2 else (n true : ℝ)⁻¹ := by
    calc
      -- Each row contains one copy of the squared coefficient per column.
      _ = (n true : ℝ) * ((n false : ℝ) * c ^ 2) := by
        rw [sum_onesMatmul_entries tr n (fun _ => c ^ 2)]
        simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      _ = (n true : ℝ) / (n ((onesMatmulSpec tr).outputClass 0) : ℝ) ^ 2 := by
        rw [hc, ← mul_div_assoc (n false : ℝ), mul_one_div_cancel hs, ← mul_div_assoc, mul_one]
      _ = _ := by
        cases tr with
        | false =>
          change (n true : ℝ) / (n true : ℝ) ^ 2 = (n true : ℝ)⁻¹
          rw [pow_two, div_self_mul_self']
        | true => rfl
  -- Apply the finite Gaussian linear-form law to the executed average.
  rw [havg, ← hvar]
  exact ⟨by fun_prop, Programs.Stab.map_sum_gaussian (fun _ : WIdx (onesMatmulSpec tr) n => c)⟩

/-- The first output has only its centred Gaussian hat in the VarDim recursion. -/
theorem first_output_realLimit_coord {C : Type} [DecidableEq C] (S : Spec C) (ρ : C → ℝ) :
    S.realLimit (T := 1) ρ (S.outputClass 0) (fun u => u 0) = 0 := by
  let A : Matrix (Fin 1) (Fin 1) ℝ := (S.stage ρ 1).hatCov 1
  let p : EuclideanSpace ℝ (Fin 1) →L[ℝ] ℝ := EuclideanSpace.proj (0 : Fin 1)
  -- The first instruction has no history, so its correction is an empty sum.
  have hrow (h : EuclideanSpace ℝ (Fin 1)) : S.realRow ρ 1 (S.outputClass 0) h 0 = p h := by
    change (if S.outputClass 0 = S.outputClass 0 then
      S.row (S.stage ρ 1).coef (padHats h) 1 (Fin.last 0) else 0) = h (0 : Fin 1)
    rw [ite_eq_left rfl, Spec.row, Fin.snoc_last, Fin.sum_univ_zero, add_zero, padHats,
      dite_eq_left Nat.zero_lt_one]
    -- The index constructed by padding is the same zero coordinate as the projection.
    rw [Fin.zero_eta (n := 0)]
  have hint : Integrable (fun h : EuclideanSpace ℝ (Fin 1) => h) (multivariateGaussian 0 A) :=
    IsGaussian.integrable_id
  change (∫ h, S.realRow ρ 1 (S.outputClass 0) h 0 ∂multivariateGaussian 0 A) = 0
  calc
    (∫ h, S.realRow ρ 1 (S.outputClass 0) h 0 ∂multivariateGaussian 0 A) =
        ∫ h, p h ∂multivariateGaussian 0 A := integral_congr_ae (Eventually.of_forall hrow)
    -- Project the mean of the whole Gaussian vector.
    _ = p (∫ h, h ∂multivariateGaussian 0 A) := p.integral_comp_comm hint
    _ = 0 := by rw [integral_id_multivariateGaussian, map_zero]

/-- Experiment k uses m = k + 3, with m columns and ⌊log m⌋ rows. -/
def slowMinProfile (k : ℕ) (c : Bool) : ℕ :=
  if c then ⌊Real.log (↑(k + 3) : ℝ)⌋₊ else k + 3

theorem slowMinProfile_pos (k : ℕ) (c : Bool) : 0 < slowMinProfile k c := by
  cases c
  · change 0 < k + 3
    omega
  · change 0 < ⌊Real.log (↑(k + 3) : ℝ)⌋₊
    have hm : (3 : ℝ) ≤ (↑(k + 3) : ℝ) := by
      exact_mod_cast (Nat.le_add_left 3 k)
    have hm_pos : 0 < (↑(k + 3) : ℝ) := lt_of_lt_of_le (by norm_num : (0 : ℝ) < 3) hm
    -- Since exp 1 < 3, the logarithm is at least one before flooring.
    exact Nat.floor_pos.2 ((Real.le_log_iff_exp_le hm_pos).2 (Real.exp_one_lt_three.le.trans hm))

theorem slowMin_tested_width_strictMono : StrictMono (fun k => slowMinProfile k false) :=
  fun _ _ h => Nat.add_lt_add_right h 3

theorem slowMin_min_tendsto :
    Tendsto (fun k => min (slowMinProfile k false) (slowMinProfile k true)) atTop atTop := by
  have hcols : Tendsto (fun k : ℕ => k + 3) atTop atTop := tendsto_add_atTop_nat 3
  have hcast : Tendsto (fun n : ℕ => (n : ℝ)) atTop atTop := tendsto_natCast_atTop_atTop
  -- The cast, logarithm and floor each preserve divergence to atTop.
  have hlog : Tendsto (fun k : ℕ => Real.log (↑(k + 3) : ℝ)) atTop atTop :=
    Real.tendsto_log_atTop.comp (hcast.comp hcols)
  have hrows : Tendsto (fun k : ℕ => ⌊Real.log (↑(k + 3) : ℝ)⌋₊) atTop atTop :=
    (tendsto_nat_floor_atTop (α := ℝ)).comp hlog
  exact tendsto_inf_atTop atTop hcols hrows

/-- TP1 [L:4104] draws the initial rows and all matrices afresh at every width. -/
abbrev slowMinProduct (S : Spec Bool) :=
  Measure.infinitePi fun k => slowMinInputs.inputLaw S (slowMinProfile k)

/-- The exact marginal, before coupling across widths. -/
theorem slowMin_average_law (k : ℕ) :
    MeasurePreserving (onesMatmulAverage false (slowMinProfile k)) (law witnessSpec (slowMinProfile k))
      (gaussianReal 0 ((slowMinProfile k true : ℝ)⁻¹).toNNReal) :=
  onesMatmulAverage_law false (slowMinProfile k) (slowMinProfile_pos k)

/-- Integrating on [t, t + 1/t] and its reflection gives the two-sided marginal bound. -/
theorem stdGaussian_abs_tail_lower (t : ℝ) (ht : 1 ≤ t) :
    ENNReal.ofReal (2 * Real.exp (-(3 : ℝ) / 2) / Real.sqrt (2 * Real.pi) *
      Real.exp (-t ^ 2 / 2) / t) ≤ gaussianReal 0 1 {z : ℝ | t ≤ |z|} := by
  let u := t + t⁻¹
  let s := Set.Ioo (-u) (-t) ∪ Set.Ioo t u
  have ht0 : 0 < t := zero_lt_one.trans_le ht
  have htu : t ≤ u := le_add_of_nonneg_right (inv_nonneg.mpr ht0.le)
  -- Expanding (t + 1/t)² adds 2 + 1/t², which is at most 3.
  have hu2 : u ^ 2 ≤ t ^ 2 + 3 := by
    have hi : (t⁻¹) ^ 2 ≤ 1 ^ 2 :=
      pow_le_pow_left₀ (inv_nonneg.mpr ht0.le) (inv_le_one_of_one_le₀ ht) 2
    dsimp only [u]
    nlinarith only [hi, mul_inv_cancel₀ ht0.ne']
  have hs : ∀ x ∈ s, t ≤ |x| ∧ |x| ≤ u := by
    intro x hx
    rcases hx with hx | hx
    · rw [abs_of_nonpos (hx.2.le.trans (neg_nonpos.mpr ht0.le))]
      exact ⟨by linarith [hx.2], by linarith [hx.1]⟩
    · rw [abs_of_nonneg (ht0.le.trans hx.1.le)]
      exact ⟨hx.1.le, hx.2.le⟩
  -- Each of the two disjoint intervals contributes its full length.
  have hdis : Disjoint (Set.Ioo (-u) (-t)) (Set.Ioo t u) := by
    refine Set.disjoint_left.mpr fun x hx hy => ?_
    linarith [hx.2, hy.1]
  have hvol : volume s = ENNReal.ofReal (2 * t⁻¹) := by
    change volume (Set.Ioo (-u) (-t) ∪ Set.Ioo t u) = _
    rw [measure_union hdis measurableSet_Ioo]
    simp only [Real.volume_Ioo]
    rw [← ENNReal.ofReal_add (sub_nonneg.mpr (neg_le_neg htu)) (sub_nonneg.mpr htu)]
    apply congrArg ENNReal.ofReal
    dsimp only [u]
    ring
  let c := (Real.sqrt (2 * Real.pi))⁻¹ * (Real.exp (-(3 : ℝ) / 2) * Real.exp (-t ^ 2 / 2))
  -- The same density lower bound holds on both intervals because the exponent uses x².
  have hpdf (x : ℝ) (hx : x ∈ s) : c ≤ gaussianPDFReal 0 1 x := by
    have hx2 : x ^ 2 ≤ t ^ 2 + 3 := calc
      x ^ 2 = |x| ^ 2 := (sq_abs x).symm
      _ ≤ u ^ 2 := pow_le_pow_left₀ (abs_nonneg x) (hs x hx).2 2
      _ ≤ _ := hu2
    dsimp only [c]
    rw [← Real.exp_add, gaussianPDFReal_def]
    simp only [NNReal.coe_one, mul_one, sub_zero]
    exact mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (by linarith only [hx2])) (by positivity)
  have hc : 0 ≤ c := by
    dsimp only [c]
    positivity
  calc
    ENNReal.ofReal (2 * Real.exp (-(3 : ℝ) / 2) / Real.sqrt (2 * Real.pi) *
        Real.exp (-t ^ 2 / 2) / t) = ∫⁻ _ in s, ENNReal.ofReal c := by
      rw [setLIntegral_const, hvol, ← ENNReal.ofReal_mul hc]
      apply congrArg ENNReal.ofReal
      dsimp only [c]
      simp only [div_eq_mul_inv]
      ring
    _ ≤ ∫⁻ x in s, gaussianPDF 0 1 x := by
      refine setLIntegral_mono' (measurableSet_Ioo.union measurableSet_Ioo) fun x hx => ?_
      rw [gaussianPDF_def]
      exact ENNReal.ofReal_le_ofReal (hpdf x hx)
    _ = gaussianReal 0 1 s := (gaussianReal_apply 0 one_ne_zero s).symm
    _ ≤ _ := measure_mono fun x hx => (hs x hx).1

/-- The slow-minimum counterexample's explicit tail bound at the logarithmic widths. -/
theorem slowMin_deviation_lower_bound (k : ℕ) :
    let m : ℝ := (k + 3 : ℕ)
    ENNReal.ofReal (2 * Real.exp (-(3 : ℝ) / 2) / Real.sqrt (2 * Real.pi * (m * Real.log m))) ≤
      law witnessSpec (slowMinProfile k) {W | 1 ≤ |onesMatmulAverage false (slowMinProfile k) W|} := by
  let m : ℝ := (k + 3 : ℕ)
  let d : ℝ := slowMinProfile k true
  have hm : 1 ≤ m := by
    change (1 : ℝ) ≤ (↑(k + 3) : ℝ)
    exact_mod_cast (show 1 ≤ k + 3 by omega)
  have hd : 1 ≤ d := by
    change (1 : ℝ) ≤ (↑(slowMinProfile k true) : ℝ)
    exact_mod_cast (show 1 ≤ slowMinProfile k true from slowMinProfile_pos k true)
  have hd0 : 0 < d := zero_lt_one.trans_le hd
  have hdlog : d ≤ Real.log m := by
    change (↑⌊Real.log m⌋₊ : ℝ) ≤ Real.log m
    exact Nat.floor_le (Real.log_nonneg hm)
  -- At the larger threshold √(log m), the exponential factor is exactly 1/√m.
  have hexp : Real.exp (-(Real.sqrt (Real.log m)) ^ 2 / 2) = (Real.sqrt m)⁻¹ := by
    rw [Real.sq_sqrt (Real.log_nonneg hm), neg_div, Real.exp_neg, Real.exp_half,
      Real.exp_log (zero_lt_one.trans_le hm)]
  let B := {x : ℝ | 1 ≤ |x|}
  have hB : MeasurableSet B := measurableSet_le measurable_const measurable_id.abs
  have hscale : (NNReal.sqrt (d⁻¹).toNNReal : ℝ) = (Real.sqrt d)⁻¹ := by
    rw [Real.coe_sqrt, Real.coe_toNNReal _ (inv_nonneg.mpr hd0.le), Real.sqrt_inv]
  calc
    ENNReal.ofReal (2 * Real.exp (-(3 : ℝ) / 2) / Real.sqrt (2 * Real.pi * (m * Real.log m))) =
        ENNReal.ofReal (2 * Real.exp (-(3 : ℝ) / 2) / Real.sqrt (2 * Real.pi) *
          Real.exp (-(Real.sqrt (Real.log m)) ^ 2 / 2) / Real.sqrt (Real.log m)) := by
      rw [hexp, Real.sqrt_mul (by positivity : 0 ≤ 2 * Real.pi),
        Real.sqrt_mul (zero_lt_one.trans_le hm).le]
      apply congrArg ENNReal.ofReal
      simp only [div_eq_mul_inv, mul_inv_rev]
      ring
    _ ≤ gaussianReal 0 1 {z : ℝ | Real.sqrt (Real.log m) ≤ |z|} :=
      stdGaussian_abs_tail_lower _ (Real.one_le_sqrt.mpr (hd.trans hdlog))
    _ ≤ gaussianReal 0 (d⁻¹).toNNReal B := by
      -- Scaling by 1/√d sends this entire tail into the unit-deviation event.
      rw [Limits.gaussianReal_eq_map_sqrt (d⁻¹).toNNReal,
        Measure.map_apply (measurable_const_mul _) hB]
      apply measure_mono
      intro z hz
      change 1 ≤ |(NNReal.sqrt (d⁻¹).toNNReal : ℝ) * z|
      rw [hscale, abs_mul, abs_of_nonneg (inv_nonneg.mpr (Real.sqrt_nonneg d)),
        one_le_inv_mul₀ (Real.sqrt_pos.mpr hd0)]
      exact (Real.sqrt_le_sqrt hdlog).trans hz
    _ = _ := ((slowMin_average_law k).measure_preimage hB.nullMeasurableSet).symm

/-- The logarithmic tail bound dominates a positive multiple of the harmonic series. -/
theorem slowMin_deviation_ge_harmonic :
    ∃ b : ℝ, 0 < b ∧ ∀ k : ℕ, ENNReal.ofReal (b / (k + 3 : ℕ)) ≤
      law witnessSpec (slowMinProfile k) {W | 1 ≤ |onesMatmulAverage false (slowMinProfile k) W|} := by
  let b : ℝ := 2 * Real.exp (-(3 : ℝ) / 2) / Real.sqrt (2 * Real.pi)
  have hb : 0 < b := by
    dsimp only [b]
    positivity
  refine ⟨b, hb, ?_⟩
  intro k
  let m : ℝ := (k + 3 : ℕ)
  have hm : 1 < m := by
    change (1 : ℝ) < (↑(k + 3) : ℝ)
    exact_mod_cast (show 1 < k + 3 by omega)
  have hm0 : 0 < m := zero_lt_one.trans hm
  have hden0 : 0 < Real.sqrt (m * Real.log m) :=
    Real.sqrt_pos.2 (mul_pos hm0 (Real.log_pos hm))
  have hden : Real.sqrt (m * Real.log m) ≤ m := by
    apply (Real.sqrt_le_left hm0.le).2
    rw [pow_two]
    exact mul_le_mul_of_nonneg_left (Real.log_le_self hm0.le) hm0.le
  calc
    ENNReal.ofReal (b / m) ≤ ENNReal.ofReal (b / Real.sqrt (m * Real.log m)) :=
      ENNReal.ofReal_le_ofReal (div_le_div_of_nonneg_left hb.le hden0 hden)
    _ = ENNReal.ofReal (2 * Real.exp (-(3 : ℝ) / 2) /
        Real.sqrt (2 * Real.pi * (m * Real.log m))) := by
      dsimp only [b]
      rw [div_div, Real.sqrt_mul (by positivity : 0 ≤ 2 * Real.pi)]
    _ ≤ _ := slowMin_deviation_lower_bound k

/-- A positive multiple of the shifted harmonic series forces divergence of the event masses. -/
theorem tsum_eq_top_of_slowMin_harmonic {a : ℕ → ℝ≥0∞} {b : ℝ} (hb : 0 < b)
    (hlower : ∀ k : ℕ, ENNReal.ofReal (b / (k + 3 : ℕ)) ≤ a k) : ∑' k, a k = ∞ := by
  by_contra hfinite
  have hscaled : Summable (fun k : ℕ => b / (k + 3 : ℕ)) := by
    refine Summable.of_nonneg_of_le (fun k => div_nonneg hb.le (Nat.cast_nonneg (k + 3))) ?_
      (ENNReal.summable_toReal hfinite)
    intro k
    exact (ENNReal.ofReal_le_iff_le_toReal (ENNReal.ne_top_of_tsum_ne_top hfinite k)).1 (hlower k)
  apply Real.not_summable_one_div_natCast
  apply (summable_nat_add_iff (f := fun n : ℕ => 1 / (n : ℝ)) 3).1
  exact (summable_const_div_iff (f := fun k : ℕ => ((k + 3 : ℕ) : ℝ)) hb.ne').1 hscaled

/-- Borel–Cantelli on the independent width coordinates of [L:4104]. -/
theorem frequently_mem_product {Ω : ℕ → Type*} [∀ k, MeasurableSpace (Ω k)]
    {μ : ∀ k, Measure (Ω k)} [∀ k, IsProbabilityMeasure (μ k)]
    {A : ∀ k, Set (Ω k)} (hA : ∀ k, MeasurableSet (A k)) (hs : ∑' k, μ k (A k) = ∞) :
    ∀ᵐ ω ∂Measure.infinitePi μ, ∃ᶠ k in atTop, ω k ∈ A k := by
  let B (k : ℕ) := {ω : ∀ j, Ω j | ω k ∈ A k}
  have hB (k : ℕ) : MeasurableSet (B k) := (measurable_pi_apply k) (hA k)
  have hsum : (∑' k, Measure.infinitePi μ (B k)) = ∞ := by
    rw [← hs]
    exact tsum_congr fun k => (measurePreserving_eval_infinitePi μ k).measure_preimage
      (hA k).nullMeasurableSet
  have hlim := measure_limsup_eq_one hB (ProgramsAS.iIndepSet_coord (μ := μ) hA) hsum
  have hae := (mem_ae_iff_prob_eq_one (μ := Measure.infinitePi μ)
    (MeasurableSet.measurableSet_limsup hB)).2 hlim
  filter_upwards [hae] with ω hω
  exact (mem_limsup_iff_frequently_mem (s := B)).1 hω

/-- Forgetting the initial G-var recovers the CE18 Gaussian mean exactly in law. -/
theorem slowMin_inputAverage_law (k : ℕ) :
    MeasurePreserving (slowMinInputs.inputAverage witnessSpec (fun _ _ => 1) (slowMinProfile k)
      (T := 1) true (fun u => u 1)) (slowMinInputs.inputLaw witnessSpec (slowMinProfile k))
      (gaussianReal 0 ((slowMinProfile k true : ℝ)⁻¹).toNNReal) := by
  have heq : slowMinInputs.inputAverage witnessSpec (fun _ _ => 1) (slowMinProfile k)
      (T := 1) true (fun u => u 1) = onesMatmulAverage false (slowMinProfile k) ∘ Prod.snd := rfl
  rw [heq]
  exact (slowMin_average_law k).comp (slowMinInputs.weights_preserving witnessSpec _)

theorem slowMin_input_realLimit (ρ : Bool → ℝ) (hρ : ∀ c, 0 < ρ c) :
    (slowMinInputs.encoded witnessSpec (fun _ _ => 1)).realLimit ρ true
      (slowMinInputs.encodedTest (T := 1) true (fun u => u 1)) = 0 := by
  have P : PLProgram witnessSpec 1 0 0 := ⟨le_rfl, fun _ _ _ _ _ => rfl, fun _ _ => Blocks.pl_const (1 * 1)⟩
  exact (slowMinInputs.realLimit_of_inputAverage_eq witnessSpec (fun _ _ => 1) (T := 1)
    (fun _ _ => rfl) (fun _ _ => ⟨0, 0, Blocks.pl_const (1 * 1)⟩) true (fun u => u 1)
    (Programs.pseudoLipschitz_coord 1) P (fun u => u 0) (Programs.pseudoLipschitz_coord 0)
    (fun _ _ => rfl) ρ hρ).trans (first_output_realLimit_coord witnessSpec ρ)

/-- CE18 with a Gaussian input G-var and the constant-one nonlinearity of TP1 [L:267]. -/
theorem slowMin_input_not_as :
    ∀ᵐ ω ∂slowMinProduct witnessSpec, ¬ Tendsto (fun k => slowMinInputs.inputAverage witnessSpec
      (fun _ _ => 1) (slowMinProfile k) (T := 1) true (fun u => u 1) (ω k)) atTop (𝓝 0) := by
  let X (k : ℕ) := slowMinInputs.inputAverage witnessSpec (fun _ _ => 1) (slowMinProfile k)
    (T := 1) true (fun u => u 1)
  let B := {z : ℝ | 1 ≤ |z|}
  have hB : MeasurableSet B := measurableSet_le measurable_const measurable_id.abs
  obtain ⟨b, hb, htail⟩ := slowMin_deviation_ge_harmonic
  have hfreq := frequently_mem_product
    (μ := fun k => slowMinInputs.inputLaw witnessSpec (slowMinProfile k))
    (A := fun k => X k ⁻¹' B) (fun k => (slowMin_inputAverage_law k).measurable hB)
    (tsum_eq_top_of_slowMin_harmonic hb (fun k => by
      rw [(slowMin_inputAverage_law k).measure_preimage hB.nullMeasurableSet,
        ← (slowMin_average_law k).measure_preimage hB.nullMeasurableSet]
      exact htail k))
  filter_upwards [hfreq] with ω hbad
  intro hlim
  obtain ⟨K, hK⟩ := Metric.tendsto_atTop.1 hlim 1 zero_lt_one
  apply hbad
  filter_upwards [eventually_ge_atTop K] with k hk
  change ¬ 1 ≤ |X k (ω k)|
  simpa only [not_le, Real.dist_eq, sub_zero] using hK k hk

#print axioms slowMin_input_not_as

end TensorEngine.VardimRate
