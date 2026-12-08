/- Õ(n^a) in every Lᵖ (task 136, G10 S7 §2.4(3)): the moment calculus of the staged vector rate. Õ holds from some
   width on (referee F4): an Lᵖ root rate gives no bound at small widths, and on one probability space it is exactly
   Õ(n^-1/2) (`lpRootRate_iff`). -/
import TensorEngine.Proofs.Programs.OuterNG.Wasserstein

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterNG

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {ν : ∀ n, Measure (Ω n)}

/-- Y_n = Õ(n^a) in every Lᵖ: for every p ≥ 1 and ε > 0, ‖Y_n‖_p ≤ C n^(a+ε) from some width on. -/
def OTilde (ν : ∀ n, Measure (Ω n)) (a : ℝ) (Y : ∀ n, Ω n → ℝ) : Prop :=
  ∀ p : ℝ, 1 ≤ p → ∀ ε : ℝ, 0 < ε → ∃ C : ℝ,
    ∀ᶠ n in atTop, eLpNorm (Y n) (ENNReal.ofReal p) (ν n) ≤ ENNReal.ofReal (C * (n : ℝ) ^ (a + ε))

/-- Every moment of Y_n,i is bounded uniformly in the width n and the index i. -/
def UnifMoments {ι : ℕ → Type*} (ν : ∀ n, Measure (Ω n)) (Y : ∀ n, ι n → Ω n → ℝ) : Prop :=
  ∀ p : ℝ, 1 ≤ p → ∃ C : ℝ, ∀ n i, eLpNorm (Y n i) (ENNReal.ofReal p) (ν n) ≤ ENNReal.ofReal C

private lemma ofReal_le_max {C x : ℝ} (hx : 0 ≤ x) : ENNReal.ofReal (C * x) ≤ ENNReal.ofReal (max C 0 * x) :=
  ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_right (le_max_left C 0) hx)

namespace OTilde

variable {a b : ℝ} {Y Z : ∀ n, Ω n → ℝ}

private lemma one_le_ofReal {p : ℝ} (hp : 1 ≤ p) : 1 ≤ ENNReal.ofReal p := ENNReal.one_le_ofReal.2 hp

theorem mono (h : OTilde ν a Z) (hY : ∀ n, AEStronglyMeasurable (Y n) (ν n)) (hYZ : ∀ n ω, |Y n ω| ≤ Z n ω) :
    OTilde ν a Y := fun p hp ε hε => by
  obtain ⟨C, hC⟩ := h p hp ε hε
  exact ⟨C, hC.mono fun n hn => (eLpNorm_mono_real (hY n) fun ω => by
    simpa only [Real.norm_eq_abs] using hYZ n ω).trans hn⟩

/-- A larger exponent is weaker. -/
theorem mono_exp (h : OTilde ν a Y) (hab : a ≤ b) : OTilde ν b Y := fun p hp ε hε => by
  obtain ⟨C, hC⟩ := h p hp ε hε
  refine ⟨max C 0, ?_⟩
  filter_upwards [hC, eventually_ge_atTop 1] with n hn hn₁
  refine hn.trans (ENNReal.ofReal_le_ofReal ?_)
  have h₁ : (1 : ℝ) ≤ n := by exact_mod_cast hn₁
  calc
    C * (n : ℝ) ^ (a + ε) ≤ max C 0 * (n : ℝ) ^ (a + ε) :=
      mul_le_mul_of_nonneg_right (le_max_left C 0) (by positivity)
    _ ≤ _ := mul_le_mul_of_nonneg_left (Real.rpow_le_rpow_of_exponent_le h₁ (by linarith)) (le_max_right C 0)

theorem add (hY : OTilde ν a Y) (hZ : OTilde ν a Z) : OTilde ν a fun n ω => Y n ω + Z n ω := fun p hp ε hε => by
  obtain ⟨C, hC⟩ := hY p hp ε hε
  obtain ⟨D, hD⟩ := hZ p hp ε hε
  refine ⟨max C 0 + max D 0, ?_⟩
  filter_upwards [hC, hD] with n hn hn'
  have hw : 0 ≤ (n : ℝ) ^ (a + ε) := by positivity
  calc
    _ ≤ eLpNorm (Y n) (ENNReal.ofReal p) (ν n) + eLpNorm (Z n) (ENNReal.ofReal p) (ν n) :=
      eLpNorm_add_le (one_le_ofReal hp)
    _ ≤ ENNReal.ofReal (max C 0 * (n : ℝ) ^ (a + ε)) + ENNReal.ofReal (max D 0 * (n : ℝ) ^ (a + ε)) :=
      add_le_add (hn.trans (ofReal_le_max hw)) (hn'.trans (ofReal_le_max hw))
    _ = _ := by rw [← ENNReal.ofReal_add (by positivity) (by positivity), add_mul]

theorem const_mul (h : OTilde ν a Y) (A : ℝ) : OTilde ν a fun n ω => A * Y n ω := fun p hp ε hε => by
  obtain ⟨C, hC⟩ := h p hp ε hε
  refine ⟨|A| * max C 0, hC.mono fun n hn => ?_⟩
  change eLpNorm (A • Y n) _ _ ≤ _
  rw [eLpNorm_const_smul, Real.enorm_eq_ofReal_abs, mul_assoc, ENNReal.ofReal_mul (abs_nonneg A)]
  exact mul_le_mul' le_rfl (hn.trans (ofReal_le_max (by positivity)))

/-- A deterministic factor n^b raises the exponent by b. -/
theorem width_mul (h : OTilde ν a Y) (b : ℝ) : OTilde ν (a + b) fun n ω => (n : ℝ) ^ b * Y n ω :=
  fun p hp ε hε => by
  obtain ⟨C, hC⟩ := h p hp ε hε
  refine ⟨max C 0, ?_⟩
  filter_upwards [hC, eventually_ge_atTop 1] with n hn hn₁
  have hn₀ : (0 : ℝ) < n := by exact_mod_cast hn₁
  change eLpNorm ((n : ℝ) ^ b • Y n) _ _ ≤ _
  rw [eLpNorm_const_smul, Real.enorm_eq_ofReal (Real.rpow_nonneg hn₀.le b)]
  calc
    _ ≤ ENNReal.ofReal ((n : ℝ) ^ b) * ENNReal.ofReal (max C 0 * (n : ℝ) ^ (a + ε)) :=
      mul_le_mul' le_rfl (hn.trans (ofReal_le_max (by positivity)))
    _ = _ := by
      rw [← ENNReal.ofReal_mul (Real.rpow_nonneg hn₀.le b), show a + b + ε = b + (a + ε) by ring,
        Real.rpow_add hn₀ b (a + ε)]
      ring_nf

/-- Hölder: exponents add. -/
theorem mul (hY : OTilde ν a Y) (hZ : OTilde ν b Z) (hYm : ∀ n, AEStronglyMeasurable (Y n) (ν n))
    (hZm : ∀ n, AEStronglyMeasurable (Z n) (ν n)) : OTilde ν (a + b) fun n ω => Y n ω * Z n ω :=
  fun p hp ε hε => by
  obtain ⟨C, hC⟩ := hY (2 * p) (by linarith) (ε / 2) (half_pos hε)
  obtain ⟨D, hD⟩ := hZ (2 * p) (by linarith) (ε / 2) (half_pos hε)
  refine ⟨max C 0 * max D 0, ?_⟩
  have h2r : ENNReal.ofReal (2 * p) = 2 * ENNReal.ofReal p := by
    rw [ENNReal.ofReal_mul (by norm_num), ENNReal.ofReal_ofNat]
  have : ENNReal.HolderTriple (2 * ENNReal.ofReal p) (2 * ENNReal.ofReal p) (ENNReal.ofReal p) := ⟨by
    rw [ENNReal.mul_inv (Or.inl two_ne_zero) (Or.inl ENNReal.ofNat_ne_top), ← add_mul,
      ENNReal.inv_two_add_inv_two, one_mul]⟩
  filter_upwards [hC, hD, eventually_ge_atTop 1] with n hn hn' hn₁
  have hn₀ : (0 : ℝ) < n := by exact_mod_cast hn₁
  rw [h2r] at hn hn'
  calc
    _ ≤ eLpNorm (Y n) (2 * ENNReal.ofReal p) (ν n) * eLpNorm (Z n) (2 * ENNReal.ofReal p) (ν n) := by
      refine (eLpNorm_le_eLpNorm_mul_eLpNorm_of_norm (p := 2 * ENNReal.ofReal p) (q := 2 * ENNReal.ofReal p)
        (fun u v : ℝ => u * v) 1 continuous_mul (hYm n) (hZm n)
        (ae_of_all _ fun ω => by simp [norm_mul])).trans_eq ?_
      rw [ENNReal.coe_one, one_mul]
    _ ≤ ENNReal.ofReal (max C 0 * (n : ℝ) ^ (a + ε / 2)) * ENNReal.ofReal (max D 0 * (n : ℝ) ^ (b + ε / 2)) :=
      mul_le_mul' (hn.trans (ofReal_le_max (by positivity))) (hn'.trans (ofReal_le_max (by positivity)))
    _ = _ := by
      rw [← ENNReal.ofReal_mul (by positivity), show a + b + ε = (a + ε / 2) + (b + ε / 2) by ring,
        Real.rpow_add hn₀ (a + ε / 2) (b + ε / 2)]
      ring_nf

theorem const [∀ n, IsProbabilityMeasure (ν n)] (A : ℝ) : OTilde ν 0 fun _ _ => A := fun p hp ε hε => by
  refine ⟨|A|, (eventually_ge_atTop 1).mono fun n hn => ?_⟩
  rw [eLpNorm_const' _ (zero_lt_one.trans_le (one_le_ofReal hp)).ne' ENNReal.ofReal_ne_top, measure_univ,
    ENNReal.one_rpow, mul_one, Real.enorm_eq_ofReal_abs, zero_add]
  exact ENNReal.ofReal_le_ofReal (le_mul_of_one_le_right (abs_nonneg A)
    (Real.one_le_rpow (by exact_mod_cast hn) hε.le))

/-- Zero is Õ(n^a) for every a. -/
theorem zero : OTilde ν a fun _ _ => 0 := fun p hp ε hε => ⟨0, Eventually.of_forall fun n => by simp⟩

/-- Powers multiply the exponent. -/
theorem pow (h : OTilde ν a Y) (hY : ∀ n, AEStronglyMeasurable (Y n) (ν n)) (D : ℕ) (hD : 0 < D) :
    OTilde ν (D * a) fun n ω => |Y n ω| ^ D := fun p hp ε hε => by
  have hD' : (0 : ℝ) < D := by exact_mod_cast hD
  obtain ⟨C, hC⟩ := h (p * D) (one_le_mul_of_one_le_of_one_le hp (by exact_mod_cast hD)) (ε / D)
    (div_pos hε hD')
  refine ⟨max C 0 ^ D, ?_⟩
  filter_upwards [hC, eventually_ge_atTop 1] with n hn hn₁
  have hn₀ : (0 : ℝ) < n := by exact_mod_cast hn₁
  have hfun : (fun ω => |Y n ω| ^ D) = fun ω => ‖Y n ω‖ ^ (D : ℝ) := by
    funext ω
    rw [Real.rpow_natCast, Real.norm_eq_abs]
  rw [hfun, eLpNorm_norm_rpow _ (hY n) hD', ← ENNReal.ofReal_mul (by linarith), ENNReal.rpow_natCast]
  calc
    _ ≤ ENNReal.ofReal (max C 0 * (n : ℝ) ^ (a + ε / D)) ^ D :=
      pow_le_pow_left₀ zero_le (hn.trans (ofReal_le_max (by positivity))) D
    _ = _ := by
      rw [← ENNReal.ofReal_pow (by positivity), mul_pow, ← Real.rpow_natCast ((n : ℝ) ^ (a + ε / D)),
        ← Real.rpow_mul hn₀.le]
      congr 3
      field_simp

/-- Õ is a property of the laws. -/
theorem comp {T : ℕ → Type*} [∀ n, MeasurableSpace (T n)] {ρ : ∀ n, Measure (T n)} {F : ∀ n, Ω n → T n}
    (hF : ∀ n, MeasurePreserving (F n) (ν n) (ρ n)) {Y : ∀ n, T n → ℝ} (hY : ∀ n, AEStronglyMeasurable (Y n) (ρ n))
    (h : OTilde ρ a Y) : OTilde ν a fun n ω => Y n (F n ω) := fun p hp ε hε => by
  obtain ⟨C, hC⟩ := h p hp ε hε
  exact ⟨C, hC.mono fun n hn => (eLpNorm_comp_measurePreserving (hY n) (hF n)).trans_le hn⟩

/-- The sup over the n rows of Õ(n^a) bounds uniform in the row is Õ(n^a): E max^N ≤ n max_α E|Y_α|^N, N ≥ 2/ε. -/
theorem sup [∀ n, IsProbabilityMeasure (ν n)] {Y : ∀ n, Fin n → Ω n → ℝ} (hY : ∀ n α, Measurable (Y n α))
    (h : ∀ p : ℝ, 1 ≤ p → ∀ ε : ℝ, 0 < ε → ∃ C : ℝ, ∀ᶠ n in atTop, ∀ α,
      eLpNorm (Y n α) (ENNReal.ofReal p) (ν n) ≤ ENNReal.ofReal (C * (n : ℝ) ^ (a + ε))) :
    OTilde ν a fun n ω => ‖fun α => Y n α ω‖ := fun p hp ε hε => by
  obtain ⟨N, hN⟩ := exists_nat_ge (max p (2 / ε))
  have hNp : p ≤ N := (le_max_left _ _).trans hN
  have hN₁ : 1 ≤ N := by exact_mod_cast hp.trans hNp
  have hN₀ : (0 : ℝ) < N := by exact_mod_cast hN₁
  obtain ⟨C, hC⟩ := h N (by exact_mod_cast hN₁) (ε / 2) (half_pos hε)
  refine ⟨max C 0, ?_⟩
  filter_upwards [hC, eventually_ge_atTop 1] with n hCn hn₁
  have hn₀ : (0 : ℝ) < n := by exact_mod_cast hn₁
  set b := max C 0 * (n : ℝ) ^ (a + ε / 2)
  have hb : 0 ≤ b := mul_nonneg (le_max_right C 0) (Real.rpow_nonneg hn₀.le _)
  have hNe : ENNReal.ofReal (N : ℝ) = (N : ℝ≥0∞) := ENNReal.ofReal_natCast N
  have hNne : (N : ℝ≥0∞) ≠ 0 := by exact_mod_cast (show N ≠ 0 by omega)
  have hsupm : AEStronglyMeasurable (fun ω => ‖fun α => Y n α ω‖) (ν n) :=
    (measurable_pi_iff.2 fun α => hY n α).norm.aestronglyMeasurable
  -- The N-th power of the sup is at most the sum of the N-th powers.
  have hpt (ω : Ω n) : ‖‖fun α => Y n α ω‖‖ₑ ^ (N : ℝ) ≤ ∑ α, ‖Y n α ω‖ₑ ^ (N : ℝ) := by
    obtain ⟨α₀, -, hα₀⟩ := Finset.exists_mem_eq_sup (Finset.univ : Finset (Fin n))
      ⟨⟨0, hn₁⟩, Finset.mem_univ _⟩ fun α => ‖Y n α ω‖₊
    have he : ‖‖fun α => Y n α ω‖‖ₑ = ‖Y n α₀ ω‖ₑ := by
      rw [enorm_norm, enorm_eq_nnnorm, enorm_eq_nnnorm, Pi.nnnorm_def, hα₀]
    rw [he]
    exact Finset.single_le_sum (f := fun α => ‖Y n α ω‖ₑ ^ (N : ℝ)) (fun _ _ => zero_le) (Finset.mem_univ α₀)
  have hint : ∫⁻ ω, ‖‖fun α => Y n α ω‖‖ₑ ^ (N : ℝ) ∂ν n ≤ n * ENNReal.ofReal b ^ (N : ℝ) := by
    calc
      _ ≤ ∫⁻ ω, ∑ α, ‖Y n α ω‖ₑ ^ (N : ℝ) ∂ν n := lintegral_mono hpt
      _ = ∑ α, ∫⁻ ω, ‖Y n α ω‖ₑ ^ (N : ℝ) ∂ν n :=
        lintegral_finsetSum' _ fun α _ => (hY n α).enorm.pow_const _ |>.aemeasurable
      _ ≤ ∑ _α : Fin n, ENNReal.ofReal b ^ (N : ℝ) := Finset.sum_le_sum fun α _ => by
        have he := eLpNorm_eq_lintegral_rpow_enorm_toReal (f := Y n α) (μ := ν n) hNne (ENNReal.natCast_ne_top N)
          (hY n α).aestronglyMeasurable
        rw [ENNReal.toReal_natCast] at he
        have hb' : eLpNorm (Y n α) N (ν n) ≤ ENNReal.ofReal b :=
          (hNe ▸ hCn α).trans (ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_right (le_max_left C 0)
            (Real.rpow_nonneg hn₀.le _)))
        rw [he] at hb'
        calc
          _ = ((∫⁻ ω, ‖Y n α ω‖ₑ ^ (N : ℝ) ∂ν n) ^ (1 / (N : ℝ))) ^ (N : ℝ) := by
            rw [← ENNReal.rpow_mul, one_div_mul_cancel hN₀.ne', ENNReal.rpow_one]
          _ ≤ _ := ENNReal.rpow_le_rpow hb' hN₀.le
      _ = _ := by rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  calc
    _ ≤ eLpNorm (fun ω => ‖fun α => Y n α ω‖) N (ν n) :=
      eLpNorm_le_eLpNorm_of_exponent_le (hNe ▸ ENNReal.ofReal_le_ofReal hNp)
    _ = (∫⁻ ω, ‖‖fun α => Y n α ω‖‖ₑ ^ (N : ℝ) ∂ν n) ^ (1 / (N : ℝ)) := by
      rw [eLpNorm_eq_lintegral_rpow_enorm_toReal hNne (ENNReal.natCast_ne_top N) hsupm, ENNReal.toReal_natCast]
    _ ≤ (n * ENNReal.ofReal b ^ (N : ℝ)) ^ (1 / (N : ℝ)) := ENNReal.rpow_le_rpow hint (by positivity)
    _ = ENNReal.ofReal (b * (n : ℝ) ^ (1 / (N : ℝ))) := by
      rw [ENNReal.mul_rpow_of_nonneg _ _ (by positivity), ← ENNReal.rpow_mul, mul_one_div_cancel hN₀.ne',
        ENNReal.rpow_one, ← ENNReal.ofReal_natCast, ENNReal.ofReal_rpow_of_pos hn₀,
        ← ENNReal.ofReal_mul (Real.rpow_nonneg hn₀.le _), mul_comm]
    _ ≤ _ := by
      refine ENNReal.ofReal_le_ofReal ?_
      have hNε : 1 / (N : ℝ) ≤ ε / 2 := by
        have := (le_max_right p (2 / ε)).trans hN
        rw [div_le_iff₀ hε] at this
        rw [div_le_iff₀ hN₀]
        linarith
      rw [mul_assoc, ← Real.rpow_add hn₀]
      exact mul_le_mul_of_nonneg_left (Real.rpow_le_rpow_of_exponent_le (by exact_mod_cast hn₁) (by linarith))
        (le_max_right C 0)

/-- The sup over the n rows of uniformly bounded moments is Õ(1). -/
theorem sup_of_bounded [∀ n, IsProbabilityMeasure (ν n)] {Y : ∀ n, Fin n → Ω n → ℝ} (hY : ∀ n α, Measurable (Y n α))
    (h : UnifMoments ν Y) : OTilde ν 0 fun n ω => ‖fun α => Y n α ω‖ := sup hY fun p hp ε hε => by
  obtain ⟨C, hC⟩ := h p hp
  refine ⟨max C 0, (eventually_ge_atTop 1).mono fun n hn α => (hC n α).trans (ENNReal.ofReal_le_ofReal ?_)⟩
  rw [zero_add]
  exact (le_max_left C 0).trans (le_mul_of_one_le_right (le_max_right C 0)
    (Real.one_le_rpow (by exact_mod_cast hn) hε.le))

end OTilde

namespace UnifMoments

variable {ι : ℕ → Type*} {Y Z : ∀ n, ι n → Ω n → ℝ}

theorem mono (h : UnifMoments ν Z) (hY : ∀ n i, AEStronglyMeasurable (Y n i) (ν n))
    (hYZ : ∀ n i ω, |Y n i ω| ≤ Z n i ω) : UnifMoments ν Y := fun p hp => by
  obtain ⟨C, hC⟩ := h p hp
  exact ⟨C, fun n i => (eLpNorm_mono_real (hY n i) fun ω => by
    simpa only [Real.norm_eq_abs] using hYZ n i ω).trans (hC n i)⟩

theorem add (hY : UnifMoments ν Y) (hZ : UnifMoments ν Z) : UnifMoments ν fun n i ω => Y n i ω + Z n i ω :=
  fun p hp => by
  obtain ⟨C, hC⟩ := hY p hp
  obtain ⟨D, hD⟩ := hZ p hp
  refine ⟨max C 0 + max D 0, fun n i => (eLpNorm_add_le (ENNReal.one_le_ofReal.2 hp)).trans ?_⟩
  rw [ENNReal.ofReal_add (le_max_right C 0) (le_max_right D 0)]
  exact add_le_add ((hC n i).trans (ENNReal.ofReal_le_ofReal (le_max_left C 0)))
    ((hD n i).trans (ENNReal.ofReal_le_ofReal (le_max_left D 0)))

theorem norm (h : UnifMoments ν Y) (hY : ∀ n i, AEStronglyMeasurable (Y n i) (ν n)) :
    UnifMoments ν fun n i ω => ‖Y n i ω‖ := fun p hp => by
  obtain ⟨C, hC⟩ := h p hp
  exact ⟨C, fun n i => (eLpNorm_norm (Y n i) (hY n i)).trans_le (hC n i)⟩

/-- Natural exponents suffice on probability spaces. -/
theorem of_nat [∀ n, IsProbabilityMeasure (ν n)]
    (h : ∀ N : ℕ, 1 ≤ N → ∃ C : ℝ, ∀ n i, eLpNorm (Y n i) N (ν n) ≤ ENNReal.ofReal C) : UnifMoments ν Y :=
  fun p hp => by
  obtain ⟨C, hC⟩ := h ⌈p⌉₊ (Nat.one_le_iff_ne_zero.2 (Nat.ceil_pos.2 (zero_lt_one.trans_le hp)).ne')
  refine ⟨C, fun n i => (eLpNorm_le_eLpNorm_of_exponent_le ?_).trans (hC n i)⟩
  rw [← ENNReal.ofReal_natCast]
  exact ENNReal.ofReal_le_ofReal (Nat.le_ceil p)

end UnifMoments

/-- Õ(n^-1/2) is the root rate n^(1/2−ε)‖Y_n‖_p → 0. -/
theorem OTilde.tendsto {Y : ∀ n, Ω n → ℝ} (h : OTilde ν (-(1 / 2)) Y) {p : ℝ} (hp : 1 ≤ p) {ε : ℝ} (hε : 0 < ε) :
    Tendsto (fun n : ℕ => (n : ℝ≥0∞) ^ ((1 / 2 : ℝ) - ε) * eLpNorm (Y n) (ENNReal.ofReal p) (ν n)) atTop (𝓝 0) := by
  obtain ⟨C, hC⟩ := h p hp (ε / 2) (half_pos hε)
  have hlim : Tendsto (fun n : ℕ => ENNReal.ofReal (max C 0 * (n : ℝ) ^ (-(ε / 2)))) atTop (𝓝 0) := by
    simpa only [mul_zero, ENNReal.ofReal_zero, Function.comp_def] using ENNReal.tendsto_ofReal
      (((tendsto_rpow_neg_atTop (half_pos hε)).comp tendsto_natCast_atTop_atTop).const_mul (max C 0))
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hlim (Eventually.of_forall fun _ => zero_le) ?_
  filter_upwards [hC, eventually_ge_atTop 1] with n hn hn₁
  have hn₀ : (0 : ℝ) < n := by exact_mod_cast hn₁
  rw [natCast_rpow hn₁]
  calc
    _ ≤ ENNReal.ofReal ((n : ℝ) ^ ((1 / 2 : ℝ) - ε)) * ENNReal.ofReal (max C 0 * (n : ℝ) ^ (-(1 / 2) + ε / 2)) :=
      mul_le_mul' le_rfl (hn.trans (ofReal_le_max (by positivity)))
    _ = _ := by
      rw [← ENNReal.ofReal_mul (Real.rpow_nonneg hn₀.le _), mul_left_comm, ← Real.rpow_add hn₀]
      ring_nf

/-- On one probability space, an Lᵖ root rate is exactly Õ(n^-1/2). -/
theorem lpRootRate_iff {S : Type*} [MeasurableSpace S] {μ : Measure S} {Y : ℕ → S → ℝ} :
    LpRootRate μ Y ↔ OTilde (fun _ => μ) (-(1 / 2)) Y := by
  refine ⟨fun h p hp ε hε => ?_, fun h p hp ε hε => h.tendsto hp hε⟩
  refine ⟨1, ?_⟩
  filter_upwards [(h p hp ε hε).eventually (gt_mem_nhds zero_lt_one), eventually_ge_atTop 1] with n hn hn₁
  have hn₀ : (0 : ℝ) < n := by exact_mod_cast hn₁
  rw [natCast_rpow hn₁] at hn
  rw [one_mul]
  have hpos : 0 < (n : ℝ) ^ ((1 / 2 : ℝ) - ε) := Real.rpow_pos_of_pos hn₀ _
  rw [show -(1 / 2 : ℝ) + ε = -((1 / 2 : ℝ) - ε) by ring, Real.rpow_neg hn₀.le,
    ENNReal.ofReal_inv_of_pos hpos, ENNReal.le_inv_iff_mul_le, mul_comm]
  exact hn.le

open Function in
/-- Conditioning on every coordinate but i: a section bound in Lᵖ that does not read coordinate i bounds the Lᵖ
    norm. -/
lemma eLpNorm_prod_pi_le {Θ ι : Type*} [MeasurableSpace Θ] [Fintype ι] [DecidableEq ι] {X : ι → Type*}
    [∀ i, MeasurableSpace (X i)] (ν : Measure Θ) [SFinite ν] {μ : ∀ i, Measure (X i)}
    [∀ i, IsProbabilityMeasure (μ i)] {p : ℝ} (hp : 0 < p) (i : ι) {G B : Θ × (∀ j, X j) → ℝ} (hG : Measurable G)
    (hB : Measurable B) (hB₀ : ∀ y, 0 ≤ B y) (hBi : ∀ θ ω a, B (θ, update ω i a) = B (θ, ω))
    (h : ∀ θ ω, eLpNorm (fun a => G (θ, update ω i a)) (ENNReal.ofReal p) (μ i) ≤ ENNReal.ofReal (B (θ, ω))) :
    eLpNorm G (ENNReal.ofReal p) (ν.prod (Measure.pi μ)) ≤ eLpNorm B (ENNReal.ofReal p) (ν.prod (Measure.pi μ)) := by
  have hp' : ENNReal.ofReal p ≠ 0 := (ENNReal.ofReal_pos.2 hp).ne'
  rw [eLpNorm_eq_lintegral_rpow_enorm_toReal hp' ENNReal.ofReal_ne_top hG.aestronglyMeasurable,
    eLpNorm_eq_lintegral_rpow_enorm_toReal hp' ENNReal.ofReal_ne_top hB.aestronglyMeasurable,
    ENNReal.toReal_ofReal hp.le]
  refine ENNReal.rpow_le_rpow ?_ (by positivity)
  rw [lintegral_prod _ (hG.enorm.pow_const _).aemeasurable, lintegral_prod _ (hB.enorm.pow_const _).aemeasurable]
  refine lintegral_mono fun θ => ?_
  obtain ⟨ω₀⟩ : Nonempty (∀ j, X j) := ⟨fun j => (nonempty_of_isProbabilityMeasure (μ j)).some⟩
  have hGθ : Measurable fun ω => ‖G (θ, ω)‖ₑ ^ p := (hG.comp measurable_prodMk_left).enorm.pow_const _
  have hBθ : Measurable fun ω => ‖B (θ, ω)‖ₑ ^ p := (hB.comp measurable_prodMk_left).enorm.pow_const _
  rw [lintegral_eq_lmarginal_univ ω₀, lintegral_eq_lmarginal_univ ω₀, lmarginal_erase' _ hGθ (Finset.mem_univ i),
    lmarginal_erase' _ hBθ (Finset.mem_univ i)]
  refine lmarginal_mono (fun ω => ?_) ω₀
  have hsec := h θ ω
  rw [eLpNorm_eq_lintegral_rpow_enorm_toReal (f := fun a => G (θ, update ω i a)) hp' ENNReal.ofReal_ne_top
    (hG.comp (measurable_const.prodMk (measurable_update ω))).aestronglyMeasurable, ENNReal.toReal_ofReal hp.le]
    at hsec
  simp only [hBi, lintegral_const, measure_univ, mul_one]
  rw [Real.enorm_of_nonneg (hB₀ _)]
  calc ∫⁻ a, ‖G (θ, update ω i a)‖ₑ ^ p ∂μ i = ((∫⁻ a, ‖G (θ, update ω i a)‖ₑ ^ p ∂μ i) ^ (1 / p)) ^ p := by
        rw [← ENNReal.rpow_mul, one_div_mul_cancel hp.ne', ENNReal.rpow_one]
    _ ≤ _ := ENNReal.rpow_le_rpow hsec hp.le

end TensorEngine.Programs.OuterNG
