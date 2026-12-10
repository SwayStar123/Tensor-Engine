/- Moments growing polynomially in the width, and the passage from tails at every polynomial order to an Lᵖ root
   rate: the Õ via expectations that [TP4b:4420-4421] proposes for Rem 2.6.11. -/
import Mathlib.MeasureTheory.Function.LpSeminorm.CompareExp
import TensorEngine.Proofs.Programs.OuterRate.Complete

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterNG

open OuterRate

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {ν : ∀ n, Measure (Ω n)}

/-- Every finite Lᵖ norm grows at most polynomially in the width, from some width on. -/
def PolyMoments (ν : ∀ n, Measure (Ω n)) (Y : ∀ n, Ω n → ℝ) : Prop :=
  ∀ p : ℝ, 1 ≤ p → ∃ C : ℝ≥0∞, C ≠ ∞ ∧ ∃ r : ℕ,
    ∀ᶠ n in atTop, eLpNorm (Y n) (ENNReal.ofReal p) (ν n) ≤ C * ((n : ℝ≥0∞) + 1) ^ r

namespace PolyMoments

variable {Y Z : ∀ n, Ω n → ℝ}

theorem mono (h : PolyMoments ν Z) (hY : ∀ n, AEStronglyMeasurable (Y n) (ν n))
    (hYZ : ∀ n ω, |Y n ω| ≤ |Z n ω|) : PolyMoments ν Y := fun p hp => by
  obtain ⟨C, hC, r, hr⟩ := h p hp
  exact ⟨C, hC, r, hr.mono fun n hn => (eLpNorm_mono (hY n) fun ω => by
    simpa only [Real.norm_eq_abs] using hYZ n ω).trans hn⟩

theorem add (hY : PolyMoments ν Y) (hZ : PolyMoments ν Z) : PolyMoments ν fun n ω => Y n ω + Z n ω :=
  fun p hp => by
  obtain ⟨C, hC, r, hr⟩ := hY p hp
  obtain ⟨D, hD, s, hs⟩ := hZ p hp
  refine ⟨C + D, ENNReal.add_ne_top.2 ⟨hC, hD⟩, max r s, ?_⟩
  filter_upwards [hr, hs] with n hn hn'
  have hw : 1 ≤ (n : ℝ≥0∞) + 1 := le_add_self
  calc
    _ ≤ eLpNorm (Y n) (ENNReal.ofReal p) (ν n) + eLpNorm (Z n) (ENNReal.ofReal p) (ν n) :=
      eLpNorm_add_le (ENNReal.one_le_ofReal.2 hp)
    _ ≤ C * ((n : ℝ≥0∞) + 1) ^ max r s + D * ((n : ℝ≥0∞) + 1) ^ max r s := by
      exact add_le_add (hn.trans (mul_le_mul_right (pow_le_pow_right₀ hw (le_max_left r s)) C))
        (hn'.trans (mul_le_mul_right (pow_le_pow_right₀ hw (le_max_right r s)) D))
    _ = _ := (add_mul _ _ _).symm

theorem const [∀ n, IsProbabilityMeasure (ν n)] (a : ℝ) : PolyMoments ν fun _ _ => a := fun p hp => by
  refine ⟨‖a‖ₑ, enorm_ne_top, 0, Eventually.of_forall fun n => ?_⟩
  rw [eLpNorm_const' _ (zero_lt_one.trans_le (ENNReal.one_le_ofReal.2 hp)).ne' ENNReal.ofReal_ne_top, measure_univ,
    ENNReal.one_rpow, pow_zero, mul_one]

/-- A deterministic factor A (n+1)^D keeps polynomial growth. -/
theorem width_mul (h : PolyMoments ν Y) (A : ℝ) (D : ℕ) :
    PolyMoments ν fun n ω => A * (((n : ℝ) + 1) ^ D * Y n ω) := fun p hp => by
  obtain ⟨C, hC, r, hr⟩ := h p hp
  refine ⟨‖A‖ₑ * C, ENNReal.mul_ne_top enorm_ne_top hC, D + r, hr.mono fun n hn => ?_⟩
  have hfun : (fun ω => A * (((n : ℝ) + 1) ^ D * Y n ω)) = (A * ((n : ℝ) + 1) ^ D) • Y n := by
    funext ω
    simp only [Pi.smul_apply, smul_eq_mul, mul_assoc]
  have hw : ‖((n : ℝ) + 1) ^ D‖ₑ = ((n : ℝ≥0∞) + 1) ^ D := by
    rw [enorm_pow, Real.enorm_of_nonneg (by positivity), ENNReal.ofReal_add (Nat.cast_nonneg n) zero_le_one,
      ENNReal.ofReal_natCast, ENNReal.ofReal_one]
  dsimp only
  rw [hfun, eLpNorm_const_smul, enorm_mul, hw, pow_add]
  calc
    _ ≤ ‖A‖ₑ * ((n : ℝ≥0∞) + 1) ^ D * (C * ((n : ℝ≥0∞) + 1) ^ r) := by gcongr
    _ = _ := by ring

/-- Powers keep polynomial growth on probability spaces. -/
theorem pow [∀ n, IsProbabilityMeasure (ν n)] (h : PolyMoments ν Y)
    (hY : ∀ n, AEStronglyMeasurable (Y n) (ν n)) (D : ℕ) : PolyMoments ν fun n ω => |Y n ω| ^ D := by
  rcases Nat.eq_zero_or_pos D with rfl | hD
  · simpa only [pow_zero] using const (ν := ν) 1
  intro p hp
  have hpD : 1 ≤ p * D := one_le_mul_of_one_le_of_one_le hp (by exact_mod_cast hD)
  obtain ⟨C, hC, r, hr⟩ := h (p * D) hpD
  refine ⟨C ^ D, ENNReal.pow_ne_top hC, r * D, hr.mono fun n hn => ?_⟩
  have hD' : (0 : ℝ) < D := by exact_mod_cast hD
  have hfun : (fun ω => |Y n ω| ^ D) = fun ω => ‖Y n ω‖ ^ (D : ℝ) := by
    funext ω
    rw [Real.rpow_natCast, Real.norm_eq_abs]
  dsimp only
  rw [hfun, eLpNorm_norm_rpow _ (hY n) hD', ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (by linarith),
    ENNReal.ofReal_natCast, ENNReal.rpow_natCast, pow_mul, ← mul_pow]
  exact pow_le_pow_left₀ zero_le hn D

/-- Polynomial growth is a property of the laws. -/
theorem comp_iff {T : ℕ → Type*} [∀ n, MeasurableSpace (T n)] {ρ : ∀ n, Measure (T n)} {F : ∀ n, Ω n → T n}
    (hF : ∀ n, AEMeasurable (F n) (ν n)) (hρ : ∀ n, (ν n).map (F n) = ρ n) {Y : ∀ n, T n → ℝ}
    (hY : ∀ n, AEStronglyMeasurable (Y n) (ρ n)) :
    PolyMoments ρ Y ↔ PolyMoments ν fun n ω => Y n (F n ω) := by
  have he (n : ℕ) (p : ℝ≥0∞) : eLpNorm (Y n) p (ρ n) = eLpNorm (fun ω => Y n (F n ω)) p (ν n) := by
    have hYn := hY n
    rw [← hρ n] at hYn ⊢
    exact eLpNorm_map_measure hYn (hF n)
  simp only [PolyMoments, he]

end PolyMoments

/-- The sup norm of an independent tuple is at most the sum of the coordinates' Lᵖ norms. -/
theorem eLpNorm_norm_pi_le {ι E : Type*} [Fintype ι] [NormedAddCommGroup E] [MeasurableSpace E]
    [OpensMeasurableSpace E] [SecondCountableTopology E] (μ : ι → Measure E) [∀ i, IsProbabilityMeasure (μ i)] {p : ℝ≥0∞} (hp : 1 ≤ p) :
    eLpNorm (fun x : ι → E => ‖x‖) p (Measure.pi μ) ≤ ∑ i, eLpNorm (fun y : E => ‖y‖) p (μ i) := by
  have hsum : (fun x : ι → E => ∑ i, ‖x i‖) = ∑ i, fun x : ι → E => ‖x i‖ := by
    funext x
    simp only [Finset.sum_apply]
  calc
    _ ≤ eLpNorm (fun x : ι → E => ∑ i, ‖x i‖) p (Measure.pi μ) := by
      refine eLpNorm_mono_real continuous_norm.aestronglyMeasurable fun x => ?_
      rw [norm_norm]
      exact (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i =>
        Finset.single_le_sum (f := fun i => ‖x i‖) (fun _ _ => norm_nonneg _) (Finset.mem_univ i)
    _ ≤ ∑ i, eLpNorm (fun x : ι → E => ‖x i‖) p (Measure.pi μ) := hsum ▸ eLpNorm_sum_le hp
    _ = _ := Finset.sum_congr rfl fun i _ => by
      rw [← (measurePreserving_eval μ i).map_eq, eLpNorm_map_measure continuous_norm.aestronglyMeasurable
        (measurePreserving_eval μ i).measurable.aemeasurable]
      rfl

/-- Iid tuples over index sets of polynomial size have polynomially growing sup-norm moments. -/
theorem polyMoments_pi {ι : ℕ → Type*} [∀ n, Fintype (ι n)] {a b : ℕ}
    (hcard : ∀ n, Fintype.card (ι n) ≤ a * (n + 1) ^ b) {E : Type*} [NormedAddCommGroup E] [MeasurableSpace E]
    [OpensMeasurableSpace E] [SecondCountableTopology E] (μ : Measure E) [IsProbabilityMeasure μ]
    (hμ : ∀ p : ℝ, 1 ≤ p → eLpNorm (fun y : E => ‖y‖) (ENNReal.ofReal p) μ ≠ ∞) :
    PolyMoments (fun n => Measure.pi fun _ : ι n => μ) fun _ x => ‖x‖ := fun p hp => by
  refine ⟨a * eLpNorm (fun y : E => ‖y‖) (ENNReal.ofReal p) μ,
    ENNReal.mul_ne_top (ENNReal.natCast_ne_top a) (hμ p hp), b, Eventually.of_forall fun n => ?_⟩
  refine (eLpNorm_norm_pi_le _ (ENNReal.one_le_ofReal.2 hp)).trans ?_
  rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_right_comm]
  gcongr
  exact_mod_cast hcard n

/-- A tail O(n^-s) and a 2q-th moment O(n^r) with s ≥ 2q(r+1) give the Lq root rate [TP4b:4420-4421]: split |Y| at
    n^(-1/2+ε/2) and bound the large part by Hölder against the tail probability. -/
theorem lpRate_of_tail [∀ n, IsProbabilityMeasure (ν n)] {Y : ∀ n, Ω n → ℝ} (hY : ∀ n, Measurable (Y n))
    {q : ℝ} (hq : 1 ≤ q) {C : ℝ≥0∞} (hC : C ≠ ∞) {r s : ℕ}
    (hr : ∀ᶠ n in atTop, eLpNorm (Y n) (ENNReal.ofReal (2 * q)) (ν n) ≤ C * ((n : ℝ≥0∞) + 1) ^ r)
    (hs : 2 * q * ((r : ℝ) + 1) ≤ s) (hs₀ : s ≠ 0)
    (ht : RootRate (.poly s hs₀) ν Y) {ε : ℝ} (hε : 0 < ε) :
    Tendsto (fun n : ℕ => (n : ℝ≥0∞) ^ ((1 / 2 : ℝ) - ε) * eLpNorm (Y n) (ENNReal.ofReal q) (ν n))
      atTop (𝓝 0) := by
  obtain ⟨B, hB, htail⟩ := ht (ε / 2) (half_pos hε) 1 one_pos
  have hq₀ : 0 < q := zero_lt_one.trans_le hq
  let e : ℝ := 1 / (2 * q)
  have he : 0 < e := by positivity
  let K : ℝ := C.toReal * 2 ^ r * B.toReal ^ e
  -- The real bound tends to zero.
  have hlim : Tendsto (fun n : ℕ => (n : ℝ) ^ (-(ε / 2)) + K * (n : ℝ) ^ (-(1 / 2 : ℝ))) atTop (𝓝 0) := by
    have h₁ := (tendsto_rpow_neg_atTop (half_pos hε)).comp tendsto_natCast_atTop_atTop
    have h₂ := ((tendsto_rpow_neg_atTop one_half_pos).comp tendsto_natCast_atTop_atTop).const_mul K
    simpa only [mul_zero, add_zero, Function.comp_def] using h₁.add h₂
  have hlim' : Tendsto (fun n : ℕ => ENNReal.ofReal ((n : ℝ) ^ (-(ε / 2)) + K * (n : ℝ) ^ (-(1 / 2 : ℝ))))
      atTop (𝓝 0) := by
    simpa only [ENNReal.ofReal_zero] using ENNReal.tendsto_ofReal hlim
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hlim'
    (Eventually.of_forall fun _ => zero_le) ?_
  filter_upwards [hr, eventually_ge_atTop 1] with n hn hn₁
  obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
  set N : ℝ := ((m + 1 : ℕ) : ℝ) with hN
  have hn₀ : 0 < N := by positivity
  have hN₁ : 1 ≤ N := by
    rw [hN]
    exact_mod_cast Nat.succ_pos m
  let t : ℝ := N ^ (-(1 / 2 : ℝ) + ε / 2)
  let A := {ω | 1 * t ≤ |Y (m + 1) ω|}
  have hA : MeasurableSet A := measurableSet_le measurable_const (continuous_abs.measurable.comp (hY (m + 1)))
  have hcast : ((m + 1 : ℕ) : ℝ≥0∞) = ENNReal.ofReal N := by rw [hN, ENNReal.ofReal_natCast]
  -- Small values: |Y| < t off the tail event.
  have hsmall : eLpNorm (Aᶜ.indicator (Y (m + 1))) (ENNReal.ofReal q) (ν (m + 1)) ≤ ENNReal.ofReal t := by
    refine (eLpNorm_le_of_ae_bound ((hY _).indicator hA.compl).aestronglyMeasurable
      (Eventually.of_forall fun ω => ?_)).trans_eq (by rw [measure_univ, ENNReal.one_rpow, one_mul])
    by_cases hω : ω ∈ A
    · rw [Set.indicator_of_notMem (Set.notMem_compl_iff.2 hω), norm_zero]
      exact Real.rpow_nonneg hn₀.le _
    · rw [Set.indicator_of_mem hω, Real.norm_eq_abs]
      exact (lt_of_not_ge (by simpa only [A, one_mul, Set.mem_ofPred_eq] using hω)).le
  -- Large values: Hölder against the indicator of the tail event.
  have hlarge : eLpNorm (A.indicator (Y (m + 1))) (ENNReal.ofReal q) (ν (m + 1)) ≤
      eLpNorm (Y (m + 1)) (ENNReal.ofReal (2 * q)) (ν (m + 1)) * ν (m + 1) A ^ e := by
    have h2q : ENNReal.ofReal (2 * q) = 2 * ENNReal.ofReal q := by
      rw [ENNReal.ofReal_mul (by norm_num), ENNReal.ofReal_ofNat]
    have : ENNReal.HolderTriple (2 * ENNReal.ofReal q) (2 * ENNReal.ofReal q) (ENNReal.ofReal q) := ⟨by
      rw [ENNReal.mul_inv (Or.inl two_ne_zero) (Or.inl ENNReal.ofNat_ne_top), ← add_mul,
        ENNReal.inv_two_add_inv_two, one_mul]⟩
    have hfun : A.indicator (Y (m + 1)) = fun ω => Y (m + 1) ω * A.indicator (fun _ => (1 : ℝ)) ω := by
      funext ω
      by_cases hω : ω ∈ A <;> simp [hω]
    rw [hfun, h2q]
    refine (eLpNorm_le_eLpNorm_mul_eLpNorm_of_norm (p := 2 * ENNReal.ofReal q) (q := 2 * ENNReal.ofReal q)
      (fun u v : ℝ => u * v) 1 continuous_mul
      (hY _).aestronglyMeasurable (aestronglyMeasurable_const.indicator hA)
      (Eventually.of_forall fun ω => by simp [norm_mul])).trans_eq ?_
    rw [ENNReal.coe_one, one_mul, eLpNorm_indicator_const hA.nullMeasurableSet
      (by simp [hq₀]) (ENNReal.mul_ne_top ENNReal.ofNat_ne_top ENNReal.ofReal_ne_top), enorm_one, one_mul,
      ENNReal.toReal_mul, ENNReal.toReal_ofReal hq₀.le]
    rfl
  -- The tail probability is at most B/n^s.
  have hprob : ν (m + 1) A ≤ ENNReal.ofReal (B.toReal / N ^ s) := by
    rw [hN, ofReal_div_pow, ENNReal.ofReal_toReal hB]
    exact htail m
  have hbound : eLpNorm (Y (m + 1)) (ENNReal.ofReal q) (ν (m + 1)) ≤
      ENNReal.ofReal (t + C.toReal * (N + 1) ^ r * (B.toReal / N ^ s) ^ e) := by
    calc
      _ = eLpNorm (Aᶜ.indicator (Y (m + 1)) + A.indicator (Y (m + 1))) (ENNReal.ofReal q) (ν (m + 1)) := by
        rw [Set.indicator_compl_add_self]
      _ ≤ ENNReal.ofReal t + C * (((m + 1 : ℕ) : ℝ≥0∞) + 1) ^ r * ENNReal.ofReal (B.toReal / N ^ s) ^ e :=
        (eLpNorm_add_le (ENNReal.one_le_ofReal.2 hq)).trans (add_le_add hsmall (hlarge.trans (by gcongr)))
      _ = _ := by
        rw [ENNReal.ofReal_add (Real.rpow_nonneg hn₀.le _) (by positivity), ENNReal.ofReal_mul (by positivity),
          ENNReal.ofReal_mul ENNReal.toReal_nonneg, ENNReal.ofReal_toReal hC, ENNReal.ofReal_pow (by positivity),
          ENNReal.ofReal_add hn₀.le zero_le_one, ENNReal.ofReal_one, ← hcast,
          ENNReal.ofReal_rpow_of_nonneg (x := B.toReal / N ^ s) (by positivity) he.le]
  -- n^(1/2-ε) t = n^(-ε/2), and the Hölder term is O(n^-1/2) because s e ≥ r + 1.
  have hse : (r : ℝ) + 1 ≤ s * e := by
    dsimp only [e]
    rw [mul_one_div, le_div_iff₀ (by positivity)]
    linarith
  have ht' : N ^ ((1 / 2 : ℝ) - ε) * t = N ^ (-(ε / 2)) := by
    rw [← Real.rpow_add hn₀]
    ring_nf
  have hpos : 0 < N ^ ((s : ℝ) * e) := Real.rpow_pos_of_pos hn₀ _
  have key : N ^ ((1 / 2 : ℝ) - ε) * ((N + 1) ^ r * (B.toReal / N ^ s) ^ e) ≤
      2 ^ r * B.toReal ^ e * N ^ (-(1 / 2 : ℝ)) := by
    rw [Real.div_rpow ENNReal.toReal_nonneg (by positivity), ← Real.rpow_natCast N s, ← Real.rpow_mul hn₀.le]
    have h1 : N ^ ((1 / 2 : ℝ) - ε) ≤ N ^ (1 / 2 : ℝ) := Real.rpow_le_rpow_of_exponent_le hN₁ (by linarith)
    have h2 : (N + 1) ^ r ≤ 2 ^ r * N ^ (r : ℝ) := by
      rw [Real.rpow_natCast, ← mul_pow]
      exact pow_le_pow_left₀ (by positivity) (by linarith) r
    have h3 : N ^ (1 / 2 : ℝ) * N ^ (r : ℝ) ≤ N ^ (-(1 / 2 : ℝ)) * N ^ ((s : ℝ) * e) := by
      rw [← Real.rpow_add hn₀, ← Real.rpow_add hn₀]
      exact Real.rpow_le_rpow_of_exponent_le hN₁ (by linarith)
    calc
      _ ≤ N ^ (1 / 2 : ℝ) * (2 ^ r * N ^ (r : ℝ) * (B.toReal ^ e / N ^ ((s : ℝ) * e))) := by gcongr
      _ = 2 ^ r * B.toReal ^ e * (N ^ (1 / 2 : ℝ) * N ^ (r : ℝ)) / N ^ ((s : ℝ) * e) := by ring
      _ ≤ 2 ^ r * B.toReal ^ e * (N ^ (-(1 / 2 : ℝ)) * N ^ ((s : ℝ) * e)) / N ^ ((s : ℝ) * e) := by gcongr
      _ = _ := by field_simp
  calc
    _ ≤ ENNReal.ofReal (N ^ ((1 / 2 : ℝ) - ε)) * ENNReal.ofReal (t + C.toReal * (N + 1) ^ r *
        (B.toReal / N ^ s) ^ e) := by
      rw [hcast, ENNReal.ofReal_rpow_of_pos hn₀]
      gcongr
    _ = ENNReal.ofReal (N ^ ((1 / 2 : ℝ) - ε) * (t + C.toReal * (N + 1) ^ r * (B.toReal / N ^ s) ^ e)) :=
      (ENNReal.ofReal_mul (Real.rpow_nonneg hn₀.le _)).symm
    _ ≤ _ := by
      refine ENNReal.ofReal_le_ofReal ?_
      calc
        _ = N ^ ((1 / 2 : ℝ) - ε) * t +
            C.toReal * (N ^ ((1 / 2 : ℝ) - ε) * ((N + 1) ^ r * (B.toReal / N ^ s) ^ e)) := by ring
        _ ≤ N ^ (-(ε / 2)) + C.toReal * (2 ^ r * B.toReal ^ e * N ^ (-(1 / 2 : ℝ))) := by
          rw [ht']
          gcongr
        _ = _ := by
          dsimp only [K]
          ring

end TensorEngine.Programs.OuterNG
