import TensorEngine.Proofs.WidthRegion.PsiClose
import TensorEngine.Proofs.WidthRegion.Comparison
import TensorEngine.Proofs.Programs.Rate.IID

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal NNReal
open TensorEngine.Programs (stdPi)

noncomputable section

namespace TensorEngine.WidthRegion

section
variable {v : ℝ → ℝ} {C : ℝ} {p : ℕ}

/-- Averages of v along iid standard coordinates, shifted and scaled, concentrate polynomially around
    the Gaussian average, with a constant polynomial in 1 + |M| + √V. -/
lemma iid_fibre_tail (hvm : Measurable v) (hv : ∀ t, |v t| ≤ C * (1 + |t| ^ p)) (hC : 0 ≤ C)
    {s : ℕ} (hs : 0 < s) {ε : ℝ} (hε : 0 < ε) {n : ℕ} (hn : 0 < n) (M V R : ℝ) (hV : 0 ≤ V)
    (hR : 1 + |M| + √V ≤ R) :
    stdPi n {x | ε ≤ |(∑ j, v (M + √V * x j)) / n - Psi v M V.toNNReal|} ≤
      ENNReal.ofReal (((4 * (s : ℝ)) ^ (2 * s) *
        ((2 * C) ^ (2 * s) * R ^ (p * (2 * s)) * kap (p * (2 * s)))) / (ε ^ (2 * s) * (n : ℝ) ^ s)) := by
  let f : ℝ → ℝ := fun t => v (M + √V * t)
  have hsq : ((NNReal.sqrt V.toNNReal : ℝ≥0) : ℝ) = √V := by
    rw [Real.coe_sqrt, Real.coe_toNNReal _ hV]
  have hmean : ∫ t, f t ∂gaussianReal 0 1 = Psi v M V.toNNReal := by
    rw [psi_eq v M V.toNNReal hvm, hsq]
  obtain ⟨hI, hB⟩ := poly_moment_bound hvm hv hC (2 * s) M (√V) (Real.sqrt_nonneg _)
  have hfm : Measurable f := hvm.comp (measurable_const.add (measurable_const.mul measurable_id))
  have hL : MemLp f (2 * (s : ℝ≥0∞)) (gaussianReal 0 1) := by
    have h2s : (2 * (s : ℝ≥0∞)) = ((2 * s : ℕ) : ℝ≥0∞) := by push_cast; ring
    rw [h2s]
    refine (integrable_norm_rpow_iff hfm.aestronglyMeasurable (by exact_mod_cast (by omega : 2 * s ≠ 0))
      (ENNReal.natCast_ne_top _)).1 ?_
    simp only [ENNReal.toReal_natCast, Real.rpow_natCast, Real.norm_eq_abs]
    exact hI
  have h := TensorEngine.Rate.iid_average_tail_even (gaussianReal 0 1) f hs hL hε hn
  rw [hmean] at h
  refine h.trans (ENNReal.ofReal_le_ofReal ?_)
  have hbound : ∫ y, |f y| ^ (2 * s) ∂gaussianReal 0 1 ≤
      (2 * C) ^ (2 * s) * R ^ (p * (2 * s)) * kap (p * (2 * s)) := by
    refine hB.trans ?_
    have := kap_nonneg (p * (2 * s))
    have h1 : (1 + |M| + √V) ^ (p * (2 * s)) ≤ R ^ (p * (2 * s)) :=
      pow_le_pow_left₀ (by positivity) hR _
    have h2 : 0 ≤ (2 * C) ^ (2 * s) := by positivity
    gcongr
  refine div_le_div_of_nonneg_right ?_ (by positivity)
  exact mul_le_mul_of_nonneg_left hbound (by positivity)

end

/-- The last coordinate of the centred vector z - mean z. -/
def lastCentred (n : ℕ) (z : Fin (n + 1) → ℝ) : ℝ := z (Fin.last n) - (∑ k, z k) / ((n + 1 : ℕ) : ℝ)

lemma measurable_lastCentred (n : ℕ) : Measurable (lastCentred n) := by
  unfold lastCentred
  fun_prop

lemma lastCentred_law (n : ℕ) :
    (stdPi (n + 1)).map (lastCentred n) = gaussianReal 0 ((n : ℝ) / (n + 1)).toNNReal := by
  have h := TensorEngine.Programs.Stab.map_sum_gaussian (ι := Fin (n + 1))
    (fun p => if p = Fin.last n then 1 - 1 / ((n : ℝ) + 1) else -(1 / ((n : ℝ) + 1)))
  have hf : (fun z : Fin (n + 1) → ℝ => ∑ k, z k *
      (if k = Fin.last n then 1 - 1 / ((n : ℝ) + 1) else -(1 / ((n : ℝ) + 1)))) = lastCentred n := by
    funext z
    unfold lastCentred
    rw [Fin.sum_univ_castSucc]
    simp only [Fin.castSucc_ne_last, if_false, if_true]
    have : ∑ i : Fin n, z i.castSucc * (-(1 / ((n : ℝ) + 1))) =
        -((∑ i : Fin n, z i.castSucc) / ((n : ℝ) + 1)) := by
      rw [Finset.sum_div, ← Finset.sum_neg_distrib]
      exact Finset.sum_congr rfl fun i _ => by ring
    rw [this, Fin.sum_univ_castSucc]
    push_cast
    ring
  have hs : ∑ k : Fin (n + 1),
      (if k = Fin.last n then 1 - 1 / ((n : ℝ) + 1) else -(1 / ((n : ℝ) + 1))) ^ 2 =
        (n : ℝ) / (n + 1) := by
    rw [Fin.sum_univ_castSucc]
    simp only [Fin.castSucc_ne_last, if_false, if_true, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul]
    field_simp
    ring
  rw [hf, hs] at h
  exact h


lemma kap_mono_gauss (q : ℕ) {σ2 : ℝ≥0} (h : (σ2 : ℝ) ≤ 1) :
    ∫ x, (1 + |x|) ^ q ∂gaussianReal 0 σ2 ≤ kap q := by
  rw [gaussianReal_eq_map_affine 0 σ2, integral_map (by fun_prop) (by fun_prop)]
  unfold kap
  refine integral_mono_of_nonneg (Filter.Eventually.of_forall fun t => by positivity)
    (Limits.integrable_one_add_abs_pow q 1) (Filter.Eventually.of_forall fun t => ?_)
  have hs : (NNReal.sqrt σ2 : ℝ) ≤ 1 := by
    rw [Real.coe_sqrt]
    exact Real.sqrt_le_one.2 h
  have : |0 + (NNReal.sqrt σ2 : ℝ) * t| ≤ |t| := by
    rw [zero_add, abs_mul, abs_of_nonneg (NNReal.coe_nonneg _)]
    exact mul_le_of_le_one_left (abs_nonneg t) hs
  exact pow_le_pow_left₀ (by positivity) (by linarith) q

/-- Markov for the last centred coordinate: a polynomial of it is rarely large. -/
lemma lastCoord_tail (n : ℕ) {K₀ : ℝ} (hK₀ : 0 ≤ K₀) (p k : ℕ) {T : ℝ} (hT : 0 < T) :
    stdPi (n + 1) {z | T ≤ K₀ * (1 + |lastCentred n z|) ^ p} ≤
      ENNReal.ofReal (K₀ ^ k * kap (p * k) / T ^ k) := by
  let G : ℝ → ℝ := fun x => (K₀ * (1 + |x|) ^ p) ^ k
  have hG : ∀ x, G x = K₀ ^ k * (1 + |x|) ^ (p * k) := fun x => by
    simp only [G]
    rw [mul_pow, ← pow_mul]
  have hGm : Measurable G := by
    unfold G
    fun_prop
  have hσ : ((((n : ℝ) / (n + 1)).toNNReal : ℝ≥0) : ℝ) ≤ 1 := by
    rw [Real.coe_toNNReal _ (by positivity)]
    rw [div_le_one (by positivity)]
    linarith
  have hGint : Integrable G (gaussianReal 0 ((n : ℝ) / (n + 1)).toNNReal) := by
    rw [show G = fun x => K₀ ^ k * (1 + |x|) ^ (p * k) from funext hG]
    exact (Limits.integrable_one_add_abs_pow (p * k) _).const_mul _
  have hint : Integrable (fun z => G (lastCentred n z)) (stdPi (n + 1)) := by
    have := (integrable_map_measure hGm.aestronglyMeasurable (measurable_lastCentred n).aemeasurable).1
      (by rw [lastCentred_law]; exact hGint)
    exact this
  have hnonneg : 0 ≤ᵐ[stdPi (n + 1)] fun z => G (lastCentred n z) :=
    Filter.Eventually.of_forall fun z => by
      simp only [Pi.zero_apply, G]
      positivity
  have hmean : ∫ z, G (lastCentred n z) ∂stdPi (n + 1) ≤ K₀ ^ k * kap (p * k) := by
    rw [← integral_map (measurable_lastCentred n).aemeasurable hGm.aestronglyMeasurable,
      lastCentred_law]
    simp_rw [hG]
    rw [integral_const_mul]
    exact mul_le_mul_of_nonneg_left (kap_mono_gauss _ hσ) (by positivity)
  have hmk := mul_meas_ge_le_integral_of_nonneg hnonneg hint (T ^ k)
  have hsub : {z : Fin (n + 1) → ℝ | T ≤ K₀ * (1 + |lastCentred n z|) ^ p} ⊆
      {z | T ^ k ≤ G (lastCentred n z)} := fun z hz =>
    pow_le_pow_left₀ hT.le hz k
  refine (measure_mono hsub).trans ?_
  rw [← ofReal_measureReal (measure_ne_top _ _)]
  refine ENNReal.ofReal_le_ofReal ?_
  rw [le_div_iff₀ (pow_pos hT k), mul_comm]
  exact hmk.trans hmean


/-- Average of v over the b coordinates of the exact conditional vector M + √V (z - mean z). -/
def Yavg (v : ℝ → ℝ) (b : ℕ) (M V : ℝ) (z : Fin b → ℝ) : ℝ :=
  (∑ j, v (M + √V * (z j - (∑ k, z k) / b))) / b

section
variable {v : ℝ → ℝ} {C : ℝ} {p : ℕ}

lemma abs_psi_le (hvm : Measurable v) (hv : ∀ t, |v t| ≤ C * (1 + |t| ^ p)) (hC : 0 ≤ C) (M V R : ℝ)
    (hV : 0 ≤ V) (hR : 1 + |M| + √V ≤ R) :
    |Psi v M V.toNNReal| ≤ 2 * C * R ^ p * kap p := by
  have hsq : ((NNReal.sqrt V.toNNReal : ℝ≥0) : ℝ) = √V := by
    rw [Real.coe_sqrt, Real.coe_toNNReal _ hV]
  rw [psi_eq v M V.toNNReal hvm, hsq]
  have hint : Integrable (fun t : ℝ => 2 * C * R ^ p * (1 + |t|) ^ p) (gaussianReal 0 1) :=
    (Limits.integrable_one_add_abs_pow p 1).const_mul _
  have hfm : Measurable fun t : ℝ => v (M + √V * t) :=
    hvm.comp (measurable_const.add (measurable_const.mul measurable_id))
  have hpt (t : ℝ) : |v (M + √V * t)| ≤ 2 * C * R ^ p * (1 + |t|) ^ p := by
    refine (poly_pointwise hv hC M (√V) t (Real.sqrt_nonneg _)).trans ?_
    have h1 : (1 + |M| + √V) ^ p ≤ R ^ p := pow_le_pow_left₀ (by positivity) hR p
    have h2 : 0 ≤ (1 + |t|) ^ p := by positivity
    have h3 : 0 ≤ 2 * C := by positivity
    gcongr
  calc |∫ t, v (M + √V * t) ∂gaussianReal 0 1| ≤ ∫ t, |v (M + √V * t)| ∂gaussianReal 0 1 :=
        abs_integral_le_integral_abs
    _ ≤ ∫ t, 2 * C * R ^ p * (1 + |t|) ^ p ∂gaussianReal 0 1 :=
        integral_mono_of_nonneg (Filter.Eventually.of_forall fun t => abs_nonneg _) hint
          (Filter.Eventually.of_forall hpt)
    _ = _ := by rw [integral_const_mul]; rfl


lemma measurable_centredHead (n : ℕ) : Measurable (centredHead n) := by
  unfold centredHead
  fun_prop

/-- The class-b miss probability in a fibre: iid concentration through the √b domination, plus the last
    coordinate by Markov. -/
lemma fibre_bound_raw (hvm : Measurable v) (hv : ∀ t, |v t| ≤ C * (1 + |t| ^ p)) (hC : 0 ≤ C)
    {s : ℕ} (hs : 0 < s) {ε : ℝ} (hε : 0 < ε) {n : ℕ} (hn : 0 < n) (M V R : ℝ) (hV : 0 ≤ V)
    (hR : 1 + |M| + √V ≤ R) (k : ℕ)
    (hΨ : 2 * C * R ^ p * kap p ≤ ε * ((n : ℝ) + 1) / 4) :
    stdPi (n + 1) {z | ε ≤ |Yavg v (n + 1) M V z - Psi v M V.toNNReal|} ≤
      ENNReal.ofReal (√((n : ℝ) + 1)) *
        ENNReal.ofReal (((4 * (s : ℝ)) ^ (2 * s) *
          ((2 * C) ^ (2 * s) * R ^ (p * (2 * s)) * kap (p * (2 * s)))) /
            ((ε / 2) ^ (2 * s) * (n : ℝ) ^ s)) +
      ENNReal.ofReal ((2 * C * R ^ p) ^ k * kap (p * k) / (ε * ((n : ℝ) + 1) / 4) ^ k) := by
  set Ψ := Psi v M V.toNNReal with hΨdef
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  set T : ℝ := ε * ((n : ℝ) + 1) / 4 with hT
  have hR1 : 1 ≤ R := by linarith [abs_nonneg M, Real.sqrt_nonneg V]
  have hR0 : 0 ≤ R := by linarith
  have hT0 : 0 < T := by rw [hT]; positivity
  set E' : Set (Fin n → ℝ) := {x | ε / 2 ≤ |(∑ j, v (M + √V * x j)) / n - Ψ|} with hE'
  set EL : Set (Fin (n + 1) → ℝ) := {z | T ≤ (2 * C * R ^ p) * (1 + |lastCentred n z|) ^ p} with hEL
  have hE'm : MeasurableSet E' := by
    have hm : Measurable fun x : Fin n → ℝ => (∑ j, v (M + √V * x j)) / n - Ψ := by
      have : Measurable v := hvm
      fun_prop
    exact measurableSet_le measurable_const (continuous_abs.measurable.comp hm)
  have hΨle : |Ψ| ≤ T := (abs_psi_le hvm hv hC M V R hV hR).trans hΨ
  have hsub : {z | ε ≤ |Yavg v (n + 1) M V z - Ψ|} ⊆ (centredHead n) ⁻¹' E' ∪ EL := by
    intro z hz
    by_contra hnot
    simp only [Set.mem_union, Set.mem_preimage, not_or, hE', hEL, Set.mem_setOf_eq, not_le] at hnot hz
    obtain ⟨hA, hL⟩ := hnot
    have hY : Yavg v (n + 1) M V z =
        (∑ j : Fin n, v (M + √V * centredHead n z j) + v (M + √V * lastCentred n z)) / ((n + 1 : ℕ) : ℝ) := by
      unfold Yavg
      rw [Fin.sum_univ_castSucc]
      rfl
    have hw : |v (M + √V * lastCentred n z)| ≤ 2 * C * R ^ p * (1 + |lastCentred n z|) ^ p := by
      refine (poly_pointwise hv hC M (√V) _ (Real.sqrt_nonneg _)).trans ?_
      have h1 : (1 + |M| + √V) ^ p ≤ R ^ p := pow_le_pow_left₀ (by positivity) hR p
      have h2 : 0 ≤ (1 + |lastCentred n z|) ^ p := by positivity
      have h3 : 0 ≤ 2 * C := by positivity
      gcongr
    set A := (∑ j : Fin n, v (M + √V * centredHead n z j)) / n with hAdef
    have hS : ∑ j : Fin n, v (M + √V * centredHead n z j) = n * A := by
      rw [hAdef]
      field_simp
    set w := v (M + √V * lastCentred n z) with hwdef
    have hid : Yavg v (n + 1) M V z - Ψ =
        ((n : ℝ) / (n + 1)) * (A - Ψ) + (w - Ψ) / ((n : ℝ) + 1) := by
      rw [hY, hS]
      push_cast
      field_simp
      ring
    have hfrac : (n : ℝ) / (n + 1) ≤ 1 := by
      rw [div_le_one (by positivity)]
      linarith
    have h1 : |((n : ℝ) / (n + 1)) * (A - Ψ)| ≤ |A - Ψ| := by
      rw [abs_mul, abs_of_nonneg (by positivity)]
      exact mul_le_of_le_one_left (abs_nonneg _) hfrac
    have h2 : |(w - Ψ) / ((n : ℝ) + 1)| ≤ (T + T) / ((n : ℝ) + 1) := by
      rw [abs_div, abs_of_pos (show (0 : ℝ) < (n : ℝ) + 1 by positivity)]
      refine div_le_div_of_nonneg_right ?_ (show (0 : ℝ) ≤ (n : ℝ) + 1 by positivity)
      calc |w - Ψ| ≤ |w| + |Ψ| := abs_sub _ _
        _ ≤ T + T := add_le_add (by linarith) hΨle
    have h3 : (T + T) / ((n : ℝ) + 1) = ε / 2 := by
      rw [hT]
      field_simp
      ring
    rw [hid] at hz
    have := (abs_add_le (((n : ℝ) / (n + 1)) * (A - Ψ)) ((w - Ψ) / ((n : ℝ) + 1)))
    have hAlt : |A - Ψ| < ε / 2 := hA
    linarith
  have hch : Measurable (centredHead n) := measurable_centredHead n
  have hmapA : stdPi (n + 1) ((centredHead n) ⁻¹' E') ≤
      ENNReal.ofReal (√((n : ℝ) + 1)) *
        ENNReal.ofReal (((4 * (s : ℝ)) ^ (2 * s) *
          ((2 * C) ^ (2 * s) * R ^ (p * (2 * s)) * kap (p * (2 * s)))) /
            ((ε / 2) ^ (2 * s) * (n : ℝ) ^ s)) := by
    rw [← Measure.map_apply hch hE'm]
    refine (centredHead_dominated hn E').trans ?_
    rw [Measure.smul_apply, smul_eq_mul]
    exact mul_le_mul' le_rfl (iid_fibre_tail hvm hv hC hs (half_pos hε) hn M V R hV hR)
  have hL := lastCoord_tail n (K₀ := 2 * C * R ^ p) (by positivity) p k hT0
  refine (measure_mono hsub).trans ((measure_union_le _ _).trans (add_le_add hmapA hL))


lemma sqrt_div_pow_le {n s : ℕ} (hn : 0 < n) :
    √((n : ℝ) + 1) / (n : ℝ) ^ (s + 1) ≤ 2 ^ (s + 1) / ((n : ℝ) + 1) ^ s := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have hn1 : (1 : ℝ) ≤ n := by exact_mod_cast hn
  have hb : (0 : ℝ) < (n : ℝ) + 1 := by positivity
  have hsq : √((n : ℝ) + 1) ≤ (n : ℝ) + 1 := by
    have h1 : (1 : ℝ) ≤ (n : ℝ) + 1 := by linarith
    calc √((n : ℝ) + 1) ≤ √(((n : ℝ) + 1) ^ 2) := Real.sqrt_le_sqrt (by nlinarith)
      _ = (n : ℝ) + 1 := Real.sqrt_sq hb.le
  have hhalf : ((n : ℝ) + 1) / 2 ≤ n := by linarith
  have hpow : (((n : ℝ) + 1) / 2) ^ (s + 1) ≤ (n : ℝ) ^ (s + 1) :=
    pow_le_pow_left₀ (by positivity) hhalf _
  rw [div_le_div_iff₀ (by positivity) (by positivity)]
  calc √((n : ℝ) + 1) * ((n : ℝ) + 1) ^ s ≤ ((n : ℝ) + 1) * ((n : ℝ) + 1) ^ s :=
        mul_le_mul_of_nonneg_right hsq (by positivity)
    _ = ((n : ℝ) + 1) ^ (s + 1) := by ring
    _ = 2 ^ (s + 1) * (((n : ℝ) + 1) / 2) ^ (s + 1) := by
        rw [div_pow, mul_div_cancel₀ _ (by positivity)]
    _ ≤ 2 ^ (s + 1) * (n : ℝ) ^ (s + 1) := mul_le_mul_of_nonneg_left hpow (by positivity)

/-- A polynomial fibre bound: with R ≥ 1 + |M| + √V, the miss probability is at most K R^N / b^s. -/
lemma fibre_bound (hvm : Measurable v) (hv : ∀ t, |v t| ≤ C * (1 + |t| ^ p)) (hC : 0 ≤ C) (s : ℕ)
    {ε : ℝ} (hε : 0 < ε) :
    ∃ K : ℝ, 0 ≤ K ∧ ∀ (n : ℕ), 0 < n → ∀ M V R : ℝ, 0 ≤ V → 1 + |M| + √V ≤ R →
      2 * C * R ^ p * kap p ≤ ε * ((n : ℝ) + 1) / 4 →
      stdPi (n + 1) {z | ε ≤ |Yavg v (n + 1) M V z - Psi v M V.toNNReal|} ≤
        ENNReal.ofReal (K * R ^ (p * (2 * (s + 1))) / ((n : ℝ) + 1) ^ s) := by
  set c₁ : ℝ := (4 * ((s + 1 : ℕ) : ℝ)) ^ (2 * (s + 1)) * ((2 * C) ^ (2 * (s + 1)) *
    kap (p * (2 * (s + 1)))) / (ε / 2) ^ (2 * (s + 1)) with hc₁
  set c₂ : ℝ := (2 * C * 4 / ε) ^ s * kap (p * s) with hc₂
  have hc₁0 : 0 ≤ c₁ := by
    have := kap_nonneg (p * (2 * (s + 1)))
    positivity
  have hc₂0 : 0 ≤ c₂ := by
    have := kap_nonneg (p * s)
    positivity
  refine ⟨c₁ * 2 ^ (s + 1) + c₂, by positivity, fun n hn M V R hV hR hΨ => ?_⟩
  have hR1 : 1 ≤ R := by linarith [abs_nonneg M, Real.sqrt_nonneg V]
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have hb : (0 : ℝ) < (n : ℝ) + 1 := by positivity
  have hraw := fibre_bound_raw hvm hv hC (s := s + 1) (Nat.succ_pos s) hε hn M V R hV hR s hΨ
  refine hraw.trans ?_
  have hB1 : 0 ≤ ((4 * ((s + 1 : ℕ) : ℝ)) ^ (2 * (s + 1)) *
      ((2 * C) ^ (2 * (s + 1)) * R ^ (p * (2 * (s + 1))) * kap (p * (2 * (s + 1))))) /
        ((ε / 2) ^ (2 * (s + 1)) * (n : ℝ) ^ (s + 1)) := by
    have := kap_nonneg (p * (2 * (s + 1)))
    have : 0 ≤ R := by linarith
    positivity
  have hB2 : 0 ≤ (2 * C * R ^ p) ^ s * kap (p * s) / (ε * ((n : ℝ) + 1) / 4) ^ s := by
    have := kap_nonneg (p * s)
    have : 0 ≤ R := by linarith
    positivity
  rw [← ENNReal.ofReal_mul (Real.sqrt_nonneg _), ← ENNReal.ofReal_add (mul_nonneg (Real.sqrt_nonneg _) hB1) hB2]
  refine ENNReal.ofReal_le_ofReal ?_
  have hRp : R ^ (p * (2 * (s + 1))) = R ^ (p * (2 * (s + 1))) := rfl
  -- first term
  have hA : √((n : ℝ) + 1) * (((4 * ((s + 1 : ℕ) : ℝ)) ^ (2 * (s + 1)) *
      ((2 * C) ^ (2 * (s + 1)) * R ^ (p * (2 * (s + 1))) * kap (p * (2 * (s + 1))))) /
        ((ε / 2) ^ (2 * (s + 1)) * (n : ℝ) ^ (s + 1))) ≤
      c₁ * 2 ^ (s + 1) * R ^ (p * (2 * (s + 1))) / ((n : ℝ) + 1) ^ s := by
    have hs1 := sqrt_div_pow_le (s := s) hn
    have : √((n : ℝ) + 1) * (((4 * ((s + 1 : ℕ) : ℝ)) ^ (2 * (s + 1)) *
        ((2 * C) ^ (2 * (s + 1)) * R ^ (p * (2 * (s + 1))) * kap (p * (2 * (s + 1))))) /
          ((ε / 2) ^ (2 * (s + 1)) * (n : ℝ) ^ (s + 1))) =
        c₁ * R ^ (p * (2 * (s + 1))) * (√((n : ℝ) + 1) / (n : ℝ) ^ (s + 1)) := by
      rw [hc₁]
      field_simp
    rw [this]
    calc c₁ * R ^ (p * (2 * (s + 1))) * (√((n : ℝ) + 1) / (n : ℝ) ^ (s + 1))
        ≤ c₁ * R ^ (p * (2 * (s + 1))) * (2 ^ (s + 1) / ((n : ℝ) + 1) ^ s) :=
          mul_le_mul_of_nonneg_left hs1 (by positivity)
      _ = _ := by ring
  -- second term
  have hB : (2 * C * R ^ p) ^ s * kap (p * s) / (ε * ((n : ℝ) + 1) / 4) ^ s ≤
      c₂ * R ^ (p * (2 * (s + 1))) / ((n : ℝ) + 1) ^ s := by
    have hRle : R ^ (p * s) ≤ R ^ (p * (2 * (s + 1))) :=
      pow_le_pow_right₀ hR1 (Nat.mul_le_mul_left p (by omega))
    have : (2 * C * R ^ p) ^ s * kap (p * s) / (ε * ((n : ℝ) + 1) / 4) ^ s =
        c₂ * R ^ (p * s) / ((n : ℝ) + 1) ^ s := by
      rw [hc₂, mul_pow, ← pow_mul, div_pow, mul_pow, mul_pow, div_pow]
      field_simp
      rw [mul_pow, mul_pow]
      ring
    rw [this]
    exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hRle hc₂0) (by positivity)
  calc _ ≤ c₁ * 2 ^ (s + 1) * R ^ (p * (2 * (s + 1))) / ((n : ℝ) + 1) ^ s +
        c₂ * R ^ (p * (2 * (s + 1))) / ((n : ℝ) + 1) ^ s := add_le_add hA hB
    _ = _ := by ring

end

end TensorEngine.WidthRegion
