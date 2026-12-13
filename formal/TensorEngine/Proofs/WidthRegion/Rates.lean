import TensorEngine.Proofs.WidthRegion.ClassBRate
import TensorEngine.Proofs.WidthRegion.Necessity

open MeasureTheory ProbabilityTheory Finset Filter Topology
open scoped ENNReal NNReal
open TensorEngine.Programs (stdPi stdG)

noncomputable section

namespace TensorEngine.WidthRegion

/-- Fast tracking: the miss probability is O(ν^(-s)) for every s. -/
def FastRate (ν : ℕ → ℕ) (m : ℕ → ℝ≥0∞) : Prop :=
  ∀ s : ℕ, ∃ C : ℝ≥0∞, C ≠ ∞ ∧ ∀ j, m j ≤ C / (ν j : ℝ≥0∞) ^ s

lemma fastRate_of_eventually {ν : ℕ → ℕ} {m : ℕ → ℝ≥0∞} (hν : ∀ j, 0 < ν j) (hm : ∀ j, m j ≤ 1)
    (h : ∀ s : ℕ, ∃ (K : ℝ) (J : ℕ), 0 ≤ K ∧ ∀ j, J ≤ j → m j ≤ ENNReal.ofReal (K / (ν j : ℝ) ^ s)) :
    FastRate ν m := by
  intro s
  obtain ⟨K, J, hK, hJ⟩ := h s
  refine ⟨ENNReal.ofReal (K + ∑ j ∈ Finset.range J, (ν j : ℝ) ^ s), ENNReal.ofReal_ne_top, fun j => ?_⟩
  have hνj : (0 : ℝ) < (ν j : ℝ) ^ s := pow_pos (Nat.cast_pos.2 (hν j)) s
  have hνE : ((ν j : ℝ≥0∞)) ^ s = ENNReal.ofReal ((ν j : ℝ) ^ s) := by
    rw [ENNReal.ofReal_pow (Nat.cast_nonneg _), ENNReal.ofReal_natCast]
  have hS : 0 ≤ ∑ j ∈ Finset.range J, (ν j : ℝ) ^ s := Finset.sum_nonneg fun i _ => by positivity
  rw [hνE, ← ENNReal.ofReal_div_of_pos hνj]
  by_cases hj : J ≤ j
  · refine (hJ j hj).trans (ENNReal.ofReal_le_ofReal ?_)
    exact div_le_div_of_nonneg_right (by linarith) hνj.le
  · push_neg at hj
    refine (hm j).trans ?_
    rw [← ENNReal.ofReal_one]
    refine ENNReal.ofReal_le_ofReal ?_
    rw [le_div_iff₀ hνj, one_mul]
    have : (ν j : ℝ) ^ s ≤ ∑ i ∈ Finset.range J, (ν i : ℝ) ^ s :=
      Finset.single_le_sum (f := fun i => (ν i : ℝ) ^ s) (fun i _ => by positivity)
        (Finset.mem_range.2 hj)
    linarith

lemma tendsto_of_fastRate {ν : ℕ → ℕ} {m : ℕ → ℝ≥0∞} (hν : Tendsto ν atTop atTop) (h : FastRate ν m) :
    Tendsto m atTop (𝓝 0) := by
  obtain ⟨C, hC, hb⟩ := h 1
  have hlim : Tendsto (fun j => C / (ν j : ℝ≥0∞) ^ 1) atTop (𝓝 0) := by
    simp only [pow_one]
    have h1 : Tendsto (fun j => (ν j : ℝ≥0∞)) atTop (𝓝 ⊤) :=
      (ENNReal.tendsto_nat_nhds_top).comp hν
    have h2 : Tendsto (fun j => ((ν j : ℝ≥0∞))⁻¹) atTop (𝓝 0) := by
      simpa using tendsto_inv_iff.2 h1
    have h3 := ENNReal.Tendsto.const_mul h2 (Or.inr hC)
    simpa [div_eq_mul_inv] using h3
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hlim (fun _ => bot_le) hb


/-- Under the width-region condition, every fixed power of 1 + γ is eventually at most ν. -/
lemma region_subpoly {a b : ℕ → ℕ} (hν : Tendsto (fun j => min (a j) (b j)) atTop atTop)
    (hr : Tendsto (fun j => regionRatio (a j) (b j)) atTop (𝓝 0)) (m : ℕ) :
    ∀ᶠ j in atTop, (1 + √((a j : ℝ) / b j)) ^ m ≤ ((min (a j) (b j) : ℕ) : ℝ) := by
  have h1 := hν.eventually_ge_atTop 2
  have h2 := (tendsto_order.1 hr).2 (1 / ((m : ℝ) + 1)) (by positivity)
  filter_upwards [h1, h2] with j hj1 hj2
  have hν2 : (2 : ℝ) ≤ ((min (a j) (b j) : ℕ) : ℝ) := by exact_mod_cast hj1
  have hlogν : 0 < Real.log ((min (a j) (b j) : ℕ) : ℝ) := Real.log_pos (by linarith)
  set γ := √((a j : ℝ) / b j) with hγ
  have hγ0 : 0 ≤ γ := Real.sqrt_nonneg _
  have hpos : 0 < 1 + γ := by linarith
  unfold regionRatio at hj2
  rw [div_lt_iff₀ hlogν] at hj2
  have hlog : (m : ℝ) * Real.log (1 + γ) ≤ Real.log ((min (a j) (b j) : ℕ) : ℝ) := by
    have hl0 : 0 ≤ Real.log (1 + γ) := Real.log_nonneg (by linarith)
    have : ((m : ℝ) + 1) * Real.log (1 + γ) < Real.log ((min (a j) (b j) : ℕ) : ℝ) := by
      have h3 : Real.log (1 + γ) < 1 / ((m : ℝ) + 1) * Real.log ((min (a j) (b j) : ℕ) : ℝ) := hj2
      calc ((m : ℝ) + 1) * Real.log (1 + γ) < ((m : ℝ) + 1) * (1 / ((m : ℝ) + 1) *
            Real.log ((min (a j) (b j) : ℕ) : ℝ)) := mul_lt_mul_of_pos_left h3 (by positivity)
        _ = _ := by field_simp
    nlinarith
  calc (1 + γ) ^ m = Real.exp ((m : ℝ) * Real.log (1 + γ)) := by
        rw [Real.exp_nat_mul, Real.exp_log hpos]
    _ ≤ Real.exp (Real.log ((min (a j) (b j) : ℕ) : ℝ)) := Real.exp_le_exp.2 hlog
    _ = _ := Real.exp_log (by linarith)


lemma missA_le_one (a b : ℕ) (f : ℝ → ℝ) (ε : ℝ) : missA a b f ε ≤ 1 := prob_le_one

lemma missB_le_one (a b : ℕ) (h v : ℝ → ℝ) (ε : ℝ) : missB a b h v ε ≤ 1 := prob_le_one

lemma missA_eq {a b : ℕ} (hb : 0 < b) {f : ℝ → ℝ} (hfm : Measurable f) (ε : ℝ) :
    missA a b f ε = stdPi a {g | ε ≤ |(∑ i, f (g i)) / a - ∫ t, f t ∂gaussianReal 0 1|} := by
  have hS : MeasurableSet {g : Fin a → ℝ | ε ≤ |(∑ i, f (g i)) / a - ∫ t, f t ∂gaussianReal 0 1|} := by
    refine measurableSet_le measurable_const (continuous_abs.measurable.comp ?_)
    have := hfm
    fun_prop
  unfold missA
  rw [← firstUse_law (a := a) hb, Measure.map_apply measurable_firstUse hS]
  rfl

/-- Class-a tracking is fast without any condition on the widths. -/
lemma classA_fast {a b : ℕ → ℕ} (ha : ∀ j, 0 < a j) (hb : ∀ j, 0 < b j) {f : ℝ → ℝ}
    (hf : PolyBdd f) {ε : ℝ} (hε : 0 < ε) :
    FastRate (fun j => min (a j) (b j)) (fun j => missA (a j) (b j) f ε) := by
  obtain ⟨hfm, C, p, hC⟩ := hf
  refine fastRate_of_eventually (fun j => lt_min (ha j) (hb j)) (fun j => missA_le_one _ _ _ _) fun s => ?_
  rcases Nat.eq_zero_or_pos s with rfl | hs
  · exact ⟨1, 0, zero_le_one, fun j _ => by simpa using missA_le_one (a j) (b j) f ε⟩
  refine ⟨((4 * (s : ℝ)) ^ (2 * s) * ((2 * C) ^ (2 * s) * 2 ^ (p * (2 * s)) * kap (p * (2 * s)))) /
    ε ^ (2 * s), 0, ?_, fun j _ => ?_⟩
  · have := kap_nonneg (p * (2 * s))
    have := nonneg_of_growth hC
    positivity
  rw [missA_eq (hb j) hfm]
  refine (class_tail hfm hC hs hε (ha j)).trans (ENNReal.ofReal_le_ofReal ?_)
  have hν : (0 : ℝ) < ((min (a j) (b j) : ℕ) : ℝ) := Nat.cast_pos.2 (lt_min (ha j) (hb j))
  have hνa : ((min (a j) (b j) : ℕ) : ℝ) ≤ (a j : ℝ) := Nat.cast_le.2 (min_le_left _ _)
  have hK : 0 ≤ (4 * (s : ℝ)) ^ (2 * s) * ((2 * C) ^ (2 * s) * 2 ^ (p * (2 * s)) * kap (p * (2 * s))) := by
    have := kap_nonneg (p * (2 * s))
    have := nonneg_of_growth hC
    positivity
  rw [div_div]
  exact div_le_div_of_nonneg_left hK (by positivity)
    (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hν.le hνa s) (by positivity))


lemma varCoeff_nonneg (h : ℝ → ℝ) : 0 ≤ varCoeff h := integral_nonneg fun t => sq_nonneg _

/-- Class-b tracking is fast on the width region. -/
lemma classB_fast {a b : ℕ → ℕ} (ha : ∀ j, 0 < a j) (hb : ∀ j, 0 < b j)
    (hν : Tendsto (fun j => min (a j) (b j)) atTop atTop)
    (hr : Tendsto (fun j => regionRatio (a j) (b j)) atTop (𝓝 0)) {h v : ℝ → ℝ} (hh : PolyBdd h)
    (hv : PolyBdd v) {ε : ℝ} (hε : 0 < ε) :
    FastRate (fun j => min (a j) (b j)) (fun j => missB (a j) (b j) h v ε) := by
  obtain ⟨hhm, Ch, ph, hhC⟩ := hh
  obtain ⟨hvm, Cv, pv, hvC⟩ := hv
  refine fastRate_of_eventually (fun j => lt_min (ha j) (hb j)) (fun j => missB_le_one _ _ _ _ _) fun s => ?_
  rcases Nat.eq_zero_or_pos s with rfl | hs
  · exact ⟨1, 0, zero_le_one, fun j _ => by simpa using missB_le_one (a j) (b j) h v ε⟩
  rcases (varCoeff_nonneg h).eq_or_lt with h0 | hpos
  · refine ⟨0, 0, le_rfl, fun j _ => ?_⟩
    rw [missB_zero_var (ha j) (hb j) hhm hvm hhC h0.symm hε]
    exact zero_le _
  · obtain ⟨K, m, N₀, hK, hmain⟩ := classB_rate hhm hvm hhC hvC hpos hε hs
    have hev := (hν.eventually_ge_atTop N₀).and (region_subpoly hν hr m)
    obtain ⟨J, hJ⟩ := eventually_atTop.1 hev
    exact ⟨K, J, hK, fun j hj => hmain (a j) (b j) (hJ j hj).1 (hJ j hj).2⟩

/-- Every fixed polynomial test tracks at every polynomial rate. -/
def TwoUseFast (a b : ℕ → ℕ) : Prop :=
  ∀ h f v : ℝ → ℝ, PolyBdd h → PolyBdd f → PolyBdd v → ∀ ε : ℝ, 0 < ε →
    FastRate (fun j => min (a j) (b j)) (fun j => missA (a j) (b j) f ε) ∧
    FastRate (fun j => min (a j) (b j)) (fun j => missB (a j) (b j) h v ε)

/-- Every fixed polynomial test tracks in probability. -/
def TwoUseProb (a b : ℕ → ℕ) : Prop :=
  ∀ h f v : ℝ → ℝ, PolyBdd h → PolyBdd f → PolyBdd v → ∀ ε : ℝ, 0 < ε →
    Tendsto (fun j => missA (a j) (b j) f ε) atTop (𝓝 0) ∧
    Tendsto (fun j => missB (a j) (b j) h v ε) atTop (𝓝 0)

lemma polyBdd_hSign : PolyBdd hSign :=
  ⟨measurable_hSign, 1, 0, fun t => by
    unfold hSign
    split_ifs <;> simp⟩

lemma polyBdd_pow (k : ℕ) : PolyBdd (fun x : ℝ => x ^ k) :=
  ⟨by fun_prop, 1, k, fun t => by simp [abs_pow]⟩

lemma polyBdd_zero : PolyBdd (fun _ : ℝ => (0 : ℝ)) := ⟨measurable_const, 0, 0, fun t => by simp⟩

/-- The width region: tracking of every Borel polynomially bounded test holds at every polynomial rate iff
    it holds in probability iff log(1 + γ) = o(log ν), where γ = √(a/b) and ν = min(a, b) → ∞. -/
theorem width_region {a b : ℕ → ℕ} (ha : ∀ j, 0 < a j) (hb : ∀ j, 0 < b j)
    (hν : Tendsto (fun j => min (a j) (b j)) atTop atTop) :
    List.TFAE [TwoUseFast a b, TwoUseProb a b,
      Tendsto (fun j => regionRatio (a j) (b j)) atTop (𝓝 0)] := by
  tfae_have 1 → 2 := fun hf h f v hh hfm hv ε hε =>
    ⟨tendsto_of_fastRate hν (hf h f v hh hfm hv ε hε).1, tendsto_of_fastRate hν (hf h f v hh hfm hv ε hε).2⟩
  tfae_have 2 → 3 := fun hp =>
    width_necessity ha hb hν fun n =>
      (hp hSign _ _ polyBdd_hSign polyBdd_zero (polyBdd_pow (n + 2)) 1 one_pos).2
  tfae_have 3 → 1 := fun hr h f v hh hfm hv ε hε =>
    ⟨classA_fast ha hb hfm hε, classB_fast ha hb hν hr hh hv hε⟩
  tfae_finish

end TensorEngine.WidthRegion
