import TensorEngine.Proofs.WidthRegion.ClassB

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal NNReal
open TensorEngine.Programs (stdPi stdG)

noncomputable section

namespace TensorEngine.WidthRegion

section
variable {h v : ℝ → ℝ} {Ch Cv : ℝ} {ph pv : ℕ}

lemma growth_mean (hh : ∀ t, |h t| ≤ Ch * (1 + |t| ^ ph)) :
    ∀ t, |t * h t| ≤ (2 * Ch) * (1 + |t| ^ (ph + 1)) := by
  intro t
  have hC := nonneg_of_growth hh
  have h1 : |t| ≤ 1 + |t| ^ (ph + 1) := by
    rcases le_total |t| 1 with h | h
    · linarith [pow_nonneg (abs_nonneg t) (ph + 1)]
    · have : |t| ^ 1 ≤ |t| ^ (ph + 1) := pow_le_pow_right₀ h (by omega)
      linarith
  calc |t * h t| = |t| * |h t| := abs_mul _ _
    _ ≤ |t| * (Ch * (1 + |t| ^ ph)) := mul_le_mul_of_nonneg_left (hh t) (abs_nonneg _)
    _ = Ch * (|t| + |t| ^ (ph + 1)) := by ring
    _ ≤ Ch * (2 * (1 + |t| ^ (ph + 1))) := by
        refine mul_le_mul_of_nonneg_left ?_ hC
        linarith
    _ = _ := by ring

lemma growth_sq_h (hh : ∀ t, |h t| ≤ Ch * (1 + |t| ^ ph)) :
    ∀ t, |h t ^ 2| ≤ (2 * Ch ^ 2) * (1 + |t| ^ (ph * 2)) := by
  intro t
  have hC := nonneg_of_growth hh
  rw [abs_pow]
  calc |h t| ^ 2 ≤ (Ch * (1 + |t| ^ ph)) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) (hh t) 2
    _ = Ch ^ 2 * (1 + |t| ^ ph) ^ 2 := by ring
    _ ≤ Ch ^ 2 * (2 * (1 + |t| ^ (ph * 2))) := by
        refine mul_le_mul_of_nonneg_left ?_ (sq_nonneg _)
        have : (|t| ^ ph) ^ 2 = |t| ^ (ph * 2) := by rw [← pow_mul]
        nlinarith [sq_nonneg (|t| ^ ph - 1)]
    _ = _ := by ring


lemma measurable_meanProd (hhm : Measurable h) (a : ℕ) : Measurable (meanProd h : (Fin a → ℝ) → ℝ) := by
  unfold meanProd
  have := hhm
  fun_prop

lemma measurable_meanSq (hhm : Measurable h) (a : ℕ) : Measurable (meanSq h : (Fin a → ℝ) → ℝ) := by
  unfold meanSq
  have := hhm
  fun_prop

lemma measurableSet_badProd (hhm : Measurable h) (hvm : Measurable v) (a b : ℕ) (ε : ℝ) :
    MeasurableSet {p : (Fin a → ℝ) × (Fin b → ℝ) |
      ε ≤ |(∑ j, v (mixture h p.1 p.2 j)) / b - centre h v (√((a : ℝ) / b))|} := by
  refine measurableSet_le measurable_const (continuous_abs.measurable.comp ?_)
  unfold mixture meanProd meanSq
  have := hhm
  have := hvm
  fun_prop


/-- The raw bound: tails of the empirical mean coefficient and variance, plus the fibre bound. -/
lemma classB_raw (hhm : Measurable h) (hvm : Measurable v) (hh : ∀ t, |h t| ≤ Ch * (1 + |t| ^ ph))
    (hv : ∀ t, |v t| ≤ Cv * (1 + |t| ^ pv)) (hv₀ : 0 < varCoeff h) {ε : ℝ} (hε : 0 < ε) (s : ℕ)
    (hs : 0 < s) :
    ∃ c Kf : ℝ, 0 < c ∧ 0 ≤ Kf ∧ ∀ (a n : ℕ), 0 < a → 0 < n → ∀ (θ R : ℝ), 0 < θ →
      θ ≤ c / (1 + √((a : ℝ) / (n + 1 : ℕ))) ^ (pv + 1) →
      (2 + |meanCoeff h| + varCoeff h) * (1 + √((a : ℝ) / (n + 1 : ℕ))) ≤ R →
      2 * Cv * R ^ pv * kap pv ≤ ε / 2 * ((n : ℝ) + 1) / 4 →
      missB a (n + 1) h v ε ≤
        ENNReal.ofReal (((4 * (s : ℝ)) ^ (2 * s) * ((2 * (2 * Ch)) ^ (2 * s) * 2 ^ ((ph + 1) * (2 * s)) *
          kap ((ph + 1) * (2 * s)))) / (θ ^ (2 * s) * (a : ℝ) ^ s)) +
        ENNReal.ofReal (((4 * (s : ℝ)) ^ (2 * s) * ((2 * (2 * Ch ^ 2)) ^ (2 * s) * 2 ^ ((ph * 2) * (2 * s)) *
          kap ((ph * 2) * (2 * s)))) / (θ ^ (2 * s) * (a : ℝ) ^ s)) +
        ENNReal.ofReal (Kf * R ^ (pv * (2 * (2 * s + 1))) / ((n : ℝ) + 1) ^ (2 * s)) := by
  obtain ⟨c, Kf, hc, hKf0, hfib⟩ := fibre_good (h := h) hvm hv hv₀ (2 * s) hε
  refine ⟨c, Kf, hc, hKf0, fun a n ha hn θ R hθ hθc hR hΨ => ?_⟩
  have hb : 0 < n + 1 := Nat.succ_pos n
  rw [missB_eq ha hb hhm hvm]
  set d := meanCoeff h with hd
  set v₀ := varCoeff h with hv₀def
  let G : Set (Fin a → ℝ) := {g | |meanProd h g - d| < θ ∧ |meanSq h g - v₀| < θ}
  have hG : MeasurableSet G := by
    refine MeasurableSet.inter ?_ ?_
    · exact measurableSet_lt (continuous_abs.measurable.comp ((measurable_meanProd hhm a).sub_const _))
        measurable_const
    · exact measurableSet_lt (continuous_abs.measurable.comp ((measurable_meanSq hhm a).sub_const _))
        measurable_const
  have hfibre : ∀ g ∈ G, stdPi (n + 1) (Prod.mk g ⁻¹' {p : (Fin a → ℝ) × (Fin (n + 1) → ℝ) |
      ε ≤ |(∑ j, v (mixture h p.1 p.2 j)) / (n + 1 : ℕ) - centre h v (√((a : ℝ) / (n + 1 : ℕ)))|}) ≤
      ENNReal.ofReal (Kf * R ^ (pv * (2 * (2 * s + 1))) / ((n : ℝ) + 1) ^ (2 * s)) := by
    intro g hg
    exact hfib a n g θ R hθ hθc hg.1 hg.2 hn hR hΨ
  refine (prod_le_of_fibre (measurableSet_badProd hhm hvm a (n + 1) ε) hG hfibre).trans ?_
  have hGc : stdPi a Gᶜ ≤
      ENNReal.ofReal (((4 * (s : ℝ)) ^ (2 * s) * ((2 * (2 * Ch)) ^ (2 * s) * 2 ^ ((ph + 1) * (2 * s)) *
          kap ((ph + 1) * (2 * s)))) / (θ ^ (2 * s) * (a : ℝ) ^ s)) +
        ENNReal.ofReal (((4 * (s : ℝ)) ^ (2 * s) * ((2 * (2 * Ch ^ 2)) ^ (2 * s) * 2 ^ ((ph * 2) * (2 * s)) *
          kap ((ph * 2) * (2 * s)))) / (θ ^ (2 * s) * (a : ℝ) ^ s)) := by
    have hsub : Gᶜ ⊆ {g | θ ≤ |(∑ i, (fun x => x * h x) (g i)) / a - ∫ x, (fun x => x * h x) x ∂gaussianReal 0 1|} ∪
        {g | θ ≤ |(∑ i, (fun x => h x ^ 2) (g i)) / a - ∫ x, (fun x => h x ^ 2) x ∂gaussianReal 0 1|} := by
      intro g hg
      simp only [G, Set.mem_compl_iff, Set.mem_setOf_eq, not_and_or, not_lt] at hg
      rcases hg with hg | hg
      · exact Or.inl hg
      · exact Or.inr hg
    refine (measure_mono hsub).trans ((measure_union_le _ _).trans (add_le_add ?_ ?_))
    · have hxh : Measurable fun x : ℝ => x * h x := by
        have := hhm
        fun_prop
      exact class_tail (v := fun x => x * h x) hxh (growth_mean hh) hs hθ ha
    · exact class_tail (v := fun x => h x ^ 2) (hhm.pow_const 2) (growth_sq_h hh) hs hθ ha
  exact add_le_add hGc le_rfl

end

lemma tail_real {K c ρ ν a : ℝ} (t pv : ℕ) (hK : 0 ≤ K) (hc : 0 < c) (hρ1 : 1 ≤ ρ) (hν1 : 1 ≤ ν)
    (hρν : ρ ^ (4 * (pv + 1)) ≤ ν) (hνa : ν ≤ a) :
    K / ((c / ρ ^ (pv + 1)) ^ (2 * (2 * t)) * a ^ (2 * t)) ≤ (K / c ^ (2 * (2 * t))) / ν ^ t := by
  have hρ0 : 0 < ρ := by linarith
  have ha0 : 0 < a := by linarith
  have hν0 : 0 < ν := by linarith
  have h1 : (ρ ^ (pv + 1)) ^ (2 * (2 * t)) ≤ ν ^ t := by
    rw [← pow_mul]
    calc ρ ^ ((pv + 1) * (2 * (2 * t))) = (ρ ^ (4 * (pv + 1))) ^ t := by
          rw [← pow_mul]
          congr 1
          ring
      _ ≤ ν ^ t := pow_le_pow_left₀ (by positivity) hρν t
  have h2 : ν ^ (2 * t) ≤ a ^ (2 * t) := pow_le_pow_left₀ hν0.le hνa _
  have e : K / ((c / ρ ^ (pv + 1)) ^ (2 * (2 * t)) * a ^ (2 * t)) =
      (K / c ^ (2 * (2 * t))) * ((ρ ^ (pv + 1)) ^ (2 * (2 * t)) / a ^ (2 * t)) := by
    rw [div_pow]
    field_simp
  rw [e]
  have h3 : (ρ ^ (pv + 1)) ^ (2 * (2 * t)) / a ^ (2 * t) ≤ 1 / ν ^ t := by
    rw [div_le_div_iff₀ (by positivity) (by positivity)]
    calc (ρ ^ (pv + 1)) ^ (2 * (2 * t)) * ν ^ t ≤ ν ^ t * ν ^ t := mul_le_mul_of_nonneg_right h1 (by positivity)
      _ = ν ^ (2 * t) := by
          rw [← pow_add]
          congr 1
          ring
      _ ≤ 1 * a ^ (2 * t) := by
          rw [one_mul]
          exact h2
  calc (K / c ^ (2 * (2 * t))) * ((ρ ^ (pv + 1)) ^ (2 * (2 * t)) / a ^ (2 * t))
      ≤ (K / c ^ (2 * (2 * t))) * (1 / ν ^ t) := mul_le_mul_of_nonneg_left h3 (by positivity)
    _ = _ := by ring

lemma fib_real {Kf Q ρ ν b : ℝ} (t Nf : ℕ) (hKf : 0 ≤ Kf) (hQ : 0 ≤ Q) (hρ1 : 1 ≤ ρ) (hν1 : 1 ≤ ν)
    (hρν : ρ ^ Nf ≤ ν) (hνb : ν ≤ b) (ht : 1 ≤ t) :
    Kf * (Q * ρ) ^ Nf / b ^ (2 * (2 * t)) ≤ Kf * Q ^ Nf / ν ^ t := by
  have hν0 : 0 < ν := by linarith
  have hρ0 : 0 < ρ := by linarith
  have h1 : ν ^ (2 * (2 * t)) ≤ b ^ (2 * (2 * t)) := pow_le_pow_left₀ hν0.le hνb _
  have h2 : ν ^ (t + 1) ≤ ν ^ (2 * (2 * t)) := pow_le_pow_right₀ hν1 (by omega)
  have hb0 : 0 < b := by linarith
  have hA : 0 ≤ Kf * Q ^ Nf := by positivity
  rw [mul_pow, ← mul_assoc, div_le_div_iff₀ (by positivity) (by positivity)]
  calc Kf * Q ^ Nf * ρ ^ Nf * ν ^ t ≤ Kf * Q ^ Nf * ν * ν ^ t :=
        mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hρν hA) (by positivity)
    _ = Kf * Q ^ Nf * ν ^ (t + 1) := by ring
    _ ≤ Kf * Q ^ Nf * ν ^ (2 * (2 * t)) := mul_le_mul_of_nonneg_left h2 hA
    _ ≤ Kf * Q ^ Nf * b ^ (2 * (2 * t)) := mul_le_mul_of_nonneg_left h1 hA


section
variable {h v : ℝ → ℝ} {Ch Cv : ℝ} {ph pv : ℕ}

/-- When 1 + γ is subpolynomial in ν = min(a, b), the class-b miss probability decays like ν^(-t). -/
lemma classB_rate (hhm : Measurable h) (hvm : Measurable v) (hh : ∀ t, |h t| ≤ Ch * (1 + |t| ^ ph))
    (hv : ∀ t, |v t| ≤ Cv * (1 + |t| ^ pv)) (hv₀ : 0 < varCoeff h) {ε : ℝ} (hε : 0 < ε) {t : ℕ}
    (ht : 1 ≤ t) :
    ∃ (K : ℝ) (m N₀ : ℕ), 0 ≤ K ∧ ∀ a b : ℕ, N₀ ≤ min a b →
      (1 + √((a : ℝ) / b)) ^ m ≤ ((min a b : ℕ) : ℝ) →
      missB a b h v ε ≤ ENNReal.ofReal (K / ((min a b : ℕ) : ℝ) ^ t) := by
  obtain ⟨c, Kf, hc, hKf0, hraw⟩ := classB_raw hhm hvm hh hv hv₀ hε (2 * t) (by omega)
  have hCh := nonneg_of_growth hh
  have hCv := nonneg_of_growth hv
  set d := meanCoeff h with hd
  set v₀ := varCoeff h with hv₀def
  set Q : ℝ := 2 + |d| + v₀ with hQdef
  have hQ : 0 ≤ Q := by positivity
  set K₁ : ℝ := (4 * ((2 * t : ℕ) : ℝ)) ^ (2 * (2 * t)) * ((2 * (2 * Ch)) ^ (2 * (2 * t)) *
    2 ^ ((ph + 1) * (2 * (2 * t))) * kap ((ph + 1) * (2 * (2 * t)))) with hK₁
  set K₂ : ℝ := (4 * ((2 * t : ℕ) : ℝ)) ^ (2 * (2 * t)) * ((2 * (2 * Ch ^ 2)) ^ (2 * (2 * t)) *
    2 ^ ((ph * 2) * (2 * (2 * t))) * kap ((ph * 2) * (2 * (2 * t)))) with hK₂
  have hK₁0 : 0 ≤ K₁ := by
    have := kap_nonneg ((ph + 1) * (2 * (2 * t)))
    positivity
  have hK₂0 : 0 ≤ K₂ := by
    have := kap_nonneg ((ph * 2) * (2 * (2 * t)))
    positivity
  set Nf : ℕ := pv * (2 * (2 * (2 * t) + 1)) with hNf
  set m : ℕ := 4 * (pv + 1) + Nf with hm
  set A₀ : ℝ := 2 * Cv * kap pv * Q ^ pv with hA₀
  have hA₀0 : 0 ≤ A₀ := by
    have := kap_nonneg pv
    positivity
  refine ⟨(K₁ + K₂) / c ^ (2 * (2 * t)) + Kf * Q ^ Nf, m, max 2 ⌈64 * A₀ ^ 2 / ε ^ 2⌉₊, by positivity, ?_⟩
  intro a b hN hρ
  have hN2 : 2 ≤ min a b := (le_max_left _ _).trans hN
  have hb2 : 2 ≤ b := hN2.trans (min_le_right _ _)
  have ha0 : 0 < a := by
    have := min_le_left a b
    omega
  obtain ⟨n, rfl⟩ : ∃ n, b = n + 1 := ⟨b - 1, by omega⟩
  have hn0 : 0 < n := by omega
  set ν : ℝ := ((min a (n + 1) : ℕ) : ℝ) with hν
  have hν2 : (2 : ℝ) ≤ ν := by
    show (2 : ℝ) ≤ ((min a (n + 1) : ℕ) : ℝ)
    exact_mod_cast hN2
  have hν1 : (1 : ℝ) ≤ ν := by linarith
  have hνa : ν ≤ (a : ℝ) := Nat.cast_le.2 (min_le_left _ _)
  have hνb : ν ≤ ((n : ℝ) + 1) :=
    calc ν ≤ ((n + 1 : ℕ) : ℝ) := Nat.cast_le.2 (min_le_right a (n + 1))
      _ = (n : ℝ) + 1 := by
          push_cast
          ring
  set γ : ℝ := √((a : ℝ) / ((n + 1 : ℕ) : ℝ)) with hγ
  have hγ0 : 0 ≤ γ := Real.sqrt_nonneg _
  set ρ : ℝ := 1 + γ with hρdef
  have hρ1 : 1 ≤ ρ := by linarith
  have hρm : ρ ^ m ≤ ν := hρ
  have hρ4 : ρ ^ (4 * (pv + 1)) ≤ ν :=
    (pow_le_pow_right₀ hρ1 (by omega)).trans hρm
  have hρN : ρ ^ Nf ≤ ν := (pow_le_pow_right₀ hρ1 (by omega)).trans hρm
  have hρ2p : ρ ^ (pv * 2) ≤ ν := (pow_le_pow_right₀ hρ1 (by omega)).trans hρm
  have hθ : 0 < c / ρ ^ (pv + 1) := by positivity
  -- the condition on the second moment
  have hΨ : 2 * Cv * (Q * ρ) ^ pv * kap pv ≤ ε / 2 * ((n : ℝ) + 1) / 4 := by
    have h1 : 2 * Cv * (Q * ρ) ^ pv * kap pv = A₀ * ρ ^ pv := by
      rw [hA₀, mul_pow]
      ring
    rw [h1]
    have hsq : (A₀ * ρ ^ pv) ^ 2 ≤ (ε * ν / 8) ^ 2 := by
      have hN64 : 64 * A₀ ^ 2 / ε ^ 2 ≤ ν := by
        have h2 : (⌈64 * A₀ ^ 2 / ε ^ 2⌉₊ : ℝ) ≤ min a (n + 1) := by
          exact_mod_cast (le_max_right _ _).trans hN
        exact (Nat.le_ceil _).trans h2
      have h3 : 64 * A₀ ^ 2 ≤ ε ^ 2 * ν := by
        rw [div_le_iff₀ (by positivity)] at hN64
        linarith
      calc (A₀ * ρ ^ pv) ^ 2 = A₀ ^ 2 * ρ ^ (pv * 2) := by rw [mul_pow, ← pow_mul]
        _ ≤ A₀ ^ 2 * ν := mul_le_mul_of_nonneg_left hρ2p (by positivity)
        _ ≤ (ε * ν / 8) ^ 2 := by nlinarith [sq_nonneg ν]
    have h4 : A₀ * ρ ^ pv ≤ ε * ν / 8 :=
      (pow_le_pow_iff_left₀ (by positivity) (by positivity) (by norm_num : (2 : ℕ) ≠ 0)).1 hsq
    have : ε * ν / 8 ≤ ε / 2 * ((n : ℝ) + 1) / 4 := by nlinarith
    linarith
  have hmain := hraw a n ha0 hn0 (c / ρ ^ (pv + 1)) (Q * ρ) hθ le_rfl le_rfl hΨ
  refine hmain.trans ?_
  have hT1 := tail_real (K := K₁) (c := c) (ρ := ρ) (ν := ν) (a := (a : ℝ)) t pv hK₁0 hc hρ1 hν1 hρ4 hνa
  have hT2 := tail_real (K := K₂) (c := c) (ρ := ρ) (ν := ν) (a := (a : ℝ)) t pv hK₂0 hc hρ1 hν1 hρ4 hνa
  have hT3 := fib_real (Kf := Kf) (Q := Q) (ρ := ρ) (ν := ν) (b := (n : ℝ) + 1) t Nf hKf0 hQ hρ1 hν1 hρN hνb ht
  have hn1 : (0 : ℝ) < (n : ℝ) + 1 := by positivity
  have hnn1 : 0 ≤ K₁ / ((c / ρ ^ (pv + 1)) ^ (2 * (2 * t)) * (a : ℝ) ^ (2 * t)) := by positivity
  have hnn2 : 0 ≤ K₂ / ((c / ρ ^ (pv + 1)) ^ (2 * (2 * t)) * (a : ℝ) ^ (2 * t)) := by positivity
  have hnn3 : 0 ≤ Kf * (Q * ρ) ^ Nf / ((n : ℝ) + 1) ^ (2 * (2 * t)) := by positivity
  rw [← ENNReal.ofReal_add hnn1 hnn2, ← ENNReal.ofReal_add (add_nonneg hnn1 hnn2) hnn3]
  refine ENNReal.ofReal_le_ofReal ?_
  calc _ ≤ K₁ / c ^ (2 * (2 * t)) / ν ^ t + K₂ / c ^ (2 * (2 * t)) / ν ^ t + Kf * Q ^ Nf / ν ^ t :=
        add_le_add (add_le_add hT1 hT2) hT3
    _ = _ := by ring

end

end TensorEngine.WidthRegion
