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
    · exact class_tail (v := fun x => x * h x) (by have := hhm; fun_prop) (growth_mean hh) hs hθ ha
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
    calc ρ ^ ((pv + 1) * (2 * (2 * t))) = (ρ ^ (4 * (pv + 1))) ^ t := by rw [← pow_mul]; congr 1; ring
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
      _ = ν ^ (2 * t) := by rw [← pow_add]; congr 1; ring
      _ ≤ 1 * a ^ (2 * t) := by rw [one_mul]; exact h2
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

end TensorEngine.WidthRegion
