import TensorEngine.Proofs.ParamControlled.MixedGood

open Filter MeasureTheory Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NonSmooth

section Split

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
  (μ : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (μ n)]
  {P : Type*} [NormedAddCommGroup P] [MeasurableSpace P] {k : ℕ}

variable {μ} {S : Set ℕ} {q : ℕ} {f : P → (Fin k → ℝ) → ℝ} {m₀ : P}
  {m : ∀ n, Ω n → P} {G F : ∀ n, Ω n → Fin n → Fin k → ℝ} {z : (Fin k → ℝ) → Fin k → ℝ}

private lemma mixed_product_bound {β : ℝ} (hβ : 0 ≤ β)
    (hβ' : β < 2) (s : ℕ) : ∃ N : ℕ, ∀ A B : ℝ, 1 ≤ A → 1 ≤ B →
      A^s * Real.rpow B β ≤ A^N + B^2 := by
  let γ := 1 - β/2
  have hγ : 0 < γ := by dsimp [γ]; linarith
  obtain ⟨N, hN⟩ := exists_nat_gt ((s : ℝ) / γ)
  have hs : (s : ℝ) ≤ (N : ℝ) * γ := (div_le_iff₀ hγ).mp hN.le
  refine ⟨N, fun A B hA hB => ?_⟩
  let T := max (A^N) (B^2)
  have hTpos : 0 < T := by
    have h : 0 < B := by linarith
    exact (sq_pos_of_pos h).trans_le (le_max_right _ _)
  have hT := hTpos.le
  have h1 : A^s ≤ Real.rpow T γ := by
    calc
      _ = Real.rpow A s := (Real.rpow_natCast _ _).symm
      _ ≤ Real.rpow A ((N : ℝ)*γ) := Real.rpow_le_rpow_of_exponent_le hA hs
      _ = (A^(N : ℝ))^γ := Real.rpow_mul (by linarith) _ _
      _ = Real.rpow (A^N) γ := congrArg (fun x => Real.rpow x γ) (Real.rpow_natCast A N)
      _ ≤ _ := Real.rpow_le_rpow (by positivity : 0 ≤ A^N) (le_max_left _ _) hγ.le
  have h2 : Real.rpow B β ≤ Real.rpow T (β/2) := by
    calc
      _ = Real.rpow B ((2 : ℝ)*(β/2)) := congrArg (Real.rpow B) (by ring)
      _ = (B^(2 : ℝ))^(β/2) := Real.rpow_mul (by linarith) _ _
      _ = Real.rpow (B^2) (β/2) := congrArg (fun x => Real.rpow x (β/2)) (Real.rpow_two B)
      _ ≤ _ := Real.rpow_le_rpow (sq_nonneg _) (le_max_right _ _) (by positivity)
  calc
    _ ≤ Real.rpow T γ * Real.rpow T (β/2) :=
      mul_le_mul h1 h2 (Real.rpow_nonneg (by linarith) _) (Real.rpow_nonneg hT _)
    _ = T := by
      change T^γ * T^(β/2) = T
      rw [← Real.rpow_add hTpos, show γ + β/2 = 1 by dsimp [γ]; ring, Real.rpow_one]
    _ ≤ _ := max_le (le_add_of_nonneg_right (sq_nonneg _)) (le_add_of_nonneg_left (by positivity))

/-- Bound the bad rows, using three-factor Hölder on the strictly subcritical product term. -/
lemma bad_rows_mixed (hq : q = 1 ∨ q = 2) (hf : Admissible S q f m₀ z)
    (hF : FrozenReadout μ F z) (hm : ParamClose μ m m₀)
    (hGF : RowsClose μ G F) (hS : MaskedMomBdd μ S G) (r : ℝ) (hr : 0 < r) :
    CvI ProbRate μ (fun n ω =>
      (∑ i with r ≤ ‖G n ω i - F n ω i‖, readError q f m m₀ G F n ω i) / n) 0 := by
  classical
  let B (n : ℕ) (ω : Ω n) := Finset.univ.filter fun i => r ≤ ‖G n ω i - F n ω i‖
  have hB : CvI ProbRate μ (fun n ω => ((B n ω).card : ℝ) / n) 0 := by
    have hf := (CvI.const (μ := μ) rateClosed_probRate (1 / r^2)).mul rateClosed_probRate hGF
    rw [mul_zero] at hf
    refine CvI.zero_of_abs_le rateClosed_probRate hf fun n ω => ?_
    rw [abs_of_nonneg (by positivity)]
    calc
      _ = (∑ i ∈ B n ω, (1 : ℝ)) / n := by simp
      _ ≤ (∑ i ∈ B n ω, ‖G n ω i - F n ω i‖^2 / r^2) / n := by
        refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun i hi => ?_) (Nat.cast_nonneg n)
        have h := (Finset.mem_filter.mp hi).2
        exact (le_div_iff₀ (sq_pos_of_pos hr)).2
          (by simpa using pow_le_pow_left₀ hr.le h 2)
      _ = (1 / r^2) * ((∑ i ∈ B n ω, ‖G n ω i - F n ω i‖^2) / n) := by
        rw [← Finset.sum_div]
        ring
      _ ≤ _ := mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_right
        (Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun i _ _ => sq_nonneg _)
        (Nat.cast_nonneg n)) (by positivity)
  let A (n : ℕ) (ω : Ω n) (i : Fin n) := 1 + maskedNorm S (G n ω i)
  let D (n : ℕ) (ω : Ω n) (i : Fin n) := 1 + maskedNorm Sᶜ (G n ω i)
  let V (n : ℕ) (ω : Ω n) (i : Fin n) := 1 + ‖F n ω i‖
  have hA (d : ℕ) : CvI ProbRate μ (selectedAvg B (fun n ω i => A n ω i^d)) 0 := by
    refine selectedAvg_cvI_of_sq_tight (fun _ _ _ => pow_nonneg (add_nonneg zero_le_one (norm_nonneg _)) _) hB ?_
    simpa only [← pow_mul, A] using tight_add_one_masked_pow hS (d*2)
  have hV (d : ℕ) : CvI ProbRate μ (selectedAvg B (fun n ω i => V n ω i^d)) 0 := by
    refine selectedAvg_cvI_of_sq_tight (fun _ _ _ => by unfold V; positivity) hB ?_
    simpa only [← pow_mul, V] using tight_of_cvI_prob
      (hF _ (pb_one_add_norm_pow (d*2)))
  have hD : CvI ProbRate μ (selectedAvg B (fun n ω i => D n ω i^2)) 0 := by
    have h2 := CvI.const (μ := μ) rateClosed_probRate 2
    have hsum := (h2.mul rateClosed_probRate (hV 2)).add rateClosed_probRate
      (h2.mul rateClosed_probRate hGF)
    simp only [mul_zero, add_zero] at hsum
    refine CvI.zero_of_abs_le rateClosed_probRate hsum fun n ω => ?_
    rw [abs_of_nonneg (by unfold selectedAvg; positivity)]
    have hi (i : Fin n) : D n ω i^2 ≤ 2 * (V n ω i)^2 + 2 * ‖G n ω i - F n ω i‖^2 := by
      have hmask : maskedNorm Sᶜ (G n ω i) ≤ ‖G n ω i‖ := by
        refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun j => ?_
        split_ifs
        · exact norm_le_pi_norm _ _
        · simp
      have htri := norm_add_le (G n ω i - F n ω i) (F n ω i)
      rw [sub_add_cancel] at htri
      have hbound : D n ω i ≤ V n ω i + ‖G n ω i - F n ω i‖ := by
        dsimp [D, V]
        linarith
      exact (pow_le_pow_left₀ (show 0 ≤ D n ω i from add_nonneg zero_le_one (norm_nonneg _)) hbound 2).trans
        (by nlinarith [sq_nonneg (V n ω i - ‖G n ω i - F n ω i‖)])
    unfold selectedAvg
    calc
      _ ≤ (∑ i ∈ B n ω, (2 * (V n ω i)^2 + 2 * ‖G n ω i - F n ω i‖^2)) / (n : ℝ) :=
        div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => hi i) (Nat.cast_nonneg _)
      _ = 2 * ((∑ i ∈ B n ω, V n ω i^2) / n) + 2 * ((∑ i ∈ B n ω, ‖G n ω i - F n ω i‖^2) / n) := by
        rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, add_div, mul_div_assoc, mul_div_assoc]
      _ ≤ _ := add_le_add le_rfl (mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_right
        (Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun i _ _ => sq_nonneg _)
        (Nat.cast_nonneg n)) (by norm_num))
  obtain ⟨δ, hδ, C, α, u, v, hC, hα, hα', hg⟩ := hf.2
  obtain ⟨δ₀, hδ₀, C₀, d₀, hC₀, hbase⟩ := hf.1.growth
  have hqpos : (0 : ℝ) < q := by rcases hq with rfl | rfl <;> norm_num
  have hβ : α * (q : ℝ) < 2 := (lt_div_iff₀ hqpos).mp hα'
  obtain ⟨N, hN⟩ := mixed_product_bound (mul_nonneg hα hqpos.le) hβ (v*q)
  let C' := (max C C₀)^q * 4
  have hrow (n : ℕ) (ω : Ω n) (i : Fin n) (hm' : ‖m n ω - m₀‖ ≤ δ) :
      readError q f m m₀ G F n ω i ≤ C' *
        (A n ω i^(u*q) + A n ω i^N + D n ω i^2 + D n ω i^2 + V n ω i^(d₀*q)) := by
    let a := A n ω i
    let b := D n ω i
    let c := V n ω i
    have ha : 1 ≤ a := le_add_of_nonneg_right (norm_nonneg _)
    have hb : 1 ≤ b := le_add_of_nonneg_right (norm_nonneg _)
    have hc : 1 ≤ c := le_add_of_nonneg_right (norm_nonneg _)
    have h₁ := hg (m n ω) (G n ω i) hm'
    have h₂ := hbase m₀ (F n ω i) (by simpa only [sub_self, norm_zero] using hδ₀.le)
    let x := a^u
    let y := a^v * Real.rpow b α
    let z := Real.rpow b (2/(q : ℝ))
    let w := c^d₀
    have hx : 0 ≤ x := by dsimp [x]; positivity
    have hy : 0 ≤ y := mul_nonneg (by positivity) (Real.rpow_nonneg (by linarith) _)
    have hz : 0 ≤ z := Real.rpow_nonneg (by linarith) _
    have hw : 0 ≤ w := by dsimp [w]; positivity
    have htotal : |f (m n ω) (G n ω i) - f m₀ (F n ω i)| ≤ max C C₀ * (x+y+z+w) := by
      calc
        _ ≤ |f (m n ω) (G n ω i)| + |f m₀ (F n ω i)| := abs_sub _ _
        _ ≤ max C C₀ * (x+y+z) + max C C₀ * w :=
          add_le_add (h₁.trans (mul_le_mul_of_nonneg_right (le_max_left _ _) (by positivity : 0 ≤ x+y+z)))
            (h₂.trans (mul_le_mul_of_nonneg_right (le_max_right _ _) hw))
        _ = _ := by ring
    have hfour : (x+y+z+w)^q ≤ 4 * (x^q+y^q+z^q+w^q) := by
      rcases hq with rfl | rfl
      · simp only [pow_one]
        linarith
      · nlinarith [sq_nonneg (x-y), sq_nonneg (x-z), sq_nonneg (x-w),
          sq_nonneg (y-z), sq_nonneg (y-w), sq_nonneg (z-w)]
    have hpow (e : ℝ) : (b^e)^q = b^(e*(q : ℝ)) :=
      (Real.rpow_natCast _ _).symm.trans (Real.rpow_mul (by linarith) _ _).symm
    have hyq : y^q ≤ a^N + b^2 := by
      dsimp [y]
      rw [mul_pow, ← pow_mul, hpow]
      exact hN _ _ ha hb
    have hzq : z^q = b^2 := by
      dsimp [z]
      rw [hpow, div_mul_cancel₀ _ hqpos.ne']
      exact Real.rpow_natCast _ _
    have hfinal : x^q+y^q+z^q+w^q ≤ a^(u*q)+a^N+b^2+b^2+c^(d₀*q) := by
      rw [hzq]
      dsimp only [x, w]
      rw [← pow_mul, ← pow_mul]
      linarith
    have hCmax : 0 ≤ (max C C₀)^q := pow_nonneg (hC.trans (le_max_left _ _)) q
    calc
      _ ≤ (max C C₀ * (x+y+z+w))^q := pow_le_pow_left₀ (abs_nonneg _) htotal q
      _ = (max C C₀)^q * (x+y+z+w)^q := mul_pow _ _ _
      _ ≤ (max C C₀)^q * (4 * (x^q+y^q+z^q+w^q)) :=
        mul_le_mul_of_nonneg_left hfour hCmax
      _ ≤ _ := by
        dsimp only [C', a, b, c] at *
        rw [mul_assoc]
        exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hfinal (by norm_num)) hCmax
  have H := ((((hA (u*q)).add rateClosed_probRate (hA N)).add rateClosed_probRate hD).add
    rateClosed_probRate hD).add rateClosed_probRate (hV (d₀*q))
  simp only [add_zero] at H
  have H' := (CvI.const (μ := μ) rateClosed_probRate C').mul rateClosed_probRate H
  rw [mul_zero] at H'
  refine CvI.of_dom rateClosed_probRate (hm δ hδ) H' fun n ω hnear => ?_
  have hnear' : ‖m n ω - m₀‖ ≤ δ := (lt_of_not_ge hnear).le
  rw [abs_of_nonneg (by unfold readError; positivity)]
  calc
    _ ≤ (∑ i ∈ B n ω, C' *
        (A n ω i^(u*q) + A n ω i^N + D n ω i^2 + D n ω i^2 + V n ω i^(d₀*q))) / n :=
      div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => hrow n ω i hnear') (Nat.cast_nonneg _)
    _ = _ := by
      unfold selectedAvg
      rw [← Finset.mul_sum, mul_div_assoc]
      simp only [Finset.sum_add_distrib, add_div]

lemma combine_row_split
    (hg : ∀ ε > 0, ∃ r > 0, ProbRate (fun n => μ n {ω | ε ≤
      (∑ i with ‖G n ω i - F n ω i‖ < r, readError q f m m₀ G F n ω i) / n}))
    (hb : ∀ r > 0, CvI ProbRate μ (fun n ω =>
      (∑ i with r ≤ ‖G n ω i - F n ω i‖, readError q f m m₀ G F n ω i) / n) 0) :
    CvI ProbRate μ (fun n ω => (∑ i, readError q f m m₀ G F n ω i) / n) 0 := by
  intro ε hε
  have hε' : 0 < ε / 2 := by positivity
  obtain ⟨r, hr, hR⟩ := hg _ hε'
  let A (n : ℕ) (ω : Ω n) := (∑ i with ‖G n ω i - F n ω i‖ < r, readError q f m m₀ G F n ω i) / n
  let B (n : ℕ) (ω : Ω n) := (∑ i with r ≤ ‖G n ω i - F n ω i‖, readError q f m m₀ G F n ω i) / n
  have hB (n : ℕ) (ω : Ω n) : 0 ≤ B n ω := by unfold B readError; positivity
  have hTail : ProbRate (fun n => μ n {ω | ε/2 ≤ B n ω}) := by
    have hh := hb r hr _ hε'
    change ProbRate (fun n => μ n {ω | ε/2 ≤ |B n ω - 0|}) at hh
    simpa only [sub_zero, abs_of_nonneg (hB _ _)] using hh
  refine rateClosed_probRate.mono (fun n =>
    (measure_mono (t := {ω | ε/2 ≤ A n ω} ∪ {ω | ε/2 ≤ B n ω}) ?_).trans (measure_union_le _ _))
    (rateClosed_probRate.add hR hTail)
  intro ω hd
  have hsum : (∑ i, readError q f m m₀ G F n ω i) / n = A n ω + B n ω := by
    unfold A B
    rw [← add_div]
    simp only [← not_lt]
    rw [Finset.sum_filter_add_sum_filter_not]
  have hpos : 0 ≤ (∑ i, readError q f m m₀ G F n ω i) / n := by unfold readError; positivity
  change ε ≤ |(∑ i, readError q f m m₀ G F n ω i) / n - 0| at hd
  rw [sub_zero, abs_of_nonneg hpos, hsum] at hd
  by_cases h : ε/2 ≤ A n ω
  · exact Or.inl h
  · exact Or.inr (by linarith [lt_of_not_ge h] : ε/2 ≤ B n ω)

/-- Mixed-growth split, abstracted over the parameter (moments, or moments × external parameter). -/
theorem goodBad_split_mixed (hq : q = 1 ∨ q = 2) (hf : Admissible S q f m₀ z)
    (hF : FrozenReadout μ F z) (hMom : ∀ s : ℕ, Integrable (fun ξ => (1 + ‖z ξ‖)^s) (stdPi k))
    (hm : ParamClose μ m m₀) (hGF : RowsClose μ G F) (hS : MaskedMomBdd μ S G) :
    CvI ProbRate μ (fun n ω => (∑ i, readError q f m m₀ G F n ω i) / n) 0 :=
  combine_row_split (good_rows_mixed hf hF hMom hm) (bad_rows_mixed hq hf hF hm hGF hS)

lemma admissible_average_cvI (hf : Admissible S 1 f m₀ z)
    (hF : FrozenReadout μ F z) (hMom : ∀ s : ℕ, Integrable (fun ξ => (1 + ‖z ξ‖)^s) (stdPi k))
    (hm : ParamClose μ m m₀) (hGF : RowsClose μ G F) (hS : MaskedMomBdd μ S G) :
    CvI ProbRate μ (fun n ω => (∑ i, f (m n ω) (G n ω i)) / n)
      (∫ ξ, f m₀ (z ξ) ∂(stdPi k)) := by
  have hp : PB (f m₀) := by
    obtain ⟨δ, hδ, C, d, hC, hb⟩ := hf.1.growth
    exact ⟨hf.1.measurable.comp (measurable_const.prodMk measurable_id), C, d, hC,
      fun u => hb m₀ u (by simpa only [sub_self, norm_zero] using hδ.le)⟩
  have herr := goodBad_split_mixed (Or.inl rfl) hf hF hMom hm hGF hS
  have hd : CvI ProbRate μ
      (fun n ω => (∑ i, f (m n ω) (G n ω i)) / n - (∑ i, f m₀ (F n ω i)) / n) 0 := by
    refine CvI.zero_of_abs_le rateClosed_probRate herr fun n ω => ?_
    have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
    rw [← sub_div, abs_div, abs_of_nonneg hn, ← Finset.sum_sub_distrib]
    simp only [readError, pow_one]
    exact div_le_div_of_nonneg_right (Finset.abs_sum_le_sum_abs _ _) hn
  have ha := hd.add rateClosed_probRate (hF _ hp)
  rw [zero_add] at ha
  exact ha.congr fun n ω => sub_add_cancel _ _

end Split

#print axioms goodBad_split_mixed

end TensorEngine.Programs.GenX.ParamControlled
