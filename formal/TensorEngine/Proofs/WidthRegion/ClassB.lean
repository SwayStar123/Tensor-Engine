import TensorEngine.Proofs.WidthRegion.Statement
import TensorEngine.Proofs.WidthRegion.Closeness

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal NNReal
open TensorEngine.Programs (stdPi stdG)

noncomputable section

namespace TensorEngine.WidthRegion

/-- E[Z h(Z)], the limiting mean coefficient. -/
def meanCoeff (h : ℝ → ℝ) : ℝ := ∫ t, t * h t ∂gaussianReal 0 1

/-- E[h(Z)²], the limiting variance. -/
def varCoeff (h : ℝ → ℝ) : ℝ := ∫ t, h t ^ 2 ∂gaussianReal 0 1

lemma centre_eq_psi (h v : ℝ → ℝ) (γ : ℝ) :
    centre h v γ = Psi v (γ * meanCoeff h) (varCoeff h).toNNReal := rfl

/-- The fibre over g of the class-b miss event. -/
def badFibre (a b : ℕ) (h v : ℝ → ℝ) (ε : ℝ) (g : Fin a → ℝ) : Set (Fin b → ℝ) :=
  {z | ε ≤ |(∑ j, v (mixture h g z j)) / b - centre h v (√((a : ℝ) / b))|}

lemma mixture_sum_eq (a b : ℕ) (h v : ℝ → ℝ) (g : Fin a → ℝ) (z : Fin b → ℝ) :
    (∑ j, v (mixture h g z j)) / b =
      Yavg v b (√((a : ℝ) / b) * meanProd h g) (meanSq h g) z := rfl

section
variable {h v : ℝ → ℝ} {C : ℝ} {p : ℕ}

/-- Fibre bound for a good g: closeness of the moving centre reduces it to the Gaussian-average fibre bound. -/
lemma fibre_good (hvm : Measurable v) (hv : ∀ t, |v t| ≤ C * (1 + |t| ^ p))
    (hv₀ : 0 < varCoeff h) (s : ℕ) {ε : ℝ} (hε : 0 < ε) :
    ∃ c K : ℝ, 0 < c ∧ 0 ≤ K ∧ ∀ (a n : ℕ) (g : Fin a → ℝ) (θ R : ℝ), 0 < θ →
      θ ≤ c / (1 + √((a : ℝ) / (n + 1 : ℕ))) ^ (p + 1) →
      |meanProd h g - meanCoeff h| < θ → |meanSq h g - varCoeff h| < θ →
      0 < n → (2 + |meanCoeff h| + varCoeff h) * (1 + √((a : ℝ) / (n + 1 : ℕ))) ≤ R →
      2 * C * R ^ p * kap p ≤ ε / 2 * ((n : ℝ) + 1) / 4 →
      stdPi (n + 1) (badFibre a (n + 1) h v ε g) ≤
        ENNReal.ofReal (K * R ^ (p * (2 * (s + 1))) / ((n : ℝ) + 1) ^ s) := by
  have hC := nonneg_of_growth hv
  obtain ⟨K, hK0, hKb⟩ := fibre_bound hvm hv hC s (half_pos hε)
  set d := meanCoeff h with hd
  set v₀ := varCoeff h with hv₀def
  refine ⟨min (min 1 (√v₀ / 2)) (min (v₀ / 2) (ε / (2 * (closeConst C p d v₀ + 1)))), K,
    by
      have := closeConst_nonneg C p d hv₀
      have : 0 < √v₀ := Real.sqrt_pos.2 hv₀
      positivity, hK0, ?_⟩
  intro a n g θ R hθ hθc hD hV hn hR hΨ
  set γ : ℝ := √((a : ℝ) / (n + 1 : ℕ)) with hγdef
  have hγ0 : 0 ≤ γ := Real.sqrt_nonneg _
  have hρ1 : 1 ≤ 1 + γ := by linarith
  set c : ℝ := min (min 1 (√v₀ / 2)) (min (v₀ / 2) (ε / (2 * (closeConst C p d v₀ + 1)))) with hc
  have hsv : 0 < √v₀ := Real.sqrt_pos.2 hv₀
  have hK4 := closeConst_nonneg C p d hv₀
  have hc1 : c ≤ 1 := (min_le_left _ _).trans (min_le_left _ _)
  have hc2 : c ≤ √v₀ / 2 := (min_le_left _ _).trans (min_le_right _ _)
  have hc3 : c ≤ v₀ / 2 := (min_le_right _ _).trans (min_le_left _ _)
  have hc4 : c ≤ ε / (2 * (closeConst C p d v₀ + 1)) := (min_le_right _ _).trans (min_le_right _ _)
  have hpow : 1 + γ ≤ (1 + γ) ^ (p + 1) := by
    calc 1 + γ = (1 + γ) ^ 1 := (pow_one _).symm
      _ ≤ (1 + γ) ^ (p + 1) := pow_le_pow_right₀ hρ1 (by omega)
  have hpow1 : 1 ≤ (1 + γ) ^ (p + 1) := one_le_pow₀ hρ1
  have hθc' : θ ≤ c := by
    refine hθc.trans ?_
    rw [div_le_iff₀ (by positivity)]
    nlinarith [show 0 < c by positivity]
  have hγθ : γ * θ ≤ √v₀ / 2 := by
    have h1 : (1 + γ) * θ ≤ c := by
      calc (1 + γ) * θ ≤ (1 + γ) * (c / (1 + γ) ^ (p + 1)) := mul_le_mul_of_nonneg_left hθc (by linarith)
        _ = c * ((1 + γ) / (1 + γ) ^ (p + 1)) := by ring
        _ ≤ c * 1 := by
            refine mul_le_mul_of_nonneg_left ?_ (by positivity)
            rw [div_le_one (by positivity)]
            exact hpow
        _ = c := mul_one _
    nlinarith
  have hcl := psi_close_empirical hvm hv hv₀ hγ0 hθ (hθc'.trans hc1) (hθc'.trans hc3) hγθ hD hV
  have hcl2 : |Psi v (γ * meanProd h g) (meanSq h g).toNNReal - Psi v (γ * d) v₀.toNNReal| ≤ ε / 2 := by
    refine hcl.trans ?_
    have h1 : (1 + γ) ^ (p + 1) * θ ≤ c := by
      calc (1 + γ) ^ (p + 1) * θ ≤ (1 + γ) ^ (p + 1) * (c / (1 + γ) ^ (p + 1)) :=
            mul_le_mul_of_nonneg_left hθc (by positivity)
        _ = c := by field_simp
    calc closeConst C p d v₀ * ((1 + γ) ^ (p + 1) * θ) ≤ closeConst C p d v₀ * c :=
          mul_le_mul_of_nonneg_left h1 hK4
      _ ≤ closeConst C p d v₀ * (ε / (2 * (closeConst C p d v₀ + 1))) :=
          mul_le_mul_of_nonneg_left hc4 hK4
      _ ≤ ε / 2 := by
          rw [mul_div_assoc', div_le_div_iff₀ (by positivity) two_pos]
          nlinarith
  -- the real fibre parameters
  have hV1 : meanSq h g ≤ v₀ + 1 := by linarith [(abs_lt.1 hV).2, hθc'.trans hc1]
  have hVlow : v₀ / 2 ≤ meanSq h g := by linarith [(abs_lt.1 hV).1, hθc'.trans hc3]
  have hV0 : 0 ≤ meanSq h g := by linarith
  have hM : |γ * meanProd h g| ≤ γ * (|d| + 1) := by
    rw [abs_mul, abs_of_nonneg hγ0]
    refine mul_le_mul_of_nonneg_left ?_ hγ0
    have : |meanProd h g| ≤ |d| + θ := by
      calc |meanProd h g| = |(meanProd h g - d) + d| := by ring_nf
        _ ≤ |meanProd h g - d| + |d| := abs_add_le _ _
        _ ≤ |d| + θ := by linarith [hD.le]
    linarith [hθc'.trans hc1]
  have hsqV : √(meanSq h g) ≤ 1 + v₀ := by
    have h1 : √(meanSq h g) ≤ (1 + meanSq h g) / 2 := by
      nlinarith [Real.sq_sqrt hV0, sq_nonneg (√(meanSq h g) - 1)]
    linarith
  have hRR : 1 + |γ * meanProd h g| + √(meanSq h g) ≤ R := by
    refine le_trans ?_ hR
    nlinarith [abs_nonneg d, mul_nonneg hγ0 (abs_nonneg d), mul_nonneg hγ0 hv₀.le]
  have hmain := hKb n hn (γ * meanProd h g) (meanSq h g) R hV0 hRR hΨ
  refine le_trans (measure_mono ?_) hmain
  intro z hz
  simp only [badFibre, Set.mem_setOf_eq] at hz ⊢
  rw [mixture_sum_eq, centre_eq_psi] at hz
  have h3 := abs_sub_abs_le_abs_sub
    (Yavg v (n + 1) (√((a : ℝ) / ((n + 1 : ℕ) : ℝ)) * meanProd h g) (meanSq h g) z -
      Psi v (γ * d) v₀.toNNReal)
    (Psi v (γ * meanProd h g) (meanSq h g).toNNReal - Psi v (γ * d) v₀.toNNReal)
  have e : Yavg v (n + 1) (√((a : ℝ) / ((n + 1 : ℕ) : ℝ)) * meanProd h g) (meanSq h g) z - Psi v (γ * d) v₀.toNNReal -
      (Psi v (γ * meanProd h g) (meanSq h g).toNNReal - Psi v (γ * d) v₀.toNNReal) =
      Yavg v (n + 1) (γ * meanProd h g) (meanSq h g) z - Psi v (γ * meanProd h g) (meanSq h g).toNNReal := by
    simp only [hγdef]
    ring
  rw [e] at h3
  linarith

end


/-- The product-measure bound from fibre bounds over a measurable good set. -/
lemma prod_le_of_fibre {α β : Type*} [MeasurableSpace α] [MeasurableSpace β] {μ : Measure α}
    {ν : Measure β} [IsProbabilityMeasure μ] [IsProbabilityMeasure ν] {S : Set (α × β)}
    (hS : MeasurableSet S) {G : Set α} (hG : MeasurableSet G) {B : ℝ≥0∞}
    (h : ∀ g ∈ G, ν (Prod.mk g ⁻¹' S) ≤ B) : (μ.prod ν) S ≤ μ Gᶜ + B := by
  rw [Measure.prod_apply hS]
  calc ∫⁻ g, ν (Prod.mk g ⁻¹' S) ∂μ ≤ ∫⁻ g, (Gᶜ.indicator 1 g + B) ∂μ := by
        refine lintegral_mono fun g => ?_
        by_cases hg : g ∈ G
        · simp [Set.indicator_of_notMem (show g ∉ Gᶜ from fun h' => h' hg), h g hg]
        · simp only [Set.indicator_of_mem (show g ∈ Gᶜ from hg), Pi.one_apply]
          exact (prob_le_one).trans le_self_add
    _ = μ Gᶜ + B := by
        rw [lintegral_add_right _ measurable_const, lintegral_indicator_one hG.compl,
          lintegral_const, measure_univ, mul_one]

section
variable {h v : ℝ → ℝ}

/-- With zero limiting variance the program is exactly constant: no miss. -/
lemma missB_zero_var {a b : ℕ} (ha : 0 < a) (hb : 0 < b) (hhm : Measurable h) (hvm : Measurable v)
    {C : ℝ} {p : ℕ} (hh : ∀ t, |h t| ≤ C * (1 + |t| ^ p)) (hv0 : varCoeff h = 0) {ε : ℝ} (hε : 0 < ε) :
    missB a b h v ε = 0 := by
  have hint : Integrable (fun t => h t ^ 2) (gaussianReal 0 1) :=
    (Limits.memLp_two_of_growth hhm hh 1).integrable_sq
  have hae : h =ᵐ[gaussianReal 0 1] 0 := by
    have := (integral_eq_zero_iff_of_nonneg (fun t => sq_nonneg (h t)) hint).1 hv0
    filter_upwards [this] with t ht
    simpa using ht
  have hd0 : meanCoeff h = 0 := by
    unfold meanCoeff
    rw [integral_congr_ae (g := fun _ => (0 : ℝ))]
    · simp
    · filter_upwards [hae] with t ht
      simp [ht]
  rw [missB_eq ha hb hhm hvm]
  let N : Set (Fin a → ℝ) := {g | ∃ i, h (g i) ≠ 0}
  have hN : stdPi a N = 0 := by
    have hNi (i : Fin a) : stdPi a {g : Fin a → ℝ | h (g i) ≠ 0} = 0 := by
      have hmp := measurePreserving_eval (fun _ : Fin a => gaussianReal 0 1) i
      have hset : MeasurableSet {x : ℝ | h x ≠ 0} := hhm (measurableSet_singleton 0).compl
      have h1 := hmp.measure_preimage hset.nullMeasurableSet
      have h2 : gaussianReal 0 1 {x : ℝ | h x ≠ 0} = 0 := by
        have := ae_iff.1 hae
        simpa using this
      exact h1.trans h2
    have : N = ⋃ i, {g : Fin a → ℝ | h (g i) ≠ 0} := by
      ext g
      simp [N]
    rw [this]
    exact measure_iUnion_null hNi
  have hNnull : ((stdPi a).prod (stdPi b)) (N ×ˢ Set.univ) = 0 := by
    rw [Measure.prod_prod]
    simp [hN]
  refine measure_mono_null (t := N ×ˢ Set.univ) ?_ hNnull
  rintro ⟨g, z⟩ hp
  by_contra hno
  have hg : ∀ i, h (g i) = 0 := by
    by_contra hcon
    push_neg at hcon
    exact hno ⟨hcon, trivial⟩
  have hD : meanProd h g = 0 := by simp [meanProd, hg]
  have hV : meanSq h g = 0 := by simp [meanSq, hg]
  have hmix : ∀ j, mixture h g z j = 0 := by
    intro j
    simp [mixture, hD, hV]
  have hc : centre h v (√((a : ℝ) / b)) = v 0 := by
    rw [centre_eq_psi, hd0, hv0]
    simp [Psi, gaussianReal_zero_var]
  simp only [Set.mem_setOf_eq, hmix, hc] at hp
  have hb' : (b : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hb.ne'
  simp [hb'] at hp
  linarith

end

end TensorEngine.WidthRegion
