/- Clipping moments, the induction (P71 Proposition 9 for an abstract input map): a `Clippable` input map has
   width-uniform moment tables of every order for every G-var (`moment_tables`: strong induction over the G-vars,
   the clipped program's moments and the clipping gap closed by the layer cake at K = t^(1/2a)), hence bounded
   moments in probability (`momBdd_of_clippable`), the hypothesis of the master theorems. No rank hypothesis. -/
import TensorEngine.Proofs.Programs.ClipMom.Gap
import TensorEngine.Proofs.Programs.NoRank.Zdot
import TensorEngine.Proofs.VardimPL.LayerCake

open MeasureTheory ProbabilityTheory Filter Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.ClipMom

open VardimReal

/-- Markov: width-uniform bounds on E Y give boundedness in probability. -/
lemma tight_of_lintegral {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    {Y : ∀ n, Ω n → ℝ} {B : ℝ} (hY : ∀ n, Measurable (Y n))
    (h : ∀ᶠ n in atTop, ∫⁻ ω, ENNReal.ofReal (Y n ω) ∂μ n ≤ ENNReal.ofReal B) : Tight μ Y := by
  refine tight_of_tail fun ε hε => ⟨(|B| + 1) / ε, h.mono fun n hn => ?_⟩
  have ht : 0 < (|B| + 1) / ε := by positivity
  have hm := mul_meas_ge_le_lintegral₀ (μ := μ n) (ENNReal.measurable_ofReal.comp (hY n)).aemeasurable
    (ENNReal.ofReal ((|B| + 1) / ε))
  have hsub : {ω | (|B| + 1) / ε < Y n ω} ⊆ {ω | ENNReal.ofReal ((|B| + 1) / ε) ≤ ENNReal.ofReal (Y n ω)} :=
    fun ω hω => ENNReal.ofReal_le_ofReal (le_of_lt hω)
  have hpos : ENNReal.ofReal ((|B| + 1) / ε) ≠ 0 := (ENNReal.ofReal_pos.2 ht).ne'
  have hm' : μ n {ω | ENNReal.ofReal ((|B| + 1) / ε) ≤ ENNReal.ofReal (Y n ω)} ≤
      ENNReal.ofReal B / ENNReal.ofReal ((|B| + 1) / ε) := by
    rw [ENNReal.le_div_iff_mul_le (Or.inl hpos) (Or.inl ENNReal.ofReal_ne_top), mul_comm]
    exact hm.trans hn
  refine (measure_mono hsub).trans (hm'.trans ?_)
  rw [← ENNReal.ofReal_div_of_pos ht]
  refine ENNReal.ofReal_le_ofReal ?_
  rw [div_div_eq_mul_div, div_le_iff₀ (by positivity)]
  nlinarith [le_abs_self B, abs_nonneg B]

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {X : GenX.InMap} {Xc : ℝ → GenX.InMap} {T : ℕ} {Λ : ℝ}
  {P : ℕ}

/-- The clipped program's bound grows like K^(P(k+1)). -/
lemma lipM_scale {Λ : ℝ} (hΛ : 0 ≤ Λ) {K : ℝ} (hK : 1 ≤ K) (P k a : ℕ) :
    lipM M (Λ * K ^ P) (Λ * K ^ P) k a ≤ lipM M Λ Λ k a * K ^ (P * (k + 1)) := by
  have hKs := Kstar_nonneg 1 (M + 1)
  have hKP : 1 ≤ K ^ P := one_le_pow₀ hK
  have hle : K ^ P ≤ K ^ (P * (k + 1)) := pow_le_pow_right₀ hK (Nat.le_mul_of_pos_right P k.succ_pos)
  have h1 : Λ * K ^ P * (1 + Kstar 1 (M + 1) * (Λ * K ^ P)) ^ k ≤
      Λ * (1 + Kstar 1 (M + 1) * Λ) ^ k * K ^ (P * (k + 1)) := by
    have e : K ^ (P * (k + 1)) = K ^ P * (K ^ P) ^ k := by rw [← pow_mul, ← pow_add, mul_add, mul_one, add_comm]
    rw [e]
    have h2 : (1 + Kstar 1 (M + 1) * (Λ * K ^ P)) ^ k ≤ ((1 + Kstar 1 (M + 1) * Λ) * K ^ P) ^ k :=
      pow_le_pow_left₀ (by positivity) (by nlinarith [mul_nonneg hKs hΛ]) k
    rw [mul_pow] at h2
    calc Λ * K ^ P * (1 + Kstar 1 (M + 1) * (Λ * K ^ P)) ^ k
        ≤ Λ * K ^ P * ((1 + Kstar 1 (M + 1) * Λ) ^ k * (K ^ P) ^ k) := by gcongr
      _ = _ := by ring
  have h3 : Λ * K ^ P ≤ Λ * K ^ (P * (k + 1)) := mul_le_mul_of_nonneg_left hle hΛ
  unfold lipM
  have := Real.sqrt_nonneg a
  have := Real.sqrt_nonneg 2
  have hA : 0 ≤ 1 + Kstar 1 (M + 1) + 2 * Real.sqrt (2 * (1 * (2 * a) : ℕ)) := by positivity
  have h4 := mul_le_mul_of_nonneg_left h1 (by positivity : (0 : ℝ) ≤ a + Real.sqrt 2)
  have h5 := mul_le_mul_of_nonneg_left h3 hKs
  have h6 := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left h3 (Real.sqrt_nonneg a)) hA
  nlinarith

/-- The induction step: tables for the G-vars before k give G-var k a width-uniform bound of order q. -/
lemma moment_step (h : Clippable X Xc T Λ P) {k : ℕ} (hk : k < T) {Mo : ℕ → ℕ → ℝ}
    (hMo : ∀ n, 1 ≤ n → ∀ b < k, ∀ m, ∫⁻ W, ENNReal.ofReal ((∑ i, |col mat tr X n W b i| ^ m) / n)
      ∂sLaw mat tr n ≤ ENNReal.ofReal (Mo b m)) (q : ℕ) :
    ∃ B : ℝ, ∀ n, 1 ≤ n → ∫⁻ W, ENNReal.ofReal ((∑ i, |col mat tr X n W k i| ^ q) / n) ∂sLaw mat tr n ≤
      ENNReal.ofReal B := by
  rcases Nat.eq_zero_or_pos q with rfl | hq
  · refine ⟨1, fun n hn => ?_⟩
    have hn0 : (n : ℝ) ≠ 0 := by exact_mod_cast (show n ≠ 0 by omega)
    simp only [pow_zero, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one, div_self hn0,
      lintegral_const, measure_univ, mul_one, le_refl]
  have hΛ : 0 ≤ Λ := by simpa using (h.clipped 1 le_rfl).ℓ_nonneg
  set a := P * (k + 1) + 1
  obtain ⟨C₂, hC₂, hgap⟩ := lintegral_gap_le h hk hMo (2 * a * (q + 1))
  set c₀ := lipM M Λ Λ k (2 * q)
  have hc₀ : 0 ≤ c₀ := lipM_nonneg M hΛ hΛ k (2 * q)
  refine ⟨1 + 2 ^ (4 * q) * c₀ ^ (4 * q) + 4 * q / 3 * C₂, fun n hn => ?_⟩
  have : Nonempty (Fin n) := ⟨⟨0, hn⟩⟩
  have key := adaptive_clipping_closes_moments (μ := sLaw mat tr n) (ι := Fin n) (a := a) (P := P * (k + 1)) hq
    (by omega) (by omega) (C₁ := c₀ ^ (4 * q)) (pow_nonneg hc₀ _) hC₂ (y := fun i W => col mat tr X n W k i)
    (z := fun K i W => col mat tr (Xc (max K 1)) n W k i) (fun i => measurable_col h.meas k i)
    (fun K i => measurable_col (h.clipped _ (le_max_right K 1)).meas k i) (fun K hK => ?_) (fun K hK => ?_)
  · simpa only [Fintype.card_fin] using key
  · have hY := h.clipped (max K 1) (le_max_right K 1)
    rw [max_eq_left hK] at hY ⊢
    have hm := lintegral_colMom_le (mat := mat) (tr := tr) hY hn hk (a := 2 * q) (by omega)
    simp only [Fintype.card_fin]
    rw [show 4 * q = 2 * (2 * q) by ring]
    refine hm.trans (ENNReal.ofReal_le_ofReal ?_)
    calc lipM M (Λ * K ^ P) (Λ * K ^ P) k (2 * q) ^ (2 * (2 * q))
        ≤ (c₀ * K ^ (P * (k + 1))) ^ (2 * (2 * q)) :=
          pow_le_pow_left₀ (lipM_nonneg M (by positivity) (by positivity) k _) (lipM_scale hΛ hK P k _) _
      _ = c₀ ^ (2 * (2 * q)) * K ^ (2 * (2 * q) * (P * (k + 1))) := by rw [mul_pow, ← pow_mul, mul_comm (P * _)]
  · have hg := hgap K hK n hn
    rw [max_eq_left hK]
    simpa only [Fintype.card_fin] using hg

/-- **P71 Proposition 9, abstract input map**: every G-var of a clippable program has width-uniform empirical
    moments of every order. -/
theorem moment_tables (h : Clippable X Xc T Λ P) : ∀ k < T, ∀ q, ∃ B : ℝ, ∀ n, 1 ≤ n →
    ∫⁻ W, ENNReal.ofReal ((∑ i, |col mat tr X n W k i| ^ q) / n) ∂sLaw mat tr n ≤ ENNReal.ofReal B := by
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    intro hk
    choose! Mo hMo using fun b (hb : b < k) => ih b hb (by omega)
    exact moment_step h hk fun n hn b hb m => hMo b hb m n hn

/-- **Bounded moments of a clippable program** (no rank hypothesis): the G-vars before T have bounded empirical
    moments of every order in probability. -/
theorem momBdd_of_clippable (h : Clippable X Xc T Λ P) :
    NoRank.MomBdd fun n Ws => GenX.gvarsT mat tr X n T Ws := by
  intro q
  refine Tight.mono (Eventually.of_forall fun n Ws => NoRank.avg_norm_pow_le _ q)
    ((tight_const 1).add (Tight.sum _ fun k _ => ?_))
  obtain ⟨B, hB⟩ := moment_tables (mat := mat) (tr := tr) h k k.isLt (2 * (q + 1))
  refine tight_of_lintegral (B := B) (fun n => ?_) ((eventually_ge_atTop 1).mono fun n hn => ?_)
  · exact (Finset.measurable_sum _ fun i _ => ((measurable_pi_apply k).comp ((measurable_pi_apply i).comp
      (measurable_gvarsT h.meas T))).abs.pow_const _).div_const _
  · have hT : MeasurePreserving (toIdx (S0 mat tr) n) (law (S0 mat tr) (wd n)) (matsLaw M n) :=
      toIdx_measurePreserving (S0 mat tr) n
    have hF : Measurable fun Ws : Idx M n → ℝ =>
        ENNReal.ofReal (StableDeg.mom (2 * (q + 1)) fun i => GenX.gvarsT mat tr X n T Ws i k) :=
      ENNReal.measurable_ofReal.comp ((Finset.measurable_sum _ fun i _ => ((measurable_pi_apply k).comp
        ((measurable_pi_apply i).comp (measurable_gvarsT h.meas T))).abs.pow_const _).div_const _)
    rw [← hT.map_eq, lintegral_map hF hT.measurable]
    refine (le_of_eq (lintegral_congr fun W => ?_)).trans (hB n hn)
    simp only [StableDeg.mom, stage_col]

end TensorEngine.Programs.ClipMom
