/- Deterministic pairing for a gradient summed over positions. -/
import TensorEngine.Generated.PositionPairing
import TensorEngine.Proofs.AdamPositions.General

open scoped BigOperators
open MeasureTheory ProbabilityTheory

namespace TensorEngine

private lemma adam_pairing_nonneg_eps (g ε : ℝ) (hε : 0 ≤ ε) :
    |g| - ε ≤ g * (g / (|g| + ε)) := by
  rcases hε.eq_or_lt with rfl | hε
  · by_cases hg : g = 0
    · simp [hg]
    · rcases lt_or_gt_of_ne hg with hgneg | hgpos
      · rw [abs_of_neg hgneg]
        simp only [add_zero, sub_zero]
        have hdiv : g / -g = -1 := by
          field_simp
        rw [hdiv]
        simp
      · rw [abs_of_pos hgpos]
        simp only [add_zero, sub_zero]
        rw [div_self hg]
        simp
  · exact AdamPositions.abs_sub_eps_le_mul_adamFirst hε g

private lemma adam_pairing_nnz (g ε : ℝ) (hε : 0 ≤ ε) :
    |g| - (if g = 0 then (0 : ℝ) else 1) * ε ≤ g * (g / (|g| + ε)) := by
  by_cases hg : g = 0
  · simp [hg]
  · simpa [hg] using adam_pairing_nonneg_eps g ε hε

private lemma aggregate_eq {m n K : ℕ} (δ : Fin K → Fin m → ℝ) (x : Fin K → Fin n → ℝ)
    (G U : Fin m → Fin n → ℝ) (hG : ∀ i r, G i r = ∑ k, δ k i * x k r) :
    ∑ k, ∑ i, δ k i * (∑ r, U i r * x k r) = ∑ i, ∑ r, G i r * U i r := by
  simp_rw [hG, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro i _
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro r _
  apply Finset.sum_congr rfl
  intro k _
  ring

private lemma block_bound {m n K : ℕ} (δ : Fin K → Fin m → ℝ) (x : Fin K → Fin n → ℝ)
    (G U : Fin m → Fin n → ℝ) (lower : ℝ)
    (hG : ∀ i r, G i r = ∑ k, δ k i * x k r)
    (hlower : lower ≤ ∑ i, ∑ r, G i r * U i r) (h0 : 0 ≤ lower) :
    lower ^ 2 ≤ (∑ k, ∑ i, δ k i ^ 2) * ∑ k, ∑ i, (∑ r, U i r * x k r) ^ 2 := by
  let y : Fin K × Fin m → ℝ := fun q => ∑ r, U q.2 r * x q.1 r
  have hpair : lower ≤ ∑ q : Fin K × Fin m, δ q.1 q.2 * y q := by
    rw [Fintype.sum_prod_type]
    simpa [y, aggregate_eq δ x G U hG] using hlower
  have hsum : 0 ≤ ∑ q : Fin K × Fin m, δ q.1 q.2 * y q := h0.trans hpair
  calc
    lower ^ 2 ≤ (∑ q : Fin K × Fin m, δ q.1 q.2 * y q) ^ 2 :=
      (sq_le_sq₀ h0 hsum).2 hpair
    _ ≤ (∑ q : Fin K × Fin m, δ q.1 q.2 ^ 2) * ∑ q : Fin K × Fin m, y q ^ 2 :=
      Finset.sum_mul_sq_le_sq_mul_sq Finset.univ _ _
    _ = _ := by simp [y, Fintype.sum_prod_type]

theorem position_block_pairing_identity_holds : position_block_pairing_identity := by
  intro m n K δ x ε hε G U hG hU h0
  apply block_bound δ x G U _ hG _ h0
  calc
    (∑ i, ∑ r, |G i r|) - m * n * ε = ∑ i, ∑ r, (|G i r| - ε) := by simp; ring
    _ ≤ ∑ i, ∑ r, G i r * U i r := by
      apply Finset.sum_le_sum
      intro i _
      apply Finset.sum_le_sum
      intro r _
      rw [hU]
      exact adam_pairing_nonneg_eps _ _ hε

theorem position_block_pairing_nnz_identity_holds : position_block_pairing_nnz_identity := by
  intro m n K δ x ε hε G U hG hU h0
  apply block_bound δ x G U _ hG _ h0
  calc
    (∑ i, ∑ r, |G i r|) - (∑ i, ∑ r, if G i r = 0 then (0 : ℝ) else 1) * ε =
        ∑ i, ∑ r, (|G i r| - (if G i r = 0 then (0 : ℝ) else 1) * ε) := by
          simp_rw [Finset.sum_sub_distrib, ← Finset.sum_mul]
    _ ≤ ∑ i, ∑ r, G i r * U i r := by
      apply Finset.sum_le_sum
      intro i _
      apply Finset.sum_le_sum
      intro r _
      rw [hU]
      exact adam_pairing_nnz _ _ hε

theorem adam_gain_on_large_sum_identity_holds : adam_gain_on_large_sum_identity := by
  intro S eps theta V heps htheta hV heps2 hlarge
  have hS2 : eps ^ 2 ≤ S ^ 2 := heps2.trans hlarge
  have habs : eps ≤ |S| := by
    nlinarith [sq_nonneg (eps - |S|), sq_abs S, abs_nonneg S]
  have hden : |S| + eps ≤ 2 * |S| := by linarith
  have hS : S ≠ 0 := by
    intro h
    subst S
    have : 0 < theta * V := mul_pos htheta hV
    nlinarith
  have hdenpos : 0 < |S| + eps := add_pos_of_pos_of_nonneg (abs_pos.mpr hS) heps
  rw [div_pow]
  have hsquare : (|S| + eps) ^ 2 ≤ 4 * S ^ 2 := by
    nlinarith [sq_abs S, sq_nonneg (2 * |S| - (|S| + eps))]
  rw [le_div_iff₀ (by positivity : 0 < (|S| + eps) ^ 2)]
  nlinarith

theorem gaussian_row_abs_sum_identity_holds : gaussian_row_abs_sum_identity := by
  intro Omega _ _ n K c Z s hZ hs hc
  have hpoint : ∀ r omega, (∑ k, c k * (s * Z r k omega)) = s * AdamPositions.lin c (Z r) omega := by
    intro r omega
    simp [AdamPositions.lin, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro k _
    ring
  simp_rw [hpoint, abs_mul, abs_of_pos hs]
  rw [integral_finsetSum _ fun r _ =>
    (((hZ r).memLp_lin c).integrable one_le_two).abs.const_mul s]
  simp_rw [integral_const_mul, (hZ _).integral_abs_lin c hc]
  simp
  ring

theorem positive_part_square_jensen_identity_holds : positive_part_square_jensen_identity := by
  intro Omega _ _ Y C hY hphi
  let m := ∫ omega, Y omega
  by_cases hm : m ≤ C
  · rw [max_eq_left (sub_nonpos.mpr hm)]
    norm_num
    exact integral_nonneg_of_ae (Filter.Eventually.of_forall fun omega ↦ sq_nonneg _)
  · have hmC : 0 < m - C := sub_pos.mpr (lt_of_not_ge hm)
    rw [max_eq_right hmC.le]
    have hpoint : ∀ omega, (m - C) ^ 2 + 2 * (m - C) * (Y omega - m) ≤
        (max 0 (Y omega - C)) ^ 2 := by
      intro omega
      by_cases hy : Y omega ≤ C
      · rw [max_eq_left (sub_nonpos.mpr hy)]
        norm_num
        nlinarith
      · rw [max_eq_right (sub_nonneg.mpr (le_of_not_ge hy))]
        nlinarith [sq_nonneg (Y omega - m)]
    have hlinear : Integrable (fun omega ↦
        (m - C) ^ 2 + 2 * (m - C) * (Y omega - m)) := by
      fun_prop
    have hdev : (∫ omega, Y omega - m) = 0 := by
      rw [integral_sub hY (integrable_const _)]
      simp [m]
    have hconst : Integrable (fun _ : Omega ↦ (m - C) ^ 2) := integrable_const _
    have hscaled : Integrable (fun omega ↦ 2 * (m - C) * (Y omega - m)) := by
      fun_prop
    calc
      (m - C) ^ 2 = ∫ omega, ((m - C) ^ 2 + 2 * (m - C) * (Y omega - m)) := by
        rw [integral_add hconst hscaled, integral_const, integral_const_mul, hdev]
        simp
      _ ≤ ∫ omega, (max 0 (Y omega - C)) ^ 2 :=
        integral_mono hlinear hphi hpoint

private lemma abs_adam_div_le_one (g eps : ℝ) (heps : 0 ≤ eps) :
    |g / (|g| + eps)| ≤ 1 := by
  by_cases hden : |g| + eps = 0
  · simp [hden]
  · rw [abs_div, abs_of_pos (lt_of_le_of_ne (by positivity) (Ne.symm hden))]
    exact (div_le_one (lt_of_le_of_ne (by positivity) (Ne.symm hden))).2 (by linarith [abs_nonneg g])

theorem gaussian_fixed_delta_pairing_identity_holds : gaussian_fixed_delta_pairing_identity := by
  intro Omega _ _ n K c Z s eps hZ hs heps hc
  let v : ℝ := ∑ k, c k * c k
  let g : Fin n → Omega → ℝ := fun r omega ↦ ∑ q, c q * (s * Z r q omega)
  let u : Fin n → Omega → ℝ := fun r omega ↦ g r omega / (|g r omega| + eps)
  let a : Fin K → Omega → ℝ := fun k omega ↦ ∑ r, u r omega * (s * Z r k omega)
  let Y : Omega → ℝ := fun omega ↦ ∑ r, |g r omega|
  have hv0 : 0 < v := lt_of_le_of_ne (Finset.sum_nonneg fun k _ => mul_self_nonneg _) (Ne.symm hc)
  have hu : ∀ r omega, |u r omega| ≤ 1 := fun r omega ↦ abs_adam_div_le_one _ _ heps
  have hg : ∀ r, g r = fun omega ↦ s * AdamPositions.lin c (Z r) omega := by
    intro r
    funext omega
    simp only [g, AdamPositions.lin, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro k _
    ring
  have ha_mem : ∀ k, MemLp (a k) 2 := by
    intro k
    apply memLp_finsetSum
    intro r _
    apply (((hZ r).memLp k).const_mul s).of_le
    · have humeas : AEStronglyMeasurable (u r) := by
        change AEStronglyMeasurable (fun omega ↦ AdamPositions.adamFirst eps (g r omega))
        have hgmeas : AEMeasurable (g r) := by
          rw [hg r]
          exact (((hZ r).memLp_lin c).const_mul s).aemeasurable
        exact ((AdamPositions.measurable_adamFirst eps).comp_aemeasurable hgmeas).aestronglyMeasurable
      exact humeas.mul (((hZ r).memLp k).const_mul s).aemeasurable.aestronglyMeasurable
    · filter_upwards [] with omega
      simp only [Real.norm_eq_abs, abs_mul]
      exact mul_le_of_le_one_left (mul_nonneg (abs_nonneg s) (abs_nonneg _)) (hu r omega)
  have henergy : Integrable (fun omega ↦ ∑ k, (a k omega) ^ 2) := by
    exact integrable_finsetSum _ fun k _ => (ha_mem k).integrable_sq
  have hY : Integrable Y := by
    apply integrable_finsetSum
    intro r _
    rw [hg r]
    exact ((((hZ r).memLp_lin c).const_mul s).integrable one_le_two).norm
  have hphi : Integrable (fun omega ↦ (max 0 (Y omega - n * eps)) ^ 2) := by
    have hY2 : MemLp Y 2 := by
      apply memLp_finsetSum
      intro r _
      rw [hg r]
      exact (((hZ r).memLp_lin c).const_mul s).norm
    have hbase : MemLp (fun omega ↦ |Y omega - n * eps|) 2 :=
      (hY2.sub (memLp_const (n * eps))).norm
    have hmax : MemLp (fun omega ↦ max 0 (Y omega - n * eps)) 2 := by
      apply hbase.mono (by fun_prop)
      filter_upwards [] with omega
      simp only [Real.norm_eq_abs, abs_abs]
      simpa using (abs_max_le_max_abs_abs :
        |max (0 : ℝ) (Y omega - n * eps)| ≤ max |(0 : ℝ)| |Y omega - n * eps|)
    exact hmax.integrable_sq
  have hpoint : ∀ omega, (max 0 (Y omega - n * eps)) ^ 2 ≤ v * ∑ k, (a k omega) ^ 2 := by
    intro omega
    have hpair : Y omega - n * eps ≤ ∑ r, g r omega * u r omega := by
      calc
        Y omega - n * eps = ∑ r, (|g r omega| - eps) := by simp [Y]
        _ ≤ ∑ r, g r omega * u r omega := by
          apply Finset.sum_le_sum
          intro r _
          exact adam_pairing_nonneg_eps _ _ heps
    have hrewrite : ∑ r, g r omega * u r omega = ∑ k, c k * a k omega := by
      simp [g, a, Finset.sum_mul, Finset.mul_sum]
      rw [Finset.sum_comm]
      apply Finset.sum_congr rfl
      intro k _
      apply Finset.sum_congr rfl
      intro r _
      ring
    rw [hrewrite] at hpair
    have hnonneg : 0 ≤ ∑ k, c k * a k omega := by
      rw [← hrewrite]
      apply Finset.sum_nonneg
      intro r _
      simp only [u]
      rw [mul_div]
      exact div_nonneg (mul_self_nonneg _) (by positivity)
    have hmax : max 0 (Y omega - n * eps) ≤ ∑ k, c k * a k omega :=
      max_le hnonneg hpair
    calc
      (max 0 (Y omega - n * eps)) ^ 2 ≤ (∑ k, c k * a k omega) ^ 2 :=
        (sq_le_sq₀ (by positivity) hnonneg).2 hmax
      _ ≤ v * ∑ k, (a k omega) ^ 2 := by
        simpa [v, pow_two] using Finset.sum_mul_sq_le_sq_mul_sq Finset.univ c (fun k ↦ a k omega)
  have hj := positive_part_square_jensen_identity_holds Y (n * eps) hY hphi
  have hint : (∫ omega, (max 0 (Y omega - n * eps)) ^ 2) ≤
      v * ∫ omega, ∑ k, (a k omega) ^ 2 := by
    rw [← integral_const_mul]
    exact integral_mono hphi (henergy.const_mul v) hpoint
  have hmean : (∫ omega, Y omega) = n * Real.sqrt (2 / Real.pi) * s * Real.sqrt v := by
    simpa [Y, g, v] using gaussian_row_abs_sum_identity_holds n K c Z s hZ hs hc
  rw [hmean] at hj
  have hsqrt : 0 < Real.sqrt v := Real.sqrt_pos.2 hv0
  change n ^ 2 * (max 0 (Real.sqrt (2 / Real.pi) * s - eps / Real.sqrt v)) ^ 2 ≤
    ∫ omega, ∑ k, (a k omega) ^ 2
  have halg : (max 0 (n * Real.sqrt (2 / Real.pi) * s * Real.sqrt v - n * eps)) ^ 2 =
      v * (n ^ 2 * (max 0 (Real.sqrt (2 / Real.pi) * s - eps / Real.sqrt v)) ^ 2) := by
    have hins : n * Real.sqrt (2 / Real.pi) * s * Real.sqrt v - n * eps =
        (n * Real.sqrt v) * (Real.sqrt (2 / Real.pi) * s - eps / Real.sqrt v) := by
      field_simp
    rw [hins]
    have hm : max 0 ((n * Real.sqrt v) * (Real.sqrt (2 / Real.pi) * s - eps / Real.sqrt v)) =
        (n * Real.sqrt v) * max 0 (Real.sqrt (2 / Real.pi) * s - eps / Real.sqrt v) := by
      calc
        max 0 ((n * Real.sqrt v) * (Real.sqrt (2 / Real.pi) * s - eps / Real.sqrt v)) =
            max ((n * Real.sqrt v) * 0) ((n * Real.sqrt v) *
              (Real.sqrt (2 / Real.pi) * s - eps / Real.sqrt v)) := by ring_nf
        _ = _ := (mul_max_of_nonneg _ _ (show 0 ≤ (n : ℝ) * Real.sqrt v by positivity)).symm
    rw [hm]
    nlinarith [Real.sq_sqrt hv0.le]
  rw [halg] at hj
  nlinarith [hint]

theorem gaussian_fixed_delta_pairing_zero_identity_holds : gaussian_fixed_delta_pairing_zero_identity := by
  intro Omega _ _ n K c Z s hZ hs hc
  have h := gaussian_fixed_delta_pairing_identity_holds n K c Z s 0 hZ hs (le_refl 0) hc
  have hroot : 0 ≤ Real.sqrt (2 / Real.pi) * s := by positivity
  simp only [zero_div, sub_zero, max_eq_right hroot, add_zero] at h
  have hpi : 0 ≤ 2 / Real.pi := by positivity
  have hsqrt : (Real.sqrt (2 / Real.pi)) ^ 2 = 2 / Real.pi := Real.sq_sqrt hpi
  calc
    n ^ 2 * (2 / Real.pi) * s ^ 2 = n ^ 2 * (Real.sqrt (2 / Real.pi) * s) ^ 2 := by
      rw [mul_pow, hsqrt]
      ring
    _ ≤ _ := h

theorem gaussian_fixed_delta_witness_identity_holds : gaussian_fixed_delta_witness_identity := by
  intro n s hn hs
  refine ⟨fun _ ↦ 1, one_ne_zero, one_ne_zero, ?_, ?_⟩
  · positivity
  have h := gaussian_fixed_delta_pairing_zero_identity_holds n 2 (fun _ ↦ 1)
    (fun r k omega ↦ AdamPositions.noise n 2 r k omega) s
    (AdamPositions.noise_stdNoise n 2) hs (by norm_num)
  simpa using h

end TensorEngine
