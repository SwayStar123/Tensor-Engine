/- NON-VACUITY WITNESS for `AttendReal.ofSpreadLinear` (and so for `attend_claims_spread`) on the growing ray of
   `WitAttend` (T = ⌈N⌉ + 1 keys, d = 1), from three disjoint coin families: W, the scores s, the weights' change r.

   * Weights: the causal softmax at the last row of Rademacher scores s_k (spread: M = 1, c = 1), random, non-uniform.
   * Values: V_k = W z_k, W a Rademacher row over n = T + 1 coordinates, tokens z_k = e_k + T^-1/2 e_0 sharing a
     common component: gramMass = (1 - E Σ P_k²) / T > 0 and N gramMass ≤ 1, so the token-Gram condition holds with
     Km = 1 and is tight at eff = keys.
   * dV (every channel, key and feature): 2^(T/2) on the draws whose scores are those of `asStar`, a draw of maximal
     ms(P) (the most peaked weights), else 0. E avgMs(dV) = 1 while avgMs(dV) = 2^T at `asStar` (`asDV_moments`).
   * dP: 0 in channel 0, so there dZ = P dV and the change bound rests on p2 alone; 1 + r_k in channels 1, 2
     (independent of V and dV: p1, p3 with K = 1 by `prodBound_of_indep`).

   p2: the library's other discharges fail here. `prodBound_of_indep` (K = 1) fails since E[ms(P) avgMs(dV)] =
   max ms(P) > E ms(P) = E ms(P) E avgMs(dV) (`asWitness_p2_gt`, N ≥ 1); `prodBound_of_le` needs K ≥ 2^T. The
   spread discharge gives K2 = e^4, bounded along the ray. The ratio itself stays O(1) (1.22 at T = 2, about 1.5 at
   large T), so the witness does not show that p2 needs spread, only that this discharge bounds it where the others
   do not.
   Not exercised: dV varying over the keys (it is a common shift, so dZ = dV, within T² ms(P) ≤ e^4 of the aligned
   bound), a dV produced by a training step (it is chosen adversarially), p1 / p3 under dependence. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.RuleBundles.AttendSpread
import TensorEngine.Proofs.RuleBundles.WitAttend

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option linter.unusedVariables false
set_option maxHeartbeats 4000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Bundles

open Exp

/-- Σ_{k≠k'} E[P_k P_k'] ⟨z_k, z_k'⟩ ≤ g for probability rows P and tokens of off-diagonal Gram g ≥ 0. -/
theorem gramMass_le {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {T n : ℕ}
    (P : Ω → Fin T → ℝ) (z : Fin T → Fin n → ℝ) (g : ℝ) (hg : 0 ≤ g) (hP0 : ∀ ω k, 0 ≤ P ω k)
    (hP1 : ∀ ω, ∑ k, P ω k = 1) (hPi : ∀ k k', Integrable fun ω => P ω k * P ω k')
    (hz : ∀ k k', k ≠ k' → ∑ c, z k c * z k' c = g) : gramMass P z ≤ g := by
  have hE : ∑ k, ∑ k', ∫ ω, P ω k * P ω k' = 1 := by
    have e : ∀ k, ∫ ω, ∑ k', P ω k * P ω k' = ∑ k', ∫ ω, P ω k * P ω k' := fun k =>
      integral_finset_sum _ fun k' _ => hPi k k'
    simp_rw [← e]
    rw [← integral_finset_sum _ fun k _ => integrable_finset_sum _ fun k' _ => hPi k k']
    simp_rw [← Finset.sum_mul_sum, hP1]
    simp
  unfold gramMass
  calc ∑ k, ∑ k', (if k = k' then 0 else (∫ ω, P ω k * P ω k') * ∑ c, z k c * z k' c)
      ≤ ∑ k, ∑ k', g * ∫ ω, P ω k * P ω k' := by
        refine Finset.sum_le_sum fun k _ => Finset.sum_le_sum fun k' _ => ?_
        split_ifs with h
        · exact mul_nonneg hg (integral_nonneg fun ω => mul_nonneg (hP0 ω k) (hP0 ω k'))
        · rw [hz k k' h, mul_comm]
    _ = g := by simp_rw [← Finset.mul_sum, hE, mul_one]

/-- The coins: family 0 for W (one per token coordinate), 1 for the scores, 2 for the weights' change. -/
abbrev asI (N : ℝ) := Fin 3 × Fin (atT N + 1)
abbrev asΩ (N : ℝ) : Type := asI N → Bool

noncomputable instance (N : ℝ) : MeasureSpace (asΩ N) := ⟨coins (asI N)⟩
instance (N : ℝ) : IsProbabilityMeasure (volume : Measure (asΩ N)) :=
  inferInstanceAs (IsProbabilityMeasure (coins (asI N)))

/-- Functions of two distinct coin families are independent. -/
theorem family_indep {m : ℕ} {a b : Fin 3} (hab : a ≠ b) {β γ : Type} [MeasurableSpace β] [MeasurableSpace γ]
    (F : (Fin 3 × Fin m → Bool) → β) (G : (Fin 3 × Fin m → Bool) → γ)
    (hF : ∀ ω ω', (∀ c, ω (a, c) = ω' (a, c)) → F ω = F ω')
    (hG : ∀ ω ω', (∀ c, ω (b, c) = ω' (b, c)) → G ω = G ω') : IndepFun F G (coins (Fin 3 × Fin m)) :=
  indep_of_dep (Finset.univ.filter (·.1 = a)) (Finset.univ.filter (·.1 = b))
    (Finset.disjoint_filter.2 fun i _ h1 h2 => hab (h1.symm.trans h2)) F G
    (fun ω ω' h => hF ω ω' fun c => h (a, c) (by simp))
    (fun ω ω' h => hG ω ω' fun c => h (b, c) (by simp))

/-- The query: the last row. -/
noncomputable def asq (N : ℝ) : Fin (atT N) := ⟨⌈N⌉₊, Nat.lt_succ_self _⟩

/-- The scores, the value matrix (one row over the T + 1 token coordinates) and the weights' change coins. -/
noncomputable def asS (N : ℝ) (ω : asΩ N) (k : Fin (atT N)) : ℝ := coin (1, k.castSucc) ω
noncomputable def asW (N : ℝ) (ω : asΩ N) (_ : Fin (atd N)) (c : Fin (atT N + 1)) : ℝ := coin (0, c) ω
noncomputable def asR (N : ℝ) (ω : asΩ N) (k : Fin (atT N)) : ℝ := coin (2, k.castSucc) ω

/-- The tokens e_k + T^-1/2 e_0 (coordinate 0 the common one). -/
noncomputable def asz (N : ℝ) (k : Fin (atT N)) (c : Fin (atT N + 1)) : ℝ :=
  if c = 0 then 1 / Real.sqrt (atT N) else if c = k.succ then 1 else 0

theorem asz_gram (N : ℝ) (k k' : Fin (atT N)) :
    ∑ c, asz N k c * asz N k' c = 1 / (atT N : ℝ) + if k = k' then 1 else 0 := by
  have hT : (0 : ℝ) ≤ atT N := Nat.cast_nonneg _
  rw [Fin.sum_univ_succ]
  simp [asz, Fin.succ_ne_zero, Fin.succ_inj, Finset.sum_ite_eq', ite_mul, mul_ite]
  rw [← mul_inv, Real.mul_self_sqrt hT]
  exact congrArg _ (if_congr eq_comm rfl rfl)

/-- The weights: the causal softmax at the last row of the scores. -/
noncomputable def asP (N : ℝ) (ω : asΩ N) : Fin (atT N) → ℝ := Ops.causalSoftmaxRow (asq N) (asS N ω)

/-- A draw maximising ms(P): the most peaked weights the scores can give. -/
noncomputable def asStar (N : ℝ) : asΩ N :=
  Classical.choose (Finite.exists_max fun ω : asΩ N => Ops.meanSquare (atT N) (asP N ω))

theorem asStar_max (N : ℝ) (ω : asΩ N) :
    Ops.meanSquare (atT N) (asP N ω) ≤ Ops.meanSquare (atT N) (asP N (asStar N)) :=
  Classical.choose_spec (Finite.exists_max fun ω : asΩ N => Ops.meanSquare (atT N) (asP N ω)) ω

/-- The draws whose score coins are those of ω'. -/
def scoreCyl (N : ℝ) (ω' : asΩ N) : Set (asΩ N) :=
  {ω | ∀ k : Fin (atT N), ω (1, k.castSucc) = ω' (1, k.castSucc)}

/-- The value change: 2^(T/2) on the draws scored as `asStar`, else 0. -/
noncomputable def asDV (N : ℝ) (ω : asΩ N) : ℝ :=
  (scoreCyl N (asStar N)).indicator (fun _ => Real.sqrt (2 ^ atT N)) ω

noncomputable def asData : AttendData asΩ atT atd where
  P := asP
  V := fun N ω k j => Ops.linear 1 (asW N ω) (asz N k) j
  DP := fun c N ω k => if c = 0 then 0 else 1 + asR N ω k
  DV := fun _ N ω _ _ => asDV N ω

theorem coin_le_one {ι : Type} (c : ι) (ω : ι → Bool) : coin c ω ≤ 1 ∧ -1 ≤ coin c ω := by
  have h := coin_sq c ω
  constructor <;> nlinarith [sq_nonneg (coin c ω - 1), sq_nonneg (coin c ω + 1)]

/-- **The witness**: spread random weights that move, values of tokens with a common component, a value change
    dependent on the weights. -/
noncomputable def asWitness : AttendReal atA atr (Attn.seq 1) (Attn.seq 1) (Attn.seq 1) asΩ atT atd :=
  AttendReal.ofSpreadLinear (n := fun N => atT N + 1) asData rfl (sizeTheta_atT (by simpa using val_seq 1))
    (fun _ _ => Nat.one_pos) asq asS 1 1 (fun _ _ => rfl) (fun _ => (Measurable.of_discrete).aemeasurable)
    (fun N ω j k _ _ => by
      have := coin_le_one ((1, j.castSucc) : asI N) ω
      have := coin_le_one ((1, k.castSucc) : asI N) ω
      simp only [asS]; linarith)
    (fun N => by simp [asq, atT])
    (fun _ => 1) (fun _ => 1) (fun N => 1 + 1 / (atT N : ℝ)) asz asW (fun _ _ _ _ => rfl)
    (fun N j c => MemLp.of_discrete)
    (fun N j c c' h => integral_coin_mul (ι := asI N) fun h' => h (Prod.mk.inj h').2)
    (fun N j c => integral_coin_sq (ι := asI N) _)
    (fun N k => by
      have := asz_gram N k k
      simp only [if_true] at this
      simp only [sq]
      linarith)
    (fun N => family_indep (by decide : (1 : Fin 3) ≠ 0) _ _ (fun ω ω' h => funext fun k => by simp [asS, coin, h])
      (fun ω ω' h => funext fun j => funext fun c => by simp [asW, coin, h]))
    1 (fun N hN => by
      have hT : (0 : ℝ) < atT N := by exact_mod_cast atT_pos N
      have hNT : N ≤ atT N := by
        simp only [atT]
        push_cast
        linarith [Nat.le_ceil N]
      have hg := gramMass_le (asData.P N) (asz N) (1 / atT N) (by positivity)
        (fun ω k => (causalSoftmaxRow_prob _ _).1 k) (fun ω => (causalSoftmaxRow_prob _ _).2)
        (fun _ _ => Integrable.of_finite) fun k k' h => by simp [asz_gram, h]
      have hv : val atA atr (Attn.seq 1) = 1 := by simpa using val_seq 1
      rw [hv, Real.rpow_one]
      have h1 : 0 ≤ 1 / (atT N : ℝ) := by positivity
      calc max (gramMass (asData.P N) (asz N)) 0 * N ≤ 1 / atT N * atT N :=
            mul_le_mul (max_le hg h1) hNT (by linarith) h1
        _ = 1 := by field_simp
        _ ≤ 1 * (1 + 1 / atT N) := by linarith)
    (fun c N k j => MemLp.of_discrete) 1 1
    (fun c N => prodBound_of_indep Integrable.of_finite Integrable.of_finite
      (family_indep (by decide : (2 : Fin 3) ≠ 0) _ _ (fun ω ω' h => by simp [asData, asR, coin, h])
        fun ω ω' h => by simp [asData, asW, coin, h]))
    (fun c N => prodBound_of_indep Integrable.of_finite Integrable.of_finite
      (family_indep (by decide : (2 : Fin 3) ≠ 1) _ _ (fun ω ω' h => by simp [asData, asR, coin, h])
        fun ω ω' h => by simp [asData, asDV, scoreCyl, Set.indicator_apply, h]))

/-- The derived bundle holds for the witness. -/
theorem asWitness_claims :
    AttendClaims atA atr asData.qP asData.qV asData.qZ (Attn.seq 1) (Attn.seq 1) (Attn.seq 1) :=
  asWitness.claims

/-! ### what the witness exercises -/

/-- A probability row with two different entries has ms > 1/T² (Σ_k P_k² - 1/T = Σ_k (P_k - 1/T)²). -/
theorem ms_prob_gt {T : ℕ} (P : Fin T → ℝ) (h1 : ∑ k, P k = 1) {a b : Fin T} (hab : P a ≠ P b) :
    1 / (T : ℝ) ^ 2 < Ops.meanSquare T P := by
  have hT : (0 : ℝ) < T := by exact_mod_cast Fin.pos a
  have hne : a ≠ b := fun h => hab (h ▸ rfl)
  have hid : ∑ k, (P k - 1 / T) ^ 2 = ∑ k, P k ^ 2 - 1 / T := by
    have : ∀ k, (P k - 1 / T) ^ 2 = P k ^ 2 - 2 / T * P k + 1 / (T : ℝ) ^ 2 := fun k => by ring
    simp only [this, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, h1, Finset.sum_const,
      Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
    ring
  have hpair : (P a - 1 / T) ^ 2 + (P b - 1 / T) ^ 2 ≤ ∑ k, (P k - 1 / T) ^ 2 := by
    rw [← Finset.sum_pair (f := fun k => (P k - 1 / T) ^ 2) hne]
    exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun k _ _ => sq_nonneg _
  have hpos : 0 < (P a - 1 / T) ^ 2 + (P b - 1 / T) ^ 2 := by
    by_contra h
    have ha : P a - 1 / T = 0 := by nlinarith [sq_nonneg (P a - 1 / T), sq_nonneg (P b - 1 / T)]
    have hb : P b - 1 / T = 0 := by nlinarith [sq_nonneg (P a - 1 / T), sq_nonneg (P b - 1 / T)]
    exact hab (by linarith)
  have hgt : 1 / (T : ℝ) < ∑ k, P k ^ 2 := by linarith
  rw [Ops.meanSquare_eq, lt_div_iff₀ hT]
  calc 1 / (T : ℝ) ^ 2 * T = 1 / T := by field_simp
    _ < _ := hgt

/-- The score cylinders have measure 2^-T. -/
theorem scoreCyl_measure (N : ℝ) (ω' : asΩ N) : volume.real (scoreCyl N ω') = (1 / 2) ^ atT N := by
  have e : scoreCyl N ω' = Set.univ.pi fun i : asI N =>
      if i.1 = 1 ∧ (i.2 : ℕ) < atT N then ({ω' i} : Set Bool) else Set.univ := by
    ext ω
    simp only [scoreCyl, Set.mem_setOf_eq, Set.mem_pi, Set.mem_univ, true_implies]
    constructor
    · rintro h ⟨a, b⟩
      split_ifs with hab
      · obtain ⟨rfl, hb⟩ := hab
        exact h ⟨b, hb⟩
      · trivial
    · intro h k
      simpa using h (1, k.castSucc)
  have hc : (Finset.univ.filter fun i : asI N => i.1 = 1 ∧ (i.2 : ℕ) < atT N)
      = Finset.univ.map ⟨fun k : Fin (atT N) => ((1 : Fin 3), k.castSucc),
          fun a b h => Fin.castSucc_injective _ (Prod.mk.inj h).2⟩ := by
    ext ⟨a, b⟩
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_map, Function.Embedding.coeFn_mk,
      Prod.mk.injEq]
    constructor
    · rintro ⟨rfl, hb⟩
      exact ⟨⟨b, hb⟩, rfl⟩
    · rintro ⟨k, rfl, rfl⟩
      exact ⟨rfl, k.isLt⟩
  have hrad : ∀ b : Bool, rad {b} = 2⁻¹ := fun b => by
    rw [rad, PMF.toMeasure_apply_singleton _ _ (measurableSet_singleton b), PMF.uniformOfFintype_apply]
    simp
  rw [e, Measure.real, show (volume : Measure (asΩ N)) = coins (asI N) from rfl, coins, Measure.pi_pi]
  simp only [apply_ite rad, hrad, measure_univ]
  rw [Finset.prod_ite, Finset.prod_const_one, mul_one, Finset.prod_const, hc, Finset.card_map, Finset.card_univ,
    Fintype.card_fin]
  simp

/-- avgMs of the value change: 2^T on the cylinder of `asStar`, else 0. -/
theorem asY (N : ℝ) (c : Fin 3) (ω : asΩ N) :
    avgMs (asData.DV c N ω) = (scoreCyl N (asStar N)).indicator (fun _ => (2 : ℝ) ^ atT N) ω := by
  have hT : (atT N : ℝ) ≠ 0 := by exact_mod_cast (atT_pos N).ne'
  simp only [avgMs, asData, asDV, atd, Ops.meanSquare_eq, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul]
  by_cases h : ω ∈ scoreCyl N (asStar N)
  · rw [Set.indicator_of_mem h, Set.indicator_of_mem h, Real.sq_sqrt (by positivity)]
    field_simp
  · simp [Set.indicator_of_notMem h]

/-- The value change has E avgMs = 1 and the value 2^T at `asStar`: a constant only bounds it by `prodBound_of_le`
    with K ≥ 2^T. -/
theorem asDV_moments (N : ℝ) (c : Fin 3) :
    (∫ ω, avgMs (asData.DV c N ω)) = 1 ∧ avgMs (asData.DV c N (asStar N)) = 2 ^ atT N := by
  simp only [asY]
  refine ⟨?_, by simp [scoreCyl]⟩
  rw [integral_indicator_const _ MeasurableSet.of_discrete, scoreCyl_measure, smul_eq_mul, ← mul_pow]
  norm_num

/-- **p2 is exercised**: E[ms(P) avgMs(dV)] > E ms(P) E avgMs(dV) (dV sits on the most peaked weights), so
    `prodBound_of_indep`'s K = 1 does not give p2; only the spread discharge (K2 = e^4) does. -/
theorem asWitness_p2_gt (N : ℝ) (hN : 1 ≤ N) :
    (∫ ω, Ops.meanSquare (atT N) (asData.P N ω)) * (∫ ω, avgMs (asData.DV 0 N ω))
      < ∫ ω, Ops.meanSquare (atT N) (asData.P N ω) * avgMs (asData.DV 0 N ω) := by
  set f : asΩ N → ℝ := fun ω => Ops.meanSquare (atT N) (asP N ω) with hf
  set m := f (asStar N)
  have hT : (0 : ℝ) < atT N := by exact_mod_cast atT_pos N
  -- f is constant on score cylinders
  have hcyl : ∀ ω' ω, ω ∈ scoreCyl N ω' → f ω = f ω' := fun ω' ω h => by
    have : asS N ω = asS N ω' := funext fun k => by simp [asS, coin, h k]
    simp [hf, asP, this]
  have hY := asDV_moments N 0
  simp only [asY] at hY ⊢
  rw [hY.1, mul_one]
  have hfY : ∫ ω, f ω * (scoreCyl N (asStar N)).indicator (fun _ => (2 : ℝ) ^ atT N) ω
      = m * ∫ ω, (scoreCyl N (asStar N)).indicator (fun _ => (2 : ℝ) ^ atT N) ω := by
    rw [← integral_const_mul]
    refine integral_congr_ae (ae_of_all _ fun ω => ?_)
    by_cases h : ω ∈ scoreCyl N (asStar N)
    · simp only [Set.indicator_of_mem h, hcyl _ _ h]
      rfl
    · simp [Set.indicator_of_notMem h]
  change (∫ ω, f ω) < ∫ ω, f ω * _
  rw [hfY, hY.1, mul_one]
  -- the uniform draw (every score +1) has f = 1/T², a peaked one (keys 0 and 1 scored ±1) more
  have hq : ∀ j : Fin (atT N), j ≤ asq N := fun j => Fin.le_iff_val_le_val.2 (Nat.lt_succ_iff.1 j.isLt)
  set ω₀ : asΩ N := fun _ => true
  have h0 : f ω₀ = 1 / (atT N : ℝ) ^ 2 := by
    simp only [hf, asP, Ops.meanSquare_eq, Ops.causalSoftmaxRow_eq, hq, if_true, asS, coin, ω₀, sgn,
      Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
  have hT2 : 1 < atT N := by
    have : 1 ≤ ⌈N⌉₊ := Nat.one_le_iff_ne_zero.2 (Nat.ceil_pos.2 (by linarith)).ne'
    simp only [atT]
    omega
  set ω₁ : asΩ N := fun i => decide (i.1 ≠ 1 ∨ (i.2 : ℕ) ≠ 1)
  have h1 : 1 / (atT N : ℝ) ^ 2 < f ω₁ := by
    refine ms_prob_gt _ (Ops.causalSoftmaxRow_sum _ _) (a := ⟨0, by omega⟩) (b := ⟨1, hT2⟩) fun h => ?_
    simp only [asP, Ops.causalSoftmaxRow_eq, hq, if_true, asS, coin, ω₁, sgn] at h
    have hZ : (∑ j : Fin (atT N), Real.exp (sgn (ω₁ (1, j.castSucc)))) ≠ 0 :=
      (Finset.sum_pos (fun j _ => Real.exp_pos _) ⟨⟨0, by omega⟩, Finset.mem_univ _⟩).ne'
    simp only [sgn, ω₁] at hZ
    rw [div_left_inj' hZ] at h
    norm_num at h
  have hm : ∀ ω, f ω ≤ m := asStar_max N
  set δ := m - 1 / (atT N : ℝ) ^ 2
  have hδ : 0 < δ := by linarith [hm ω₁]
  have hle : ∀ ω, f ω ≤ m - (scoreCyl N ω₀).indicator (fun _ => δ) ω := fun ω => by
    by_cases h : ω ∈ scoreCyl N ω₀
    · rw [Set.indicator_of_mem h, hcyl _ _ h, h0]
      simp [δ]
    · simpa [Set.indicator_of_notMem h] using hm ω
  calc ∫ ω, f ω ≤ ∫ ω, (m - (scoreCyl N ω₀).indicator (fun _ => δ) ω) :=
        integral_mono Integrable.of_finite Integrable.of_finite hle
    _ = m - (1 / 2) ^ atT N * δ := by
        rw [integral_sub (integrable_const _) Integrable.of_finite, integral_const,
          integral_indicator_const _ MeasurableSet.of_discrete, scoreCyl_measure]
        simp
    _ < m := by have : (0 : ℝ) < (1 / 2) ^ atT N := by positivity
                nlinarith

end TensorEngine.Rules.Bundles
