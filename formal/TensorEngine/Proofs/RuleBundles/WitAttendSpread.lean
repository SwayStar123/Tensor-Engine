/- NON-VACUITY WITNESS for `AttendReal.ofSpreadLinear` (and so for `attend_claims_spread`) on the growing ray of
   `WitAttend` (T = ⌈N⌉ + 1 keys, d = 1), from three disjoint coin families: W, the scores s, the weights' change r.

   * Weights: the causal softmax at the last row of Rademacher scores s_k (spread: M = 1, c = 1), random, non-uniform.
   * Values: V_k = W z_k, W a Rademacher row over n = T + 1 coordinates, tokens z_k = e_k + T^-1/2 e_0 sharing a
     common component: gramMass = (1 - E Σ P_k²) / T > 0 and N gramMass ≤ 1, so the token-Gram condition holds with
     Km = 1 and is tight at eff = keys.
   * dV_kj = Π_k' (1 + s_k'): 2^T on the one draw where every score is +1 (the weights are uniform there), else 0. It
     depends on the weights and is not concentrated (max / mean of avgMs(dV) is 2^T), so p2 follows neither from
     independence nor from `prodBound_of_le` with a K uniform in N: only the spread discharge gives it.
   * dP_k = 1 + r_k: the weights move, independently of V and dV (p1, p3 with K = 1 by `prodBound_of_indep`). -/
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

noncomputable def asData : AttendData asΩ atT atd where
  P := fun N ω => Ops.causalSoftmaxRow (asq N) (asS N ω)
  V := fun N ω k j => Ops.linear 1 (asW N ω) (asz N k) j
  DP := fun _ N ω k => 1 + asR N ω k
  DV := fun _ N ω _ _ => ∏ k, (1 + asS N ω k)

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
        fun ω ω' h => by simp [asData, asS, coin, h]))

/-- The derived bundle holds for the witness. -/
theorem asWitness_claims :
    AttendClaims atA atr asData.qP asData.qV asData.qZ (Attn.seq 1) (Attn.seq 1) (Attn.seq 1) :=
  asWitness.claims

end TensorEngine.Rules.Bundles
