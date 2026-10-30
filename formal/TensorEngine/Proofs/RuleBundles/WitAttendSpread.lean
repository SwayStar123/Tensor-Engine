/- NON-VACUITY WITNESS for `AttendReal.ofSpreadLinear` (and so for `attend_claims_spread`) on the growing ray of
   `WitAttend` (T = ⌈N⌉ + 1 keys, d = 1).

   The law: one fair coin per (key, feature) for the value matrix W and one per key for the scores. The scores are the
   Rademacher signs s_k (|s_j - s_k| ≤ 2: spread with M = 1), the weights their causal softmax at the last row (RANDOM,
   not uniform; c = 1); the values V_k = W z_k with one-hot tokens z_k (zz = 1, off-diagonal Gram 0, so the token-Gram
   condition holds with Km = 0); the scores and W use disjoint coins (independent). The value change is dV = V in
   every channel (nonzero, and dependent on the values: the spread bound p2 needs no independence); the weights'
   change is dP = 0, so p1, p3 hold with K = 0 (degenerate: the weights do not move). -/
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

/-- The coins: one per (key, feature) of W, one per key of the scores. -/
abbrev asI (N : ℝ) := (Fin (atT N) × Fin (atd N)) ⊕ Fin (atT N)
abbrev asΩ (N : ℝ) : Type := asI N → Bool

noncomputable instance (N : ℝ) : MeasureSpace (asΩ N) := ⟨coins (asI N)⟩
instance (N : ℝ) : IsProbabilityMeasure (volume : Measure (asΩ N)) :=
  inferInstanceAs (IsProbabilityMeasure (coins (asI N)))

/-- The query: the last row. -/
noncomputable def asq (N : ℝ) : Fin (atT N) := ⟨⌈N⌉₊, Nat.lt_succ_self _⟩

/-- The scores: one Rademacher sign per key. -/
noncomputable def asS (N : ℝ) (ω : asΩ N) (k : Fin (atT N)) : ℝ := coin (Sum.inr k) ω

/-- The value matrix (d = 1 rows, T columns) and the one-hot tokens. -/
noncomputable def asW (N : ℝ) (ω : asΩ N) (j : Fin (atd N)) (c : Fin (atT N)) : ℝ := coin (Sum.inl (c, j)) ω
noncomputable def asz (N : ℝ) (k c : Fin (atT N)) : ℝ := if c = k then 1 else 0

noncomputable def asData : AttendData asΩ atT atd where
  P := fun N ω => Ops.causalSoftmaxRow (asq N) (asS N ω)
  V := fun N ω k j => coin (Sum.inl (k, j)) ω
  DP := fun _ _ _ _ => 0
  DV := fun _ N ω k j => coin (Sum.inl (k, j)) ω

theorem coin_le_one {ι : Type} (c : ι) (ω : ι → Bool) : coin c ω ≤ 1 ∧ -1 ≤ coin c ω := by
  have h := coin_sq c ω
  constructor <;> nlinarith [sq_nonneg (coin c ω - 1), sq_nonneg (coin c ω + 1)]

/-- **The witness**: spread random softmax weights, linear values of one-hot tokens, a nonzero value change. -/
noncomputable def asWitness : AttendReal atA atr (Attn.seq 1) (Attn.seq 1) (Attn.seq 1) asΩ atT atd :=
  AttendReal.ofSpreadLinear (n := atT) asData rfl (sizeTheta_atT (by simpa using val_seq 1)) (fun _ _ => Nat.one_pos)
    asq asS 1 1 (fun _ _ => rfl) (fun _ => (Measurable.of_discrete).aemeasurable)
    (fun N ω j k _ _ => by
      have := coin_le_one (Sum.inr j : asI N) ω
      have := coin_le_one (Sum.inr k : asI N) ω
      simp only [asS]; linarith)
    (fun N => by simp [asq, atT])
    (fun _ => 1) (fun _ => 1) (fun _ => 1) asz asW
    (fun N ω k j => by simp [asData, asW, asz, Ops.linear_apply])
    (fun N j c => MemLp.of_discrete)
    (fun N j c c' h => integral_coin_mul (ι := asI N) fun h' => h (Prod.mk.inj (Sum.inl_injective h')).1)
    (fun N j c => integral_coin_sq (ι := asI N) _)
    (fun N k => by simp [asz])
    (fun N => indep_of_dep (Finset.univ.map Function.Embedding.inr) (Finset.univ.map Function.Embedding.inl)
      (Finset.disjoint_map_inl_map_inr _ _).symm _ _
      (fun ω ω' h => funext fun k => by
        simp [asS, coin, h (Sum.inr k) (Finset.mem_map_of_mem _ (Finset.mem_univ k))])
      (fun ω ω' h => funext fun j => funext fun c => by
        simp [asW, coin, h (Sum.inl (c, j)) (Finset.mem_map_of_mem _ (Finset.mem_univ (c, j)))]))
    0 (fun N _ => by
      have : gramMass (asData.P N) (asz N) = 0 :=
        Finset.sum_eq_zero fun k _ => Finset.sum_eq_zero fun k' _ => by
          by_cases h : k = k'
          · simp [h]
          · simp [h, asz, Finset.sum_ite_eq', Ne.symm h]
      simp [this])
    (fun c N k j => MemLp.of_discrete) 0 0
    (fun c N => prodBound_zero_left _ _ fun ω => ms_zero_vec _)
    (fun c N => prodBound_zero_left _ _ fun ω => ms_zero_vec _)

/-- The derived bundle holds for the witness. -/
theorem asWitness_claims :
    AttendClaims atA atr asData.qP asData.qV asData.qZ (Attn.seq 1) (Attn.seq 1) (Attn.seq 1) :=
  asWitness.claims

end TensorEngine.Rules.Bundles
